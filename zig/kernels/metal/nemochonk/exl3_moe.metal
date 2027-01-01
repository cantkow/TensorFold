// NemoChonk Metal 4 NAX dead-neuron-pruned 4.0 bpw EXL3 (mcg) MoE kernels.
// Supports per-expert variable active_i / padded_i (multiple of 128), shared w1.suh per layer,
// 0-ULP parity between m1 decode and m8/m16 Tree-MTP verify (with 1-step software prefetch),
// fused w2_out + combine_norm (zero xp_out DRAM round-trip), 4-SG act_rot_in, and
// 8-SG (2x4 SG) double-buffered M=128xN=128 cooperative-X + cooperative-W NAX prefill.
#pragma METAL fp contract(off)
#include "nc_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

using namespace metal;

struct NcExl3Expert {
  const device uchar* w1_trellis; // pair-repacked [padded_i/32, L/16, 256B]
  const device uchar* w2_trellis; // pair-repacked [L/32, padded_i/16, 256B]
  const device half* w1_svh;      // [padded_i]
  const device half* w2_suh;      // [padded_i]
  const device half* w2_svh;      // [L]
  uint active_i;                  // exact live neuron count (masked to 0 beyond this)
  uint padded_i;                  // multiple of 128 (<= max_inter)
  ulong w1_n_stride;              // (L/16) * 256
  ulong w2_n_stride;              // (padded_i/16) * 256
};

struct NcExl3Bucket {
  uint expert;
  uint offset;
  uint count;
  uint pad;
};

struct NcExl3MoeArgs {
  uint rows;
  uint latent;
  uint max_inter;
  uint experts;
  uint topk;
  uint bucketed;
  float clamp_scale;
  uint pad;
};

inline half nc_xp_mcg_half(uint s) {
  const uint x = ((s * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const half2 p = as_type<half2>(x);
  return p.x + p.y;
}

inline half2 nc_xp_mul1_h2(uint s0, uint s1) {
  const uint x0 = s0 * 0x83DCD12Du, x1 = s1 * 0x83DCD12Du;
  const ushort2 t0 = as_type<ushort2>((x0 & 0x00FF00FFu) + ((x0 >> 8) & 0x00FF00FFu));
  const ushort2 t1 = as_type<ushort2>((x1 & 0x00FF00FFu) + ((x1 >> 8) & 0x00FF00FFu));
  return fma(as_type<half2>(ushort2(0x6400u | (t0.x + t0.y), 0x6400u | (t1.x + t1.y))),
             half2(as_type<half>(ushort(0x1EEE))), half2(as_type<half>(ushort(0xC931))));
}

inline void nc_xp_fwht128(thread float (&v)[4], uint lane) {
  for (uint d = 1u; d < 32u; d <<= 1u) {
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? (peer - v[j]) : (v[j] + peer);
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}

inline void nc_xp_fq2_finish(thread float (&v)[4], uint lane, const device float* svh_f32, uint base) {
  float s[4];
  for (uint j = 0u; j < 4u; ++j) {
    s[j] = svh_f32[base + lane + 32u * j];
    v[j] *= fabs(s[j]);
  }
  nc_xp_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    v[j] *= copysign(0.08838834764831845f, s[j]);
  }
}

// Group active (row, slot) pairs by expert id into <=bmax buckets (bmax: 8 / 16 / 128) + indirect dispatch args.
// ind_args layout (uint4[4]):
//   [0]: W1 decode/verify (m8/m16): (max_inter/32, nb, 1)
//   [1]: W2 decode/verify (m8/m16): (latent/32, nb, 1)
//   [2]: W1 prefill (p128x128, 8 SGs=128 cols/TG): ((max_inter+127)/128, nb, 1)
//   [3]: W2 prefill (p128x128, 8 SGs=128 cols/TG): ((latent+127)/128, nb, 1)
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_xp_exl3_bucket(
    const device uint* tids [[buffer(0)]],
    device NcExl3Bucket* buckets [[buffer(1)]],
    device uint* bucket_pairs [[buffer(2)]],
    device uint* where [[buffer(3)]],
    device uint* bucket_count [[buffer(4)]],
    device uint* ind_args [[buffer(5)]],
    constant NcExl3MoeArgs& a [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint counts[512];
  threadgroup atomic_uint cursors[512];
  threadgroup uint sg_cnt[8];
  threadgroup uint sg_bkt[8];
  const uint ne = min(a.experts, 512u);
  const uint pairs = a.rows * a.topk;
  for (uint e = tid; e < ne; e += 256u) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = tid; p < pairs; p += 256u) {
    const uint e = tids[p];
    if (e < ne) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint e0 = tid, e1 = tid + 256u;
  const uint c0 = e0 < ne ? atomic_load_explicit(&counts[e0], memory_order_relaxed) : 0u;
  const uint c1 = e1 < ne ? atomic_load_explicit(&counts[e1], memory_order_relaxed) : 0u;
  const uint c_sum = c0 + c1;
  const uint bmax = (a.rows > 32u) ? 128u : ((a.rows > 16u) ? 32u : ((a.rows > 8u) ? 16u : 8u));
  const uint bsh = (a.rows > 32u) ? 7u : ((a.rows > 16u) ? 5u : ((a.rows > 8u) ? 4u : 3u));
  const uint nb0 = (c0 + bmax - 1u) >> bsh;
  const uint nb1 = (c1 + bmax - 1u) >> bsh;
  const uint nb_sum = nb0 + nb1;
  const uint pc = simd_prefix_exclusive_sum(c_sum);
  const uint pb = simd_prefix_exclusive_sum(nb_sum);
  if (lane == 31u) { sg_cnt[sg] = pc + c_sum; sg_bkt[sg] = pb + nb_sum; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 8u) {
    const uint tc = sg_cnt[lane], tb = sg_bkt[lane];
    sg_cnt[lane] = simd_prefix_exclusive_sum(tc);
    const uint pb_sg = simd_prefix_exclusive_sum(tb);
    sg_bkt[lane] = pb_sg;
    if (lane == 7u) {
      const uint nb = pb_sg + tb;
      bucket_count[0] = nb;
      ind_args[0] = a.max_inter / 32u;          ind_args[1] = nb; ind_args[2] = 1u; ind_args[3] = 0u;
      ind_args[4] = a.latent / 32u;             ind_args[5] = nb; ind_args[6] = 1u; ind_args[7] = 0u;
      ind_args[8] = (a.max_inter + 127u) / 128u; ind_args[9] = nb; ind_args[10] = 1u; ind_args[11] = 0u;
      ind_args[12] = (a.latent + 127u) / 128u;   ind_args[13] = nb; ind_args[14] = 1u; ind_args[15] = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint off0 = sg_cnt[sg] + pc;
  const uint bo0 = sg_bkt[sg] + pb;
  if (e0 < ne) {
    atomic_store_explicit(&cursors[e0], off0, memory_order_relaxed);
    uint rem = c0, cur = off0, bi = bo0;
    while (rem > 0u) { const uint take = min(rem, bmax); buckets[bi++] = { e0, cur, take, 0u }; cur += take; rem -= take; }
  }
  if (e1 < ne) {
    const uint off1 = off0 + c0;
    atomic_store_explicit(&cursors[e1], off1, memory_order_relaxed);
    uint rem = c1, cur = off1, bi = bo0 + nb0;
    while (rem > 0u) { const uint take = min(rem, bmax); buckets[bi++] = { e1, cur, take, 0u }; cur += take; rem -= take; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = tid; p < pairs; p += 256u) {
    const uint e = tids[p];
    if (e < ne) {
      const uint slot = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
      bucket_pairs[slot] = p;
      where[p] = slot;
    } else {
      where[p] = 0xFFFFFFFFu;
    }
  }
}

// Gather rotated FP16 lat_in [rows, L] into bucket-sorted X_sorted [pairs, L].
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_exl3_gather_x(
    const device half* X_rot [[buffer(0)]],
    const device uint* bucket_pairs [[buffer(1)]],
    device half* X_sorted [[buffer(2)]],
    constant NcExl3MoeArgs& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint pos = tg * 4u + sg;
  if (pos >= a.rows * a.topk) return;
  const uint src_row = bucket_pairs[pos] / a.topk;
  const uint L8 = a.latent >> 3;
  const device uint4* src = reinterpret_cast<const device uint4*>(X_rot + ulong(src_row) * a.latent);
  device uint4* dst = reinterpret_cast<device uint4*>(X_sorted + ulong(pos) * a.latent);
  for (uint d = lane; d < L8; d += 32u) dst[d] = src[d];
}

// 4-SG (128 thr) fused W1 rot_out -> mask padded cols (>= active_i) -> nc_clamped_relu2 -> W2 rot_in -> FP16 act_rot.
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_exl3_act_rot_in(
    const device float* sums_w1 [[buffer(0)]],
    const device NcExl3Expert* desc [[buffer(1)]],
    const device uint* tids [[buffer(2)]],
    const device uint* bucket_pairs [[buffer(3)]],
    device half* act_rot [[buffer(4)]],
    constant NcExl3MoeArgs& a [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint pos = tg.y;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (pos >= a.rows * a.topk) return;
  const uint pair = a.bucketed ? bucket_pairs[pos] : pos;
  const uint e = tids[pair];
  if (e >= a.experts) return;
  const device NcExl3Expert* d = desc + e;
  if (base >= d->padded_i) return;

  const ulong row_off = ulong(pos) * a.max_inter;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    v[j] = sums_w1[row_off + base + lane + 32u * j];
  }
  nc_xp_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    float act = 0.0f;
    if (col < d->active_i) {
      const float x = float(bfloat((v[j] * 0.08838834764831845f) * float(d->w1_svh[col])));
      act = float(bfloat(nc_clamped_relu2(x, a.clamp_scale)));
    }
    v[j] = act * float(d->w2_suh[col]);
  }
  nc_xp_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    act_rot[row_off + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
  }
}

// 4-SG (128 thr) W2 rot_out -> * w2_svh -> BF16 xp_out[pos, L].
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_exl3_w2_out(
    const device float* sums_w2 [[buffer(0)]],
    const device NcExl3Expert* desc [[buffer(1)]],
    const device uint* tids [[buffer(2)]],
    const device uint* bucket_pairs [[buffer(3)]],
    device bfloat* xp_out [[buffer(4)]],
    constant NcExl3MoeArgs& a [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint pos = tg.y;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (pos >= a.rows * a.topk || base >= a.latent) return;
  const uint pair = a.bucketed ? bucket_pairs[pos] : pos;
  const uint e = tids[pair];
  if (e >= a.experts) return;
  const device NcExl3Expert* d = desc + e;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    v[j] = sums_w2[ulong(pos) * a.latent + base + lane + 32u * j];
  }
  nc_xp_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    xp_out[ulong(pos) * a.latent + col] = bfloat((v[j] * 0.08838834764831845f) * float(d->w2_svh[col]));
  }
}

// Fused W2 rot_out + * w2_svh + top-k weighted combine + expert_norm RMSNorm -> lat_norm[rows, L].
// Eliminates xp_out DRAM round-trip and barrier; 1 TG of 384 threads (12 SGs -> single-pass for L <= 1536).
[[kernel, max_total_threads_per_threadgroup(384)]] void nc_xp_exl3_w2_out_combine_norm(
    const device float* sums_w2 [[buffer(0)]],
    const device NcExl3Expert* desc [[buffer(1)]],
    const device uint* tids [[buffer(2)]],
    const device uint* where [[buffer(3)]],
    const device float* tw [[buffer(4)]],
    const device bfloat* norm_w [[buffer(5)]],
    device bfloat* lat_norm [[buffer(6)]],
    constant NcExl3MoeArgs& a [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  threadgroup float part[12];
  const uint n_blocks = a.latent >> 7;
  uint e_k[16];
  uint p_k[16];
  float w_k[16];
  for (uint k = 0u; k < a.topk; ++k) {
    const uint pair = row * a.topk + k;
    e_k[k] = tids[pair];
    p_k[k] = a.bucketed ? where[pair] : pair;
    w_k[k] = tw[pair];
  }
  float v_reg[2][4];
  float ss = 0.0f;
  uint bi = 0u;
  for (uint blk = sg; blk < n_blocks; blk += 12u, ++bi) {
    const uint base = blk * 128u;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint k = 0u; k < a.topk; ++k) {
      const uint e = e_k[k];
      const uint pos = p_k[k];
      if (e >= a.experts || pos == 0xFFFFFFFFu) continue;
      const device NcExl3Expert* d = desc + e;
      const ulong s_off = ulong(pos) * a.latent + base;
      float v[4];
      for (uint j = 0u; j < 4u; ++j) v[j] = sums_w2[s_off + lane + 32u * j];
      nc_xp_fwht128(v, lane);
      const float wk = w_k[k];
      for (uint j = 0u; j < 4u; ++j) {
        const uint col = base + lane + 32u * j;
        const float bf = float(bfloat((v[j] * 0.08838834764831845f) * float(d->w2_svh[col])));
        acc[j] = fma(wk, bf, acc[j]);
      }
    }
    for (uint j = 0u; j < 4u; ++j) {
      const float vf = float(bfloat(acc[j]));
      v_reg[bi][j] = vf;
      ss += vf * vf;
    }
  }
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint s = 0u; s < 12u; ++s) tot += part[s];
  const float rstd = rsqrt(tot / float(a.latent) + 1e-5f);
  bi = 0u;
  const ulong out_row = ulong(row) * a.latent;
  for (uint blk = sg; blk < n_blocks; blk += 12u, ++bi) {
    const uint base = blk * 128u;
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      lat_norm[out_row + col] = bfloat(v_reg[bi][j] * rstd * float(norm_w[col]));
    }
  }
}

// Fast 12-SG BF16 top-k weighted combine + expert_norm RMSNorm -> lat_norm[rows, L] (single-pass for L <= 1536).
[[kernel, max_total_threads_per_threadgroup(384)]] void nc_xp_exl3_combine_norm_bf16(
    const device bfloat* xp_out [[buffer(0)]],
    const device uint* tids [[buffer(1)]],
    const device uint* where [[buffer(2)]],
    const device float* tw [[buffer(3)]],
    const device bfloat* norm_w [[buffer(4)]],
    device bfloat* lat_norm [[buffer(5)]],
    constant NcExl3MoeArgs& a [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  threadgroup float part[12];
  const uint n_blocks = a.latent >> 7;
  uint e_k[16];
  uint p_k[16];
  float w_k[16];
  for (uint k = 0u; k < a.topk; ++k) {
    const uint pair = row * a.topk + k;
    e_k[k] = tids[pair];
    p_k[k] = a.bucketed ? where[pair] : pair;
    w_k[k] = tw[pair];
  }
  float v_reg[2][4];
  float ss = 0.0f;
  uint bi = 0u;
  for (uint blk = sg; blk < n_blocks; blk += 12u, ++bi) {
    const uint base = blk * 128u;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint k = 0u; k < a.topk; ++k) {
      const uint e = e_k[k];
      const uint pos = p_k[k];
      if (e >= a.experts || pos == 0xFFFFFFFFu) continue;
      const ulong s_off = ulong(pos) * a.latent + base;
      const float wk = w_k[k];
      for (uint j = 0u; j < 4u; ++j) {
        acc[j] = fma(wk, float(xp_out[s_off + lane + 32u * j]), acc[j]);
      }
    }
    for (uint j = 0u; j < 4u; ++j) {
      const float vf = float(bfloat(acc[j]));
      v_reg[bi][j] = vf;
      ss += vf * vf;
    }
  }
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint s = 0u; s < 12u; ++s) tot += part[s];
  const float rstd = rsqrt(tot / float(a.latent) + 1e-5f);
  bi = 0u;
  const ulong out_row = ulong(row) * a.latent;
  for (uint blk = sg; blk < n_blocks; blk += 12u, ++bi) {
    const uint base = blk * 128u;
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      lat_norm[out_row + col] = bfloat(v_reg[bi][j] * rstd * float(norm_w[col]));
    }
  }
}

// 4-SG (128 thr) FITQ 2.0 fused W1 finish -> mask padded cols (>= active_i) -> nc_clamped_relu2 -> W2 rot_in.
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_fq2_act_rot_in(
    const device float* sums_w1 [[buffer(0)]],
    const device NcExl3Expert* desc [[buffer(1)]],
    const device uint* tids [[buffer(2)]],
    const device uint* bucket_pairs [[buffer(3)]],
    device half* act_rot [[buffer(4)]],
    constant NcExl3MoeArgs& a [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint pos = tg.y;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (pos >= a.rows * a.topk) return;
  const uint pair = a.bucketed ? bucket_pairs[pos] : pos;
  const uint e = tids[pair];
  if (e >= a.experts) return;
  const device NcExl3Expert* d = desc + e;
  if (base >= d->padded_i) return;

  const ulong row_off = ulong(pos) * a.max_inter;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) v[j] = sums_w1[row_off + base + lane + 32u * j];
  nc_xp_fq2_finish(v, lane, reinterpret_cast<const device float*>(d->w1_svh), base);
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    float act = 0.0f;
    if (col < d->active_i) {
      const float x = float(bfloat(v[j]));
      act = float(bfloat(nc_clamped_relu2(x, a.clamp_scale)));
    }
    v[j] = act * float(d->w2_suh[col]);
  }
  nc_xp_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    act_rot[row_off + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
  }
}

// 4-SG (128 thr) FITQ 2.0 W2 finish -> BF16 xp_out[pos, L].
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_fq2_w2_out(
    const device float* sums_w2 [[buffer(0)]],
    const device NcExl3Expert* desc [[buffer(1)]],
    const device uint* tids [[buffer(2)]],
    const device uint* bucket_pairs [[buffer(3)]],
    device bfloat* xp_out [[buffer(4)]],
    constant NcExl3MoeArgs& a [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint pos = tg.y;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (pos >= a.rows * a.topk || base >= a.latent) return;
  const uint pair = a.bucketed ? bucket_pairs[pos] : pos;
  const uint e = tids[pair];
  if (e >= a.experts) return;
  const device NcExl3Expert* d = desc + e;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) v[j] = sums_w2[ulong(pos) * a.latent + base + lane + 32u * j];
  nc_xp_fq2_finish(v, lane, reinterpret_cast<const device float*>(d->w2_svh), base);
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    xp_out[ulong(pos) * a.latent + col] = bfloat(v[j]);
  }
}

// FITQ 2.0 fused W2 finish + top-k weighted combine + expert_norm RMSNorm -> lat_norm[rows, L].
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_fq2_w2_out_combine_norm(
    const device float* sums_w2 [[buffer(0)]],
    const device NcExl3Expert* desc [[buffer(1)]],
    const device uint* tids [[buffer(2)]],
    const device uint* where [[buffer(3)]],
    const device float* tw [[buffer(4)]],
    const device bfloat* norm_w [[buffer(5)]],
    device bfloat* lat_norm [[buffer(6)]],
    constant NcExl3MoeArgs& a [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  threadgroup float part[4];
  const uint n_blocks = a.latent >> 7;
  uint e_k[16];
  uint p_k[16];
  float w_k[16];
  for (uint k = 0u; k < a.topk; ++k) {
    const uint pair = row * a.topk + k;
    e_k[k] = tids[pair];
    p_k[k] = a.bucketed ? where[pair] : pair;
    w_k[k] = tw[pair];
  }
  float v_reg[4][4];
  float ss = 0.0f;
  uint bi = 0u;
  for (uint blk = sg; blk < n_blocks; blk += 4u, ++bi) {
    const uint base = blk * 128u;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint k = 0u; k < a.topk; ++k) {
      const uint e = e_k[k];
      const uint pos = p_k[k];
      if (e >= a.experts || pos == 0xFFFFFFFFu) continue;
      const device NcExl3Expert* d = desc + e;
      const ulong s_off = ulong(pos) * a.latent + base;
      float v[4];
      for (uint j = 0u; j < 4u; ++j) v[j] = sums_w2[s_off + lane + 32u * j];
      nc_xp_fq2_finish(v, lane, reinterpret_cast<const device float*>(d->w2_svh), base);
      const float wk = w_k[k];
      for (uint j = 0u; j < 4u; ++j) acc[j] = fma(wk, float(bfloat(v[j])), acc[j]);
    }
    for (uint j = 0u; j < 4u; ++j) {
      const float vf = float(bfloat(acc[j]));
      v_reg[bi][j] = vf;
      ss += vf * vf;
    }
  }
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1]) + (part[2] + part[3]);
  const float rstd = rsqrt(tot / float(a.latent) + 1e-5f);
  bi = 0u;
  const ulong out_row = ulong(row) * a.latent;
  for (uint blk = sg; blk < n_blocks; blk += 4u, ++bi) {
    const uint base = blk * 128u;
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      lat_norm[out_row + col] = bfloat(v_reg[bi][j] * rstd * float(norm_w[col]));
    }
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

inline short2 nc_xp_frag_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

struct NcXpRaw2 {
  uint a0, b0;
  uint2 a12, b12;
};

struct NcXpRaw1 {
  uint a0;
  uint2 a12;
};

struct NcXpRaw2K3 {
  uint a0, a1, a2;
  uint b0, b1, b2;
};

struct NcXpRaw1K3 {
  uint a0, a1, a2;
};

struct NcXpFq2Raw2 {
  uint2 a0, a1;
  uint2 b0, b1;
};

struct NcXpFq2Raw1 {
  uint2 a0, a1;
};

inline uint nc_xp_fq2_k0(uint t) {
  const uint lo = 0u - (t & 1u);
  const uint hi = 0u - ((t >> 1u) & 1u);
  const uint A = 0xA4B0A0D3u, B = 0x56A38BFBu, C = 0x67BC822Du, D = 0xED744423u;
  return A ^ (lo & (A ^ B)) ^ (hi & ((A ^ C) ^ (lo & (A ^ B ^ C ^ D))));
}

inline uint nc_xp_fq2_k1(uint t) {
  const uint lo = 0u - (t & 1u);
  const uint hi = 0u - ((t >> 1u) & 1u);
  const uint A = 0xCA260199u, B = 0xE0A3BAE7u, C = 0x30541CA5u, D = 0x6764AA37u;
  return A ^ (lo & (A ^ B)) ^ (hi & ((A ^ C) ^ (lo & (A ^ B ^ C ^ D))));
}

inline void nc_xp_fq2_k2p5_idx(uint hx, uint hy, thread uint& p0, thread uint& p1,
                               thread uint& rs, thread bool& turned0) {
  const uint t0 = 4u * hy + (hx >> 2u);
  const uint fb = (t0 * 10u + 618u) % 640u;
  const uint w0 = fb >> 5u;
  const uint w1 = (w0 + 1u == 20u) ? 0u : (w0 + 1u);
  const uint q0 = (w0 < 10u) ? (2u * w0) : (2u * (w0 - 10u) + 1u);
  const uint q1 = (w1 < 10u) ? (2u * w1) : (2u * (w1 - 10u) + 1u);
  p0 = q0 & ~1u;
  p1 = q1 & ~1u;
  turned0 = (q0 & 1u) != 0u;
  rs = 32u - (fb & 31u);
}

inline void nc_xp_fq2_pref2_k2p5(const device uint* t0, uint p0, uint p1, thread NcXpFq2Raw2& r) {
  const device uint* t1 = t0 + 20u;
  r.a0 = *(const device uint2*)(t0 + p0);
  r.a1 = *(const device uint2*)(t0 + p1);
  r.b0 = *(const device uint2*)(t1 + p0);
  r.b1 = *(const device uint2*)(t1 + p1);
}

inline void nc_xp_fq2_pref1_k2p5(const device uint* t0, uint p0, uint p1, thread NcXpFq2Raw1& r) {
  r.a0 = *(const device uint2*)(t0 + p0);
  r.a1 = *(const device uint2*)(t0 + p1);
}

template <typename R>
inline void nc_xp_fq2_unpack2_k2p5(NcXpFq2Raw2 r, uint rs, bool turned0, uint k0, uint k1, thread R& right) {
  const uint aw0_lo = turned0 ? r.a0.y : r.a0.x;
  const uint aw0_hi = turned0 ? r.a0.x : r.a0.y;
  const uint ax_lo = uint(as_type<ulong>(uint2(r.a1.x, aw0_lo)) >> rs);
  const uint ax_hi = uint(as_type<ulong>(uint2(r.a1.y, aw0_hi)) >> rs);
  const uint aA_lo = ax_lo * k0, aB_lo = ax_lo * k1;
  const uint aA_hi = ax_hi * k0, aB_hi = ax_hi * k1;
  const uint aq_lo = (aA_lo - 15u * ((aA_lo >> 4u) & 0x0F0F0F0Fu)) + (aB_lo & 0x0F0F0F0Fu);
  const uint aq_hi = (aA_hi - 15u * ((aA_hi >> 4u) & 0x0F0F0F0Fu)) + (aB_hi & 0x0F0F0F0Fu);
  const half4 ah0 = half4(as_type<uchar4>(aq_lo)) - half(22.5h);
  const half4 ah1 = half4(as_type<uchar4>(aq_hi)) - half(22.5h);

  const uint bw0_lo = turned0 ? r.b0.y : r.b0.x;
  const uint bw0_hi = turned0 ? r.b0.x : r.b0.y;
  const uint bx_lo = uint(as_type<ulong>(uint2(r.b1.x, bw0_lo)) >> rs);
  const uint bx_hi = uint(as_type<ulong>(uint2(r.b1.y, bw0_hi)) >> rs);
  const uint bA_lo = bx_lo * k0, bB_lo = bx_lo * k1;
  const uint bA_hi = bx_hi * k0, bB_hi = bx_hi * k1;
  const uint bq_lo = (bA_lo - 15u * ((bA_lo >> 4u) & 0x0F0F0F0Fu)) + (bB_lo & 0x0F0F0F0Fu);
  const uint bq_hi = (bA_hi - 15u * ((bA_hi >> 4u) & 0x0F0F0F0Fu)) + (bB_hi & 0x0F0F0F0Fu);
  const half4 bh0 = half4(as_type<uchar4>(bq_lo)) - half(22.5h);
  const half4 bh1 = half4(as_type<uchar4>(bq_hi)) - half(22.5h);

  right[0]  = ah0[0]; right[1]  = ah0[1]; right[2]  = ah0[2]; right[3]  = ah0[3];
  right[4]  = ah1[0]; right[5]  = ah1[1]; right[6]  = ah1[2]; right[7]  = ah1[3];
  right[8]  = bh0[0]; right[9]  = bh0[1]; right[10] = bh0[2]; right[11] = bh0[3];
  right[12] = bh1[0]; right[13] = bh1[1]; right[14] = bh1[2]; right[15] = bh1[3];
}

inline void nc_xp_fq2_unpack1_k2p5(NcXpFq2Raw1 r, uint rs, bool turned0, uint k0, uint k1, thread half (&w)[8]) {
  const uint aw0_lo = turned0 ? r.a0.y : r.a0.x;
  const uint aw0_hi = turned0 ? r.a0.x : r.a0.y;
  const uint ax_lo = uint(as_type<ulong>(uint2(r.a1.x, aw0_lo)) >> rs);
  const uint ax_hi = uint(as_type<ulong>(uint2(r.a1.y, aw0_hi)) >> rs);
  const uint aA_lo = ax_lo * k0, aB_lo = ax_lo * k1;
  const uint aA_hi = ax_hi * k0, aB_hi = ax_hi * k1;
  const uint aq_lo = (aA_lo - 15u * ((aA_lo >> 4u) & 0x0F0F0F0Fu)) + (aB_lo & 0x0F0F0F0Fu);
  const uint aq_hi = (aA_hi - 15u * ((aA_hi >> 4u) & 0x0F0F0F0Fu)) + (aB_hi & 0x0F0F0F0Fu);
  const half4 ah0 = half4(as_type<uchar4>(aq_lo)) - half(22.5h);
  const half4 ah1 = half4(as_type<uchar4>(aq_hi)) - half(22.5h);
  w[0] = ah0[0]; w[1] = ah0[1]; w[2] = ah0[2]; w[3] = ah0[3];
  w[4] = ah1[0]; w[5] = ah1[1]; w[6] = ah1[2]; w[7] = ah1[3];
}

inline void nc_xp_k3_idx(uint hx, uint hy, thread uint& s0, thread uint& s1, thread uint& s2, thread uint& rs) {
  const uint p0 = (4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3);
  const uint start0 = ((p0 >> 1) * 6u + 755u) % 768u;
  s0 = start0 >> 5;
  rs = 32u - (start0 & 31u);
  s1 = (s0 + 1u == 24u) ? 0u : (s0 + 1u);
  s2 = (s1 + 1u == 24u) ? 0u : (s1 + 1u);
}

inline void nc_xp_k3p5_idx(uint hx, uint hy, thread uint& s0, thread uint& s1, thread uint& s2, thread uint& rs) {
  const uint p0 = (4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3);
  const uint start0 = ((p0 >> 1) * 7u + 883u) % 896u;
  s0 = start0 >> 5;
  rs = 32u - (start0 & 31u);
  s1 = (s0 + 1u == 28u) ? 0u : (s0 + 1u);
  s2 = (s1 + 1u == 28u) ? 0u : (s1 + 1u);
}

inline void nc_xp_k2p5_idx(uint hx, uint hy, thread uint& s0, thread uint& s1, thread uint& s2, thread uint& rs) {
  const uint p0 = (4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3);
  const uint start0 = ((p0 >> 1) * 5u + 626u) % 640u;
  s0 = start0 >> 5;
  rs = 32u - (start0 & 31u);
  s1 = (s0 + 1u == 20u) ? 0u : (s0 + 1u);
  s2 = (s1 + 1u == 20u) ? 0u : (s1 + 1u);
}

inline void nc_xp_pref2_k3(const device uint* t0, uint s0, uint s1, uint s2, thread NcXpRaw2K3& r) {
  const device uint* t1 = t0 + 24u;
  r.a0 = t0[s0]; r.a1 = t0[s1]; r.a2 = t0[s2];
  r.b0 = t1[s0]; r.b1 = t1[s1]; r.b2 = t1[s2];
}

inline void nc_xp_pref2_k3p5(const device uint* t0, uint s0, uint s1, uint s2, thread NcXpRaw2K3& r) {
  const device uint* t1 = t0 + 28u;
  r.a0 = t0[s0]; r.a1 = t0[s1]; r.a2 = t0[s2];
  r.b0 = t1[s0]; r.b1 = t1[s1]; r.b2 = t1[s2];
}

inline void nc_xp_pref2_k2p5(const device uint* t0, uint s0, uint s1, uint s2, thread NcXpRaw2K3& r) {
  const device uint* t1 = t0 + 20u;
  r.a0 = t0[s0]; r.a1 = t0[s1]; r.a2 = t0[s2];
  r.b0 = t1[s0]; r.b1 = t1[s1]; r.b2 = t1[s2];
}

inline void nc_xp_pref1_k3(const device uint* t0, uint s0, uint s1, uint s2, thread NcXpRaw1K3& r) {
  r.a0 = t0[s0]; r.a1 = t0[s1]; r.a2 = t0[s2];
}

template <typename R>
inline void nc_xp_unpack2_k3(NcXpRaw2K3 r, uint rs, thread R& right) {
  const uint w0a = uint(as_type<ulong>(uint2(r.a1, r.a0)) >> rs);
  const uint w1a = uint(as_type<ulong>(uint2(r.a2, r.a1)) >> rs);
  const uint ua  = uint(as_type<ulong>(uint2(w1a, w0a)) >> 21u);
  const uint w0b = uint(as_type<ulong>(uint2(r.b1, r.b0)) >> rs);
  const uint w1b = uint(as_type<ulong>(uint2(r.b2, r.b1)) >> rs);
  const uint ub  = uint(as_type<ulong>(uint2(w1b, w0b)) >> 21u);
  right[0]  = nc_xp_mcg_half(ushort(w0a >> 16u)); right[1]  = nc_xp_mcg_half(ushort(w0a >> 13u));
  right[2]  = nc_xp_mcg_half(ushort(ua >> 3u));   right[3]  = nc_xp_mcg_half(ushort(ua));
  right[4]  = nc_xp_mcg_half(ushort(w0a >> 4u));  right[5]  = nc_xp_mcg_half(ushort(w0a >> 1u));
  right[6]  = nc_xp_mcg_half(ushort(w1a >> 12u)); right[7]  = nc_xp_mcg_half(ushort(w1a >> 9u));
  right[8]  = nc_xp_mcg_half(ushort(w0b >> 16u)); right[9]  = nc_xp_mcg_half(ushort(w0b >> 13u));
  right[10] = nc_xp_mcg_half(ushort(ub >> 3u));   right[11] = nc_xp_mcg_half(ushort(ub));
  right[12] = nc_xp_mcg_half(ushort(w0b >> 4u));  right[13] = nc_xp_mcg_half(ushort(w0b >> 1u));
  right[14] = nc_xp_mcg_half(ushort(w1b >> 12u)); right[15] = nc_xp_mcg_half(ushort(w1b >> 9u));
}

template <typename R>
inline void nc_xp_unpack2_k3p5(NcXpRaw2K3 r, uint rs, thread R& right) {
  half2 h;
  {
    const uint w0a = uint(as_type<ulong>(uint2(r.a1, r.a0)) >> rs);
    const uint w1a = uint(as_type<ulong>(uint2(r.a2, r.a1)) >> rs);
    const uint uaa = uint(as_type<ulong>(uint2(w1a, w0a)) >> 20u);
    const uint uab = uint(as_type<ulong>(uint2(w1a, w0a)) >> 30u);
    h = nc_xp_mul1_h2(uint(ushort(w0a >> 16u)), uint(ushort(w0a >> 12u))); right[0]  = h.x; right[1]  = h.y;
    h = nc_xp_mul1_h2(uint(ushort(uaa)),        uint(ushort(w1a >> 16u))); right[2]  = h.x; right[3]  = h.y;
    h = nc_xp_mul1_h2(uint(ushort(w0a >> 2u)),  uint(ushort(uab)));        right[4]  = h.x; right[5]  = h.y;
    h = nc_xp_mul1_h2(uint(ushort(w1a >> 6u)),  uint(ushort(w1a >> 2u)));  right[6]  = h.x; right[7]  = h.y;
  }
  {
    const uint w0b = uint(as_type<ulong>(uint2(r.b1, r.b0)) >> rs);
    const uint w1b = uint(as_type<ulong>(uint2(r.b2, r.b1)) >> rs);
    const uint uba = uint(as_type<ulong>(uint2(w1b, w0b)) >> 20u);
    const uint ubb = uint(as_type<ulong>(uint2(w1b, w0b)) >> 30u);
    h = nc_xp_mul1_h2(uint(ushort(w0b >> 16u)), uint(ushort(w0b >> 12u))); right[8]  = h.x; right[9]  = h.y;
    h = nc_xp_mul1_h2(uint(ushort(uba)),        uint(ushort(w1b >> 16u))); right[10] = h.x; right[11] = h.y;
    h = nc_xp_mul1_h2(uint(ushort(w0b >> 2u)),  uint(ushort(ubb)));        right[12] = h.x; right[13] = h.y;
    h = nc_xp_mul1_h2(uint(ushort(w1b >> 6u)),  uint(ushort(w1b >> 2u)));  right[14] = h.x; right[15] = h.y;
  }
}

inline void nc_xp_unpack1_k3(NcXpRaw1K3 r, uint rs, thread half (&w)[8]) {
  const uint w0a = uint(as_type<ulong>(uint2(r.a1, r.a0)) >> rs);
  const uint w1a = uint(as_type<ulong>(uint2(r.a2, r.a1)) >> rs);
  const uint ua  = uint(as_type<ulong>(uint2(w1a, w0a)) >> 21u);
  w[0] = nc_xp_mcg_half(ushort(w0a >> 16u)); w[1] = nc_xp_mcg_half(ushort(w0a >> 13u));
  w[2] = nc_xp_mcg_half(ushort(ua >> 3u));   w[3] = nc_xp_mcg_half(ushort(ua));
  w[4] = nc_xp_mcg_half(ushort(w0a >> 4u));  w[5] = nc_xp_mcg_half(ushort(w0a >> 1u));
  w[6] = nc_xp_mcg_half(ushort(w1a >> 12u)); w[7] = nc_xp_mcg_half(ushort(w1a >> 9u));
}

inline void nc_xp_unpack1_k3p5(NcXpRaw1K3 r, uint rs, thread half (&w)[8]) {
  const uint w0a = uint(as_type<ulong>(uint2(r.a1, r.a0)) >> rs);
  const uint w1a = uint(as_type<ulong>(uint2(r.a2, r.a1)) >> rs);
  const uint uaa = uint(as_type<ulong>(uint2(w1a, w0a)) >> 20u);
  const uint uab = uint(as_type<ulong>(uint2(w1a, w0a)) >> 30u);
  half2 h;
  h = nc_xp_mul1_h2(uint(ushort(w0a >> 16u)), uint(ushort(w0a >> 12u))); w[0] = h.x; w[1] = h.y;
  h = nc_xp_mul1_h2(uint(ushort(uaa)),        uint(ushort(w1a >> 16u))); w[2] = h.x; w[3] = h.y;
  h = nc_xp_mul1_h2(uint(ushort(w0a >> 2u)),  uint(ushort(uab)));        w[4] = h.x; w[5] = h.y;
  h = nc_xp_mul1_h2(uint(ushort(w1a >> 6u)),  uint(ushort(w1a >> 2u)));  w[6] = h.x; w[7] = h.y;
}

template <typename R>
inline void nc_xp_unpack2_k2p5(NcXpRaw2K3 r, uint rs, thread R& right) {
  const uint w0a = uint(as_type<ulong>(uint2(r.a1, r.a0)) >> rs);
  const uint w1a = uint(as_type<ulong>(uint2(r.a2, r.a1)) >> rs);
  const uint ua  = uint(as_type<ulong>(uint2(w1a, w0a)) >> 18u);
  const uint w0b = uint(as_type<ulong>(uint2(r.b1, r.b0)) >> rs);
  const uint w1b = uint(as_type<ulong>(uint2(r.b2, r.b1)) >> rs);
  const uint ub  = uint(as_type<ulong>(uint2(w1b, w0b)) >> 18u);
  half2 h;
  h = nc_xp_mul1_h2(uint(ushort(w0a >> 16u)), uint(ushort(w0a >> 13u))); right[0]  = h.x; right[1]  = h.y;
  h = nc_xp_mul1_h2(uint(ushort(ua >> 10u)),  uint(ushort(ua >> 7u)));   right[2]  = h.x; right[3]  = h.y;
  h = nc_xp_mul1_h2(uint(ushort(w0a >> 6u)),  uint(ushort(w0a >> 3u)));  right[4]  = h.x; right[5]  = h.y;
  h = nc_xp_mul1_h2(uint(ushort(ua)),         uint(ushort(w1a >> 15u))); right[6]  = h.x; right[7]  = h.y;
  h = nc_xp_mul1_h2(uint(ushort(w0b >> 16u)), uint(ushort(w0b >> 13u))); right[8]  = h.x; right[9]  = h.y;
  h = nc_xp_mul1_h2(uint(ushort(ub >> 10u)),  uint(ushort(ub >> 7u)));   right[10] = h.x; right[11] = h.y;
  h = nc_xp_mul1_h2(uint(ushort(w0b >> 6u)),  uint(ushort(w0b >> 3u)));  right[12] = h.x; right[13] = h.y;
  h = nc_xp_mul1_h2(uint(ushort(ub)),         uint(ushort(w1b >> 15u))); right[14] = h.x; right[15] = h.y;
}

inline void nc_xp_unpack1_k2p5(NcXpRaw1K3 r, uint rs, thread half (&w)[8]) {
  const uint w0a = uint(as_type<ulong>(uint2(r.a1, r.a0)) >> rs);
  const uint w1a = uint(as_type<ulong>(uint2(r.a2, r.a1)) >> rs);
  const uint ua  = uint(as_type<ulong>(uint2(w1a, w0a)) >> 18u);
  half2 h;
  h = nc_xp_mul1_h2(uint(ushort(w0a >> 16u)), uint(ushort(w0a >> 13u))); w[0] = h.x; w[1] = h.y;
  h = nc_xp_mul1_h2(uint(ushort(ua >> 10u)),  uint(ushort(ua >> 7u)));   w[2] = h.x; w[3] = h.y;
  h = nc_xp_mul1_h2(uint(ushort(w0a >> 6u)),  uint(ushort(w0a >> 3u)));  w[4] = h.x; w[5] = h.y;
  h = nc_xp_mul1_h2(uint(ushort(ua)),         uint(ushort(w1a >> 15u))); w[6] = h.x; w[7] = h.y;
}

inline void nc_xp_pref2(const device uint* t0, uint s0, uint s1, thread NcXpRaw2& r) {
  const device uint* t1 = t0 + 32u;
  r.a0 = t0[s0];
  r.a12 = *(const device uint2*)(t0 + s1);
  r.b0 = t1[s0];
  r.b12 = *(const device uint2*)(t1 + s1);
}

inline void nc_xp_pref1(const device uint* t0, uint s0, uint s1, thread NcXpRaw1& r) {
  r.a0 = t0[s0];
  r.a12 = *(const device uint2*)(t0 + s1);
}

template <typename R>
inline void nc_xp_unpack2(NcXpRaw2 r, uint sl, thread R& right) {
  const uint a0 = r.a0, a1 = r.a12.x, a2 = r.a12.y;
  const uint b0 = r.b0, b1 = r.b12.x, b2 = r.b12.y;
  const uint sh_d = 24u - sl, sh_dl = 8u + sl, sh_e = 12u - sl, sh_f = 8u - sl;
  const uint u0 = (a0 << sh_dl) | (a1 >> sh_d);
  const uint u1 = (a1 << sh_dl) | (a2 >> sh_d);
  const uint v0 = (b0 << sh_dl) | (b1 >> sh_d);
  const uint v1 = (b1 << sh_dl) | (b2 >> sh_d);
  right[0]  = nc_xp_mcg_half(ushort(u0 >> 4u)); right[1]  = nc_xp_mcg_half(ushort(u0));
  right[4]  = nc_xp_mcg_half(ushort(a1 >> sh_e)); right[5]  = nc_xp_mcg_half(ushort(a1 >> sh_f));
  right[2]  = nc_xp_mcg_half(ushort(u1 >> 4u)); right[3]  = nc_xp_mcg_half(ushort(u1));
  right[6]  = nc_xp_mcg_half(ushort(a2 >> sh_e)); right[7]  = nc_xp_mcg_half(ushort(a2 >> sh_f));
  right[8]  = nc_xp_mcg_half(ushort(v0 >> 4u)); right[9]  = nc_xp_mcg_half(ushort(v0));
  right[12] = nc_xp_mcg_half(ushort(b1 >> sh_e)); right[13] = nc_xp_mcg_half(ushort(b1 >> sh_f));
  right[10] = nc_xp_mcg_half(ushort(v1 >> 4u)); right[11] = nc_xp_mcg_half(ushort(v1));
  right[14] = nc_xp_mcg_half(ushort(b2 >> sh_e)); right[15] = nc_xp_mcg_half(ushort(b2 >> sh_f));
}

inline void nc_xp_unpack1(NcXpRaw1 r, uint sl, thread half (&w)[8]) {
  const uint a0 = r.a0, a1 = r.a12.x, a2 = r.a12.y;
  const uint sh_d = 24u - sl, sh_dl = 8u + sl, sh_e = 12u - sl, sh_f = 8u - sl;
  const uint u0 = (a0 << sh_dl) | (a1 >> sh_d);
  const uint u1 = (a1 << sh_dl) | (a2 >> sh_d);
  w[0] = nc_xp_mcg_half(ushort(u0 >> 4u)); w[1] = nc_xp_mcg_half(ushort(u0));
  w[4] = nc_xp_mcg_half(ushort(a1 >> sh_e)); w[5] = nc_xp_mcg_half(ushort(a1 >> sh_f));
  w[2] = nc_xp_mcg_half(ushort(u1 >> 4u)); w[3] = nc_xp_mcg_half(ushort(u1));
  w[6] = nc_xp_mcg_half(ushort(a2 >> sh_e)); w[7] = nc_xp_mcg_half(ushort(a2 >> sh_f));
}

// Decode / verify MoE EXL3 NAX matmul (IS_W1: K=latent, N=padded_i, SK=4; !IS_W1: K=padded_i, N=latent, SK=8).
// Identical K-split between MAX_M=1 and MAX_M=8/16 guarantees 0-ULP speculative verify parity!
template <uint K2, bool IS_W1, uint SK, uint MAX_M>
inline void nc_xp_exl3_dec_impl(
    const device half* X,
    const device NcExl3Expert* desc,
    const device uint* tids,
    const device NcExl3Bucket* buckets,
    const device uint* bucket_count,
    device float* sums,
    uint x_stride,
    uint out_stride,
    uint latent,
    uint num_experts,
    uint tg_x,
    uint tg_y,
    ushort sg,
    ushort lane,
    threadgroup float* part) {
  constexpr ulong PAIR_B = (K2 == 125u) ? 160ul : (ulong(K2) * 32ul);
  constexpr bool BUCKETED = (MAX_M > 1u);
  uint expert = 0u, b_off = 0u, count = 1u;
  if constexpr (BUCKETED) {
    if (tg_y >= bucket_count[0]) return;
    const NcExl3Bucket b = buckets[tg_y];
    expert = b.expert; b_off = b.offset; count = b.count;
  } else {
    expert = tids[tg_y];
    if (expert >= num_experts) return;
    b_off = tg_y;
  }
  const device NcExl3Expert* d = desc + expert;
  const uint w0 = 32u * tg_x;
  const uint n_limit = IS_W1 ? d->padded_i : latent;
  if (w0 >= n_limit) return;

  const uint k_tiles = (IS_W1 ? latent : d->padded_i) >> 4;
  const uint kt0 = (k_tiles * uint(sg)) / SK;
  const uint kt1 = (k_tiles * (uint(sg) + 1u)) / SK;
  const uint steps = kt1 - kt0;
  const short2 home = nc_xp_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  uint s0 = (4u * hy + 2u * (uint(lane) & 1u) + 31u) & 31u;
  uint s1 = (s0 + 1u) & 31u;
  uint s2 = 0u, rs = 0u;
  bool turned0 = false;
  const uint fq_k0 = nc_xp_fq2_k0(hx >> 2u);
  const uint fq_k1 = nc_xp_fq2_k1(hx >> 2u);
  const uint sl = uint(lane) & 8u;
  if constexpr (K2 == 5u) nc_xp_k2p5_idx(hx, hy, s0, s1, s2, rs);
  else if constexpr (K2 == 6u) nc_xp_k3_idx(hx, hy, s0, s1, s2, rs);
  else if constexpr (K2 == 7u) nc_xp_k3p5_idx(hx, hy, s0, s1, s2, rs);
  else if constexpr (K2 == 125u) nc_xp_fq2_k2p5_idx(hx, hy, s0, s1, rs, turned0);

  const device uchar* base_tr = IS_W1 ? d->w1_trellis : d->w2_trellis;
  const ulong n_stride = IS_W1 ? d->w1_n_stride : d->w2_n_stride;
  const device uchar* r0 = base_tr + ulong(tg_x) * n_stride + ulong(kt0) * PAIR_B;

  constexpr bool HAS_HI = (MAX_M > 8u);
  constexpr bool HAS_32 = (MAX_M > 16u);
  const bool live0 = BUCKETED ? (hy < count) : (hy == 0u);
  const bool live1 = HAS_HI && ((hy + 8u) < count);
  const bool live2 = HAS_32 && ((hy + 16u) < count);
  const bool live3 = HAS_32 && ((hy + 24u) < count);
  const uint xr0 = (!BUCKETED && IS_W1) ? 0u : (b_off + (live0 ? hy : 0u));
  const uint xr1 = b_off + (live1 ? (hy + 8u) : 0u);
  const uint xr2 = b_off + (live2 ? (hy + 16u) : 0u);
  const uint xr3 = b_off + (live3 ? (hy + 24u) : 0u);
  const device half* x0 = X + ulong(xr0) * x_stride + hx + 16u * kt0;
  const device half* x1 = X + ulong(xr1) * x_stride + hx + 16u * kt0;
  const device half* x2 = X + ulong(xr2) * x_stride + hx + 16u * kt0;
  const device half* x3 = X + ulong(xr3) * x_stride + hx + 16u * kt0;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) { acc[e] = 0.0f; if constexpr (HAS_32) acc1[e] = 0.0f; }
  if constexpr (!HAS_HI) { left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0); }

  NcXpRaw2 cur_raw;
  NcXpRaw2K3 cur_raw3;
  NcXpFq2Raw2 cur_fq;
  if (steps > 0u) {
    if constexpr (K2 == 5u) nc_xp_pref2_k2p5(reinterpret_cast<const device uint*>(r0), s0, s1, s2, cur_raw3);
    else if constexpr (K2 == 6u) nc_xp_pref2_k3(reinterpret_cast<const device uint*>(r0), s0, s1, s2, cur_raw3);
    else if constexpr (K2 == 7u) nc_xp_pref2_k3p5(reinterpret_cast<const device uint*>(r0), s0, s1, s2, cur_raw3);
    else if constexpr (K2 == 125u) nc_xp_fq2_pref2_k2p5(reinterpret_cast<const device uint*>(r0), s0, s1, cur_fq);
    else nc_xp_pref2(reinterpret_cast<const device uint*>(r0), s0, s1, cur_raw);
    r0 += PAIR_B;
  }
  for (uint step = 0u; step < steps; ++step) {
    NcXpRaw2 nxt_raw;
    NcXpRaw2K3 nxt_raw3;
    NcXpFq2Raw2 nxt_fq;
    if (step + 1u < steps) {
      if constexpr (K2 == 5u) nc_xp_pref2_k2p5(reinterpret_cast<const device uint*>(r0), s0, s1, s2, nxt_raw3);
      else if constexpr (K2 == 6u) nc_xp_pref2_k3(reinterpret_cast<const device uint*>(r0), s0, s1, s2, nxt_raw3);
      else if constexpr (K2 == 7u) nc_xp_pref2_k3p5(reinterpret_cast<const device uint*>(r0), s0, s1, s2, nxt_raw3);
      else if constexpr (K2 == 125u) nc_xp_fq2_pref2_k2p5(reinterpret_cast<const device uint*>(r0), s0, s1, nxt_fq);
      else nc_xp_pref2(reinterpret_cast<const device uint*>(r0), s0, s1, nxt_raw);
      r0 += PAIR_B;
    }
    const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
    x0 += 16u;
    if constexpr (HAS_HI) {
      const half4 lx1 = live1 ? *(const device half4*)x1 : half4(half(0.0));
      x1 += 16u;
      left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
    }
    if constexpr (K2 == 5u) nc_xp_unpack2_k2p5(cur_raw3, rs, right);
    else if constexpr (K2 == 6u) nc_xp_unpack2_k3(cur_raw3, rs, right);
    else if constexpr (K2 == 7u) nc_xp_unpack2_k3p5(cur_raw3, rs, right);
    else if constexpr (K2 == 125u) nc_xp_fq2_unpack2_k2p5(cur_fq, rs, turned0, fq_k0, fq_k1, right);
    else nc_xp_unpack2(cur_raw, sl, right);
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    op.run(left, right, acc);
    if constexpr (HAS_32) {
      if (count > 16u) {
        const half4 lx2 = live2 ? *(const device half4*)x2 : half4(half(0.0));
        const half4 lx3 = live3 ? *(const device half4*)x3 : half4(half(0.0));
        x2 += 16u; x3 += 16u;
        left[0] = lx2[0]; left[1] = lx2[1]; left[2] = lx2[2]; left[3] = lx2[3];
        left[4] = lx3[0]; left[5] = lx3[1]; left[6] = lx3[2]; left[7] = lx3[3];
        op.run(left, right, acc1);
      }
    }
    if constexpr (K2 == 5u || K2 == 6u || K2 == 7u) cur_raw3 = nxt_raw3;
    else if constexpr (K2 == 125u) cur_fq = nxt_fq;
    else cur_raw = nxt_raw;
  }

  constexpr uint PM = HAS_32 ? 16u : MAX_M;
  if (live0) {
    const uint b = (uint(sg) * PM + hy) * 32u + hx;
    for (short e = 0; e < 4; ++e) {
      part[b + uint(e)] = acc[e];
      part[b + 16u + uint(e)] = acc[8 + e];
    }
  }
  if constexpr (HAS_HI) if (live1) {
    const uint b1 = (uint(sg) * PM + hy + 8u) * 32u + hx;
    for (short e = 0; e < 4; ++e) {
      part[b1 + uint(e)] = acc[4 + e];
      part[b1 + 16u + uint(e)] = acc[12 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if constexpr (BUCKETED) {
    const uint c_lo = min(count, 16u);
    for (uint r = uint(sg); r < c_lo; r += SK) {
      float v = part[r * 32u + lane];
      #pragma unroll
      for (uint o = 1u; o < SK; ++o) v += part[(o * PM + r) * 32u + lane];
      sums[ulong(b_off + r) * out_stride + w0 + lane] = v;
    }
    if constexpr (HAS_32) {
      if (count > 16u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live2) {
          const uint b2 = (uint(sg) * 16u + hy) * 32u + hx;
          for (short e = 0; e < 4; ++e) {
            part[b2 + uint(e)] = acc1[e];
            part[b2 + 16u + uint(e)] = acc1[8 + e];
          }
        }
        if (live3) {
          const uint b3 = (uint(sg) * 16u + hy + 8u) * 32u + hx;
          for (short e = 0; e < 4; ++e) {
            part[b3 + uint(e)] = acc1[4 + e];
            part[b3 + 16u + uint(e)] = acc1[12 + e];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c_hi = count - 16u;
        for (uint r = uint(sg); r < c_hi; r += SK) {
          float v = part[r * 32u + lane];
          #pragma unroll
          for (uint o = 1u; o < SK; ++o) v += part[(o * 16u + r) * 32u + lane];
          sums[ulong(b_off + 16u + r) * out_stride + w0 + lane] = v;
        }
      }
    }
  } else if (sg == 0u) {
    float v = part[lane];
    #pragma unroll
    for (uint o = 1u; o < SK; ++o) v += part[o * 32u + lane];
    sums[ulong(tg_y) * out_stride + w0 + lane] = v;
  }
}

// Fused 128-col MoE EXL3 W1 decode/verify (4 N-SGs x 2 K-splits = 8 SGs = 256 thr):
// Computes W1 + FWHT128 + active_i mask + clamped_relu2 + w2_suh + FWHT128 -> act_rot directly!
// Eliminates xp_act kernel, 36 barriers, and ALL sums_w1 DRAM traffic; 0-ULP identical across m1/m8/m16/m32!
template <uint K2, uint MAX_M>
inline void nc_xp_exl3_w1_act_dec_impl(
    const device half* X,
    const device NcExl3Expert* desc,
    const device uint* tids,
    const device NcExl3Bucket* buckets,
    const device uint* bucket_count,
    device half* act_rot,
    constant NcExl3MoeArgs& a,
    uint tg_x,
    uint tg_y,
    ushort sg,
    ushort lane,
    threadgroup float* stage) {
  constexpr ulong PAIR_B = (K2 == 125u) ? 160ul : (ulong(K2) * 32ul);
  constexpr bool BUCKETED = (MAX_M > 1u);
  uint expert = 0u, b_off = 0u, count = 1u;
  if constexpr (BUCKETED) {
    if (tg_y >= bucket_count[0]) return;
    const NcExl3Bucket b = buckets[tg_y];
    expert = b.expert; b_off = b.offset; count = b.count;
  } else {
    expert = tids[tg_y];
    if (expert >= a.experts) return;
    b_off = tg_y;
  }
  const device NcExl3Expert* d = desc + expert;
  const uint base128 = tg_x * 128u;
  if (base128 >= d->padded_i) return;

  const uint sg_k = uint(sg) >> 2;
  const uint sg_n = uint(sg) & 3u;
  const uint pair_n = tg_x * 4u + sg_n;
  const uint w0 = pair_n * 32u;
  const bool active_n = (w0 < d->padded_i);

  const uint k_tiles = a.latent >> 4;
  const uint kt0 = (k_tiles * sg_k) >> 1;
  const uint kt1 = (k_tiles * (sg_k + 1u)) >> 1;
  const uint steps = kt1 - kt0;
  const short2 home = nc_xp_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  uint s0 = (4u * hy + 2u * (uint(lane) & 1u) + 31u) & 31u;
  uint s1 = (s0 + 1u) & 31u;
  uint s2 = 0u, rs = 0u;
  bool turned0 = false;
  const uint fq_k0 = nc_xp_fq2_k0(hx >> 2u);
  const uint fq_k1 = nc_xp_fq2_k1(hx >> 2u);
  const uint sl = uint(lane) & 8u;
  if constexpr (K2 == 5u) nc_xp_k2p5_idx(hx, hy, s0, s1, s2, rs);
  else if constexpr (K2 == 6u) nc_xp_k3_idx(hx, hy, s0, s1, s2, rs);
  else if constexpr (K2 == 7u) nc_xp_k3p5_idx(hx, hy, s0, s1, s2, rs);
  else if constexpr (K2 == 125u) nc_xp_fq2_k2p5_idx(hx, hy, s0, s1, rs, turned0);

  const device uchar* r0 = active_n
      ? (d->w1_trellis + ulong(pair_n) * d->w1_n_stride + ulong(kt0) * PAIR_B)
      : d->w1_trellis;

  constexpr bool HAS_HI = (MAX_M > 8u);
  constexpr bool HAS_32 = (MAX_M > 16u);
  const bool live0 = BUCKETED ? (hy < count) : (hy == 0u);
  const bool live1 = HAS_HI && ((hy + 8u) < count);
  const bool live2 = HAS_32 && ((hy + 16u) < count);
  const bool live3 = HAS_32 && ((hy + 24u) < count);
  const uint xr0 = (!BUCKETED) ? 0u : (b_off + (live0 ? hy : 0u));
  const uint xr1 = b_off + (live1 ? (hy + 8u) : 0u);
  const uint xr2 = b_off + (live2 ? (hy + 16u) : 0u);
  const uint xr3 = b_off + (live3 ? (hy + 24u) : 0u);
  const device half* x0 = X + ulong(xr0) * a.latent + hx + 16u * kt0;
  const device half* x1 = X + ulong(xr1) * a.latent + hx + 16u * kt0;
  const device half* x2 = X + ulong(xr2) * a.latent + hx + 16u * kt0;
  const device half* x3 = X + ulong(xr3) * a.latent + hx + 16u * kt0;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) { acc0[e] = 0.0f; if constexpr (HAS_32) acc1[e] = 0.0f; }
  if constexpr (!HAS_HI) { left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0); }

  NcXpRaw2 cur_raw;
  NcXpRaw2K3 cur_raw3;
  NcXpFq2Raw2 cur_fq;
  if (steps > 0u && active_n) {
    if constexpr (K2 == 5u) nc_xp_pref2_k2p5(reinterpret_cast<const device uint*>(r0), s0, s1, s2, cur_raw3);
    else if constexpr (K2 == 6u) nc_xp_pref2_k3(reinterpret_cast<const device uint*>(r0), s0, s1, s2, cur_raw3);
    else if constexpr (K2 == 7u) nc_xp_pref2_k3p5(reinterpret_cast<const device uint*>(r0), s0, s1, s2, cur_raw3);
    else if constexpr (K2 == 125u) nc_xp_fq2_pref2_k2p5(reinterpret_cast<const device uint*>(r0), s0, s1, cur_fq);
    else nc_xp_pref2(reinterpret_cast<const device uint*>(r0), s0, s1, cur_raw);
    r0 += PAIR_B;
  }
  for (uint step = 0u; step < steps; ++step) {
    NcXpRaw2 nxt_raw;
    NcXpRaw2K3 nxt_raw3;
    NcXpFq2Raw2 nxt_fq;
    if (step + 1u < steps && active_n) {
      if constexpr (K2 == 5u) nc_xp_pref2_k2p5(reinterpret_cast<const device uint*>(r0), s0, s1, s2, nxt_raw3);
      else if constexpr (K2 == 6u) nc_xp_pref2_k3(reinterpret_cast<const device uint*>(r0), s0, s1, s2, nxt_raw3);
      else if constexpr (K2 == 7u) nc_xp_pref2_k3p5(reinterpret_cast<const device uint*>(r0), s0, s1, s2, nxt_raw3);
      else if constexpr (K2 == 125u) nc_xp_fq2_pref2_k2p5(reinterpret_cast<const device uint*>(r0), s0, s1, nxt_fq);
      else nc_xp_pref2(reinterpret_cast<const device uint*>(r0), s0, s1, nxt_raw);
      r0 += PAIR_B;
    }
    const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
    x0 += 16u;
    if constexpr (HAS_HI) {
      const half4 lx1 = live1 ? *(const device half4*)x1 : half4(half(0.0));
      x1 += 16u;
      left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
    }
    if (active_n) {
      if constexpr (K2 == 5u) nc_xp_unpack2_k2p5(cur_raw3, rs, right);
      else if constexpr (K2 == 6u) nc_xp_unpack2_k3(cur_raw3, rs, right);
      else if constexpr (K2 == 7u) nc_xp_unpack2_k3p5(cur_raw3, rs, right);
      else if constexpr (K2 == 125u) nc_xp_fq2_unpack2_k2p5(cur_fq, rs, turned0, fq_k0, fq_k1, right);
      else nc_xp_unpack2(cur_raw, sl, right);
    }
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    if (active_n) op.run(left, right, acc0);
    if constexpr (HAS_32) {
      if (count > 16u) {
        const half4 lx2 = live2 ? *(const device half4*)x2 : half4(half(0.0));
        const half4 lx3 = live3 ? *(const device half4*)x3 : half4(half(0.0));
        x2 += 16u; x3 += 16u;
        left[0] = lx2[0]; left[1] = lx2[1]; left[2] = lx2[2]; left[3] = lx2[3];
        left[4] = lx3[0]; left[5] = lx3[1]; left[6] = lx3[2]; left[7] = lx3[3];
        if (active_n) op.run(left, right, acc1);
      }
    }
    if constexpr (K2 == 5u || K2 == 6u || K2 == 7u) cur_raw3 = nxt_raw3;
    else if constexpr (K2 == 125u) cur_fq = nxt_fq;
    else cur_raw = nxt_raw;
  }

  const uint active_i = d->active_i;
  const device half* w1_svh = d->w1_svh;
  const device half* w2_suh = d->w2_suh;

  if constexpr (!BUCKETED) {
    if (active_n && hy == 0u) {
      threadgroup float* sp = stage + sg_k * 128u + sg_n * 32u + hx;
      *(threadgroup float4*)sp = float4(acc0[0], acc0[1], acc0[2], acc0[3]);
      *(threadgroup float4*)(sp + 16u) = float4(acc0[8], acc0[9], acc0[10], acc0[11]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      float v[4];
      for (uint j = 0u; j < 4u; ++j) {
        const uint c = uint(lane) + 32u * j;
        v[j] = stage[c] + stage[128u + c];
      }
      if constexpr (K2 == 125u) {
        nc_xp_fq2_finish(v, uint(lane), reinterpret_cast<const device float*>(w1_svh), base128);
      } else {
        nc_xp_fwht128(v, uint(lane));
      }
      for (uint j = 0u; j < 4u; ++j) {
        const uint col = base128 + uint(lane) + 32u * j;
        float act = 0.0f;
        if (col < active_i) {
          const float xv = (K2 == 125u) ? float(bfloat(v[j]))
                                        : float(bfloat((v[j] * 0.08838834764831845f) * float(w1_svh[col])));
          act = float(bfloat(nc_clamped_relu2(xv, a.clamp_scale)));
        }
        v[j] = act * float(w2_suh[col]);
      }
      nc_xp_fwht128(v, uint(lane));
      device half* ap = act_rot + ulong(b_off) * a.max_inter + base128 + uint(lane);
      for (uint j = 0u; j < 4u; ++j) {
        ap[32u * j] = half(v[j] * 0.08838834764831845f);
      }
    }
  } else {
    auto epilogue_8 = [&](uint r_off, const decltype(acc0)& cc, short lo_base, short hi_base) {
      if (active_n && (r_off + hy) < count) {
        threadgroup float* sp = stage + (sg_k * 8u + hy) * 128u + sg_n * 32u + hx;
        *(threadgroup float4*)sp = float4(cc[lo_base], cc[lo_base + 1], cc[lo_base + 2], cc[lo_base + 3]);
        *(threadgroup float4*)(sp + 16u) = float4(cc[hi_base], cc[hi_base + 1], cc[hi_base + 2], cc[hi_base + 3]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint row_in_b = r_off + uint(sg);
      if (row_in_b < count) {
        float v[4];
        threadgroup const float* rp0 = stage + uint(sg) * 128u + uint(lane);
        threadgroup const float* rp1 = rp0 + 8u * 128u;
        v[0] = rp0[0] + rp1[0]; v[1] = rp0[32] + rp1[32];
        v[2] = rp0[64] + rp1[64]; v[3] = rp0[96] + rp1[96];
        if constexpr (K2 == 125u) {
          nc_xp_fq2_finish(v, uint(lane), reinterpret_cast<const device float*>(w1_svh), base128);
        } else {
          nc_xp_fwht128(v, uint(lane));
        }
        for (uint j = 0u; j < 4u; ++j) {
          const uint col = base128 + uint(lane) + 32u * j;
          float act = 0.0f;
          if (col < active_i) {
            const float xv = (K2 == 125u) ? float(bfloat(v[j]))
                                          : float(bfloat((v[j] * 0.08838834764831845f) * float(w1_svh[col])));
            act = float(bfloat(nc_clamped_relu2(xv, a.clamp_scale)));
          }
          v[j] = act * float(w2_suh[col]);
        }
        nc_xp_fwht128(v, uint(lane));
        device half* ap = act_rot + ulong(b_off + row_in_b) * a.max_inter + base128 + uint(lane);
        for (uint j = 0u; j < 4u; ++j) {
          ap[32u * j] = half(v[j] * 0.08838834764831845f);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    };
    epilogue_8(0u, acc0, 0, 8);
    if constexpr (HAS_HI) {
      if (count > 8u) epilogue_8(8u, acc0, 4, 12);
    }
    if constexpr (HAS_32) {
      if (count > 16u) epilogue_8(16u, acc1, 0, 8);
      if (count > 24u) epilogue_8(24u, acc1, 4, 12);
    }
  }
}

#define NC_XP_EXL3_W1_ACT_DEC(NAME, K2, MAX_M, NP)                                           \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                              \
      const device half* X [[buffer(0)]],                                                    \
      const device NcExl3Expert* desc [[buffer(1)]],                                         \
      const device uint* tids [[buffer(2)]],                                                 \
      const device NcExl3Bucket* buckets [[buffer(3)]],                                      \
      const device uint* bucket_count [[buffer(4)]],                                         \
      device half* act_rot [[buffer(5)]],                                                    \
      constant NcExl3MoeArgs& a [[buffer(6)]],                                               \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      ushort sg [[simdgroup_index_in_threadgroup]],                                          \
      ushort lane [[thread_index_in_simdgroup]]) {                                           \
    threadgroup float stage[NP];                                                             \
    nc_xp_exl3_w1_act_dec_impl<K2, MAX_M>(X, desc, tids, buckets, bucket_count, act_rot,     \
        a, tg.x, tg.y, sg, lane, stage);                                                     \
  }

NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_w1_act_m1, 8u, 1u, 256u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_w1_act_m8, 8u, 8u, 2048u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_w1_act_m16, 8u, 16u, 2048u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_w1_act_m32, 8u, 32u, 2048u)

NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_k3p5_w1_act_m1, 7u, 1u, 256u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_k3p5_w1_act_m8, 7u, 8u, 2048u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_k3p5_w1_act_m16, 7u, 16u, 2048u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_k3p5_w1_act_m32, 7u, 32u, 2048u)

NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_k3_w1_act_m1, 6u, 1u, 256u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_k3_w1_act_m8, 6u, 8u, 2048u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_k3_w1_act_m16, 6u, 16u, 2048u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_k3_w1_act_m32, 6u, 32u, 2048u)

NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_k2p5_w1_act_m1, 5u, 1u, 256u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_k2p5_w1_act_m8, 5u, 8u, 2048u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_k2p5_w1_act_m16, 5u, 16u, 2048u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_exl3_k2p5_w1_act_m32, 5u, 32u, 2048u)

NC_XP_EXL3_W1_ACT_DEC(nc_xp_fq2_k2p5_w1_act_m1, 125u, 1u, 256u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_fq2_k2p5_w1_act_m8, 125u, 8u, 2048u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_fq2_k2p5_w1_act_m16, 125u, 16u, 2048u)
NC_XP_EXL3_W1_ACT_DEC(nc_xp_fq2_k2p5_w1_act_m32, 125u, 32u, 2048u)

#define NC_XP_EXL3_W1_DEC(NAME, K2, MAX_M, NP)                                               \
  [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                              \
      const device half* X [[buffer(0)]],                                                    \
      const device NcExl3Expert* desc [[buffer(1)]],                                         \
      const device uint* tids [[buffer(2)]],                                                 \
      const device NcExl3Bucket* buckets [[buffer(3)]],                                      \
      const device uint* bucket_count [[buffer(4)]],                                         \
      device float* sums [[buffer(5)]],                                                      \
      constant NcExl3MoeArgs& a [[buffer(6)]],                                               \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      ushort sg [[simdgroup_index_in_threadgroup]],                                          \
      ushort lane [[thread_index_in_simdgroup]]) {                                           \
    threadgroup float part[NP];                                                              \
    nc_xp_exl3_dec_impl<K2, true, 4u, MAX_M>(X, desc, tids, buckets, bucket_count, sums,     \
        a.latent, a.max_inter, a.latent, a.experts, tg.x, tg.y, sg, lane, part);             \
  }

#define NC_XP_EXL3_W2_DEC(NAME, K2, MAX_M, NP)                                               \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                              \
      const device half* X [[buffer(0)]],                                                    \
      const device NcExl3Expert* desc [[buffer(1)]],                                         \
      const device uint* tids [[buffer(2)]],                                                 \
      const device NcExl3Bucket* buckets [[buffer(3)]],                                      \
      const device uint* bucket_count [[buffer(4)]],                                         \
      device float* sums [[buffer(5)]],                                                      \
      constant NcExl3MoeArgs& a [[buffer(6)]],                                               \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      ushort sg [[simdgroup_index_in_threadgroup]],                                          \
      ushort lane [[thread_index_in_simdgroup]]) {                                           \
    threadgroup float part[NP];                                                              \
    nc_xp_exl3_dec_impl<K2, false, 8u, MAX_M>(X, desc, tids, buckets, bucket_count, sums,    \
        a.max_inter, a.latent, a.latent, a.experts, tg.x, tg.y, sg, lane, part);             \
  }

NC_XP_EXL3_W1_DEC(nc_xp_exl3_w1_m1, 8u, 1u, 128u)
NC_XP_EXL3_W1_DEC(nc_xp_exl3_w1_m8, 8u, 8u, 1024u)
NC_XP_EXL3_W1_DEC(nc_xp_exl3_w1_m16, 8u, 16u, 2048u)

NC_XP_EXL3_W2_DEC(nc_xp_exl3_w2_m1, 8u, 1u, 256u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_w2_m8, 8u, 8u, 2048u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_w2_m16, 8u, 16u, 4096u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_w2_m32, 8u, 32u, 4096u)

NC_XP_EXL3_W1_DEC(nc_xp_exl3_k3p5_w1_m1, 7u, 1u, 128u)
NC_XP_EXL3_W1_DEC(nc_xp_exl3_k3p5_w1_m8, 7u, 8u, 1024u)
NC_XP_EXL3_W1_DEC(nc_xp_exl3_k3p5_w1_m16, 7u, 16u, 2048u)

NC_XP_EXL3_W2_DEC(nc_xp_exl3_k3p5_w2_m1, 7u, 1u, 256u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_k3p5_w2_m8, 7u, 8u, 2048u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_k3p5_w2_m16, 7u, 16u, 4096u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_k3p5_w2_m32, 7u, 32u, 4096u)

NC_XP_EXL3_W1_DEC(nc_xp_exl3_k3_w1_m1, 6u, 1u, 128u)
NC_XP_EXL3_W1_DEC(nc_xp_exl3_k3_w1_m8, 6u, 8u, 1024u)
NC_XP_EXL3_W1_DEC(nc_xp_exl3_k3_w1_m16, 6u, 16u, 2048u)

NC_XP_EXL3_W2_DEC(nc_xp_exl3_k3_w2_m1, 6u, 1u, 256u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_k3_w2_m8, 6u, 8u, 2048u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_k3_w2_m16, 6u, 16u, 4096u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_k3_w2_m32, 6u, 32u, 4096u)

NC_XP_EXL3_W1_DEC(nc_xp_exl3_k2p5_w1_m1, 5u, 1u, 128u)
NC_XP_EXL3_W1_DEC(nc_xp_exl3_k2p5_w1_m8, 5u, 8u, 1024u)
NC_XP_EXL3_W1_DEC(nc_xp_exl3_k2p5_w1_m16, 5u, 16u, 2048u)

NC_XP_EXL3_W2_DEC(nc_xp_exl3_k2p5_w2_m1, 5u, 1u, 256u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_k2p5_w2_m8, 5u, 8u, 2048u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_k2p5_w2_m16, 5u, 16u, 4096u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_k2p5_w2_m32, 5u, 32u, 4096u)

NC_XP_EXL3_W1_DEC(nc_xp_fq2_k2p5_w1_m1, 125u, 1u, 128u)
NC_XP_EXL3_W1_DEC(nc_xp_fq2_k2p5_w1_m8, 125u, 8u, 1024u)
NC_XP_EXL3_W1_DEC(nc_xp_fq2_k2p5_w1_m16, 125u, 16u, 2048u)

NC_XP_EXL3_W2_DEC(nc_xp_fq2_k2p5_w2_m1, 125u, 1u, 256u)
NC_XP_EXL3_W2_DEC(nc_xp_fq2_k2p5_w2_m8, 125u, 8u, 2048u)
NC_XP_EXL3_W2_DEC(nc_xp_fq2_k2p5_w2_m16, 125u, 16u, 4096u)
NC_XP_EXL3_W2_DEC(nc_xp_fq2_k2p5_w2_m32, 125u, 32u, 4096u)

// 8-SG (2x4 SG) double-buffered M=128xN=128 grouped MoE EXL3 W1 prefill (16KB TG = 2 TGs/core!)
// with FUSED act_rot_in epilogue (reuses Xs 8KB as float stage[16][128]): eliminates 84.5GB sums_w1 DRAM traffic!
template <uint K2>
inline void nc_xp_exl3_w1_p128_act_impl(
    const device half* X,
    const device NcExl3Expert* desc,
    const device NcExl3Bucket* buckets,
    const device uint* bucket_count,
    device half* act_rot,
    constant NcExl3MoeArgs& a,
    uint2 tg,
    ushort sg,
    ushort lane,
    uint tid,
    threadgroup half* Xs,
    threadgroup half4* wt) {
  constexpr ulong TILE_B = (K2 == 125u) ? 80ul : (ulong(K2) * 16ul);
  constexpr ulong PAIR_B = (K2 == 125u) ? 160ul : (ulong(K2) * 32ul);
  constexpr uint XLD = 16u;

  if (tg.y >= bucket_count[0]) return;
  const NcExl3Bucket b = buckets[tg.y];
  const device NcExl3Expert* d = desc + b.expert;
  const uint n_limit = d->padded_i;
  const uint base128 = tg.x * 128u;
  if (base128 >= n_limit) return;

  const uint sg_m = uint(sg) >> 2;
  const uint sg_n = uint(sg) & 3u;
  const uint pair_n = tg.x * 4u + sg_n;
  const uint w0 = pair_n * 32u;
  const bool active_n = (w0 < n_limit);

  const uint b_off = b.offset, count = b.count;
  const uint nblk = a.latent >> 4;
  const device uchar* base_tr = d->w1_trellis;
  const ulong n_stride = d->w1_n_stride;

  const short2 home = nc_xp_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  uint s0 = (4u * hy + 2u * (uint(lane) & 1u) + 31u) & 31u;
  uint s1 = (s0 + 1u) & 31u;
  uint s2 = 0u, rs = 0u;
  bool turned0 = false;
  const uint fq_k0 = nc_xp_fq2_k0(hx >> 2u);
  const uint fq_k1 = nc_xp_fq2_k1(hx >> 2u);
  const uint sl = uint(lane) & 8u;
  if constexpr (K2 == 5u) nc_xp_k2p5_idx(hx, hy, s0, s1, s2, rs);
  else if constexpr (K2 == 6u) nc_xp_k3_idx(hx, hy, s0, s1, s2, rs);
  else if constexpr (K2 == 7u) nc_xp_k3p5_idx(hx, hy, s0, s1, s2, rs);
  else if constexpr (K2 == 125u) nc_xp_fq2_k2p5_idx(hx, hy, s0, s1, rs, turned0);

  const uint load_r = tid >> 1;
  const uint load_c = (tid & 1u) << 3;
  const bool load_ok = load_r < count;
  const device half* x_src = X + ulong(b_off + (load_ok ? load_r : 0u)) * a.latent + load_c;

  const device uchar* r0 = active_n
      ? (base_tr + ulong(pair_n) * n_stride + ulong(sg_m) * TILE_B)
      : base_tr;
  const uint wb_dec = sg_n * 128u + sg_m * 64u + uint(lane);
  const uint wb_rd = sg_n * 128u + uint(lane);

  const uint m_base = sg_m * 64u;
  const uint rem_rows = (m_base < count) ? (count - m_base) : 0u;
  const bool has_m0 = rem_rows > 0u;
  const bool has_m1 = rem_rows > 16u;
  const bool has_m2 = rem_rows > 32u;
  const bool has_m3 = rem_rows > 48u;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc2 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc3 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; acc2[e] = 0.0f; acc3[e] = 0.0f; }
  const half4 z = half4(half(0.0));

  auto load_x = [&](threadgroup half* Xb, uint step) {
    const uint k0 = step << 4;
    *(threadgroup half4*)(Xb + load_r * XLD + load_c) = load_ok ? *(const device half4*)(x_src + k0) : z;
    *(threadgroup half4*)(Xb + load_r * XLD + load_c + 4u) = load_ok ? *(const device half4*)(x_src + k0 + 4u) : z;
  };
  auto run_m = [&](threadgroup const half* Xb, uint mb, decltype(acc0)& cc) {
    const half4 lx0 = *(const threadgroup half4*)(Xb + (mb + hy) * XLD + hx);
    const half4 lx1 = *(const threadgroup half4*)(Xb + (mb + hy + 8u) * XLD + hx);
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
    op.run(left, right, cc);
  };

  if (nblk > 0u) {
    load_x(Xs, 0u);
    if (active_n) {
      half w[8];
      if constexpr (K2 == 5u || K2 == 6u || K2 == 7u) {
        NcXpRaw1K3 raw;
        nc_xp_pref1_k3(reinterpret_cast<const device uint*>(r0), s0, s1, s2, raw);
        r0 += PAIR_B;
        if constexpr (K2 == 5u) nc_xp_unpack1_k2p5(raw, rs, w);
        else if constexpr (K2 == 6u) nc_xp_unpack1_k3(raw, rs, w);
        else nc_xp_unpack1_k3p5(raw, rs, w);
      } else if constexpr (K2 == 125u) {
        NcXpFq2Raw1 raw;
        nc_xp_fq2_pref1_k2p5(reinterpret_cast<const device uint*>(r0), s0, s1, raw);
        r0 += PAIR_B;
        nc_xp_fq2_unpack1_k2p5(raw, rs, turned0, fq_k0, fq_k1, w);
      } else {
        NcXpRaw1 raw;
        nc_xp_pref1(reinterpret_cast<const device uint*>(r0), s0, s1, raw);
        r0 += PAIR_B;
        nc_xp_unpack1(raw, sl, w);
      }
      wt[wb_dec] = half4(w[0], w[1], w[2], w[3]);
      wt[wb_dec + 32u] = half4(w[4], w[5], w[6], w[7]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint step = 0u; step < nblk; ++step) {
    const uint cur = step & 1u, nxt = cur ^ 1u;
    const bool has_next = (step + 1u) < nblk;
    NcXpRaw1 raw_n;
    NcXpRaw1K3 raw_n3;
    NcXpFq2Raw1 raw_nf;
    if (has_next) {
      load_x(Xs + nxt * (128u * XLD), step + 1u);
      if (active_n) {
        if constexpr (K2 == 5u || K2 == 6u || K2 == 7u) nc_xp_pref1_k3(reinterpret_cast<const device uint*>(r0), s0, s1, s2, raw_n3);
        else if constexpr (K2 == 125u) nc_xp_fq2_pref1_k2p5(reinterpret_cast<const device uint*>(r0), s0, s1, raw_nf);
        else nc_xp_pref1(reinterpret_cast<const device uint*>(r0), s0, s1, raw_n);
        r0 += PAIR_B;
      }
    }
    threadgroup const half* Xcur = Xs + cur * (128u * XLD);
    threadgroup const half4* wtc = wt + cur * 512u;
    if (active_n && has_m0) {
      const half4 v0 = wtc[wb_rd], v1 = wtc[wb_rd + 32u], v2 = wtc[wb_rd + 64u], v3 = wtc[wb_rd + 96u];
      right[0] = v0[0]; right[1] = v0[1]; right[2] = v0[2]; right[3] = v0[3];
      right[4] = v1[0]; right[5] = v1[1]; right[6] = v1[2]; right[7] = v1[3];
      right[8] = v2[0]; right[9] = v2[1]; right[10] = v2[2]; right[11] = v2[3];
      right[12] = v3[0]; right[13] = v3[1]; right[14] = v3[2]; right[15] = v3[3];
      run_m(Xcur, m_base + 0u, acc0);
      if (has_m1) run_m(Xcur, m_base + 16u, acc1);
    }
    if (has_next && active_n) {
      half wn[8];
      if constexpr (K2 == 5u) nc_xp_unpack1_k2p5(raw_n3, rs, wn);
      else if constexpr (K2 == 6u) nc_xp_unpack1_k3(raw_n3, rs, wn);
      else if constexpr (K2 == 7u) nc_xp_unpack1_k3p5(raw_n3, rs, wn);
      else if constexpr (K2 == 125u) nc_xp_fq2_unpack1_k2p5(raw_nf, rs, turned0, fq_k0, fq_k1, wn);
      else nc_xp_unpack1(raw_n, sl, wn);
      wt[nxt * 512u + wb_dec] = half4(wn[0], wn[1], wn[2], wn[3]);
      wt[nxt * 512u + wb_dec + 32u] = half4(wn[4], wn[5], wn[6], wn[7]);
    }
    if (active_n) {
      if (has_m2) run_m(Xcur, m_base + 32u, acc2);
      if (has_m3) run_m(Xcur, m_base + 48u, acc3);
    }
    if (has_next) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Fused W1 rot_out -> mask(active_i) -> clamped_relu2 -> W2 rot_in -> act_rot (reuses Xs 8KB as 16x128 float).
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* stage = reinterpret_cast<threadgroup float*>(Xs);
  const uint active_i = d->active_i;
  const device half* w1_svh = d->w1_svh;
  const device half* w2_suh = d->w2_suh;
  auto epilogue_16 = [&](uint r_off, const decltype(acc0)& cc, short lo_base, short hi_base) {
    if (active_n && (m_base + r_off + hy) < count) {
      threadgroup float* sp = stage + (sg_m * 8u + hy) * 128u + sg_n * 32u + hx;
      *(threadgroup float4*)sp = float4(cc[lo_base], cc[lo_base + 1], cc[lo_base + 2], cc[lo_base + 3]);
      *(threadgroup float4*)(sp + 16u) = float4(cc[hi_base], cc[hi_base + 1], cc[hi_base + 2], cc[hi_base + 3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint half_i = 0u; half_i < 2u; ++half_i) {
      const uint row_in_b = half_i * 64u + r_off + uint(sg);
      if (row_in_b < count) {
        const uint s_idx = half_i * 8u + uint(sg);
        float v[4];
        threadgroup const float* rp = stage + s_idx * 128u + uint(lane);
        v[0] = rp[0]; v[1] = rp[32]; v[2] = rp[64]; v[3] = rp[96];
        if constexpr (K2 == 125u) {
          nc_xp_fq2_finish(v, uint(lane), reinterpret_cast<const device float*>(w1_svh), base128);
        } else {
          nc_xp_fwht128(v, uint(lane));
        }
        for (uint j = 0u; j < 4u; ++j) {
          const uint col = base128 + uint(lane) + 32u * j;
          float act = 0.0f;
          if (col < active_i) {
            const float xv = (K2 == 125u) ? float(bfloat(v[j]))
                                          : float(bfloat((v[j] * 0.08838834764831845f) * float(w1_svh[col])));
            act = float(bfloat(nc_clamped_relu2(xv, a.clamp_scale)));
          }
          v[j] = act * float(w2_suh[col]);
        }
        nc_xp_fwht128(v, uint(lane));
        device half* ap = act_rot + ulong(b_off + row_in_b) * a.max_inter + base128 + uint(lane);
        for (uint j = 0u; j < 4u; ++j) {
          ap[32u * j] = half(v[j] * 0.08838834764831845f);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  };

  epilogue_16(0u, acc0, 0, 8);
  if (count > 8u) epilogue_16(8u, acc0, 4, 12);
  if (count > 16u) epilogue_16(16u, acc1, 0, 8);
  if (count > 24u) epilogue_16(24u, acc1, 4, 12);
  if (count > 32u) epilogue_16(32u, acc2, 0, 8);
  if (count > 40u) epilogue_16(40u, acc2, 4, 12);
  if (count > 48u) epilogue_16(48u, acc3, 0, 8);
  if (count > 56u) epilogue_16(56u, acc3, 4, 12);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void nc_xp_exl3_w1_p128_act(
    const device half* X [[buffer(0)]],
    const device NcExl3Expert* desc [[buffer(1)]],
    const device NcExl3Bucket* buckets [[buffer(2)]],
    const device uint* bucket_count [[buffer(3)]],
    device half* act_rot [[buffer(4)]],
    constant NcExl3MoeArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half Xs[2u * 128u * 16u];
  threadgroup half4 wt[2u * 4u * 128u];
  nc_xp_exl3_w1_p128_act_impl<8u>(X, desc, buckets, bucket_count, act_rot, a, tg, sg, lane, tid, Xs, wt);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void nc_xp_exl3_k3p5_w1_p128_act(
    const device half* X [[buffer(0)]],
    const device NcExl3Expert* desc [[buffer(1)]],
    const device NcExl3Bucket* buckets [[buffer(2)]],
    const device uint* bucket_count [[buffer(3)]],
    device half* act_rot [[buffer(4)]],
    constant NcExl3MoeArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half Xs[2u * 128u * 16u];
  threadgroup half4 wt[2u * 4u * 128u];
  nc_xp_exl3_w1_p128_act_impl<7u>(X, desc, buckets, bucket_count, act_rot, a, tg, sg, lane, tid, Xs, wt);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void nc_xp_exl3_k3_w1_p128_act(
    const device half* X [[buffer(0)]],
    const device NcExl3Expert* desc [[buffer(1)]],
    const device NcExl3Bucket* buckets [[buffer(2)]],
    const device uint* bucket_count [[buffer(3)]],
    device half* act_rot [[buffer(4)]],
    constant NcExl3MoeArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half Xs[2u * 128u * 16u];
  threadgroup half4 wt[2u * 4u * 128u];
  nc_xp_exl3_w1_p128_act_impl<6u>(X, desc, buckets, bucket_count, act_rot, a, tg, sg, lane, tid, Xs, wt);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void nc_xp_exl3_k2p5_w1_p128_act(
    const device half* X [[buffer(0)]],
    const device NcExl3Expert* desc [[buffer(1)]],
    const device NcExl3Bucket* buckets [[buffer(2)]],
    const device uint* bucket_count [[buffer(3)]],
    device half* act_rot [[buffer(4)]],
    constant NcExl3MoeArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half Xs[2u * 128u * 16u];
  threadgroup half4 wt[2u * 4u * 128u];
  nc_xp_exl3_w1_p128_act_impl<5u>(X, desc, buckets, bucket_count, act_rot, a, tg, sg, lane, tid, Xs, wt);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void nc_xp_fq2_k2p5_w1_p128_act(
    const device half* X [[buffer(0)]],
    const device NcExl3Expert* desc [[buffer(1)]],
    const device NcExl3Bucket* buckets [[buffer(2)]],
    const device uint* bucket_count [[buffer(3)]],
    device half* act_rot [[buffer(4)]],
    constant NcExl3MoeArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half Xs[2u * 128u * 16u];
  threadgroup half4 wt[2u * 4u * 128u];
  nc_xp_exl3_w1_p128_act_impl<125u>(X, desc, buckets, bucket_count, act_rot, a, tg, sg, lane, tid, Xs, wt);
}

// 8-SG (2x4 SG) double-buffered M=128xN=128 grouped MoE EXL3 W2 prefill (16KB exact TG = 2 TGs/core!)
// Reads W2 weights 1.0x per bucket with 8x unpack reuse + fused FWHT128 * w2_svh -> bfloat xp_out!
template <uint K2>
inline void nc_xp_exl3_w2_p128_out_impl(
    const device half* X,
    const device NcExl3Expert* desc,
    const device NcExl3Bucket* buckets,
    const device uint* bucket_count,
    device bfloat* xp_out,
    constant NcExl3MoeArgs& a,
    uint2 tg,
    ushort sg,
    ushort lane,
    uint tid,
    threadgroup half* Xs,
    threadgroup half4* wt) {
  constexpr ulong TILE_B = (K2 == 125u) ? 80ul : (ulong(K2) * 16ul);
  constexpr ulong PAIR_B = (K2 == 125u) ? 160ul : (ulong(K2) * 32ul);
  constexpr uint XLD = 16u;

  if (tg.y >= bucket_count[0]) return;
  const NcExl3Bucket b = buckets[tg.y];
  const device NcExl3Expert* d = desc + b.expert;
  const uint base128 = tg.x * 128u;
  if (base128 >= a.latent) return;

  const uint sg_m = uint(sg) >> 2;
  const uint sg_n = uint(sg) & 3u;
  const uint pair_n = tg.x * 4u + sg_n;
  const uint w0 = pair_n * 32u;
  const bool active_n = (w0 < a.latent);

  const uint b_off = b.offset, count = b.count;
  const uint nblk = d->padded_i >> 4;
  const device uchar* base_tr = d->w2_trellis;
  const ulong n_stride = d->w2_n_stride;
  const device half* w2_svh = d->w2_svh;

  const short2 home = nc_xp_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  uint s0 = (4u * hy + 2u * (uint(lane) & 1u) + 31u) & 31u;
  uint s1 = (s0 + 1u) & 31u;
  uint s2 = 0u, rs = 0u;
  bool turned0 = false;
  const uint fq_k0 = nc_xp_fq2_k0(hx >> 2u);
  const uint fq_k1 = nc_xp_fq2_k1(hx >> 2u);
  const uint sl = uint(lane) & 8u;
  if constexpr (K2 == 5u) nc_xp_k2p5_idx(hx, hy, s0, s1, s2, rs);
  else if constexpr (K2 == 6u) nc_xp_k3_idx(hx, hy, s0, s1, s2, rs);
  else if constexpr (K2 == 7u) nc_xp_k3p5_idx(hx, hy, s0, s1, s2, rs);
  else if constexpr (K2 == 125u) nc_xp_fq2_k2p5_idx(hx, hy, s0, s1, rs, turned0);

  const uint load_r = tid >> 1;
  const uint load_c = (tid & 1u) << 3;
  const bool load_ok = load_r < count;
  const device half* x_src = X + ulong(b_off + (load_ok ? load_r : 0u)) * a.max_inter + load_c;

  const device uchar* r0 = active_n
      ? (base_tr + ulong(pair_n) * n_stride + ulong(sg_m) * TILE_B)
      : base_tr;
  const uint wb_dec = sg_n * 128u + sg_m * 64u + uint(lane);
  const uint wb_rd = sg_n * 128u + uint(lane);

  const uint m_base = sg_m * 64u;
  const uint rem_rows = (m_base < count) ? (count - m_base) : 0u;
  const bool has_m0 = rem_rows > 0u;
  const bool has_m1 = rem_rows > 16u;
  const bool has_m2 = rem_rows > 32u;
  const bool has_m3 = rem_rows > 48u;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc2 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc3 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; acc2[e] = 0.0f; acc3[e] = 0.0f; }
  const half4 z = half4(half(0.0));

  auto load_x = [&](threadgroup half* Xb, uint step) {
    const uint k0 = step << 4;
    *(threadgroup half4*)(Xb + load_r * XLD + load_c) = load_ok ? *(const device half4*)(x_src + k0) : z;
    *(threadgroup half4*)(Xb + load_r * XLD + load_c + 4u) = load_ok ? *(const device half4*)(x_src + k0 + 4u) : z;
  };
  auto run_m = [&](threadgroup const half* Xb, uint mb, decltype(acc0)& cc) {
    const half4 lx0 = *(const threadgroup half4*)(Xb + (mb + hy) * XLD + hx);
    const half4 lx1 = *(const threadgroup half4*)(Xb + (mb + hy + 8u) * XLD + hx);
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
    op.run(left, right, cc);
  };

  if (nblk > 0u) {
    load_x(Xs, 0u);
    if (active_n) {
      half w[8];
      if constexpr (K2 == 5u || K2 == 6u || K2 == 7u) {
        NcXpRaw1K3 raw;
        nc_xp_pref1_k3(reinterpret_cast<const device uint*>(r0), s0, s1, s2, raw);
        r0 += PAIR_B;
        if constexpr (K2 == 5u) nc_xp_unpack1_k2p5(raw, rs, w);
        else if constexpr (K2 == 6u) nc_xp_unpack1_k3(raw, rs, w);
        else nc_xp_unpack1_k3p5(raw, rs, w);
      } else if constexpr (K2 == 125u) {
        NcXpFq2Raw1 raw;
        nc_xp_fq2_pref1_k2p5(reinterpret_cast<const device uint*>(r0), s0, s1, raw);
        r0 += PAIR_B;
        nc_xp_fq2_unpack1_k2p5(raw, rs, turned0, fq_k0, fq_k1, w);
      } else {
        NcXpRaw1 raw;
        nc_xp_pref1(reinterpret_cast<const device uint*>(r0), s0, s1, raw);
        r0 += PAIR_B;
        nc_xp_unpack1(raw, sl, w);
      }
      wt[wb_dec] = half4(w[0], w[1], w[2], w[3]);
      wt[wb_dec + 32u] = half4(w[4], w[5], w[6], w[7]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint step = 0u; step < nblk; ++step) {
    const uint cur = step & 1u, nxt = cur ^ 1u;
    const bool has_next = (step + 1u) < nblk;
    NcXpRaw1 raw_n;
    NcXpRaw1K3 raw_n3;
    NcXpFq2Raw1 raw_nf;
    if (has_next) {
      load_x(Xs + nxt * (128u * XLD), step + 1u);
      if (active_n) {
        if constexpr (K2 == 5u || K2 == 6u || K2 == 7u) nc_xp_pref1_k3(reinterpret_cast<const device uint*>(r0), s0, s1, s2, raw_n3);
        else if constexpr (K2 == 125u) nc_xp_fq2_pref1_k2p5(reinterpret_cast<const device uint*>(r0), s0, s1, raw_nf);
        else nc_xp_pref1(reinterpret_cast<const device uint*>(r0), s0, s1, raw_n);
        r0 += PAIR_B;
      }
    }
    threadgroup const half* Xcur = Xs + cur * (128u * XLD);
    threadgroup const half4* wtc = wt + cur * 512u;
    if (active_n && has_m0) {
      const half4 v0 = wtc[wb_rd], v1 = wtc[wb_rd + 32u], v2 = wtc[wb_rd + 64u], v3 = wtc[wb_rd + 96u];
      right[0] = v0[0]; right[1] = v0[1]; right[2] = v0[2]; right[3] = v0[3];
      right[4] = v1[0]; right[5] = v1[1]; right[6] = v1[2]; right[7] = v1[3];
      right[8] = v2[0]; right[9] = v2[1]; right[10] = v2[2]; right[11] = v2[3];
      right[12] = v3[0]; right[13] = v3[1]; right[14] = v3[2]; right[15] = v3[3];
      run_m(Xcur, m_base + 0u, acc0);
      if (has_m1) run_m(Xcur, m_base + 16u, acc1);
    }
    if (has_next && active_n) {
      half wn[8];
      if constexpr (K2 == 5u) nc_xp_unpack1_k2p5(raw_n3, rs, wn);
      else if constexpr (K2 == 6u) nc_xp_unpack1_k3(raw_n3, rs, wn);
      else if constexpr (K2 == 7u) nc_xp_unpack1_k3p5(raw_n3, rs, wn);
      else if constexpr (K2 == 125u) nc_xp_fq2_unpack1_k2p5(raw_nf, rs, turned0, fq_k0, fq_k1, wn);
      else nc_xp_unpack1(raw_n, sl, wn);
      wt[nxt * 512u + wb_dec] = half4(wn[0], wn[1], wn[2], wn[3]);
      wt[nxt * 512u + wb_dec + 32u] = half4(wn[4], wn[5], wn[6], wn[7]);
    }
    if (active_n) {
      if (has_m2) run_m(Xcur, m_base + 32u, acc2);
      if (has_m3) run_m(Xcur, m_base + 48u, acc3);
    }
    if (has_next) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Fused FWHT128 * w2_svh -> bfloat xp_out reusing Xs (8192B == 16 rows x 128 floats).
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* stage = reinterpret_cast<threadgroup float*>(Xs);
  auto epilogue_16 = [&](uint r_off, const decltype(acc0)& cc, short lo_base, short hi_base) {
    if (active_n && (m_base + r_off + hy) < count) {
      threadgroup float* sp = stage + (sg_m * 8u + hy) * 128u + sg_n * 32u + hx;
      *(threadgroup float4*)sp = float4(cc[lo_base], cc[lo_base + 1], cc[lo_base + 2], cc[lo_base + 3]);
      *(threadgroup float4*)(sp + 16u) = float4(cc[hi_base], cc[hi_base + 1], cc[hi_base + 2], cc[hi_base + 3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint half_i = 0u; half_i < 2u; ++half_i) {
      const uint row_in_b = half_i * 64u + r_off + uint(sg);
      if (row_in_b < count) {
        const uint s_idx = half_i * 8u + uint(sg);
        float v[4];
        threadgroup const float* rp = stage + s_idx * 128u + uint(lane);
        v[0] = rp[0]; v[1] = rp[32]; v[2] = rp[64]; v[3] = rp[96];
        if constexpr (K2 == 125u) {
          nc_xp_fq2_finish(v, uint(lane), reinterpret_cast<const device float*>(w2_svh), base128);
        } else {
          nc_xp_fwht128(v, uint(lane));
        }
        device bfloat* op_out = xp_out + ulong(b_off + row_in_b) * a.latent + base128 + uint(lane);
        for (uint j = 0u; j < 4u; ++j) {
          const uint col = base128 + uint(lane) + 32u * j;
          op_out[32u * j] = (K2 == 125u) ? bfloat(v[j])
                                         : bfloat((v[j] * 0.08838834764831845f) * float(w2_svh[col]));
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  };

  epilogue_16(0u, acc0, 0, 8);
  if (count > 8u) epilogue_16(8u, acc0, 4, 12);
  if (count > 16u) epilogue_16(16u, acc1, 0, 8);
  if (count > 24u) epilogue_16(24u, acc1, 4, 12);
  if (count > 32u) epilogue_16(32u, acc2, 0, 8);
  if (count > 40u) epilogue_16(40u, acc2, 4, 12);
  if (count > 48u) epilogue_16(48u, acc3, 0, 8);
  if (count > 56u) epilogue_16(56u, acc3, 4, 12);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void nc_xp_exl3_w2_p128_out(
    const device half* X [[buffer(0)]],
    const device NcExl3Expert* desc [[buffer(1)]],
    const device NcExl3Bucket* buckets [[buffer(2)]],
    const device uint* bucket_count [[buffer(3)]],
    device bfloat* xp_out [[buffer(4)]],
    constant NcExl3MoeArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half Xs[2u * 128u * 16u];
  threadgroup half4 wt[2u * 4u * 128u];
  nc_xp_exl3_w2_p128_out_impl<8u>(X, desc, buckets, bucket_count, xp_out, a, tg, sg, lane, tid, Xs, wt);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void nc_xp_exl3_k3p5_w2_p128_out(
    const device half* X [[buffer(0)]],
    const device NcExl3Expert* desc [[buffer(1)]],
    const device NcExl3Bucket* buckets [[buffer(2)]],
    const device uint* bucket_count [[buffer(3)]],
    device bfloat* xp_out [[buffer(4)]],
    constant NcExl3MoeArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half Xs[2u * 128u * 16u];
  threadgroup half4 wt[2u * 4u * 128u];
  nc_xp_exl3_w2_p128_out_impl<7u>(X, desc, buckets, bucket_count, xp_out, a, tg, sg, lane, tid, Xs, wt);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void nc_xp_exl3_k3_w2_p128_out(
    const device half* X [[buffer(0)]],
    const device NcExl3Expert* desc [[buffer(1)]],
    const device NcExl3Bucket* buckets [[buffer(2)]],
    const device uint* bucket_count [[buffer(3)]],
    device bfloat* xp_out [[buffer(4)]],
    constant NcExl3MoeArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half Xs[2u * 128u * 16u];
  threadgroup half4 wt[2u * 4u * 128u];
  nc_xp_exl3_w2_p128_out_impl<6u>(X, desc, buckets, bucket_count, xp_out, a, tg, sg, lane, tid, Xs, wt);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void nc_xp_exl3_k2p5_w2_p128_out(
    const device half* X [[buffer(0)]],
    const device NcExl3Expert* desc [[buffer(1)]],
    const device NcExl3Bucket* buckets [[buffer(2)]],
    const device uint* bucket_count [[buffer(3)]],
    device bfloat* xp_out [[buffer(4)]],
    constant NcExl3MoeArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half Xs[2u * 128u * 16u];
  threadgroup half4 wt[2u * 4u * 128u];
  nc_xp_exl3_w2_p128_out_impl<5u>(X, desc, buckets, bucket_count, xp_out, a, tg, sg, lane, tid, Xs, wt);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void nc_xp_fq2_k2p5_w2_p128_out(
    const device half* X [[buffer(0)]],
    const device NcExl3Expert* desc [[buffer(1)]],
    const device NcExl3Bucket* buckets [[buffer(2)]],
    const device uint* bucket_count [[buffer(3)]],
    device bfloat* xp_out [[buffer(4)]],
    constant NcExl3MoeArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half Xs[2u * 128u * 16u];
  threadgroup half4 wt[2u * 4u * 128u];
  nc_xp_exl3_w2_p128_out_impl<125u>(X, desc, buckets, bucket_count, xp_out, a, tg, sg, lane, tid, Xs, wt);
}

#endif
