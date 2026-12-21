// NemoChonk Metal 4 NAX dead-neuron-pruned 4.0 bpw EXL3 (mcg) MoE kernels.
// Supports per-expert variable active_i / padded_i (multiple of 128), shared w1.suh per layer,
// 0-ULP parity between m1 decode and m8/m16 Tree-MTP verify, and bucketed p64 NAX prefill.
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

// Group active (row, slot) pairs by expert id into <=bmax buckets (bmax: 8 / 16 / 64) + indirect dispatch args.
// ind_args layout (uint4[4]):
//   [0]: W1 decode/verify (m8/m16): (max_inter/32, nb, 1)
//   [1]: W2 decode/verify (m8/m16): (latent/32, nb, 1)
//   [2]: W1 prefill (p64, 4 SGs=128 cols/TG): ((max_inter+127)/128, nb, 1)
//   [3]: W2 prefill (p64, 4 SGs=128 cols/TG): ((latent+127)/128, nb, 1)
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
  const uint bmax = (a.rows > 16u) ? 64u : ((a.rows > 8u) ? 16u : 8u);
  const uint bsh = (a.rows > 16u) ? 6u : ((a.rows > 8u) ? 4u : 3u);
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

// Fused W1 rot_out -> mask padded cols (>= active_i) -> nc_clamped_relu2 -> W2 rot_in -> FP16 act_rot.
// Operates on pos = tg.y in [0, rows*topk). When a.bucketed != 0, pair = bucket_pairs[pos]; else pair = pos.
[[kernel, max_total_threads_per_threadgroup(32)]] void nc_xp_exl3_act_rot_in(
    const device float* sums_w1 [[buffer(0)]],
    const device NcExl3Expert* desc [[buffer(1)]],
    const device uint* tids [[buffer(2)]],
    const device uint* bucket_pairs [[buffer(3)]],
    device half* act_rot [[buffer(4)]],
    constant NcExl3MoeArgs& a [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint pos = tg.y;
  const uint base = tg.x * 128u;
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

// W2 rot_out -> * w2_svh -> BF16 xp_out[pair, L] (unsorts from bucket order when a.bucketed != 0).
[[kernel, max_total_threads_per_threadgroup(32)]] void nc_xp_exl3_w2_out(
    const device float* sums_w2 [[buffer(0)]],
    const device NcExl3Expert* desc [[buffer(1)]],
    const device uint* tids [[buffer(2)]],
    const device uint* bucket_pairs [[buffer(3)]],
    device bfloat* xp_out [[buffer(4)]],
    constant NcExl3MoeArgs& a [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint pos = tg.y;
  const uint base = tg.x * 128u;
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

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

inline short2 nc_xp_frag_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

template <typename R>
inline void nc_xp_decode_4bpw_mcg(const device uint* t0, uint s0, uint s1, uint s2, uint sl, thread R& right) {
  const device uint* t1 = t0 + 32u;
  const uint a0 = t0[s0];
  const uint2 a12 = *(const device uint2*)(t0 + s1);
  const uint a1 = a12.x, a2 = a12.y;
  const uint b0 = t1[s0];
  const uint2 b12 = *(const device uint2*)(t1 + s1);
  const uint b1 = b12.x, b2 = b12.y;
  (void)s2;
  const uint sh_b = 28u - sl, sh_d = 24u - sl, sh_e = 12u - sl, sh_f = 8u - sl;
  auto ext = [](uint hi, uint lo, uint sh) -> ushort { return ushort(uint(as_type<ulong>(uint2(lo, hi)) >> sh)); };
  right[0]  = nc_xp_mcg_half(ext(a0, a1, sh_b)); right[1]  = nc_xp_mcg_half(ext(a0, a1, sh_d));
  right[4]  = nc_xp_mcg_half(ushort(a1 >> sh_e)); right[5]  = nc_xp_mcg_half(ushort(a1 >> sh_f));
  right[2]  = nc_xp_mcg_half(ext(a1, a2, sh_b)); right[3]  = nc_xp_mcg_half(ext(a1, a2, sh_d));
  right[6]  = nc_xp_mcg_half(ushort(a2 >> sh_e)); right[7]  = nc_xp_mcg_half(ushort(a2 >> sh_f));
  right[8]  = nc_xp_mcg_half(ext(b0, b1, sh_b)); right[9]  = nc_xp_mcg_half(ext(b0, b1, sh_d));
  right[12] = nc_xp_mcg_half(ushort(b1 >> sh_e)); right[13] = nc_xp_mcg_half(ushort(b1 >> sh_f));
  right[10] = nc_xp_mcg_half(ext(b1, b2, sh_b)); right[11] = nc_xp_mcg_half(ext(b1, b2, sh_d));
  right[14] = nc_xp_mcg_half(ushort(b2 >> sh_e)); right[15] = nc_xp_mcg_half(ushort(b2 >> sh_f));
}

// Decode / verify MoE EXL3 NAX matmul (IS_W1: K=latent, N=padded_i, SK=4; !IS_W1: K=padded_i, N=latent, SK=8).
// Identical K-split between MAX_M=1 and MAX_M=8/16 guarantees 0-ULP speculative verify parity!
template <bool IS_W1, uint SK, uint MAX_M>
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
  const uint s0 = (4u * hy + 2u * (uint(lane) & 1u) + 31u) & 31u;
  const uint s1 = (s0 + 1u) & 31u, s2 = (s0 + 2u) & 31u;
  const uint sl = uint(lane) & 8u;

  const device uchar* base_tr = IS_W1 ? d->w1_trellis : d->w2_trellis;
  const ulong n_stride = IS_W1 ? d->w1_n_stride : d->w2_n_stride;
  const device uchar* r0 = base_tr + ulong(tg_x) * n_stride + ulong(kt0) * 256ul;

  constexpr bool HAS_HI = (MAX_M > 8u);
  const bool live0 = BUCKETED ? (hy < count) : (hy == 0u);
  const bool live1 = HAS_HI && ((hy + 8u) < count);
  // For m1 W1, X is un-gathered lat_in_rot [1, L] so row index is always 0!
  // For m1 W2, X is act_rot [topk, max_inter] so row index is tg_y.
  // For bucketed m8/m16, X is bucket-sorted [pairs, x_stride] so row index is b_off + r.
  const uint xr0 = (!BUCKETED && IS_W1) ? 0u : (b_off + (live0 ? hy : 0u));
  const uint xr1 = b_off + (live1 ? (hy + 8u) : 0u);
  const device half* x0 = X + ulong(xr0) * x_stride + hx + 16u * kt0;
  const device half* x1 = X + ulong(xr1) * x_stride + hx + 16u * kt0;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
  if constexpr (!HAS_HI) { left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0); }

  for (uint step = 0u; step < steps; ++step) {
    const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
    x0 += 16u;
    if constexpr (HAS_HI) {
      const half4 lx1 = live1 ? *(const device half4*)x1 : half4(half(0.0));
      x1 += 16u;
      left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
    }
    nc_xp_decode_4bpw_mcg(reinterpret_cast<const device uint*>(r0), s0, s1, s2, sl, right);
    r0 += 256u;
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    op.run(left, right, acc);
  }

  if (live0) {
    const uint b = (uint(sg) * MAX_M + hy) * 32u + hx;
    for (short e = 0; e < 4; ++e) {
      part[b + uint(e)] = acc[e];
      part[b + 16u + uint(e)] = acc[8 + e];
    }
  }
  if constexpr (HAS_HI) if (live1) {
    const uint b1 = (uint(sg) * MAX_M + hy + 8u) * 32u + hx;
    for (short e = 0; e < 4; ++e) {
      part[b1 + uint(e)] = acc[4 + e];
      part[b1 + 16u + uint(e)] = acc[12 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if constexpr (BUCKETED) {
    for (uint r = uint(sg); r < count; r += SK) {
      float v = part[r * 32u + lane];
      #pragma unroll
      for (uint o = 1u; o < SK; ++o) v += part[(o * MAX_M + r) * 32u + lane];
      sums[ulong(b_off + r) * out_stride + w0 + lane] = v;
    }
  } else if (sg == 0u) {
    float v = part[lane];
    #pragma unroll
    for (uint o = 1u; o < SK; ++o) v += part[o * 32u + lane];
    sums[ulong(tg_y) * out_stride + w0 + lane] = v;
  }
}

#define NC_XP_EXL3_W1_DEC(NAME, MAX_M, NP)                                                   \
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
    nc_xp_exl3_dec_impl<true, 4u, MAX_M>(X, desc, tids, buckets, bucket_count, sums,         \
        a.latent, a.max_inter, a.latent, a.experts, tg.x, tg.y, sg, lane, part);             \
  }

#define NC_XP_EXL3_W2_DEC(NAME, MAX_M, NP)                                                   \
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
    nc_xp_exl3_dec_impl<false, 8u, MAX_M>(X, desc, tids, buckets, bucket_count, sums,        \
        a.max_inter, a.latent, a.latent, a.experts, tg.x, tg.y, sg, lane, part);             \
  }

NC_XP_EXL3_W1_DEC(nc_xp_exl3_w1_m1, 1u, 128u)
NC_XP_EXL3_W1_DEC(nc_xp_exl3_w1_m8, 8u, 1024u)
NC_XP_EXL3_W1_DEC(nc_xp_exl3_w1_m16, 16u, 2048u)

NC_XP_EXL3_W2_DEC(nc_xp_exl3_w2_m1, 1u, 256u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_w2_m8, 8u, 2048u)
NC_XP_EXL3_W2_DEC(nc_xp_exl3_w2_m16, 16u, 4096u)

// Prefill grouped EXL3 NAX matmul (bmax=64, 4 SGs = 128 N-cols/TG, double-buffered Xs[2][64][36]).
template <bool IS_W1>
static inline void nc_xp_exl3_p64_impl(
    const device half* X,
    const device NcExl3Expert* desc,
    const device NcExl3Bucket* buckets,
    const device uint* bucket_count,
    device float* sums,
    uint x_stride,
    uint out_stride,
    uint latent,
    uint tg_x,
    uint tg_y,
    ushort sg,
    ushort lane,
    uint tid,
    threadgroup half* Xs) {
  if (tg_y >= bucket_count[0]) return;
  const NcExl3Bucket b = buckets[tg_y];
  const device NcExl3Expert* d = desc + b.expert;
  const uint n_limit = IS_W1 ? d->padded_i : latent;
  if (tg_x * 128u >= n_limit) return;

  const uint tile_n = tg_x * 4u + uint(sg);
  const uint w0 = tile_n * 32u;
  const bool active_sg = w0 < n_limit;
  const uint b_off = b.offset, count = b.count;
  const uint k_tiles = (IS_W1 ? latent : d->padded_i) >> 4;
  constexpr uint XLD = 36u;

  const short2 home = nc_xp_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint s0 = (4u * hy + 2u * (uint(lane) & 1u) + 31u) & 31u;
  const uint s1 = (s0 + 1u) & 31u, s2 = (s0 + 2u) & 31u;
  const uint sl = uint(lane) & 8u;

  const device uchar* base_tr = IS_W1 ? d->w1_trellis : d->w2_trellis;
  const ulong n_stride = IS_W1 ? d->w1_n_stride : d->w2_n_stride;
  const device uchar* r0 = active_sg ? (base_tr + ulong(tile_n) * n_stride) : base_tr;
  const bool has_m1 = count > 16u, has_m2 = count > 32u, has_m3 = count > 48u;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc2 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc3 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; acc2[e] = 0.0f; acc3[e] = 0.0f; }

  auto run_m = [&](threadgroup half* Xb, uint mb, uint bk_off, decltype(acc0)& cc) {
    const half4 lx0 = *(const threadgroup half4*)(Xb + (mb + hy) * XLD + bk_off + hx);
    const half4 lx1 = *(const threadgroup half4*)(Xb + (mb + hy + 8u) * XLD + bk_off + hx);
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
    op.run(left, right, cc);
  };

  const uint load_r0 = tid >> 2, load_r1 = load_r0 + 32u, load_c = (tid & 3u) << 3;
  const bool load_ok0 = load_r0 < count, load_ok1 = load_r1 < count;
  const device half* x_base0 = X + ulong(b_off + (load_ok0 ? load_r0 : 0u)) * x_stride + load_c;
  const device half* x_base1 = X + ulong(b_off + (load_ok1 ? load_r1 : 0u)) * x_stride + load_c;
  auto load_x = [&](threadgroup half* Xb, uint step) {
    const uint k0 = step * 16u;
    const bool has_s1 = (step + 1u) < k_tiles;
    const bool k_ok = (has_s1 || load_c < 16u);
    *(threadgroup half4*)(Xb + load_r0 * XLD + load_c) = (load_ok0 && k_ok) ? *(const device half4*)(x_base0 + k0) : half4(half(0.0));
    *(threadgroup half4*)(Xb + load_r0 * XLD + load_c + 4u) = (load_ok0 && k_ok) ? *(const device half4*)(x_base0 + k0 + 4u) : half4(half(0.0));
    if (has_m2) {
      *(threadgroup half4*)(Xb + load_r1 * XLD + load_c) = (load_ok1 && k_ok) ? *(const device half4*)(x_base1 + k0) : half4(half(0.0));
      *(threadgroup half4*)(Xb + load_r1 * XLD + load_c + 4u) = (load_ok1 && k_ok) ? *(const device half4*)(x_base1 + k0 + 4u) : half4(half(0.0));
    }
  };
  if (k_tiles > 0u) load_x(Xs, 0u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint step = 0u; step < k_tiles; step += 2u) {
    const uint cur = (step >> 1) & 1u, nxt = cur ^ 1u;
    const bool has_s1 = (step + 1u) < k_tiles, has_next = (step + 2u) < k_tiles;
    threadgroup half* Xcur = Xs + cur * (64u * XLD);
    if (has_next) load_x(Xs + nxt * (64u * XLD), step + 2u);
    if (active_sg) {
      #pragma unroll
      for (uint sub = 0u; sub < 2u; ++sub) {
        if (sub == 1u && !has_s1) break;
        nc_xp_decode_4bpw_mcg(reinterpret_cast<const device uint*>(r0), s0, s1, s2, sl, right);
        r0 += 256u;
        run_m(Xcur, 0u, sub * 16u, acc0);
        if (has_m1) run_m(Xcur, 16u, sub * 16u, acc1);
        if (has_m2) run_m(Xcur, 32u, sub * 16u, acc2);
        if (has_m3) run_m(Xcur, 48u, sub * 16u, acc3);
      }
    }
    if (has_next) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!active_sg) return;
  auto store_pair = [&](uint row_in_b, const decltype(acc0)& cc, short lo_base, short hi_base) {
    if (row_in_b >= count) return;
    device float* out = sums + ulong(b_off + row_in_b) * out_stride + w0 + hx;
    *(device float4*)out = float4(cc[lo_base], cc[lo_base + 1], cc[lo_base + 2], cc[lo_base + 3]);
    *(device float4*)(out + 16u) = float4(cc[hi_base], cc[hi_base + 1], cc[hi_base + 2], cc[hi_base + 3]);
  };
  store_pair(hy, acc0, 0, 8); store_pair(hy + 8u, acc0, 4, 12);
  if (has_m1) { store_pair(hy + 16u, acc1, 0, 8); store_pair(hy + 24u, acc1, 4, 12); }
  if (has_m2) { store_pair(hy + 32u, acc2, 0, 8); store_pair(hy + 40u, acc2, 4, 12); }
  if (has_m3) { store_pair(hy + 48u, acc3, 0, 8); store_pair(hy + 56u, acc3, 4, 12); }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_exl3_w1_p64(
    const device half* X [[buffer(0)]],
    const device NcExl3Expert* desc [[buffer(1)]],
    const device NcExl3Bucket* buckets [[buffer(2)]],
    const device uint* bucket_count [[buffer(3)]],
    device float* sums [[buffer(4)]],
    constant NcExl3MoeArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half Xs[4608];
  nc_xp_exl3_p64_impl<true>(X, desc, buckets, bucket_count, sums, a.latent, a.max_inter, a.latent, tg.x, tg.y, sg, lane, tid, Xs);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_exl3_w2_p64(
    const device half* X [[buffer(0)]],
    const device NcExl3Expert* desc [[buffer(1)]],
    const device NcExl3Bucket* buckets [[buffer(2)]],
    const device uint* bucket_count [[buffer(3)]],
    device float* sums [[buffer(4)]],
    constant NcExl3MoeArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half Xs[4608];
  nc_xp_exl3_p64_impl<false>(X, desc, buckets, bucket_count, sums, a.max_inter, a.latent, a.latent, tg.x, tg.y, sg, lane, tid, Xs);
}

#endif
