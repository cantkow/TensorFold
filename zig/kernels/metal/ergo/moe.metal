// Amazon-FMR/Ergo MoE Metal kernels: sigmoid+bias top-8 router, ReLU^2, EP=2 MXFP4 2-proj, per-expert RMSNorm combine.
#include <metal_stdlib>
#pragma METAL fp contract(off)
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct ErgoRouterArgs { uint rows, hidden, n_experts, top_k; float routed_scale; uint e_lo, e_hi, pad2; };

// Parallel sigmoid + router_bias top-k + local EP mapping over router logits[rows, n_experts] fp32 (256 threads/row).
kernel void ergo_router(const device float* logits [[buffer(0)]], const device float* bias [[buffer(1)]],
                        device uint* out_ids [[buffer(2)]], device float* out_w [[buffer(3)]],
                        device uint* out_local_ids [[buffer(4)]], constant ErgoRouterArgs& a [[buffer(5)]],
                        uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = gid.y;
  if (row >= a.rows) return;
  const bool valid = tid < a.n_experts;
  float lg = valid ? logits[ulong(row) * a.n_experts + tid] : -INFINITY;
  float p = valid ? ((lg >= 0.0f) ? (1.0f / (1.0f + exp(-lg))) : (exp(lg) / (1.0f + exp(lg)))) : 0.0f;
  float sc = valid ? (p + bias[tid]) : -INFINITY;

  threadgroup float sg_val[8], chosen_p[16];
  threadgroup uint sg_idx[8], chosen_id[16];

  for (uint k = 0; k < a.top_k; ++k) {
    float bv = sc; uint bi = uint(tid);
    for (ushort o = 16; o > 0; o >>= 1) {
      float ov = simd_shuffle_xor(bv, o); uint oi = simd_shuffle_xor(bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sg_val[sg] = bv; sg_idx[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float v = (lane < 8) ? sg_val[lane] : -INFINITY;
      uint idx = (lane < 8) ? sg_idx[lane] : 0xFFFFFFFFu;
      for (ushort o = 4; o > 0; o >>= 1) {
        float ov = simd_shuffle_xor(v, o); uint oi = simd_shuffle_xor(idx, o);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
      }
      if (lane == 0) chosen_id[k] = idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (uint(tid) == chosen_id[k]) { chosen_p[k] = p; sc = -INFINITY; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < a.top_k) {
    float denom = 0.0f;
    for (uint k = 0; k < a.top_k; ++k) denom += chosen_p[k];
    const ulong base = ulong(row) * a.top_k;
    const uint id = chosen_id[tid];
    out_ids[base + tid] = id;
    out_w[base + tid] = float(bfloat((chosen_p[tid] / (denom + 1e-20f)) * a.routed_scale));
    out_local_ids[base + tid] = (id >= a.e_lo && id < a.e_hi) ? (id - a.e_lo) : 0xFFFFFFFFu;
  }
}

kernel void ergo_relu2_bf16(const device bfloat* src [[buffer(0)]], device bfloat* dst [[buffer(1)]],
                            constant uint& count [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
  if (tid < count) {
    float r = max(float(src[tid]), 0.0f);
    dst[tid] = bfloat(r * r);
  }
}

inline float mxfp4_e2m1(uchar code) {
  constexpr float mag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
  return (code & 8u) ? -mag[code & 7u] : mag[code & 7u];
}
inline float mxfp4_ue8m0(uchar s) { return as_type<float>(uint(s) << 23u); }
struct ErgoMxfp4Args { uint rows, top_k, k, n, e_lo, e_hi, apply_relu2, out_f32; };

// Native MXFP4 routed expert projection W[local_E,N,K/2]+S[local_E,N,K/32]; EP=2 skips non-local experts.
kernel void ergo_mxfp4_routed(const device bfloat* x [[buffer(0)]], const device uchar* w_blocks [[buffer(1)]],
                              const device uchar* w_scales [[buffer(2)]], const device uint* expert_ids [[buffer(3)]],
                              device uchar* out [[buffer(4)]], constant ErgoMxfp4Args& a [[buffer(5)]],
                              uint3 gid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
  const uint col = gid.x * 4u + uint(sg), k_slot = gid.y, row = gid.z;
  if (col >= a.n || k_slot >= a.top_k || row >= a.rows) return;
  const ulong pair = ulong(row) * a.top_k + k_slot;
  const uint ge = expert_ids[pair];
  if (ge < a.e_lo || ge >= a.e_hi) return;
  const uint le = ge - a.e_lo, groups = a.k >> 5u;
  const device bfloat* xp = x + (a.apply_relu2 != 0 ? ulong(row) : pair) * a.k;
  const ulong row_g = (ulong(le) * a.n + col) * groups;
  const device uchar *wb = w_blocks + row_g * 16u, *ws = w_scales + row_g;

  float acc = 0.0f;
  for (uint g = lane; g < groups; g += 32u) {
    const float sc = mxfp4_ue8m0(ws[g]);
    const device uchar* bp = wb + ulong(g) * 16u;
    const device bfloat* xg = xp + ulong(g) * 32u;
    float gsum = 0.0f;
    for (uint j = 0; j < 16u; ++j) {
      uchar b = bp[j];
      gsum = fma(float(xg[2u * j]), mxfp4_e2m1(b & 0xFu), gsum);
      gsum = fma(float(xg[2u * j + 1u]), mxfp4_e2m1(b >> 4u), gsum);
    }
    acc = fma(gsum, sc, acc);
  }
  acc = simd_sum(acc);
    if (lane == 0) {
      if (a.apply_relu2 != 0) { float r = max(acc, 0.0f); acc = r * r; }
      const ulong dst_i = pair * a.n + col;
      if (a.out_f32 != 0) ((device float*)out)[dst_i] = acc; else ((device bfloat*)out)[dst_i] = bfloat(acc);
    }
}

struct ErgoCombineArgs { uint rows, hidden, top_k, e_lo, e_hi, pack_i16; float eps; uint use_inv_perm; };

// 1024-thread float4 per-expert RMSNorm on local [e_lo, e_hi) experts + weighted sum (FP32 or Block-128 INT16).
kernel void ergo_expert_rmsnorm_combine_f32(const device float* expert_out [[buffer(0)]],
                                            const device uint* expert_ids [[buffer(1)]],
                                            const device float* expert_w [[buffer(2)]],
                                            const device float* norm_scale [[buffer(3)]],
                                            device uchar* dst_buf [[buffer(4)]],
                                            constant ErgoCombineArgs& a [[buffer(5)]],
                                            uint2 gid [[threadgroup_position_in_grid]],
                                            ushort tid [[thread_index_in_threadgroup]],
                                            ushort sg [[simdgroup_index_in_threadgroup]],
                                            ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = gid.y;
  if (row >= a.rows) return;
  const uint H = a.hidden, h4 = H >> 2, blocks = H >> 7, sb = (((H >> 7) * 4u + 15u) & ~15u);
  threadgroup float tg_inv[16], tg_w[16], sg_sq[32];
  threadgroup uint tg_le[16], tg_local[16];

  const uint k_slot = sg >> 2;
  const uint sub_tid = (sg & 3u) * 32u + lane;
  if (k_slot < a.top_k) {
    const ulong pair = ulong(row) * a.top_k + k_slot;
    const uint ge = expert_ids[pair];
    const bool mine = (ge >= a.e_lo && ge < a.e_hi);
    float sq = 0.0f;
    if (mine) {
      const device float4* yk = (const device float4*)(expert_out + pair * H);
      for (uint i = sub_tid; i < h4; i += 128u) {
        float4 v = yk[i];
        sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
      }
      sq = simd_sum(sq);
    }
    if (lane == 0) sg_sq[sg] = sq;
    if (sub_tid == 0) {
      tg_local[k_slot] = mine ? 1u : 0u;
      tg_le[k_slot] = mine ? (ge - a.e_lo) : 0u;
      tg_w[k_slot] = expert_w[pair];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < a.top_k) {
    float tot = sg_sq[tid * 4u] + sg_sq[tid * 4u + 1u] + sg_sq[tid * 4u + 2u] + sg_sq[tid * 4u + 3u];
    tg_inv[tid] = (tg_local[tid] != 0u) ? rsqrt(tot / float(H) + a.eps) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device uchar* rd = dst_buf + ulong(row) * (ulong(sb) + ulong(H) * 2ul);
  device float* scales = reinterpret_cast<device float*>(rd);
  device short4* quants = reinterpret_cast<device short4*>(rd + sb);
  device float4* dst = reinterpret_cast<device float4*>(reinterpret_cast<device float*>(dst_buf) + ulong(row) * H);
  for (uint b = uint(sg); b < blocks; b += 32u) {
    const uint i = b * 32u + uint(lane);
    float4 acc = float4(0.0f);
    for (uint k = 0; k < a.top_k; ++k) {
      if (tg_local[k] == 0u) continue;
      const ulong pair = ulong(row) * a.top_k + k;
      float4 yv = ((const device float4*)(expert_out + pair * H))[i];
      float4 ns = ((const device float4*)(norm_scale + ulong(tg_le[k]) * H))[i];
      acc = fma(float4(tg_w[k]), float4(bfloat4(yv * tg_inv[k] * ns)), acc);
    }
    if (a.pack_i16 == 0u) {
      dst[i] = acc;
    } else if (a.pack_i16 == 2u) {
      device uchar* rd8 = dst_buf + ulong(row) * (ulong(sb) + ulong(H));
      const float am = simd_max(max(max(abs(acc.x), abs(acc.y)), max(abs(acc.z), abs(acc.w))));
      const float iv = (am > 0.0f) ? (127.0f / am) : 0.0f;
      if (lane == 0u) reinterpret_cast<device float*>(rd8)[b] = am * (1.0f / 127.0f);
      reinterpret_cast<device char4*>(rd8 + sb)[i] = char4(clamp(rint(acc * iv), -127.0f, 127.0f));
    } else {
      const float am = simd_max(max(max(abs(acc.x), abs(acc.y)), max(abs(acc.z), abs(acc.w))));
      const float iv = (am > 0.0f) ? (32767.0f / am) : 0.0f;
      if (lane == 0u) scales[b] = am * (1.0f / 32767.0f);
      quants[i] = short4(clamp(rint(acc * iv), -32767.0f, 32767.0f));
    }
  }
}

struct ErgoExl3Desc {
  const device uchar* trellis;
  const device ushort* su;
  const device ushort* sv;
  const device half* bias;
  ulong tile_k_stride, tile_n_stride;
  uint halves, codebook, su_signs, sv_signs, has_bias, reserved;
};

struct ErgoExl3GroupArgs { uint pairs, local_count, up_n, dn_n, pf_bm, pf_bn, pad0, pad1; };

// Group active local EP pairs into CSR lists, inverse permutation, and indirect dispatch grids.
kernel void ergo_exl3_group(const device uint* local_ids [[buffer(0)]], device uint* gbuf [[buffer(1)]],
                            constant ErgoExl3GroupArgs& a [[buffer(2)]], ushort tid [[thread_index_in_threadgroup]]) {
  device uint *ind_up = gbuf, *ind_dn = gbuf + 4u, *ind_pf_up = gbuf + 8u, *ind_pf_dn = gbuf + 12u;
  device uint *active = gbuf + 16u, *counts = gbuf + 272u, *offsets = gbuf + 528u;
  device uint *tiles = gbuf + 784u, *members = gbuf + 2832u, *inv_perm = gbuf + 2832u + a.pairs;
  const uint bm = (a.pf_bm != 0u) ? a.pf_bm : 32u, bn = (a.pf_bn != 0u) ? a.pf_bn : 32u;
  threadgroup atomic_uint tg_cnt[256];
  if (tid < a.local_count) atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = tid; p < a.pairs; p += 256u) {
    uint le = local_ids[p];
    if (le < a.local_count) atomic_fetch_add_explicit(&tg_cnt[le], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint num_active = 0u, num_tiles = 0u, cur = 0u;
    for (uint e = 0u; e < a.local_count; ++e) {
      uint c = atomic_load_explicit(&tg_cnt[e], memory_order_relaxed);
      offsets[e] = cur;
      counts[e] = c;
      if (c != 0u) {
        active[num_active++] = e;
        cur += c;
        for (uint m0 = 0u; m0 < c; m0 += bm) tiles[num_tiles++] = e | (m0 << 16);
      }
      atomic_store_explicit(&tg_cnt[e], 0u, memory_order_relaxed);
    }
    gbuf[15u] = cur;
    ind_up[0] = a.up_n / 32u; ind_up[1] = num_active; ind_up[2] = 1u;
    ind_dn[0] = a.dn_n / 32u; ind_dn[1] = num_active; ind_dn[2] = 1u;
    ind_pf_up[0] = num_tiles; ind_pf_up[1] = a.up_n / bn; ind_pf_up[2] = 1u;
    ind_pf_dn[0] = num_tiles; ind_pf_dn[1] = a.dn_n / bn; ind_pf_dn[2] = 1u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = tid; p < a.pairs; p += 256u) {
    uint le = local_ids[p];
    if (le < a.local_count) {
      uint sp = offsets[le] + atomic_fetch_add_explicit(&tg_cnt[le], 1u, memory_order_relaxed);
      members[sp] = p;
      inv_perm[p] = sp;
    }
  }
}

inline float ergo_exl3_scale(const device ushort* p, uint i, uint signs) {
  if (signs) return ((p[i >> 4] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}

inline void ergo_hadamard128(thread float (&v)[4], uint lane) {
  for (uint d = 1u; d < 32u; d <<= 1) {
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

struct ErgoExl3FuseArgs { uint pairs, local_count, inter, pad; };

inline float ergo_fp16_pow2_inv_scale(float row_max) {
  if (row_max <= 65504.0f) return 1.0f;
  const uint e = (as_type<uint>(row_max) >> 23) & 0xFFu;
  return (e < 255u) ? as_type<float>((268u - e) << 23) : 1.0f;
}

// Fused 0-ULP EXL3 up rotate_out -> ReLU^2 -> down rotate_in with FP16 power-of-2 overflow guard (256 th/pair).
[[kernel, max_total_threads_per_threadgroup(256)]]
void ergo_exl3_up_relu2_down_rot(const device float* up_sums [[buffer(0)]],
                                 const device ErgoExl3Desc* up_descs [[buffer(1)]],
                                 const device ErgoExl3Desc* dn_descs [[buffer(2)]],
                                 const device uint* routes [[buffer(3)]],
                                 device half* dn_rot [[buffer(4)]],
                                 constant ErgoExl3FuseArgs& a [[buffer(5)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float sh[8];
  const uint row = tg.y;
  if (row >= a.pairs) return;
  const uint le = routes[row];
  if (le >= a.local_count) return;
  const uint blocks = a.inter >> 7, nsg = min(blocks, 8u);
  const device ErgoExl3Desc* ud = up_descs + le;
  const device ErgoExl3Desc* dd = dn_descs + le;
  float ys[4][4];
  float mx = 0.0f;
  uint nb = 0u;
  for (uint blk = uint(sg); blk < blocks; blk += 8u, ++nb) {
    const uint base = blk * 128u;
    float v[4];
    for (uint j = 0u; j < 4u; ++j) v[j] = up_sums[ulong(row) * a.inter + base + lane + 32u * j];
    ergo_hadamard128(v, lane);
    for (uint j = 0u; j < 4u; ++j) {
      const uint n = base + lane + 32u * j;
      float out = (v[j] * 0.08838834764831845f) * ergo_exl3_scale(ud->sv, n, ud->sv_signs);
      if (ud->has_bias) out += float(ud->bias[n]);
      float r = max(float(bfloat(out)), 0.0f);
      v[j] = float(bfloat(r * r)) * ergo_exl3_scale(dd->su, n, dd->su_signs);
    }
    ergo_hadamard128(v, lane);
    for (uint j = 0u; j < 4u; ++j) {
      ys[nb][j] = v[j] * 0.08838834764831845f;
      mx = max(mx, abs(ys[nb][j]));
    }
  }
  const float sg_mx = simd_max(mx);
  if (lane == 0u) sh[sg] = sg_mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_s = ergo_fp16_pow2_inv_scale(simd_max((lane < nsg) ? sh[lane] : 0.0f));
  for (uint k = 0u; k < nb; ++k) {
    const uint base = (uint(sg) + k * 8u) * 128u;
    for (uint j = 0u; j < 4u; ++j)
      dn_rot[ulong(row) * a.inter + base + lane + 32u * j] = half(ys[k][j] * inv_s);
  }
}

// Fused dense/shared EXL3 up rotate_out -> ReLU^2 -> down rotate_in with optional FP16 overflow guard (256 th/row).
struct ErgoDenseFuseArgs { uint rows, inter, sv_signs, su_signs; };
[[kernel, max_total_threads_per_threadgroup(256)]]
void ergo_exl3_dense_up_relu2_dn_rot(const device float* up_sums [[buffer(0)]],
                                     const device ushort* up_sv [[buffer(1)]],
                                     const device ushort* dn_su [[buffer(2)]],
                                     device half* dn_rot [[buffer(3)]],
                                     constant ErgoDenseFuseArgs& a [[buffer(4)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float sh[8];
  const uint row = tg.y;
  if (row >= a.rows) return;
  const uint blocks = a.inter >> 7, nsg = min(blocks, 8u);
  const uint su_signs = a.su_signs & 1u;
  const bool allow_rescale = (a.su_signs & 2u) != 0u;
  float ys[4][4];
  float mx = 0.0f;
  uint nb = 0u;
  for (uint blk = uint(sg); blk < blocks; blk += 8u, ++nb) {
    const uint base = blk * 128u;
    float v[4];
    for (uint j = 0u; j < 4u; ++j) v[j] = up_sums[ulong(row) * a.inter + base + lane + 32u * j];
    ergo_hadamard128(v, lane);
    for (uint j = 0u; j < 4u; ++j) {
      const uint n = base + lane + 32u * j;
      const float out = (v[j] * 0.08838834764831845f) * ergo_exl3_scale(up_sv, n, a.sv_signs);
      const float r = max(float(bfloat(out)), 0.0f);
      v[j] = float(bfloat(r * r)) * ergo_exl3_scale(dn_su, n, su_signs);
    }
    ergo_hadamard128(v, lane);
    for (uint j = 0u; j < 4u; ++j) {
      ys[nb][j] = v[j] * 0.08838834764831845f;
      mx = max(mx, abs(ys[nb][j]));
    }
  }
  float inv_s = 1.0f;
  if (allow_rescale) {
    const float sg_mx = simd_max(mx);
    if (lane == 0u) sh[sg] = sg_mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    inv_s = ergo_fp16_pow2_inv_scale(simd_max((lane < nsg) ? sh[lane] : 0.0f));
  }
  for (uint k = 0u; k < nb; ++k) {
    const uint base = (uint(sg) + k * 8u) * 128u;
    for (uint j = 0u; j < 4u; ++j)
      dn_rot[ulong(row) * a.inter + base + lane + 32u * j] = half(ys[k][j] * inv_s);
  }
}

// Fused EXL3 down rotate_out + per-expert RMSNorm + weighted combine + optional Block-128 INT16 pack (1024 th/row).
kernel void ergo_exl3_combine(const device float* dn_sums [[buffer(0)]], const device ErgoExl3Desc* dn_descs [[buffer(1)]],
                              const device uint* expert_ids [[buffer(2)]], const device float* expert_w [[buffer(3)]],
                              const device float* norm_scale [[buffer(4)]], device uchar* dst_buf [[buffer(5)]],
                              constant ErgoCombineArgs& a [[buffer(6)]], const device uint* gbuf [[buffer(7)]],
                              uint2 gid [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = gid.y;
  if (row >= a.rows) return;
  const uint H = a.hidden, blocks = H >> 7, b0 = uint(sg), b1 = uint(sg) + 32u;
  const bool has0 = b0 < blocks, has1 = b1 < blocks;
  const device uint* inv_perm = gbuf + 2832u + ulong(a.rows) * a.top_k;
  threadgroup float sh[32];
  float acc0[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, acc1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  for (uint k = 0u; k < a.top_k; ++k) {
    const ulong pair = ulong(row) * a.top_k + k;
    const uint ge = expert_ids[pair];
    if (ge < a.e_lo || ge >= a.e_hi) continue;
    const uint le = ge - a.e_lo;
    const device ErgoExl3Desc* d = dn_descs + le;
    const float w = expert_w[pair];
    const ulong src_row = (a.use_inv_perm != 0u) ? ulong(inv_perm[pair]) : pair;
    const device float* src = dn_sums + src_row * H;
    float v0[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, v1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float sq = 0.0f;
    if (has0) {
      const uint base = b0 * 128u;
      for (uint j = 0u; j < 4u; ++j) v0[j] = src[base + lane + 32u * j];
      ergo_hadamard128(v0, lane);
      for (uint j = 0u; j < 4u; ++j) {
        const uint n = base + lane + 32u * j;
        float x = (v0[j] * 0.08838834764831845f) * ergo_exl3_scale(d->sv, n, d->sv_signs);
        if (d->has_bias) x += float(d->bias[n]);
        v0[j] = x; sq = fma(x, x, sq);
      }
    }
    if (has1) {
      const uint base = b1 * 128u;
      for (uint j = 0u; j < 4u; ++j) v1[j] = src[base + lane + 32u * j];
      ergo_hadamard128(v1, lane);
      for (uint j = 0u; j < 4u; ++j) {
        const uint n = base + lane + 32u * j;
        float x = (v1[j] * 0.08838834764831845f) * ergo_exl3_scale(d->sv, n, d->sv_signs);
        if (d->has_bias) x += float(d->bias[n]);
        v1[j] = x; sq = fma(x, x, sq);
      }
    }
    float s = simd_sum(sq);
    if (lane == 0u) sh[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) { float t = simd_sum(sh[lane]); if (lane == 0u) sh[0] = t; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(sh[0] / float(H) + a.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device float* ns = norm_scale + ulong(le) * H;
    if (has0) {
      const uint base = b0 * 128u;
      for (uint j = 0u; j < 4u; ++j) { const uint n = base + lane + 32u * j; acc0[j] = fma(w, float(bfloat(v0[j] * inv * ns[n])), acc0[j]); }
    }
    if (has1) {
      const uint base = b1 * 128u;
      for (uint j = 0u; j < 4u; ++j) { const uint n = base + lane + 32u * j; acc1[j] = fma(w, float(bfloat(v1[j] * inv * ns[n])), acc1[j]); }
    }
  }
  if (a.pack_i16 == 0u) {
    device float* df = reinterpret_cast<device float*>(dst_buf) + ulong(row) * H;
    if (has0) for (uint j = 0u; j < 4u; ++j) df[b0 * 128u + lane + 32u * j] = acc0[j];
    if (has1) for (uint j = 0u; j < 4u; ++j) df[b1 * 128u + lane + 32u * j] = acc1[j];
  } else if (a.pack_i16 == 2u) {
    const uint sb = (((H >> 7) * 4u + 15u) & ~15u);
    device uchar* rd = dst_buf + ulong(row) * (ulong(sb) + ulong(H));
    device float* scales = reinterpret_cast<device float*>(rd);
    device char* quants = reinterpret_cast<device char*>(rd + sb);
    if (has0) {
      const float am = simd_max(max(max(abs(acc0[0]), abs(acc0[1])), max(abs(acc0[2]), abs(acc0[3]))));
      const float iv = (am > 0.0f) ? (127.0f / am) : 0.0f;
      if (lane == 0u) scales[b0] = am * (1.0f / 127.0f);
      for (uint j = 0u; j < 4u; ++j) quants[b0 * 128u + lane + 32u * j] = char(clamp(rint(acc0[j] * iv), -127.0f, 127.0f));
    }
    if (has1) {
      const float am = simd_max(max(max(abs(acc1[0]), abs(acc1[1])), max(abs(acc1[2]), abs(acc1[3]))));
      const float iv = (am > 0.0f) ? (127.0f / am) : 0.0f;
      if (lane == 0u) scales[b1] = am * (1.0f / 127.0f);
      for (uint j = 0u; j < 4u; ++j) quants[b1 * 128u + lane + 32u * j] = char(clamp(rint(acc1[j] * iv), -127.0f, 127.0f));
    }
  } else {
    const uint sb = (((H >> 7) * 4u + 15u) & ~15u);
    device uchar* rd = dst_buf + ulong(row) * (ulong(sb) + ulong(H) * 2ul);
    device float* scales = reinterpret_cast<device float*>(rd);
    device short* quants = reinterpret_cast<device short*>(rd + sb);
    if (has0) {
      const float am = simd_max(max(max(abs(acc0[0]), abs(acc0[1])), max(abs(acc0[2]), abs(acc0[3]))));
      const float iv = (am > 0.0f) ? (32767.0f / am) : 0.0f;
      if (lane == 0u) scales[b0] = am * (1.0f / 32767.0f);
      for (uint j = 0u; j < 4u; ++j) quants[b0 * 128u + lane + 32u * j] = short(clamp(rint(acc0[j] * iv), -32767.0f, 32767.0f));
    }
    if (has1) {
      const float am = simd_max(max(max(abs(acc1[0]), abs(acc1[1])), max(abs(acc1[2]), abs(acc1[3]))));
      const float iv = (am > 0.0f) ? (32767.0f / am) : 0.0f;
      if (lane == 0u) scales[b1] = am * (1.0f / 32767.0f);
      for (uint j = 0u; j < 4u; ++j) quants[b1 * 128u + lane + 32u * j] = short(clamp(rint(acc1[j] * iv), -32767.0f, 32767.0f));
    }
  }
}
