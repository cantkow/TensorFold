// Muse Glimmer 1.5 dense EXL3-K3/K4/K5 (mcg) Metal 4 NAX kernels:
// 1..32 decode/verify rows, split-K4, fused QKVG & GU, and dequant+FP16 NAX GEMM prefill.
#pragma METAL fp contract(off)
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include "nax.h"
#endif

using namespace metal;

struct MgExl3RotInArgs {
  uint rows, k;
};

struct MgExl3Args {
  uint rows, n, k, pad;
  ulong ks, ns;
};

struct MgExl3QkvgArgs {
  uint rows, k, nq, nk, nv, ng;
  ulong ksq, ksk, ksv, ksg, ns;
};

struct MgExl3GuArgs {
  uint rows, k, ng, nu;
  ulong ksg, ksu, ns;
};

struct MgExl3RotOutArgs {
  uint rows, n0, n1, n2, n3;
};

struct MgExl3Fp16GemmArgs {
  uint rows, n, k, swz;
  uint tn, tm, pad0, pad1;
};

struct MgExl3NormRotInArgs {
  uint D;
  uint rows;
  float eps;
};

struct MgExl3RotOutPostNormArgs {
  uint D;
  uint rows;
  uint splits;
  float eps;
};

struct MgExl3RotOutPostNormPreNormArgs {
  uint D;
  uint rows;
  uint splits;
  float post_eps;
  float pre_eps;
};

inline float mg_exl3_sigmoid(float x) {
  return 1.0f / (1.0f + exp(-x));
}

inline float mg_exl3_silu(float x) {
  return x * mg_exl3_sigmoid(x);
}

// Exact inline mcg codebook (codebook == 1): half2 addition matches FP32-rounded sum on all 65536 states.
inline half mg_exl3_mcg(uint state) {
  uint x = state * 0xCBAC1FEDu;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const half2 p = as_type<half2>(x);
  return p.x + p.y;
}

// 128-point normalized Sylvester FWHT butterfly matching core/exl3_projection.metal bit-for-bit.
inline void mg_exl3_fwht128(thread float (&v)[4], uint lane) {
  for (uint d = 1u; d < 32u; d <<= 1u) {
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? (peer - v[j]) : (v[j] + peer);
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b;
  v[1] = a - b;
  v[2] = c + d;
  v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g;
  v[1] = f + h;
  v[2] = e - g;
  v[3] = f - h;
}

// Rotate BF16 input rows with FP16 suh into FP16 rotated buffer; matches tf_exl3_rotate_in bit-for-bit.
[[kernel, max_total_threads_per_threadgroup(32)]] void mg_exl3_rot_in(
    const device ushort* x [[buffer(0)]],
    const device half* suh [[buffer(1)]],
    device half* rotated [[buffer(2)]],
    constant MgExl3RotInArgs& a [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = tg.x * 128u;
  if (row >= a.rows || base >= a.k) return;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint k = base + lane + 32u * j;
    v[j] = as_type<float>(uint(x[ulong(row) * a.k + k]) << 16) * float(suh[k]);
  }
  mg_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    rotated[ulong(row) * a.k + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
  }
}

inline void mg_exl3_rot_out_chunk(const device float* sums,
                                  const device half* svh,
                                  device bfloat* y,
                                  uint row,
                                  uint n_dim,
                                  uint base,
                                  uint lane) {
  float v[4];
  for (uint j = 0u; j < 4u; ++j) v[j] = sums[ulong(row) * n_dim + base + lane + 32u * j];
  mg_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    y[ulong(row) * n_dim + col] = bfloat((v[j] * 0.08838834764831845f) * float(svh[col]));
  }
}

[[kernel, max_total_threads_per_threadgroup(32)]] void mg_exl3_rot_out(
    const device float* sums [[buffer(0)]],
    const device half* svh [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant MgExl3RotOutArgs& a [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y, base = tg.x * 128u;
  if (row >= a.rows || base >= a.n0) return;
  mg_exl3_rot_out_chunk(sums, svh, y, row, a.n0, base, lane);
}

// Fused split-K4 reduction + output FWHT128 + svh scaling -> BF16.
[[kernel, max_total_threads_per_threadgroup(32)]] void mg_exl3_rot_out_sk4(
    const device float* sums [[buffer(0)]],
    const device half* svh [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant MgExl3RotOutArgs& a [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y, base = tg.x * 128u;
  if (row >= a.rows || base >= a.n0) return;
  const ulong stride = ulong(a.rows) * a.n0;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const ulong off = ulong(row) * a.n0 + base + lane + 32u * j;
    v[j] = sums[off] + sums[off + stride] + sums[off + 2u * stride] + sums[off + 3u * stride];
  }
  mg_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    y[ulong(row) * a.n0 + col] = bfloat((v[j] * 0.08838834764831845f) * float(svh[col]));
  }
}

[[kernel, max_total_threads_per_threadgroup(32)]] void mg_exl3_rot_out_gu(
    const device float* sg_s [[buffer(0)]],
    const device float* su_s [[buffer(1)]],
    const device half* svh_g [[buffer(2)]],
    const device half* svh_u [[buffer(3)]],
    device bfloat* yg [[buffer(4)]],
    device bfloat* yu [[buffer(5)]],
    constant MgExl3RotOutArgs& a [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y, col = tg.x * 128u;
  if (row >= a.rows || col >= a.n0 + a.n1) return;
  if (col < a.n0) {
    mg_exl3_rot_out_chunk(sg_s, svh_g, yg, row, a.n0, col, lane);
  } else {
    mg_exl3_rot_out_chunk(su_s, svh_u, yu, row, a.n1, col - a.n0, lane);
  }
}

[[kernel, max_total_threads_per_threadgroup(32)]] void mg_exl3_rot_out_qkvg(
    const device float* sq [[buffer(0)]],
    const device float* sk [[buffer(1)]],
    const device float* sv [[buffer(2)]],
    const device float* sg_s [[buffer(3)]],
    const device half* svh_q [[buffer(4)]],
    const device half* svh_k [[buffer(5)]],
    const device half* svh_v [[buffer(6)]],
    const device half* svh_g [[buffer(7)]],
    device bfloat* yq [[buffer(8)]],
    device bfloat* yk [[buffer(9)]],
    device bfloat* yv [[buffer(10)]],
    device bfloat* yg [[buffer(11)]],
    constant MgExl3RotOutArgs& a [[buffer(12)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y, col = tg.x * 128u;
  const uint b1 = a.n0, b2 = b1 + a.n1, b3 = b2 + a.n2;
  if (row >= a.rows || col >= b3 + a.n3) return;
  if (col < b1) {
    mg_exl3_rot_out_chunk(sq, svh_q, yq, row, a.n0, col, lane);
  } else if (col < b2) {
    mg_exl3_rot_out_chunk(sk, svh_k, yk, row, a.n1, col - b1, lane);
  } else if (col < b3) {
    mg_exl3_rot_out_chunk(sv, svh_v, yv, row, a.n2, col - b2, lane);
  } else {
    mg_exl3_rot_out_chunk(sg_s, svh_g, yg, row, a.n3, col - b3, lane);
  }
}

// Fused 1: Gemma RMSNorm(h, w, eps) -> BF16 round -> * suh -> FWHT128 -> FP16 rotated.
// 1 TG of 256 threads (8 SGs) per row; eliminates rmsNormGemma + barrier + rot_in.
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_rms_norm_gemma_exl3_rot_in(
    const device bfloat* h [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    const device half* suh [[buffer(2)]],
    device half* rotated [[buffer(3)]],
    constant MgExl3NormRotInArgs& a [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  if (r >= a.rows) return;
  const device bfloat* hr = h + ulong(r) * a.D;
  float ss = 0.0f;
  for (uint d = tid; d < a.D; d += 256u) {
    const float v = float(hr[d]);
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float rstd = rsqrt(tot / float(a.D) + a.eps);

  device half* dst = rotated + ulong(r) * a.D;
  const uint n_chunks = a.D / 128u;
  for (uint c = sg; c < n_chunks; c += 8u) {
    const uint base = c * 128u;
    float v[4];
    for (uint j = 0u; j < 4u; ++j) {
      const uint k = base + lane + 32u * j;
      const float normed = float(bfloat(float(hr[k]) * rstd * (1.0f + float(w[k]))));
      v[j] = normed * float(suh[k]);
    }
    mg_exl3_fwht128(v, lane);
    for (uint j = 0u; j < 4u; ++j) {
      dst[base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
    }
  }
}

// Fused 2: sigmoid(gate) * attn_out -> BF16 round -> * o_suh -> FWHT128 -> FP16 rotated.
[[kernel, max_total_threads_per_threadgroup(32)]] void mg_sigmoid_mul_exl3_rot_in(
    const device bfloat* gate [[buffer(0)]],
    const device bfloat* attn [[buffer(1)]],
    const device half* o_suh [[buffer(2)]],
    device half* rotated [[buffer(3)]],
    constant MgExl3RotInArgs& a [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = tg.x * 128u;
  if (row >= a.rows || base >= a.k) return;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint k = base + lane + 32u * j;
    const ulong idx = ulong(row) * a.k + k;
    const float gated = float(bfloat(mg_exl3_sigmoid(float(gate[idx])) * float(attn[idx])));
    v[j] = gated * float(o_suh[k]);
  }
  mg_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    rotated[ulong(row) * a.k + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
  }
}

// Fused 3: EXL3 rot_out(gate, up) -> SwiGLU(gate, up) -> * down_suh -> FWHT128 -> FP16 rotated.
// Eliminates rot_out_gu + swiglu + rot_in(mlp_down) and all intermediate DRAM traffic!
[[kernel, max_total_threads_per_threadgroup(32)]] void mg_exl3_rot_out_gu_swiglu_rot_in(
    const device float* sg_s [[buffer(0)]],
    const device float* su_s [[buffer(1)]],
    const device half* svh_g [[buffer(2)]],
    const device half* svh_u [[buffer(3)]],
    const device half* down_suh [[buffer(4)]],
    device half* rotated [[buffer(5)]],
    constant MgExl3RotInArgs& a [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = tg.x * 128u;
  if (row >= a.rows || base >= a.k) return;
  float vg[4], vu[4];
  for (uint j = 0u; j < 4u; ++j) {
    const ulong idx = ulong(row) * a.k + base + lane + 32u * j;
    vg[j] = sg_s[idx];
    vu[j] = su_s[idx];
  }
  mg_exl3_fwht128(vg, lane);
  mg_exl3_fwht128(vu, lane);
  float va[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    const float gv = float(bfloat((vg[j] * 0.08838834764831845f) * float(svh_g[col])));
    const float uv = float(bfloat((vu[j] * 0.08838834764831845f) * float(svh_u[col])));
    const float act = float(bfloat(mg_exl3_silu(gv) * uv));
    va[j] = act * float(down_suh[col]);
  }
  mg_exl3_fwht128(va, lane);
  for (uint j = 0u; j < 4u; ++j) {
    rotated[ulong(row) * a.k + base + lane + 32u * j] = half(va[j] * 0.08838834764831845f);
  }
}

// Fused 4: EXL3 rot_out (1-split or 4-split) + Gemma post-norm + in-place residual add into res.
// Supports D <= 8192 (Muse Glimmer D=6656 uses 13.3 KB of threadgroup SRAM).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_exl3_rot_out_post_norm_add(
    device bfloat* res [[buffer(0)]],
    const device float* sums [[buffer(1)]],
    const device half* svh [[buffer(2)]],
    const device bfloat* w [[buffer(3)]],
    constant MgExl3RotOutPostNormArgs& a [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat tg_o[8192];
  threadgroup float part[8];
  if (r >= a.rows) return;

  const ulong stride = ulong(a.rows) * a.D;
  const uint n_chunks = a.D / 128u;
  float ss = 0.0f;
  for (uint c = sg; c < n_chunks; c += 8u) {
    const uint base = c * 128u;
    float v[4];
    for (uint j = 0u; j < 4u; ++j) {
      const ulong off = ulong(r) * a.D + base + lane + 32u * j;
      float s = sums[off];
      if (a.splits == 4u) {
        s = s + sums[off + stride] + sums[off + 2u * stride] + sums[off + 3u * stride];
      }
      v[j] = s;
    }
    mg_exl3_fwht128(v, lane);
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      const bfloat ob = bfloat((v[j] * 0.08838834764831845f) * float(svh[col]));
      tg_o[col] = ob;
      const float of = float(ob);
      ss += of * of;
    }
  }
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float rstd = rsqrt(tot / float(a.D) + a.eps);

  device bfloat* rr = res + ulong(r) * a.D;
  for (uint d = tid; d < a.D; d += 256u) {
    const float normed = float(bfloat(float(tg_o[d]) * rstd * (1.0f + float(w[d]))));
    rr[d] = bfloat(float(rr[d]) + normed);
  }
}

// Fused 5: EXL3 rot_out (1-split or 4-split) + Gemma post-norm + residual add into res
//        + NEXT Gemma pre-norm + EXL3 rot_in(next_suh) -> rotated.
// Eliminates 103 full-GPU barriers and 103 single-core norm launches per 52-layer forward pass!
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_exl3_rot_out_post_norm_add_pre_norm_rot_in(
    device bfloat* res [[buffer(0)]],
    const device float* sums [[buffer(1)]],
    const device half* svh [[buffer(2)]],
    const device bfloat* post_w [[buffer(3)]],
    const device bfloat* pre_w [[buffer(4)]],
    const device half* next_suh [[buffer(5)]],
    device half* rotated [[buffer(6)]],
    constant MgExl3RotOutPostNormPreNormArgs& a [[buffer(7)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat tg_o[8192];
  threadgroup float part[8];
  if (r >= a.rows) return;

  const ulong stride = ulong(a.rows) * a.D;
  const uint n_chunks = a.D / 128u;
  float ss = 0.0f;
  for (uint c = sg; c < n_chunks; c += 8u) {
    const uint base = c * 128u;
    float v[4];
    for (uint j = 0u; j < 4u; ++j) {
      const ulong off = ulong(r) * a.D + base + lane + 32u * j;
      float s = sums[off];
      if (a.splits == 4u) {
        s = s + sums[off + stride] + sums[off + 2u * stride] + sums[off + 3u * stride];
      }
      v[j] = s;
    }
    mg_exl3_fwht128(v, lane);
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      const bfloat ob = bfloat((v[j] * 0.08838834764831845f) * float(svh[col]));
      tg_o[col] = ob;
      const float of = float(ob);
      ss += of * of;
    }
  }
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float rstd1 = rsqrt(tot / float(a.D) + a.post_eps);

  device bfloat* rr = res + ulong(r) * a.D;
  float ss2 = 0.0f;
  for (uint d = tid; d < a.D; d += 256u) {
    const float normed = float(bfloat(float(tg_o[d]) * rstd1 * (1.0f + float(post_w[d]))));
    const bfloat hn = bfloat(float(rr[d]) + normed);
    rr[d] = hn;
    tg_o[d] = hn;
    const float hf = float(hn);
    ss2 += hf * hf;
  }
  ss2 = simd_sum(ss2);
  if (lane == 0u) part[sg] = ss2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot2 = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float rstd2 = rsqrt(tot2 / float(a.D) + a.pre_eps);

  device half* dst = rotated + ulong(r) * a.D;
  for (uint c = sg; c < n_chunks; c += 8u) {
    const uint base = c * 128u;
    float v[4];
    for (uint j = 0u; j < 4u; ++j) {
      const uint k = base + lane + 32u * j;
      const float normed2 = float(bfloat(float(tg_o[k]) * rstd2 * (1.0f + float(pre_w[k]))));
      v[j] = normed2 * float(next_suh[k]);
    }
    mg_exl3_fwht128(v, lane);
    for (uint j = 0u; j < 4u; ++j) {
      dst[base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
    }
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

template <uint BITS>
struct MgExl3Dec;

template <>
struct MgExl3Dec<3u> {
  uint s, s1, s2, sl, sr;

  inline void init(uint hy, uint lane) {
    const uint L0 = 4u * hy + 2u * (lane & 1u);
    const uint b = (lane >> 3u) & 1u;
    const uint start0 = (24u * L0 + 6u * b + 755u) % 768u;
    s = start0 >> 5u;
    sl = start0 & 31u; // always odd (1..31), so sr = 32 - sl is always 1..31
    sr = 32u - sl;
    s1 = (s + 1u) % 24u;
    s2 = (s + 2u) % 24u;
  }

  inline void decode(const device uint* t0, const device uint* t1, thread half (&w)[16]) const {
    const uint a0 = t0[s], a1 = t0[s1], a2 = t0[s2];
    const uint c0 = t1[s], c1 = t1[s1], c2 = t1[s2];
    const uint phi = (a0 << sl) | (a1 >> sr);
    const uint plo = (a1 << sl) | (a2 >> sr);
    const uint qhi = (c0 << sl) | (c1 >> sr);
    const uint qlo = (c1 << sl) | (c2 >> sr);
    const uint pm0 = (phi << 8u) | (plo >> 24u);
    const uint pm1 = (phi << 20u) | (plo >> 12u);
    const uint qm0 = (qhi << 8u) | (qlo >> 24u);
    const uint qm1 = (qhi << 20u) | (qlo >> 12u);
    w[0]  = mg_exl3_mcg(uint(ushort(phi >> 16u)));
    w[8]  = mg_exl3_mcg(uint(ushort(qhi >> 16u)));
    w[1]  = mg_exl3_mcg(uint(ushort(phi >> 13u)));
    w[9]  = mg_exl3_mcg(uint(ushort(qhi >> 13u)));
    w[2]  = mg_exl3_mcg(uint(ushort(pm0)));
    w[10] = mg_exl3_mcg(uint(ushort(qm0)));
    w[3]  = mg_exl3_mcg(uint(ushort((phi << 11u) | (plo >> 21u))));
    w[11] = mg_exl3_mcg(uint(ushort((qhi << 11u) | (qlo >> 21u))));
    w[4]  = mg_exl3_mcg(uint(ushort(phi >> 4u)));
    w[12] = mg_exl3_mcg(uint(ushort(qhi >> 4u)));
    w[5]  = mg_exl3_mcg(uint(ushort(phi >> 1u)));
    w[13] = mg_exl3_mcg(uint(ushort(qhi >> 1u)));
    w[6]  = mg_exl3_mcg(uint(ushort(pm1)));
    w[14] = mg_exl3_mcg(uint(ushort(qm1)));
    w[7]  = mg_exl3_mcg(uint(ushort((phi << 23u) | (plo >> 9u))));
    w[15] = mg_exl3_mcg(uint(ushort((qhi << 23u) | (qlo >> 9u))));
  }
};

template <>
struct MgExl3Dec<4u> {
  uint s, s1, s2, sl;

  inline void init(uint hy, uint lane) {
    s = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
    s1 = (s + 1u) & 31u;
    s2 = (s + 2u) & 31u;
    sl = lane & 8u;
  }

  inline void decode(const device uint* t0, const device uint* t1, thread half (&w)[16]) const {
    const uint a0 = t0[s], a1 = t0[s1], a2 = t0[s2];
    const uint c0 = t1[s], c1 = t1[s1], c2 = t1[s2];
    const uint hi0 = sl ? ((a0 << 16u) | (a1 >> 16u)) : ((a0 << 8u) | (a1 >> 24u));
    const uint lo0 = sl ? a1 : ((a0 << 24u) | (a1 >> 8u));
    const uint hi1 = sl ? ((a1 << 16u) | (a2 >> 16u)) : ((a1 << 8u) | (a2 >> 24u));
    const uint lo1 = sl ? a2 : ((a1 << 24u) | (a2 >> 8u));
    const uint qh0 = sl ? ((c0 << 16u) | (c1 >> 16u)) : ((c0 << 8u) | (c1 >> 24u));
    const uint ql0 = sl ? c1 : ((c0 << 24u) | (c1 >> 8u));
    const uint qh1 = sl ? ((c1 << 16u) | (c2 >> 16u)) : ((c1 << 8u) | (c2 >> 24u));
    const uint ql1 = sl ? c2 : ((c1 << 24u) | (c2 >> 8u));
    w[0]  = mg_exl3_mcg(uint(ushort(hi0 >> 4u)));
    w[8]  = mg_exl3_mcg(uint(ushort(qh0 >> 4u)));
    w[1]  = mg_exl3_mcg(uint(ushort(hi0)));
    w[9]  = mg_exl3_mcg(uint(ushort(qh0)));
    w[2]  = mg_exl3_mcg(uint(ushort(hi1 >> 4u)));
    w[10] = mg_exl3_mcg(uint(ushort(qh1 >> 4u)));
    w[3]  = mg_exl3_mcg(uint(ushort(hi1)));
    w[11] = mg_exl3_mcg(uint(ushort(qh1)));
    w[4]  = mg_exl3_mcg(uint(ushort(lo0 >> 4u)));
    w[12] = mg_exl3_mcg(uint(ushort(ql0 >> 4u)));
    w[5]  = mg_exl3_mcg(uint(ushort(lo0)));
    w[13] = mg_exl3_mcg(uint(ushort(ql0)));
    w[6]  = mg_exl3_mcg(uint(ushort(lo1 >> 4u)));
    w[14] = mg_exl3_mcg(uint(ushort(ql1 >> 4u)));
    w[7]  = mg_exl3_mcg(uint(ushort(lo1)));
    w[15] = mg_exl3_mcg(uint(ushort(ql1)));
  }
};

template <>
struct MgExl3Dec<5u> {
  uint s, s1, s2, s3, sl;

  inline void init(uint hy, uint lane) {
    const uint L0 = 4u * hy + 2u * (lane & 1u);
    const uint b = (lane >> 3u) & 1u;
    const uint start0 = (40u * L0 + 10u * b + 1269u) % 1280u;
    s = start0 >> 5u;
    sl = start0 & 31u;
    s1 = (s + 1u) % 40u;
    s2 = (s + 2u) % 40u;
    s3 = (s + 3u) % 40u;
  }

  inline void decode(const device uint* t0, const device uint* t1, thread half (&w)[16]) const {
    const uint a0 = t0[s], a1 = t0[s1], a2 = t0[s2], a3 = t0[s3];
    const uint c0 = t1[s], c1 = t1[s1], c2 = t1[s2], c3 = t1[s3];
    const ulong p0 = (((ulong(a0) << 32) | ulong(a1)) << sl) | ((ulong(a2) << sl) >> 32);
    const ulong p1 = (((ulong(a1) << 32) | ulong(a2)) << sl) | ((ulong(a3) << sl) >> 32);
    const ulong q0 = (((ulong(c0) << 32) | ulong(c1)) << sl) | ((ulong(c2) << sl) >> 32);
    const ulong q1 = (((ulong(c1) << 32) | ulong(c2)) << sl) | ((ulong(c3) << sl) >> 32);
    w[0]  = mg_exl3_mcg(uint(ushort(p0 >> 48u)));
    w[8]  = mg_exl3_mcg(uint(ushort(q0 >> 48u)));
    w[1]  = mg_exl3_mcg(uint(ushort(p0 >> 43u)));
    w[9]  = mg_exl3_mcg(uint(ushort(q0 >> 43u)));
    w[2]  = mg_exl3_mcg(uint(ushort(p1 >> 40u)));
    w[10] = mg_exl3_mcg(uint(ushort(q1 >> 40u)));
    w[3]  = mg_exl3_mcg(uint(ushort(p1 >> 35u)));
    w[11] = mg_exl3_mcg(uint(ushort(q1 >> 35u)));
    w[4]  = mg_exl3_mcg(uint(ushort(p0 >> 28u)));
    w[12] = mg_exl3_mcg(uint(ushort(q0 >> 28u)));
    w[5]  = mg_exl3_mcg(uint(ushort(p0 >> 23u)));
    w[13] = mg_exl3_mcg(uint(ushort(q0 >> 23u)));
    w[6]  = mg_exl3_mcg(uint(ushort(p1 >> 20u)));
    w[14] = mg_exl3_mcg(uint(ushort(q1 >> 20u)));
    w[7]  = mg_exl3_mcg(uint(ushort(p1 >> 15u)));
    w[15] = mg_exl3_mcg(uint(ushort(q1 >> 15u)));
  }
};

template <uint BITS, uint MAX_M>
inline void mg_exl3_small_tile(
    const device half* X,
    const device uchar* trellis,
    device float* sums,
    uint rows,
    uint n,
    uint K,
    ulong ks,
    ulong ns,
    uint w0,
    uint sg,
    uint lane,
    threadgroup float* part) {
  if (w0 >= n) return;
  const uint steps = K / 128u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint k_sg = sg * steps;
  const device uchar* r0 = trellis + ulong(k_sg) * ks + ulong(w0 / 16u) * ns;
  MgExl3Dec<BITS> dec;
  dec.init(hy, lane);

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

  const bool live0 = hy < rows;
  const device half* x0 = X + ulong(hy) * K + hx + 16u * k_sg;
  left[4] = half(0.0);
  left[5] = half(0.0);
  left[6] = half(0.0);
  left[7] = half(0.0);

  for (uint step = 0u; step < steps; ++step) {
    const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
    x0 += 16u;
    const device uint* t0 = reinterpret_cast<const device uint*>(r0);
    const device uint* t1 = reinterpret_cast<const device uint*>(r0 + ns);
    r0 += ks;
    half w[16];
    dec.decode(t0, t1, w);
    TF_UNROLL
    for (short e = 0; e < 16; ++e) right[e] = w[e];
    left[0] = lx0[0];
    left[1] = lx0[1];
    left[2] = lx0[2];
    left[3] = lx0[3];
    op.run(left, right, acc);
  }

  if (live0) {
    const uint base = (sg * MAX_M + hy) * 32u + hx;
    TF_UNROLL
    for (short e = 0; e < 4; ++e) {
      part[base + uint(e)] = acc[e];
      part[base + 16u + uint(e)] = acc[8 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < rows) {
    float v = part[sg * 32u + lane];
    TF_UNROLL
    for (uint o = 1u; o < 8u; ++o) v += part[(o * MAX_M + sg) * 32u + lane];
    sums[ulong(sg) * n + w0 + lane] = v;
  }
}

template <uint BITS>
inline void mg_exl3_m16_tile(
    const device half* X,
    const device uchar* trellis,
    device float* sums,
    uint rows,
    uint n,
    uint K,
    ulong ks,
    ulong ns,
    uint w0,
    uint sg,
    uint lane,
    threadgroup float* part) {
  if (w0 >= n) return;
  const uint steps = K / 128u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint k_sg = sg * steps;
  const device uchar* r0 = trellis + ulong(k_sg) * ks + ulong(w0 / 16u) * ns;
  MgExl3Dec<BITS> dec;
  dec.init(hy, lane);

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

  const bool live0 = hy < rows;
  const bool live1 = (hy + 8u) < rows;
  const ulong k8 = ulong(8u) * K;
  const device half* x0 = X + ulong(hy) * K + hx + 16u * k_sg;

  for (uint step = 0u; step < steps; ++step) {
    const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
    const half4 lx1 = live1 ? *(const device half4*)(x0 + k8) : half4(half(0.0));
    x0 += 16u;
    const device uint* t0 = reinterpret_cast<const device uint*>(r0);
    const device uint* t1 = reinterpret_cast<const device uint*>(r0 + ns);
    r0 += ks;
    half w[16];
    dec.decode(t0, t1, w);
    TF_UNROLL
    for (short e = 0; e < 16; ++e) right[e] = w[e];
    left[0] = lx0[0];
    left[1] = lx0[1];
    left[2] = lx0[2];
    left[3] = lx0[3];
    left[4] = lx1[0];
    left[5] = lx1[1];
    left[6] = lx1[2];
    left[7] = lx1[3];
    op.run(left, right, acc);
  }

  if (live0) {
    const uint base0 = (sg * 8u + hy) * 32u + hx;
    TF_UNROLL
    for (short e = 0; e < 4; ++e) {
      part[base0 + uint(e)] = acc[e];
      part[base0 + 16u + uint(e)] = acc[8 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < rows) {
    float v = part[sg * 32u + lane];
    TF_UNROLL
    for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
    sums[ulong(sg) * n + w0 + lane] = v;
  }
  if (rows > 8u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live1) {
      const uint base1 = (sg * 8u + hy) * 32u + hx;
      TF_UNROLL
      for (short e = 0; e < 4; ++e) {
        part[base1 + uint(e)] = acc[4 + e];
        part[base1 + 16u + uint(e)] = acc[12 + e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg + 8u < rows) {
      float v = part[sg * 32u + lane];
      TF_UNROLL
      for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
      sums[ulong(sg + 8u) * n + w0 + lane] = v;
    }
  }
}

template <uint BITS>
inline void mg_exl3_pf_tile(
    const device half* X,
    const device uchar* trellis,
    device float* sums,
    uint rows,
    uint n,
    uint K,
    ulong ks,
    ulong ns,
    uint w0,
    uint r_base,
    uint sg,
    uint lane,
    threadgroup float* part) {
  if (w0 >= n || r_base >= rows) return;
  const uint steps = K / 128u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint k_sg = sg * steps;
  const device uchar* r0 = trellis + ulong(k_sg) * ks + ulong(w0 / 16u) * ns;
  MgExl3Dec<BITS> dec;
  dec.init(hy, lane);

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                             metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                             metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) {
    acc0[e] = 0.0f;
    acc1[e] = 0.0f;
  }

  const bool live0 = (r_base + hy) < rows;
  const bool live1 = (r_base + hy + 8u) < rows;
  const bool live2 = (r_base + 16u + hy) < rows;
  const bool live3 = (r_base + 16u + hy + 8u) < rows;
  const ulong k8 = ulong(8u) * K;
  const device half* x0 = X + ulong(r_base + hy) * K + hx + 16u * k_sg;

  for (uint step = 0u; step < steps; ++step) {
    const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
    const half4 lx1 = live1 ? *(const device half4*)(x0 + k8) : half4(half(0.0));
    const device uint* t0 = reinterpret_cast<const device uint*>(r0);
    const device uint* t1 = reinterpret_cast<const device uint*>(r0 + ns);
    r0 += ks;
    half w[16];
    dec.decode(t0, t1, w);
    TF_UNROLL
    for (short e = 0; e < 16; ++e) right[e] = w[e];
    left[0] = lx0[0];
    left[1] = lx0[1];
    left[2] = lx0[2];
    left[3] = lx0[3];
    left[4] = lx1[0];
    left[5] = lx1[1];
    left[6] = lx1[2];
    left[7] = lx1[3];
    op.run(left, right, acc0);
    const half4 lx2 = live2 ? *(const device half4*)(x0 + 2u * k8) : half4(half(0.0));
    const half4 lx3 = live3 ? *(const device half4*)(x0 + 3u * k8) : half4(half(0.0));
    x0 += 16u;
    left[0] = lx2[0];
    left[1] = lx2[1];
    left[2] = lx2[2];
    left[3] = lx2[3];
    left[4] = lx3[0];
    left[5] = lx3[1];
    left[6] = lx3[2];
    left[7] = lx3[3];
    op.run(left, right, acc1);
  }

  if (live0) {
    const uint b0 = (sg * 8u + hy) * 32u + hx;
    TF_UNROLL
    for (short e = 0; e < 4; ++e) { part[b0 + uint(e)] = acc0[e]; part[b0 + 16u + uint(e)] = acc0[8 + e]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (r_base + sg < rows) {
    float v = part[sg * 32u + lane];
    TF_UNROLL
    for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
    sums[ulong(r_base + sg) * n + w0 + lane] = v;
  }
  if (r_base + 8u < rows) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live1) {
      const uint b1 = (sg * 8u + hy) * 32u + hx;
      TF_UNROLL
      for (short e = 0; e < 4; ++e) { part[b1 + uint(e)] = acc0[4 + e]; part[b1 + 16u + uint(e)] = acc0[12 + e]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r_base + 8u + sg < rows) {
      float v = part[sg * 32u + lane];
      TF_UNROLL
      for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
      sums[ulong(r_base + 8u + sg) * n + w0 + lane] = v;
    }
  }
  if (r_base + 16u < rows) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live2) {
      const uint b2 = (sg * 8u + hy) * 32u + hx;
      TF_UNROLL
      for (short e = 0; e < 4; ++e) { part[b2 + uint(e)] = acc1[e]; part[b2 + 16u + uint(e)] = acc1[8 + e]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r_base + 16u + sg < rows) {
      float v = part[sg * 32u + lane];
      TF_UNROLL
      for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
      sums[ulong(r_base + 16u + sg) * n + w0 + lane] = v;
    }
  }
  if (r_base + 24u < rows) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live3) {
      const uint b3 = (sg * 8u + hy) * 32u + hx;
      TF_UNROLL
      for (short e = 0; e < 4; ++e) { part[b3 + uint(e)] = acc1[4 + e]; part[b3 + 16u + uint(e)] = acc1[12 + e]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r_base + 24u + sg < rows) {
      float v = part[sg * 32u + lane];
      TF_UNROLL
      for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
      sums[ulong(r_base + 24u + sg) * n + w0 + lane] = v;
    }
  }
}

template <uint BITS, uint MAX_M>
inline void mg_exl3_sk4_small_tile(
    const device half* X,
    const device uchar* trellis,
    device float* sums,
    uint rows,
    uint n,
    uint K,
    ulong ks,
    ulong ns,
    uint w0,
    uint split_id,
    uint sg,
    uint lane,
    threadgroup float* part) {
  if (w0 >= n) return;
  const uint steps = K / 512u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint k_sg = (split_id * 8u + sg) * steps;
  const device uchar* r0 = trellis + ulong(k_sg) * ks + ulong(w0 / 16u) * ns;
  MgExl3Dec<BITS> dec;
  dec.init(hy, lane);

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

  const bool live0 = hy < rows;
  const device half* x0 = X + ulong(hy) * K + hx + 16u * k_sg;
  left[4] = half(0.0);
  left[5] = half(0.0);
  left[6] = half(0.0);
  left[7] = half(0.0);

  for (uint step = 0u; step < steps; ++step) {
    const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
    x0 += 16u;
    const device uint* t0 = reinterpret_cast<const device uint*>(r0);
    const device uint* t1 = reinterpret_cast<const device uint*>(r0 + ns);
    r0 += ks;
    half w[16];
    dec.decode(t0, t1, w);
    TF_UNROLL
    for (short e = 0; e < 16; ++e) right[e] = w[e];
    left[0] = lx0[0];
    left[1] = lx0[1];
    left[2] = lx0[2];
    left[3] = lx0[3];
    op.run(left, right, acc);
  }

  if (live0) {
    const uint base = (sg * MAX_M + hy) * 32u + hx;
    TF_UNROLL
    for (short e = 0; e < 4; ++e) {
      part[base + uint(e)] = acc[e];
      part[base + 16u + uint(e)] = acc[8 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < rows) {
    float v = part[sg * 32u + lane];
    TF_UNROLL
    for (uint o = 1u; o < 8u; ++o) v += part[(o * MAX_M + sg) * 32u + lane];
    sums[(ulong(split_id) * rows + sg) * n + w0 + lane] = v;
  }
}

template <uint BITS>
inline void mg_exl3_sk4_m16_tile(
    const device half* X,
    const device uchar* trellis,
    device float* sums,
    uint rows,
    uint n,
    uint K,
    ulong ks,
    ulong ns,
    uint w0,
    uint split_id,
    uint sg,
    uint lane,
    threadgroup float* part) {
  if (w0 >= n) return;
  const uint steps = K / 512u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint k_sg = (split_id * 8u + sg) * steps;
  const device uchar* r0 = trellis + ulong(k_sg) * ks + ulong(w0 / 16u) * ns;
  MgExl3Dec<BITS> dec;
  dec.init(hy, lane);

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

  const bool live0 = hy < rows;
  const bool live1 = (hy + 8u) < rows;
  const ulong k8 = ulong(8u) * K;
  const device half* x0 = X + ulong(hy) * K + hx + 16u * k_sg;

  for (uint step = 0u; step < steps; ++step) {
    const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
    const half4 lx1 = live1 ? *(const device half4*)(x0 + k8) : half4(half(0.0));
    x0 += 16u;
    const device uint* t0 = reinterpret_cast<const device uint*>(r0);
    const device uint* t1 = reinterpret_cast<const device uint*>(r0 + ns);
    r0 += ks;
    half w[16];
    dec.decode(t0, t1, w);
    TF_UNROLL
    for (short e = 0; e < 16; ++e) right[e] = w[e];
    left[0] = lx0[0];
    left[1] = lx0[1];
    left[2] = lx0[2];
    left[3] = lx0[3];
    left[4] = lx1[0];
    left[5] = lx1[1];
    left[6] = lx1[2];
    left[7] = lx1[3];
    op.run(left, right, acc);
  }

  if (live0) {
    const uint base0 = (sg * 8u + hy) * 32u + hx;
    TF_UNROLL
    for (short e = 0; e < 4; ++e) {
      part[base0 + uint(e)] = acc[e];
      part[base0 + 16u + uint(e)] = acc[8 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < rows) {
    float v = part[sg * 32u + lane];
    TF_UNROLL
    for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
    sums[(ulong(split_id) * rows + sg) * n + w0 + lane] = v;
  }
  if (rows > 8u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live1) {
      const uint base1 = (sg * 8u + hy) * 32u + hx;
      TF_UNROLL
      for (short e = 0; e < 4; ++e) {
        part[base1 + uint(e)] = acc[4 + e];
        part[base1 + 16u + uint(e)] = acc[12 + e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg + 8u < rows) {
      float v = part[sg * 32u + lane];
      TF_UNROLL
      for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
      sums[(ulong(split_id) * rows + sg + 8u) * n + w0 + lane] = v;
    }
  }
}

template <uint BITS>
inline void mg_exl3_deq_f16_tile(
    const device uchar* trellis,
    device half* W,
    uint n,
    uint K,
    ulong ks,
    ulong ns,
    uint w0,
    uint kt,
    uint lane) {
  if (w0 >= n) return;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const device uchar* r0 = trellis + ulong(kt) * ks + ulong(w0 / 16u) * ns;
  const device uchar* r1 = r0 + ns;
  MgExl3Dec<BITS> dec;
  dec.init(hy, lane);
  half w[16];
  dec.decode(reinterpret_cast<const device uint*>(r0), reinterpret_cast<const device uint*>(r1), w);
  const uint k0 = kt * 16u + hx;
  *reinterpret_cast<device half4*>(W + ulong(w0 + hy) * K + k0) = half4(w[0], w[1], w[2], w[3]);
  *reinterpret_cast<device half4*>(W + ulong(w0 + 8u + hy) * K + k0) = half4(w[4], w[5], w[6], w[7]);
  *reinterpret_cast<device half4*>(W + ulong(w0 + 16u + hy) * K + k0) = half4(w[8], w[9], w[10], w[11]);
  *reinterpret_cast<device half4*>(W + ulong(w0 + 24u + hy) * K + k0) = half4(w[12], w[13], w[14], w[15]);
}

// Native Metal 4 direct device-memory FP16 NAX GEMM -> FP32 sums (128x128x64 and 64x128x64, 8 SGs).
// Cuts dequantized weight reads in half compared to 64x128 manual tiling during 1024-row prefill!
template <int TM, int TN, int TK, int NSG>
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]] void mg_exl3_fp16_nax_direct(
    const device half* X [[buffer(0)]],
    const device half* W [[buffer(1)]],
    device float* sums [[buffer(2)]],
    constant MgExl3Fp16GemmArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * uint(TN);
  const uint row0 = tg.y * uint(TM);
  if (n0 >= a.n || row0 >= a.rows) return;
  const uint rows_rem = min(uint(TM), a.rows - row0);
  const uint cols_rem = min(uint(TN), a.n - n0);

  constexpr auto desc = matmul2d_descriptor(
      TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;

  tensor<device half, dextents<int32_t, 2>, tensor_inline> tx(
      const_cast<device half*>(X + ulong(row0) * a.k),
      dextents<int32_t, 2>(int(a.k), int(rows_rem)));
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tw(
      const_cast<device half*>(W + ulong(n0) * a.k),
      dextents<int32_t, 2>(int(a.k), int(cols_rem)));

  auto a0 = tx.slice(0, 0);
  auto b0 = tw.slice(0, 0);
  auto tot = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  for (uint k0 = 0u; k0 < a.k; k0 += uint(TK)) {
    auto ak = tx.slice(int(k0), 0);
    auto bk = tw.slice(int(k0), 0);
    op.run(ak, bk, tot);
  }

  if (rows_rem == uint(TM) && cols_rem == uint(TN)) {
    tensor<device float, dextents<int32_t, 2>, tensor_inline> ty(
        sums + ulong(row0) * a.n + n0, dextents<int32_t, 2>(int(a.n), TM));
    tot.store(ty);
  } else {
    device float* Yo = sums + ulong(row0) * a.n + n0;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < tot.get_capacity(); ++i) {
      if (tot.is_valid_element(i)) {
        auto idx = tot.get_multidimensional_index(i);
        const uint r = uint(idx[1]), c = uint(idx[0]);
        if (r < rows_rem && c < cols_rem) {
          Yo[ulong(r) * a.n + c] = tot[i];
        }
      }
    }
  }
}

template [[host_name("mg_exl3_fp16_gemm_nax128_f32")]] kernel void mg_exl3_fp16_nax_direct<128, 128, 64, 8>(const device half*, const device half*, device float*, constant MgExl3Fp16GemmArgs&, uint2);
template [[host_name("mg_exl3_fp16_gemm_nax64_f32")]]  kernel void mg_exl3_fp16_nax_direct<64, 128, 64, 8>(const device half*, const device half*, device float*, constant MgExl3Fp16GemmArgs&, uint2);

// Pure FP16xFP16->FP32 64x128x256 swizzled NAX GEMM, 8 SGs (2x4), 0 B TG mem.
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_exl3_fp16_gemm_f32(
    const device half* X [[buffer(0)]],
    const device half* W [[buffer(1)]],
    device float* sums [[buffer(2)]],
    constant MgExl3Fp16GemmArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint ty = (tg.y << a.swz) + (tg.x & ((1u << a.swz) - 1u));
  const uint tx = tg.x >> a.swz;
  if (tx >= a.tn || ty >= a.tm) return;

  const uint row0 = ty * 64u + (sg >> 2u) * 32u;
  const uint col0 = tx * 128u + (sg & 3u) * 32u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const bool full_m = (row0 + 32u <= a.rows);
  const bool live_sg = (row0 < a.rows);

  tfp::frag<float> acc[2][2];
  TF_UNROLL
  for (short i = 0; i < 2; ++i) {
    TF_UNROLL
    for (short j = 0; j < 2; ++j) acc[i][j] = tfp::frag<float>(0.0f);
  }

  const uint rem = (row0 + hy < a.rows) ? (a.rows - (row0 + hy)) : 0u;
  const ulong s8 = ulong(8u) * a.k;
  const device half* xb = live_sg ? (X + ulong(row0 + hy) * a.k + hx) : X;
  const device half* wb = W + ulong(col0 + hy) * a.k + hx;

#pragma clang loop unroll(disable)
  for (uint kb = 0u; kb < a.k; kb += 256u) {
    threadgroup_barrier(mem_flags::mem_none);
    if (full_m) {
#pragma clang loop unroll(disable)
      for (uint kk = 0u; kk < 256u; kk += 32u) {
        tfp::frag<half> fa[2][2], fb[2][2];
        TF_UNROLL
        for (short k = 0; k < 2; ++k) {
          const uint ko = kb + kk + uint(k) * 16u;
          const device half* xp = xb + ko;
          fa[0][k] = tfp::frag<half>(*reinterpret_cast<const device half4*>(xp),
                                     *reinterpret_cast<const device half4*>(xp + s8));
          fa[1][k] = tfp::frag<half>(*reinterpret_cast<const device half4*>(xp + 2u * s8),
                                     *reinterpret_cast<const device half4*>(xp + 3u * s8));
          const device half* wp = wb + ko;
          fb[k][0] = tfp::frag<half>(*reinterpret_cast<const device half4*>(wp),
                                     *reinterpret_cast<const device half4*>(wp + s8));
          fb[k][1] = tfp::frag<half>(*reinterpret_cast<const device half4*>(wp + 2u * s8),
                                     *reinterpret_cast<const device half4*>(wp + 3u * s8));
        }
        TF_UNROLL
        for (short m = 0; m < 2; ++m) {
          TF_UNROLL
          for (short k = 0; k < 2; ++k) {
            tfp::mma_16x32<false, true>(acc[m][0], acc[m][1], fa[m][k], fb[k][0], fb[k][1]);
          }
        }
      }
    } else if (live_sg) {
#pragma clang loop unroll(disable)
      for (uint kk = 0u; kk < 256u; kk += 32u) {
        tfp::frag<half> fa[2][2], fb[2][2];
        TF_UNROLL
        for (short k = 0; k < 2; ++k) {
          const uint ko = kb + kk + uint(k) * 16u;
          const device half* xp = xb + ko;
          fa[0][k] = tfp::frag<half>(
              (rem > 0u) ? *reinterpret_cast<const device half4*>(xp) : half4(half(0.0)),
              (rem > 8u) ? *reinterpret_cast<const device half4*>(xp + s8) : half4(half(0.0)));
          fa[1][k] = tfp::frag<half>(
              (rem > 16u) ? *reinterpret_cast<const device half4*>(xp + 2u * s8) : half4(half(0.0)),
              (rem > 24u) ? *reinterpret_cast<const device half4*>(xp + 3u * s8) : half4(half(0.0)));
          const device half* wp = wb + ko;
          fb[k][0] = tfp::frag<half>(*reinterpret_cast<const device half4*>(wp),
                                     *reinterpret_cast<const device half4*>(wp + s8));
          fb[k][1] = tfp::frag<half>(*reinterpret_cast<const device half4*>(wp + 2u * s8),
                                     *reinterpret_cast<const device half4*>(wp + 3u * s8));
        }
        TF_UNROLL
        for (short m = 0; m < 2; ++m) {
          TF_UNROLL
          for (short k = 0; k < 2; ++k) {
            tfp::mma_16x32<false, true>(acc[m][0], acc[m][1], fa[m][k], fb[k][0], fb[k][1]);
          }
        }
      }
    }
  }

  if (!live_sg) return;
  if (full_m) {
    TF_UNROLL
    for (short i = 0; i < 2; ++i) {
      TF_UNROLL
      for (short j = 0; j < 2; ++j) {
        tfp::frag_put(acc[i][j], sums + ulong(row0) * a.n + col0, int(a.n), 16 * i, 16 * j, home);
      }
    }
  } else {
    const int rows_rem = int(a.rows - row0);
    TF_UNROLL
    for (short i = 0; i < 2; ++i) {
      TF_UNROLL
      for (short j = 0; j < 2; ++j) {
        tfp::frag_put_in(acc[i][j], sums + ulong(row0) * a.n + col0, int(a.n), 16 * i, 16 * j, home, rows_rem, 32);
      }
    }
  }
}

#define MG_EXL3_GU_SELECT()                                                                  \
  const uint col = 32u * tg.x;                                                               \
  if (col >= a.ng + a.nu) return;                                                            \
  const bool is_g = col < a.ng;                                                              \
  const device uchar* tr = is_g ? tr_g : tr_u;                                               \
  device float* dst = is_g ? sums_g : sums_u;                                                \
  const uint n_out = is_g ? a.ng : a.nu;                                                     \
  const ulong ks_out = is_g ? a.ksg : a.ksu;                                                 \
  const uint w0 = is_g ? col : (col - a.ng)

#define MG_EXL3_QKVG_SELECT()                                                                \
  const uint col = 32u * tg.x;                                                               \
  const uint b1 = a.nq;                                                                      \
  const uint b2 = b1 + a.nk;                                                                 \
  const uint b3 = b2 + a.nv;                                                                 \
  if (col >= b3 + a.ng) return;                                                              \
  const device uchar* tr;                                                                    \
  device float* dst;                                                                         \
  uint n_out, w0;                                                                            \
  ulong ks_out;                                                                              \
  if (col < b1)      { tr = tr_q; dst = sq;   n_out = a.nq; ks_out = a.ksq; w0 = col; }      \
  else if (col < b2) { tr = tr_k; dst = sk;   n_out = a.nk; ks_out = a.ksk; w0 = col - b1; } \
  else if (col < b3) { tr = tr_v; dst = sv;   n_out = a.nv; ks_out = a.ksv; w0 = col - b2; } \
  else               { tr = tr_g; dst = sg_s; n_out = a.ng; ks_out = a.ksg; w0 = col - b3; }

#define MG_EXL3_SINGLE_SMALL(BITS, NAME, MAX_M, NP)                                          \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                              \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* trellis [[buffer(1)]],                                             \
      device float* sums [[buffer(2)]],                                                      \
      constant MgExl3Args& a [[buffer(3)]],                                                  \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[NP];                                                              \
    mg_exl3_small_tile<BITS, MAX_M>(X, trellis, sums, a.rows, a.n, a.k, a.ks, a.ns,          \
                                    32u * tg.x, sg, lane, part);                             \
  }

#define MG_EXL3_SK4_SMALL(BITS, NAME, MAX_M, NP)                                             \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                              \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* trellis [[buffer(1)]],                                             \
      device float* sums [[buffer(2)]],                                                      \
      constant MgExl3Args& a [[buffer(3)]],                                                  \
      uint3 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[NP];                                                              \
    mg_exl3_sk4_small_tile<BITS, MAX_M>(X, trellis, sums, a.rows, a.n, a.k, a.ks, a.ns,      \
                                        32u * tg.x, tg.z, sg, lane, part);                   \
  }

#define MG_EXL3_GU_SMALL(BITS, NAME, MAX_M, NP)                                              \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                              \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* tr_g [[buffer(1)]],                                                \
      const device uchar* tr_u [[buffer(2)]],                                                \
      device float* sums_g [[buffer(3)]],                                                    \
      device float* sums_u [[buffer(4)]],                                                    \
      constant MgExl3GuArgs& a [[buffer(5)]],                                                \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[NP];                                                              \
    MG_EXL3_GU_SELECT();                                                                     \
    mg_exl3_small_tile<BITS, MAX_M>(X, tr, dst, a.rows, n_out, a.k, ks_out, a.ns, w0,        \
                                    sg, lane, part);                                         \
  }

#define MG_EXL3_QKVG_SMALL(BITS, NAME, MAX_M, NP)                                            \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                              \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* tr_q [[buffer(1)]],                                                \
      const device uchar* tr_k [[buffer(2)]],                                                \
      const device uchar* tr_v [[buffer(3)]],                                                \
      const device uchar* tr_g [[buffer(4)]],                                                \
      device float* sq [[buffer(5)]],                                                        \
      device float* sk [[buffer(6)]],                                                        \
      device float* sv [[buffer(7)]],                                                        \
      device float* sg_s [[buffer(8)]],                                                      \
      constant MgExl3QkvgArgs& a [[buffer(9)]],                                              \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[NP];                                                              \
    MG_EXL3_QKVG_SELECT();                                                                   \
    mg_exl3_small_tile<BITS, MAX_M>(X, tr, dst, a.rows, n_out, a.k, ks_out, a.ns, w0,        \
                                    sg, lane, part);                                         \
  }

#define MG_EXL3_DEFINE_K(BITS, TAG)                                                          \
  MG_EXL3_SINGLE_SMALL(BITS, mg_exl3_##TAG##_m1, 1u, 256)                                    \
  MG_EXL3_SINGLE_SMALL(BITS, mg_exl3_##TAG##_m2, 2u, 512)                                    \
  MG_EXL3_SINGLE_SMALL(BITS, mg_exl3_##TAG##_m4, 4u, 1024)                                   \
  MG_EXL3_SINGLE_SMALL(BITS, mg_exl3_##TAG##_m8, 8u, 2048)                                   \
  [[kernel, max_total_threads_per_threadgroup(256)]] void mg_exl3_##TAG##_m16(               \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* trellis [[buffer(1)]],                                             \
      device float* sums [[buffer(2)]],                                                      \
      constant MgExl3Args& a [[buffer(3)]],                                                  \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[2048];                                                            \
    mg_exl3_m16_tile<BITS>(X, trellis, sums, a.rows, a.n, a.k, a.ks, a.ns,                   \
                           32u * tg.x, sg, lane, part);                                      \
  }                                                                                          \
  [[kernel, max_total_threads_per_threadgroup(256)]] void mg_exl3_##TAG##_pf(                \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* trellis [[buffer(1)]],                                             \
      device float* sums [[buffer(2)]],                                                      \
      constant MgExl3Args& a [[buffer(3)]],                                                  \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[2048];                                                            \
    mg_exl3_pf_tile<BITS>(X, trellis, sums, a.rows, a.n, a.k, a.ks, a.ns,                    \
                          32u * tg.x, 32u * tg.y, sg, lane, part);                           \
  }                                                                                          \
  MG_EXL3_SK4_SMALL(BITS, mg_exl3_##TAG##_sk4_m1, 1u, 256)                                   \
  MG_EXL3_SK4_SMALL(BITS, mg_exl3_##TAG##_sk4_m2, 2u, 512)                                   \
  MG_EXL3_SK4_SMALL(BITS, mg_exl3_##TAG##_sk4_m4, 4u, 1024)                                  \
  MG_EXL3_SK4_SMALL(BITS, mg_exl3_##TAG##_sk4_m8, 8u, 2048)                                  \
  [[kernel, max_total_threads_per_threadgroup(256)]] void mg_exl3_##TAG##_sk4_m16(           \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* trellis [[buffer(1)]],                                             \
      device float* sums [[buffer(2)]],                                                      \
      constant MgExl3Args& a [[buffer(3)]],                                                  \
      uint3 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[2048];                                                            \
    mg_exl3_sk4_m16_tile<BITS>(X, trellis, sums, a.rows, a.n, a.k, a.ks, a.ns,               \
                               32u * tg.x, tg.z, sg, lane, part);                            \
  }                                                                                          \
  MG_EXL3_GU_SMALL(BITS, mg_exl3_##TAG##_gu_m1, 1u, 256)                                     \
  MG_EXL3_GU_SMALL(BITS, mg_exl3_##TAG##_gu_m2, 2u, 512)                                     \
  MG_EXL3_GU_SMALL(BITS, mg_exl3_##TAG##_gu_m4, 4u, 1024)                                    \
  MG_EXL3_GU_SMALL(BITS, mg_exl3_##TAG##_gu_m8, 8u, 2048)                                    \
  [[kernel, max_total_threads_per_threadgroup(256)]] void mg_exl3_##TAG##_gu_m16(            \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* tr_g [[buffer(1)]],                                                \
      const device uchar* tr_u [[buffer(2)]],                                                \
      device float* sums_g [[buffer(3)]],                                                    \
      device float* sums_u [[buffer(4)]],                                                    \
      constant MgExl3GuArgs& a [[buffer(5)]],                                                \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[2048];                                                            \
    MG_EXL3_GU_SELECT();                                                                     \
    mg_exl3_m16_tile<BITS>(X, tr, dst, a.rows, n_out, a.k, ks_out, a.ns, w0,                 \
                           sg, lane, part);                                                  \
  }                                                                                          \
  [[kernel, max_total_threads_per_threadgroup(256)]] void mg_exl3_##TAG##_gu_pf(             \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* tr_g [[buffer(1)]],                                                \
      const device uchar* tr_u [[buffer(2)]],                                                \
      device float* sums_g [[buffer(3)]],                                                    \
      device float* sums_u [[buffer(4)]],                                                    \
      constant MgExl3GuArgs& a [[buffer(5)]],                                                \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[2048];                                                            \
    MG_EXL3_GU_SELECT();                                                                     \
    mg_exl3_pf_tile<BITS>(X, tr, dst, a.rows, n_out, a.k, ks_out, a.ns, w0, 32u * tg.y,      \
                          sg, lane, part);                                                   \
  }                                                                                          \
  MG_EXL3_QKVG_SMALL(BITS, mg_exl3_##TAG##_qkvg_m1, 1u, 256)                                 \
  MG_EXL3_QKVG_SMALL(BITS, mg_exl3_##TAG##_qkvg_m2, 2u, 512)                                 \
  MG_EXL3_QKVG_SMALL(BITS, mg_exl3_##TAG##_qkvg_m4, 4u, 1024)                                \
  MG_EXL3_QKVG_SMALL(BITS, mg_exl3_##TAG##_qkvg_m8, 8u, 2048)                                \
  [[kernel, max_total_threads_per_threadgroup(256)]] void mg_exl3_##TAG##_qkvg_m16(          \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* tr_q [[buffer(1)]],                                                \
      const device uchar* tr_k [[buffer(2)]],                                                \
      const device uchar* tr_v [[buffer(3)]],                                                \
      const device uchar* tr_g [[buffer(4)]],                                                \
      device float* sq [[buffer(5)]],                                                        \
      device float* sk [[buffer(6)]],                                                        \
      device float* sv [[buffer(7)]],                                                        \
      device float* sg_s [[buffer(8)]],                                                      \
      constant MgExl3QkvgArgs& a [[buffer(9)]],                                              \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[2048];                                                            \
    MG_EXL3_QKVG_SELECT();                                                                   \
    mg_exl3_m16_tile<BITS>(X, tr, dst, a.rows, n_out, a.k, ks_out, a.ns, w0,                 \
                           sg, lane, part);                                                  \
  }                                                                                          \
  [[kernel, max_total_threads_per_threadgroup(256)]] void mg_exl3_##TAG##_qkvg_pf(           \
      const device half* X [[buffer(0)]],                                                    \
      const device uchar* tr_q [[buffer(1)]],                                                \
      const device uchar* tr_k [[buffer(2)]],                                                \
      const device uchar* tr_v [[buffer(3)]],                                                \
      const device uchar* tr_g [[buffer(4)]],                                                \
      device float* sq [[buffer(5)]],                                                        \
      device float* sk [[buffer(6)]],                                                        \
      device float* sv [[buffer(7)]],                                                        \
      device float* sg_s [[buffer(8)]],                                                      \
      constant MgExl3QkvgArgs& a [[buffer(9)]],                                              \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[2048];                                                            \
    MG_EXL3_QKVG_SELECT();                                                                   \
    mg_exl3_pf_tile<BITS>(X, tr, dst, a.rows, n_out, a.k, ks_out, a.ns, w0, 32u * tg.y,      \
                          sg, lane, part);                                                   \
  }                                                                                          \
  [[kernel, max_total_threads_per_threadgroup(128)]] void mg_exl3_##TAG##_deq_f16(           \
      const device uchar* trellis [[buffer(0)]],                                             \
      device half* W [[buffer(1)]],                                                          \
      constant MgExl3Args& a [[buffer(2)]],                                                  \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    mg_exl3_deq_f16_tile<BITS>(trellis, W, a.n, a.k, a.ks, a.ns, 32u * tg.x, 4u * tg.y + sg, lane); \
  }

MG_EXL3_DEFINE_K(3u, k3)
MG_EXL3_DEFINE_K(4u, k4)
MG_EXL3_DEFINE_K(5u, k5)

#endif
