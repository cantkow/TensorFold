// NemoChonk Metal 4 NAX 4.0 bpw EXL3 (mcg) dense projection kernels (pair-repacked [N/32, K/16, 256B]):
// 1..16 decode/verify rows (1-split & split-K4 with 1-step software prefetch), fused rot_out+clamped_relu2+rot_in,
// and 8-SG double-buffered M=128xN=128 (2x4 SG) cooperative-X + cooperative-W fused NAX prefill (zero deq_w DRAM).
#pragma METAL fp contract(off)
#include "nc_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include "../nax.h"
#endif

using namespace metal;

struct NcExl3RotInArgs {
  uint rows, k, x_stride, pad;
};

struct NcExl3RotOutArgs {
  uint rows, n, y_stride, splits;
};

struct NcExl3Relu2RotArgs {
  uint rows, n, splits, pad;
  float clamp_scale;
};

struct NcExl3DenseArgs {
  uint rows, n, k, pad;
  ulong ks, ns;
};

struct NcExl3Fp16GemmArgs {
  uint rows, n, k, swz;
  uint tn, tm, y_stride, pad1;
  float clamp_scale;
  uint pad2;
};

inline half nc_exl3_mcg(uint state) {
  const uint x = ((state * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const half2 p = as_type<half2>(x);
  return p.x + p.y;
}

// 128-point normalized Sylvester FWHT butterfly (bit-exact with core/exl3_projection.metal).
inline void nc_exl3_fwht128(thread float (&v)[4], uint lane) {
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

// 4-SG (128 thr) Rotate BF16 input [rows, k] with FP16 suh into FP16 rotated [rows, k].
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_exl3_rot_in(
    const device ushort* x [[buffer(0)]],
    const device half* suh [[buffer(1)]],
    device half* rotated [[buffer(2)]],
    constant NcExl3RotInArgs& a [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (row >= a.rows || base >= a.k) return;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint k = base + lane + 32u * j;
    v[j] = as_type<float>(uint(x[ulong(row) * a.x_stride + k]) << 16) * float(suh[k]);
  }
  nc_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    rotated[ulong(row) * a.k + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
  }
}

// 4-SG (128 thr) Output FWHT128 + svh scaling -> BF16 with arbitrary y_stride (supports 1-split or 4-split).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_exl3_rot_out(
    const device float* sums [[buffer(0)]],
    const device half* svh [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant NcExl3RotOutArgs& a [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (row >= a.rows || base >= a.n) return;
  const ulong stride = ulong(a.rows) * a.n;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const ulong off = ulong(row) * a.n + base + lane + 32u * j;
    float s = sums[off];
    if (a.splits == 4u) {
      s = s + sums[off + stride] + sums[off + 2u * stride] + sums[off + 3u * stride];
    }
    v[j] = s;
  }
  nc_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    y[ulong(row) * a.y_stride + col] = bfloat((v[j] * 0.08838834764831845f) * float(svh[col]));
  }
}

// 4-SG (128 thr) Fused W1 rot_out -> nc_clamped_relu2 -> W2 rot_in for Dense FFN & Shared Experts.
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_exl3_rot_out_relu2_rot_in(
    const device float* sums [[buffer(0)]],
    const device half* svh_w1 [[buffer(1)]],
    const device half* suh_w2 [[buffer(2)]],
    device half* act_rot [[buffer(3)]],
    constant NcExl3Relu2RotArgs& a [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (row >= a.rows || base >= a.n) return;
  const ulong stride = ulong(a.rows) * a.n;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const ulong off = ulong(row) * a.n + base + lane + 32u * j;
    float s = sums[off];
    if (a.splits == 4u) {
      s = s + sums[off + stride] + sums[off + 2u * stride] + sums[off + 3u * stride];
    }
    v[j] = s;
  }
  nc_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    const float x = float(bfloat((v[j] * 0.08838834764831845f) * float(svh_w1[col])));
    const float act = float(bfloat(nc_clamped_relu2(x, a.clamp_scale)));
    v[j] = act * float(suh_w2[col]);
  }
  nc_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    act_rot[ulong(row) * a.n + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
  }
}

// 4-SG (128 thr) FITQ 2.0 Output * srow (FP32) -> FWHT128 -> * svh (+-1 FP16) -> BF16.
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_fq2_rot_out(
    const device float* sums [[buffer(0)]],
    const device float* srow [[buffer(1)]],
    const device half* svh [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant NcExl3RotOutArgs& a [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (row >= a.rows || base >= a.n) return;
  const ulong stride = ulong(a.rows) * a.n;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    const ulong off = ulong(row) * a.n + col;
    float s = sums[off];
    if (a.splits == 4u) {
      s = s + sums[off + stride] + sums[off + 2u * stride] + sums[off + 3u * stride];
    }
    v[j] = s * srow[col];
  }
  nc_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    y[ulong(row) * a.y_stride + col] = bfloat((v[j] * 0.08838834764831845f) * float(svh[col]));
  }
}

// 4-SG (128 thr) Fused FITQ 2.0 W1 rot_out -> nc_clamped_relu2 -> W2 rot_in for Dense FFN & Shared Experts.
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_fq2_rot_out_relu2_rot_in(
    const device float* sums [[buffer(0)]],
    const device float* srow_w1 [[buffer(1)]],
    const device half* svh_w1 [[buffer(2)]],
    const device half* suh_w2 [[buffer(3)]],
    device half* act_rot [[buffer(4)]],
    constant NcExl3Relu2RotArgs& a [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (row >= a.rows || base >= a.n) return;
  const ulong stride = ulong(a.rows) * a.n;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    const ulong off = ulong(row) * a.n + col;
    float s = sums[off];
    if (a.splits == 4u) {
      s = s + sums[off + stride] + sums[off + 2u * stride] + sums[off + 3u * stride];
    }
    v[j] = s * srow_w1[col];
  }
  nc_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    const float x = float(bfloat((v[j] * 0.08838834764831845f) * float(svh_w1[col])));
    const float act = float(bfloat(nc_clamped_relu2(x, a.clamp_scale)));
    v[j] = act * float(suh_w2[col]);
  }
  nc_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    act_rot[ulong(row) * a.n + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

struct NcExl3Raw2 {
  uint a0, b0;
  uint2 a12, b12;
};

struct NcExl3Raw1 {
  uint a0;
  uint2 a12;
};

struct NcExl3Raw2K3 {
  uint a0, a1, a2;
  uint b0, b1, b2;
};

struct NcExl3Raw2K6 {
  uint a0, a1, a2, a3;
  uint b0, b1, b2, b3;
};

struct NcFq2Raw2K3 {
  uint2 a0, a1, af;
  uint2 b0, b1, bf;
};

inline uint nc_fq2_k0(uint t) {
  const uint lo = 0u - (t & 1u);
  const uint hi = 0u - ((t >> 1u) & 1u);
  const uint A = 0xA4B0A0D3u, B = 0x56A38BFBu, C = 0x67BC822Du, D = 0xED744423u;
  return A ^ (lo & (A ^ B)) ^ (hi & ((A ^ C) ^ (lo & (A ^ B ^ C ^ D))));
}

inline void nc_fq2_k3_idx(uint hx, uint hy, thread uint& p0, thread uint& p1, thread uint& pf,
                          thread uint& rs, thread uint& fsh, thread bool& turned0) {
  const uint t0 = 4u * hy + (hx >> 2u);
  const uint fb = (t0 * 8u + 488u) & 511u;
  const uint w0 = fb >> 5u;
  const uint w1 = (w0 + 1u) & 15u;
  const uint q0 = (w0 < 8u) ? (2u * w0) : (2u * (w0 - 8u) + 1u);
  const uint q1 = (w1 < 8u) ? (2u * w1) : (2u * (w1 - 8u) + 1u);
  p0 = q0 & ~1u;
  p1 = q1 & ~1u;
  turned0 = (q0 & 1u) != 0u;
  rs = 32u - (fb & 31u);
  pf = 16u + 2u * (t0 >> 3u);
  fsh = t0 & 7u;
}

inline void nc_fq2_pref2_k3(const device uint* t0, uint p0, uint p1, uint pf, thread NcFq2Raw2K3& r) {
  const device uint* t1 = t0 + 24u;
  r.a0 = *(const device uint2*)(t0 + p0);
  r.a1 = *(const device uint2*)(t0 + p1);
  r.af = *(const device uint2*)(t0 + pf);
  r.b0 = *(const device uint2*)(t1 + p0);
  r.b1 = *(const device uint2*)(t1 + p1);
  r.bf = *(const device uint2*)(t1 + pf);
}

template <typename R>
inline void nc_fq2_unpack2_k3(NcFq2Raw2K3 r, uint rs, uint fsh, bool turned0, uint k0, thread R& right) {
  const uint aw0_lo = turned0 ? r.a0.y : r.a0.x;
  const uint aw0_hi = turned0 ? r.a0.x : r.a0.y;
  const uint ax_lo = uint(as_type<ulong>(uint2(r.a1.x, aw0_lo)) >> rs);
  const uint ax_hi = uint(as_type<ulong>(uint2(r.a1.y, aw0_hi)) >> rs);
  const uint aA_lo = ax_lo * k0;
  const uint aA_hi = ax_hi * k0;
  const uint aq_lo = (aA_lo - 15u * ((aA_lo >> 4u) & 0x0F0F0F0Fu)) + 8u * ((r.af.x >> fsh) & 0x01010101u);
  const uint aq_hi = (aA_hi - 15u * ((aA_hi >> 4u) & 0x0F0F0F0Fu)) + 8u * ((r.af.y >> fsh) & 0x01010101u);
  const half4 ah0 = half4(as_type<uchar4>(aq_lo)) - half(19.0h);
  const half4 ah1 = half4(as_type<uchar4>(aq_hi)) - half(19.0h);

  const uint bw0_lo = turned0 ? r.b0.y : r.b0.x;
  const uint bw0_hi = turned0 ? r.b0.x : r.b0.y;
  const uint bx_lo = uint(as_type<ulong>(uint2(r.b1.x, bw0_lo)) >> rs);
  const uint bx_hi = uint(as_type<ulong>(uint2(r.b1.y, bw0_hi)) >> rs);
  const uint bA_lo = bx_lo * k0;
  const uint bA_hi = bx_hi * k0;
  const uint bq_lo = (bA_lo - 15u * ((bA_lo >> 4u) & 0x0F0F0F0Fu)) + 8u * ((r.bf.x >> fsh) & 0x01010101u);
  const uint bq_hi = (bA_hi - 15u * ((bA_hi >> 4u) & 0x0F0F0F0Fu)) + 8u * ((r.bf.y >> fsh) & 0x01010101u);
  const half4 bh0 = half4(as_type<uchar4>(bq_lo)) - half(19.0h);
  const half4 bh1 = half4(as_type<uchar4>(bq_hi)) - half(19.0h);

  right[0]  = ah0[0]; right[1]  = ah0[1]; right[2]  = ah0[2]; right[3]  = ah0[3];
  right[4]  = ah1[0]; right[5]  = ah1[1]; right[6]  = ah1[2]; right[7]  = ah1[3];
  right[8]  = bh0[0]; right[9]  = bh0[1]; right[10] = bh0[2]; right[11] = bh0[3];
  right[12] = bh1[0]; right[13] = bh1[1]; right[14] = bh1[2]; right[15] = bh1[3];
}

inline void nc_exl3_k3_idx(uint hx, uint hy, thread uint& s0, thread uint& s1, thread uint& s2, thread uint& rs) {
  const uint p0 = (4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3);
  const uint start0 = ((p0 >> 1) * 6u + 755u) % 768u;
  s0 = start0 >> 5;
  rs = 32u - (start0 & 31u);
  s1 = (s0 + 1u == 24u) ? 0u : (s0 + 1u);
  s2 = (s1 + 1u == 24u) ? 0u : (s1 + 1u);
}

inline void nc_exl3_k6_idx(uint hx, uint hy, thread uint& s0, thread uint& s1, thread uint& s2, thread uint& s3, thread uint& rs) {
  const uint p0 = (4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3);
  const uint start0 = (p0 * 6u + 1526u) % 1536u;
  s0 = start0 >> 5;
  rs = 32u - (start0 & 31u);
  s1 = (s0 + 1u == 48u) ? 0u : (s0 + 1u);
  s2 = (s1 + 1u == 48u) ? 0u : (s1 + 1u);
  s3 = (s2 + 1u == 48u) ? 0u : (s2 + 1u);
}

inline void nc_exl3_pref2_k3(const device uint* t0, uint s0, uint s1, uint s2, thread NcExl3Raw2K3& r) {
  const device uint* t1 = t0 + 24u;
  r.a0 = t0[s0]; r.a1 = t0[s1]; r.a2 = t0[s2];
  r.b0 = t1[s0]; r.b1 = t1[s1]; r.b2 = t1[s2];
}

inline void nc_exl3_pref2_k6(const device uint* t0, uint s0, uint s1, uint s2, uint s3, thread NcExl3Raw2K6& r) {
  const device uint* t1 = t0 + 48u;
  r.a0 = t0[s0]; r.a1 = t0[s1]; r.a2 = t0[s2]; r.a3 = t0[s3];
  r.b0 = t1[s0]; r.b1 = t1[s1]; r.b2 = t1[s2]; r.b3 = t1[s3];
}

template <typename R>
inline void nc_exl3_unpack2_k3(NcExl3Raw2K3 r, uint rs, thread R& right) {
  const uint w0a = uint(as_type<ulong>(uint2(r.a1, r.a0)) >> rs);
  const uint w1a = uint(as_type<ulong>(uint2(r.a2, r.a1)) >> rs);
  const uint ua  = uint(as_type<ulong>(uint2(w1a, w0a)) >> 21u);
  const uint w0b = uint(as_type<ulong>(uint2(r.b1, r.b0)) >> rs);
  const uint w1b = uint(as_type<ulong>(uint2(r.b2, r.b1)) >> rs);
  const uint ub  = uint(as_type<ulong>(uint2(w1b, w0b)) >> 21u);
  right[0]  = nc_exl3_mcg(ushort(w0a >> 16u)); right[1]  = nc_exl3_mcg(ushort(w0a >> 13u));
  right[2]  = nc_exl3_mcg(ushort(ua >> 3u));   right[3]  = nc_exl3_mcg(ushort(ua));
  right[4]  = nc_exl3_mcg(ushort(w0a >> 4u));  right[5]  = nc_exl3_mcg(ushort(w0a >> 1u));
  right[6]  = nc_exl3_mcg(ushort(w1a >> 12u)); right[7]  = nc_exl3_mcg(ushort(w1a >> 9u));
  right[8]  = nc_exl3_mcg(ushort(w0b >> 16u)); right[9]  = nc_exl3_mcg(ushort(w0b >> 13u));
  right[10] = nc_exl3_mcg(ushort(ub >> 3u));   right[11] = nc_exl3_mcg(ushort(ub));
  right[12] = nc_exl3_mcg(ushort(w0b >> 4u));  right[13] = nc_exl3_mcg(ushort(w0b >> 1u));
  right[14] = nc_exl3_mcg(ushort(w1b >> 12u)); right[15] = nc_exl3_mcg(ushort(w1b >> 9u));
}

template <typename R>
inline void nc_exl3_unpack2_k6(NcExl3Raw2K6 r, uint rs, thread R& right) {
  const uint w0a = uint(as_type<ulong>(uint2(r.a1, r.a0)) >> rs);
  const uint w1a = uint(as_type<ulong>(uint2(r.a2, r.a1)) >> rs);
  const uint w2a = uint(as_type<ulong>(uint2(r.a3, r.a2)) >> rs);
  const uint u01a = uint(as_type<ulong>(uint2(w1a, w0a)) >> 18u);
  const uint u12a = uint(as_type<ulong>(uint2(w2a, w1a)) >> 26u);
  const uint w0b = uint(as_type<ulong>(uint2(r.b1, r.b0)) >> rs);
  const uint w1b = uint(as_type<ulong>(uint2(r.b2, r.b1)) >> rs);
  const uint w2b = uint(as_type<ulong>(uint2(r.b3, r.b2)) >> rs);
  const uint u01b = uint(as_type<ulong>(uint2(w1b, w0b)) >> 18u);
  const uint u12b = uint(as_type<ulong>(uint2(w2b, w1b)) >> 26u);
  right[0]  = nc_exl3_mcg(ushort(w0a >> 16u)); right[1]  = nc_exl3_mcg(ushort(w0a >> 10u));
  right[2]  = nc_exl3_mcg(ushort(w1a));        right[3]  = nc_exl3_mcg(ushort(u12a));
  right[4]  = nc_exl3_mcg(ushort(u01a >> 6u)); right[5]  = nc_exl3_mcg(ushort(u01a));
  right[6]  = nc_exl3_mcg(ushort(w2a >> 8u));  right[7]  = nc_exl3_mcg(ushort(w2a >> 2u));
  right[8]  = nc_exl3_mcg(ushort(w0b >> 16u)); right[9]  = nc_exl3_mcg(ushort(w0b >> 10u));
  right[10] = nc_exl3_mcg(ushort(w1b));        right[11] = nc_exl3_mcg(ushort(u12b));
  right[12] = nc_exl3_mcg(ushort(u01b >> 6u)); right[13] = nc_exl3_mcg(ushort(u01b));
  right[14] = nc_exl3_mcg(ushort(w2b >> 8u));  right[15] = nc_exl3_mcg(ushort(w2b >> 2u));
}

inline void nc_exl3_pref2(const device uint* t0, uint s0, uint s1, thread NcExl3Raw2& r) {
  const device uint* t1 = t0 + 32u;
  r.a0 = t0[s0];
  r.a12 = *(const device uint2*)(t0 + s1);
  r.b0 = t1[s0];
  r.b12 = *(const device uint2*)(t1 + s1);
}

inline void nc_exl3_pref1(const device uint* t0, uint s0, uint s1, thread NcExl3Raw1& r) {
  r.a0 = t0[s0];
  r.a12 = *(const device uint2*)(t0 + s1);
}

template <typename R>
inline void nc_exl3_unpack2(NcExl3Raw2 r, uint sl, thread R& right) {
  const uint a0 = r.a0, a1 = r.a12.x, a2 = r.a12.y;
  const uint b0 = r.b0, b1 = r.b12.x, b2 = r.b12.y;
  const uint sh_d = 24u - sl, sh_dl = 8u + sl, sh_e = 12u - sl, sh_f = 8u - sl;
  const uint u0 = (a0 << sh_dl) | (a1 >> sh_d);
  const uint u1 = (a1 << sh_dl) | (a2 >> sh_d);
  const uint v0 = (b0 << sh_dl) | (b1 >> sh_d);
  const uint v1 = (b1 << sh_dl) | (b2 >> sh_d);
  right[0]  = nc_exl3_mcg(ushort(u0 >> 4u)); right[1]  = nc_exl3_mcg(ushort(u0));
  right[4]  = nc_exl3_mcg(ushort(a1 >> sh_e)); right[5]  = nc_exl3_mcg(ushort(a1 >> sh_f));
  right[2]  = nc_exl3_mcg(ushort(u1 >> 4u)); right[3]  = nc_exl3_mcg(ushort(u1));
  right[6]  = nc_exl3_mcg(ushort(a2 >> sh_e)); right[7]  = nc_exl3_mcg(ushort(a2 >> sh_f));
  right[8]  = nc_exl3_mcg(ushort(v0 >> 4u)); right[9]  = nc_exl3_mcg(ushort(v0));
  right[12] = nc_exl3_mcg(ushort(b1 >> sh_e)); right[13] = nc_exl3_mcg(ushort(b1 >> sh_f));
  right[10] = nc_exl3_mcg(ushort(v1 >> 4u)); right[11] = nc_exl3_mcg(ushort(v1));
  right[14] = nc_exl3_mcg(ushort(b2 >> sh_e)); right[15] = nc_exl3_mcg(ushort(b2 >> sh_f));
}

inline void nc_exl3_unpack1(NcExl3Raw1 r, uint sl, thread half (&w)[8]) {
  const uint a0 = r.a0, a1 = r.a12.x, a2 = r.a12.y;
  const uint sh_d = 24u - sl, sh_dl = 8u + sl, sh_e = 12u - sl, sh_f = 8u - sl;
  const uint u0 = (a0 << sh_dl) | (a1 >> sh_d);
  const uint u1 = (a1 << sh_dl) | (a2 >> sh_d);
  w[0] = nc_exl3_mcg(ushort(u0 >> 4u)); w[1] = nc_exl3_mcg(ushort(u0));
  w[4] = nc_exl3_mcg(ushort(a1 >> sh_e)); w[5] = nc_exl3_mcg(ushort(a1 >> sh_f));
  w[2] = nc_exl3_mcg(ushort(u1 >> 4u)); w[3] = nc_exl3_mcg(ushort(u1));
  w[6] = nc_exl3_mcg(ushort(a2 >> sh_e)); w[7] = nc_exl3_mcg(ushort(a2 >> sh_f));
}

// Decode / verify EXL3 dense matmul on pair-repacked [N/32, K/16, PAIR_B] trellises with 1-step software prefetch.
template <uint K2, uint MAX_M, bool SK4>
inline void nc_exl3_small_impl(
    const device half* X,
    const device uchar* trellis,
    device float* sums,
    uint rows,
    uint n,
    uint K,
    ulong ns,
    uint tg_x,
    uint split_id,
    uint sg,
    uint lane,
    threadgroup float* part) {
  constexpr ulong PAIR_B = (K2 == 103u) ? 192ul : (ulong(K2) * 32ul);
  const uint w0 = 32u * tg_x;
  if (w0 >= n) return;
  const uint k_tiles = K >> 4;
  const uint n_parts = SK4 ? 32u : 8u;
  const uint my_p = SK4 ? (split_id * 8u + sg) : sg;
  const uint kt0 = (k_tiles * my_p) / n_parts;
  const uint kt1 = (k_tiles * (my_p + 1u)) / n_parts;
  const uint steps = kt1 - kt0;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  uint s0 = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
  uint s1 = (s0 + 1u) & 31u;
  uint s2 = 0u, s3 = 0u, rs = 0u, fsh = 0u;
  bool turned0 = false;
  const uint fq_k0 = nc_fq2_k0(hx >> 2u);
  const uint sl = lane & 8u;
  if constexpr (K2 == 6u) nc_exl3_k3_idx(hx, hy, s0, s1, s2, rs);
  else if constexpr (K2 == 12u) nc_exl3_k6_idx(hx, hy, s0, s1, s2, s3, rs);
  else if constexpr (K2 == 103u) nc_fq2_k3_idx(hx, hy, s0, s1, s2, rs, fsh, turned0);
  const device uchar* r0 = trellis + ulong(tg_x) * ns + ulong(kt0) * PAIR_B;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                             metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) {
    acc[e] = 0.0f;
    if constexpr (MAX_M > 16u) acc1[e] = 0.0f;
  }

  constexpr bool HAS_HI = (MAX_M > 8u);
  constexpr bool HAS_32 = (MAX_M > 16u);
  const bool live0 = hy < rows;
  const bool live1 = HAS_HI && ((hy + 8u) < rows);
  const bool live2 = HAS_32 && ((hy + 16u) < rows);
  const bool live3 = HAS_32 && ((hy + 24u) < rows);
  const ulong k8 = ulong(8u) * K;
  const device half* x0 = X + ulong(hy) * K + hx + 16u * kt0;
  if constexpr (!HAS_HI) {
    left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0);
  }

  NcExl3Raw2 cur_raw;
  NcExl3Raw2K3 cur_raw3;
  NcExl3Raw2K6 cur_raw6;
  NcFq2Raw2K3 cur_fq3;
  if (steps > 0u) {
    if constexpr (K2 == 6u) nc_exl3_pref2_k3(reinterpret_cast<const device uint*>(r0), s0, s1, s2, cur_raw3);
    else if constexpr (K2 == 12u) nc_exl3_pref2_k6(reinterpret_cast<const device uint*>(r0), s0, s1, s2, s3, cur_raw6);
    else if constexpr (K2 == 103u) nc_fq2_pref2_k3(reinterpret_cast<const device uint*>(r0), s0, s1, s2, cur_fq3);
    else nc_exl3_pref2(reinterpret_cast<const device uint*>(r0), s0, s1, cur_raw);
    r0 += PAIR_B;
  }
  for (uint step = 0u; step < steps; ++step) {
    NcExl3Raw2 nxt_raw;
    NcExl3Raw2K3 nxt_raw3;
    NcExl3Raw2K6 nxt_raw6;
    NcFq2Raw2K3 nxt_fq3;
    if (step + 1u < steps) {
      if constexpr (K2 == 6u) nc_exl3_pref2_k3(reinterpret_cast<const device uint*>(r0), s0, s1, s2, nxt_raw3);
      else if constexpr (K2 == 12u) nc_exl3_pref2_k6(reinterpret_cast<const device uint*>(r0), s0, s1, s2, s3, nxt_raw6);
      else if constexpr (K2 == 103u) nc_fq2_pref2_k3(reinterpret_cast<const device uint*>(r0), s0, s1, s2, nxt_fq3);
      else nc_exl3_pref2(reinterpret_cast<const device uint*>(r0), s0, s1, nxt_raw);
      r0 += PAIR_B;
    }
    const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
    if constexpr (HAS_HI) {
      const half4 lx1 = live1 ? *(const device half4*)(x0 + k8) : half4(half(0.0));
      left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
    }
    if constexpr (K2 == 6u) nc_exl3_unpack2_k3(cur_raw3, rs, right);
    else if constexpr (K2 == 12u) nc_exl3_unpack2_k6(cur_raw6, rs, right);
    else if constexpr (K2 == 103u) nc_fq2_unpack2_k3(cur_fq3, rs, fsh, turned0, fq_k0, right);
    else nc_exl3_unpack2(cur_raw, sl, right);
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    op.run(left, right, acc);
    if constexpr (HAS_32) {
      if (rows > 16u) {
        const half4 lx2 = live2 ? *(const device half4*)(x0 + 2ul * k8) : half4(half(0.0));
        const half4 lx3 = live3 ? *(const device half4*)(x0 + 3ul * k8) : half4(half(0.0));
        left[0] = lx2[0]; left[1] = lx2[1]; left[2] = lx2[2]; left[3] = lx2[3];
        left[4] = lx3[0]; left[5] = lx3[1]; left[6] = lx3[2]; left[7] = lx3[3];
        op.run(left, right, acc1);
      }
    }
    x0 += 16u;
    if constexpr (K2 == 6u) cur_raw3 = nxt_raw3;
    else if constexpr (K2 == 12u) cur_raw6 = nxt_raw6;
    else if constexpr (K2 == 103u) cur_fq3 = nxt_fq3;
    else cur_raw = nxt_raw;
  }

  constexpr uint PM = HAS_HI ? 8u : MAX_M;
  if (live0) {
    const uint base = (sg * PM + hy) * 32u + hx;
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
    for (uint o = 1u; o < 8u; ++o) v += part[(o * PM + sg) * 32u + lane];
    const ulong dst_row = SK4 ? (ulong(split_id) * rows + sg) : ulong(sg);
    sums[dst_row * n + w0 + lane] = v;
  }
  if constexpr (HAS_HI) {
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
        const ulong dst_row = SK4 ? (ulong(split_id) * rows + sg + 8u) : ulong(sg + 8u);
        sums[dst_row * n + w0 + lane] = v;
      }
    }
  }
  if constexpr (HAS_32) {
    if (rows > 16u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (live2) {
        const uint base2 = (sg * 8u + hy) * 32u + hx;
        TF_UNROLL
        for (short e = 0; e < 4; ++e) {
          part[base2 + uint(e)] = acc1[e];
          part[base2 + 16u + uint(e)] = acc1[8 + e];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg + 16u < rows) {
        float v = part[sg * 32u + lane];
        TF_UNROLL
        for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
        const ulong dst_row = SK4 ? (ulong(split_id) * rows + sg + 16u) : ulong(sg + 16u);
        sums[dst_row * n + w0 + lane] = v;
      }
    }
    if (rows > 24u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (live3) {
        const uint base3 = (sg * 8u + hy) * 32u + hx;
        TF_UNROLL
        for (short e = 0; e < 4; ++e) {
          part[base3 + uint(e)] = acc1[4 + e];
          part[base3 + 16u + uint(e)] = acc1[12 + e];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg + 24u < rows) {
        float v = part[sg * 32u + lane];
        TF_UNROLL
        for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
        const ulong dst_row = SK4 ? (ulong(split_id) * rows + sg + 24u) : ulong(sg + 24u);
        sums[dst_row * n + w0 + lane] = v;
      }
    }
  }
}

#define NC_EXL3_KERNEL(NAME, K2, MAX_M, NP)                                               \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                           \
      const device half* X [[buffer(0)]],                                                 \
      const device uchar* trellis [[buffer(1)]],                                          \
      device float* sums [[buffer(2)]],                                                   \
      constant NcExl3DenseArgs& a [[buffer(3)]],                                          \
      uint2 tg [[threadgroup_position_in_grid]],                                          \
      uint sg [[simdgroup_index_in_threadgroup]],                                         \
      uint lane [[thread_index_in_simdgroup]]) {                                          \
    threadgroup float part[NP];                                                           \
    nc_exl3_small_impl<K2, MAX_M, false>(X, trellis, sums, a.rows, a.n, a.k, a.ns,        \
                                         tg.x, 0u, sg, lane, part);                       \
  }

#define NC_EXL3_SK4_KERNEL(NAME, K2, MAX_M, NP)                                           \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                           \
      const device half* X [[buffer(0)]],                                                 \
      const device uchar* trellis [[buffer(1)]],                                          \
      device float* sums [[buffer(2)]],                                                   \
      constant NcExl3DenseArgs& a [[buffer(3)]],                                          \
      uint3 tg [[threadgroup_position_in_grid]],                                          \
      uint sg [[simdgroup_index_in_threadgroup]],                                         \
      uint lane [[thread_index_in_simdgroup]]) {                                          \
    threadgroup float part[NP];                                                           \
    nc_exl3_small_impl<K2, MAX_M, true>(X, trellis, sums, a.rows, a.n, a.k, a.ns,         \
                                        tg.x, tg.z, sg, lane, part);                      \
  }

NC_EXL3_KERNEL(nc_exl3_k6_m1, 12u, 1u, 256)
NC_EXL3_KERNEL(nc_exl3_k6_m2, 12u, 2u, 512)
NC_EXL3_KERNEL(nc_exl3_k6_m4, 12u, 4u, 1024)
NC_EXL3_KERNEL(nc_exl3_k6_m8, 12u, 8u, 2048)
NC_EXL3_KERNEL(nc_exl3_k6_m16, 12u, 16u, 2048)
NC_EXL3_KERNEL(nc_exl3_k6_m32, 12u, 32u, 2048)

NC_EXL3_SK4_KERNEL(nc_exl3_k6_sk4_m1, 12u, 1u, 256)
NC_EXL3_SK4_KERNEL(nc_exl3_k6_sk4_m2, 12u, 2u, 512)
NC_EXL3_SK4_KERNEL(nc_exl3_k6_sk4_m4, 12u, 4u, 1024)
NC_EXL3_SK4_KERNEL(nc_exl3_k6_sk4_m8, 12u, 8u, 2048)
NC_EXL3_SK4_KERNEL(nc_exl3_k6_sk4_m16, 12u, 16u, 2048)
NC_EXL3_SK4_KERNEL(nc_exl3_k6_sk4_m32, 12u, 32u, 2048)

NC_EXL3_KERNEL(nc_exl3_k4_m1, 8u, 1u, 256)
NC_EXL3_KERNEL(nc_exl3_k4_m2, 8u, 2u, 512)
NC_EXL3_KERNEL(nc_exl3_k4_m4, 8u, 4u, 1024)
NC_EXL3_KERNEL(nc_exl3_k4_m8, 8u, 8u, 2048)
NC_EXL3_KERNEL(nc_exl3_k4_m16, 8u, 16u, 2048)
NC_EXL3_KERNEL(nc_exl3_k4_m32, 8u, 32u, 2048)

NC_EXL3_SK4_KERNEL(nc_exl3_k4_sk4_m1, 8u, 1u, 256)
NC_EXL3_SK4_KERNEL(nc_exl3_k4_sk4_m2, 8u, 2u, 512)
NC_EXL3_SK4_KERNEL(nc_exl3_k4_sk4_m4, 8u, 4u, 1024)
NC_EXL3_SK4_KERNEL(nc_exl3_k4_sk4_m8, 8u, 8u, 2048)
NC_EXL3_SK4_KERNEL(nc_exl3_k4_sk4_m16, 8u, 16u, 2048)
NC_EXL3_SK4_KERNEL(nc_exl3_k4_sk4_m32, 8u, 32u, 2048)

NC_EXL3_KERNEL(nc_exl3_k3_m1, 6u, 1u, 256)
NC_EXL3_KERNEL(nc_exl3_k3_m2, 6u, 2u, 512)
NC_EXL3_KERNEL(nc_exl3_k3_m4, 6u, 4u, 1024)
NC_EXL3_KERNEL(nc_exl3_k3_m8, 6u, 8u, 2048)
NC_EXL3_KERNEL(nc_exl3_k3_m16, 6u, 16u, 2048)
NC_EXL3_KERNEL(nc_exl3_k3_m32, 6u, 32u, 2048)

NC_EXL3_SK4_KERNEL(nc_exl3_k3_sk4_m1, 6u, 1u, 256)
NC_EXL3_SK4_KERNEL(nc_exl3_k3_sk4_m2, 6u, 2u, 512)
NC_EXL3_SK4_KERNEL(nc_exl3_k3_sk4_m4, 6u, 4u, 1024)
NC_EXL3_SK4_KERNEL(nc_exl3_k3_sk4_m8, 6u, 8u, 2048)
NC_EXL3_SK4_KERNEL(nc_exl3_k3_sk4_m16, 6u, 16u, 2048)
NC_EXL3_SK4_KERNEL(nc_exl3_k3_sk4_m32, 6u, 32u, 2048)

NC_EXL3_KERNEL(nc_fq2_k3_m1, 103u, 1u, 256)
NC_EXL3_KERNEL(nc_fq2_k3_m2, 103u, 2u, 512)
NC_EXL3_KERNEL(nc_fq2_k3_m4, 103u, 4u, 1024)
NC_EXL3_KERNEL(nc_fq2_k3_m8, 103u, 8u, 2048)
NC_EXL3_KERNEL(nc_fq2_k3_m16, 103u, 16u, 2048)
NC_EXL3_KERNEL(nc_fq2_k3_m32, 103u, 32u, 2048)

NC_EXL3_SK4_KERNEL(nc_fq2_k3_sk4_m1, 103u, 1u, 256)
NC_EXL3_SK4_KERNEL(nc_fq2_k3_sk4_m2, 103u, 2u, 512)
NC_EXL3_SK4_KERNEL(nc_fq2_k3_sk4_m4, 103u, 4u, 1024)
NC_EXL3_SK4_KERNEL(nc_fq2_k3_sk4_m8, 103u, 8u, 2048)
NC_EXL3_SK4_KERNEL(nc_fq2_k3_sk4_m16, 103u, 16u, 2048)
NC_EXL3_SK4_KERNEL(nc_fq2_k3_sk4_m32, 103u, 32u, 2048)

// Dequantize pair-repacked 6.0 / 4.0 / 3.0 bpw mcg trellis [N/32, K/16, PAIR_B] -> FP16 W [N, K] (overlaps with rot_in!).
template <uint K2>
inline void nc_exl3_deq_f16_impl(
    const device uchar* trellis,
    device half* W,
    constant NcExl3DenseArgs& a,
    uint2 tg,
    uint sg,
    uint lane) {
  constexpr ulong PAIR_B = ulong(K2) * 32ul;
  const uint pair_n = tg.x;
  const uint w0 = 32u * pair_n;
  const uint kt = 4u * tg.y + sg;
  if (w0 >= a.n || kt * 16u >= a.k) return;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const device uchar* r0 = trellis + ulong(pair_n) * a.ns + ulong(kt) * PAIR_B;
  half w[16];
  if constexpr (K2 == 6u) {
    uint s0, s1, s2, rs;
    nc_exl3_k3_idx(hx, hy, s0, s1, s2, rs);
    NcExl3Raw2K3 raw;
    nc_exl3_pref2_k3(reinterpret_cast<const device uint*>(r0), s0, s1, s2, raw);
    nc_exl3_unpack2_k3(raw, rs, w);
  } else if constexpr (K2 == 12u) {
    uint s0, s1, s2, s3, rs;
    nc_exl3_k6_idx(hx, hy, s0, s1, s2, s3, rs);
    NcExl3Raw2K6 raw;
    nc_exl3_pref2_k6(reinterpret_cast<const device uint*>(r0), s0, s1, s2, s3, raw);
    nc_exl3_unpack2_k6(raw, rs, w);
  } else {
    const uint s0 = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
    const uint s1 = (s0 + 1u) & 31u;
    const uint sl = lane & 8u;
    NcExl3Raw2 raw;
    nc_exl3_pref2(reinterpret_cast<const device uint*>(r0), s0, s1, raw);
    nc_exl3_unpack2(raw, sl, w);
  }
  const uint k0 = kt * 16u + hx;
  *reinterpret_cast<device half4*>(W + ulong(w0 + hy) * a.k + k0) = half4(w[0], w[1], w[2], w[3]);
  *reinterpret_cast<device half4*>(W + ulong(w0 + 8u + hy) * a.k + k0) = half4(w[4], w[5], w[6], w[7]);
  *reinterpret_cast<device half4*>(W + ulong(w0 + 16u + hy) * a.k + k0) = half4(w[8], w[9], w[10], w[11]);
  *reinterpret_cast<device half4*>(W + ulong(w0 + 24u + hy) * a.k + k0) = half4(w[12], w[13], w[14], w[15]);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_exl3_k6_deq_f16(
    const device uchar* trellis [[buffer(0)]],
    device half* W [[buffer(1)]],
    constant NcExl3DenseArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  nc_exl3_deq_f16_impl<12u>(trellis, W, a, tg, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_exl3_k4_deq_f16(
    const device uchar* trellis [[buffer(0)]],
    device half* W [[buffer(1)]],
    constant NcExl3DenseArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  nc_exl3_deq_f16_impl<8u>(trellis, W, a, tg, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_exl3_k3_deq_f16(
    const device uchar* trellis [[buffer(0)]],
    device half* W [[buffer(1)]],
    constant NcExl3DenseArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  nc_exl3_deq_f16_impl<6u>(trellis, W, a, tg, sg, lane);
}

// Dequantize pair-repacked FITQ 2.0 Fq3 [N/32, K/16, 192B] * FP32 srow -> FP16 W_rot [N, K].
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_fq2_k3_deq_f16(
    const device uchar* trellis [[buffer(0)]],
    const device float* srow [[buffer(1)]],
    device half* W [[buffer(2)]],
    constant NcExl3DenseArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint pair_n = tg.x;
  const uint w0 = 32u * pair_n;
  const uint kt = 4u * tg.y + sg;
  if (w0 >= a.n || kt * 16u >= a.k) return;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const device uchar* r0 = trellis + ulong(pair_n) * a.ns + ulong(kt) * 192ul;
  uint p0, p1, pf, rs, fsh;
  bool turned0;
  nc_fq2_k3_idx(hx, hy, p0, p1, pf, rs, fsh, turned0);
  NcFq2Raw2K3 raw;
  nc_fq2_pref2_k3(reinterpret_cast<const device uint*>(r0), p0, p1, pf, raw);
  half w[16];
  nc_fq2_unpack2_k3(raw, rs, fsh, turned0, nc_fq2_k0(hx >> 2u), w);
  const float s0 = srow[w0 + hy];
  const float s1 = srow[w0 + 8u + hy];
  const float s2 = srow[w0 + 16u + hy];
  const float s3 = srow[w0 + 24u + hy];
  const uint k0 = kt * 16u + hx;
  *reinterpret_cast<device half4*>(W + ulong(w0 + hy) * a.k + k0) = half4(float4(w[0], w[1], w[2], w[3]) * s0);
  *reinterpret_cast<device half4*>(W + ulong(w0 + 8u + hy) * a.k + k0) = half4(float4(w[4], w[5], w[6], w[7]) * s1);
  *reinterpret_cast<device half4*>(W + ulong(w0 + 16u + hy) * a.k + k0) = half4(float4(w[8], w[9], w[10], w[11]) * s2);
  *reinterpret_cast<device half4*>(W + ulong(w0 + 24u + hy) * a.k + k0) = half4(float4(w[12], w[13], w[14], w[15]) * s3);
}

// Exact FP32-accumulated 16x32x16 NAX MMA (relaxed_precision = false) for prefill GEMM.
template <bool TA, bool TB>
inline void nc_exl3_mma_16x32_exact(
    thread tfp::frag<float>& lo,
    thread tfp::frag<float>& hi,
    thread const tfp::frag<half>& a,
    thread const tfp::frag<half>& b0,
    thread const tfp::frag<half>& b1) {
  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, TA, TB, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>,
      metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 8; ++e) {
    left[e] = a[e];
    right[e] = b0[e];
    right[8 + e] = b1[e];
    acc[e] = lo[e];
    acc[8 + e] = hi[e];
  }
  op.run(left, right, acc);
  TF_UNROLL
  for (short e = 0; e < 8; ++e) {
    lo[e] = acc[e];
    hi[e] = acc[8 + e];
  }
}

// Pure FP16xFP16->FP32 (64x128 or 128x128)x128 2D-L2-blocked NAX GEMM (zero TG-SRAM in K-loop!) + FUSED FWHT128 epilogue!
// TM_SG=2 (64x128, 2-3 TGs/core high occupancy) for K<=8192; TM_SG=4 (128x128, 2x W reuse) for K>8192 (DenseFFN W2).
template <bool RELU2_ROT, uint TM_SG>
inline void nc_exl3_fp16_gemm_fused_impl(
    const device half* X,
    const device half* W,
    const device half* svh,
    const device half* suh_w2,
    device bfloat* y_bf16,
    device half* act_rot,
    constant NcExl3Fp16GemmArgs& a,
    uint2 tg,
    uint sg,
    uint lane,
    threadgroup float* stage) {
  constexpr uint BM_SG = TM_SG * 16u;
  constexpr uint BM_TG = BM_SG * 2u;
  const uint mb_log = a.swz;
  const uint nb_log = a.pad1;
  const uint blk_log = mb_log + nb_log;
  const uint b_n = tg.x >> blk_log;
  const uint in_b = tg.x & ((1u << blk_log) - 1u);
  const uint ty = (tg.y << mb_log) + (in_b >> nb_log);
  const uint tx = (b_n << nb_log) + (in_b & ((1u << nb_log) - 1u));
  if (tx >= a.tn || ty >= a.tm) return;

  const uint g0 = ty * BM_TG;
  const uint base128 = tx * 128u;
  if (base128 >= a.n) return;
  const uint sg_m = sg >> 2u;
  const uint sg_n = sg & 3u;
  const uint row0 = g0 + sg_m * BM_SG;
  const uint col0 = base128 + sg_n * 32u;
  const bool active_n = (col0 < a.n);
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const bool full_m = (row0 + BM_SG <= a.rows);
  const bool live_sg = (row0 < a.rows) && active_n;

  tfp::frag<float> acc[TM_SG][2];
  TF_UNROLL
  for (short i = 0; i < short(TM_SG); ++i) {
    TF_UNROLL
    for (short j = 0; j < 2; ++j) acc[i][j] = tfp::frag<float>(0.0f);
  }

  const uint rem = (row0 + hy < a.rows) ? (a.rows - (row0 + hy)) : 0u;
  const ulong s8 = ulong(8u) * a.k;
  const device half* xb = live_sg ? (X + ulong(row0 + hy) * a.k + hx) : X;
  const device half* wb = active_n ? (W + ulong(col0 + hy) * a.k + hx) : W;

#pragma clang loop unroll(disable)
  for (uint kb = 0u; kb < a.k; kb += 128u) {
    threadgroup_barrier(mem_flags::mem_none);
    if (full_m && active_n) {
#pragma clang loop unroll(disable)
      for (uint kk = 0u; kk < 128u; kk += 32u) {
        tfp::frag<half> fb[2][2];
        TF_UNROLL
        for (short k = 0; k < 2; ++k) {
          const device half* wp = wb + kb + kk + uint(k) * 16u;
          fb[k][0] = tfp::frag<half>(*reinterpret_cast<const device half4*>(wp),
                                     *reinterpret_cast<const device half4*>(wp + s8));
          fb[k][1] = tfp::frag<half>(*reinterpret_cast<const device half4*>(wp + 2u * s8),
                                     *reinterpret_cast<const device half4*>(wp + 3u * s8));
        }
        TF_UNROLL
        for (short m = 0; m < short(TM_SG); ++m) {
          const device half* xpm = xb + uint(2 * m) * s8 + kb + kk;
          const tfp::frag<half> fa0(*reinterpret_cast<const device half4*>(xpm),
                                    *reinterpret_cast<const device half4*>(xpm + s8));
          const tfp::frag<half> fa1(*reinterpret_cast<const device half4*>(xpm + 16u),
                                    *reinterpret_cast<const device half4*>(xpm + s8 + 16u));
          nc_exl3_mma_16x32_exact<false, true>(acc[m][0], acc[m][1], fa0, fb[0][0], fb[0][1]);
          nc_exl3_mma_16x32_exact<false, true>(acc[m][0], acc[m][1], fa1, fb[1][0], fb[1][1]);
        }
      }
    } else if (live_sg) {
#pragma clang loop unroll(disable)
      for (uint kk = 0u; kk < 128u; kk += 32u) {
        tfp::frag<half> fb[2][2];
        TF_UNROLL
        for (short k = 0; k < 2; ++k) {
          const device half* wp = wb + kb + kk + uint(k) * 16u;
          fb[k][0] = tfp::frag<half>(*reinterpret_cast<const device half4*>(wp),
                                     *reinterpret_cast<const device half4*>(wp + s8));
          fb[k][1] = tfp::frag<half>(*reinterpret_cast<const device half4*>(wp + 2u * s8),
                                     *reinterpret_cast<const device half4*>(wp + 3u * s8));
        }
        TF_UNROLL
        for (short m = 0; m < short(TM_SG); ++m) {
          const uint r0 = uint(m) * 16u;
          const device half* xpm = xb + uint(2 * m) * s8 + kb + kk;
          const tfp::frag<half> fa0(
              (rem > r0) ? *reinterpret_cast<const device half4*>(xpm) : half4(half(0.0)),
              (rem > r0 + 8u) ? *reinterpret_cast<const device half4*>(xpm + s8) : half4(half(0.0)));
          const tfp::frag<half> fa1(
              (rem > r0) ? *reinterpret_cast<const device half4*>(xpm + 16u) : half4(half(0.0)),
              (rem > r0 + 8u) ? *reinterpret_cast<const device half4*>(xpm + s8 + 16u) : half4(half(0.0)));
          nc_exl3_mma_16x32_exact<false, true>(acc[m][0], acc[m][1], fa0, fb[0][0], fb[0][1]);
          nc_exl3_mma_16x32_exact<false, true>(acc[m][0], acc[m][1], fa1, fb[1][0], fb[1][1]);
        }
      }
    }
  }

  // Fused FWHT128 epilogue using stage[16][128] (8KB TG-SRAM, 2*TM_SG passes x 16 rows).
  const uint tile_rows = (g0 < a.rows) ? (a.rows - g0) : 0u;
  auto epilogue_16 = [&](uint r_off, const thread tfp::frag<float>& f0, const thread tfp::frag<float>& f1, short base_e) {
    if (active_n && (row0 + r_off + hy) < a.rows) {
      threadgroup float* sp = stage + (sg_m * 8u + hy) * 128u + sg_n * 32u + hx;
      *(threadgroup float4*)sp = float4(f0[base_e], f0[base_e + 1], f0[base_e + 2], f0[base_e + 3]);
      *(threadgroup float4*)(sp + 16u) = float4(f1[base_e], f1[base_e + 1], f1[base_e + 2], f1[base_e + 3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint half_i = 0u; half_i < 2u; ++half_i) {
      const uint row = g0 + half_i * BM_SG + r_off + sg;
      if (row < a.rows) {
        const uint s_idx = half_i * 8u + sg;
        float v[4];
        threadgroup const float* rp = stage + s_idx * 128u + lane;
        v[0] = rp[0]; v[1] = rp[32]; v[2] = rp[64]; v[3] = rp[96];
        nc_exl3_fwht128(v, lane);
        if constexpr (!RELU2_ROT) {
          device bfloat* yp = y_bf16 + ulong(row) * a.y_stride + base128 + lane;
          for (uint j = 0u; j < 4u; ++j) {
            const uint col = base128 + lane + 32u * j;
            yp[32u * j] = bfloat((v[j] * 0.08838834764831845f) * float(svh[col]));
          }
        } else {
          for (uint j = 0u; j < 4u; ++j) {
            const uint col = base128 + lane + 32u * j;
            const float xv = float(bfloat((v[j] * 0.08838834764831845f) * float(svh[col])));
            const float act = float(bfloat(nc_clamped_relu2(xv, a.clamp_scale)));
            v[j] = act * float(suh_w2[col]);
          }
          nc_exl3_fwht128(v, lane);
          device half* ap = act_rot + ulong(row) * a.n + base128 + lane;
          for (uint j = 0u; j < 4u; ++j) {
            ap[32u * j] = half(v[j] * 0.08838834764831845f);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  };

  epilogue_16(0u, acc[0][0], acc[0][1], 0);
  if (tile_rows > 8u) epilogue_16(8u, acc[0][0], acc[0][1], 4);
  if (tile_rows > 16u) epilogue_16(16u, acc[1][0], acc[1][1], 0);
  if (tile_rows > 24u) epilogue_16(24u, acc[1][0], acc[1][1], 4);
  if constexpr (TM_SG == 4u) {
    if (tile_rows > 32u) epilogue_16(32u, acc[2][0], acc[2][1], 0);
    if (tile_rows > 40u) epilogue_16(40u, acc[2][0], acc[2][1], 4);
    if (tile_rows > 48u) epilogue_16(48u, acc[3][0], acc[3][1], 0);
    if (tile_rows > 56u) epilogue_16(56u, acc[3][0], acc[3][1], 4);
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void nc_exl3_fp16_gemm_out(
    const device half* X [[buffer(0)]],
    const device half* W [[buffer(1)]],
    const device half* svh [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant NcExl3Fp16GemmArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float stage[16u * 128u];
  nc_exl3_fp16_gemm_fused_impl<false, 2u>(X, W, svh, nullptr, y, nullptr, a, tg, sg, lane, stage);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void nc_exl3_fp16_gemm_out_m128(
    const device half* X [[buffer(0)]],
    const device half* W [[buffer(1)]],
    const device half* svh [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant NcExl3Fp16GemmArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float stage[16u * 128u];
  nc_exl3_fp16_gemm_fused_impl<false, 4u>(X, W, svh, nullptr, y, nullptr, a, tg, sg, lane, stage);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void nc_exl3_fp16_gemm_relu2_rot(
    const device half* X [[buffer(0)]],
    const device half* W [[buffer(1)]],
    const device half* svh_w1 [[buffer(2)]],
    const device half* suh_w2 [[buffer(3)]],
    device half* act_rot [[buffer(4)]],
    constant NcExl3Fp16GemmArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float stage[16u * 128u];
  nc_exl3_fp16_gemm_fused_impl<true, 2u>(X, W, svh_w1, suh_w2, nullptr, act_rot, a, tg, sg, lane, stage);
}

#endif
