// Amazon-FMR/Ergo Q4/64 affine dense kernels: 128-bit uint4 0-ULP decode (rows 1..12) + Metal 3.2 / Metal 4 NAX GEMM.
#include <metal_stdlib>
#pragma METAL fp contract(off)
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct ErgoQ4Args { uint rows, k, n, out_f32; };
inline float ergo_q4_fma4(float4 a, float4 b, float c) { return fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, fma(a.w, b.w, c)))); }
inline float4 ergo_q4_lo(uint u, float4 sv, float4 bv) {
  return fma(sv, float4(float(u & 0xfu), float((u >> 4u) & 0xfu), float((u >> 8u) & 0xfu), float((u >> 12u) & 0xfu)), bv);
}
inline float4 ergo_q4_hi(uint u, float4 sv, float4 bv) {
  return fma(sv, float4(float((u >> 16u) & 0xfu), float((u >> 20u) & 0xfu), float((u >> 24u) & 0xfu), float((u >> 28u) & 0xfu)), bv);
}

// 0-ULP consistent uint2 (16-weight, zero-spill) 2-col/SG Q4/64 affine decode for rows=1..8 (K%64==0, 128 th/TG).
[[kernel, max_total_threads_per_threadgroup(128)]]
void ergo_q4_linear_2c(const device bfloat* x [[buffer(0)]], const device uint2* w [[buffer(1)]],
                       const device bfloat* sc [[buffer(2)]], const device bfloat* bi [[buffer(3)]],
                       device uchar* y [[buffer(4)]], constant ErgoQ4Args& a [[buffer(5)]],
                       uint2 gid [[threadgroup_position_in_grid]], uint2 tpg [[threads_per_threadgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint col0 = (gid.x * (tpg.x >> 5) + uint(sg)) * 2u, rows = a.rows;
  if (col0 >= a.n || rows == 0u) return;
  const bool has1 = (col0 + 1u) < a.n;
  const uint k16 = a.k >> 4, k4 = a.k >> 2, gpr = a.k >> 6;
  const device uint2* w0p = w + ulong(col0) * k16;
  const device uint2* w1p = has1 ? (w + ulong(col0 + 1u) * k16) : w0p;
  const device bfloat *s0p = sc + ulong(col0) * gpr, *b0p = bi + ulong(col0) * gpr;
  const device bfloat *s1p = has1 ? (sc + ulong(col0 + 1u) * gpr) : s0p;
  const device bfloat *b1p = has1 ? (bi + ulong(col0 + 1u) * gpr) : b0p;
  const device bfloat4* x4 = (const device bfloat4*)x;
  float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
  float c0=0, c1=0, c2=0, c3=0, c4=0, c5=0, c6=0, c7=0;
  const ulong s1 = (rows > 1u) ? ulong(k4) : 0ul, s2 = (rows > 2u) ? 2ul * k4 : 0ul;
  const ulong s3 = (rows > 3u) ? 3ul * k4 : 0ul, s4 = (rows > 4u) ? 4ul * k4 : 0ul;
  const ulong s5 = (rows > 5u) ? 5ul * k4 : 0ul, s6 = (rows > 6u) ? 6ul * k4 : 0ul;
  const ulong s7 = (rows > 7u) ? 7ul * k4 : 0ul;
  #define Q4_LOAD \
    const uint g = c >> 2; \
    const float4 sv0 = float4(float(s0p[g])), bv0 = float4(float(b0p[g])); \
    const float4 sv1 = float4(float(s1p[g])), bv1 = float4(float(b1p[g])); \
    const uint2 u = w0p[c], v = w1p[c]; \
    const float4 p0 = ergo_q4_lo(u.x, sv0, bv0), p1 = ergo_q4_hi(u.x, sv0, bv0); \
    const float4 p2 = ergo_q4_lo(u.y, sv0, bv0), p3 = ergo_q4_hi(u.y, sv0, bv0); \
    const float4 q0 = ergo_q4_lo(v.x, sv1, bv1), q1 = ergo_q4_hi(v.x, sv1, bv1); \
    const float4 q2 = ergo_q4_lo(v.y, sv1, bv1), q3 = ergo_q4_hi(v.y, sv1, bv1); \
    const ulong i0 = ulong(c) << 2;
  #define Q4_DOT(A, C, OFF) { \
    const float4 x0 = float4(x4[(OFF) + i0]),      x1 = float4(x4[(OFF) + i0 + 1u]); \
    const float4 x2 = float4(x4[(OFF) + i0 + 2u]), x3 = float4(x4[(OFF) + i0 + 3u]); \
    (A) = ergo_q4_fma4(x0, p0, ergo_q4_fma4(x1, p1, ergo_q4_fma4(x2, p2, ergo_q4_fma4(x3, p3, (A))))); \
    (C) = ergo_q4_fma4(x0, q0, ergo_q4_fma4(x1, q1, ergo_q4_fma4(x2, q2, ergo_q4_fma4(x3, q3, (C))))); }
  if (rows == 1u) {
    for (uint c = lane; c < k16; c += 32u) { Q4_LOAD Q4_DOT(a0, c0, 0ul); }
  } else if (rows == 2u) {
    for (uint c = lane; c < k16; c += 32u) { Q4_LOAD Q4_DOT(a0, c0, 0ul); Q4_DOT(a1, c1, s1); }
  } else if (rows == 3u) {
    for (uint c = lane; c < k16; c += 32u) { Q4_LOAD Q4_DOT(a0, c0, 0ul); Q4_DOT(a1, c1, s1); Q4_DOT(a2, c2, s2); }
  } else if (rows == 4u) {
    for (uint c = lane; c < k16; c += 32u) {
      Q4_LOAD Q4_DOT(a0, c0, 0ul); Q4_DOT(a1, c1, s1); Q4_DOT(a2, c2, s2); Q4_DOT(a3, c3, s3);
    }
  } else if (rows <= 6u) {
    for (uint c = lane; c < k16; c += 32u) {
      Q4_LOAD Q4_DOT(a0, c0, 0ul); Q4_DOT(a1, c1, s1); Q4_DOT(a2, c2, s2);
      Q4_DOT(a3, c3, s3); Q4_DOT(a4, c4, s4); Q4_DOT(a5, c5, s5);
    }
  } else {
    for (uint c = lane; c < k16; c += 32u) {
      Q4_LOAD Q4_DOT(a0, c0, 0ul); Q4_DOT(a1, c1, s1); Q4_DOT(a2, c2, s2); Q4_DOT(a3, c3, s3);
      Q4_DOT(a4, c4, s4); Q4_DOT(a5, c5, s5); Q4_DOT(a6, c6, s6); Q4_DOT(a7, c7, s7);
    }
  }
  #undef Q4_LOAD
  #undef Q4_DOT
  auto store = [&](uint r, float t0, float t1) {
    float v0 = simd_sum(t0), v1 = simd_sum(t1);
    if (lane == 0u) {
      ulong idx = ulong(r) * a.n + col0;
      if (a.out_f32 != 0u) { ((device float*)y)[idx] = v0; if (has1) ((device float*)y)[idx + 1u] = v1; }
      else { ((device bfloat*)y)[idx] = bfloat(v0); if (has1) ((device bfloat*)y)[idx + 1u] = bfloat(v1); }
    }
  };
  store(0u, a0, c0);
  if (rows > 1u) store(1u, a1, c1); if (rows > 2u) store(2u, a2, c2); if (rows > 3u) store(3u, a3, c3);
  if (rows > 4u) store(4u, a4, c4); if (rows > 5u) store(5u, a5, c5); if (rows > 6u) store(6u, a6, c6);
  if (rows > 7u) store(7u, a7, c7);
}

// 0-ULP consistent uint2 (16-weight) 1-col/SG Q4/64 affine decode for rows=9..12 (K%64==0, 256 th/TG).
[[kernel, max_total_threads_per_threadgroup(256)]]
void ergo_q4_linear_hi(const device bfloat* x [[buffer(0)]], const device uint2* w [[buffer(1)]],
                       const device bfloat* sc [[buffer(2)]], const device bfloat* bi [[buffer(3)]],
                       device uchar* y [[buffer(4)]], constant ErgoQ4Args& a [[buffer(5)]],
                       uint2 gid [[threadgroup_position_in_grid]], uint2 tpg [[threads_per_threadgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint col = gid.x * (tpg.x >> 5) + uint(sg), rows = a.rows;
  if (col >= a.n || rows == 0u) return;
  const uint k16 = a.k >> 4, k4 = a.k >> 2, gpr = a.k >> 6;
  const device uint2* wp = w + ulong(col) * k16;
  const device bfloat *sp = sc + ulong(col) * gpr, *bp = bi + ulong(col) * gpr;
  const device bfloat4* x4 = (const device bfloat4*)x;
  float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0, a8=0, a9=0, a10=0, a11=0;
  const ulong s1 = k4, s2 = 2ul*k4, s3 = 3ul*k4, s4 = 4ul*k4, s5 = 5ul*k4, s6 = 6ul*k4, s7 = 7ul*k4, s8 = 8ul*k4;
  const ulong s9 = (rows > 9u) ? 9ul*k4 : 0ul, s10 = (rows > 10u) ? 10ul*k4 : 0ul, s11 = (rows > 11u) ? 11ul*k4 : 0ul;
  for (uint c = lane; c < k16; c += 32u) {
    const uint g = c >> 2;
    const float4 sv = float4(float(sp[g])), bv = float4(float(bp[g]));
    const uint2 u = wp[c];
    const float4 p0 = ergo_q4_lo(u.x, sv, bv), p1 = ergo_q4_hi(u.x, sv, bv);
    const float4 p2 = ergo_q4_lo(u.y, sv, bv), p3 = ergo_q4_hi(u.y, sv, bv);
    const ulong i0 = ulong(c) << 2;
    #define Q4H(A, OFF) (A) = ergo_q4_fma4(float4(x4[(OFF)+i0]), p0, ergo_q4_fma4(float4(x4[(OFF)+i0+1u]), p1, \
      ergo_q4_fma4(float4(x4[(OFF)+i0+2u]), p2, ergo_q4_fma4(float4(x4[(OFF)+i0+3u]), p3, (A)))))
    Q4H(a0, 0ul); Q4H(a1, s1); Q4H(a2, s2); Q4H(a3, s3); Q4H(a4, s4); Q4H(a5, s5);
    Q4H(a6, s6); Q4H(a7, s7); Q4H(a8, s8); Q4H(a9, s9); Q4H(a10, s10); Q4H(a11, s11);
    #undef Q4H
  }
  auto store = [&](uint r, float v) {
    float s = simd_sum(v);
    if (lane == 0u) {
      ulong idx = ulong(r) * a.n + col;
      if (a.out_f32 != 0u) ((device float*)y)[idx] = s; else ((device bfloat*)y)[idx] = bfloat(s);
    }
  };
  store(0u,a0); store(1u,a1); store(2u,a2); store(3u,a3); store(4u,a4); store(5u,a5);
  store(6u,a6); store(7u,a7); store(8u,a8);
  if (rows > 9u) store(9u, a9); if (rows > 10u) store(10u, a10); if (rows > 11u) store(11u, a11);
}

// Metal 3.2 fallback simdgroup_matrix 32x32 Q4/64 GEMM for prefill / rows > 12 (128 th/TG).
[[kernel, max_total_threads_per_threadgroup(128)]]
void ergo_q4_gemm(const device bfloat* x [[buffer(0)]], const device uint2* w [[buffer(1)]],
                  const device bfloat* sc [[buffer(2)]], const device bfloat* bi [[buffer(3)]],
                  device uchar* y [[buffer(4)]], constant ErgoQ4Args& a [[buffer(5)]],
                  uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                  ushort sg [[simdgroup_index_in_threadgroup]]) {
  const uint n0 = gid.x * 32u, m0 = gid.y * 32u, K = a.k, N = a.n, M = a.rows, gpr = K >> 6;
  const uint sm = (sg >> 1) * 16u, sn = (sg & 1u) * 16u;
  threadgroup bfloat sx[32 * 64], sw[32 * 64];
  simdgroup_float8x8 acc[2][2];
  for (uint i = 0u; i < 2u; ++i) for (uint j = 0u; j < 2u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  const uint w_c = tid >> 2u, w_p = tid & 3u, c4 = tid & 15u, r_base = tid >> 4u;
  const bool vw = (n0 + w_c) < N;
  for (uint g = 0u; g < gpr; ++g) {
    const uint k0 = g << 6;
    for (uint s = 0u; s < 4u; ++s) {
      uint rr = r_base + s * 8u;
      *(threadgroup bfloat4*)(sx + rr * 64u + c4 * 4u) =
          (m0 + rr < M) ? ((const device bfloat4*)(x + ulong(m0 + rr) * K + k0))[c4] : bfloat4(0);
    }
    threadgroup bfloat4* dw = (threadgroup bfloat4*)(sw + w_c * 64u + w_p * 16u);
    if (vw) {
      const float4 sv = float4(float(sc[ulong(n0 + w_c) * gpr + g])), bv = float4(float(bi[ulong(n0 + w_c) * gpr + g]));
      const uint2 u = w[(ulong(n0 + w_c) * gpr + g) * 4u + w_p];
      dw[0] = bfloat4(ergo_q4_lo(u.x, sv, bv)); dw[1] = bfloat4(ergo_q4_hi(u.x, sv, bv));
      dw[2] = bfloat4(ergo_q4_lo(u.y, sv, bv)); dw[3] = bfloat4(ergo_q4_hi(u.y, sv, bv));
    } else { dw[0] = bfloat4(0); dw[1] = bfloat4(0); dw[2] = bfloat4(0); dw[3] = bfloat4(0); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0u; kk < 64u; kk += 8u) {
      simdgroup_bfloat8x8 ma[2], mb[2];
      for (uint i = 0u; i < 2u; ++i) simdgroup_load(ma[i], sx + (sm + i * 8u) * 64u + kk, 64u);
      for (uint j = 0u; j < 2u; ++j) simdgroup_load(mb[j], sw + (sn + j * 8u) * 64u + kk, 64u, ulong2(0, 0), true);
      for (uint i = 0u; i < 2u; ++i) for (uint j = 0u; j < 2u; ++j) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float sy[32 * 32];
  for (uint i = 0u; i < 2u; ++i) for (uint j = 0u; j < 2u; ++j) simdgroup_store(acc[i][j], sy + (sm + i * 8u) * 32u + sn + j * 8u, 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = tid; idx < 1024u; idx += 128u) {
    uint r = idx >> 5, c = idx & 31u;
    if (m0 + r < M && n0 + c < N) {
      ulong out_i = ulong(m0 + r) * N + n0 + c;
      if (a.out_f32 != 0u) ((device float*)y)[out_i] = sy[idx]; else ((device bfloat*)y)[out_i] = bfloat(sy[idx]);
    }
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Metal 4 NAX 64x128 Q4/64 GEMM for prefill / rows > 12: 1 uint4 (32 weights)/thread per Q4/64 group (256 th/TG).
[[kernel, max_total_threads_per_threadgroup(256)]]
void ergo_q4_gemm_m4(device bfloat* x [[buffer(0)]], const device uint4* w [[buffer(1)]],
                     const device bfloat* sc [[buffer(2)]], const device bfloat* bi [[buffer(3)]],
                     device uchar* y [[buffer(4)]], constant ErgoQ4Args& a [[buffer(5)]],
                     uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = gid.x * 128u, m0 = gid.y * 64u, K = a.k, N = a.n, M = a.rows, gpr = K >> 6, k32 = K >> 5;
  const uint sm = (sg >> 2) * 32u, sn = (sg & 3u) * 32u;
  threadgroup bfloat sw[128 * 64];
  auto A = tensor<device bfloat, dextents<int, 2>, tensor_inline>(x, dextents<int, 2>(int(K), int(M)));
  using BTile = tensor<threadgroup bfloat, extents<int, 64, 32>, tensor_inline>;
  constexpr auto d0 = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d1 = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d0, execution_simdgroup> op0;
  matmul2d<d1, execution_simdgroup> op1;
  const int mr = int(min(m0 + sm, M > 0u ? M - 1u : 0u));
  auto sA0 = A.slice(0, mr);
  auto acc = op1.template get_destination_cooperative_tensor<decltype(sA0), BTile, float>();
  const uint r_id = tid >> 1, half_id = tid & 1u, c_half = half_id * 32u;
  const bool valid_w = (n0 + r_id) < N;
  for (uint g = 0u; g < gpr; ++g) {
    const uint k0 = g << 6;
    threadgroup bfloat4* dw = (threadgroup bfloat4*)(sw + r_id * 64u + c_half);
    if (valid_w) {
      const float4 sv = float4(float(sc[ulong(n0 + r_id) * gpr + g]));
      const float4 bv = float4(float(bi[ulong(n0 + r_id) * gpr + g]));
      const uint4 u = w[ulong(n0 + r_id) * k32 + (g << 1) + half_id];
      dw[0] = bfloat4(ergo_q4_lo(u.x, sv, bv)); dw[1] = bfloat4(ergo_q4_hi(u.x, sv, bv));
      dw[2] = bfloat4(ergo_q4_lo(u.y, sv, bv)); dw[3] = bfloat4(ergo_q4_hi(u.y, sv, bv));
      dw[4] = bfloat4(ergo_q4_lo(u.z, sv, bv)); dw[5] = bfloat4(ergo_q4_hi(u.z, sv, bv));
      dw[6] = bfloat4(ergo_q4_lo(u.w, sv, bv)); dw[7] = bfloat4(ergo_q4_hi(u.w, sv, bv));
    } else {
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 8u; ++j) dw[j] = bfloat4(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sA = A.slice(int(k0), mr);
    auto tw = BTile(sw + sn * 64u, extents<int, 64, 32>());
    if (g == 0u) op0.run(sA, tw, acc); else op1.run(sA, tw, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float* sy = reinterpret_cast<threadgroup float*>(sw);
  for (uint pass = 0u; pass < 2u; ++pass) {
    if ((sg >> 2) == pass) {
      auto ty = tensor<threadgroup float, extents<int, 32, 32>, tensor_inline>(sy + uint(sg & 3u) * 1024u, extents<int, 32, 32>());
      acc.store(ty);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row_base = m0 + pass * 32u;
    for (uint idx = tid; idx < 4096u; idx += 256u) {
      const uint blk = idx >> 10, rem = idx & 1023u, r = rem >> 5, c = rem & 31u;
      const uint gr = row_base + r, gc = n0 + blk * 32u + c;
      if (gr < M && gc < N) {
        if (a.out_f32 != 0u) ((device float*)y)[ulong(gr) * N + gc] = sy[idx];
        else ((device bfloat*)y)[ulong(gr) * N + gc] = bfloat(sy[idx]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Metal 4 direct register-NAX 16x32x16 SK=4 Q4/64 small-M linear (rows=5..16, K%256==0): 0 TG-SRAM K-loop (128 th/TG).
[[kernel, max_total_threads_per_threadgroup(128)]]
void ergo_q4_small_m4(const device bfloat* x [[buffer(0)]], const device ushort* w [[buffer(1)]],
                      const device bfloat* sc [[buffer(2)]], const device bfloat* bi [[buffer(3)]],
                      device uchar* y [[buffer(4)]], constant ErgoQ4Args& a [[buffer(5)]],
                      uint2 gid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
  const uint w0 = 32u * gid.x, K = a.k, N = a.n, M = a.rows, gpr = K >> 6, k4 = K >> 2;
  if (w0 >= N || M == 0u) return;
  const uint steps = K >> 6, k_sg = uint(sg) * steps;
  const uint hx = uint((lane & 8) + ((lane & 1) << 2)), hy = uint(((lane & 16) >> 2) | ((lane >> 1) & 3)), hx4 = hx >> 2;
  const uint c0 = w0 + hy, c1 = c0 + 8u, c2 = c0 + 16u, c3 = c0 + 24u;
  const bool v0 = c0 < N, v1 = c1 < N, v2 = c2 < N, v3 = c3 < N;
  const device ushort *w0p = w + ulong(v0 ? c0 : 0u) * k4 + (k_sg << 2) + hx4, *w1p = w + ulong(v1 ? c1 : 0u) * k4 + (k_sg << 2) + hx4;
  const device ushort *w2p = w + ulong(v2 ? c2 : 0u) * k4 + (k_sg << 2) + hx4, *w3p = w + ulong(v3 ? c3 : 0u) * k4 + (k_sg << 2) + hx4;
  const device bfloat *s0 = sc + ulong(v0 ? c0 : 0u) * gpr, *b0 = bi + ulong(v0 ? c0 : 0u) * gpr;
  const device bfloat *s1 = sc + ulong(v1 ? c1 : 0u) * gpr, *b1 = bi + ulong(v1 ? c1 : 0u) * gpr;
  const device bfloat *s2 = sc + ulong(v2 ? c2 : 0u) * gpr, *b2 = bi + ulong(v2 ? c2 : 0u) * gpr;
  const device bfloat *s3 = sc + ulong(v3 ? c3 : 0u) * gpr, *b3 = bi + ulong(v3 ? c3 : 0u) * gpr;
  const bool live0 = hy < M, live1 = (hy + 8u) < M;
  const device bfloat4* x0 = reinterpret_cast<const device bfloat4*>(x + ulong(live0 ? hy : 0u) * K + 16u * k_sg + hx);
  const device bfloat4* x1 = reinterpret_cast<const device bfloat4*>(x + ulong(live1 ? (hy + 8u) : 0u) * K + 16u * k_sg + hx);
  using namespace mpp::tensor_ops;
  constexpr auto sh = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<sh, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
  const uint g_lo = k_sg >> 2, g_hi = (k_sg + steps) >> 2;
  for (uint g = g_lo; g < g_hi; ++g) {
    const float4 sv0 = v0 ? float4(float(s0[g])) : float4(0), bv0 = v0 ? float4(float(b0[g])) : float4(0);
    const float4 sv1 = v1 ? float4(float(s1[g])) : float4(0), bv1 = v1 ? float4(float(b1[g])) : float4(0);
    const float4 sv2 = v2 ? float4(float(s2[g])) : float4(0), bv2 = v2 ? float4(float(b2[g])) : float4(0);
    const float4 sv3 = v3 ? float4(float(s3[g])) : float4(0), bv3 = v3 ? float4(float(b3[g])) : float4(0);
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 4u; ++s) {
      const bfloat4 lx0 = live0 ? x0[0] : bfloat4(0), lx1 = live1 ? x1[0] : bfloat4(0);
      x0 += 4u; x1 += 4u;
      const bfloat4 r0 = bfloat4(ergo_q4_lo(uint(w0p[0]), sv0, bv0)), r1 = bfloat4(ergo_q4_lo(uint(w1p[0]), sv1, bv1));
      const bfloat4 r2 = bfloat4(ergo_q4_lo(uint(w2p[0]), sv2, bv2)), r3 = bfloat4(ergo_q4_lo(uint(w3p[0]), sv3, bv3));
      w0p += 4u; w1p += 4u; w2p += 4u; w3p += 4u;
      left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
      left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
      right[0] = r0[0]; right[1] = r0[1]; right[2] = r0[2]; right[3] = r0[3];
      right[4] = r1[0]; right[5] = r1[1]; right[6] = r1[2]; right[7] = r1[3];
      right[8] = r2[0]; right[9] = r2[1]; right[10] = r2[2]; right[11] = r2[3];
      right[12] = r3[0]; right[13] = r3[1]; right[14] = r3[2]; right[15] = r3[3];
      op.run(left, right, acc);
    }
  }
  threadgroup float part[4u * 8u * 32u];
  auto flush8 = [&](bool live, uint row_off, uint n_rows, short base_e) {
    if (live) { const uint b = (uint(sg) * 8u + hy) * 32u + hx; for (short e = 0; e < 4; ++e) { part[b + e] = acc[base_e + e]; part[b + 16u + e] = acc[base_e + 8 + e]; } }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (w0 + lane < N) for (uint r = uint(sg); r < n_rows; r += 4u) {
      float v = part[r * 32u + lane]; for (uint o = 1u; o < 4u; ++o) v += part[(o * 8u + r) * 32u + lane];
      const ulong oi = ulong(row_off + r) * N + w0 + lane;
      if (a.out_f32 != 0u) ((device float*)y)[oi] = v; else ((device bfloat*)y)[oi] = bfloat(v);
    }
  };
  flush8(live0, 0u, min(8u, M), 0);
  if (M > 8u) { threadgroup_barrier(mem_flags::mem_threadgroup); flush8(live1, 8u, M - 8u, 4); }
}
#endif

struct ErgoPackI8Args { uint rows, hidden, rank, pad1; };
struct ErgoResI8Args { uint rows, hidden, has_shared, has_next_norm, rank, x_seq; float eps, pad; };

inline uint ergo_i8_sb(uint H) { return (((H >> 7) * 4u + 15u) & ~15u); }
inline float ergo_i8_tg_sum32(float v, threadgroup float* sh, ushort sg, ushort lane) {
  v = simd_sum(v);
  if (lane == 0u) sh[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) { float tot = simd_sum(sh[lane]); if (lane == 0u) sh[0] = tot; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float res = sh[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return res;
}
inline float2 ergo_i8_sph2(float s) {
  float sig = (s >= 0.0f) ? (1.0f / (1.0f + exp(-s))) : (exp(s) / (1.0f + exp(s)));
  if (s < 1.0f) return float2(sig, sqrt(max(1.0f - sig * sig, 0.0f)));
  float es = exp(-s);
  return float2(sig, sig * sqrt(fma(2.0f, es, es * es)));
}

// Block-128 scaled INT8 RDMA packer for prefill (7-bit mantissa matches BF16, 1.97x less TB5 traffic).
kernel void ergo_pack_i8(const device float* src [[buffer(0)]], device uchar* dst [[buffer(1)]],
                         constant ErgoPackI8Args& a [[buffer(2)]], uint2 gid [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = gid.y;
  if (row >= a.rows) return;
  const uint H = a.hidden, blocks = H >> 7, sb = ergo_i8_sb(H);
  device uchar* row_dst = dst + ulong(row) * (ulong(sb) + ulong(H));
  device float* scales = reinterpret_cast<device float*>(row_dst);
  device char4* quants = reinterpret_cast<device char4*>(row_dst + sb);
  const device float4* src4 = reinterpret_cast<const device float4*>(src + ulong(row) * H);
  for (uint b = uint(sg); b < blocks; b += 32u) {
    const uint i = b * 32u + uint(lane);
    const float4 v = src4[i];
    const float amax = simd_max(max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w))));
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0u) scales[b] = amax * (1.0f / 127.0f);
    quants[i] = char4(clamp(rint(v * inv), -127.0f, 127.0f));
  }
}

// Fused 2-Mac 1024-thread Block-128 INT8 atomic peer read + optional shared RMSNorm + spherical residual + next norm.
kernel void ergo_pair_residual_norm_i8(const device uchar* mine [[buffer(0)]], device atomic_uint* peer [[buffer(1)]],
                                       const device float* shared_scale [[buffer(2)]], const device float* post_w [[buffer(3)]],
                                       const device float* res_scale [[buffer(4)]], const device float* next_w [[buffer(5)]],
                                       device float* residual [[buffer(6)]], device bfloat* next_in [[buffer(7)]],
                                       constant ErgoResI8Args& a [[buffer(8)]],
                                       uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                                       ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = gid.y;
  if (row >= a.rows) return;
  const uint H = a.hidden, h4 = H >> 2, blocks = H >> 7, sb = ergo_i8_sb(H);
  const ulong rb = ulong(sb) + ulong(H), row_off = ulong(row) * rb, sh_off = ulong(a.rows) * rb;
  const ulong off4 = (ulong(row) * H) >> 2;
  threadgroup float sh[32];
  const device float4 *ss4 = (const device float4*)shared_scale, *pw4 = (const device float4*)post_w;
  const device float4 *rs4 = (const device float4*)res_scale, *nw4 = (const device float4*)next_w;
  device float4* res4 = (device float4*)residual;
  device bfloat4* out4 = (device bfloat4*)next_in;
  float4 bv[2], sv[2];
  float sq_s = 0.0f;
  for (uint j = 0u; j < 2u; ++j) {
    const uint b = uint(sg) + j * 32u, i = tid + j * 1024u;
    if (b < blocks) {
      const float msc = ((const device float*)(mine + row_off))[b];
      const float psc = simd_broadcast_first(as_type<float>(atomic_load_explicit(&peer[(row_off >> 2) + b], memory_order_relaxed)));
      const float4 mv = float4(((const device char4*)(mine + row_off + sb))[i]) * msc;
      const char4 pc = as_type<char4>(atomic_load_explicit(&peer[((row_off + sb) >> 2) + ulong(i)], memory_order_relaxed));
      const float4 pv = float4(pc) * psc;
      bv[j] = float4(bfloat4(a.rank == 0u ? (mv + pv) : (pv + mv)));
      if (a.has_shared != 0u) {
        const ulong sr = row_off + sh_off;
        const float smsc = ((const device float*)(mine + sr))[b];
        const float spsc = simd_broadcast_first(as_type<float>(atomic_load_explicit(&peer[(sr >> 2) + b], memory_order_relaxed)));
        const float4 smv = float4(((const device char4*)(mine + sr + sb))[i]) * smsc;
        const char4 spc = as_type<char4>(atomic_load_explicit(&peer[((sr + sb) >> 2) + ulong(i)], memory_order_relaxed));
        const float4 spv = float4(spc) * spsc;
        sv[j] = float4(bfloat4(a.rank == 0u ? (smv + spv) : (spv + smv)));
        sq_s = ergo_q4_fma4(sv[j], sv[j], sq_s);
      }
    }
  }
  float inv_s = (a.has_shared != 0u) ? rsqrt(ergo_i8_tg_sum32(sq_s, sh, sg, lane) / float(H) + a.eps) : 0.0f;
  float sq_b = 0.0f;
  for (uint j = 0u; j < 2u; ++j) {
    uint i = tid + j * 1024u;
    if (i < h4) {
      if (a.has_shared != 0u) bv[j] = float4(bfloat4(bv[j] + float4(bfloat4(sv[j] * inv_s * ss4[i]))));
      sq_b = ergo_q4_fma4(bv[j], bv[j], sq_b);
    }
  }
  float inv_b = rsqrt(ergo_i8_tg_sum32(sq_b, sh, sg, lane) / float(H) + a.eps);
  float4 rn[2];
  float sq_r = 0.0f;
  for (uint j = 0u; j < 2u; ++j) {
    uint i = tid + j * 1024u;
    if (i < h4) {
      float4 s = rs4[i];
      float2 c0 = ergo_i8_sph2(s.x), c1 = ergo_i8_sph2(s.y), c2 = ergo_i8_sph2(s.z), c3 = ergo_i8_sph2(s.w);
      rn[j] = fma(float4(c0.x, c1.x, c2.x, c3.x), bv[j] * inv_b * pw4[i], float4(c0.y, c1.y, c2.y, c3.y) * res4[off4 + i]);
      res4[off4 + i] = rn[j];
      sq_r = ergo_q4_fma4(rn[j], rn[j], sq_r);
    }
  }
  if (a.has_next_norm != 0u) {
    float inv_r = rsqrt(ergo_i8_tg_sum32(sq_r, sh, sg, lane) / float(H) + a.eps);
    for (uint j = 0u; j < 2u; ++j) {
      uint i = tid + j * 1024u;
      if (i < h4) out4[off4 + i] = bfloat4(rn[j] * inv_r * nw4[i]);
    }
  }
}

struct ErgoCombResDesc {
  const device uchar* trellis; const device ushort* su; const device ushort* sv; const device half* bias;
  ulong tile_k_stride, tile_n_stride; uint halves, codebook, su_signs, sv_signs, has_bias, reserved;
};
struct ErgoCombResArgs { uint rows, hidden, top_k, e_lo, e_hi, has_next_norm; float eps, pad; };
inline float ergo_cr_scale(const device ushort* s, uint idx, uint is_signs) {
  return is_signs ? ((s[idx >> 4] & (1u << (idx & 15u))) ? -1.0f : 1.0f) : float(as_type<half>(s[idx]));
}
inline void ergo_cr_had128(thread float v[4], ushort lane) {
  for (ushort d = 1u; d < 32u; d <<= 1)
    for (uint j = 0u; j < 4u; ++j) { const float p = simd_shuffle_xor(v[j], d); v[j] = (lane & d) ? (p - v[j]) : (v[j] + p); }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}
inline float ergo_cr_sum32(float v, threadgroup float* sh, ushort sg, ushort lane) {
  v = simd_sum(v); if (lane == 0u) sh[sg] = v; threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) { float t = simd_sum(sh[lane]); if (lane == 0u) sh[0] = t; }
  threadgroup_barrier(mem_flags::mem_threadgroup); return sh[0];
}

// Single-Mac fused EXL3 down combine + shared RMSNorm + post-FFN spherical residual + next RMSNorm (1024 th/row).
kernel void ergo_exl3_combine_res(const device float* dn_sums [[buffer(0)]], const device ErgoCombResDesc* dn_descs [[buffer(1)]],
                                  const device uint* expert_ids [[buffer(2)]], const device float* expert_w [[buffer(3)]],
                                  const device float* norm_scale [[buffer(4)]], const device float* shared_f32 [[buffer(5)]],
                                  const device float* shared_scale [[buffer(6)]], const device float* post_w [[buffer(7)]],
                                  const device float* res_scale [[buffer(8)]], const device float* next_w [[buffer(9)]],
                                  device float* residual [[buffer(10)]], device bfloat* next_in [[buffer(11)]],
                                  constant ErgoCombResArgs& a [[buffer(12)]], uint2 gid [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = gid.y; if (row >= a.rows) return;
  const uint H = a.hidden, blocks = H >> 7, b0 = uint(sg), b1 = uint(sg) + 32u;
  const bool has0 = b0 < blocks, has1 = b1 < blocks;
  const ulong roff = ulong(row) * H;
  threadgroup float sh[2][32];
  float acc0[4] = { 0, 0, 0, 0 }, acc1[4] = { 0, 0, 0, 0 };
  for (uint k = 0u; k < a.top_k; ++k) {
    const ulong pair = ulong(row) * a.top_k + k;
    const uint ge = expert_ids[pair]; if (ge < a.e_lo || ge >= a.e_hi) continue;
    const uint le = ge - a.e_lo;
    const device ErgoCombResDesc* d = dn_descs + le;
    const float w = expert_w[pair];
    const device float* src = dn_sums + pair * H;
    float v0[4] = { 0, 0, 0, 0 }, v1[4] = { 0, 0, 0, 0 }, sq = 0.0f;
    if (has0) {
      const uint base = b0 * 128u;
      for (uint j = 0u; j < 4u; ++j) v0[j] = src[base + lane + 32u * j];
      ergo_cr_had128(v0, lane);
      for (uint j = 0u; j < 4u; ++j) {
        const uint n = base + lane + 32u * j;
        float x = (v0[j] * 0.08838834764831845f) * ergo_cr_scale(d->sv, n, d->sv_signs);
        if (d->has_bias) x += float(d->bias[n]);
        v0[j] = x; sq = fma(x, x, sq);
      }
    }
    if (has1) {
      const uint base = b1 * 128u;
      for (uint j = 0u; j < 4u; ++j) v1[j] = src[base + lane + 32u * j];
      ergo_cr_had128(v1, lane);
      for (uint j = 0u; j < 4u; ++j) {
        const uint n = base + lane + 32u * j;
        float x = (v1[j] * 0.08838834764831845f) * ergo_cr_scale(d->sv, n, d->sv_signs);
        if (d->has_bias) x += float(d->bias[n]);
        v1[j] = x; sq = fma(x, x, sq);
      }
    }
    const float inv = rsqrt(ergo_cr_sum32(sq, sh[k & 1u], sg, lane) / float(H) + a.eps);
    const device float* ns = norm_scale + ulong(le) * H;
    if (has0) for (uint j = 0u; j < 4u; ++j) { const uint n = b0 * 128u + lane + 32u * j; acc0[j] = fma(w, float(bfloat(v0[j] * inv * ns[n])), acc0[j]); }
    if (has1) for (uint j = 0u; j < 4u; ++j) { const uint n = b1 * 128u + lane + 32u * j; acc1[j] = fma(w, float(bfloat(v1[j] * inv * ns[n])), acc1[j]); }
  }
  float sv0[4] = { 0, 0, 0, 0 }, sv1[4] = { 0, 0, 0, 0 }, sq_s = 0.0f;
  if (has0) for (uint j = 0u; j < 4u; ++j) { const uint n = b0 * 128u + lane + 32u * j; acc0[j] = float(bfloat(acc0[j])); sv0[j] = float(bfloat(shared_f32[roff + n])); sq_s = fma(sv0[j], sv0[j], sq_s); }
  if (has1) for (uint j = 0u; j < 4u; ++j) { const uint n = b1 * 128u + lane + 32u * j; acc1[j] = float(bfloat(acc1[j])); sv1[j] = float(bfloat(shared_f32[roff + n])); sq_s = fma(sv1[j], sv1[j], sq_s); }
  const float inv_s = rsqrt(ergo_cr_sum32(sq_s, sh[a.top_k & 1u], sg, lane) / float(H) + a.eps);
  float sq_b = 0.0f;
  if (has0) for (uint j = 0u; j < 4u; ++j) { const uint n = b0 * 128u + lane + 32u * j; acc0[j] = float(bfloat(acc0[j] + float(bfloat(sv0[j] * inv_s * shared_scale[n])))); sq_b = fma(acc0[j], acc0[j], sq_b); }
  if (has1) for (uint j = 0u; j < 4u; ++j) { const uint n = b1 * 128u + lane + 32u * j; acc1[j] = float(bfloat(acc1[j] + float(bfloat(sv1[j] * inv_s * shared_scale[n])))); sq_b = fma(acc1[j], acc1[j], sq_b); }
  const float inv_b = rsqrt(ergo_cr_sum32(sq_b, sh[(a.top_k + 1u) & 1u], sg, lane) / float(H) + a.eps);
  float sq_r = 0.0f;
  if (has0) for (uint j = 0u; j < 4u; ++j) {
    const uint n = b0 * 128u + lane + 32u * j; const float2 c = ergo_i8_sph2(res_scale[n]);
    const float rn = fma(c.x, acc0[j] * inv_b * post_w[n], c.y * residual[roff + n]);
    residual[roff + n] = rn; acc0[j] = rn; sq_r = fma(rn, rn, sq_r);
  }
  if (has1) for (uint j = 0u; j < 4u; ++j) {
    const uint n = b1 * 128u + lane + 32u * j; const float2 c = ergo_i8_sph2(res_scale[n]);
    const float rn = fma(c.x, acc1[j] * inv_b * post_w[n], c.y * residual[roff + n]);
    residual[roff + n] = rn; acc1[j] = rn; sq_r = fma(rn, rn, sq_r);
  }
  if (a.has_next_norm != 0u) {
    const float inv_r = rsqrt(ergo_cr_sum32(sq_r, sh[a.top_k & 1u], sg, lane) / float(H) + a.eps);
    if (has0) for (uint j = 0u; j < 4u; ++j) { const uint n = b0 * 128u + lane + 32u * j; next_in[roff + n] = bfloat(acc0[j] * inv_r * next_w[n]); }
    if (has1) for (uint j = 0u; j < 4u; ++j) { const uint n = b1 * 128u + lane + 32u * j; next_in[roff + n] = bfloat(acc1[j] * inv_r * next_w[n]); }
  }
}
