// Muse Glimmer 1.5 Metal 4 NAX tile-major Asymmetric Q4 (group-64, 4.5 bpw) kernels for DFlash-2 drafter:
// 1. Load-time GPU quantizer BF16 [N, K] -> (Wlo, Sc, Mn)
// 2. 1..16-row NAX Q4 matmul (single, fused QKV, fused Gate/Up) with contiguous K-slicing
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct MgDfQ4QuantArgs {
  uint n;
  uint k;
};

struct MgDfQ4MatArgs {
  uint rows;
  uint n;
  uint k;
  uint y_stride;
};

struct MgDfQ4QkvArgs {
  uint rows;
  uint k;
  uint nq;
  uint nk;
  uint nv;
};

struct MgDfQ4GuArgs {
  uint rows;
  uint k;
  uint ng;
  uint nu;
};

inline half mg_df_q4_f16_clamped(float x) {
  if (isfinite(x) && fabs(x) > 65504.0f) return half(copysign(65504.0f, x));
  return half(x);
}

inline short2 mg_df_q4_frag_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

// Quantize BF16 [N, K] into NAX tile-major Asymmetric Q4 (32x64 tiles: 64 uint4 Wlo + 8 half4 Sc + 8 half4 Mn).
// Grid: (K / 64, ceil(N / 32), 1), TG: (32, 1, 1).
[[kernel, max_total_threads_per_threadgroup(32)]] void mg_df_quant_q4_nax(
    const device bfloat* W [[buffer(0)]],
    device uint4* Wlo [[buffer(1)]],
    device half4* Sc [[buffer(2)]],
    device half4* Mn [[buffer(3)]],
    constant MgDfQ4QuantArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint kg = tg.x, nt = tg.y, k_groups = a.k >> 6, n0 = nt * 32u, k0 = kg * 64u;
  threadgroup float tg_inv[32];
  threadgroup float tg_mnf[32];
  threadgroup half tg_sc[32];
  threadgroup half tg_mn[32];
  if (n0 + lane < a.n) {
    const device bfloat* wr = W + ulong(n0 + lane) * a.k + k0;
    float lo = INFINITY;
    float hi = -INFINITY;
    for (uint c = 0u; c < 64u; c += 4u) {
      const float4 v = float4(*(const device bfloat4*)(wr + c));
      lo = min(lo, min(min(v.x, v.y), min(v.z, v.w)));
      hi = max(hi, max(max(v.x, v.y), max(v.z, v.w)));
    }
    const float span = hi - lo;
    tg_sc[lane] = mg_df_q4_f16_clamped(span > 0.0f ? (span / 15.0f) : 0.0f);
    tg_mn[lane] = mg_df_q4_f16_clamped(lo);
    tg_mnf[lane] = float(tg_mn[lane]);
    tg_inv[lane] = span > 0.0f ? (15.0f / span) : 0.0f;
  } else {
    tg_sc[lane] = half(0.0h);
    tg_mn[lane] = half(0.0h);
    tg_mnf[lane] = 0.0f;
    tg_inv[lane] = 0.0f;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const short2 home = mg_df_q4_frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  if (lane < 8u) {
    const ulong sb = (ulong(nt) * k_groups + kg) * 8u + lane;
    Sc[sb] = half4(tg_sc[lane], tg_sc[lane + 8u], tg_sc[lane + 16u], tg_sc[lane + 24u]);
    Mn[sb] = half4(tg_mn[lane], tg_mn[lane + 8u], tg_mn[lane + 16u], tg_mn[lane + 24u]);
  }
  uint lo_w[8];
  const uint cols[4] = { hy, hy + 8u, hy + 16u, hy + 24u };
  const float invs[4] = { tg_inv[cols[0]], tg_inv[cols[1]], tg_inv[cols[2]], tg_inv[cols[3]] };
  const float mnfs[4] = { tg_mnf[cols[0]], tg_mnf[cols[1]], tg_mnf[cols[2]], tg_mnf[cols[3]] };
  #pragma unroll
  for (uint st = 0u; st < 4u; ++st) {
    uint u0 = 0u, u1 = 0u;
    const uint kb = k0 + st * 16u + hx;
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
      const uint row = n0 + cols[g];
      const float4 w = (row < a.n) ? float4(*(const device bfloat4*)(W + ulong(row) * a.k + kb)) : float4(0.0f);
      const float4 v = clamp(rint((w - mnfs[g]) * invs[g]), 0.0f, 15.0f);
      const uint q0 = uint(v.x), q1 = uint(v.y), q2 = uint(v.z), q3 = uint(v.w);
      const uint lo4 = (q0 & 15u) | ((q1 & 15u) << 4) | ((q2 & 15u) << 8) | ((q3 & 15u) << 12);
      if (g == 0u) u0 |= lo4; else if (g == 1u) u0 |= (lo4 << 16); else if (g == 2u) u1 |= lo4; else u1 |= (lo4 << 16);
    }
    lo_w[st * 2u] = u0;
    lo_w[st * 2u + 1u] = u1;
  }
  const ulong tb = ulong(nt) * k_groups + kg;
  Wlo[tb * 64u + lane] = uint4(lo_w[0], lo_w[1], lo_w[2], lo_w[3]);
  Wlo[tb * 64u + 32u + lane] = uint4(lo_w[4], lo_w[5], lo_w[6], lo_w[7]);
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
template <typename R>
inline void mg_df_q4_unpack_step(uint u0, uint u1, half4 s4, half4 m4, thread R& right) {
  #pragma clang loop unroll(full)
  for (short e = 0; e < 4; ++e) { right[e] = fma(half(u0 & 15u), s4.x, m4.x); u0 >>= 4; }
  #pragma clang loop unroll(full)
  for (short e = 0; e < 4; ++e) { right[4 + e] = fma(half(u0 & 15u), s4.y, m4.y); u0 >>= 4; }
  #pragma clang loop unroll(full)
  for (short e = 0; e < 4; ++e) { right[8 + e] = fma(half(u1 & 15u), s4.z, m4.z); u1 >>= 4; }
  #pragma clang loop unroll(full)
  for (short e = 0; e < 4; ++e) { right[12 + e] = fma(half(u1 & 15u), s4.w, m4.w); u1 >>= 4; }
}

inline void mg_df_q4_nax_m16_tile(
    const device half* Xh,
    const device uint4* Wlo,
    const device half4* Sc,
    const device half4* Mn,
    device bfloat* Y,
    uint rows,
    uint n,
    uint K,
    uint y_stride,
    uint nt,
    uint sg,
    uint lane,
    threadgroup float* part) {
  const uint w0 = nt * 32u;
  if (w0 >= n) return;
  const uint k_groups = K >> 6;
  const short2 home = mg_df_q4_frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(
      16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

  const bool live0 = hy < rows;
  const bool live1 = (hy + 8u) < rows;
  const ulong k8 = ulong(8u) * K;
  const device half* xp = Xh + ulong(live0 ? hy : 0u) * K + hx;
  const device uint4* wlo = Wlo + ulong(nt) * k_groups * 64u + lane;
  const device half4* sp = Sc + ulong(nt) * k_groups * 8u + hy;
  const device half4* mp = Mn + ulong(nt) * k_groups * 8u + hy;

  const uint k_beg = (sg * k_groups) >> 3;
  const uint k_end = ((sg + 1u) * k_groups) >> 3;
  for (uint kg = k_beg; kg < k_end; ++kg) {
    const uint4 lo0 = wlo[kg * 64u];
    const uint4 lo1 = wlo[kg * 64u + 32u];
    const half4 s4 = sp[kg * 8u];
    const half4 m4 = mp[kg * 8u];
    const uint los[4][2] = { { lo0.x, lo0.y }, { lo0.z, lo0.w }, { lo1.x, lo1.y }, { lo1.z, lo1.w } };
    const device half* xk = xp + ulong(kg) * 64u;
    #pragma clang loop unroll(full)
    for (uint st = 0u; st < 4u; ++st) {
      const half4 lx0 = live0 ? *(const device half4*)(xk + st * 16u) : half4(0.0h);
      const half4 lx1 = live1 ? *(const device half4*)(xk + k8 + st * 16u) : half4(0.0h);
      left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
      left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
      mg_df_q4_unpack_step(los[st][0], los[st][1], s4, m4, right);
      op.run(left, right, acc);
    }
  }

  if (live0) {
    const uint base0 = (sg * 8u + hy) * 32u + hx;
    #pragma clang loop unroll(full)
    for (short e = 0; e < 4; ++e) {
      part[base0 + uint(e)] = acc[e];
      part[base0 + 16u + uint(e)] = acc[8 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < rows && w0 + lane < n) {
    float v = part[sg * 32u + lane];
    #pragma clang loop unroll(full)
    for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
    Y[ulong(sg) * y_stride + w0 + lane] = bfloat(v);
  }
  if (rows > 8u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live1) {
      const uint base1 = (sg * 8u + hy) * 32u + hx;
      #pragma clang loop unroll(full)
      for (short e = 0; e < 4; ++e) {
        part[base1 + uint(e)] = acc[4 + e];
        part[base1 + 16u + uint(e)] = acc[12 + e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg + 8u < rows && w0 + lane < n) {
      float v = part[sg * 32u + lane];
      #pragma clang loop unroll(full)
      for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
      Y[ulong(sg + 8u) * y_stride + w0 + lane] = bfloat(v);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void mg_df_q4_nax_m16(
    const device half* Xh [[buffer(0)]],
    const device uint4* Wlo [[buffer(1)]],
    const device half4* Sc [[buffer(2)]],
    const device half4* Mn [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant MgDfQ4MatArgs& a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2048];
  mg_df_q4_nax_m16_tile(Xh, Wlo, Sc, Mn, Y, a.rows, a.n, a.k, a.y_stride, tg, sg, lane, part);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void mg_df_q4_nax_qkv_m16(
    const device half* Xh [[buffer(0)]],
    const device uint4* q_lo [[buffer(1)]], const device half4* q_sc [[buffer(2)]], const device half4* q_mn [[buffer(3)]],
    const device uint4* k_lo [[buffer(4)]], const device half4* k_sc [[buffer(5)]], const device half4* k_mn [[buffer(6)]],
    const device uint4* v_lo [[buffer(7)]], const device half4* v_sc [[buffer(8)]], const device half4* v_mn [[buffer(9)]],
    device bfloat* Yq [[buffer(10)]],
    device bfloat* Yk [[buffer(11)]],
    device bfloat* Yv [[buffer(12)]],
    constant MgDfQ4QkvArgs& a [[buffer(13)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2048];
  const uint tq = a.nq >> 5;
  const uint tk = a.nk >> 5;
  if (tg < tq) {
    mg_df_q4_nax_m16_tile(Xh, q_lo, q_sc, q_mn, Yq, a.rows, a.nq, a.k, a.nq, tg, sg, lane, part);
  } else if (tg < tq + tk) {
    mg_df_q4_nax_m16_tile(Xh, k_lo, k_sc, k_mn, Yk, a.rows, a.nk, a.k, a.nk, tg - tq, sg, lane, part);
  } else {
    mg_df_q4_nax_m16_tile(Xh, v_lo, v_sc, v_mn, Yv, a.rows, a.nv, a.k, a.nv, tg - tq - tk, sg, lane, part);
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void mg_df_q4_nax_gu_m16(
    const device half* Xh [[buffer(0)]],
    const device uint4* g_lo [[buffer(1)]], const device half4* g_sc [[buffer(2)]], const device half4* g_mn [[buffer(3)]],
    const device uint4* u_lo [[buffer(4)]], const device half4* u_sc [[buffer(5)]], const device half4* u_mn [[buffer(6)]],
    device bfloat* Yg [[buffer(7)]],
    device bfloat* Yu [[buffer(8)]],
    constant MgDfQ4GuArgs& a [[buffer(9)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2048];
  const uint tg_n = a.ng >> 5;
  if (tg < tg_n) {
    mg_df_q4_nax_m16_tile(Xh, g_lo, g_sc, g_mn, Yg, a.rows, a.ng, a.k, a.ng, tg, sg, lane, part);
  } else {
    mg_df_q4_nax_m16_tile(Xh, u_lo, u_sc, u_mn, Yu, a.rows, a.nu, a.k, a.nu, tg - tg_n, sg, lane, part);
  }
}
#endif
