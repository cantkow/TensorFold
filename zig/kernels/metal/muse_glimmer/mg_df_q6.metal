// Muse Glimmer 1.5 Metal 4 NAX tile-major Q6 (group-64 symmetric) kernels for DFlash-2 drafter:
// 1. Load-time GPU quantizer BF16 [N, K] -> (Wlo, Whi, Sc)
// 2. Fast BF16 -> FP16 activation conversion
// 3. 1..16-row NAX Q6 matmul (single, fused QKV, fused Gate/Up)
// 4. Fused 1..15-row NAX Q6 draft lm_head + softcap + chunk Top-16
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct MgDfQ6QuantArgs {
  uint n;
  uint k;
};

struct MgDfQ6MatArgs {
  uint rows;
  uint n;
  uint k;
  uint y_stride;
};

struct MgDfQ6QkvArgs {
  uint rows;
  uint k;
  uint nq;
  uint nk;
  uint nv;
};

struct MgDfQ6GuArgs {
  uint rows;
  uint k;
  uint ng;
  uint nu;
};

struct MgDfQ6HeadArgs {
  uint rows;
  uint n;
  uint k;
  uint chunks;
  uint top;
  float out_mult;
  float softcap;
  uint pad;
};

inline half mg_df_f32_to_f16_clamped(float x) {
  if (isfinite(x) && fabs(x) > 65504.0f) return half(copysign(65504.0f, x));
  return half(x);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void mg_df_bf16_to_f16(
    const device bfloat4* X [[buffer(0)]],
    device half4* Y [[buffer(1)]],
    constant uint& count4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid < count4) {
    const float4 v = float4(X[gid]);
    Y[gid] = half4(
        mg_df_f32_to_f16_clamped(v.x),
        mg_df_f32_to_f16_clamped(v.y),
        mg_df_f32_to_f16_clamped(v.z),
        mg_df_f32_to_f16_clamped(v.w));
  }
}

inline short2 mg_df_q6_frag_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

// Quantize BF16 [N, K] into NAX tile-major Q6 (32x64 tiles: 64 uint4 Wlo + 32 uint4 Whi + 8 half4 Sc per tile).
// Grid: (K / 64, ceil(N / 32), 1), TG: (32, 1, 1).
[[kernel, max_total_threads_per_threadgroup(32)]] void mg_df_quant_q6_nax(
    const device bfloat* W [[buffer(0)]],
    device uint4* Wlo [[buffer(1)]],
    device uint4* Whi [[buffer(2)]],
    device half4* Sc [[buffer(3)]],
    constant MgDfQ6QuantArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint kg = tg.x, nt = tg.y, k_groups = a.k >> 6, n0 = nt * 32u, k0 = kg * 64u;
  threadgroup float tg_inv[32];
  threadgroup half tg_sc[32];
  if (n0 + lane < a.n) {
    const device bfloat* wr = W + ulong(n0 + lane) * a.k + k0;
    float am = 0.0f;
    for (uint c = 0u; c < 64u; c += 4u) {
      const float4 v = fabs(float4(*(const device bfloat4*)(wr + c)));
      am = max(am, max(max(v.x, v.y), max(v.z, v.w)));
    }
    tg_sc[lane] = mg_df_f32_to_f16_clamped(am > 0.0f ? (am / 31.0f) : 0.0f);
    tg_inv[lane] = am > 0.0f ? (31.0f / am) : 0.0f;
  } else {
    tg_sc[lane] = half(0.0h);
    tg_inv[lane] = 0.0f;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const short2 home = mg_df_q6_frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  if (lane < 8u) {
    Sc[(ulong(nt) * k_groups + kg) * 8u + lane] =
        half4(tg_sc[lane], tg_sc[lane + 8u], tg_sc[lane + 16u], tg_sc[lane + 24u]);
  }
  uint lo_w[8], hi_w[4];
  const uint cols[4] = { hy, hy + 8u, hy + 16u, hy + 24u };
  const float invs[4] = { tg_inv[cols[0]], tg_inv[cols[1]], tg_inv[cols[2]], tg_inv[cols[3]] };
  #pragma unroll
  for (uint st = 0u; st < 4u; ++st) {
    uint u0 = 0u, u1 = 0u, h = 0u;
    const uint kb = k0 + st * 16u + hx;
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
      const uint row = n0 + cols[g];
      const float4 w = (row < a.n) ? float4(*(const device bfloat4*)(W + ulong(row) * a.k + kb)) : float4(0.0f);
      const float4 v = clamp(rint(w * invs[g]), -31.0f, 31.0f) + 31.0f;
      const uint q0 = uint(v.x), q1 = uint(v.y), q2 = uint(v.z), q3 = uint(v.w);
      const uint lo4 = (q0 & 15u) | ((q1 & 15u) << 4) | ((q2 & 15u) << 8) | ((q3 & 15u) << 12);
      const uint hi2 = ((q0 >> 4) & 3u) | (((q1 >> 4) & 3u) << 2) | (((q2 >> 4) & 3u) << 4) | (((q3 >> 4) & 3u) << 6);
      if (g == 0u) u0 |= lo4; else if (g == 1u) u0 |= (lo4 << 16); else if (g == 2u) u1 |= lo4; else u1 |= (lo4 << 16);
      h |= (hi2 << (g * 8u));
    }
    lo_w[st * 2u] = u0;
    lo_w[st * 2u + 1u] = u1;
    hi_w[st] = h;
  }
  const ulong tb = ulong(nt) * k_groups + kg;
  Wlo[tb * 64u + lane] = uint4(lo_w[0], lo_w[1], lo_w[2], lo_w[3]);
  Wlo[tb * 64u + 32u + lane] = uint4(lo_w[4], lo_w[5], lo_w[6], lo_w[7]);
  Whi[tb * 32u + lane] = uint4(hi_w[0], hi_w[1], hi_w[2], hi_w[3]);
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
template <typename R>
inline void mg_df_q6_unpack_step(uint u0, uint u1, uint h, half4 s4, half4 b4, thread R& right) {
  #pragma clang loop unroll(full)
  for (short e = 0; e < 4; ++e) { right[e] = fma(half((u0 & 15u) | ((h & 3u) << 4)), s4.x, b4.x); u0 >>= 4; h >>= 2; }
  #pragma clang loop unroll(full)
  for (short e = 0; e < 4; ++e) { right[4 + e] = fma(half((u0 & 15u) | ((h & 3u) << 4)), s4.y, b4.y); u0 >>= 4; h >>= 2; }
  #pragma clang loop unroll(full)
  for (short e = 0; e < 4; ++e) { right[8 + e] = fma(half((u1 & 15u) | ((h & 3u) << 4)), s4.z, b4.z); u1 >>= 4; h >>= 2; }
  #pragma clang loop unroll(full)
  for (short e = 0; e < 4; ++e) { right[12 + e] = fma(half((u1 & 15u) | ((h & 3u) << 4)), s4.w, b4.w); u1 >>= 4; h >>= 2; }
}

// Common 1..16-row NAX Q6 matmul tile: 256 threads (8 SGs) split k_groups across 32 output columns.
inline void mg_df_q6_nax_m16_tile(
    const device half* Xh,
    const device uint4* Wlo,
    const device uint4* Whi,
    const device half4* Sc,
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
  const short2 home = mg_df_q6_frag_home(ushort(lane));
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
  const device uint4* whi = Whi + ulong(nt) * k_groups * 32u + lane;
  const device half4* sp = Sc + ulong(nt) * k_groups * 8u + hy;

  const uint k_beg = (sg * k_groups) >> 3;
  const uint k_end = ((sg + 1u) * k_groups) >> 3;
  for (uint kg = k_beg; kg < k_end; ++kg) {
    const uint4 lo0 = wlo[kg * 64u];
    const uint4 lo1 = wlo[kg * 64u + 32u];
    const uint4 hi = whi[kg * 32u];
    const half4 s4 = sp[kg * 8u];
    const half4 b4 = half4(-31.0h) * s4;
    const uint los[4][2] = { { lo0.x, lo0.y }, { lo0.z, lo0.w }, { lo1.x, lo1.y }, { lo1.z, lo1.w } };
    const uint his[4] = { hi.x, hi.y, hi.z, hi.w };
    const device half* xk = xp + ulong(kg) * 64u;
    #pragma clang loop unroll(full)
    for (uint st = 0u; st < 4u; ++st) {
      const half4 lx0 = live0 ? *(const device half4*)(xk + st * 16u) : half4(0.0h);
      const half4 lx1 = live1 ? *(const device half4*)(xk + k8 + st * 16u) : half4(0.0h);
      left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
      left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
      mg_df_q6_unpack_step(los[st][0], los[st][1], his[st], s4, b4, right);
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

// Fused dynamic conv prep -> direct FP16 output (eliminates separate bf16_to_f16 + barrier).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_df_conv_prep_f16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* dyn [[buffer(1)]],
    const device bfloat* base [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant uint4& a [[buffer(4)]], // x=rows, y=width, z=groups, w=taps
    uint2 gid [[thread_position_in_grid]]) {
  const uint ch = gid.x;
  const uint r = gid.y;
  const uint rows = a.x, width = a.y, groups = a.z, taps = a.w;
  if (ch >= width || r >= rows) return;
  const uint g = ch / (width / groups);
  const device bfloat* dr = dyn + ulong(r) * (2u * taps * groups);
  float acc = 0.0f;
  for (uint t = 0u; t < taps; ++t) {
    if (r < t) break;
    const float xv = float(x[ulong(r - t) * width + ch]);
    const float bv = float(base[ulong(t) * width + ch]);
    const float dv = float(dr[t * groups + g]);
    acc += (bv + dv) * xv;
  }
  out[ulong(r) * width + ch] = mg_df_f32_to_f16_clamped(float(bfloat(acc)));
}

// Fused SwiGLU -> direct FP16 output (eliminates separate bf16_to_f16 + barrier).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_df_swiglu_f16(
    const device bfloat4* gate [[buffer(0)]],
    const device bfloat4* up [[buffer(1)]],
    device half4* out [[buffer(2)]],
    constant uint& count4 [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= count4) return;
  const float4 g = float4(gate[gid]);
  const float4 u = float4(up[gid]);
  const float4 s = (g / (1.0f + exp(-g))) * u;
  out[gid] = half4(
      mg_df_f32_to_f16_clamped(float(bfloat(s.x))),
      mg_df_f32_to_f16_clamped(float(bfloat(s.y))),
      mg_df_f32_to_f16_clamped(float(bfloat(s.z))),
      mg_df_f32_to_f16_clamped(float(bfloat(s.w))));
}

// Fused plain RMSNorm -> writes both BF16 and FP16 outputs in one pass.
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_df_rms_norm_bf16_f16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* y_bf16 [[buffer(2)]],
    device half* y_f16 [[buffer(3)]],
    constant uint2& dims [[buffer(4)]], // x=D, y=rows
    constant float& eps [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  const uint D = dims.x, rows = dims.y;
  if (r >= rows) return;
  const device bfloat* xr = x + ulong(r) * D;
  float ss = 0.0f;
  for (uint d = tid; d < D; d += 256u) {
    const float v = float(xr[d]);
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float rstd = rsqrt(tot / float(D) + eps);
  device bfloat* yb = y_bf16 + ulong(r) * D;
  device half* yh = y_f16 + ulong(r) * D;
  for (uint d = tid; d < D; d += 256u) {
    const bfloat vb = bfloat(float(xr[d]) * rstd * float(w[d]));
    yb[d] = vb;
    yh[d] = mg_df_f32_to_f16_clamped(float(vb));
  }
}

// Fused plain RMSNorm -> direct FP16 output (for target Q6 NAX lm_head).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_rms_norm_plain_f16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device half* y_f16 [[buffer(2)]],
    constant uint2& dims [[buffer(3)]], // x=D, y=rows
    constant float& eps [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  const uint D = dims.x, rows = dims.y;
  if (r >= rows) return;
  const device bfloat* xr = x + ulong(r) * D;
  float ss = 0.0f;
  for (uint d = tid; d < D; d += 256u) {
    const float v = float(xr[d]);
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float rstd = rsqrt(tot / float(D) + eps);
  device half* yh = y_f16 + ulong(r) * D;
  for (uint d = tid; d < D; d += 256u) {
    const bfloat vb = bfloat(float(xr[d]) * rstd * float(w[d]));
    yh[d] = mg_df_f32_to_f16_clamped(float(vb));
  }
}

// 0-ULP bit-exact Metal 4 NAX Q6 target LM head (rows 1..128 in 16-row tiles -> float logits).
// Grid: (ceil(vocab / 32), ceil(rows / 16), 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_q6_nax_lm_head_f32(
    const device half* Xh [[buffer(0)]],
    const device uint4* Wlo [[buffer(1)]],
    const device uint4* Whi [[buffer(2)]],
    const device half4* Sc [[buffer(3)]],
    device float* Y [[buffer(4)]],
    constant MgDfQ6MatArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2048];
  const uint nt = tg.x;
  const uint w0 = nt * 32u;
  const uint r_base = tg.y * 16u;
  if (w0 >= a.n || r_base >= a.rows) return;
  const uint r_rem = min(16u, a.rows - r_base);
  const uint k_groups = a.k >> 6;
  const short2 home = mg_df_q6_frag_home(ushort(lane));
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

  const bool live0 = hy < r_rem;
  const bool live1 = (hy + 8u) < r_rem;
  const ulong k8 = ulong(8u) * a.k;
  const device half* xp = Xh + ulong(r_base + (live0 ? hy : 0u)) * a.k + hx;
  const device uint4* wlo = Wlo + ulong(nt) * k_groups * 64u + lane;
  const device uint4* whi = Whi + ulong(nt) * k_groups * 32u + lane;
  const device half4* sp = Sc + ulong(nt) * k_groups * 8u + hy;

  const uint k_beg = (sg * k_groups) >> 3;
  const uint k_end = ((sg + 1u) * k_groups) >> 3;
  for (uint kg = k_beg; kg < k_end; ++kg) {
    const uint4 lo0 = wlo[kg * 64u];
    const uint4 lo1 = wlo[kg * 64u + 32u];
    const uint4 hi = whi[kg * 32u];
    const half4 s4 = sp[kg * 8u];
    const half4 b4 = half4(-31.0h) * s4;
    const uint los[4][2] = { { lo0.x, lo0.y }, { lo0.z, lo0.w }, { lo1.x, lo1.y }, { lo1.z, lo1.w } };
    const uint his[4] = { hi.x, hi.y, hi.z, hi.w };
    const device half* xk = xp + ulong(kg) * 64u;
    #pragma clang loop unroll(full)
    for (uint st = 0u; st < 4u; ++st) {
      const half4 lx0 = live0 ? *(const device half4*)(xk + st * 16u) : half4(0.0h);
      const half4 lx1 = live1 ? *(const device half4*)(xk + k8 + st * 16u) : half4(0.0h);
      left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
      left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
      mg_df_q6_unpack_step(los[st][0], los[st][1], his[st], s4, b4, right);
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
  if (sg < r_rem && w0 + lane < a.n) {
    float v = part[sg * 32u + lane];
    #pragma clang loop unroll(full)
    for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
    Y[ulong(r_base + sg) * a.y_stride + w0 + lane] = v;
  }
  if (r_rem > 8u) {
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
    if (sg + 8u < r_rem && w0 + lane < a.n) {
      float v = part[sg * 32u + lane];
      #pragma clang loop unroll(full)
      for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
      Y[ulong(r_base + sg + 8u) * a.y_stride + w0 + lane] = v;
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void mg_df_q6_nax_m16(
    const device half* Xh [[buffer(0)]],
    const device uint4* Wlo [[buffer(1)]],
    const device uint4* Whi [[buffer(2)]],
    const device half4* Sc [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant MgDfQ6MatArgs& a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2048];
  mg_df_q6_nax_m16_tile(Xh, Wlo, Whi, Sc, Y, a.rows, a.n, a.k, a.y_stride, tg, sg, lane, part);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void mg_df_q6_nax_qkv_m16(
    const device half* Xh [[buffer(0)]],
    const device uint4* q_lo [[buffer(1)]], const device uint4* q_hi [[buffer(2)]], const device half4* q_sc [[buffer(3)]],
    const device uint4* k_lo [[buffer(4)]], const device uint4* k_hi [[buffer(5)]], const device half4* k_sc [[buffer(6)]],
    const device uint4* v_lo [[buffer(7)]], const device uint4* v_hi [[buffer(8)]], const device half4* v_sc [[buffer(9)]],
    device bfloat* Yq [[buffer(10)]],
    device bfloat* Yk [[buffer(11)]],
    device bfloat* Yv [[buffer(12)]],
    constant MgDfQ6QkvArgs& a [[buffer(13)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2048];
  const uint tq = a.nq >> 5;
  const uint tk = a.nk >> 5;
  if (tg < tq) {
    mg_df_q6_nax_m16_tile(Xh, q_lo, q_hi, q_sc, Yq, a.rows, a.nq, a.k, a.nq, tg, sg, lane, part);
  } else if (tg < tq + tk) {
    mg_df_q6_nax_m16_tile(Xh, k_lo, k_hi, k_sc, Yk, a.rows, a.nk, a.k, a.nk, tg - tq, sg, lane, part);
  } else {
    mg_df_q6_nax_m16_tile(Xh, v_lo, v_hi, v_sc, Yv, a.rows, a.nv, a.k, a.nv, tg - tq - tk, sg, lane, part);
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void mg_df_q6_nax_gu_m16(
    const device half* Xh [[buffer(0)]],
    const device uint4* g_lo [[buffer(1)]], const device uint4* g_hi [[buffer(2)]], const device half4* g_sc [[buffer(3)]],
    const device uint4* u_lo [[buffer(4)]], const device uint4* u_hi [[buffer(5)]], const device half4* u_sc [[buffer(6)]],
    device bfloat* Yg [[buffer(7)]],
    device bfloat* Yu [[buffer(8)]],
    constant MgDfQ6GuArgs& a [[buffer(9)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2048];
  const uint tg_n = a.ng >> 5;
  if (tg < tg_n) {
    mg_df_q6_nax_m16_tile(Xh, g_lo, g_hi, g_sc, Yg, a.rows, a.ng, a.k, a.ng, tg, sg, lane, part);
  } else {
    mg_df_q6_nax_m16_tile(Xh, u_lo, u_hi, u_sc, Yu, a.rows, a.nu, a.k, a.nu, tg - tg_n, sg, lane, part);
  }
}

inline void mg_df_q6_topk16_insert(
    float v, uint j, threadgroup float* vals, threadgroup uint* ids,
    thread float& cur_min, thread uint& cur_id, thread uint& cur_pos) {
  if (v > cur_min || (v == cur_min && j < cur_id)) {
    vals[cur_pos] = v;
    ids[cur_pos] = j;
    float mn = vals[0];
    uint mid = ids[0], mp = 0u;
    for (uint m = 1u; m < 16u; ++m) {
      if (vals[m] < mn || (vals[m] == mn && ids[m] > mid)) { mn = vals[m]; mid = ids[m]; mp = m; }
    }
    cur_min = mn;
    cur_id = mid;
    cur_pos = mp;
  }
}

// Fused NAX Q6 draft lm_head + softcap + chunk Top-16 for 1..15 rows (128 threads = 4 SGs/TG, 7.5 KB TG SRAM).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_df_q6_nax_head_topk_m16(
    const device half* Xh [[buffer(0)]],
    const device uint4* Wlo [[buffer(1)]],
    const device uint4* Whi [[buffer(2)]],
    const device half4* Sc [[buffer(3)]],
    device float* VOUT [[buffer(4)]],
    device uint* IOUT [[buffer(5)]],
    constant MgDfQ6HeadArgs& a [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  if (tg >= a.chunks || a.rows == 0u) return;
  threadgroup float sv[4][15][16];
  threadgroup uint si[4][15][16];
  if (lane < 16u) {
    #pragma unroll
    for (uint r = 0u; r < 15u; ++r) {
      sv[sg][r][lane] = -INFINITY;
      si[sg][r][lane] = 0xffffffffu;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto shape = matmul2d_descriptor(
      16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

  const short2 home = mg_df_q6_frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint hy_base = ((hy & 4u) << 2) | ((hy & 3u) << 1);
  const bool live0 = hy < a.rows;
  const bool live1 = (hy + 8u) < a.rows;
  const uint n_tiles = (a.n + 31u) >> 5;
  const uint k_groups = a.k >> 6;
  const uint chunk_t = (n_tiles + a.chunks - 1u) / a.chunks;
  const uint t_beg = tg * chunk_t;
  const uint t_end = min(t_beg + chunk_t, n_tiles);

  float cur_min0 = -INFINITY, cur_min1 = -INFINITY;
  uint cur_id0 = 0xffffffffu, cur_id1 = 0xffffffffu;
  uint cur_pos0 = 0u, cur_pos1 = 0u;
  const ulong k8 = ulong(8u) * a.k;
  const device half* xp = Xh + ulong(live0 ? hy : 0u) * a.k + hx;

  for (uint nt = t_beg + sg; nt < t_end; nt += 4u) {
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
    const device uint4* wlo = Wlo + ulong(nt) * k_groups * 64u + lane;
    const device uint4* whi = Whi + ulong(nt) * k_groups * 32u + lane;
    const device half4* sp = Sc + ulong(nt) * k_groups * 8u + hy;
    for (uint kg = 0u; kg < k_groups; ++kg) {
      const uint4 lo0 = wlo[kg * 64u];
      const uint4 lo1 = wlo[kg * 64u + 32u];
      const uint4 hi = whi[kg * 32u];
      const half4 s4 = sp[kg * 8u];
      const half4 b4 = half4(-31.0h) * s4;
      const uint los[4][2] = { { lo0.x, lo0.y }, { lo0.z, lo0.w }, { lo1.x, lo1.y }, { lo1.z, lo1.w } };
      const uint his[4] = { hi.x, hi.y, hi.z, hi.w };
      const device half* xk = xp + ulong(kg) * 64u;
      #pragma clang loop unroll(full)
      for (uint st = 0u; st < 4u; ++st) {
        const half4 lx0 = live0 ? *(const device half4*)(xk + st * 16u) : half4(0.0h);
        const half4 lx1 = live1 ? *(const device half4*)(xk + k8 + st * 16u) : half4(0.0h);
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
        mg_df_q6_unpack_step(los[st][0], los[st][1], his[st], s4, b4, right);
        op.run(left, right, acc);
      }
    }

    const uint base_c = nt * 32u + hx;
    // Rows 0..7
    float lmx0 = -INFINITY;
    if (live0) {
      #pragma unroll
      for (short e = 0; e < 4; ++e) {
        if (base_c + uint(e) < a.n) lmx0 = max(lmx0, acc[e]);
        if (base_c + 16u + uint(e) < a.n) lmx0 = max(lmx0, acc[8 + e]);
      }
    }
    if (simd_any(live0 && (lmx0 > cur_min0 || (lmx0 == cur_min0 && base_c < cur_id0)))) {
      #pragma unroll
      for (uint pass = 0u; pass < 4u; ++pass) {
        if (live0 && (hx == pass * 4u) && (lmx0 > cur_min0 || (lmx0 == cur_min0 && base_c < cur_id0))) {
          for (short e = 0; e < 4; ++e) {
            const uint j = base_c + uint(e);
            if (j < a.n) mg_df_q6_topk16_insert(acc[e], j, sv[sg][hy], si[sg][hy], cur_min0, cur_id0, cur_pos0);
            const uint j2 = base_c + 16u + uint(e);
            if (j2 < a.n) mg_df_q6_topk16_insert(acc[8 + e], j2, sv[sg][hy], si[sg][hy], cur_min0, cur_id0, cur_pos0);
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const ushort src = ushort(hy_base | ((pass & 2u) << 2) | (pass & 1u));
        cur_min0 = simd_shuffle(cur_min0, src);
        cur_id0 = simd_shuffle(cur_id0, src);
        cur_pos0 = simd_shuffle(cur_pos0, src);
      }
    }

    // Rows 8..14
    float lmx1 = -INFINITY;
    if (live1) {
      #pragma unroll
      for (short e = 0; e < 4; ++e) {
        if (base_c + uint(e) < a.n) lmx1 = max(lmx1, acc[4 + e]);
        if (base_c + 16u + uint(e) < a.n) lmx1 = max(lmx1, acc[12 + e]);
      }
    }
    if (simd_any(live1 && (lmx1 > cur_min1 || (lmx1 == cur_min1 && base_c < cur_id1)))) {
      #pragma unroll
      for (uint pass = 0u; pass < 4u; ++pass) {
        if (live1 && (hx == pass * 4u) && (lmx1 > cur_min1 || (lmx1 == cur_min1 && base_c < cur_id1))) {
          for (short e = 0; e < 4; ++e) {
            const uint j = base_c + uint(e);
            if (j < a.n) mg_df_q6_topk16_insert(acc[4 + e], j, sv[sg][hy + 8u], si[sg][hy + 8u], cur_min1, cur_id1, cur_pos1);
            const uint j2 = base_c + 16u + uint(e);
            if (j2 < a.n) mg_df_q6_topk16_insert(acc[12 + e], j2, sv[sg][hy + 8u], si[sg][hy + 8u], cur_min1, cur_id1, cur_pos1);
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const ushort src = ushort(hy_base | ((pass & 2u) << 2) | (pass & 1u));
        cur_min1 = simd_shuffle(cur_min1, src);
        cur_id1 = simd_shuffle(cur_id1, src);
        cur_pos1 = simd_shuffle(cur_pos1, src);
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool do_cap = (a.softcap > 0.0f);
  const float inv_cap = do_cap ? (1.0f / a.softcap) : 0.0f;

  for (uint r = sg; r < a.rows; r += 4u) {
    float lv0 = sv[lane >> 4][r][lane & 15u];
    float lv1 = sv[2u + (lane >> 4)][r][lane & 15u];
    uint li0 = si[lane >> 4][r][lane & 15u];
    uint li1 = si[2u + (lane >> 4)][r][lane & 15u];
    const size_t out_base = ((size_t)r * a.chunks + tg) * a.top;
    for (uint m = 0u; m < a.top; ++m) {
      const bool p1 = lv1 > lv0 || (lv1 == lv0 && li1 < li0);
      const float bv = p1 ? lv1 : lv0;
      const uint bi = p1 ? li1 : li0;
      const float gm = simd_max(bv);
      const uint gi = simd_min(bv == gm ? bi : 0xffffffffu);
      if (bi == gi && gi != 0xffffffffu) {
        if (p1) { lv1 = -INFINITY; li1 = 0xffffffffu; } else { lv0 = -INFINITY; li0 = 0xffffffffu; }
      }
      if (lane == 0u) {
        float val = gm * a.out_mult;
        if (do_cap && isfinite(val)) val = a.softcap * precise::tanh(val * inv_cap);
        VOUT[out_base + m] = val;
        IOUT[out_base + m] = gi;
      }
    }
  }
}
#endif
