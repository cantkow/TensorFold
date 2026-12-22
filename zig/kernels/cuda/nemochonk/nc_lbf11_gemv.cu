// Bit-exact LBF11 (11.3-bit lossless BF16) roofline GEMV (r=1,2,3,4,5,8), fused Gate+Down, and fused LM-head argmax.
#include "nc_dense_common.cuh"

// Decode 8 bit-exact BF16 weights from pre-fetched (sm2, my_bp, esc_off) for software-pipelined MLP!
__device__ __forceinline__ void nc_lbf11_decode8_from(
    uint2 sm2,
    uint32_t my_bp,
    const uint8_t* ep,
    uint32_t lane,
    uint32_t lane_mask,
    uint32_t e_base,
    float (&w)[8]) {
#pragma unroll
  for (uint32_t e = 0u; e < 8u; ++e) {
    const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, my_bp, e * 3u + 0u);
    const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, my_bp, e * 3u + 1u);
    const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, my_bp, e * 3u + 2u);
    const uint32_t esc_mask = b0 & b1 & b2;
    const uint32_t ec = ((b0 >> lane) & 1u) | (((b1 >> lane) & 1u) << 1) | (((b2 >> lane) & 1u) << 2);
    const uint32_t exp = (ec == 7u)
        ? static_cast<uint32_t>(__ldg(ep + __popc(esc_mask & lane_mask)))
        : (e_base + ec);
    ep += __popc(esc_mask);
    const uint32_t word = (e < 4u) ? sm2.x : sm2.y;
    const uint32_t smb = (word >> ((e & 3u) * 8u)) & 0xFFu;
    const uint32_t f_bits = ((smb & 0x80u) << 24) | (exp << 23) | ((smb & 0x7Fu) << 16);
    w[e] = __uint_as_float(f_bits);
  }
}

// Decode 8 bit-exact BF16 weights for this lane inside a 256-weight LBF11 block directly into FP32 registers.
__device__ __forceinline__ void nc_lbf11_decode8(
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ esc_off,
    const uint8_t* __restrict__ esc,
    uint64_t blk,
    uint32_t lane,
    uint32_t lane_mask,
    uint32_t e_base,
    float (&w)[8]) {
  const uint2 sm2 = __ldg(reinterpret_cast<const uint2*>(sm + blk * 256u + lane * 8u));
  const uint32_t my_bp = (lane < 24u) ? __ldg(bp + blk * 24u + lane) : 0u;
  const uint8_t* ep = esc + __ldg(esc_off + blk);
  nc_lbf11_decode8_from(sm2, my_bp, ep, lane, lane_mask, e_base, w);
}

__device__ __forceinline__ float nc_lbf11_dot8_f(float4 x0, float4 x1, const float (&w)[8], float acc) {
  acc = fmaf(x0.x, w[0], acc);
  acc = fmaf(x0.y, w[1], acc);
  acc = fmaf(x0.z, w[2], acc);
  acc = fmaf(x0.w, w[3], acc);
  acc = fmaf(x1.x, w[4], acc);
  acc = fmaf(x1.y, w[5], acc);
  acc = fmaf(x1.z, w[6], acc);
  acc = fmaf(x1.w, w[7], acc);
  return acc;
}

// Single-row LBF11 GEMV: 2 rows/warp = 8 rows/block (high occupancy, 2x X reuse, identical reduction to r=2..8).
template <typename OutT>
__device__ __forceinline__ void nc_lbf11_gemv_r1_impl(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ esc_off,
    const uint8_t* __restrict__ esc,
    OutT* __restrict__ Y,
    DenseArgs a,
    uint32_t e_base) {
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t lane_mask = (1u << lane) - 1u;
  const uint32_t n0 = (blockIdx.x * 4u + sg) * 2u;
  if (n0 >= a.N) return;
  const bool h1 = (n0 + 1u < a.N);
  const uint32_t G = a.K >> 8;
  const uint64_t b0_base = static_cast<uint64_t>(n0) * G;
  const uint64_t b1_base = static_cast<uint64_t>(h1 ? (n0 + 1u) : n0) * G;
  const uint4* xq = reinterpret_cast<const uint4*>(X);
  float a0 = 0.0f, a1 = 0.0f;
  for (uint32_t g = 0u; g < G; ++g) {
    const uint4 xv = __ldg(xq + g * 32u + lane);
    const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
    const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
    float w0[8];
    nc_lbf11_decode8(sm, bp, esc_off, esc, b0_base + g, lane, lane_mask, e_base, w0);
    a0 = nc_lbf11_dot8_f(x0, x1, w0, a0);
    if (h1) {
      float w1[8];
      nc_lbf11_decode8(sm, bp, esc_off, esc, b1_base + g, lane, lane_mask, e_base, w1);
      a1 = nc_lbf11_dot8_f(x0, x1, w1, a1);
    }
  }
  float v0 = nc_warp_sum(a0);
  float v1 = h1 ? nc_warp_sum(a1) : 0.0f;
  if (lane == 0u) {
    if (a.clamp_scale > 0.0f) {
      v0 = nc_clamped_relu2(v0, a.clamp_scale);
      if (h1) v1 = nc_clamped_relu2(v1, a.clamp_scale);
    }
    Y[n0] = nc_cast_out<OutT>(v0);
    if (h1) Y[n0 + 1u] = nc_cast_out<OutT>(v1);
  }
}

// Multi-row LBF11 GEMV (r=2,3,4,5): 2 rows/warp = 8 rows/block, exact same reduction order as r=1.
template <typename OutT, int RB>
__device__ __forceinline__ void nc_lbf11_gemv_2rw_impl(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ esc_off,
    const uint8_t* __restrict__ esc,
    OutT* __restrict__ Y,
    DenseArgs a,
    uint32_t e_base) {
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t lane_mask = (1u << lane) - 1u;
  const uint32_t n0 = (blockIdx.x * 4u + sg) * 2u;
  if (n0 >= a.N) return;
  const bool h1 = (n0 + 1u < a.N);
  const uint32_t G = a.K >> 8;
  const uint64_t b0_base = static_cast<uint64_t>(n0) * G;
  const uint64_t b1_base = static_cast<uint64_t>(h1 ? (n0 + 1u) : n0) * G;
  for (uint32_t r0 = 0; r0 < a.rows; r0 += RB) {
    const uint4* xp[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) {
      const uint32_t rr = (r0 + static_cast<uint32_t>(r) < a.rows) ? (r0 + static_cast<uint32_t>(r)) : (a.rows - 1u);
      xp[r] = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(rr) * a.x_stride);
    }
    float a0[RB], a1[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }
    for (uint32_t g = 0u; g < G; ++g) {
      float w0[8], w1[8];
      nc_lbf11_decode8(sm, bp, esc_off, esc, b0_base + g, lane, lane_mask, e_base, w0);
      if (h1) nc_lbf11_decode8(sm, bp, esc_off, esc, b1_base + g, lane, lane_mask, e_base, w1);
#pragma unroll
      for (int r = 0; r < RB; ++r) {
        const uint4 xv = __ldg(xp[r] + g * 32u + lane);
        const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
        const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
        a0[r] = nc_lbf11_dot8_f(x0, x1, w0, a0[r]);
        if (h1) a1[r] = nc_lbf11_dot8_f(x0, x1, w1, a1[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) {
      float v0 = nc_warp_sum(a0[r]);
      float v1 = h1 ? nc_warp_sum(a1[r]) : 0.0f;
      if (lane == 0u && r0 + static_cast<uint32_t>(r) < a.rows) {
        const uint64_t row_off = static_cast<uint64_t>(r0 + static_cast<uint32_t>(r)) * a.y_stride;
        if (a.clamp_scale > 0.0f) {
          v0 = nc_clamped_relu2(v0, a.clamp_scale);
          if (h1) v1 = nc_clamped_relu2(v1, a.clamp_scale);
        }
        Y[row_off + n0] = nc_cast_out<OutT>(v0);
        if (h1) Y[row_off + n0 + 1u] = nc_cast_out<OutT>(v1);
      }
    }
  }
}

// Wide multi-row LBF11 GEMV (r=6..15, tree verify M=7..12): 1 row/warp = 4 rows/block.
template <typename OutT, int RB>
__device__ __forceinline__ void nc_lbf11_gemv_1rw_impl(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ esc_off,
    const uint8_t* __restrict__ esc,
    OutT* __restrict__ Y,
    DenseArgs a,
    uint32_t e_base) {
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t lane_mask = (1u << lane) - 1u;
  const uint32_t n = blockIdx.x * 4u + sg;
  if (n >= a.N) return;
  const uint32_t G = a.K >> 8;
  const uint64_t b_base = static_cast<uint64_t>(n) * G;
  for (uint32_t r0 = 0; r0 < a.rows; r0 += RB) {
    const uint4* xp[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) {
      const uint32_t rr = (r0 + static_cast<uint32_t>(r) < a.rows) ? (r0 + static_cast<uint32_t>(r)) : (a.rows - 1u);
      xp[r] = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(rr) * a.x_stride);
    }
    float acc[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
    for (uint32_t g = 0u; g < G; ++g) {
      float w[8];
      nc_lbf11_decode8(sm, bp, esc_off, esc, b_base + g, lane, lane_mask, e_base, w);
#pragma unroll
      for (int r = 0; r < RB; ++r) {
        const uint4 xv = __ldg(xp[r] + g * 32u + lane);
        const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
        const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
        acc[r] = nc_lbf11_dot8_f(x0, x1, w, acc[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) {
      float v = nc_warp_sum(acc[r]);
      if (lane == 0u && r0 + static_cast<uint32_t>(r) < a.rows) {
        if (a.clamp_scale > 0.0f) v = nc_clamped_relu2(v, a.clamp_scale);
        Y[static_cast<uint64_t>(r0 + static_cast<uint32_t>(r)) * a.y_stride + n] = nc_cast_out<OutT>(v);
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(128) nc_lbf11_gemv_bf16_r1(
    const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc, __nv_bfloat16* __restrict__ Y,
    DenseArgs a, uint32_t e_base) { nc_lbf11_gemv_r1_impl<__nv_bfloat16>(X, sm, bp, eo, esc, Y, a, e_base); }

extern "C" __global__ void __launch_bounds__(128) nc_lbf11_gemv_f32_r1(
    const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc, float* __restrict__ Y,
    DenseArgs a, uint32_t e_base) { nc_lbf11_gemv_r1_impl<float>(X, sm, bp, eo, esc, Y, a, e_base); }

#define NC_LBF11_2RW_DEF(SYM, T, RB) \
  extern "C" __global__ void __launch_bounds__(128) SYM( \
      const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp, \
      const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc, T* __restrict__ Y, \
      DenseArgs a, uint32_t e_base) { nc_lbf11_gemv_2rw_impl<T, RB>(X, sm, bp, eo, esc, Y, a, e_base); }
NC_LBF11_2RW_DEF(nc_lbf11_gemv_bf16_r2, __nv_bfloat16, 2) NC_LBF11_2RW_DEF(nc_lbf11_gemv_bf16_r3, __nv_bfloat16, 3)
NC_LBF11_2RW_DEF(nc_lbf11_gemv_bf16_r4, __nv_bfloat16, 4) NC_LBF11_2RW_DEF(nc_lbf11_gemv_bf16_r5, __nv_bfloat16, 5)
NC_LBF11_2RW_DEF(nc_lbf11_gemv_f32_r2, float, 2) NC_LBF11_2RW_DEF(nc_lbf11_gemv_f32_r3, float, 3)
NC_LBF11_2RW_DEF(nc_lbf11_gemv_f32_r4, float, 4) NC_LBF11_2RW_DEF(nc_lbf11_gemv_f32_r5, float, 5)

#define NC_LBF11_1RW_DEF(SYM, T, RB) \
  extern "C" __global__ void __launch_bounds__(128) SYM( \
      const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp, \
      const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc, T* __restrict__ Y, \
      DenseArgs a, uint32_t e_base) { nc_lbf11_gemv_1rw_impl<T, RB>(X, sm, bp, eo, esc, Y, a, e_base); }
NC_LBF11_1RW_DEF(nc_lbf11_gemv1_bf16_r1, __nv_bfloat16, 1) NC_LBF11_1RW_DEF(nc_lbf11_gemv1_bf16_r2, __nv_bfloat16, 2)
NC_LBF11_1RW_DEF(nc_lbf11_gemv1_bf16_r3, __nv_bfloat16, 3) NC_LBF11_1RW_DEF(nc_lbf11_gemv1_bf16_r4, __nv_bfloat16, 4)
NC_LBF11_1RW_DEF(nc_lbf11_gemv1_bf16_r5, __nv_bfloat16, 5)
NC_LBF11_1RW_DEF(nc_lbf11_gemv1_f32_r1, float, 1) NC_LBF11_1RW_DEF(nc_lbf11_gemv1_f32_r2, float, 2)
NC_LBF11_1RW_DEF(nc_lbf11_gemv1_f32_r3, float, 3) NC_LBF11_1RW_DEF(nc_lbf11_gemv1_f32_r4, float, 4)
NC_LBF11_1RW_DEF(nc_lbf11_gemv1_f32_r5, float, 5)

extern "C" __global__ void __launch_bounds__(128) nc_lbf11_gemv_bf16_r8(
    const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc, __nv_bfloat16* __restrict__ Y,
    DenseArgs a, uint32_t e_base) { nc_lbf11_gemv_1rw_impl<__nv_bfloat16, 8>(X, sm, bp, eo, esc, Y, a, e_base); }

extern "C" __global__ void __launch_bounds__(128) nc_lbf11_gemv_f32_r8(
    const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc, float* __restrict__ Y,
    DenseArgs a, uint32_t e_base) { nc_lbf11_gemv_1rw_impl<float, 8>(X, sm, bp, eo, esc, Y, a, e_base); }

// Fused bit-exact LBF11 router gate (F32) + latent down_proj (BF16) in 1 launch (2 rows/warp = 8 rows/block).
__device__ __forceinline__ void nc_lbf11_gd_store(
    float* __restrict__ Y_gate, __nv_bfloat16* __restrict__ Y_down, GateDownArgs a, uint32_t rr, uint32_t n, float v) {
  if (n < a.N_gate) {
    Y_gate[static_cast<uint64_t>(rr) * a.N_gate + n] = v;
  } else {
    Y_down[static_cast<uint64_t>(rr) * a.N_down + (n - a.N_gate)] = __float2bfloat16(v);
  }
}

template <int RB>
__device__ __forceinline__ void nc_lbf11_gd_impl(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc,
    float* __restrict__ Y_gate, __nv_bfloat16* __restrict__ Y_down,
    GateDownArgs a, uint32_t e_base) {
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t lane_mask = (1u << lane) - 1u;
  const uint32_t total_N = a.N_gate + a.N_down;
  const uint32_t n0 = (blockIdx.x * 4u + sg) * 2u;
  if (n0 >= total_N) return;
  const bool h1 = (n0 + 1u < total_N);
  const uint32_t G = a.K >> 8;
  const uint64_t b0_base = static_cast<uint64_t>(n0) * G;
  const uint64_t b1_base = static_cast<uint64_t>(h1 ? (n0 + 1u) : n0) * G;
  for (uint32_t r0 = 0; r0 < a.rows; r0 += RB) {
    const uint4* xp[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) {
      const uint32_t rr = (r0 + static_cast<uint32_t>(r) < a.rows) ? (r0 + static_cast<uint32_t>(r)) : (a.rows - 1u);
      xp[r] = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(rr) * a.K);
    }
    float a0[RB], a1[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }
    for (uint32_t g = 0u; g < G; ++g) {
      float w0[8], w1[8];
      nc_lbf11_decode8(sm, bp, eo, esc, b0_base + g, lane, lane_mask, e_base, w0);
      if (h1) nc_lbf11_decode8(sm, bp, eo, esc, b1_base + g, lane, lane_mask, e_base, w1);
#pragma unroll
      for (int r = 0; r < RB; ++r) {
        const uint4 xv = __ldg(xp[r] + g * 32u + lane);
        const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
        const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
        a0[r] = nc_lbf11_dot8_f(x0, x1, w0, a0[r]);
        if (h1) a1[r] = nc_lbf11_dot8_f(x0, x1, w1, a1[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) {
      const float v0 = nc_warp_sum(a0[r]);
      const float v1 = h1 ? nc_warp_sum(a1[r]) : 0.0f;
      if (lane == 0u && r0 + static_cast<uint32_t>(r) < a.rows) {
        const uint32_t rr = r0 + static_cast<uint32_t>(r);
        nc_lbf11_gd_store(Y_gate, Y_down, a, rr, n0, v0);
        if (h1) nc_lbf11_gd_store(Y_gate, Y_down, a, rr, n0 + 1u, v1);
      }
    }
  }
}

#define NC_LBF11_GD_DEF(SYM, RB) \
  extern "C" __global__ void __launch_bounds__(128) SYM( \
      const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp, \
      const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc, \
      float* __restrict__ Y_gate, __nv_bfloat16* __restrict__ Y_down, \
      GateDownArgs a, uint32_t e_base) { nc_lbf11_gd_impl<RB>(X, sm, bp, eo, esc, Y_gate, Y_down, a, e_base); }
NC_LBF11_GD_DEF(nc_lbf11_gate_down_r1, 1) NC_LBF11_GD_DEF(nc_lbf11_gate_down_r2, 2) NC_LBF11_GD_DEF(nc_lbf11_gate_down_r3, 3)
NC_LBF11_GD_DEF(nc_lbf11_gate_down_r4, 4) NC_LBF11_GD_DEF(nc_lbf11_gate_down_r5, 5) NC_LBF11_GD_DEF(nc_lbf11_gate_down_r8, 8)

// Exact fused LBF11 LM-head + argmax (r=1, K <= 4096) with optional ASCII_32K draft-to-vocab LUT.
struct ArgmaxPartOut {
  float val;
  uint32_t idx;
};

__device__ __forceinline__ bool nc_lbf11_better(float v, uint32_t i, float bv, uint32_t bi) {
  return (v > bv) || (v == bv && i < bi);
}

extern "C" __global__ void __launch_bounds__(128) nc_lbf11_lmhead_argmax_r1(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ esc_off,
    const uint8_t* __restrict__ esc,
    const uint32_t* __restrict__ row_lut,
    ArgmaxPartOut* __restrict__ part,
    DenseArgs a,
    uint32_t e_base,
    uint32_t row_off) {
  __shared__ float s_bv[4];
  __shared__ uint32_t s_bi[4];

  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t lane_mask = (1u << lane) - 1u;
  const uint32_t G = a.K >> 8;
  const uint4* xq = reinterpret_cast<const uint4*>(X);

  const uint32_t blk_rows = (a.N + gridDim.x - 1u) / gridDim.x;
  const uint32_t row_beg = blockIdx.x * blk_rows;
  const uint32_t row_end = (row_beg + blk_rows < a.N) ? (row_beg + blk_rows) : a.N;

  float bv = -INFINITY;
  uint32_t bi = 0xFFFFFFFFu;

  for (uint32_t n0 = row_beg + sg * 2u; n0 < row_end; n0 += 8u) {
    const uint32_t n1 = n0 + 1u;
    const bool h1 = (n1 < row_end);
    const uint64_t b0_base = static_cast<uint64_t>(n0) * G;
    const uint64_t b1_base = static_cast<uint64_t>(h1 ? n1 : n0) * G;
    float acc0 = 0.0f, acc1 = 0.0f;
    // Interleaved dual-row + 1-stage prefetch overlaps (sm, bp, esc_off) DRAM fetches across BOTH rows & next g!
    uint2 sm0 = __ldg(reinterpret_cast<const uint2*>(sm + b0_base * 256u + lane * 8u));
    uint32_t bp0 = (lane < 24u) ? __ldg(bp + b0_base * 24u + lane) : 0u;
    uint32_t eo0 = __ldg(esc_off + b0_base);
    uint2 sm1 = h1 ? __ldg(reinterpret_cast<const uint2*>(sm + b1_base * 256u + lane * 8u)) : make_uint2(0u, 0u);
    uint32_t bp1 = (h1 && lane < 24u) ? __ldg(bp + b1_base * 24u + lane) : 0u;
    uint32_t eo1 = h1 ? __ldg(esc_off + b1_base) : 0u;
    for (uint32_t g = 0u; g < G; ++g) {
      const uint4 xv = __ldg(xq + g * 32u + lane);
      const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
      const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
      uint2 nsm0 = make_uint2(0u, 0u), nsm1 = make_uint2(0u, 0u);
      uint32_t nbp0 = 0u, neo0 = 0u, nbp1 = 0u, neo1 = 0u;
      if (g + 1u < G) {
        const uint64_t nb0 = b0_base + g + 1u;
        nsm0 = __ldg(reinterpret_cast<const uint2*>(sm + nb0 * 256u + lane * 8u));
        nbp0 = (lane < 24u) ? __ldg(bp + nb0 * 24u + lane) : 0u;
        neo0 = __ldg(esc_off + nb0);
        if (h1) {
          const uint64_t nb1 = b1_base + g + 1u;
          nsm1 = __ldg(reinterpret_cast<const uint2*>(sm + nb1 * 256u + lane * 8u));
          nbp1 = (lane < 24u) ? __ldg(bp + nb1 * 24u + lane) : 0u;
          neo1 = __ldg(esc_off + nb1);
        }
      }
      float w0[8];
      nc_lbf11_decode8_from(sm0, bp0, esc + eo0, lane, lane_mask, e_base, w0);
      acc0 = nc_lbf11_dot8_f(x0, x1, w0, acc0);
      if (h1) {
        float w1[8];
        nc_lbf11_decode8_from(sm1, bp1, esc + eo1, lane, lane_mask, e_base, w1);
        acc1 = nc_lbf11_dot8_f(x0, x1, w1, acc1);
      }
      sm0 = nsm0; bp0 = nbp0; eo0 = neo0;
      sm1 = nsm1; bp1 = nbp1; eo1 = neo1;
    }
    const float v0 = nc_warp_sum(acc0);
    const float v1 = h1 ? nc_warp_sum(acc1) : -INFINITY;
    if (lane == 0u) {
      const uint32_t id0 = (row_lut != nullptr) ? __ldg(row_lut + n0) : (row_off + n0);
      if (nc_lbf11_better(v0, id0, bv, bi)) { bv = v0; bi = id0; }
      if (h1) {
        const uint32_t id1 = (row_lut != nullptr) ? __ldg(row_lut + n1) : (row_off + n1);
        if (nc_lbf11_better(v1, id1, bv, bi)) { bv = v1; bi = id1; }
      }
    }
  }

  if (lane == 0u) { s_bv[sg] = bv; s_bi[sg] = bi; }
  __syncthreads();
  if (tid == 0u) {
    float rv = s_bv[0];
    uint32_t ri = s_bi[0];
    for (uint32_t w = 1u; w < 4u; ++w) {
      if (nc_lbf11_better(s_bv[w], s_bi[w], rv, ri)) { rv = s_bv[w]; ri = s_bi[w]; }
    }
    part[blockIdx.x] = { rv, ri };
  }
}

extern "C" __global__ void __launch_bounds__(256) nc_lbf11_lmhead_argmax_join(
    const ArgmaxPartOut* __restrict__ parts,
    uint32_t* __restrict__ out_tok,
    uint32_t n_parts) {
  __shared__ float s_v[8];
  __shared__ uint32_t s_i[8];
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  float bv = -INFINITY;
  uint32_t bi = 0xFFFFFFFFu;
  for (uint32_t i = tid; i < n_parts; i += 256u) {
    const ArgmaxPartOut p = parts[i];
    if (nc_lbf11_better(p.val, p.idx, bv, bi)) { bv = p.val; bi = p.idx; }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
    const uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
    if (nc_lbf11_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0u) { s_v[sg] = bv; s_i[sg] = bi; }
  __syncthreads();
  if (tid == 0u) {
    float rv = s_v[0];
    uint32_t ri = s_i[0];
    for (uint32_t w = 1u; w < 8u; ++w) {
      if (nc_lbf11_better(s_v[w], s_i[w], rv, ri)) { rv = s_v[w]; ri = s_i[w]; }
    }
    out_tok[0] = ri;
  }
}

struct DraftTop4Out {
  uint32_t ids[4];
  float probs[4];
};

__device__ __forceinline__ void nc_top4_insert(float (&tv)[4], uint32_t (&ti)[4], float v, uint32_t id) {
  if (!nc_lbf11_better(v, id, tv[3], ti[3])) return;
  int pos = 3;
  while (pos > 0 && nc_lbf11_better(v, id, tv[pos - 1], ti[pos - 1])) {
    tv[pos] = tv[pos - 1];
    ti[pos] = ti[pos - 1];
    --pos;
  }
  tv[pos] = v;
  ti[pos] = id;
}

// Exact top-4 softmax over ASCII_32K draft logits for `rows` parallel tree nodes (grid.x = rows).
extern "C" __global__ void __launch_bounds__(256) nc_draft_top4_softmax(
    const float* __restrict__ logits,
    const uint32_t* __restrict__ row_lut,
    DraftTop4Out* __restrict__ out,
    uint32_t V,
    uint32_t stride) {
  __shared__ float s_tv[256][4];
  __shared__ uint32_t s_ti[256][4];
  __shared__ float s_sum[8];
  __shared__ float s_max;

  const uint32_t r = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const float* row = logits + static_cast<uint64_t>(r) * stride;

  float tv[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
  uint32_t ti[4] = { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu };
  for (uint32_t i = tid; i < V; i += 256u) {
    const float v = __ldg(row + i);
    const uint32_t id = (row_lut != nullptr) ? __ldg(row_lut + i) : i;
    nc_top4_insert(tv, ti, v, id);
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) { s_tv[tid][k] = tv[k]; s_ti[tid][k] = ti[k]; }
  __syncthreads();

  for (uint32_t step = 128u; step > 0u; step >>= 1) {
    if (tid < step) {
#pragma unroll
      for (int k = 0; k < 4; ++k) nc_top4_insert(tv, ti, s_tv[tid + step][k], s_ti[tid + step][k]);
#pragma unroll
      for (int k = 0; k < 4; ++k) { s_tv[tid][k] = tv[k]; s_ti[tid][k] = ti[k]; }
    }
    __syncthreads();
  }
  if (tid == 0u) s_max = s_tv[0][0];
  __syncthreads();

  const float mv = s_max;
  float sum = 0.0f;
  for (uint32_t i = tid; i < V; i += 256u) {
    sum += expf(__ldg(row + i) - mv);
  }
  sum = nc_warp_sum(sum);
  if (lane == 0u) s_sum[sg] = sum;
  __syncthreads();

  if (tid == 0u) {
    float z = 0.0f;
    for (uint32_t w = 0u; w < 8u; ++w) z += s_sum[w];
    const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
    DraftTop4Out res;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      res.ids[k] = s_ti[0][k];
      res.probs[k] = expf(s_tv[0][k] - mv) * inv_z;
    }
    out[r] = res;
  }
}

// Single-graph GPU Tree-MTP bridge: extracts up to 4 draft tokens into out_ids and prepares up to 2 next-depth
// (mtp_sync_ids, mtp_h_in) rows directly on GPU with zero host syncs! Grid: (1), Block: (256).
// emit_spec packed 4x uint8: byte i = (top4_row << 2) | k.
// next_spec packed 2x uint16: lo16/hi16 = (h_src_row << 8) | (top4_row << 2) | k.
extern "C" __global__ void __launch_bounds__(256) nc_mtp_tree_step(
    const DraftTop4Out* __restrict__ top4,
    const __nv_bfloat16* __restrict__ h_src,
    __nv_bfloat16* __restrict__ h_dst,
    uint32_t* __restrict__ next_ids,
    uint32_t* __restrict__ out_ids,
    uint32_t H,
    uint32_t n_emit,
    uint32_t emit_spec,
    uint32_t n_next,
    uint32_t next_spec) {
  const uint32_t tid = threadIdx.x;
  if (tid < n_emit) {
    const uint32_t s = (emit_spec >> (tid * 8u)) & 0xFFu;
    out_ids[tid] = top4[s >> 2u].ids[s & 3u];
  }
  if (tid < n_next) {
    const uint32_t s = (next_spec >> (tid * 16u)) & 0xFFFFu;
    next_ids[tid] = top4[(s & 0xFFu) >> 2u].ids[s & 3u];
  }
  const uint32_t H8 = H >> 3u;
  for (uint32_t j = 0u; j < n_next; ++j) {
    const uint32_t s = (next_spec >> (j * 16u)) & 0xFFFFu;
    const uint32_t sr = s >> 8u;
    const uint4* src = reinterpret_cast<const uint4*>(h_src + static_cast<uint64_t>(sr) * H);
    uint4* dst = reinterpret_cast<uint4*>(h_dst + static_cast<uint64_t>(j) * H);
    for (uint32_t i = tid; i < H8; i += 256u) dst[i] = __ldg(src + i);
  }
}
