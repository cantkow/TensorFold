// --- On-the-fly group-32 affine 4-bit (Q4a) quantization & coalesced uint4 decode GEMV ---

inline void m5_u4_unpack8(uint w, thread float4& lo, thread float4& hi) {
  const half2 bias = half2(1024.0h);
  const half2 h0 = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - bias;
  const half2 h1 = as_type<half2>(((w >> 4u) & 0x000F000Fu) | 0x64006400u) - bias;
  const half2 h2 = as_type<half2>(((w >> 8u) & 0x000F000Fu) | 0x64006400u) - bias;
  const half2 h3 = as_type<half2>(((w >> 12u) & 0x000F000Fu) | 0x64006400u) - bias;
  lo = float4(h0.x, h1.x, h2.x, h3.x);
  hi = float4(h0.y, h1.y, h2.y, h3.y);
}

// Quantize BF16 W[N, K] (K % 32 == 0) into affine u4 Wq[N, K/8] uint + half2 S[N, K/32] (scale, min).
[[kernel, max_total_threads_per_threadgroup(32)]] void m5_q4a_quant(
    device const bfloat* W [[buffer(0)]],
    device uint* Wq [[buffer(1)]],
    device half2* S [[buffer(2)]],
    constant Q8QuantArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint g = tg.x, row = tg.y, groups = a.K >> 5u;
  if (g >= groups || row >= a.N) return;
  const float w = float(W[(uint64_t(row) * groups + g) * 32u + lane]);
  const float mn = simd_min(w);
  const float mx = simd_max(w);
  const float span = mx - mn;
  const float sc = span > 0.0f ? (span / 15.0f) : 0.0f;
  const float inv = span > 0.0f ? (15.0f / span) : 0.0f;
  const uint q0 = uint(int(clamp(rint((w - mn) * inv), 0.0f, 15.0f)));
  const uint q1 = simd_shuffle_down(q0, 1u);
  const uint b0 = q0 | (q1 << 4u);
  const uint b1 = simd_shuffle_down(b0, 2u);
  const uint h0 = b0 | (b1 << 8u);
  const uint h1 = simd_shuffle_down(h0, 4u);
  if ((lane & 7u) == 0u) {
    Wq[(uint64_t(row) * groups + g) * 4u + (lane >> 3u)] = h0 | (h1 << 16u);
  }
  if (lane == 0u) S[uint64_t(row) * groups + g] = half2(half(sc), half(mn));
}

// Single-row affine Q4 GEMV (K % 32 == 0): 4 SGs x COLS rows/SG, 32 lanes/row, 32 nibbles + half2(scale, min).
template <typename OutT, int COLS>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_q4a_mv1_impl(
    device const uint4* X [[buffer(0)]],
    device const uint4* Wq [[buffer(1)]],
    device const half2* S [[buffer(2)]],
    device OutT* Y [[buffer(3)]],
    constant LinearArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n0 = (tg * 4u + sg) * uint(COLS);
  if (n0 >= a.N) return;
  const uint k32 = a.K >> 5u;
  device const uint4* wp[COLS];
  device const half2* sp[COLS];
  bool ok[COLS];
  float acc[COLS];
  #pragma clang loop unroll(full)
  for (int c = 0; c < COLS; ++c) {
    ok[c] = (n0 + uint(c)) < a.N;
    const uint ni = ok[c] ? (n0 + uint(c)) : 0u;
    wp[c] = Wq + uint64_t(ni) * k32 + lane;
    sp[c] = S + uint64_t(ni) * k32 + lane;
    acc[c] = 0.0f;
  }
  uint b = 0u;
  for (; b + 32u <= k32; b += 32u) {
    const uint xb = (b + lane) << 2u;
    const uint4 q0 = X[xb + 0u], q1 = X[xb + 1u], q2 = X[xb + 2u], q3 = X[xb + 3u];
    const float4 x0 = float4(as_type<bfloat4>(q0.xy)), x1 = float4(as_type<bfloat4>(q0.zw));
    const float4 x2 = float4(as_type<bfloat4>(q1.xy)), x3 = float4(as_type<bfloat4>(q1.zw));
    const float4 x4 = float4(as_type<bfloat4>(q2.xy)), x5 = float4(as_type<bfloat4>(q2.zw));
    const float4 x6 = float4(as_type<bfloat4>(q3.xy)), x7 = float4(as_type<bfloat4>(q3.zw));
    const float4 xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
    const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
    #pragma clang loop unroll(full)
    for (int c = 0; c < COLS; ++c) {
      if (ok[c]) {
        const uint4 wq = wp[c][b];
        const float2 sb = float2(sp[c][b]);
        float4 w0, w1, w2, w3, w4, w5, w6, w7;
        m5_u4_unpack8(wq.x, w0, w1);
        m5_u4_unpack8(wq.y, w2, w3);
        m5_u4_unpack8(wq.z, w4, w5);
        m5_u4_unpack8(wq.w, w6, w7);
        const float d = ((dot(w0, x0) + dot(w1, x1)) + (dot(w2, x2) + dot(w3, x3))) +
                        ((dot(w4, x4) + dot(w5, x5)) + (dot(w6, x6) + dot(w7, x7)));
        acc[c] = fma(d, sb.x, fma(xsum, sb.y, acc[c]));
      }
    }
  }
  if (b + lane < k32) {
    const uint xb = (b + lane) << 2u;
    const uint4 q0 = X[xb + 0u], q1 = X[xb + 1u], q2 = X[xb + 2u], q3 = X[xb + 3u];
    const float4 x0 = float4(as_type<bfloat4>(q0.xy)), x1 = float4(as_type<bfloat4>(q0.zw));
    const float4 x2 = float4(as_type<bfloat4>(q1.xy)), x3 = float4(as_type<bfloat4>(q1.zw));
    const float4 x4 = float4(as_type<bfloat4>(q2.xy)), x5 = float4(as_type<bfloat4>(q2.zw));
    const float4 x6 = float4(as_type<bfloat4>(q3.xy)), x7 = float4(as_type<bfloat4>(q3.zw));
    const float4 xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
    const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
    #pragma clang loop unroll(full)
    for (int c = 0; c < COLS; ++c) {
      if (ok[c]) {
        const uint4 wq = wp[c][b];
        const float2 sb = float2(sp[c][b]);
        float4 w0, w1, w2, w3, w4, w5, w6, w7;
        m5_u4_unpack8(wq.x, w0, w1);
        m5_u4_unpack8(wq.y, w2, w3);
        m5_u4_unpack8(wq.z, w4, w5);
        m5_u4_unpack8(wq.w, w6, w7);
        const float d = ((dot(w0, x0) + dot(w1, x1)) + (dot(w2, x2) + dot(w3, x3))) +
                        ((dot(w4, x4) + dot(w5, x5)) + (dot(w6, x6) + dot(w7, x7)));
        acc[c] = fma(d, sb.x, fma(xsum, sb.y, acc[c]));
      }
    }
  }
  const bool do_act = (a.flags & 1u) != 0u;
  const bool do_add = (a.flags & 2u) != 0u;
  #pragma clang loop unroll(full)
  for (int c = 0; c < COLS; ++c) {
    float v = simd_sum(acc[c]);
    if (lane == 0u && ok[c]) {
      if (do_act) v = m5_clamped_relu2(v, a.clamp_scale);
      const uint ni = n0 + uint(c);
      Y[ni] = do_add ? OutT(float(Y[ni]) + v) : OutT(v);
    }
  }
}

template [[host_name("m5_q4a_mv_bf16_c1")]] kernel void m5_q4a_mv1_impl<bfloat, 1>(
    device const uint4*, device const uint4*, device const half2*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q4a_mv_bf16_c2")]] kernel void m5_q4a_mv1_impl<bfloat, 2>(
    device const uint4*, device const uint4*, device const half2*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q4a_mv_f32_c1")]] kernel void m5_q4a_mv1_impl<float, 1>(
    device const uint4*, device const uint4*, device const half2*, device float*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q4a_mv_f32_c2")]] kernel void m5_q4a_mv1_impl<float, 2>(
    device const uint4*, device const uint4*, device const half2*, device float*, constant LinearArgs&, uint, uint, uint);

// Multi-row affine Q4 GEMV (K % 32 == 0, M = 1..max_verify_rows): shares Wq/S load across RB rows, bit-identical to c1.
template <typename OutT, int RB>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_q4a_mv_mr_impl(
    device const uint4* X [[buffer(0)]],
    device const uint4* Wq [[buffer(1)]],
    device const half2* S [[buffer(2)]],
    device OutT* Y [[buffer(3)]],
    constant LinearArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 4u + sg;
  const uint r0 = tg.y * uint(RB);
  if (n >= a.N || r0 >= a.M) return;
  const uint k32 = a.K >> 5u;
  const uint k8 = a.K >> 3u;
  device const uint4* wp = Wq + uint64_t(n) * k32 + lane;
  device const half2* sp = S + uint64_t(n) * k32 + lane;
  float acc[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
  uint b = 0u;
  for (; b + 32u <= k32; b += 32u) {
    const uint4 wq = wp[b];
    const float2 sb = float2(sp[b]);
    float4 w0, w1, w2, w3, w4, w5, w6, w7;
    m5_u4_unpack8(wq.x, w0, w1);
    m5_u4_unpack8(wq.y, w2, w3);
    m5_u4_unpack8(wq.z, w4, w5);
    m5_u4_unpack8(wq.w, w6, w7);
    const uint xb = (b + lane) << 2u;
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      if ((r0 + uint(r)) < a.M) {
        device const uint4* xr = X + uint64_t(r0 + uint(r)) * k8;
        const uint4 q0 = xr[xb + 0u];
        const float4 x0 = float4(as_type<bfloat4>(q0.xy)), x1 = float4(as_type<bfloat4>(q0.zw));
        const float4 xs01 = x0 + x1;
        const float d0 = dot(w0, x0) + dot(w1, x1);
        const uint4 q1 = xr[xb + 1u];
        const float4 x2 = float4(as_type<bfloat4>(q1.xy)), x3 = float4(as_type<bfloat4>(q1.zw));
        const float4 xs23 = x2 + x3;
        const float d1 = dot(w2, x2) + dot(w3, x3);
        const uint4 q2 = xr[xb + 2u];
        const float4 x4 = float4(as_type<bfloat4>(q2.xy)), x5 = float4(as_type<bfloat4>(q2.zw));
        const float4 xs45 = x4 + x5;
        const float d2 = dot(w4, x4) + dot(w5, x5);
        const uint4 q3 = xr[xb + 3u];
        const float4 x6 = float4(as_type<bfloat4>(q3.xy)), x7 = float4(as_type<bfloat4>(q3.zw));
        const float4 xs67 = x6 + x7;
        const float d3 = dot(w6, x6) + dot(w7, x7);
        const float4 xs = xs01 + xs23 + xs45 + xs67;
        const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
        const float d = (d0 + d1) + (d2 + d3);
        acc[r] = fma(d, sb.x, fma(xsum, sb.y, acc[r]));
      }
    }
  }
  if (b + lane < k32) {
    const uint4 wq = wp[b];
    const float2 sb = float2(sp[b]);
    float4 w0, w1, w2, w3, w4, w5, w6, w7;
    m5_u4_unpack8(wq.x, w0, w1);
    m5_u4_unpack8(wq.y, w2, w3);
    m5_u4_unpack8(wq.z, w4, w5);
    m5_u4_unpack8(wq.w, w6, w7);
    const uint xb = (b + lane) << 2u;
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      if ((r0 + uint(r)) < a.M) {
        device const uint4* xr = X + uint64_t(r0 + uint(r)) * k8;
        const uint4 q0 = xr[xb + 0u];
        const float4 x0 = float4(as_type<bfloat4>(q0.xy)), x1 = float4(as_type<bfloat4>(q0.zw));
        const float4 xs01 = x0 + x1;
        const float d0 = dot(w0, x0) + dot(w1, x1);
        const uint4 q1 = xr[xb + 1u];
        const float4 x2 = float4(as_type<bfloat4>(q1.xy)), x3 = float4(as_type<bfloat4>(q1.zw));
        const float4 xs23 = x2 + x3;
        const float d1 = dot(w2, x2) + dot(w3, x3);
        const uint4 q2 = xr[xb + 2u];
        const float4 x4 = float4(as_type<bfloat4>(q2.xy)), x5 = float4(as_type<bfloat4>(q2.zw));
        const float4 xs45 = x4 + x5;
        const float d2 = dot(w4, x4) + dot(w5, x5);
        const uint4 q3 = xr[xb + 3u];
        const float4 x6 = float4(as_type<bfloat4>(q3.xy)), x7 = float4(as_type<bfloat4>(q3.zw));
        const float4 xs67 = x6 + x7;
        const float d3 = dot(w6, x6) + dot(w7, x7);
        const float4 xs = xs01 + xs23 + xs45 + xs67;
        const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
        const float d = (d0 + d1) + (d2 + d3);
        acc[r] = fma(d, sb.x, fma(xsum, sb.y, acc[r]));
      }
    }
  }
  const bool do_act = (a.flags & 1u) != 0u;
  const bool do_add = (a.flags & 2u) != 0u;
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) {
    float v = simd_sum(acc[r]);
    if (lane == 0u && (r0 + uint(r)) < a.M) {
      if (do_act) v = m5_clamped_relu2(v, a.clamp_scale);
      const uint64_t yi = uint64_t(r0 + uint(r)) * a.y_stride + n;
      Y[yi] = do_add ? OutT(float(Y[yi]) + v) : OutT(v);
    }
  }
}

template [[host_name("m5_q4a_mv_bf16_r2")]] kernel void m5_q4a_mv_mr_impl<bfloat, 2>(
    device const uint4*, device const uint4*, device const half2*, device bfloat*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_q4a_mv_f32_r2")]] kernel void m5_q4a_mv_mr_impl<float, 2>(
    device const uint4*, device const uint4*, device const half2*, device float*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_q4a_mv_bf16_r3")]] kernel void m5_q4a_mv_mr_impl<bfloat, 3>(
    device const uint4*, device const uint4*, device const half2*, device bfloat*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_q4a_mv_f32_r3")]] kernel void m5_q4a_mv_mr_impl<float, 3>(
    device const uint4*, device const uint4*, device const half2*, device float*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_q4a_mv_bf16_r4")]] kernel void m5_q4a_mv_mr_impl<bfloat, 4>(
    device const uint4*, device const uint4*, device const half2*, device bfloat*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_q4a_mv_f32_r4")]] kernel void m5_q4a_mv_mr_impl<float, 4>(
    device const uint4*, device const uint4*, device const half2*, device float*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_q4a_mv_bf16_r8")]] kernel void m5_q4a_mv_mr_impl<bfloat, 8>(
    device const uint4*, device const uint4*, device const half2*, device bfloat*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_q4a_mv_f32_r8")]] kernel void m5_q4a_mv_mr_impl<float, 8>(
    device const uint4*, device const uint4*, device const half2*, device float*, constant LinearArgs&, uint2, uint, uint);
