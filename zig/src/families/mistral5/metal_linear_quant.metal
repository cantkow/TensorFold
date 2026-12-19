// --- On-the-fly group-64 symmetric int8 (Q8) quantization & coalesced uint4 decode GEMV ---

struct Q8QuantArgs {
  uint N, K;
};

// Quantize BF16 W[N, K] (K % 64 == 0) into int8 Wq[N, K] + FP16 S[N, K/64]. Grid: (K/64, N, 1), TG: (32,1,1).
[[kernel, max_total_threads_per_threadgroup(32)]] void m5_q8_quant(
    device const bfloat2* W [[buffer(0)]],
    device char4* Wq [[buffer(1)]],
    device half* S [[buffer(2)]],
    constant Q8QuantArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint g = tg.x, row = tg.y, groups = a.K >> 6u;
  if (g >= groups || row >= a.N) return;
  const float2 w = float2(W[(uint64_t(row) * groups + g) * 32u + lane]);
  const float am = simd_max(max(fabs(w.x), fabs(w.y)));
  const float sc = am > 0.0f ? (am / 127.0f) : 0.0f;
  const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
  const int q0 = int(clamp(rint(w.x * inv), -127.0f, 127.0f));
  const int q1 = int(clamp(rint(w.y * inv), -127.0f, 127.0f));
  const int q2 = simd_shuffle_down(q0, 1u);
  const int q3 = simd_shuffle_down(q1, 1u);
  if ((lane & 1u) == 0u) {
    Wq[uint64_t(row) * (a.K >> 2u) + uint64_t(g) * 16u + (lane >> 1u)] = char4(char(q0), char(q1), char(q2), char(q3));
  }
  if (lane == 0u) S[uint64_t(row) * groups + g] = half(sc);
}

// Single-row Q8 GEMV (K % 64 == 0): 4 SGs x COLS rows/SG, 32 lanes/row, 16 int8 (uint4)/lane, 1 half scale/4 lanes.
template <typename OutT, int COLS>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_q8_mv1_impl(
    device const uint4* X [[buffer(0)]],
    device const uint4* Wq [[buffer(1)]],
    device const half* S [[buffer(2)]],
    device OutT* Y [[buffer(3)]],
    constant LinearArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n0 = (tg * 4u + sg) * uint(COLS);
  if (n0 >= a.N) return;
  const uint k16 = a.K >> 4u;
  const uint kg = a.K >> 6u;
  device const uint4* wp[COLS];
  device const half* sp[COLS];
  bool ok[COLS];
  float acc[COLS];
  #pragma clang loop unroll(full)
  for (int c = 0; c < COLS; ++c) {
    ok[c] = (n0 + uint(c)) < a.N;
    const uint ni = ok[c] ? (n0 + uint(c)) : 0u;
    wp[c] = Wq + uint64_t(ni) * k16 + lane;
    sp[c] = S + uint64_t(ni) * kg + (lane >> 2u);
    acc[c] = 0.0f;
  }
  uint b = 0u;
  for (; b + 32u <= k16; b += 32u) {
    const uint xb = (b + lane) << 1u;
    const uint4 xa = X[xb], xbb = X[xb + 1u];
    const float4 x0 = float4(as_type<bfloat4>(xa.xy));
    const float4 x1 = float4(as_type<bfloat4>(xa.zw));
    const float4 x2 = float4(as_type<bfloat4>(xbb.xy));
    const float4 x3 = float4(as_type<bfloat4>(xbb.zw));
    const uint si = b >> 2u;
    #pragma clang loop unroll(full)
    for (int c = 0; c < COLS; ++c) {
      if (ok[c]) {
        const uint4 wq = wp[c][b];
        const float sc = float(sp[c][si]);
        const float d = dot(float4(as_type<char4>(wq.x)), x0) +
                        dot(float4(as_type<char4>(wq.y)), x1) +
                        dot(float4(as_type<char4>(wq.z)), x2) +
                        dot(float4(as_type<char4>(wq.w)), x3);
        acc[c] = fma(d, sc, acc[c]);
      }
    }
  }
  if (b + lane < k16) {
    const uint xb = (b + lane) << 1u;
    const uint4 xa = X[xb], xbb = X[xb + 1u];
    const float4 x0 = float4(as_type<bfloat4>(xa.xy));
    const float4 x1 = float4(as_type<bfloat4>(xa.zw));
    const float4 x2 = float4(as_type<bfloat4>(xbb.xy));
    const float4 x3 = float4(as_type<bfloat4>(xbb.zw));
    const uint si = b >> 2u;
    #pragma clang loop unroll(full)
    for (int c = 0; c < COLS; ++c) {
      if (ok[c]) {
        const uint4 wq = wp[c][b];
        const float sc = float(sp[c][si]);
        const float d = dot(float4(as_type<char4>(wq.x)), x0) +
                        dot(float4(as_type<char4>(wq.y)), x1) +
                        dot(float4(as_type<char4>(wq.z)), x2) +
                        dot(float4(as_type<char4>(wq.w)), x3);
        acc[c] = fma(d, sc, acc[c]);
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

template [[host_name("m5_q8_mv_bf16_c1")]] kernel void m5_q8_mv1_impl<bfloat, 1>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q8_mv_bf16_c2")]] kernel void m5_q8_mv1_impl<bfloat, 2>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q8_mv_bf16_c4")]] kernel void m5_q8_mv1_impl<bfloat, 4>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q8_mv_f32_c1")]] kernel void m5_q8_mv1_impl<float, 1>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q8_mv_f32_c2")]] kernel void m5_q8_mv1_impl<float, 2>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q8_mv_f32_c4")]] kernel void m5_q8_mv1_impl<float, 4>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint, uint, uint);

// Quantize BF16 W[N, K] (K % 32 == 0) into biased 4-bit Wq[N, K/8] uint + half S[N, K/32] (symmetric [-7..7] + 8)..
[[kernel, max_total_threads_per_threadgroup(32)]] void m5_q4_quant(
    device const bfloat* W [[buffer(0)]],
    device uint* Wq [[buffer(1)]],
    device half* S [[buffer(2)]],
    constant Q8QuantArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint g = tg.x, row = tg.y, groups = a.K >> 5u;
  if (g >= groups || row >= a.N) return;
  const float w = float(W[(uint64_t(row) * groups + g) * 32u + lane]);
  const float am = simd_max(fabs(w));
  const float sc = am > 0.0f ? (am / 7.0f) : 0.0f;
  const float inv = am > 0.0f ? (7.0f / am) : 0.0f;
  const uint q0 = uint(int(clamp(rint(w * inv), -7.0f, 7.0f)) + 8);
  const uint q1 = simd_shuffle_down(q0, 1u);
  const uint b0 = q0 | (q1 << 4u);
  const uint b1 = simd_shuffle_down(b0, 2u);
  const uint h0 = b0 | (b1 << 8u);
  const uint h1 = simd_shuffle_down(h0, 4u);
  if ((lane & 7u) == 0u) {
    Wq[(uint64_t(row) * groups + g) * 4u + (lane >> 3u)] = h0 | (h1 << 16u);
  }
  if (lane == 0u) S[uint64_t(row) * groups + g] = half(sc);
}

inline void m5_s4_unpack8(uint w, thread float4& lo, thread float4& hi) {
  const half2 bias = half2(1032.0h);
  const half2 h0 = as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - bias;
  const half2 h1 = as_type<half2>(((w >> 4u) & 0x000F000Fu) | 0x64006400u) - bias;
  const half2 h2 = as_type<half2>(((w >> 8u) & 0x000F000Fu) | 0x64006400u) - bias;
  const half2 h3 = as_type<half2>(((w >> 12u) & 0x000F000Fu) | 0x64006400u) - bias;
  lo = float4(h0.x, h1.x, h2.x, h3.x);
  hi = float4(h0.y, h1.y, h2.y, h3.y);
}

inline float m5_q4_dot32_w(float4 w0, float4 w1, float4 w2, float4 w3,
                           float4 w4, float4 w5, float4 w6, float4 w7,
                           device const uint4* xp) {
  const uint4 q0 = xp[0];
  float d = dot(w0, float4(as_type<bfloat4>(q0.xy))) + dot(w1, float4(as_type<bfloat4>(q0.zw)));
  const uint4 q1 = xp[1];
  d = (d + dot(w2, float4(as_type<bfloat4>(q1.xy)))) + dot(w3, float4(as_type<bfloat4>(q1.zw)));
  const uint4 q2 = xp[2];
  d = (d + dot(w4, float4(as_type<bfloat4>(q2.xy)))) + dot(w5, float4(as_type<bfloat4>(q2.zw)));
  const uint4 q3 = xp[3];
  d = (d + dot(w6, float4(as_type<bfloat4>(q3.xy)))) + dot(w7, float4(as_type<bfloat4>(q3.zw)));
  return d;
}

inline float m5_q4_dot32_s4(uint4 wq, device const uint4* xp) {
  float4 w0, w1, w2, w3, w4, w5, w6, w7;
  m5_s4_unpack8(wq.x, w0, w1);
  m5_s4_unpack8(wq.y, w2, w3);
  m5_s4_unpack8(wq.z, w4, w5);
  m5_s4_unpack8(wq.w, w6, w7);
  return m5_q4_dot32_w(w0, w1, w2, w3, w4, w5, w6, w7, xp);
}

// Single-row Q4 GEMV (K % 32 == 0): 4 SGs x COLS rows/SG, 32 lanes/row, 32 nibbles (uint4) + 1 half scale per lane.
template <typename OutT, int COLS>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_q4_mv1_impl(
    device const uint4* X [[buffer(0)]],
    device const uint4* Wq [[buffer(1)]],
    device const half* S [[buffer(2)]],
    device OutT* Y [[buffer(3)]],
    constant LinearArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n0 = (tg * 4u + sg) * uint(COLS);
  if (n0 >= a.N) return;
  const uint k32 = a.K >> 5u;
  device const uint4* wp[COLS];
  device const half* sp[COLS];
  bool ok[COLS];
  float acc[COLS];
  #pragma clang loop unroll(full)
  for (int c = 0; c < COLS; ++c) {
    ok[c] = (n0 + uint(c)) < a.N;
    const uint ni = ok[c] ? (n0 + uint(c)) : 0u;
    wp[c] = Wq + uint64_t(ni) * k32;
    sp[c] = S + uint64_t(ni) * k32;
    acc[c] = 0.0f;
  }
  for (uint b = lane; b < k32; b += 32u) {
    const uint xb = b << 2u;
    if (COLS == 1) {
      acc[0] = fma(m5_q4_dot32_s4(wp[0][b], X + xb), float(sp[0][b]), acc[0]);
    } else {
      const uint4 q0 = X[xb + 0u], q1 = X[xb + 1u], q2 = X[xb + 2u], q3 = X[xb + 3u];
      const float4 x0 = float4(as_type<bfloat4>(q0.xy)), x1 = float4(as_type<bfloat4>(q0.zw));
      const float4 x2 = float4(as_type<bfloat4>(q1.xy)), x3 = float4(as_type<bfloat4>(q1.zw));
      const float4 x4 = float4(as_type<bfloat4>(q2.xy)), x5 = float4(as_type<bfloat4>(q2.zw));
      const float4 x6 = float4(as_type<bfloat4>(q3.xy)), x7 = float4(as_type<bfloat4>(q3.zw));
      #pragma clang loop unroll(full)
      for (int c = 0; c < COLS; ++c) {
        if (ok[c]) {
          const uint4 wq = wp[c][b];
          const float sc = float(sp[c][b]);
          float4 w0, w1, w2, w3, w4, w5, w6, w7;
          m5_s4_unpack8(wq.x, w0, w1);
          m5_s4_unpack8(wq.y, w2, w3);
          m5_s4_unpack8(wq.z, w4, w5);
          m5_s4_unpack8(wq.w, w6, w7);
          const float d = ((((((dot(w0, x0) + dot(w1, x1)) + dot(w2, x2)) + dot(w3, x3)) +
                              dot(w4, x4)) + dot(w5, x5)) + dot(w6, x6)) + dot(w7, x7);
          acc[c] = fma(d, sc, acc[c]);
        }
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

template [[host_name("m5_q4_mv_bf16_c1")]] kernel void m5_q4_mv1_impl<bfloat, 1>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q4_mv_bf16_c2")]] kernel void m5_q4_mv1_impl<bfloat, 2>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q4_mv_bf16_c4")]] kernel void m5_q4_mv1_impl<bfloat, 4>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q4_mv_f32_c1")]] kernel void m5_q4_mv1_impl<float, 1>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q4_mv_f32_c2")]] kernel void m5_q4_mv1_impl<float, 2>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q4_mv_f32_c4")]] kernel void m5_q4_mv1_impl<float, 4>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint, uint, uint);

// Multi-row Q4 GEMV (M = 1..max_verify_rows, 1 row/SG, low-register streaming X): bit-identical to m5_q4_mv1_impl.
template <typename OutT, int RB>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_q4_mv_mr_impl(
    device const uint4* X [[buffer(0)]],
    device const uint4* Wq [[buffer(1)]],
    device const half* S [[buffer(2)]],
    device OutT* Y [[buffer(3)]],
    constant LinearArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint ni = tg.x * 4u + sg;
  const uint r0 = tg.y * uint(RB);
  if (ni >= a.N || r0 >= a.M) return;
  const uint k32 = a.K >> 5u;
  const uint k8 = a.K >> 3u;
  device const uint4* wp = Wq + uint64_t(ni) * k32;
  device const half* sp = S + uint64_t(ni) * k32;
  float acc[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
  for (uint b = lane; b < k32; b += 32u) {
    const uint4 wq = wp[b];
    const float sc = float(sp[b]);
    float4 w0, w1, w2, w3, w4, w5, w6, w7;
    m5_s4_unpack8(wq.x, w0, w1);
    m5_s4_unpack8(wq.y, w2, w3);
    m5_s4_unpack8(wq.z, w4, w5);
    m5_s4_unpack8(wq.w, w6, w7);
    const uint xb = b << 2u;
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      if ((r0 + uint(r)) < a.M) {
        acc[r] = fma(m5_q4_dot32_w(w0, w1, w2, w3, w4, w5, w6, w7, X + uint64_t(r0 + uint(r)) * k8 + xb), sc, acc[r]);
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
      const uint64_t yi = uint64_t(r0 + uint(r)) * a.y_stride + ni;
      Y[yi] = do_add ? OutT(float(Y[yi]) + v) : OutT(v);
    }
  }
}

template [[host_name("m5_q4_mv_bf16_r2")]] kernel void m5_q4_mv_mr_impl<bfloat, 2>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_q4_mv_f32_r2")]] kernel void m5_q4_mv_mr_impl<float, 2>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_q4_mv_bf16_r3")]] kernel void m5_q4_mv_mr_impl<bfloat, 3>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_q4_mv_f32_r3")]] kernel void m5_q4_mv_mr_impl<float, 3>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_q4_mv_bf16_r4")]] kernel void m5_q4_mv_mr_impl<bfloat, 4>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_q4_mv_f32_r4")]] kernel void m5_q4_mv_mr_impl<float, 4>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_q4_mv_bf16_r8")]] kernel void m5_q4_mv_mr_impl<bfloat, 8>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_q4_mv_f32_r8")]] kernel void m5_q4_mv_mr_impl<float, 8>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint2, uint, uint);

// Multi-row Q8 GEMV (K % 64 == 0, M = 1..max_verify_rows, 1 row/SG): bit-for-bit identical to m5_q8_mv1_impl.
template <typename OutT, int RB>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_q8_mv_mr_impl(
    device const uint4* X [[buffer(0)]],
    device const uint4* Wq [[buffer(1)]],
    device const half* S [[buffer(2)]],
    device OutT* Y [[buffer(3)]],
    constant LinearArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint ni = tg.x * 4u + sg;
  const uint r0 = tg.y * uint(RB);
  if (ni >= a.N || r0 >= a.M) return;
  const uint k16 = a.K >> 4u;
  const uint k8 = a.K >> 3u;
  const uint kg = a.K >> 6u;
  device const uint4* wp = Wq + uint64_t(ni) * k16 + lane;
  device const half* sp = S + uint64_t(ni) * kg + (lane >> 2u);
  float acc[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
  uint b = 0u;
  for (; b + 32u <= k16; b += 32u) {
    const uint4 wq = wp[b];
    const float sc = float(sp[b >> 2u]);
    const float4 w0 = float4(as_type<char4>(wq.x));
    const float4 w1 = float4(as_type<char4>(wq.y));
    const float4 w2 = float4(as_type<char4>(wq.z));
    const float4 w3 = float4(as_type<char4>(wq.w));
    const uint xb = (b + lane) << 1u;
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      if ((r0 + uint(r)) < a.M) {
        device const uint4* xr = X + uint64_t(r0 + uint(r)) * k8;
        const uint4 xa = xr[xb], xbb = xr[xb + 1u];
        const float d = dot(w0, float4(as_type<bfloat4>(xa.xy))) +
                        dot(w1, float4(as_type<bfloat4>(xa.zw))) +
                        dot(w2, float4(as_type<bfloat4>(xbb.xy))) +
                        dot(w3, float4(as_type<bfloat4>(xbb.zw)));
        acc[r] = fma(d, sc, acc[r]);
      }
    }
  }
  if (b + lane < k16) {
    const uint4 wq = wp[b];
    const float sc = float(sp[b >> 2u]);
    const float4 w0 = float4(as_type<char4>(wq.x));
    const float4 w1 = float4(as_type<char4>(wq.y));
    const float4 w2 = float4(as_type<char4>(wq.z));
    const float4 w3 = float4(as_type<char4>(wq.w));
    const uint xb = (b + lane) << 1u;
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      if ((r0 + uint(r)) < a.M) {
        device const uint4* xr = X + uint64_t(r0 + uint(r)) * k8;
        const uint4 xa = xr[xb], xbb = xr[xb + 1u];
        const float d = dot(w0, float4(as_type<bfloat4>(xa.xy))) +
                        dot(w1, float4(as_type<bfloat4>(xa.zw))) +
                        dot(w2, float4(as_type<bfloat4>(xbb.xy))) +
                        dot(w3, float4(as_type<bfloat4>(xbb.zw)));
        acc[r] = fma(d, sc, acc[r]);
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
      const uint64_t yi = uint64_t(r0 + uint(r)) * a.y_stride + ni;
      Y[yi] = do_add ? OutT(float(Y[yi]) + v) : OutT(v);
    }
  }
}

template [[host_name("m5_q8_mv_bf16_r2")]] kernel void m5_q8_mv_mr_impl<bfloat, 2>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_q8_mv_f32_r2")]] kernel void m5_q8_mv_mr_impl<float, 2>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_q8_mv_bf16_r3")]] kernel void m5_q8_mv_mr_impl<bfloat, 3>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_q8_mv_f32_r3")]] kernel void m5_q8_mv_mr_impl<float, 3>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_q8_mv_bf16_r4")]] kernel void m5_q8_mv_mr_impl<bfloat, 4>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_q8_mv_f32_r4")]] kernel void m5_q8_mv_mr_impl<float, 4>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_q8_mv_bf16_r8")]] kernel void m5_q8_mv_mr_impl<bfloat, 8>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_q8_mv_f32_r8")]] kernel void m5_q8_mv_mr_impl<float, 8>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint2, uint, uint);

