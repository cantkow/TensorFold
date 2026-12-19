// --- Dense BF16 linear (row-major 16-byte aligned W[N, K] and X[M, x_stride]) ---

struct LinearArgs {
  uint M, N, K, x_stride, y_stride, flags;
  float clamp_scale;
};

// flags: bit 0 = relu2_clamp, bit 1 = add_to_y

// Small-N decode GEMV (M = 1..max_verify_rows, N <= 1024): 8 SGs (256 threads) collaborate across K on 1 output row.
template <typename OutT, int RB>
[[kernel, max_total_threads_per_threadgroup(256)]] void m5_bf16_mv_sk_impl(
    device const uint4* X [[buffer(0)]],
    device const uint4* W [[buffer(1)]],
    device OutT* Y [[buffer(2)]],
    constant LinearArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x;
  const uint r0 = tg.y * uint(RB);
  if (n >= a.N || r0 >= a.M) return;
  const uint k8 = a.K >> 3u;
  const uint xs8 = a.x_stride >> 3u;
  device const uint4* wr = W + uint64_t(n) * k8;
  float acc[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
  for (uint b = tid; b < k8; b += 256u) {
    const uint4 wq = wr[b];
    const float4 w0 = float4(as_type<bfloat4>(wq.xy));
    const float4 w1 = float4(as_type<bfloat4>(wq.zw));
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      if (RB == 1 || (r0 + uint(r)) < a.M) {
        const uint4 xq = X[uint64_t(r0 + uint(r)) * xs8 + b];
        acc[r] += dot(w0, float4(as_type<bfloat4>(xq.xy))) +
                  dot(w1, float4(as_type<bfloat4>(xq.zw)));
      }
    }
  }
  threadgroup float red[RB][8];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) {
    const float ss = simd_sum(acc[r]);
    if (lane == 0u) red[r][sg] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      if (RB == 1 || (r0 + uint(r)) < a.M) {
        float v = red[r][0] + red[r][1] + red[r][2] + red[r][3] + red[r][4] + red[r][5] + red[r][6] + red[r][7];
        if ((a.flags & 1u) != 0u) v = m5_clamped_relu2(v, a.clamp_scale);
        const uint64_t yi = uint64_t(r0 + uint(r)) * a.y_stride + n;
        Y[yi] = (a.flags & 2u) != 0u ? OutT(float(Y[yi]) + v) : OutT(v);
      }
    }
  }
}

template [[host_name("m5_bf16_mv_bf16_sk")]] kernel void m5_bf16_mv_sk_impl<bfloat, 1>(
    device const uint4*, device const uint4*, device bfloat*, constant LinearArgs&, uint2, uint, uint, uint);
template [[host_name("m5_bf16_mv_f32_sk")]] kernel void m5_bf16_mv_sk_impl<float, 1>(
    device const uint4*, device const uint4*, device float*, constant LinearArgs&, uint2, uint, uint, uint);
template [[host_name("m5_bf16_mv_bf16_sk_r4")]] kernel void m5_bf16_mv_sk_impl<bfloat, 4>(
    device const uint4*, device const uint4*, device bfloat*, constant LinearArgs&, uint2, uint, uint, uint);
template [[host_name("m5_bf16_mv_f32_sk_r4")]] kernel void m5_bf16_mv_sk_impl<float, 4>(
    device const uint4*, device const uint4*, device float*, constant LinearArgs&, uint2, uint, uint, uint);

// Coalesced decode GEMV (M==1): 4 SGs x COLS rows/SG, 32 lanes/row, 2x K-unrolled uint4 loads.
template <typename OutT, int COLS>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_bf16_mv1_impl(
    device const uint4* X [[buffer(0)]],
    device const uint4* W [[buffer(1)]],
    device OutT* Y [[buffer(2)]],
    constant LinearArgs& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n0 = (tg * 4u + sg) * uint(COLS);
  if (n0 >= a.N) return;
  const uint k8 = a.K >> 3u;
  device const uint4* wp[COLS];
  bool ok[COLS];
  float acc[COLS];
  #pragma clang loop unroll(full)
  for (int c = 0; c < COLS; ++c) {
    ok[c] = (n0 + uint(c)) < a.N;
    wp[c] = ok[c] ? (W + uint64_t(n0 + uint(c)) * k8) : W;
    acc[c] = 0.0f;
  }
  uint b = lane;
  for (; b + 32u < k8; b += 64u) {
    const uint4 xa = X[b], xb = X[b + 32u];
    const float4 xa0 = float4(as_type<bfloat4>(xa.xy)), xa1 = float4(as_type<bfloat4>(xa.zw));
    const float4 xb0 = float4(as_type<bfloat4>(xb.xy)), xb1 = float4(as_type<bfloat4>(xb.zw));
    #pragma clang loop unroll(full)
    for (int c = 0; c < COLS; ++c) {
      if (COLS == 1 || ok[c]) {
        const uint4 wa = wp[c][b], wb = wp[c][b + 32u];
        acc[c] += dot(float4(as_type<bfloat4>(wa.xy)), xa0) + dot(float4(as_type<bfloat4>(wa.zw)), xa1);
        acc[c] += dot(float4(as_type<bfloat4>(wb.xy)), xb0) + dot(float4(as_type<bfloat4>(wb.zw)), xb1);
      }
    }
  }
  for (; b < k8; b += 32u) {
    const uint4 xq = X[b];
    const float4 x0 = float4(as_type<bfloat4>(xq.xy)), x1 = float4(as_type<bfloat4>(xq.zw));
    #pragma clang loop unroll(full)
    for (int c = 0; c < COLS; ++c) {
      if (COLS == 1 || ok[c]) {
        const uint4 wq = wp[c][b];
        acc[c] += dot(float4(as_type<bfloat4>(wq.xy)), x0) + dot(float4(as_type<bfloat4>(wq.zw)), x1);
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

template [[host_name("m5_bf16_mv_bf16_c1")]] kernel void m5_bf16_mv1_impl<bfloat, 1>(
    device const uint4*, device const uint4*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_bf16_mv_bf16_c2")]] kernel void m5_bf16_mv1_impl<bfloat, 2>(
    device const uint4*, device const uint4*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_bf16_mv_bf16_c4")]] kernel void m5_bf16_mv1_impl<bfloat, 4>(
    device const uint4*, device const uint4*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_bf16_mv_f32_c1")]] kernel void m5_bf16_mv1_impl<float, 1>(
    device const uint4*, device const uint4*, device float*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_bf16_mv_f32_c2")]] kernel void m5_bf16_mv1_impl<float, 2>(
    device const uint4*, device const uint4*, device float*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_bf16_mv_f32_c4")]] kernel void m5_bf16_mv1_impl<float, 4>(
    device const uint4*, device const uint4*, device float*, constant LinearArgs&, uint, uint, uint);

// 8-lane/row decode GEMV (16 rows/TG, 4 rows/SG): saturates lm_head at 1,135 GB/s on M5 Ultra.
template <typename OutT>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_bf16_mv_8l_impl(
    device const uint4* X [[buffer(0)]],
    device const uint4* W [[buffer(1)]],
    device OutT* Y [[buffer(2)]],
    constant LinearArgs& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint c = lane & 7u;
  const uint n = (tg * 4u + sg) * 4u + (lane >> 3u);
  if (n >= a.N) return;
  const uint k8 = a.K >> 3u;
  device const uint4* wr = W + uint64_t(n) * k8;
  float acc = 0.0f;
  for (uint b = c; b < k8; b += 8u) {
    const uint4 wq = wr[b], xq = X[b];
    acc += dot(float4(as_type<bfloat4>(wq.xy)), float4(as_type<bfloat4>(xq.xy))) +
           dot(float4(as_type<bfloat4>(wq.zw)), float4(as_type<bfloat4>(xq.zw)));
  }
  acc += simd_shuffle_xor(acc, 1);
  acc += simd_shuffle_xor(acc, 2);
  acc += simd_shuffle_xor(acc, 4);
  if (c == 0u) {
    if ((a.flags & 1u) != 0u) acc = m5_clamped_relu2(acc, a.clamp_scale);
    Y[n] = (a.flags & 2u) != 0u ? OutT(float(Y[n]) + acc) : OutT(acc);
  }
}

template [[host_name("m5_bf16_mv_bf16_8l")]] kernel void m5_bf16_mv_8l_impl<bfloat>(
    device const uint4*, device const uint4*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_bf16_mv_f32_8l")]] kernel void m5_bf16_mv_8l_impl<float>(
    device const uint4*, device const uint4*, device float*, constant LinearArgs&, uint, uint, uint);


// Small-M batched GEMV (M = 2..15, or tiny N during prefill like weights_proj N=4).
template <typename OutT, int RB>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_bf16_mv_impl(
    device const uint4* X [[buffer(0)]],
    device const uint4* W [[buffer(1)]],
    device OutT* Y [[buffer(2)]],
    constant LinearArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 4u + sg;
  const uint r0 = tg.y * uint(RB);
  if (n >= a.N || r0 >= a.M) return;
  const uint k8 = a.K >> 3u;
  const uint xs8 = a.x_stride >> 3u;
  device const uint4* wr = W + uint64_t(n) * k8;
  float acc[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) acc[r] = 0.0f;

  for (uint b = lane; b < k8; b += 32u) {
    const uint4 wq = wr[b];
    const float4 w0 = float4(as_type<bfloat4>(wq.xy));
    const float4 w1 = float4(as_type<bfloat4>(wq.zw));
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      if (r0 + uint(r) < a.M) {
        const uint4 xq = X[uint64_t(r0 + uint(r)) * xs8 + b];
        acc[r] += dot(float4(as_type<bfloat4>(xq.xy)), w0) + dot(float4(as_type<bfloat4>(xq.zw)), w1);
      }
    }
  }
  const bool do_act = (a.flags & 1u) != 0u;
  const bool do_add = (a.flags & 2u) != 0u;
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) {
    float v = simd_sum(acc[r]);
    if (lane == 0u && r0 + uint(r) < a.M) {
      if (do_act) v = m5_clamped_relu2(v, a.clamp_scale);
      const uint64_t yi = uint64_t(r0 + uint(r)) * a.y_stride + n;
      Y[yi] = do_add ? OutT(float(Y[yi]) + v) : OutT(v);
    }
  }
}

template [[host_name("m5_bf16_mv_bf16_r4")]] kernel void m5_bf16_mv_impl<bfloat, 4>(
    device const uint4*, device const uint4*, device bfloat*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_bf16_mv_f32_r4")]] kernel void m5_bf16_mv_impl<float, 4>(
    device const uint4*, device const uint4*, device float*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_bf16_mv_f32_r8")]] kernel void m5_bf16_mv_impl<float, 8>(
    device const uint4*, device const uint4*, device float*, constant LinearArgs&, uint2, uint, uint);

// Legacy tiled simdgroup MMA BF16 GEMM (fallback for M1-M4): BM=32, BN=64, BK=32, 128 threads.
constant constexpr uint MM_LD = 40;

template <typename OutT>
kernel void m5_bf16_mm_impl(device const uint4* X [[buffer(0)]],
                            device const uint4* W [[buffer(1)]],
                            device OutT* Y [[buffer(2)]],
                            constant LinearArgs& a [[buffer(3)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat xs[2][32 * MM_LD];
  threadgroup bfloat ws[2][64 * MM_LD];
  threadgroup float cs[32 * 64];

  const uint n0 = tg.x * 64u;
  const uint r0 = tg.y * 32u;
  const uint sr = sg >> 1u;
  const uint sn = sg & 1u;
  const uint k8 = a.K / 8u;
  const uint xs8 = a.x_stride / 8u;
  const uint steps = a.K / 32u;

  simdgroup_float8x8 acc[2][4];
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

  auto stage = [&](uint buf, uint step) {
    const uint kb = step * 4u;
    const uint xr = tid >> 2u;
    const uint xc = tid & 3u;
    uint4 xv = uint4(0);
    if (r0 + xr < a.M) xv = X[uint64_t(r0 + xr) * xs8 + kb + xc];
    *(threadgroup uint4*)(xs[buf] + xr * MM_LD + xc * 8u) = xv;
    for (uint i = tid; i < 256u; i += 128u) {
      const uint wr = i >> 2u;
      const uint wc = i & 3u;
      uint4 wv = uint4(0);
      if (n0 + wr < a.N) wv = W[uint64_t(n0 + wr) * k8 + kb + wc];
      *(threadgroup uint4*)(ws[buf] + wr * MM_LD + wc * 8u) = wv;
    }
  };

  stage(0u, 0u);
  for (uint s = 0; s < steps; ++s) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s + 1u < steps) stage((s + 1u) & 1u, s + 1u);
    const uint b = s & 1u;
    for (uint kk = 0; kk < 4u; ++kk) {
      simdgroup_bfloat8x8 xa[2], wb[4];
      for (int i = 0; i < 2; ++i)
        simdgroup_load(xa[i], xs[b] + (sr * 16u + uint(i) * 8u) * MM_LD + kk * 8u, MM_LD);
      for (int j = 0; j < 4; ++j)
        simdgroup_load(wb[j], ws[b] + (sn * 32u + uint(j) * 8u) * MM_LD + kk * 8u, MM_LD, ulong2(0, 0), true);
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
          simdgroup_multiply_accumulate(acc[i][j], xa[i], wb[j], acc[i][j]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j)
      simdgroup_store(acc[i][j], cs + (sr * 16u + uint(i) * 8u) * 64u + sn * 32u + uint(j) * 8u, 64u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const bool do_act = (a.flags & 1u) != 0u;
  const bool do_add = (a.flags & 2u) != 0u;
  for (uint i = tid; i < 32u * 64u; i += 128u) {
    const uint r = i >> 6u;
    const uint n = i & 63u;
    if (r0 + r < a.M && n0 + n < a.N) {
      float v = cs[i];
      if (do_act) v = m5_clamped_relu2(v, a.clamp_scale);
      const uint64_t yi = uint64_t(r0 + r) * a.y_stride + (n0 + n);
      Y[yi] = do_add ? OutT(float(Y[yi]) + v) : OutT(v);
    }
  }
}

template [[host_name("m5_bf16_mm_bf16")]] kernel void m5_bf16_mm_impl<bfloat>(
    device const uint4*, device const uint4*, device bfloat*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_bf16_mm_f32")]] kernel void m5_bf16_mm_impl<float>(
    device const uint4*, device const uint4*, device float*, constant LinearArgs&, uint2, uint, uint);

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Native Metal 4 NAX BF16 GEMM (0 B TG SRAM, 2D L2 swizzle, relaxed FP32 accumulation). Requires x_stride == K (al.
template <typename OutT, int BM, int BN, int NSG>
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]] void m5_bf16_nax_impl(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device OutT* Y [[buffer(2)]],
    constant LinearArgs& a [[buffer(3)]],
    uint2 tg_in [[threadgroup_position_in_grid]],
    uint2 tgs [[threadgroups_per_grid]]) {
  const uint2 tg = m5_swizzle_tg(tg_in, tgs, 8u);
  const uint m0 = tg.y * uint(BM);
  const uint n0 = tg.x * uint(BN);
  if (m0 >= a.M || n0 >= a.N) return;

  using namespace mpp::tensor_ops;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
      const_cast<device bfloat*>(X), dextents<int32_t, 2>(int(a.K), int(a.M)));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(
      const_cast<device bfloat*>(W), dextents<int32_t, 2>(int(a.K), int(a.N)));
  constexpr auto desc = matmul2d_descriptor(
      BM, BN, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto sA = tA.slice(0, int(m0));
  auto sB = tB.slice(0, int(n0));
  auto acc = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
  op.run(sA, sB, acc);

  const uint flags = a.flags;
  const uint64_t ldy = uint64_t(a.y_stride);
  const bool interior = (m0 + uint(BM) <= a.M) && (n0 + uint(BN) <= a.N);
  if (flags == 0u && interior) {
    device OutT* Yb = Y + uint64_t(m0) * ldy + n0;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        const auto idx = acc.get_multidimensional_index(i);
        Yb[uint64_t(idx[1]) * ldy + uint(idx[0])] = OutT(acc[i]);
      }
    }
    return;
  }
  const bool do_act = (flags & 1u) != 0u;
  const bool do_add = (flags & 2u) != 0u;
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto idx = acc.get_multidimensional_index(i);
      const uint r = m0 + uint(idx[1]);
      const uint c = n0 + uint(idx[0]);
      if (r < a.M && c < a.N) {
        float v = acc[i];
        if (do_act) v = m5_clamped_relu2(v, a.clamp_scale);
        const uint64_t yi = uint64_t(r) * ldy + c;
        Y[yi] = do_add ? OutT(float(Y[yi]) + v) : OutT(v);
      }
    }
  }
}

template [[host_name("m5_bf16_nax_bf16")]] kernel void m5_bf16_nax_impl<bfloat, 64, 128, 4>(
    device const bfloat*, device const bfloat*, device bfloat*, constant LinearArgs&, uint2, uint2);
template [[host_name("m5_bf16_nax_bf16_s")]] kernel void m5_bf16_nax_impl<bfloat, 32, 64, 4>(
    device const bfloat*, device const bfloat*, device bfloat*, constant LinearArgs&, uint2, uint2);
template [[host_name("m5_bf16_nax_f32")]] kernel void m5_bf16_nax_impl<float, 64, 64, 4>(
    device const bfloat*, device const bfloat*, device float*, constant LinearArgs&, uint2, uint2);
#endif

