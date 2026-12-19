// Native Metal 4 NAX quantized linear kernels (Q8 g64 and Q4a NT=16/32 g32/g64) for M=1..16.
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct M5NaxLinearArgs {
  uint M, N, K, x_stride, y_stride, flags;
  float clamp_scale;
};

struct M5NaxQuantArgs {
  uint N, K;
};

struct M5DsaScoreArgs {
  uint rows, pos, row_off, stride, n_heads;
  float scale;
};

inline float m5_nax_clamped_relu2(float x, float scale) {
  if (x <= 0.0f) return 0.0f;
  float c = float(bfloat(scale * metal::tanh(x / scale)));
  return c * c;
}

// Quantize BF16 W[N, K] into N-tiled [N/32][K/64][32][64] int8 + [N/32][K/64][32] half.
[[kernel, max_total_threads_per_threadgroup(32)]] void m5_q8_quant_nax(
    device const bfloat2* W [[buffer(0)]],
    device char4* Wq [[buffer(1)]],
    device half* S [[buffer(2)]],
    constant M5NaxQuantArgs& a [[buffer(3)]],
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
  const uint tile = row >> 5u;
  const uint col = row & 31u;
  const uint64_t blk = uint64_t(tile) * groups + g;
  if ((lane & 1u) == 0u) {
    Wq[(blk * 32u + col) * 16u + (lane >> 1u)] = char4(char(q0), char(q1), char(q2), char(q3));
  }
  if (lane == 0u) S[blk * 32u + col] = half(sc);
}

// Quantize BF16 W[N, K] into N-tiled [N/NT][K/GS][NT][GS/2 B] u4 + [N/NT][K/GS][NT] half2(scale, min).
template <int NT, int GS>
[[kernel, max_total_threads_per_threadgroup(32)]] void m5_q4a_quant_nax_impl(
    device const bfloat* W [[buffer(0)]],
    device uint* Wq [[buffer(1)]],
    device half2* S [[buffer(2)]],
    constant M5NaxQuantArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint TSHIFT = (NT == 16) ? 4u : 5u;
  constexpr uint TMASK = uint(NT - 1);
  constexpr uint GSHIFT = (GS == 64) ? 6u : 5u;
  const uint g = tg.x, row = tg.y, groups = a.K >> GSHIFT;
  if (g >= groups || row >= a.N) return;
  const uint tile = row >> TSHIFT;
  const uint col = row & TMASK;
  const uint64_t blk = uint64_t(tile) * groups + g;
  if (GS == 32) {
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
    if ((lane & 7u) == 0u) Wq[(blk * uint(NT) + col) * 4u + (lane >> 3u)] = h0 | (h1 << 16u);
    if (lane == 0u) S[blk * uint(NT) + col] = half2(half(sc), half(mn));
  } else {
    device const bfloat2* W2 = (device const bfloat2*)W;
    const float2 w = float2(W2[(uint64_t(row) * groups + g) * 32u + lane]);
    const float mn = simd_min(min(w.x, w.y));
    const float mx = simd_max(max(w.x, w.y));
    const float span = mx - mn;
    const float sc = span > 0.0f ? (span / 15.0f) : 0.0f;
    const float inv = span > 0.0f ? (15.0f / span) : 0.0f;
    const uint q0 = uint(int(clamp(rint((w.x - mn) * inv), 0.0f, 15.0f)));
    const uint q1 = uint(int(clamp(rint((w.y - mn) * inv), 0.0f, 15.0f)));
    const uint b0 = q0 | (q1 << 4u);
    const uint b1 = simd_shuffle_down(b0, 1u);
    const uint h0 = b0 | (b1 << 8u);
    const uint h1 = simd_shuffle_down(h0, 2u);
    if ((lane & 3u) == 0u) Wq[(blk * uint(NT) + col) * 8u + (lane >> 2u)] = h0 | (h1 << 16u);
    if (lane == 0u) S[blk * uint(NT) + col] = half2(half(sc), half(mn));
  }
}

// NAX Q8 (bfloat x int8_t -> float) for M=1..16, SK split-K SGs per 32-col tile with vectorized scale prefetch.
template <typename OutT, int SK>
[[kernel, max_total_threads_per_threadgroup(SK * 32)]] void m5_q8_nax_impl(
    device const bfloat* X [[buffer(0)]],
    device const int8_t* Wq [[buffer(1)]],
    device const half* S [[buffer(2)]],
    device OutT* Y [[buffer(3)]],
    constant M5NaxLinearArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint slice [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tile = tg;
  const uint n0 = tile * 32u;
  if (n0 >= a.N) return;
  const uint groups = a.K >> 6u;
  const uint first = (groups * slice) / uint(SK);
  const uint last = (groups * (slice + 1u)) / uint(SK);

  constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xs((device bfloat*)X, dextents<int32_t, 2>(int(a.K), int(a.M)));
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> b0((device int8_t*)Wq, dextents<int32_t, 2>(64, 32));
  auto LX = op.template get_left_input_cooperative_tensor<bfloat, int8_t, float>();
  auto P = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LX)>, decltype(b0), float>();

  const auto home = P.get_multidimensional_index(ushort(0));
  const uint c0 = uint(home[0]), r0 = uint(home[1]);
  float C[16];
  #pragma clang loop unroll(full)
  for (int i = 0; i < 16; ++i) C[i] = 0.0f;

  device const half* sbase = S + uint64_t(tile) * groups * 32u + c0;
  half4 ns0 = (first < last) ? *(device const half4*)(sbase + uint64_t(first) * 32u) : half4(0.0h);
  half4 ns1 = (first < last) ? *(device const half4*)(sbase + uint64_t(first) * 32u + 16u) : half4(0.0h);

  for (uint g = first; g < last; ++g) {
    const float4 sc0 = float4(ns0), sc1 = float4(ns1);
    const uint ahead = (g + 1u < last) ? (g + 1u) : g;
    ns0 = *(device const half4*)(sbase + uint64_t(ahead) * 32u);
    ns1 = *(device const half4*)(sbase + uint64_t(ahead) * 32u + 16u);
    const uint64_t blk = uint64_t(tile) * groups + g;
    LX.load(xs.slice(int(g * 64u), 0));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> b((device int8_t*)(Wq + blk * 2048u), dextents<int32_t, 2>(64, 32));
    op.run(LX, b, P);
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      C[j] = fma(sc0[j], P[j], C[j]);
      C[4 + j] = fma(sc0[j], P[4 + j], C[4 + j]);
      C[8 + j] = fma(sc1[j], P[8 + j], C[8 + j]);
      C[12 + j] = fma(sc1[j], P[12 + j], C[12 + j]);
    }
  }

  if (SK > 1) {
    threadgroup float part_sums[(SK > 1 ? SK - 1 : 1) * 16 * 32];
    if (slice > 0u) {
      if (r0 < a.M) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
          part_sums[((slice - 1u) * 16u + uint(j)) * 32u + lane] = C[j];
          part_sums[((slice - 1u) * 16u + uint(8 + j)) * 32u + lane] = C[8 + j];
        }
      }
      if (r0 + 8u < a.M) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
          part_sums[((slice - 1u) * 16u + uint(4 + j)) * 32u + lane] = C[4 + j];
          part_sums[((slice - 1u) * 16u + uint(12 + j)) * 32u + lane] = C[12 + j];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slice != 0u) return;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < uint(SK - 1); ++s) {
      if (r0 < a.M) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
          C[j] += part_sums[(s * 16u + uint(j)) * 32u + lane];
          C[8 + j] += part_sums[(s * 16u + uint(8 + j)) * 32u + lane];
        }
      }
      if (r0 + 8u < a.M) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
          C[4 + j] += part_sums[(s * 16u + uint(4 + j)) * 32u + lane];
          C[12 + j] += part_sums[(s * 16u + uint(12 + j)) * 32u + lane];
        }
      }
    }
  }

  const bool do_act = (a.flags & 1u) != 0u;
  const bool do_add = (a.flags & 2u) != 0u;
  #pragma clang loop unroll(full)
  for (int k = 0; k < 2; ++k) {
    const uint m = r0 + uint(k) * 8u;
    if (m < a.M) {
      device OutT* row = Y + uint64_t(m) * a.y_stride + n0 + c0;
      #pragma clang loop unroll(full)
      for (int s = 0; s < 2; ++s) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
          float v = C[(s * 2 + k) * 4 + j];
          if (do_act) v = m5_nax_clamped_relu2(v, a.clamp_scale);
          const uint col = uint(s) * 16u + uint(j);
          row[col] = do_add ? OutT(float(row[col]) + v) : OutT(v);
        }
      }
    }
  }
}

// NAX Q8 multi-tile (4 independent 32-col tiles/TG, 0 barriers, 0 TG SRAM) for wide N (lm_head).
template <typename OutT, int BM>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_q8_nax_t4_impl(
    device const bfloat* X [[buffer(0)]],
    device const int8_t* Wq [[buffer(1)]],
    device const half* S [[buffer(2)]],
    device OutT* Y [[buffer(3)]],
    constant M5NaxLinearArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint RUNS = uint(BM) / 8u;
  constexpr uint VALS = RUNS * 8u;
  const uint tile = tg * 4u + sg;
  const uint n0 = tile * 32u;
  if (n0 >= a.N) return;
  const uint groups = a.K >> 6u;

  constexpr auto desc = matmul2d_descriptor(BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xs((device bfloat*)X, dextents<int32_t, 2>(int(a.K), int(a.M)));
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> b0((device int8_t*)Wq, dextents<int32_t, 2>(64, 32));
  auto LX = op.template get_left_input_cooperative_tensor<bfloat, int8_t, float>();
  auto P = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LX)>, decltype(b0), float>();
  const uint P_SET = uint(P.get_capacity()) / 2u;

  const auto home = P.get_multidimensional_index(ushort(0));
  const uint c0 = uint(home[0]), r0 = uint(home[1]);
  float C[VALS];
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < VALS; ++i) C[i] = 0.0f;

  device const half* sbase = S + uint64_t(tile) * groups * 32u + c0;
  half4 ns0 = *(device const half4*)(sbase);
  half4 ns1 = *(device const half4*)(sbase + 16u);

  for (uint g = 0u; g < groups; ++g) {
    const float4 sc0 = float4(ns0), sc1 = float4(ns1);
    const uint ahead = (g + 1u < groups) ? (g + 1u) : g;
    ns0 = *(device const half4*)(sbase + uint64_t(ahead) * 32u);
    ns1 = *(device const half4*)(sbase + uint64_t(ahead) * 32u + 16u);
    const uint64_t blk = uint64_t(tile) * groups + g;
    LX.load(xs.slice(int(g * 64u), 0));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> b((device int8_t*)(Wq + blk * 2048u), dextents<int32_t, 2>(64, 32));
    op.run(LX, b, P);
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      C[j] = fma(sc0[j], P[j], C[j]);
      C[RUNS * 4u + j] = fma(sc1[j], P[P_SET + j], C[RUNS * 4u + j]);
      if (BM == 16) {
        C[4u + j] = fma(sc0[j], P[4u + j], C[4u + j]);
        C[12u + j] = fma(sc1[j], P[P_SET + 4u + j], C[12u + j]);
      }
    }
  }

  const bool do_act = (a.flags & 1u) != 0u;
  const bool do_add = (a.flags & 2u) != 0u;
  #pragma clang loop unroll(full)
  for (uint k = 0u; k < RUNS; ++k) {
    const uint m = r0 + k * 8u;
    if (m < a.M) {
      device OutT* row = Y + uint64_t(m) * a.y_stride + n0 + c0;
      #pragma clang loop unroll(full)
      for (uint s = 0u; s < 2u; ++s) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
          float v = C[(s * RUNS + k) * 4u + j];
          if (do_act) v = m5_nax_clamped_relu2(v, a.clamp_scale);
          const uint col = s * 16u + j;
          row[col] = do_add ? OutT(float(row[col]) + v) : OutT(v);
        }
      }
    }
  }
}

// NAX Q4a (bfloat x uint4b_format -> float) for BM in {8, 16}, NT in {16, 32}, GS in {32, 64}, SK in {1(t4), 4, 8}.
template <typename OutT, int BM, int NT, int GS, int SK>
[[kernel, max_total_threads_per_threadgroup(SK == 1 ? 128 : SK * 32)]] void m5_q4a_nax_impl(
    device const bfloat* X [[buffer(0)]],
    device const uchar* Wq [[buffer(1)]],
    device const uint* S [[buffer(2)]],
    device const float* SUMS [[buffer(3)]],
    device OutT* Y [[buffer(4)]],
    device float* SUMS_OUT [[buffer(5)]],
    constant M5NaxLinearArgs& a [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint SETS = (NT == 32) ? 2u : 1u;
  constexpr uint RUNS = uint(BM) / 8u;
  constexpr uint VALS = SETS * RUNS * 4u;
  constexpr uint GSHIFT = (GS == 64) ? 6u : 5u;
  constexpr uint CODES_B = uint(NT) * uint(GS) / 2u;
  const uint tile = (SK == 1) ? (tg * 4u + sg) : tg;
  const uint n0 = tile * uint(NT);
  if (n0 >= a.N) return;
  const uint groups = a.K >> GSHIFT;
  const uint first = (SK == 1) ? 0u : ((groups * sg) / uint(SK));
  const uint last = (SK == 1) ? groups : ((groups * (sg + 1u)) / uint(SK));

  constexpr auto desc = matmul2d_descriptor(BM, NT, GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xs((device bfloat*)X, dextents<int32_t, 2>(int(a.K), int(a.M)));
  tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b0((device uchar*)Wq, dextents<int32_t, 2>(GS, NT));
  auto LX = op.template get_left_input_cooperative_tensor<bfloat, uint4b_format, float>();
  auto P = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LX)>, decltype(b0), float>();
  const uint P_SET = uint(P.get_capacity()) / SETS;

  const auto home = P.get_multidimensional_index(ushort(0));
  const uint c0 = uint(home[0]), r0 = uint(home[1]);
  const uint last_row = a.M - 1u;
  float C[VALS];
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < VALS; ++i) C[i] = 0.0f;

  device const uint* sbase = S + uint64_t(tile) * groups * uint(NT) + c0;
  uint4 ns[SETS];
  #pragma clang loop unroll(full)
  for (uint s = 0u; s < SETS; ++s) {
    ns[s] = (first < last) ? *(device const uint4*)(sbase + uint64_t(first) * uint(NT) + s * 16u) : uint4(0u);
  }

  for (uint g = first; g < last; ++g) {
    float sc[SETS][4], bi[SETS][4];
    const uint ahead = (g + 1u < last) ? (g + 1u) : g;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < SETS; ++s) {
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        const float2 sb = float2(as_type<half2>(ns[s][j]));
        sc[s][j] = sb.x;
        bi[s][j] = sb.y;
      }
      ns[s] = *(device const uint4*)(sbase + uint64_t(ahead) * uint(NT) + s * 16u);
    }
    const uint64_t blk = uint64_t(tile) * groups + g;
    LX.load(xs.slice(int(g * uint(GS)), 0));
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b(
        (device uchar*)(Wq + blk * CODES_B), dextents<int32_t, 2>(GS, NT));
    op.run(LX, b, P);
    const uint r0c = min(r0, last_row);
    const float x0 = (GS == 32) ? SUMS[g * 16u + r0c] : (SUMS[(g * 2u) * 16u + r0c] + SUMS[(g * 2u + 1u) * 16u + r0c]);
    float x1 = 0.0f;
    if (BM == 16) {
      const uint r1c = min(r0 + 8u, last_row);
      x1 = (GS == 32) ? SUMS[g * 16u + r1c] : (SUMS[(g * 2u) * 16u + r1c] + SUMS[(g * 2u + 1u) * 16u + r1c]);
    }
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < SETS; ++s) {
      const uint ci = s * RUNS * 4u;
      const uint pi = s * P_SET;
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        C[ci + j] = fma(sc[s][j], P[pi + j], fma(bi[s][j], x0, C[ci + j]));
        if (BM == 16) C[ci + 4u + j] = fma(sc[s][j], P[pi + 4u + j], fma(bi[s][j], x1, C[ci + 4u + j]));
      }
    }
  }

  if constexpr (SK > 1) {
    threadgroup float part_sums[(SK > 1 ? SK - 1 : 1) * VALS * 32];
    if (sg > 0u) {
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < RUNS; ++k) {
        if (r0 + k * 8u < a.M) {
          #pragma clang loop unroll(full)
          for (uint s = 0u; s < SETS; ++s) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
              const uint idx = (s * RUNS + k) * 4u + j;
              part_sums[((sg - 1u) * VALS + idx) * 32u + lane] = C[idx];
            }
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;
    #pragma clang loop unroll(full)
    for (uint sp = 0u; sp < uint(SK - 1); ++sp) {
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < RUNS; ++k) {
        if (r0 + k * 8u < a.M) {
          #pragma clang loop unroll(full)
          for (uint s = 0u; s < SETS; ++s) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
              const uint idx = (s * RUNS + k) * 4u + j;
              C[idx] += part_sums[(sp * VALS + idx) * 32u + lane];
            }
          }
        }
      }
    }
  }

  const bool do_act = (a.flags & 1u) != 0u;
  const bool do_add = (a.flags & 2u) != 0u;
  const bool emit_sum = (NT == 32) && ((a.flags & 4u) != 0u);
  #pragma clang loop unroll(full)
  for (uint k = 0u; k < RUNS; ++k) {
    const uint m = r0 + k * 8u;
    float rsum = 0.0f;
    if (m < a.M) {
      device OutT* row = Y + uint64_t(m) * a.y_stride + n0 + c0;
      #pragma clang loop unroll(full)
      for (uint s = 0u; s < SETS; ++s) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
          float v = C[(s * RUNS + k) * 4u + j];
          if (do_act) v = m5_nax_clamped_relu2(v, a.clamp_scale);
          const uint col = s * 16u + j;
          const OutT ov = do_add ? OutT(float(row[col]) + v) : OutT(v);
          row[col] = ov;
          rsum += float(ov);
        }
      }
    }
    if (emit_sum) {
      rsum += simd_shuffle_xor(rsum, 1);
      rsum += simd_shuffle_xor(rsum, 8);
      if (m < a.M && c0 == 0u) SUMS_OUT[tile * 16u + m] = rsum;
    }
  }
}

template [[host_name("m5_q4a_quant_nax32")]] kernel void m5_q4a_quant_nax_impl<32, 32>(
    device const bfloat*, device uint*, device half2*, constant M5NaxQuantArgs&, uint2, uint);
template [[host_name("m5_q4a_quant_nax64")]] kernel void m5_q4a_quant_nax_impl<32, 64>(
    device const bfloat*, device uint*, device half2*, constant M5NaxQuantArgs&, uint2, uint);
template [[host_name("m5_q4a_quant_nax32_n16")]] kernel void m5_q4a_quant_nax_impl<16, 32>(
    device const bfloat*, device uint*, device half2*, constant M5NaxQuantArgs&, uint2, uint);
template [[host_name("m5_q4a_quant_nax64_n16")]] kernel void m5_q4a_quant_nax_impl<16, 64>(
    device const bfloat*, device uint*, device half2*, constant M5NaxQuantArgs&, uint2, uint);
template [[host_name("m5_q8_nax_bf16_sk4")]] kernel void m5_q8_nax_impl<bfloat, 4>(
    device const bfloat*, device const int8_t*, device const half*, device bfloat*, constant M5NaxLinearArgs&, uint, uint, uint);
template [[host_name("m5_q8_nax_f32_sk4")]] kernel void m5_q8_nax_impl<float, 4>(
    device const bfloat*, device const int8_t*, device const half*, device float*, constant M5NaxLinearArgs&, uint, uint, uint);
template [[host_name("m5_q8_nax8_f32_t4")]] kernel void m5_q8_nax_t4_impl<float, 8>(
    device const bfloat*, device const int8_t*, device const half*, device float*, constant M5NaxLinearArgs&, uint, uint);
template [[host_name("m5_q8_nax_f32_t4")]] kernel void m5_q8_nax_t4_impl<float, 16>(
    device const bfloat*, device const int8_t*, device const half*, device float*, constant M5NaxLinearArgs&, uint, uint);
template [[host_name("m5_q4a32_nax8_f32_t4")]] kernel void m5_q4a_nax_impl<float, 8, 32, 32, 1>(
    device const bfloat*, device const uchar*, device const uint*, device const float*, device float*, device float*, constant M5NaxLinearArgs&, uint, uint, uint);
template [[host_name("m5_q4a32_nax_f32_t4")]] kernel void m5_q4a_nax_impl<float, 16, 32, 32, 1>(
    device const bfloat*, device const uchar*, device const uint*, device const float*, device float*, device float*, constant M5NaxLinearArgs&, uint, uint, uint);
template [[host_name("m5_q4a32_nax8_bf16_sk4")]] kernel void m5_q4a_nax_impl<bfloat, 8, 32, 32, 4>(
    device const bfloat*, device const uchar*, device const uint*, device const float*, device bfloat*, device float*, constant M5NaxLinearArgs&, uint, uint, uint);
template [[host_name("m5_q4a32_nax_bf16_sk4")]] kernel void m5_q4a_nax_impl<bfloat, 16, 32, 32, 4>(
    device const bfloat*, device const uchar*, device const uint*, device const float*, device bfloat*, device float*, constant M5NaxLinearArgs&, uint, uint, uint);
template [[host_name("m5_q4a32_nax8_bf16_sk8")]] kernel void m5_q4a_nax_impl<bfloat, 8, 32, 32, 8>(
    device const bfloat*, device const uchar*, device const uint*, device const float*, device bfloat*, device float*, constant M5NaxLinearArgs&, uint, uint, uint);
template [[host_name("m5_q4a32_nax_bf16_sk8")]] kernel void m5_q4a_nax_impl<bfloat, 16, 32, 32, 8>(
    device const bfloat*, device const uchar*, device const uint*, device const float*, device bfloat*, device float*, constant M5NaxLinearArgs&, uint, uint, uint);
template [[host_name("m5_q4a64_nax8_bf16_sk4")]] kernel void m5_q4a_nax_impl<bfloat, 8, 32, 64, 4>(
    device const bfloat*, device const uchar*, device const uint*, device const float*, device bfloat*, device float*, constant M5NaxLinearArgs&, uint, uint, uint);
template [[host_name("m5_q4a64_nax_bf16_sk4")]] kernel void m5_q4a_nax_impl<bfloat, 16, 32, 64, 4>(
    device const bfloat*, device const uchar*, device const uint*, device const float*, device bfloat*, device float*, constant M5NaxLinearArgs&, uint, uint, uint);
template [[host_name("m5_q4a32_nax8_16_bf16_sk4")]] kernel void m5_q4a_nax_impl<bfloat, 8, 16, 32, 4>(
    device const bfloat*, device const uchar*, device const uint*, device const float*, device bfloat*, device float*, constant M5NaxLinearArgs&, uint, uint, uint);
template [[host_name("m5_q4a32_nax16_bf16_sk4")]] kernel void m5_q4a_nax_impl<bfloat, 16, 16, 32, 4>(
    device const bfloat*, device const uchar*, device const uint*, device const float*, device bfloat*, device float*, constant M5NaxLinearArgs&, uint, uint, uint);
template [[host_name("m5_q4a32_nax8_16_bf16_sk8")]] kernel void m5_q4a_nax_impl<bfloat, 8, 16, 32, 8>(
    device const bfloat*, device const uchar*, device const uint*, device const float*, device bfloat*, device float*, constant M5NaxLinearArgs&, uint, uint, uint);
template [[host_name("m5_q4a32_nax16_bf16_sk8")]] kernel void m5_q4a_nax_impl<bfloat, 16, 16, 32, 8>(
    device const bfloat*, device const uchar*, device const uint*, device const float*, device bfloat*, device float*, constant M5NaxLinearArgs&, uint, uint, uint);
template [[host_name("m5_q4a64_nax8_16_bf16_sk4")]] kernel void m5_q4a_nax_impl<bfloat, 8, 16, 64, 4>(
    device const bfloat*, device const uchar*, device const uint*, device const float*, device bfloat*, device float*, constant M5NaxLinearArgs&, uint, uint, uint);
template [[host_name("m5_q4a64_nax16_bf16_sk4")]] kernel void m5_q4a_nax_impl<bfloat, 16, 16, 64, 4>(
    device const bfloat*, device const uchar*, device const uint*, device const float*, device bfloat*, device float*, constant M5NaxLinearArgs&, uint, uint, uint);
template [[host_name("m5_q4a64_nax8_16_bf16_sk8")]] kernel void m5_q4a_nax_impl<bfloat, 8, 16, 64, 8>(
    device const bfloat*, device const uchar*, device const uint*, device const float*, device bfloat*, device float*, constant M5NaxLinearArgs&, uint, uint, uint);
template [[host_name("m5_q4a64_nax16_bf16_sk8")]] kernel void m5_q4a_nax_impl<bfloat, 16, 16, 64, 8>(
    device const bfloat*, device const uchar*, device const uint*, device const float*, device bfloat*, device float*, constant M5NaxLinearArgs&, uint, uint, uint);

// Metal 4.1 native bfloat x int8_t NAX DSA indexer scores (exact FP32 ik_scale, 2x K=64 ops/head, 0 dequant).
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_dsa_scores_nax_ik8_i8(
    device const bfloat* iq [[buffer(0)]],
    device const float* iw [[buffer(1)]],
    device const int8_t* ik_cache_q8 [[buffer(2)]],
    device const float* ik_scale [[buffer(3)]],
    device uint* scores_u [[buffer(4)]],
    constant M5DsaScoreArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint j_base = tg.x * 128u + sg * 32u;
  const uint br_base = tg.y * 16u;
  if (br_base >= a.rows) return;
  const uint valid_m = min(16u, a.rows - br_base);
  const uint max_kv = a.pos + a.row_off + br_base + valid_m;
  if (j_base >= max_kv) return;
  const uint valid_k = min(32u, max_kv - j_base);

  constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> qt(
      (device bfloat*)(iq + uint64_t(a.row_off + br_base) * a.n_heads * 128u),
      dextents<int32_t, 2>(int(a.n_heads * 128u), int(valid_m)));
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> kt(
      (device int8_t*)(ik_cache_q8 + uint64_t(j_base) * 128u), dextents<int32_t, 2>(128, int(valid_k)));
  auto k_s0 = kt.slice(0, 0);
  auto k_s1 = kt.slice(64, 0);
  auto lq = op.template get_left_input_cooperative_tensor<bfloat, int8_t, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(lq)>, decltype(k_s0), float>();
  const auto home = acc0.get_multidimensional_index(ushort(0));
  const uint c0 = uint(home[0]), r0 = uint(home[1]);
  const uint br0 = br_base + r0, br1 = br0 + 8u;
  const bool rok0 = br0 < a.rows, rok1 = br1 < a.rows;
  const uint row0 = a.row_off + br0, row1 = a.row_off + br1;

  float4 ks_lo = float4(0.0f), ks_hi = float4(0.0f);
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    if (j_base + c0 + j < max_kv) ks_lo[j] = ik_scale[j_base + c0 + j];
    if (j_base + c0 + 16u + j < max_kv) ks_hi[j] = ik_scale[j_base + c0 + 16u + j];
  }

  float tot[16];
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 16u; ++i) tot[i] = 0.0f;

  for (uint hd = 0u; hd < a.n_heads; ++hd) {
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) acc0[e] = 0.0f;
    lq.load(qt.slice(int(hd * 128u), 0));
    op.run(lq, k_s0, acc0);
    lq.load(qt.slice(int(hd * 128u + 64u), 0));
    op.run(lq, k_s1, acc0);
    const float w0 = rok0 ? (iw[uint64_t(row0) * a.n_heads + hd] * a.scale) : 0.0f;
    const float w1 = rok1 ? (iw[uint64_t(row1) * a.n_heads + hd] * a.scale) : 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      tot[j] = fma(w0, max(0.0f, acc0[j] * ks_lo[j]), tot[j]);
      tot[4u + j] = fma(w1, max(0.0f, acc0[4u + j] * ks_lo[j]), tot[4u + j]);
      tot[8u + j] = fma(w0, max(0.0f, acc0[8u + j] * ks_hi[j]), tot[8u + j]);
      tot[12u + j] = fma(w1, max(0.0f, acc0[12u + j] * ks_hi[j]), tot[12u + j]);
    }
  }

  auto enc = [](float v) -> uint {
    uint u = as_type<uint>(isnan(v) ? -INFINITY : v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
  };
  auto store_r = [&](uint br, uint r, bool rok, uint o_lo, uint o_hi) {
    if (!rok) return;
    const uint kv_len = a.pos + r + 1u;
    device uint* dst = scores_u + uint64_t(br) * a.stride;
    const uint c_lo = j_base + c0, c_hi = c_lo + 16u;
    if (c_lo + 4u <= kv_len) {
      *(device uint4*)(dst + c_lo) = uint4(enc(tot[o_lo]), enc(tot[o_lo + 1u]), enc(tot[o_lo + 2u]), enc(tot[o_lo + 3u]));
    } else {
      for (uint e = 0u; e < 4u; ++e) if (c_lo + e < kv_len) dst[c_lo + e] = enc(tot[o_lo + e]);
    }
    if (c_hi + 4u <= kv_len) {
      *(device uint4*)(dst + c_hi) = uint4(enc(tot[o_hi]), enc(tot[o_hi + 1u]), enc(tot[o_hi + 2u]), enc(tot[o_hi + 3u]));
    } else {
      for (uint e = 0u; e < 4u; ++e) if (c_hi + e < kv_len) dst[c_hi + e] = enc(tot[o_hi + e]);
    }
  };
  store_r(br0, row0, rok0, 0u, 8u);
  store_r(br1, row1, rok1, 4u, 12u);
}
#endif
