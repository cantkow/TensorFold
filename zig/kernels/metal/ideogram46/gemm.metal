// Ideogram 4.6 dev BF16 GEMM kernels: bit-exact Metal 4 NAX 128x128/64x64x64 + Metal 3.2 fallback.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

struct Id46GemmArgs {
  uint rows;
  uint n;
  uint k;
  uint ldy;
};

// Fast M=1 GEMV (t_embedding, adaln_modulation, final_norm_mod): 1 simdgroup per output row, 4 SGs/TG.
[[kernel, max_total_threads_per_threadgroup(128)]] void id46_gemv_bf16(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    constant Id46GemmArgs& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint col = tg * 4u + sg;
  if (col >= a.n) return;
  device const bfloat* wr = W + ulong(col) * a.k;
  float sum = 0.0f;
  const uint k4 = a.k >> 2u;
  device const bfloat4* x4 = (device const bfloat4*)X;
  device const bfloat4* w4 = (device const bfloat4*)wr;
  for (uint i = lane; i < k4; i += 32u) {
    sum += dot(float4(x4[i]), float4(w4[i]));
  }
  const uint tail = k4 << 2u;
  for (uint i = tail + lane; i < a.k; i += 32u) {
    sum += float(X[i]) * float(wr[i]);
  }
  const float tot = simd_sum(sum);
  if (lane == 0u) Y[col] = bfloat(tot);
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Bit-exact Metal 4 direct device-memory BF16 NAX GEMM (static TK=64, GN=8 swizzle, direct store).
template <typename OutT, int TM, int TN, int TK, int NSG>
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]] void id46_gemm_nax_direct(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device OutT* Y [[buffer(2)]],
    constant Id46GemmArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  uint n_tile = tg.x, m_tile = tg.y;
  const uint nx = (a.n + uint(TN) - 1u) / uint(TN);
  const uint ny = (a.rows + uint(TM) - 1u) / uint(TM);
  if (nx > 8u && ny > 1u) {
    constexpr uint GN = 8u;
    const uint lin = tg.y * nx + tg.x;
    const uint strip_tgs = GN * ny;
    const uint strip = lin / strip_tgs;
    const uint rem = lin - strip * strip_tgs;
    const uint n_base = strip * GN;
    const uint cur_gn = min(GN, nx - n_base);
    m_tile = rem / cur_gn;
    n_tile = n_base + (rem - m_tile * cur_gn);
  }
  const uint n0 = n_tile * uint(TN);
  const uint row0 = m_tile * uint(TM);
  if (n0 >= a.n || row0 >= a.rows) return;
  const uint rows_rem = min(uint(TM), a.rows - row0);
  const uint cols_rem = min(uint(TN), a.n - n0);

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      const_cast<device bfloat*>(X + ulong(row0) * a.k),
      dextents<int32_t, 2>(int(a.k), int(rows_rem)));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tw(
      const_cast<device bfloat*>(W + ulong(n0) * a.k),
      dextents<int32_t, 2>(int(a.k), int(cols_rem)));

  constexpr auto desc = matmul2d_descriptor(
      TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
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

  const bool full = (rows_rem == uint(TM) && cols_rem == uint(TN) && a.ldy == a.n);
  if (full) {
    tensor<device OutT, dextents<int32_t, 2>, tensor_inline> ty(
        Y + ulong(row0) * a.ldy + n0, dextents<int32_t, 2>(int(a.ldy), TM));
    if constexpr (metal::is_same_v<OutT, float>) {
      tot.store(ty);
    } else {
      auto tot_bf = op.template get_destination_cooperative_tensor<
          metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, bfloat>();
      #pragma clang loop unroll(full)
      for (ushort i = 0; i < tot.get_capacity(); ++i) tot_bf[i] = bfloat(tot[i]);
      tot_bf.store(ty);
    }
    return;
  }

  device OutT* Yo = Y + ulong(row0) * a.ldy + n0;
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      const auto idx = tot.get_multidimensional_index(i);
      const uint r = uint(idx[1]), c = uint(idx[0]);
      if (r < rows_rem && c < cols_rem) Yo[ulong(r) * a.ldy + c] = OutT(tot[i]);
    }
  }
}

template [[host_name("id46_gemm_64_bf16_nax")]]
kernel void id46_gemm_nax_direct<bfloat, 64, 64, 64, 4>(
    device const bfloat*, device const bfloat*, device bfloat*, constant Id46GemmArgs&, uint2);

template [[host_name("id46_gemm_64_f32_nax")]]
kernel void id46_gemm_nax_direct<float, 64, 64, 64, 4>(
    device const bfloat*, device const bfloat*, device float*, constant Id46GemmArgs&, uint2);

template [[host_name("id46_gemm_128_bf16_nax")]]
kernel void id46_gemm_nax_direct<bfloat, 128, 128, 64, 8>(
    device const bfloat*, device const bfloat*, device bfloat*, constant Id46GemmArgs&, uint2);

template [[host_name("id46_gemm_128_f32_nax")]]
kernel void id46_gemm_nax_direct<float, 128, 128, 64, 8>(
    device const bfloat*, device const bfloat*, device float*, constant Id46GemmArgs&, uint2);
#endif

// Universal Metal 3.2 simdgroup_float8x8 tiled BF16 GEMM (BM=32, BN=32, BK=32, 4 SGs = 128 threads).
template <typename OutT>
[[kernel, max_total_threads_per_threadgroup(128)]] void id46_gemm_m3_tmpl(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device OutT* Y [[buffer(2)]],
    constant Id46GemmArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint BM = 32u, BN = 32u, BK = 32u;
  const uint m0 = tg.y * BM;
  const uint n0 = tg.x * BN;
  if (m0 >= a.rows || n0 >= a.n) return;

  threadgroup float sA[BM * 36u];
  threadgroup float sB[BK * 36u];
  const uint sg_m = (sg >> 1u) * 16u;
  const uint sg_n = (sg & 1u) * 16u;

  simdgroup_float8x8 acc[2][2];
  for (uint i = 0u; i < 2u; ++i) {
    for (uint j = 0u; j < 2u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  for (uint k0 = 0u; k0 < a.k; k0 += BK) {
    for (uint idx = tid; idx < BM * BK; idx += 128u) {
      const uint r = idx >> 5u;
      const uint c = idx & 31u;
      const uint gr = m0 + r;
      const uint gk = k0 + c;
      sA[r * 36u + c] = (gr < a.rows && gk < a.k) ? float(X[ulong(gr) * a.k + gk]) : 0.0f;
      const uint gn = n0 + r;
      sB[c * 36u + r] = (gn < a.n && gk < a.k) ? float(W[ulong(gn) * a.k + gk]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint ks = 0u; ks < BK; ks += 8u) {
      simdgroup_float8x8 mA[2], mB[2];
      simdgroup_load(mA[0], sA + (sg_m + 0u) * 36u + ks, 36u);
      simdgroup_load(mA[1], sA + (sg_m + 8u) * 36u + ks, 36u);
      simdgroup_load(mB[0], sB + ks * 36u + sg_n + 0u, 36u);
      simdgroup_load(mB[1], sB + ks * 36u + sg_n + 8u, 36u);
      for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
          simdgroup_multiply_accumulate(acc[i][j], mA[i], mB[j], acc[i][j]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint i = 0u; i < 2u; ++i) {
    for (uint j = 0u; j < 2u; ++j) {
      simdgroup_store(acc[i][j], sA + (sg_m + i * 8u) * 36u + (sg_n + j * 8u), 36u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < BM * BN; idx += 128u) {
    const uint r = idx >> 5u;
    const uint c = idx & 31u;
    const uint gr = m0 + r;
    const uint gc = n0 + c;
    if (gr < a.rows && gc < a.n) {
      Y[ulong(gr) * a.ldy + gc] = OutT(sA[r * 36u + c]);
    }
  }
}

template [[host_name("id46_gemm_bf16_m3")]]
kernel void id46_gemm_m3_tmpl<bfloat>(
    device const bfloat*, device const bfloat*, device bfloat*, constant Id46GemmArgs&, uint2, uint, uint);

template [[host_name("id46_gemm_f32_m3")]]
kernel void id46_gemm_m3_tmpl<float>(
    device const bfloat*, device const bfloat*, device float*, constant Id46GemmArgs&, uint2, uint, uint);
