// Ling-3.3 FITQ 2.0 Code-7 (fq2p5) Tensor Core MMA grouped-GEMM prefill kernels (SM >= 80, exact BF16 weights).
#pragma once
#include "common/qmm_frag.cuh"
#include "ling_fitq2_codes.cuh"

namespace ling_fitq2 {

__device__ __forceinline__ uint32_t pack_c7_pair(uint32_t w, uint32_t shift) {
  const float a = static_cast<float>((w >> shift) & 0xFFu) - 22.5f;
  const float b = static_cast<float>((w >> (shift + 8u)) & 0xFFu) - 22.5f;
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void store_c7_bf16(uint4 q, __nv_bfloat16* dst) {
  uint32_t* p = reinterpret_cast<uint32_t*>(dst);
  p[0] = pack_c7_pair(q.x, 0u);
  p[1] = pack_c7_pair(q.x, 16u);
  p[2] = pack_c7_pair(q.y, 0u);
  p[3] = pack_c7_pair(q.y, 16u);
  p[4] = pack_c7_pair(q.z, 0u);
  p[5] = pack_c7_pair(q.z, 16u);
  p[6] = pack_c7_pair(q.w, 0u);
  p[7] = pack_c7_pair(q.w, 16u);
}

__device__ __forceinline__ void moe_c7_mma_body(const uint8_t* wb, const float* x_in, const uint2* pairs,
                                                float* part_out, uint32_t pair_off, uint32_t count, uint32_t n_dim,
                                                uint32_t k_dim, uint32_t blk_n, bool use_row_idx,
                                                uint32_t out_stride_mul, uint32_t out_which, uint32_t tid) {
  __shared__ uint32_t s_xin[32];
  __shared__ uint32_t s_pout[32];
  __shared__ __align__(16) __nv_bfloat16 s_a[32][40];
  __shared__ __align__(16) __nv_bfloat16 s_b[4][2][16][24];

  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;
  const uint32_t half = lane >> 4;
  const uint32_t rn = lane & 15u;
  const uint32_t half_base = lane & 16u;
  const uint32_t tile_n = blk_n * 4u + warp;
  const uint32_t k_tiles = k_dim >> 4;
  const size_t n_tiles = n_dim >> 4;

  const uint32_t b0 = (rn == 0u) ? 618u : (40u * rn - 22u);
  const uint32_t j0 = b0 >> 5, r0 = b0 & 31u;
  const uint32_t j1 = (j0 == 19u) ? 0u : (j0 + 1u);
  const uint32_t j2 = (j1 == 19u) ? 0u : (j1 + 1u);
  const int sh0_lo = (int)(half_base | (j0 & 15u)), sh0_hi = (int)(half_base | (j0 & 3u));
  const int sh1_lo = (int)(half_base | (j1 & 15u)), sh1_hi = (int)(half_base | (j1 & 3u));
  const int sh2_lo = (int)(half_base | (j2 & 15u)), sh2_hi = (int)(half_base | (j2 & 3u));
  const bool lo0 = j0 < 16u, lo1 = j1 < 16u, lo2 = j2 < 16u;

  const uint32_t a_row = tid >> 2;
  const uint32_t a_col = (tid & 3u) << 3;

  for (uint32_t m0 = 0u; m0 < count; m0 += 32u) {
    const uint32_t nm = (count - m0 < 32u) ? (count - m0) : 32u;
    if (tid < 32u) {
      const uint32_t idx = (tid < nm) ? (pair_off + m0 + tid) : (pair_off + m0);
      const uint2 pk = pairs[idx];
      s_xin[tid] = use_row_idx ? pk.x : pk.y;
      s_pout[tid] = pk.y;
    }
    __syncthreads();

    float acc[2][2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int ni = 0; ni < 2; ++ni)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[mi][ni][e] = 0.0f;

    const float* xp_a = x_in + (size_t)s_xin[a_row] * k_dim;
    const uint32_t* w_base = reinterpret_cast<const uint32_t*>(wb);

    for (uint32_t tk = 0u; tk < k_tiles; tk += 2u) {
      // Cooperative load of A[32][32] FP32 -> BF16 into s_a (16-byte coalesced loads & stores).
      const float4 v0 = *reinterpret_cast<const float4*>(xp_a + (size_t)tk * 16u + a_col);
      const float4 v1 = *reinterpret_cast<const float4*>(xp_a + (size_t)tk * 16u + a_col + 4u);
      const __nv_bfloat162 h0 = __floats2bfloat162_rn(v0.x, v0.y);
      const __nv_bfloat162 h1 = __floats2bfloat162_rn(v0.z, v0.w);
      const __nv_bfloat162 h2 = __floats2bfloat162_rn(v1.x, v1.y);
      const __nv_bfloat162 h3 = __floats2bfloat162_rn(v1.z, v1.w);
      uint4 pack_a;
      pack_a.x = *reinterpret_cast<const uint32_t*>(&h0);
      pack_a.y = *reinterpret_cast<const uint32_t*>(&h1);
      pack_a.z = *reinterpret_cast<const uint32_t*>(&h2);
      pack_a.w = *reinterpret_cast<const uint32_t*>(&h3);
      *reinterpret_cast<uint4*>(&s_a[a_row][a_col]) = pack_a;

      // Per-warp decode of two 16x16 code-7 tiles (half 0 -> tk, half 1 -> tk + 1).
      const uint32_t tk_my = tk + half;
      const uint32_t* gt = w_base + ((size_t)tk_my * n_tiles + tile_n) * 20u;
      const uint32_t wlo = gt[rn];
      const uint32_t whi = (rn < 4u) ? gt[16u + rn] : 0u;
      const uint4 q = decode_c7_words(wlo, whi, sh0_lo, sh0_hi, lo0, sh1_lo, sh1_hi, lo1, sh2_lo, sh2_hi, lo2, r0);
      store_c7_bf16(q, &s_b[warp][half][rn][0]);
      __syncthreads();

#pragma unroll
      for (uint32_t ks = 0u; ks < 2u; ++ks) {
        const uint32_t k_off = ks * 16u;
        const uint32_t* sb0 = reinterpret_cast<const uint32_t*>(&s_b[warp][ks][g][0]);
        const uint32_t* sb1 = reinterpret_cast<const uint32_t*>(&s_b[warp][ks][g + 8u][0]);
        const uint32_t b0_0 = sb0[t], b0_1 = sb0[t + 4u];
        const uint32_t b1_0 = sb1[t], b1_1 = sb1[t + 4u];
#pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
          const uint32_t r_a0 = mi * 16u + g;
          const uint32_t* sa0 = reinterpret_cast<const uint32_t*>(&s_a[r_a0][k_off]);
          const uint32_t* sa1 = reinterpret_cast<const uint32_t*>(&s_a[r_a0 + 8u][k_off]);
          const uint32_t a[4] = {sa0[t], sa1[t], sa0[t + 4u], sa1[t + 4u]};
          qmm_frag::mma(acc[mi][0], a, b0_0, b0_1);
          qmm_frag::mma(acc[mi][1], a, b1_0, b1_1);
        }
      }
      __syncthreads();
    }

#pragma unroll
    for (uint32_t mi = 0u; mi < 2u; ++mi) {
      const uint32_t mr0 = mi * 16u + g;
      const uint32_t mr1 = mr0 + 8u;
#pragma unroll
      for (uint32_t ni = 0u; ni < 2u; ++ni) {
        const uint32_t col0 = tile_n * 16u + ni * 8u + 2u * t;
        if (mr0 < nm) {
          const size_t base0 = ((size_t)s_pout[mr0] * out_stride_mul + out_which) * n_dim + col0;
          part_out[base0] = acc[mi][ni][0];
          part_out[base0 + 1u] = acc[mi][ni][1];
        }
        if (mr1 < nm) {
          const size_t base1 = ((size_t)s_pout[mr1] * out_stride_mul + out_which) * n_dim + col0;
          part_out[base1] = acc[mi][ni][2];
          part_out[base1 + 1u] = acc[mi][ni][3];
        }
      }
    }
    if (m0 + 32u < count) __syncthreads();
  }
}

}  // namespace ling_fitq2

// Prefill Gate/Up Stage 1 (code-7 Tensor Core MMA); grid (inter / 64, max_active, 2), block (128).
extern "C" __global__ void __launch_bounds__(128)
    tf_ling_fitq2_moe_gu_c7_mma(const float* __restrict__ x_rot, const ling_fitq2::ExpertDesc* __restrict__ jobs,
                                const uint2* __restrict__ pairs, float* __restrict__ part_gu, int max_active,
                                int hidden, int inter) {
  using namespace ling_fitq2;
  const uint32_t blk_n = blockIdx.x;
  const uint32_t j = blockIdx.y;
  const uint32_t which = blockIdx.z;
  if ((inter & 63) != 0 || (hidden & 31) != 0 || (int)(blk_n * 64u) >= inter || (int)j >= max_active || which > 1u)
    return;
  const ExpertDesc job = jobs[j];
  if (job.count == 0u) return;
  const uint8_t* wb = reinterpret_cast<const uint8_t*>(which == 0u ? job.gate_w : job.up_w);
  moe_c7_mma_body(wb, x_rot, pairs, part_gu, job.pair_offset, job.count, (uint32_t)inter, (uint32_t)hidden, blk_n, true,
                  2u, which, threadIdx.x);
}

// Prefill Down Stage 1 (code-7 Tensor Core MMA); grid (hidden / 64, max_active), block (128).
extern "C" __global__ void __launch_bounds__(128)
    tf_ling_fitq2_moe_dn_c7_mma(const float* __restrict__ act_rot, const ling_fitq2::ExpertDesc* __restrict__ jobs,
                                const uint2* __restrict__ pairs, float* __restrict__ part_dn, int max_active,
                                int hidden, int inter) {
  using namespace ling_fitq2;
  const uint32_t blk_n = blockIdx.x;
  const uint32_t j = blockIdx.y;
  if ((hidden & 63) != 0 || (inter & 31) != 0 || (int)(blk_n * 64u) >= hidden || (int)j >= max_active) return;
  const ExpertDesc job = jobs[j];
  if (job.count == 0u) return;
  const uint8_t* wb = reinterpret_cast<const uint8_t*>(job.down_w);
  moe_c7_mma_body(wb, act_rot, pairs, part_dn, job.pair_offset, job.count, (uint32_t)hidden, (uint32_t)inter, blk_n,
                  false, 1u, 0u, threadIdx.x);
}
