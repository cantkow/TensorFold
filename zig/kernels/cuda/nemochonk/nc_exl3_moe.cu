// NemoChonk SM12.1 dead-neuron-pruned 4.0 bpw EXL3 (mcg) MoE kernels with native EP=2 support.
// Each rank holds local experts [e_lo, e_hi) in one contiguous slab of pair-repacked trellises with per-expert
// variable active_i / padded_i (multiple of 128), exact zero-masking beyond active_i, 0-ULP parity across M=1..16,
// and shared-memory double-buffered p64 Tensor Core MMA prefill.
#include "nc_common.cuh"
#include "../exl3_decode.cuh"
#include "../fitq2_lane.cuh"

using namespace tf_exl3;

struct NcExl3Expert {
  const uint8_t* w1_trellis; // pair-repacked [padded_i/32, L/16, 256B]
  const uint8_t* w2_trellis; // pair-repacked [L/32, padded_i/16, 256B]
  const half* w1_svh;        // [padded_i]
  const half* w2_suh;        // [padded_i]
  const half* w2_svh;        // [L]
  uint32_t active_i;         // exact live neuron count
  uint32_t padded_i;         // multiple of 128 (<= max_inter)
  uint64_t w1_n_stride;      // (L/16) * 256
  uint64_t w2_n_stride;      // (padded_i/16) * 256
};

struct NcExl3Bucket {
  uint32_t local_e; // expert - e_lo
  uint32_t offset;
  uint32_t count;
  uint32_t pad;
};

struct NcExl3MoeArgs {
  uint32_t rows;
  uint32_t latent;
  uint32_t max_inter;
  uint32_t experts;
  uint32_t topk;
  uint32_t e_lo;
  uint32_t e_count;
  float clamp_scale;
};

// Group active (row, slot) pairs belonging to local experts [e_lo, e_lo + e_count) into <=bmax buckets.
// Writes where[p] = local_pos (or 0xFFFFFFFFu if remote), bucket_pairs[local_pos] = p,
// bucket_count[0] = nb, bucket_count[1] = local_pairs.
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nc_xp_exl3_bucket(
    const uint32_t* __restrict__ tids,
    NcExl3Bucket* __restrict__ buckets,
    uint32_t* __restrict__ bucket_pairs,
    uint32_t* __restrict__ where,
    uint32_t* __restrict__ bucket_count,
    NcExl3MoeArgs a) {
  __shared__ uint32_t counts[512];
  __shared__ uint32_t cursors[512];
  __shared__ uint32_t sg_cnt[8];
  __shared__ uint32_t sg_bkt[8];

  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t ne = (a.e_count < 512u) ? a.e_count : 512u;
  const uint32_t pairs = a.rows * a.topk;

  for (uint32_t e = tid; e < 512u; e += 256u) counts[e] = 0u;
  __syncthreads();

  for (uint32_t p = tid; p < pairs; p += 256u) {
    const uint32_t e = tids[p];
    if (e >= a.e_lo && e < a.e_lo + ne) {
      atomicAdd(&counts[e - a.e_lo], 1u);
    }
  }
  __syncthreads();

  const uint32_t e0 = tid;
  const uint32_t e1 = tid + 256u;
  const uint32_t c0 = (e0 < ne) ? counts[e0] : 0u;
  const uint32_t c1 = (e1 < ne) ? counts[e1] : 0u;
  const uint32_t c_sum = c0 + c1;
  const uint32_t bmax = (a.rows > 16u) ? 64u : 16u;
  const uint32_t bsh = (a.rows > 16u) ? 6u : 4u;
  const uint32_t nb0 = (c0 + bmax - 1u) >> bsh;
  const uint32_t nb1 = (c1 + bmax - 1u) >> bsh;
  const uint32_t nb_sum = nb0 + nb1;

  const uint32_t pc = nc_warp_excl_scan_u32(c_sum, lane);
  const uint32_t pb = nc_warp_excl_scan_u32(nb_sum, lane);
  if (lane == 31u) {
    sg_cnt[sg] = pc + c_sum;
    sg_bkt[sg] = pb + nb_sum;
  }
  __syncthreads();

  if (sg == 0u) {
    const uint32_t tc = (lane < 8u) ? sg_cnt[lane] : 0u;
    const uint32_t tb = (lane < 8u) ? sg_bkt[lane] : 0u;
    const uint32_t pc_sg = nc_warp_excl_scan_u32(tc, lane);
    const uint32_t pb_sg = nc_warp_excl_scan_u32(tb, lane);
    if (lane < 8u) {
      sg_cnt[lane] = pc_sg;
      sg_bkt[lane] = pb_sg;
      if (lane == 7u) {
        bucket_count[0] = pb_sg + tb;
        bucket_count[1] = pc_sg + tc;
      }
    }
  }
  __syncthreads();

  const uint32_t off0 = sg_cnt[sg] + pc;
  const uint32_t bo0 = sg_bkt[sg] + pb;
  if (e0 < ne) {
    cursors[e0] = off0;
    uint32_t rem = c0, cur = off0, bi = bo0;
    while (rem > 0u) {
      const uint32_t take = (rem < bmax) ? rem : bmax;
      buckets[bi++] = { e0, cur, take, 0u };
      cur += take;
      rem -= take;
    }
  }
  if (e1 < ne) {
    const uint32_t off1 = off0 + c0;
    cursors[e1] = off1;
    uint32_t rem = c1, cur = off1, bi = bo0 + nb0;
    while (rem > 0u) {
      const uint32_t take = (rem < bmax) ? rem : bmax;
      buckets[bi++] = { e1, cur, take, 0u };
      cur += take;
      rem -= take;
    }
  }
  __syncthreads();

  for (uint32_t p = tid; p < pairs; p += 256u) {
    const uint32_t e = tids[p];
    if (e >= a.e_lo && e < a.e_lo + ne) {
      const uint32_t slot = atomicAdd(&cursors[e - a.e_lo], 1u);
      bucket_pairs[slot] = p;
      where[p] = slot;
    } else {
      where[p] = 0xFFFFFFFFu;
    }
  }
}

// Gather rotated FP16 lat_in [rows, L] into bucket-sorted X_sorted [local_pairs, L].
// Grid: ((rows*topk + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128) nc_xp_exl3_gather_x(
    const half* __restrict__ X_rot,
    const uint32_t* __restrict__ bucket_pairs,
    const uint32_t* __restrict__ bucket_count,
    half* __restrict__ X_sorted,
    NcExl3MoeArgs a) {
  const uint32_t pos = blockIdx.x * 4u + (threadIdx.x >> 5);
  const uint32_t lane = threadIdx.x & 31u;
  if (pos >= bucket_count[1]) return;
  const uint32_t src_row = bucket_pairs[pos] / a.topk;
  const uint32_t L8 = a.latent >> 3;
  const uint4* src = reinterpret_cast<const uint4*>(X_rot + static_cast<uint64_t>(src_row) * a.latent);
  uint4* dst = reinterpret_cast<uint4*>(X_sorted + static_cast<uint64_t>(pos) * a.latent);
  for (uint32_t d = lane; d < L8; d += 32u) dst[d] = __ldg(src + d);
}

// Fused W1 rot_out -> zero-mask (>= active_i) -> nc_clamped_relu2 -> W2 rot_in -> FP16 act_rot.
// Grid: ((max_inter/128 + 3)/4, rows*topk, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128) nc_xp_exl3_act_rot_in(
    const float* __restrict__ sums_w1,
    const NcExl3Expert* __restrict__ desc,
    const uint32_t* __restrict__ tids,
    const uint32_t* __restrict__ bucket_pairs,
    const uint32_t* __restrict__ bucket_count,
    half* __restrict__ act_rot,
    NcExl3MoeArgs a) {
  const uint32_t pos = blockIdx.y;
  const uint32_t blk = blockIdx.x * 4u + (threadIdx.x >> 5);
  const uint32_t lane = threadIdx.x & 31u;
  if (pos >= bucket_count[1]) return;
  const uint32_t pair = bucket_pairs[pos];
  const uint32_t e = tids[pair];
  if (e < a.e_lo || e >= a.e_lo + a.e_count) return;
  const NcExl3Expert* d = desc + (e - a.e_lo);
  const uint32_t base = blk * 128u;
  if (base >= d->padded_i) return;

  const uint32_t col = base + lane * 4u;
  const uint64_t row_off = static_cast<uint64_t>(pos) * a.max_inter;
  const float4 sv = *reinterpret_cast<const float4*>(sums_w1 + row_off + col);
  float v[4] = { sv.x, sv.y, sv.z, sv.w };
  fwht128(v, static_cast<int>(lane));

  const uint2 sv2 = __ldg(reinterpret_cast<const uint2*>(d->w1_svh + col));
  const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv2.x));
  const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv2.y));
  const uint2 su2 = __ldg(reinterpret_cast<const uint2*>(d->w2_suh + col));
  const float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&su2.x));
  const float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&su2.y));
  const float svh[4] = { s0.x, s0.y, s1.x, s1.y };
  const float suh[4] = { u0.x, u0.y, u1.x, u1.y };
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float act = 0.0f;
    if (col + static_cast<uint32_t>(j) < d->active_i) {
      const float x = nc_bf16_round((v[j] * HAD_SCALE) * svh[j]);
      act = nc_bf16_round(nc_clamped_relu2(x, a.clamp_scale));
    }
    v[j] = act * suh[j];
  }
  fwht128(v, static_cast<int>(lane));
  const half2 o0 = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
  const half2 o1 = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
  *reinterpret_cast<uint2*>(act_rot + row_off + col) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
}

// W2 rot_out -> * w2_svh -> BF16 xp_out[pos, L].
// Grid: ((latent/128 + 3)/4, rows*topk, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128) nc_xp_exl3_w2_out(
    const float* __restrict__ sums_w2,
    const NcExl3Expert* __restrict__ desc,
    const uint32_t* __restrict__ tids,
    const uint32_t* __restrict__ bucket_pairs,
    const uint32_t* __restrict__ bucket_count,
    __nv_bfloat16* __restrict__ xp_out,
    NcExl3MoeArgs a) {
  const uint32_t pos = blockIdx.y;
  const uint32_t blk = blockIdx.x * 4u + (threadIdx.x >> 5);
  const uint32_t lane = threadIdx.x & 31u;
  if (pos >= bucket_count[1] || blk * 128u >= a.latent) return;
  const uint32_t pair = bucket_pairs[pos];
  const uint32_t e = tids[pair];
  if (e < a.e_lo || e >= a.e_lo + a.e_count) return;
  const NcExl3Expert* d = desc + (e - a.e_lo);

  const uint32_t col = blk * 128u + lane * 4u;
  const uint64_t off = static_cast<uint64_t>(pos) * a.latent + col;
  const float4 sv = *reinterpret_cast<const float4*>(sums_w2 + off);
  float v[4] = { sv.x, sv.y, sv.z, sv.w };
  fwht128(v, static_cast<int>(lane));
  const uint2 sv2 = __ldg(reinterpret_cast<const uint2*>(d->w2_svh + col));
  const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv2.x));
  const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv2.y));
  const float4 out4 = make_float4(
      (v[0] * HAD_SCALE) * s0.x,
      (v[1] * HAD_SCALE) * s0.y,
      (v[2] * HAD_SCALE) * s1.x,
      (v[3] * HAD_SCALE) * s1.y);
  *reinterpret_cast<uint2*>(xp_out + off) = nc_pack_bf4(out4);
}

// Combine local routed expert outputs into FP32 lat_sum[row, L] (supports EP=2 where remote where[p]==0xFFFFFFFF).
// Vectorized 4xBF16 -> float4 stores with shared routing metadata (zero stack frame).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nc_xp_exl3_combine_local(
    const __nv_bfloat16* __restrict__ xp_out,
    const uint32_t* __restrict__ where,
    const float* __restrict__ tw,
    float* __restrict__ lat_sum,
    uint32_t rows,
    uint32_t latent,
    uint32_t topk) {
  __shared__ uint32_t s_wh[16];
  __shared__ float s_w[16];
  const uint32_t r = blockIdx.x;
  if (r >= rows) return;
  const uint32_t tid = threadIdx.x;
  if (tid < topk) {
    s_wh[tid] = where[r * topk + tid];
    s_w[tid] = tw[r * topk + tid];
  }
  __syncthreads();

  const uint32_t L4 = latent >> 2;
  float4* dst = reinterpret_cast<float4*>(lat_sum + static_cast<uint64_t>(r) * latent);
  for (uint32_t d4 = tid; d4 < L4; d4 += 256u) {
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t k = 0u; k < topk; ++k) {
      const uint32_t wh = s_wh[k];
      if (wh != 0xFFFFFFFFu) {
        const float wk = s_w[k];
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(xp_out + static_cast<uint64_t>(wh) * latent) + d4);
        const float4 xv = nc_bf16x4(raw);
        acc.x = fmaf(wk, xv.x, acc.x);
        acc.y = fmaf(wk, xv.y, acc.y);
        acc.z = fmaf(wk, xv.z, acc.z);
        acc.w = fmaf(wk, xv.w, acc.w);
      }
    }
    dst[d4] = acc;
  }
}

// Fused 128-col FWHT epilogue operating on smem `ep[MAX_R][132]` -> coalesced `act_rot` (IS_W1) or `xp_out` (!IS_W1).
template <bool IS_W1, uint32_t N_WARPS, uint32_t MAX_R>
__device__ __forceinline__ void nc_xp_exl3_fused_epilogue(
    const float (&ep)[MAX_R][132],
    const NcExl3Expert* __restrict__ d,
    void* __restrict__ out_ptr,
    uint32_t col0,
    uint32_t row_base,
    uint32_t r_cnt,
    uint32_t out_stride,
    float clamp_scale,
    uint32_t warp,
    uint32_t lane) {
  const uint32_t c_loc = lane * 4u;
  const uint32_t col = col0 + c_loc;
  if constexpr (IS_W1) {
    const uint2 sv2 = __ldg(reinterpret_cast<const uint2*>(d->w1_svh + col));
    const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv2.x));
    const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv2.y));
    const uint2 su2 = __ldg(reinterpret_cast<const uint2*>(d->w2_suh + col));
    const float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&su2.x));
    const float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&su2.y));
    const float svh[4] = { s0.x, s0.y, s1.x, s1.y };
    const float suh[4] = { u0.x, u0.y, u1.x, u1.y };
    const uint32_t active_i = d->active_i;
    half* dst_base = reinterpret_cast<half*>(out_ptr);
    for (uint32_t r = warp; r < r_cnt; r += N_WARPS) {
      float v[4] = { ep[r][c_loc], ep[r][c_loc + 1u], ep[r][c_loc + 2u], ep[r][c_loc + 3u] };
      fwht128(v, static_cast<int>(lane));
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float act = 0.0f;
        if (col + static_cast<uint32_t>(j) < active_i) {
          const float x = nc_bf16_round((v[j] * HAD_SCALE) * svh[j]);
          act = nc_bf16_round(nc_clamped_relu2(x, clamp_scale));
        }
        v[j] = act * suh[j];
      }
      fwht128(v, static_cast<int>(lane));
      const half2 o0 = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
      const half2 o1 = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
      *reinterpret_cast<uint2*>(dst_base + static_cast<uint64_t>(row_base + r) * out_stride + col) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
    }
  } else {
    const uint2 sv2 = __ldg(reinterpret_cast<const uint2*>(d->w2_svh + col));
    const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv2.x));
    const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv2.y));
    __nv_bfloat16* dst_base = reinterpret_cast<__nv_bfloat16*>(out_ptr);
    for (uint32_t r = warp; r < r_cnt; r += N_WARPS) {
      float v[4] = { ep[r][c_loc], ep[r][c_loc + 1u], ep[r][c_loc + 2u], ep[r][c_loc + 3u] };
      fwht128(v, static_cast<int>(lane));
      const float4 out4 = make_float4(
          (v[0] * HAD_SCALE) * s0.x,
          (v[1] * HAD_SCALE) * s0.y,
          (v[2] * HAD_SCALE) * s1.x,
          (v[3] * HAD_SCALE) * s1.y);
      *reinterpret_cast<uint2*>(dst_base + static_cast<uint64_t>(row_base + r) * out_stride + col) = nc_pack_bf4(out4);
    }
  }
}

// High-CTA (32 N-cols/CTA, SK=8, 256 threads) software-pipelined W1 & W2 decode GEMM (0-ULP identical across MAX_R=4, 8, 16!).
// Launches 4x more CTAs than 128-col (240 live CTAs = 5 full waves on 48 SMs for W1 at rows=1!), reads X_rot directly via bucket_pairs for W1!
template <int K2, bool IS_W1, uint32_t MAX_R>
__device__ __forceinline__ void nc_xp_exl3_sk8_impl(
    const half* __restrict__ X,
    const NcExl3Expert* __restrict__ desc,
    const NcExl3Bucket* __restrict__ buckets,
    const uint32_t* __restrict__ bucket_pairs,
    const uint32_t* __restrict__ bucket_count,
    float* __restrict__ sums,
    uint32_t x_stride,
    uint32_t out_stride,
    uint32_t latent,
    uint32_t topk) {
  constexpr uint32_t TILE_B = static_cast<uint32_t>(tile_words<K2>() * 4);
  constexpr uint32_t PAIR_B = TILE_B * 2u;
  constexpr Codebook CB = ((K2 & 1) != 0) ? CB_MUL1 : CB_MCG;
  __shared__ float part[8][MAX_R][32];
  const uint32_t bi = blockIdx.y;
  if (bi >= bucket_count[0]) return;
  const NcExl3Bucket b = buckets[bi];
  const NcExl3Expert* d = desc + b.local_e;
  const uint32_t w0 = blockIdx.x * 32u;
  const uint32_t n_limit = IS_W1 ? d->padded_i : latent;
  if (w0 >= n_limit) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;

  const uint32_t k_tiles = (IS_W1 ? latent : d->padded_i) >> 4;
  const uint32_t kt0 = (k_tiles * warp) / 8u;
  const uint32_t kt1 = (k_tiles * (warp + 1u)) / 8u;

  const bool live0 = g < b.count;
  const bool live1 = (MAX_R > 8u) && ((g + 8u) < b.count);
  const uint32_t r0_idx = live0 ? (IS_W1 ? (bucket_pairs[b.offset + g] / topk) : (b.offset + g)) : 0u;
  const uint32_t r1_idx = live1 ? (IS_W1 ? (bucket_pairs[b.offset + g + 8u] / topk) : (b.offset + g + 8u)) : 0u;
  const half* x0 = X + static_cast<uint64_t>(r0_idx) * x_stride + kt0 * 16u + 2u * t;
  const half* x1 = X + static_cast<uint64_t>(r1_idx) * x_stride + kt0 * 16u + 2u * t;
  const uint8_t* base_tr = IS_W1 ? d->w1_trellis : d->w2_trellis;
  const uint64_t n_stride = IS_W1 ? d->w1_n_stride : d->w2_n_stride;
  const uint8_t* r0 = base_tr + static_cast<uint64_t>(blockIdx.x) * n_stride + static_cast<uint64_t>(kt0) * PAIR_B;

  float d0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  float d1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  float d2[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  float d3[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

  if (kt0 < kt1) {
    uint32_t w_lo[lane_words<K2>()], w_hi[lane_words<K2>()];
    ldg_lane_words<K2>(reinterpret_cast<const uint32_t*>(r0), static_cast<int>(lane), w_lo);
    ldg_lane_words<K2>(reinterpret_cast<const uint32_t*>(r0 + TILE_B), static_cast<int>(lane), w_hi);
    r0 += PAIR_B;

    for (uint32_t kt = kt0; kt < kt1; ++kt) {
      uint32_t af[4];
      af[0] = live0 ? *reinterpret_cast<const uint32_t*>(x0) : 0u;
      af[1] = live1 ? *reinterpret_cast<const uint32_t*>(x1) : 0u;
      af[2] = live0 ? *reinterpret_cast<const uint32_t*>(x0 + 8u) : 0u;
      af[3] = live1 ? *reinterpret_cast<const uint32_t*>(x1 + 8u) : 0u;
      x0 += 16u;
      x1 += 16u;

      uint32_t nw_lo[lane_words<K2>()], nw_hi[lane_words<K2>()];
      if (kt + 1u < kt1) {
        ldg_lane_words<K2>(reinterpret_cast<const uint32_t*>(r0), static_cast<int>(lane), nw_lo);
        ldg_lane_words<K2>(reinterpret_cast<const uint32_t*>(r0 + TILE_B), static_cast<int>(lane), nw_hi);
        r0 += PAIR_B;
      }

      uint32_t b0[2], b1[2], b2[2], b3[2];
      decode_lane<K2, CB>(w_lo, static_cast<int>(lane), b0, b1);
      decode_lane<K2, CB>(w_hi, static_cast<int>(lane), b2, b3);
      mma16816(d0, af, b0);
      mma16816(d1, af, b1);
      mma16816(d2, af, b2);
      mma16816(d3, af, b3);

      if (kt + 1u < kt1) {
#pragma unroll
        for (int i = 0; i < lane_words<K2>(); ++i) { w_lo[i] = nw_lo[i]; w_hi[i] = nw_hi[i]; }
      }
    }
  }

  if (live0) {
    part[warp][g][0u + 2u * t] = d0[0];  part[warp][g][1u + 2u * t] = d0[1];
    part[warp][g][8u + 2u * t] = d1[0];  part[warp][g][9u + 2u * t] = d1[1];
    part[warp][g][16u + 2u * t] = d2[0]; part[warp][g][17u + 2u * t] = d2[1];
    part[warp][g][24u + 2u * t] = d3[0]; part[warp][g][25u + 2u * t] = d3[1];
  }
  if (live1) {
    part[warp][g + 8u][0u + 2u * t] = d0[2];  part[warp][g + 8u][1u + 2u * t] = d0[3];
    part[warp][g + 8u][8u + 2u * t] = d1[2];  part[warp][g + 8u][9u + 2u * t] = d1[3];
    part[warp][g + 8u][16u + 2u * t] = d2[2]; part[warp][g + 8u][17u + 2u * t] = d2[3];
    part[warp][g + 8u][24u + 2u * t] = d3[2]; part[warp][g + 8u][25u + 2u * t] = d3[3];
  }
  __syncthreads();

  for (uint32_t r = warp; r < b.count; r += 8u) {
    float v = part[0][r][lane];
#pragma unroll
    for (uint32_t s = 1u; s < 8u; ++s) v += part[s][r][lane];
    sums[static_cast<uint64_t>(b.offset + r) * out_stride + w0 + lane] = v;
  }
}

#define NC_XP_EXL3_W1_DEF(SYM, K2, MR) \
  extern "C" __global__ void __launch_bounds__(256) SYM( \
      const half* __restrict__ X, const NcExl3Expert* __restrict__ desc, const NcExl3Bucket* __restrict__ buckets, \
      const uint32_t* __restrict__ bucket_pairs, const uint32_t* __restrict__ bucket_count, float* __restrict__ sums, \
      NcExl3MoeArgs a) { \
    nc_xp_exl3_sk8_impl<K2, true, MR>(X, desc, buckets, bucket_pairs, bucket_count, sums, a.latent, a.max_inter, a.latent, a.topk); \
  }

NC_XP_EXL3_W1_DEF(nc_xp_exl3_w1_m4, 8, 4u)
NC_XP_EXL3_W1_DEF(nc_xp_exl3_w1_m8, 8, 8u)
NC_XP_EXL3_W1_DEF(nc_xp_exl3_w1_m16, 8, 16u)
NC_XP_EXL3_W1_DEF(nc_xp_exl3_k3p5_w1_m4, 7, 4u)
NC_XP_EXL3_W1_DEF(nc_xp_exl3_k3p5_w1_m8, 7, 8u)
NC_XP_EXL3_W1_DEF(nc_xp_exl3_k3p5_w1_m16, 7, 16u)
NC_XP_EXL3_W1_DEF(nc_xp_exl3_k3_w1_m4, 6, 4u)
NC_XP_EXL3_W1_DEF(nc_xp_exl3_k3_w1_m8, 6, 8u)
NC_XP_EXL3_W1_DEF(nc_xp_exl3_k3_w1_m16, 6, 16u)
NC_XP_EXL3_W1_DEF(nc_xp_exl3_k2p5_w1_m4, 5, 4u)
NC_XP_EXL3_W1_DEF(nc_xp_exl3_k2p5_w1_m8, 5, 8u)
NC_XP_EXL3_W1_DEF(nc_xp_exl3_k2p5_w1_m16, 5, 16u)

#define NC_XP_EXL3_W2_DEF(SYM, K2, MR) \
  extern "C" __global__ void __launch_bounds__(256) SYM( \
      const half* __restrict__ X, const NcExl3Expert* __restrict__ desc, const NcExl3Bucket* __restrict__ buckets, \
      const uint32_t* __restrict__ bucket_count, float* __restrict__ sums, NcExl3MoeArgs a) { \
    nc_xp_exl3_sk8_impl<K2, false, MR>(X, desc, buckets, nullptr, bucket_count, sums, a.max_inter, a.latent, a.latent, a.topk); \
  }

NC_XP_EXL3_W2_DEF(nc_xp_exl3_w2_m4, 8, 4u)
NC_XP_EXL3_W2_DEF(nc_xp_exl3_w2_m8, 8, 8u)
NC_XP_EXL3_W2_DEF(nc_xp_exl3_w2_m16, 8, 16u)
NC_XP_EXL3_W2_DEF(nc_xp_exl3_k3p5_w2_m4, 7, 4u)
NC_XP_EXL3_W2_DEF(nc_xp_exl3_k3p5_w2_m8, 7, 8u)
NC_XP_EXL3_W2_DEF(nc_xp_exl3_k3p5_w2_m16, 7, 16u)
NC_XP_EXL3_W2_DEF(nc_xp_exl3_k3_w2_m4, 6, 4u)
NC_XP_EXL3_W2_DEF(nc_xp_exl3_k3_w2_m8, 6, 8u)
NC_XP_EXL3_W2_DEF(nc_xp_exl3_k3_w2_m16, 6, 16u)
NC_XP_EXL3_W2_DEF(nc_xp_exl3_k2p5_w2_m4, 5, 4u)
NC_XP_EXL3_W2_DEF(nc_xp_exl3_k2p5_w2_m8, 5, 8u)
NC_XP_EXL3_W2_DEF(nc_xp_exl3_k2p5_w2_m16, 5, 16u)

// Fused L2-resident W2 FWHT128 + BF16 round + weighted EP-local combine -> FP32 lat_sum[rows, L] (eliminates xp_out!).
// Grid: (rows, latent / 128, 1), Block: (32, 1, 1).
extern "C" __global__ void __launch_bounds__(32) nc_xp_exl3_w2_out_combine(
    const float* __restrict__ sums_w2,
    const NcExl3Expert* __restrict__ desc,
    const uint32_t* __restrict__ tids,
    const uint32_t* __restrict__ where,
    const float* __restrict__ tw,
    float* __restrict__ lat_sum,
    NcExl3MoeArgs a) {
  const uint32_t r = blockIdx.x;
  const uint32_t blk = blockIdx.y;
  const uint32_t lane = threadIdx.x;
  if (r >= a.rows || blk * 128u >= a.latent) return;
  const uint32_t col = blk * 128u + lane * 4u;

  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const uint32_t base_p = r * a.topk;
  for (uint32_t k = 0u; k < a.topk; ++k) {
    const uint32_t wh = where[base_p + k];
    if (wh == 0xFFFFFFFFu) continue;
    const uint32_t e = tids[base_p + k];
    const NcExl3Expert* d = desc + (e - a.e_lo);
    const float wk = tw[base_p + k];
    const float4 sv = *reinterpret_cast<const float4*>(sums_w2 + static_cast<uint64_t>(wh) * a.latent + col);
    float v[4] = { sv.x, sv.y, sv.z, sv.w };
    fwht128(v, static_cast<int>(lane));
    const uint2 sv2 = __ldg(reinterpret_cast<const uint2*>(d->w2_svh + col));
    const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv2.x));
    const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv2.y));
    acc.x = fmaf(wk, nc_bf16_round((v[0] * HAD_SCALE) * s0.x), acc.x);
    acc.y = fmaf(wk, nc_bf16_round((v[1] * HAD_SCALE) * s0.y), acc.y);
    acc.z = fmaf(wk, nc_bf16_round((v[2] * HAD_SCALE) * s1.x), acc.z);
    acc.w = fmaf(wk, nc_bf16_round((v[3] * HAD_SCALE) * s1.y), acc.w);
  }
  *reinterpret_cast<float4*>(lat_sum + static_cast<uint64_t>(r) * a.latent + col) = acc;
}

// Fused Prefill grouped EXL3 Tensor Core MMA + FWHT128 Epilogue (bmax=64, 8 warps x 16 N-cols/warp = 128 cols/CTA!).
// Each warp decodes ONE unique 16x16 trellis sub-tile (ZERO duplicate trellis loads/decode ALU, 100% active warps for any b.count,
// 63-64 regs/thread = 4 CTAs/SM occupancy, and double-buffered k=32 sm_x + 1-stage trellis prefetch!).
template <int K2, bool IS_W1>
__device__ __forceinline__ void nc_xp_exl3_p64_fused_impl(
    const half* __restrict__ X,
    const NcExl3Expert* __restrict__ desc,
    const NcExl3Bucket* __restrict__ buckets,
    const uint32_t* __restrict__ bucket_count,
    void* __restrict__ out_ptr,
    uint32_t x_stride,
    uint32_t out_stride,
    uint32_t latent,
    float clamp_scale) {
  constexpr uint32_t TILE_B = static_cast<uint32_t>(tile_words<K2>() * 4);
  constexpr uint32_t PAIR_B = TILE_B * 2u;
  constexpr Codebook CB = ((K2 & 1) != 0) ? CB_MUL1 : CB_MCG;
  constexpr uint32_t XLD = 40u; // 32 + 8 pad => 0 bank conflicts & 16B-aligned uint4 loads!
  union SharedBuf {
    half sm_x[2][64 * XLD];
    float ep[16][132];
  };
  __shared__ SharedBuf sm;

  const uint32_t bi = blockIdx.y;
  if (bi >= bucket_count[0]) return;
  const NcExl3Bucket b = buckets[bi];
  const NcExl3Expert* d = desc + b.local_e;
  const uint32_t col0 = blockIdx.x * 128u;
  const uint32_t n_limit = IS_W1 ? d->padded_i : latent;
  if (col0 >= n_limit) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;
  const uint32_t tile_pair = blockIdx.x * 4u + (warp >> 1);
  const uint32_t sub_off = (warp & 1u) * TILE_B;

  const uint32_t k_tiles = (IS_W1 ? latent : d->padded_i) >> 4;
  const uint8_t* base_tr = IS_W1 ? d->w1_trellis : d->w2_trellis;
  const uint64_t n_stride = IS_W1 ? d->w1_n_stride : d->w2_n_stride;
  const uint8_t* r0 = base_tr + static_cast<uint64_t>(tile_pair) * n_stride + sub_off;

  const bool has_m1 = b.count > 16u;
  const bool has_m2 = b.count > 32u;
  const bool has_m3 = b.count > 48u;
  float c0[2][4], c1[2][4], c2[2][4], c3[2][4];
#pragma unroll
  for (int q = 0; q < 2; ++q) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      c0[q][e] = 0.0f; c1[q][e] = 0.0f; c2[q][e] = 0.0f; c3[q][e] = 0.0f;
    }
  }

  // All 256 threads load 64 rows * 32 halves = 2048 halves = 256 uint4s (1 uint4/thread, 2 k-tiles per barrier!).
  const uint32_t lr = tid >> 2;
  const uint32_t lc = (tid & 3u) << 3;
  const bool l_ok = lr < b.count;
  const half* x_src = X + static_cast<uint64_t>(b.offset + (l_ok ? lr : 0u)) * x_stride + lc;

  auto load_tile2 = [&](uint32_t buf, uint32_t kt2) {
    *reinterpret_cast<uint4*>(sm.sm_x[buf] + lr * XLD + lc) =
        l_ok ? __ldg(reinterpret_cast<const uint4*>(x_src + kt2 * 16u)) : make_uint4(0u, 0u, 0u, 0u);
  };

  if (k_tiles >= 2u) {
    load_tile2(0u, 0u);
    uint32_t w[lane_words<K2>()];
    ldg_lane_words<K2>(reinterpret_cast<const uint32_t*>(r0), static_cast<int>(lane), w);
    r0 += PAIR_B;
    __syncthreads();

    for (uint32_t kt2 = 0u; kt2 < k_tiles; kt2 += 2u) {
      const uint32_t cur = (kt2 >> 1) & 1u;
      const uint32_t nxt = cur ^ 1u;
      if (kt2 + 2u < k_tiles) load_tile2(nxt, kt2 + 2u);

#pragma unroll
      for (uint32_t sub = 0u; sub < 2u; ++sub) {
        uint32_t nw[lane_words<K2>()];
        const bool has_next = (kt2 + sub + 1u < k_tiles);
        if (has_next) {
          ldg_lane_words<K2>(reinterpret_cast<const uint32_t*>(r0), static_cast<int>(lane), nw);
          r0 += PAIR_B;
        }

        uint32_t b0[2], b1[2];
        decode_lane<K2, CB>(w, static_cast<int>(lane), b0, b1);

        const uint32_t k_off = sub * 16u;
        auto run_m = [&](uint32_t mb, float (&cc)[2][4]) {
          uint32_t af[4];
          af[0] = *reinterpret_cast<const uint32_t*>(sm.sm_x[cur] + (mb + g) * XLD + k_off + 2u * t);
          af[1] = *reinterpret_cast<const uint32_t*>(sm.sm_x[cur] + (mb + g + 8u) * XLD + k_off + 2u * t);
          af[2] = *reinterpret_cast<const uint32_t*>(sm.sm_x[cur] + (mb + g) * XLD + k_off + 8u + 2u * t);
          af[3] = *reinterpret_cast<const uint32_t*>(sm.sm_x[cur] + (mb + g + 8u) * XLD + k_off + 8u + 2u * t);
          mma16816(cc[0], af, b0);
          mma16816(cc[1], af, b1);
        };
        run_m(0u, c0);
        if (has_m1) run_m(16u, c1);
        if (has_m2) run_m(32u, c2);
        if (has_m3) run_m(48u, c3);

        if (has_next) {
#pragma unroll
          for (int i = 0; i < lane_words<K2>(); ++i) w[i] = nw[i];
        }
      }
      if (kt2 + 2u < k_tiles) __syncthreads();
    }
  }

  const uint32_t c_sub = warp * 16u + 2u * t;
  auto emit_strip = [&](uint32_t mb, uint32_t r_cnt, const float (&cc)[2][4]) {
    __syncthreads();
    if (g < r_cnt) {
      sm.ep[g][c_sub + 0u] = cc[0][0];  sm.ep[g][c_sub + 1u] = cc[0][1];
      sm.ep[g][c_sub + 8u] = cc[1][0];  sm.ep[g][c_sub + 9u] = cc[1][1];
    }
    if (g + 8u < r_cnt) {
      sm.ep[g + 8u][c_sub + 0u] = cc[0][2];  sm.ep[g + 8u][c_sub + 1u] = cc[0][3];
      sm.ep[g + 8u][c_sub + 8u] = cc[1][2];  sm.ep[g + 8u][c_sub + 9u] = cc[1][3];
    }
    __syncthreads();
    nc_xp_exl3_fused_epilogue<IS_W1, 8u, 16u>(sm.ep, d, out_ptr, col0, b.offset + mb, r_cnt, out_stride, clamp_scale, warp, lane);
  };

  emit_strip(0u, (b.count < 16u) ? b.count : 16u, c0);
  if (b.count > 16u) emit_strip(16u, (b.count - 16u < 16u) ? (b.count - 16u) : 16u, c1);
  if (b.count > 32u) emit_strip(32u, (b.count - 32u < 16u) ? (b.count - 32u) : 16u, c2);
  if (b.count > 48u) emit_strip(48u, b.count - 48u, c3);
}

#define NC_XP_EXL3_P64_W1(SYM, K2) \
  extern "C" __global__ void __launch_bounds__(256) SYM( \
      const half* __restrict__ X, const NcExl3Expert* __restrict__ desc, const NcExl3Bucket* __restrict__ buckets, \
      const uint32_t* __restrict__ bucket_count, half* __restrict__ act_rot, NcExl3MoeArgs a) { \
    nc_xp_exl3_p64_fused_impl<K2, true>(X, desc, buckets, bucket_count, act_rot, a.latent, a.max_inter, a.latent, a.clamp_scale); \
  }

#define NC_XP_EXL3_P64_W2(SYM, K2) \
  extern "C" __global__ void __launch_bounds__(256) SYM( \
      const half* __restrict__ X, const NcExl3Expert* __restrict__ desc, const NcExl3Bucket* __restrict__ buckets, \
      const uint32_t* __restrict__ bucket_count, __nv_bfloat16* __restrict__ xp_out, NcExl3MoeArgs a) { \
    nc_xp_exl3_p64_fused_impl<K2, false>(X, desc, buckets, bucket_count, xp_out, a.max_inter, a.latent, a.latent, a.clamp_scale); \
  }

NC_XP_EXL3_P64_W1(nc_xp_exl3_w1_p64, 8)
NC_XP_EXL3_P64_W2(nc_xp_exl3_w2_p64, 8)
NC_XP_EXL3_P64_W1(nc_xp_exl3_k3p5_w1_p64, 7)
NC_XP_EXL3_P64_W2(nc_xp_exl3_k3p5_w2_p64, 7)
NC_XP_EXL3_P64_W1(nc_xp_exl3_k3_w1_p64, 6)
NC_XP_EXL3_P64_W2(nc_xp_exl3_k3_w2_p64, 6)
NC_XP_EXL3_P64_W1(nc_xp_exl3_k2p5_w1_p64, 5)
NC_XP_EXL3_P64_W2(nc_xp_exl3_k2p5_w2_p64, 5)

// ---------------------------------------------------------------------------
// FITQ 2.0 (fq2p5: 2.5 bpw) dead-neuron-pruned MoE decode & prefill kernels.
// w1_svh / w2_svh store FP32 `sign_out * (s_row * unit)`.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void nc_xp_fq2_finish(float (&v)[4], int lane, const float* svh_f32_col) {
  const float4 s4 = __ldg(reinterpret_cast<const float4*>(svh_f32_col));
  const float s[4] = { s4.x, s4.y, s4.z, s4.w };
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], fabsf(s[j]));
  fwht128(v, lane);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] = __fmul_rn(__int_as_float(__float_as_int(HAD_SCALE) | (__float_as_int(s[j]) & 0x80000000)), v[j]);
  }
}

extern "C" __global__ void __launch_bounds__(128) nc_xp_fq2_act_rot_in(
    const float* __restrict__ sums_w1,
    const NcExl3Expert* __restrict__ desc,
    const uint32_t* __restrict__ tids,
    const uint32_t* __restrict__ bucket_pairs,
    const uint32_t* __restrict__ bucket_count,
    half* __restrict__ act_rot,
    NcExl3MoeArgs a) {
  const uint32_t pos = blockIdx.y;
  const uint32_t blk = blockIdx.x * 4u + (threadIdx.x >> 5);
  const uint32_t lane = threadIdx.x & 31u;
  if (pos >= bucket_count[1]) return;
  const uint32_t pair = bucket_pairs[pos];
  const uint32_t e = tids[pair];
  if (e < a.e_lo || e >= a.e_lo + a.e_count) return;
  const NcExl3Expert* d = desc + (e - a.e_lo);
  const uint32_t base = blk * 128u;
  if (base >= d->padded_i) return;

  const uint32_t col = base + lane * 4u;
  const uint64_t row_off = static_cast<uint64_t>(pos) * a.max_inter;
  const float4 sv = *reinterpret_cast<const float4*>(sums_w1 + row_off + col);
  float v[4] = { sv.x, sv.y, sv.z, sv.w };
  nc_xp_fq2_finish(v, static_cast<int>(lane), reinterpret_cast<const float*>(d->w1_svh) + col);

  const uint2 su2 = __ldg(reinterpret_cast<const uint2*>(d->w2_suh + col));
  const float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&su2.x));
  const float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&su2.y));
  const float suh[4] = { u0.x, u0.y, u1.x, u1.y };
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float act = 0.0f;
    if (col + static_cast<uint32_t>(j) < d->active_i) {
      const float x = nc_bf16_round(v[j]);
      act = nc_bf16_round(nc_clamped_relu2(x, a.clamp_scale));
    }
    v[j] = act * suh[j];
  }
  fwht128(v, static_cast<int>(lane));
  const half2 o0 = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
  const half2 o1 = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
  *reinterpret_cast<uint2*>(act_rot + row_off + col) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
}

extern "C" __global__ void __launch_bounds__(32) nc_xp_fq2_w2_out_combine(
    const float* __restrict__ sums_w2,
    const NcExl3Expert* __restrict__ desc,
    const uint32_t* __restrict__ tids,
    const uint32_t* __restrict__ where,
    const float* __restrict__ tw,
    float* __restrict__ lat_sum,
    NcExl3MoeArgs a) {
  const uint32_t r = blockIdx.x;
  const uint32_t blk = blockIdx.y;
  const uint32_t lane = threadIdx.x;
  if (r >= a.rows || blk * 128u >= a.latent) return;
  const uint32_t col = blk * 128u + lane * 4u;

  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const uint32_t base_p = r * a.topk;
  for (uint32_t k = 0u; k < a.topk; ++k) {
    const uint32_t wh = where[base_p + k];
    if (wh == 0xFFFFFFFFu) continue;
    const uint32_t e = tids[base_p + k];
    const NcExl3Expert* d = desc + (e - a.e_lo);
    const float wk = tw[base_p + k];
    const float4 sv = *reinterpret_cast<const float4*>(sums_w2 + static_cast<uint64_t>(wh) * a.latent + col);
    float v[4] = { sv.x, sv.y, sv.z, sv.w };
    nc_xp_fq2_finish(v, static_cast<int>(lane), reinterpret_cast<const float*>(d->w2_svh) + col);
    acc.x = fmaf(wk, nc_bf16_round(v[0]), acc.x);
    acc.y = fmaf(wk, nc_bf16_round(v[1]), acc.y);
    acc.z = fmaf(wk, nc_bf16_round(v[2]), acc.z);
    acc.w = fmaf(wk, nc_bf16_round(v[3]), acc.w);
  }
  *reinterpret_cast<float4*>(lat_sum + static_cast<uint64_t>(r) * a.latent + col) = acc;
}

template <class C, bool IS_W1, uint32_t MAX_R>
__device__ __forceinline__ void nc_xp_fq2_sk8_impl(
    const half* __restrict__ X,
    const NcExl3Expert* __restrict__ desc,
    const NcExl3Bucket* __restrict__ buckets,
    const uint32_t* __restrict__ bucket_pairs,
    const uint32_t* __restrict__ bucket_count,
    float* __restrict__ sums,
    uint32_t x_stride,
    uint32_t out_stride,
    uint32_t latent,
    uint32_t topk) {
  constexpr uint32_t TILE_B = static_cast<uint32_t>(C::WORDS * 4);
  constexpr uint32_t PAIR_B = TILE_B * 2u;
  __shared__ float part[8][MAX_R][32];
  const uint32_t bi = blockIdx.y;
  if (bi >= bucket_count[0]) return;
  const NcExl3Bucket b = buckets[bi];
  const NcExl3Expert* d = desc + b.local_e;
  const uint32_t n_dim = IS_W1 ? d->padded_i : latent;
  const uint32_t w0 = blockIdx.x * 32u;
  if (w0 >= n_dim) return;

  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t k_dim = IS_W1 ? latent : d->padded_i;
  const uint32_t k_tiles = k_dim >> 4;
  const uint32_t kt0 = (k_tiles * warp) / 8u;
  const uint32_t kt1 = (k_tiles * (warp + 1u)) / 8u;

  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;
  const bool live0 = (g < b.count);
  const bool live1 = (MAX_R > 8u) && ((g + 8u) < b.count);

  float d0[4] = {0.f, 0.f, 0.f, 0.f};
  float d1[4] = {0.f, 0.f, 0.f, 0.f};
  float d2[4] = {0.f, 0.f, 0.f, 0.f};
  float d3[4] = {0.f, 0.f, 0.f, 0.f};

  const uint8_t* base_tr = IS_W1 ? d->w1_trellis : d->w2_trellis;
  const uint64_t n_stride = IS_W1 ? d->w1_n_stride : d->w2_n_stride;
  const uint8_t* r0 = base_tr + static_cast<uint64_t>(blockIdx.x) * n_stride + static_cast<uint64_t>(kt0) * PAIR_B;

  const uint32_t xr0 = live0 ? (IS_W1 ? (bucket_pairs[b.offset + g] / topk) : (b.offset + g)) : 0u;
  const uint32_t xr1 = live1 ? (IS_W1 ? (bucket_pairs[b.offset + g + 8u] / topk) : (b.offset + g + 8u)) : 0u;
  const half* x0 = X + static_cast<uint64_t>(xr0) * x_stride + kt0 * 16u + 4u * t;
  const half* x1 = X + static_cast<uint64_t>(xr1) * x_stride + kt0 * 16u + 4u * t;

  auto load_tile = [&](const uint8_t* ptr, uint32_t (&w)[tf_fitq2::lane_words<C>()]) {
    const uint32_t* tp = reinterpret_cast<const uint32_t*>(ptr);
    tf_fitq2::read_pairs<C>([&](int p) { return __ldg(reinterpret_cast<const uint2*>(tp + p)); }, static_cast<int>(lane), w);
  };

  if (kt0 < kt1) {
    uint32_t w_lo[tf_fitq2::lane_words<C>()], w_hi[tf_fitq2::lane_words<C>()];
    load_tile(r0, w_lo);
    load_tile(r0 + TILE_B, w_hi);
    r0 += PAIR_B;

    for (uint32_t kt = kt0; kt < kt1; ++kt) {
      uint32_t af[4];
      af[0] = live0 ? *reinterpret_cast<const uint32_t*>(x0) : 0u;
      af[1] = live1 ? *reinterpret_cast<const uint32_t*>(x1) : 0u;
      af[2] = live0 ? *reinterpret_cast<const uint32_t*>(x0 + 2u) : 0u;
      af[3] = live1 ? *reinterpret_cast<const uint32_t*>(x1 + 2u) : 0u;
      x0 += 16u;
      x1 += 16u;

      uint32_t nw_lo[tf_fitq2::lane_words<C>()], nw_hi[tf_fitq2::lane_words<C>()];
      if (kt + 1u < kt1) {
        load_tile(r0, nw_lo);
        load_tile(r0 + TILE_B, nw_hi);
        r0 += PAIR_B;
      }

      uint32_t b0[2], b1[2], b2[2], b3[2];
      tf_fitq2::decode_lane<C>(w_lo, static_cast<int>(lane), b0, b1);
      tf_fitq2::decode_lane<C>(w_hi, static_cast<int>(lane), b2, b3);
      mma16816(d0, af, b0);
      mma16816(d1, af, b1);
      mma16816(d2, af, b2);
      mma16816(d3, af, b3);

      if (kt + 1u < kt1) {
#pragma unroll
        for (int i = 0; i < tf_fitq2::lane_words<C>(); ++i) { w_lo[i] = nw_lo[i]; w_hi[i] = nw_hi[i]; }
      }
    }
  }

  if (live0) {
    part[warp][g][0u + 2u * t] = d0[0]; part[warp][g][1u + 2u * t] = d0[1];
    part[warp][g][8u + 2u * t] = d1[0]; part[warp][g][9u + 2u * t] = d1[1];
    part[warp][g][16u + 2u * t] = d2[0]; part[warp][g][17u + 2u * t] = d2[1];
    part[warp][g][24u + 2u * t] = d3[0]; part[warp][g][25u + 2u * t] = d3[1];
  }
  if (live1) {
    part[warp][g + 8u][0u + 2u * t] = d0[2]; part[warp][g + 8u][1u + 2u * t] = d0[3];
    part[warp][g + 8u][8u + 2u * t] = d1[2]; part[warp][g + 8u][9u + 2u * t] = d1[3];
    part[warp][g + 8u][16u + 2u * t] = d2[2]; part[warp][g + 8u][17u + 2u * t] = d2[3];
    part[warp][g + 8u][24u + 2u * t] = d3[2]; part[warp][g + 8u][25u + 2u * t] = d3[3];
  }
  __syncthreads();

  for (uint32_t r = warp; r < b.count; r += 8u) {
    const float v = ((part[0][r][lane] + part[1][r][lane]) + (part[2][r][lane] + part[3][r][lane])) +
                    ((part[4][r][lane] + part[5][r][lane]) + (part[6][r][lane] + part[7][r][lane]));
    sums[static_cast<uint64_t>(b.offset + r) * out_stride + w0 + lane] = v;
  }
}

#define NC_XP_FQ2_W1_DEF(SYM, CODE_T, MR) \
  extern "C" __global__ void __launch_bounds__(256) SYM( \
      const half* __restrict__ X, const NcExl3Expert* __restrict__ desc, const NcExl3Bucket* __restrict__ buckets, \
      const uint32_t* __restrict__ bucket_pairs, const uint32_t* __restrict__ bucket_count, float* __restrict__ sums, \
      NcExl3MoeArgs a) { \
    nc_xp_fq2_sk8_impl<CODE_T, true, MR>(X, desc, buckets, bucket_pairs, bucket_count, sums, a.latent, a.max_inter, a.latent, a.topk); \
  }

#define NC_XP_FQ2_W2_DEF(SYM, CODE_T, MR) \
  extern "C" __global__ void __launch_bounds__(256) SYM( \
      const half* __restrict__ X, const NcExl3Expert* __restrict__ desc, const NcExl3Bucket* __restrict__ buckets, \
      const uint32_t* __restrict__ bucket_count, float* __restrict__ sums, NcExl3MoeArgs a) { \
    nc_xp_fq2_sk8_impl<CODE_T, false, MR>(X, desc, buckets, nullptr, bucket_count, sums, a.max_inter, a.latent, a.latent, a.topk); \
  }

NC_XP_FQ2_W1_DEF(nc_xp_fq2_k2p5_w1_m4, tf_fitq2::Fq2p5, 4u)
NC_XP_FQ2_W1_DEF(nc_xp_fq2_k2p5_w1_m8, tf_fitq2::Fq2p5, 8u)
NC_XP_FQ2_W1_DEF(nc_xp_fq2_k2p5_w1_m16, tf_fitq2::Fq2p5, 16u)
NC_XP_FQ2_W2_DEF(nc_xp_fq2_k2p5_w2_m4, tf_fitq2::Fq2p5, 4u)
NC_XP_FQ2_W2_DEF(nc_xp_fq2_k2p5_w2_m8, tf_fitq2::Fq2p5, 8u)
NC_XP_FQ2_W2_DEF(nc_xp_fq2_k2p5_w2_m16, tf_fitq2::Fq2p5, 16u)

template <bool IS_W1, uint32_t N_WARPS, uint32_t MAX_R>
__device__ __forceinline__ void nc_xp_fq2_fused_epilogue(
    const float (&ep)[MAX_R][132],
    const NcExl3Expert* __restrict__ d,
    void* __restrict__ out_ptr,
    uint32_t col0,
    uint32_t row_base,
    uint32_t r_cnt,
    uint32_t out_stride,
    float clamp_scale,
    uint32_t warp,
    uint32_t lane) {
  const uint32_t c_loc = lane * 4u;
  const uint32_t col = col0 + c_loc;
  if constexpr (IS_W1) {
    const float* svh_ptr = reinterpret_cast<const float*>(d->w1_svh) + col;
    const uint2 su2 = __ldg(reinterpret_cast<const uint2*>(d->w2_suh + col));
    const float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&su2.x));
    const float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&su2.y));
    const float suh[4] = { u0.x, u0.y, u1.x, u1.y };
    const uint32_t active_i = d->active_i;
    half* dst_base = reinterpret_cast<half*>(out_ptr);
    for (uint32_t r = warp; r < r_cnt; r += N_WARPS) {
      float v[4] = { ep[r][c_loc], ep[r][c_loc + 1u], ep[r][c_loc + 2u], ep[r][c_loc + 3u] };
      nc_xp_fq2_finish(v, static_cast<int>(lane), svh_ptr);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float act = 0.0f;
        if (col + static_cast<uint32_t>(j) < active_i) {
          const float x = nc_bf16_round(v[j]);
          act = nc_bf16_round(nc_clamped_relu2(x, clamp_scale));
        }
        v[j] = act * suh[j];
      }
      fwht128(v, static_cast<int>(lane));
      const half2 o0 = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
      const half2 o1 = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
      *reinterpret_cast<uint2*>(dst_base + static_cast<uint64_t>(row_base + r) * out_stride + col) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
    }
  } else {
    const float* svh_ptr = reinterpret_cast<const float*>(d->w2_svh) + col;
    __nv_bfloat16* dst_base = reinterpret_cast<__nv_bfloat16*>(out_ptr);
    for (uint32_t r = warp; r < r_cnt; r += N_WARPS) {
      float v[4] = { ep[r][c_loc], ep[r][c_loc + 1u], ep[r][c_loc + 2u], ep[r][c_loc + 3u] };
      nc_xp_fq2_finish(v, static_cast<int>(lane), svh_ptr);
      const float4 out4 = make_float4(v[0], v[1], v[2], v[3]);
      *reinterpret_cast<uint2*>(dst_base + static_cast<uint64_t>(row_base + r) * out_stride + col) = nc_pack_bf4(out4);
    }
  }
}

template <class C, bool IS_W1>
__device__ __forceinline__ void nc_xp_fq2_p64_fused_impl(
    const half* __restrict__ X,
    const NcExl3Expert* __restrict__ desc,
    const NcExl3Bucket* __restrict__ buckets,
    const uint32_t* __restrict__ bucket_count,
    void* __restrict__ out_ptr,
    uint32_t x_stride,
    uint32_t out_stride,
    uint32_t latent,
    float clamp_scale) {
  constexpr uint32_t TILE_B = static_cast<uint32_t>(C::WORDS * 4);
  constexpr uint32_t PAIR_B = TILE_B * 2u;
  constexpr uint32_t XLD = 40u;
  union SharedBuf {
    half sm_x[2][64 * XLD];
    float ep[16][132];
  };
  __shared__ SharedBuf sm;

  const uint32_t bi = blockIdx.y;
  if (bi >= bucket_count[0]) return;
  const NcExl3Bucket b = buckets[bi];
  const NcExl3Expert* d = desc + b.local_e;
  const uint32_t n_dim = IS_W1 ? d->padded_i : latent;
  const uint32_t col0 = blockIdx.x * 128u;
  if (col0 >= n_dim) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;

  const uint32_t k_dim = IS_W1 ? latent : d->padded_i;
  const uint32_t k_tiles = k_dim >> 4;
  const uint32_t tile_pair = blockIdx.x * 4u + (warp >> 1);
  const uint32_t sub_off = (warp & 1u) * TILE_B;
  const uint8_t* base_tr = IS_W1 ? d->w1_trellis : d->w2_trellis;
  const uint64_t n_stride = IS_W1 ? d->w1_n_stride : d->w2_n_stride;
  const uint8_t* r0 = base_tr + static_cast<uint64_t>(tile_pair) * n_stride + sub_off;

  const bool has_m1 = b.count > 16u;
  const bool has_m2 = b.count > 32u;
  const bool has_m3 = b.count > 48u;
  float c0[2][4], c1[2][4], c2[2][4], c3[2][4];
#pragma unroll
  for (int q = 0; q < 2; ++q) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      c0[q][e] = 0.0f; c1[q][e] = 0.0f; c2[q][e] = 0.0f; c3[q][e] = 0.0f;
    }
  }

  const uint32_t lr = tid >> 2;
  const uint32_t lc = (tid & 3u) << 3;
  const bool l_ok = lr < b.count;
  const half* x_src = X + static_cast<uint64_t>(b.offset + (l_ok ? lr : 0u)) * x_stride + lc;

  auto load_tile2 = [&](uint32_t buf, uint32_t kt2) {
    *reinterpret_cast<uint4*>(sm.sm_x[buf] + lr * XLD + lc) =
        l_ok ? __ldg(reinterpret_cast<const uint4*>(x_src + kt2 * 16u)) : make_uint4(0u, 0u, 0u, 0u);
  };
  auto load_w = [&](const uint8_t* ptr, uint32_t (&w)[tf_fitq2::lane_words<C>()]) {
    const uint32_t* tp = reinterpret_cast<const uint32_t*>(ptr);
    tf_fitq2::read_pairs<C>([&](int p) { return __ldg(reinterpret_cast<const uint2*>(tp + p)); }, static_cast<int>(lane), w);
  };

  if (k_tiles >= 2u) {
    load_tile2(0u, 0u);
    uint32_t w[tf_fitq2::lane_words<C>()];
    load_w(r0, w);
    r0 += PAIR_B;
    __syncthreads();

    for (uint32_t kt2 = 0u; kt2 < k_tiles; kt2 += 2u) {
      const uint32_t cur = (kt2 >> 1) & 1u;
      const uint32_t nxt = cur ^ 1u;
      if (kt2 + 2u < k_tiles) load_tile2(nxt, kt2 + 2u);

#pragma unroll
      for (uint32_t sub = 0u; sub < 2u; ++sub) {
        uint32_t nw[tf_fitq2::lane_words<C>()];
        const bool has_next = (kt2 + sub + 1u < k_tiles);
        if (has_next) {
          load_w(r0, nw);
          r0 += PAIR_B;
        }

        uint32_t b0[2], b1[2];
        tf_fitq2::decode_lane<C>(w, static_cast<int>(lane), b0, b1);

        const uint32_t k_off = sub * 16u;
        auto run_m = [&](uint32_t mb, float (&cc)[2][4]) {
          uint32_t af[4];
          af[0] = *reinterpret_cast<const uint32_t*>(sm.sm_x[cur] + (mb + g) * XLD + k_off + 4u * t);
          af[1] = *reinterpret_cast<const uint32_t*>(sm.sm_x[cur] + (mb + g + 8u) * XLD + k_off + 4u * t);
          af[2] = *reinterpret_cast<const uint32_t*>(sm.sm_x[cur] + (mb + g) * XLD + k_off + 4u * t + 2u);
          af[3] = *reinterpret_cast<const uint32_t*>(sm.sm_x[cur] + (mb + g + 8u) * XLD + k_off + 4u * t + 2u);
          mma16816(cc[0], af, b0);
          mma16816(cc[1], af, b1);
        };
        run_m(0u, c0);
        if (has_m1) run_m(16u, c1);
        if (has_m2) run_m(32u, c2);
        if (has_m3) run_m(48u, c3);

        if (has_next) {
#pragma unroll
          for (int i = 0; i < tf_fitq2::lane_words<C>(); ++i) w[i] = nw[i];
        }
      }
      if (kt2 + 2u < k_tiles) __syncthreads();
    }
  }

  const uint32_t c_sub = warp * 16u + 2u * t;
  auto emit_strip = [&](uint32_t mb, uint32_t r_cnt, const float (&cc)[2][4]) {
    __syncthreads();
    if (g < r_cnt) {
      sm.ep[g][c_sub + 0u] = cc[0][0];  sm.ep[g][c_sub + 1u] = cc[0][1];
      sm.ep[g][c_sub + 8u] = cc[1][0];  sm.ep[g][c_sub + 9u] = cc[1][1];
    }
    if (g + 8u < r_cnt) {
      sm.ep[g + 8u][c_sub + 0u] = cc[0][2];  sm.ep[g + 8u][c_sub + 1u] = cc[0][3];
      sm.ep[g + 8u][c_sub + 8u] = cc[1][2];  sm.ep[g + 8u][c_sub + 9u] = cc[1][3];
    }
    __syncthreads();
    nc_xp_fq2_fused_epilogue<IS_W1, 8u, 16u>(sm.ep, d, out_ptr, col0, b.offset + mb, r_cnt, out_stride, clamp_scale, warp, lane);
  };

  emit_strip(0u, (b.count < 16u) ? b.count : 16u, c0);
  if (b.count > 16u) emit_strip(16u, (b.count - 16u < 16u) ? (b.count - 16u) : 16u, c1);
  if (b.count > 32u) emit_strip(32u, (b.count - 32u < 16u) ? (b.count - 32u) : 16u, c2);
  if (b.count > 48u) emit_strip(48u, b.count - 48u, c3);
}

extern "C" __global__ void __launch_bounds__(256) nc_xp_fq2_k2p5_w1_p64(
    const half* __restrict__ X, const NcExl3Expert* __restrict__ desc, const NcExl3Bucket* __restrict__ buckets,
    const uint32_t* __restrict__ bucket_count, half* __restrict__ act_rot, NcExl3MoeArgs a) {
  nc_xp_fq2_p64_fused_impl<tf_fitq2::Fq2p5, true>(X, desc, buckets, bucket_count, act_rot, a.latent, a.max_inter, a.latent, a.clamp_scale);
}

extern "C" __global__ void __launch_bounds__(256) nc_xp_fq2_k2p5_w2_p64(
    const half* __restrict__ X, const NcExl3Expert* __restrict__ desc, const NcExl3Bucket* __restrict__ buckets,
    const uint32_t* __restrict__ bucket_count, __nv_bfloat16* __restrict__ xp_out, NcExl3MoeArgs a) {
  nc_xp_fq2_p64_fused_impl<tf_fitq2::Fq2p5, false>(X, desc, buckets, bucket_count, xp_out, a.max_inter, a.latent, a.latent, a.clamp_scale);
}
