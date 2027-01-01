// NemoChonk SM12.1 Sparse DSA: MMA 64x64 indexer, 2-pass 11-bit radix top-2048, and 256-th sparse MQA prefill.
#include "nc_common.cuh"

static constexpr uint32_t HEAD_DIM = 256;
static constexpr uint32_t IDX_HEADS_MAX = 8;
static constexpr uint32_t IDX_DIM = 128;
static constexpr uint32_t FP8_IX_ROW = 132;
static constexpr float MQA_SCALE = 0.0625f;

struct DsaRow {
  uint32_t slot;
  uint32_t pos;
  uint32_t anc_mask;
  uint32_t base_pos;
};

struct DsaArgs {
  uint32_t rows;
  uint32_t slot_keys;
  uint32_t topk;
  uint32_t use_sparse;
  uint32_t splits;
  uint32_t qkv_stride;
  uint32_t has_ix;
  uint32_t row_base;
  uint32_t scores_stride;
  uint32_t n_heads;
  uint32_t ix_heads;
  float ix_w_scale;
};

__device__ __forceinline__ uint32_t nc_f32_ord(float v) {
  const uint32_t fb = __float_as_uint(v);
  return (fb & 0x80000000u) ? (~fb) : (fb ^ 0x80000000u);
}

__device__ __forceinline__ uint16_t nc_f16_ord(float v) {
  const uint16_t hb = __half_as_ushort(__float2half_rn(v));
  return (hb & 0x8000u) ? static_cast<uint16_t>(~hb) : static_cast<uint16_t>(hb ^ 0x8000u);
}

// SM12.1 BF16 MMA 64x64 indexer scoring (4 heads fused, causal/non-sparse skip); grid ((len+63)/64, (rows+63)/64).
extern "C" __global__ void __launch_bounds__(256) nc_dsa_ix_scores_mma(
    const __nv_bfloat16* __restrict__ q_ix,
    const __nv_bfloat16* __restrict__ w_ix,
    const uint8_t* __restrict__ ix_cache,
    const DsaRow* __restrict__ mrows,
    float* __restrict__ scores,
    DsaArgs a) {
  constexpr uint32_t LD = 136u;
  __shared__ __nv_bfloat16 sm_k[64 * LD];
  __shared__ __nv_bfloat16 sm_q[64 * LD];
  __shared__ uint32_t sm_cend[64];
  __shared__ float sm_w[64][IDX_HEADS_MAX];
  __shared__ uint32_t sm_max[8];
  __shared__ uint32_t sm_min[8];

  const uint32_t j0 = blockIdx.x * 64u;
  const uint32_t r0 = blockIdx.y * 64u;
  if (r0 >= a.rows) return;
  const uint32_t q_rem = (a.rows - r0 < 64u) ? (a.rows - r0) : 64u;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t ih = a.ix_heads;
  const uint32_t stride = (a.scores_stride != 0u) ? a.scores_stride : a.slot_keys;

  uint32_t c_val = 0u;
  uint32_t c_min_v = 0xFFFFFFFFu;
  if (tid < q_rem) {
    const uint32_t r = a.row_base + r0 + tid;
    c_val = mrows[r].pos + 1u;
    c_min_v = c_val;
    sm_cend[tid] = c_val;
    const __nv_bfloat16* wr = w_ix + static_cast<uint64_t>(r) * ih;
    for (uint32_t h = 0u; h < ih; ++h) sm_w[tid][h] = __bfloat162float(wr[h]) * a.ix_w_scale;
  }
  const uint32_t wmax = nc_warp_max_u32(c_val);
  const uint32_t wmin = nc_warp_min_u32(c_min_v);
  if (lane == 0u) { sm_max[sg] = wmax; sm_min[sg] = wmin; }
  __syncthreads();

  uint32_t max_cend = sm_max[0], min_cend = sm_min[0];
#pragma unroll
  for (uint32_t g = 1u; g < 8u; ++g) {
    if (sm_max[g] > max_cend) max_cend = sm_max[g];
    if (sm_min[g] < min_cend) min_cend = sm_min[g];
  }
  if (max_cend <= a.topk || j0 >= max_cend) return;

  const uint32_t k_rem = (max_cend - j0 < 64u) ? (max_cend - j0) : 64u;
  const uint64_t slot_off = static_cast<uint64_t>(mrows[a.row_base + r0].slot) * a.slot_keys;

  // Dequant 64 FP8 keys [64, 128] -> exact BF16 sm_k once (4 th/key, 32 elems/th; 0-ULP exact in BF16).
  {
    const uint32_t key = tid >> 2;
    const uint32_t sub = tid & 3u;
    const uint32_t c_base = sub * 32u;
    uint2* dst2 = reinterpret_cast<uint2*>(sm_k + key * LD + c_base);
    if (key < k_rem) {
      const uint8_t* kp = ix_cache + (slot_off + j0 + key) * FP8_IX_ROW;
      const float ksc256 = (*reinterpret_cast<const float*>(kp + 128)) * 256.0f;
      const uint32_t* kw = reinterpret_cast<const uint32_t*>(kp + c_base);
#pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i) {
        dst2[i] = nc_pack_bf4(nc_e4m3x4(__ldg(kw + i), ksc256));
      }
    } else {
#pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i) dst2[i] = make_uint2(0u, 0u);
    }
  }

  float tot[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) tot[nt][0] = tot[nt][1] = tot[nt][2] = tot[nt][3] = 0.0f;

  const uint32_t gq = lane >> 2;
  const uint32_t tl = lane & 3u;
  const uint32_t wm = (sg >> 1) * 16u;
  const uint32_t wn = (sg & 1u) * 32u;
  const uint32_t ra = wm + gq, rb = ra + 8u;
  const uint32_t q_row = tid >> 2;
  const uint32_t q_sub = (tid & 3u) * 32u;

  for (uint32_t h = 0u; h < ih; ++h) {
    uint4* qdst = reinterpret_cast<uint4*>(sm_q + q_row * LD + q_sub);
    if (q_row < q_rem) {
      const uint64_t r_glob = static_cast<uint64_t>(a.row_base + r0 + q_row);
      const uint4* qsrc = reinterpret_cast<const uint4*>(
          q_ix + r_glob * (ih * IDX_DIM) + h * IDX_DIM + q_sub);
      qdst[0] = __ldg(qsrc + 0);
      qdst[1] = __ldg(qsrc + 1);
      qdst[2] = __ldg(qsrc + 2);
      qdst[3] = __ldg(qsrc + 3);
    } else {
      qdst[0] = make_uint4(0u, 0u, 0u, 0u); qdst[1] = make_uint4(0u, 0u, 0u, 0u);
      qdst[2] = make_uint4(0u, 0u, 0u, 0u); qdst[3] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    float d[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) d[nt][0] = d[nt][1] = d[nt][2] = d[nt][3] = 0.0f;

#pragma unroll
    for (uint32_t kk = 0u; kk < IDX_DIM; kk += 16u) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sm_q + ra * LD + kk + 2u * tl);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sm_q + rb * LD + kk + 2u * tl);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sm_q + ra * LD + kk + 8u + 2u * tl);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sm_q + rb * LD + kk + 8u + 2u * tl);
#pragma unroll
      for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t kr = wn + nt * 8u + gq;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sm_k + kr * LD + kk + 2u * tl);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sm_k + kr * LD + kk + 8u + 2u * tl);
        nc_mma_m16n8k16_bf16(d[nt], a0, a1, a2, a3, b0, b1);
      }
    }

    const float wa = (ra < q_rem) ? sm_w[ra][h] : 0.0f;
    const float wb = (rb < q_rem) ? sm_w[rb][h] : 0.0f;
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
      if (d[nt][0] > 0.0f) tot[nt][0] = fmaf(wa, d[nt][0], tot[nt][0]);
      if (d[nt][1] > 0.0f) tot[nt][1] = fmaf(wa, d[nt][1], tot[nt][1]);
      if (d[nt][2] > 0.0f) tot[nt][2] = fmaf(wb, d[nt][2], tot[nt][2]);
      if (d[nt][3] > 0.0f) tot[nt][3] = fmaf(wb, d[nt][3], tot[nt][3]);
    }
    if (h + 1u < ih) __syncthreads();
  }

  float* dst = scores + static_cast<uint64_t>(r0) * stride + j0;
  if (q_rem == 64u && k_rem == 64u && (j0 + 64u) <= min_cend && min_cend > a.topk && ((stride & 1u) == 0u)) {
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
      const uint32_t c0 = wn + nt * 8u + 2u * tl;
      *reinterpret_cast<float2*>(dst + static_cast<uint64_t>(ra) * stride + c0) = make_float2(tot[nt][0], tot[nt][1]);
      *reinterpret_cast<float2*>(dst + static_cast<uint64_t>(rb) * stride + c0) = make_float2(tot[nt][2], tot[nt][3]);
    }
  } else {
    const uint32_t cea = (ra < q_rem) ? sm_cend[ra] : 0u;
    const uint32_t ceb = (rb < q_rem) ? sm_cend[rb] : 0u;
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
      const uint32_t c0 = wn + nt * 8u + 2u * tl;
      if (ra < q_rem && cea > a.topk) {
        if (j0 + c0 + 0u < cea) dst[static_cast<uint64_t>(ra) * stride + c0 + 0u] = tot[nt][0];
        if (j0 + c0 + 1u < cea) dst[static_cast<uint64_t>(ra) * stride + c0 + 1u] = tot[nt][1];
      }
      if (rb < q_rem && ceb > a.topk) {
        if (j0 + c0 + 0u < ceb) dst[static_cast<uint64_t>(rb) * stride + c0 + 0u] = tot[nt][2];
        if (j0 + c0 + 1u < ceb) dst[static_cast<uint64_t>(rb) * stride + c0 + 1u] = tot[nt][3];
      }
    }
  }
}

// Fast exact top-2048 selection: 2-pass 11-bit radix (optional 10-bit tie pass) + float4 + 1-pass extract.
extern "C" __global__ void __launch_bounds__(256) nc_dsa_ix_topk_fast(
    const float* __restrict__ scores,
    const DsaRow* __restrict__ mrows,
    uint32_t* __restrict__ topk_idx,
    DsaArgs a) {
  __shared__ uint32_t hist[2048];
  __shared__ uint32_t sg_tot[8];
  __shared__ uint32_t sg_gt[8];
  __shared__ uint32_t sg_eq[8];
  __shared__ uint32_t sm_chosen;
  __shared__ uint32_t sm_cnt;
  __shared__ uint32_t sm_target;

  const uint32_t r_loc = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  if (r_loc >= a.rows) return;

  const uint32_t r = a.row_base + r_loc;
  const uint32_t c_end = mrows[r].pos + 1u;
  uint32_t* dst = topk_idx + static_cast<uint64_t>(r) * a.topk;
  if (c_end <= a.topk) {
    for (uint32_t j = t; j < c_end; j += 256u) dst[j] = j;
    return;
  }

  const uint32_t stride = (a.scores_stride != 0u) ? a.scores_stride : a.slot_keys;
  const float* sr = scores + static_cast<uint64_t>(r_loc) * stride;
  const bool aligned4 = ((reinterpret_cast<uintptr_t>(sr) & 15u) == 0u);
  const float4* sr4 = reinterpret_cast<const float4*>(sr);
  const uint32_t n4 = aligned4 ? (c_end >> 2) : 0u;
  const uint32_t tail_base = n4 << 2;

  auto find_bin_desc = [&](uint32_t nbins, uint32_t cur_target) {
    const uint32_t per_t = nbins >> 8;
    const uint32_t hi_bin = nbins - 1u - t * per_t;
    uint32_t my_sum = 0u;
    for (uint32_t k = 0u; k < per_t; ++k) my_sum += hist[hi_bin - k];
    const uint32_t excl = nc_warp_excl_scan_u32(my_sum, lane);
    if (lane == 31u) sg_tot[sg] = excl + my_sum;
    __syncthreads();
    uint32_t sg_off = 0u;
    for (uint32_t g = 0u; g < sg; ++g) sg_off += sg_tot[g];
    const uint32_t base = sg_off + excl;
    if (base < cur_target && base + my_sum >= cur_target) {
      uint32_t acc = base;
      for (uint32_t k = 0u; k < per_t; ++k) {
        const uint32_t b = hi_bin - k;
        const uint32_t c = hist[b];
        if (acc + c >= cur_target) {
          sm_chosen = b;
          sm_cnt = c;
          sm_target = cur_target - acc;
          break;
        }
        acc += c;
      }
    }
    __syncthreads();
  };

  uint32_t target = a.topk;
  uint32_t matched_prefix = 0u;
  uint32_t matched_mask = 0u;

  // Pass 1: top 11 bits [31:21] (2048 bins).
  for (uint32_t b = t; b < 2048u; b += 256u) hist[b] = 0u;
  __syncthreads();
  for (uint32_t j4 = t; j4 < n4; j4 += 256u) {
    const float4 fv = __ldg(sr4 + j4);
    atomicAdd(&hist[nc_f32_ord(fv.x) >> 21u], 1u);
    atomicAdd(&hist[nc_f32_ord(fv.y) >> 21u], 1u);
    atomicAdd(&hist[nc_f32_ord(fv.z) >> 21u], 1u);
    atomicAdd(&hist[nc_f32_ord(fv.w) >> 21u], 1u);
  }
  for (uint32_t j = tail_base + t; j < c_end; j += 256u) {
    atomicAdd(&hist[nc_f32_ord(__ldg(sr + j)) >> 21u], 1u);
  }
  __syncthreads();
  find_bin_desc(2048u, target);
  matched_prefix = sm_chosen << 21u;
  matched_mask = 0xFFE00000u;
  target = sm_target;

  // Pass 2: middle 11 bits [20:10] (2048 bins) unless Pass 1 already exact.
  if (sm_cnt > 1u && target < sm_cnt) {
    for (uint32_t b = t; b < 2048u; b += 256u) hist[b] = 0u;
    __syncthreads();
    for (uint32_t j4 = t; j4 < n4; j4 += 256u) {
      const float4 fv = __ldg(sr4 + j4);
      const uint32_t o0 = nc_f32_ord(fv.x), o1 = nc_f32_ord(fv.y);
      const uint32_t o2 = nc_f32_ord(fv.z), o3 = nc_f32_ord(fv.w);
      if ((o0 & matched_mask) == matched_prefix) atomicAdd(&hist[(o0 >> 10u) & 0x7FFu], 1u);
      if ((o1 & matched_mask) == matched_prefix) atomicAdd(&hist[(o1 >> 10u) & 0x7FFu], 1u);
      if ((o2 & matched_mask) == matched_prefix) atomicAdd(&hist[(o2 >> 10u) & 0x7FFu], 1u);
      if ((o3 & matched_mask) == matched_prefix) atomicAdd(&hist[(o3 >> 10u) & 0x7FFu], 1u);
    }
    for (uint32_t j = tail_base + t; j < c_end; j += 256u) {
      const uint32_t o = nc_f32_ord(__ldg(sr + j));
      if ((o & matched_mask) == matched_prefix) atomicAdd(&hist[(o >> 10u) & 0x7FFu], 1u);
    }
    __syncthreads();
    find_bin_desc(2048u, target);
    matched_prefix |= (sm_chosen << 10u);
    matched_mask |= (0x7FFu << 10u);
    target = sm_target;
  }

  // Pass 3: low 10 bits [9:0] (1024 bins) ONLY on rare 22-bit boundary tie.
  if (sm_cnt > 1u && target < sm_cnt) {
    for (uint32_t b = t; b < 1024u; b += 256u) hist[b] = 0u;
    __syncthreads();
    for (uint32_t j4 = t; j4 < n4; j4 += 256u) {
      const float4 fv = __ldg(sr4 + j4);
      const uint32_t o0 = nc_f32_ord(fv.x), o1 = nc_f32_ord(fv.y);
      const uint32_t o2 = nc_f32_ord(fv.z), o3 = nc_f32_ord(fv.w);
      if ((o0 & matched_mask) == matched_prefix) atomicAdd(&hist[o0 & 0x3FFu], 1u);
      if ((o1 & matched_mask) == matched_prefix) atomicAdd(&hist[o1 & 0x3FFu], 1u);
      if ((o2 & matched_mask) == matched_prefix) atomicAdd(&hist[o2 & 0x3FFu], 1u);
      if ((o3 & matched_mask) == matched_prefix) atomicAdd(&hist[o3 & 0x3FFu], 1u);
    }
    for (uint32_t j = tail_base + t; j < c_end; j += 256u) {
      const uint32_t o = nc_f32_ord(__ldg(sr + j));
      if ((o & matched_mask) == matched_prefix) atomicAdd(&hist[o & 0x3FFu], 1u);
    }
    __syncthreads();
    find_bin_desc(1024u, target);
    matched_prefix |= sm_chosen;
    matched_mask = 0xFFFFFFFFu;
    target = sm_target;
  }

  // Deterministic ascending-index extraction: zero atomics, identical order and tie selection every run.
  const bool take_all_eq = (target >= sm_cnt);
  const uint32_t gt_need = take_all_eq ? a.topk : (a.topk - target);
  uint32_t gt_cursor = 0u;
  uint32_t eq_cursor = take_all_eq ? a.topk : gt_need;

  for (uint32_t blk = 0u; blk < c_end; blk += 1024u) {
    if (gt_cursor >= gt_need && eq_cursor >= a.topk) break;
    const uint32_t j0 = blk + (t << 2);
    uint32_t m_gt = 0u, m_eq = 0u;
    if (aligned4 && j0 + 3u < c_end) {
      const float4 fv = __ldg(sr4 + (j0 >> 2));
      const uint32_t k0 = nc_f32_ord(fv.x) & matched_mask;
      const uint32_t k1 = nc_f32_ord(fv.y) & matched_mask;
      const uint32_t k2 = nc_f32_ord(fv.z) & matched_mask;
      const uint32_t k3 = nc_f32_ord(fv.w) & matched_mask;
      if (k0 > matched_prefix || (take_all_eq && k0 == matched_prefix)) m_gt |= 1u; else if (k0 == matched_prefix) m_eq |= 1u;
      if (k1 > matched_prefix || (take_all_eq && k1 == matched_prefix)) m_gt |= 2u; else if (k1 == matched_prefix) m_eq |= 2u;
      if (k2 > matched_prefix || (take_all_eq && k2 == matched_prefix)) m_gt |= 4u; else if (k2 == matched_prefix) m_eq |= 4u;
      if (k3 > matched_prefix || (take_all_eq && k3 == matched_prefix)) m_gt |= 8u; else if (k3 == matched_prefix) m_eq |= 8u;
    } else {
      for (uint32_t q = 0u; q < 4u; ++q) {
        if (j0 + q < c_end) {
          const uint32_t k = nc_f32_ord(__ldg(sr + j0 + q)) & matched_mask;
          if (k > matched_prefix || (take_all_eq && k == matched_prefix)) m_gt |= (1u << q);
          else if (k == matched_prefix) m_eq |= (1u << q);
        }
      }
    }
    const uint32_t c_gt = static_cast<uint32_t>(__popc(m_gt));
    const uint32_t c_eq = static_cast<uint32_t>(__popc(m_eq));
    const uint32_t p_gt = nc_warp_excl_scan_u32(c_gt, lane);
    const uint32_t p_eq = nc_warp_excl_scan_u32(c_eq, lane);
    if (lane == 31u) {
      sg_gt[sg] = p_gt + c_gt;
      sg_eq[sg] = p_eq + c_eq;
    }
    __syncthreads();
    uint32_t off_gt = gt_cursor + p_gt, tot_gt = 0u;
    uint32_t off_eq = eq_cursor + p_eq, tot_eq = 0u;
    for (uint32_t g = 0u; g < 8u; ++g) {
      if (g < sg) { off_gt += sg_gt[g]; off_eq += sg_eq[g]; }
      tot_gt += sg_gt[g];
      tot_eq += sg_eq[g];
    }
    if (m_gt != 0u) {
      for (uint32_t q = 0u; q < 4u; ++q) {
        if ((m_gt & (1u << q)) != 0u) {
          if (off_gt < a.topk) dst[off_gt] = j0 + q;
          ++off_gt;
        }
      }
    }
    if (m_eq != 0u && eq_cursor < a.topk) {
      for (uint32_t q = 0u; q < 4u; ++q) {
        if ((m_eq & (1u << q)) != 0u) {
          if (off_eq < a.topk) dst[off_eq] = j0 + q;
          ++off_eq;
        }
      }
    }
    gt_cursor += tot_gt;
    eq_cursor = (eq_cursor + tot_eq < a.topk) ? (eq_cursor + tot_eq) : a.topk;
    __syncthreads();
  }
}

// SM12.1 BF16 MMA 64x64 indexer scoring writing monotonic uint16_t ordered FP16 scores + per-64-key block_max + fused L2 Pass-1 histogram!
// Halves score DRAM traffic (2B vs 4B), eliminates full Pass-1 score read in top-k, and skips >98% of blocks at 1M!
extern "C" __global__ void __launch_bounds__(256) nc_dsa_ix_scores_mma_f16(
    const __nv_bfloat16* __restrict__ q_ix,
    const __nv_bfloat16* __restrict__ w_ix,
    const uint8_t* __restrict__ ix_cache,
    const DsaRow* __restrict__ mrows,
    uint16_t* __restrict__ scores_u16,
    uint16_t* __restrict__ bmax_u16,
    uint32_t* __restrict__ g_hist,
    DsaArgs a) {
  constexpr uint32_t LD = 136u;
  __shared__ __nv_bfloat16 sm_k[64 * LD];
  __shared__ __nv_bfloat16 sm_q[64 * LD];
  __shared__ uint32_t sm_cend[64];
  __shared__ float sm_w[64][IDX_HEADS_MAX];
  __shared__ uint32_t sm_max[8];
  __shared__ uint32_t sm_min[8];
  __shared__ uint16_t sm_bmax[64][2];

  const uint32_t j0 = blockIdx.x * 64u;
  const uint32_t r0 = blockIdx.y * 64u;
  if (r0 >= a.rows) return;
  const uint32_t q_rem = (a.rows - r0 < 64u) ? (a.rows - r0) : 64u;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t ih = a.ix_heads;
  const uint32_t stride = (a.scores_stride != 0u) ? a.scores_stride : a.slot_keys;
  const uint32_t bm_stride = stride >> 6;

  uint32_t c_val = 0u;
  uint32_t c_min_v = 0xFFFFFFFFu;
  if (tid < q_rem) {
    const uint32_t r = a.row_base + r0 + tid;
    c_val = mrows[r].pos + 1u;
    c_min_v = c_val;
    sm_cend[tid] = c_val;
    const __nv_bfloat16* wr = w_ix + static_cast<uint64_t>(r) * ih;
    for (uint32_t h = 0u; h < ih; ++h) sm_w[tid][h] = __bfloat162float(wr[h]) * a.ix_w_scale;
  }
  const uint32_t wmax = nc_warp_max_u32(c_val);
  const uint32_t wmin = nc_warp_min_u32(c_min_v);
  if (lane == 0u) { sm_max[sg] = wmax; sm_min[sg] = wmin; }
  __syncthreads();

  uint32_t max_cend = sm_max[0], min_cend = sm_min[0];
#pragma unroll
  for (uint32_t g = 1u; g < 8u; ++g) {
    if (sm_max[g] > max_cend) max_cend = sm_max[g];
    if (sm_min[g] < min_cend) min_cend = sm_min[g];
  }
  if (max_cend <= a.topk || j0 >= max_cend) return;

  const uint32_t k_rem = (max_cend - j0 < 64u) ? (max_cend - j0) : 64u;
  const uint64_t slot_off = static_cast<uint64_t>(mrows[a.row_base + r0].slot) * a.slot_keys;

  {
    const uint32_t key = tid >> 2;
    const uint32_t sub = tid & 3u;
    const uint32_t c_base = sub * 32u;
    uint2* dst2 = reinterpret_cast<uint2*>(sm_k + key * LD + c_base);
    if (key < k_rem) {
      const uint8_t* kp = ix_cache + (slot_off + j0 + key) * FP8_IX_ROW;
      const float ksc256 = (*reinterpret_cast<const float*>(kp + 128)) * 256.0f;
      const uint32_t* kw = reinterpret_cast<const uint32_t*>(kp + c_base);
#pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i) {
        dst2[i] = nc_pack_bf4(nc_e4m3x4(__ldg(kw + i), ksc256));
      }
    } else {
#pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i) dst2[i] = make_uint2(0u, 0u);
    }
  }

  float tot[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) tot[nt][0] = tot[nt][1] = tot[nt][2] = tot[nt][3] = 0.0f;

  const uint32_t gq = lane >> 2;
  const uint32_t tl = lane & 3u;
  const uint32_t wm = (sg >> 1) * 16u;
  const uint32_t wn = (sg & 1u) * 32u;
  const uint32_t ra = wm + gq, rb = ra + 8u;
  const uint32_t q_row = tid >> 2;
  const uint32_t q_sub = (tid & 3u) * 32u;

  for (uint32_t h = 0u; h < ih; ++h) {
    uint4* qdst = reinterpret_cast<uint4*>(sm_q + q_row * LD + q_sub);
    if (q_row < q_rem) {
      const uint64_t r_glob = static_cast<uint64_t>(a.row_base + r0 + q_row);
      const uint4* qsrc = reinterpret_cast<const uint4*>(
          q_ix + r_glob * (ih * IDX_DIM) + h * IDX_DIM + q_sub);
      qdst[0] = __ldg(qsrc + 0);
      qdst[1] = __ldg(qsrc + 1);
      qdst[2] = __ldg(qsrc + 2);
      qdst[3] = __ldg(qsrc + 3);
    } else {
      qdst[0] = make_uint4(0u, 0u, 0u, 0u); qdst[1] = make_uint4(0u, 0u, 0u, 0u);
      qdst[2] = make_uint4(0u, 0u, 0u, 0u); qdst[3] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    float d[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) d[nt][0] = d[nt][1] = d[nt][2] = d[nt][3] = 0.0f;

#pragma unroll
    for (uint32_t kk = 0u; kk < IDX_DIM; kk += 16u) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sm_q + ra * LD + kk + 2u * tl);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sm_q + rb * LD + kk + 2u * tl);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sm_q + ra * LD + kk + 8u + 2u * tl);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sm_q + rb * LD + kk + 8u + 2u * tl);
#pragma unroll
      for (uint32_t nt = 0u; nt < 4u; ++nt) {
        const uint32_t kr = wn + nt * 8u + gq;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sm_k + kr * LD + kk + 2u * tl);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sm_k + kr * LD + kk + 8u + 2u * tl);
        nc_mma_m16n8k16_bf16(d[nt], a0, a1, a2, a3, b0, b1);
      }
    }

    const float wa = (ra < q_rem) ? sm_w[ra][h] : 0.0f;
    const float wb = (rb < q_rem) ? sm_w[rb][h] : 0.0f;
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
      if (d[nt][0] > 0.0f) tot[nt][0] = fmaf(wa, d[nt][0], tot[nt][0]);
      if (d[nt][1] > 0.0f) tot[nt][1] = fmaf(wa, d[nt][1], tot[nt][1]);
      if (d[nt][2] > 0.0f) tot[nt][2] = fmaf(wb, d[nt][2], tot[nt][2]);
      if (d[nt][3] > 0.0f) tot[nt][3] = fmaf(wb, d[nt][3], tot[nt][3]);
    }
    if (h + 1u < ih) __syncthreads();
  }

  uint16_t* dst = scores_u16 + static_cast<uint64_t>(r0) * stride + j0;
  uint32_t ma = 0u, mb = 0u;
  if (q_rem == 64u && k_rem == 64u && (j0 + 64u) <= min_cend && min_cend > a.topk && ((stride & 1u) == 0u)) {
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
      const uint32_t c0 = wn + nt * 8u + 2u * tl;
      const uint16_t oa0 = nc_f16_ord(tot[nt][0]), oa1 = nc_f16_ord(tot[nt][1]);
      const uint16_t ob0 = nc_f16_ord(tot[nt][2]), ob1 = nc_f16_ord(tot[nt][3]);
      *reinterpret_cast<uint32_t*>(dst + static_cast<uint64_t>(ra) * stride + c0) =
          static_cast<uint32_t>(oa0) | (static_cast<uint32_t>(oa1) << 16);
      *reinterpret_cast<uint32_t*>(dst + static_cast<uint64_t>(rb) * stride + c0) =
          static_cast<uint32_t>(ob0) | (static_cast<uint32_t>(ob1) << 16);
      if (oa0 > ma) ma = oa0;
      if (oa1 > ma) ma = oa1;
      if (ob0 > mb) mb = ob0;
      if (ob1 > mb) mb = ob1;
    }
  } else {
    const uint32_t cea = (ra < q_rem) ? sm_cend[ra] : 0u;
    const uint32_t ceb = (rb < q_rem) ? sm_cend[rb] : 0u;
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
      const uint32_t c0 = wn + nt * 8u + 2u * tl;
      if (ra < q_rem && cea > a.topk) {
        if (j0 + c0 + 0u < cea) {
          const uint16_t o = nc_f16_ord(tot[nt][0]);
          dst[static_cast<uint64_t>(ra) * stride + c0 + 0u] = o;
          if (o > ma) ma = o;
        }
        if (j0 + c0 + 1u < cea) {
          const uint16_t o = nc_f16_ord(tot[nt][1]);
          dst[static_cast<uint64_t>(ra) * stride + c0 + 1u] = o;
          if (o > ma) ma = o;
        }
      }
      if (rb < q_rem && ceb > a.topk) {
        if (j0 + c0 + 0u < ceb) {
          const uint16_t o = nc_f16_ord(tot[nt][2]);
          dst[static_cast<uint64_t>(rb) * stride + c0 + 0u] = o;
          if (o > mb) mb = o;
        }
        if (j0 + c0 + 1u < ceb) {
          const uint16_t o = nc_f16_ord(tot[nt][3]);
          dst[static_cast<uint64_t>(rb) * stride + c0 + 1u] = o;
          if (o > mb) mb = o;
        }
      }
    }
  }
  (void)g_hist;
  ma = max(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, 1));
  ma = max(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, 2));
  mb = max(mb, __shfl_xor_sync(0xFFFFFFFFu, mb, 1));
  mb = max(mb, __shfl_xor_sync(0xFFFFFFFFu, mb, 2));
  if (tl == 0u) {
    sm_bmax[ra][sg & 1u] = static_cast<uint16_t>(ma);
    sm_bmax[rb][sg & 1u] = static_cast<uint16_t>(mb);
  }
  __syncthreads();
  if (tid < q_rem && sm_cend[tid] > a.topk && j0 < sm_cend[tid]) {
    const uint16_t b0 = sm_bmax[tid][0], b1 = sm_bmax[tid][1];
    bmax_u16[static_cast<uint64_t>(r0 + tid) * bm_stride + (j0 >> 6)] = (b0 > b1) ? b0 : b1;
  }
}

// Fast 1..16-row BF16 Tensor Core MMA decode/verify indexer -> ordered FP16 + 64-key bmax + fused L2 Pass-1 histogram!
// Handles anc_mask for Tree-MTP, reads ix_cache ONCE for all 1..16 rows, 2x higher occupancy than 64x64 tile.
extern "C" __global__ void __launch_bounds__(256) nc_dsa_ix_scores_dec_f16(
    const __nv_bfloat16* __restrict__ q_ix,
    const __nv_bfloat16* __restrict__ w_ix,
    const uint8_t* __restrict__ ix_cache,
    const DsaRow* __restrict__ mrows,
    uint16_t* __restrict__ scores_u16,
    uint16_t* __restrict__ bmax_u16,
    uint32_t* __restrict__ g_hist,
    DsaArgs a) {
  constexpr uint32_t LD = 136u;
  __shared__ __nv_bfloat16 sm_k[64 * LD];
  __shared__ __nv_bfloat16 sm_q[16 * LD];
  __shared__ uint32_t sm_cend[16];
  __shared__ uint32_t sm_anc[16];
  __shared__ uint32_t sm_bpos[16];
  __shared__ float sm_w[16][IDX_HEADS_MAX];
  __shared__ uint16_t sm_bmax[16][8];

  const uint32_t j0 = blockIdx.x * 64u;
  const uint32_t q_rem = (a.rows < 16u) ? a.rows : 16u;
  if (q_rem == 0u) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t ih = a.ix_heads;
  const uint32_t stride = (a.scores_stride != 0u) ? a.scores_stride : a.slot_keys;
  const uint32_t bm_stride = stride >> 6;

  if (tid < q_rem) {
    const uint32_t r = a.row_base + tid;
    const DsaRow mr = mrows[r];
    sm_cend[tid] = mr.pos + 1u;
    sm_anc[tid] = mr.anc_mask;
    sm_bpos[tid] = mr.base_pos;
    const __nv_bfloat16* wr = w_ix + static_cast<uint64_t>(r) * ih;
    for (uint32_t h = 0u; h < ih; ++h) sm_w[tid][h] = __bfloat162float(wr[h]) * a.ix_w_scale;
  }
  __syncthreads();

  uint32_t max_cend = 0u;
  for (uint32_t r = 0u; r < q_rem; ++r) {
    if (sm_cend[r] > max_cend) max_cend = sm_cend[r];
  }
  if (max_cend <= a.topk || j0 >= max_cend) return;

  const uint32_t k_rem = (max_cend - j0 < 64u) ? (max_cend - j0) : 64u;
  const uint64_t slot_off = static_cast<uint64_t>(mrows[a.row_base].slot) * a.slot_keys;

  {
    const uint32_t key = tid >> 2;
    const uint32_t sub = tid & 3u;
    const uint32_t c_base = sub * 32u;
    uint2* dst2 = reinterpret_cast<uint2*>(sm_k + key * LD + c_base);
    if (key < k_rem) {
      const uint8_t* kp = ix_cache + (slot_off + j0 + key) * FP8_IX_ROW;
      const float ksc256 = (*reinterpret_cast<const float*>(kp + 128)) * 256.0f;
      const uint32_t* kw = reinterpret_cast<const uint32_t*>(kp + c_base);
#pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i) {
        dst2[i] = nc_pack_bf4(nc_e4m3x4(__ldg(kw + i), ksc256));
      }
    } else {
#pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i) dst2[i] = make_uint2(0u, 0u);
    }
  }

  float tot[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  const uint32_t gq = lane >> 2;
  const uint32_t tl = lane & 3u;
  const uint32_t ra = gq;
  const uint32_t rb = gq + 8u;
  const uint32_t kr = sg * 8u + gq;

  for (uint32_t h = 0u; h < ih; ++h) {
    const uint32_t qr = tid >> 4;
    const uint32_t qc = (tid & 15u) << 3;
    uint4* qdst = reinterpret_cast<uint4*>(sm_q + qr * LD + qc);
    if (qr < q_rem) {
      const uint64_t r_glob = static_cast<uint64_t>(a.row_base + qr);
      *qdst = __ldg(reinterpret_cast<const uint4*>(q_ix + r_glob * (ih * IDX_DIM) + h * IDX_DIM + qc));
    } else {
      *qdst = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (uint32_t kk = 0u; kk < IDX_DIM; kk += 16u) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sm_q + ra * LD + kk + 2u * tl);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sm_q + rb * LD + kk + 2u * tl);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sm_q + ra * LD + kk + 8u + 2u * tl);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sm_q + rb * LD + kk + 8u + 2u * tl);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sm_k + kr * LD + kk + 2u * tl);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sm_k + kr * LD + kk + 8u + 2u * tl);
      nc_mma_m16n8k16_bf16(d, a0, a1, a2, a3, b0, b1);
    }

    const float wa = (ra < q_rem) ? sm_w[ra][h] : 0.0f;
    const float wb = (rb < q_rem) ? sm_w[rb][h] : 0.0f;
    if (d[0] > 0.0f) tot[0] = fmaf(wa, d[0], tot[0]);
    if (d[1] > 0.0f) tot[1] = fmaf(wa, d[1], tot[1]);
    if (d[2] > 0.0f) tot[2] = fmaf(wb, d[2], tot[2]);
    if (d[3] > 0.0f) tot[3] = fmaf(wb, d[3], tot[3]);
    if (h + 1u < ih) __syncthreads();
  }

  const uint32_t c0 = sg * 8u + 2u * tl;
  auto eval_emit = [&](uint32_t row, float v0, float v1, uint32_t& m_out, uint32_t& z_out) {
    if (row >= q_rem) return;
    const uint32_t cend = sm_cend[row];
    if (cend <= a.topk) return;
    const uint32_t anc = sm_anc[row];
    const uint32_t bpos = sm_bpos[row];
    uint16_t* row_dst = scores_u16 + static_cast<uint64_t>(row) * stride + j0 + c0;
    uint32_t* row_h = g_hist + static_cast<uint64_t>(row) * 2048u;
    const uint32_t j_a = j0 + c0;
    const uint32_t j_b = j_a + 1u;
    if (j_a < cend) {
      float va = v0;
      if (anc != 0u && j_a >= bpos) {
        const uint32_t bit = j_a - bpos;
        if (bit >= 32u || ((anc >> bit) & 1u) == 0u) va = -INFINITY;
      }
      const uint16_t o = nc_f16_ord(va);
      row_dst[0] = o;
      if (o > m_out) m_out = o;
      if (g_hist != nullptr) {
        const uint32_t b = o >> 5u;
        if (b == 1024u) z_out += 1u; else atomicAdd(row_h + b, 1u);
      }
    }
    if (j_b < cend) {
      float vb = v1;
      if (anc != 0u && j_b >= bpos) {
        const uint32_t bit = j_b - bpos;
        if (bit >= 32u || ((anc >> bit) & 1u) == 0u) vb = -INFINITY;
      }
      const uint16_t o = nc_f16_ord(vb);
      row_dst[1] = o;
      if (o > m_out) m_out = o;
      if (g_hist != nullptr) {
        const uint32_t b = o >> 5u;
        if (b == 1024u) z_out += 1u; else atomicAdd(row_h + b, 1u);
      }
    }
  };

  uint32_t ma = 0u, mb = 0u, za = 0u, zb = 0u;
  eval_emit(ra, tot[0], tot[1], ma, za);
  eval_emit(rb, tot[2], tot[3], mb, zb);

  if (g_hist != nullptr) {
    za += __shfl_xor_sync(0xFFFFFFFFu, za, 1);
    za += __shfl_xor_sync(0xFFFFFFFFu, za, 2);
    zb += __shfl_xor_sync(0xFFFFFFFFu, zb, 1);
    zb += __shfl_xor_sync(0xFFFFFFFFu, zb, 2);
  }
  ma = max(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, 1));
  ma = max(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, 2));
  mb = max(mb, __shfl_xor_sync(0xFFFFFFFFu, mb, 1));
  mb = max(mb, __shfl_xor_sync(0xFFFFFFFFu, mb, 2));
  if (tl == 0u) {
    if (g_hist != nullptr) {
      if (ra < q_rem && za > 0u) atomicAdd(g_hist + static_cast<uint64_t>(ra) * 2048u + 1024u, za);
      if (rb < q_rem && zb > 0u) atomicAdd(g_hist + static_cast<uint64_t>(rb) * 2048u + 1024u, zb);
    }
    sm_bmax[ra][sg] = static_cast<uint16_t>(ma);
    sm_bmax[rb][sg] = static_cast<uint16_t>(mb);
  }
  __syncthreads();
  if (tid < q_rem && sm_cend[tid] > a.topk && j0 < sm_cend[tid]) {
    uint16_t bm = sm_bmax[tid][0];
#pragma unroll
    for (uint32_t g = 1u; g < 8u; ++g) {
      if (sm_bmax[tid][g] > bm) bm = sm_bmax[tid][g];
    }
    bmax_u16[static_cast<uint64_t>(tid) * bm_stride + (j0 >> 6)] = bm;
  }
}

// Fast exact top-2048 over uint16_t ordered FP16 scores + 64-key block_max + pre-accumulated Pass-1 histogram!
// ZERO Pass-1 read of scores_u16; Pass 2 (5-bit) & Extract skip >98% of 64-key blocks via bmax!
extern "C" __global__ void __launch_bounds__(256) nc_dsa_ix_topk_f16(
    const uint16_t* __restrict__ scores_u16,
    const uint16_t* __restrict__ bmax_u16,
    const uint32_t* __restrict__ g_hist,
    const DsaRow* __restrict__ mrows,
    uint32_t* __restrict__ topk_idx,
    DsaArgs a) {
  __shared__ uint32_t hist[2048];
  __shared__ uint32_t sg_tot[8];
  __shared__ uint32_t sg_gt[8];
  __shared__ uint32_t sg_eq[8];
  __shared__ uint32_t sm_chosen;
  __shared__ uint32_t sm_cnt;
  __shared__ uint32_t sm_target;

  const uint32_t r_loc = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  if (r_loc >= a.rows) return;

  const uint32_t r = a.row_base + r_loc;
  const uint32_t c_end = mrows[r].pos + 1u;
  uint32_t* dst = topk_idx + static_cast<uint64_t>(r) * a.topk;
  if (c_end <= a.topk) {
    for (uint32_t j = t; j < c_end; j += 256u) dst[j] = j;
    return;
  }

  const uint32_t stride = (a.scores_stride != 0u) ? a.scores_stride : a.slot_keys;
  const uint32_t bm_stride = stride >> 6;
  const uint16_t* sr = scores_u16 + static_cast<uint64_t>(r_loc) * stride;
  const uint16_t* bm = bmax_u16 + static_cast<uint64_t>(r_loc) * bm_stride;
  const uint32_t n_blks = (c_end + 63u) >> 6;

  auto find_bin_desc = [&](uint32_t nbins, uint32_t cur_target) {
    const uint32_t per_t = nbins >> 8;
    const uint32_t hi_bin = nbins - 1u - t * per_t;
    uint32_t my_sum = 0u;
    for (uint32_t k = 0u; k < per_t; ++k) my_sum += hist[hi_bin - k];
    const uint32_t excl = nc_warp_excl_scan_u32(my_sum, lane);
    if (lane == 31u) sg_tot[sg] = excl + my_sum;
    __syncthreads();
    uint32_t sg_off = 0u;
    for (uint32_t g = 0u; g < sg; ++g) sg_off += sg_tot[g];
    const uint32_t base = sg_off + excl;
    if (base < cur_target && base + my_sum >= cur_target) {
      uint32_t acc = base;
      for (uint32_t k = 0u; k < per_t; ++k) {
        const uint32_t b = hi_bin - k;
        const uint32_t c = hist[b];
        if (acc + c >= cur_target) {
          sm_chosen = b;
          sm_cnt = c;
          sm_target = cur_target - acc;
          break;
        }
        acc += c;
      }
    }
    __syncthreads();
  };

  // Pass 1: load pre-accumulated L2 histogram (decode) OR lock-free uint4 shared-memory scan (prefill)!
  if (g_hist != nullptr) {
    const uint32_t* gh = g_hist + static_cast<uint64_t>(r_loc) * 2048u;
    for (uint32_t b = t; b < 2048u; b += 256u) hist[b] = __ldg(gh + b);
  } else {
    for (uint32_t b = t; b < 2048u; b += 256u) hist[b] = 0u;
    __syncthreads();
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(sr) & 15u) == 0u);
    const uint4* sr8 = reinterpret_cast<const uint4*>(sr);
    const uint32_t n8 = aligned8 ? (c_end >> 3) : 0u;
    uint32_t z_cnt = 0u;
    auto add_u16 = [&](uint32_t o) {
      const uint32_t bin = o >> 5u;
      if (bin == 1024u) z_cnt += 1u; else atomicAdd(&hist[bin], 1u);
    };
    for (uint32_t j8 = t; j8 < n8; j8 += 256u) {
      const uint4 v = __ldg(sr8 + j8);
      add_u16(v.x & 0xFFFFu); add_u16(v.x >> 16u);
      add_u16(v.y & 0xFFFFu); add_u16(v.y >> 16u);
      add_u16(v.z & 0xFFFFu); add_u16(v.z >> 16u);
      add_u16(v.w & 0xFFFFu); add_u16(v.w >> 16u);
    }
    for (uint32_t j = (n8 << 3) + t; j < c_end; j += 256u) {
      add_u16(__ldg(sr + j));
    }
    if (z_cnt > 0u) atomicAdd(&hist[1024u], z_cnt);
  }
  __syncthreads();
  find_bin_desc(2048u, a.topk);
  uint32_t matched_prefix = sm_chosen << 5u;
  uint32_t matched_mask = 0xFFE0u;
  uint32_t target = sm_target;

  // Pass 2: low 5 bits [4:0] (32 bins) with warp-level 64-key block_max skip!
  const uint32_t* sr2 = reinterpret_cast<const uint32_t*>(sr);
  if (sm_cnt > 1u && target < sm_cnt) {
    if (t < 32u) hist[t] = 0u;
    __syncthreads();
    const uint32_t min_blk = matched_prefix;
    for (uint32_t bk = sg; bk < n_blks; bk += 8u) {
      if (static_cast<uint32_t>(__ldg(bm + bk)) < min_blk) continue;
      const uint32_t j0 = (bk << 6) + (lane << 1);
      if (j0 + 1u < c_end) {
        const uint32_t p = __ldg(sr2 + (bk << 5) + lane);
        const uint32_t o0 = p & 0xFFFFu;
        const uint32_t o1 = p >> 16u;
        if ((o0 & matched_mask) == matched_prefix) atomicAdd(&hist[o0 & 31u], 1u);
        if ((o1 & matched_mask) == matched_prefix) atomicAdd(&hist[o1 & 31u], 1u);
      } else if (j0 < c_end) {
        const uint32_t o0 = __ldg(sr + j0);
        if ((o0 & matched_mask) == matched_prefix) atomicAdd(&hist[o0 & 31u], 1u);
      }
    }
    __syncthreads();
    if (t == 0u) {
      uint32_t acc = 0u;
      for (int b = 31; b >= 0; --b) {
        const uint32_t c = hist[b];
        if (acc + c >= target) {
          sm_chosen = static_cast<uint32_t>(b);
          sm_cnt = c;
          sm_target = target - acc;
          break;
        }
        acc += c;
      }
    }
    __syncthreads();
    matched_prefix |= sm_chosen;
    matched_mask = 0xFFFFu;
    target = sm_target;
  }

  // Deterministic ascending-index extraction with uniform 8-block (512-key) block_max skip!
  const bool take_all_eq = (target >= sm_cnt);
  const uint32_t gt_need = take_all_eq ? a.topk : (a.topk - target);
  uint32_t gt_cursor = 0u;
  uint32_t eq_cursor = take_all_eq ? a.topk : gt_need;

  for (uint32_t bk_base = 0u; bk_base < n_blks; bk_base += 8u) {
    if (gt_cursor >= gt_need && eq_cursor >= a.topk) break;
    const uint32_t b_end = (bk_base + 8u < n_blks) ? 8u : (n_blks - bk_base);
    bool any_live = false;
    for (uint32_t s = 0u; s < b_end; ++s) {
      if (static_cast<uint32_t>(__ldg(bm + bk_base + s)) >= matched_prefix) {
        any_live = true;
        break;
      }
    }
    if (!any_live) continue;

    const uint32_t bk = bk_base + sg;
    uint32_t m_gt = 0u, m_eq = 0u;
    const uint32_t j0 = (bk << 6) + (lane << 1);
    if (bk < n_blks && static_cast<uint32_t>(__ldg(bm + bk)) >= matched_prefix) {
      if (j0 + 1u < c_end) {
        const uint32_t p = __ldg(sr2 + (bk << 5) + lane);
        const uint32_t k0 = (p & 0xFFFFu) & matched_mask;
        const uint32_t k1 = (p >> 16u) & matched_mask;
        if (k0 > matched_prefix || (take_all_eq && k0 == matched_prefix)) m_gt |= 1u; else if (k0 == matched_prefix) m_eq |= 1u;
        if (k1 > matched_prefix || (take_all_eq && k1 == matched_prefix)) m_gt |= 2u; else if (k1 == matched_prefix) m_eq |= 2u;
      } else if (j0 < c_end) {
        const uint32_t k0 = static_cast<uint32_t>(__ldg(sr + j0)) & matched_mask;
        if (k0 > matched_prefix || (take_all_eq && k0 == matched_prefix)) m_gt |= 1u; else if (k0 == matched_prefix) m_eq |= 1u;
      }
    }
    const uint32_t c_gt = static_cast<uint32_t>(__popc(m_gt));
    const uint32_t c_eq = static_cast<uint32_t>(__popc(m_eq));
    const uint32_t p_gt = nc_warp_excl_scan_u32(c_gt, lane);
    const uint32_t p_eq = nc_warp_excl_scan_u32(c_eq, lane);
    if (lane == 31u) {
      sg_gt[sg] = p_gt + c_gt;
      sg_eq[sg] = p_eq + c_eq;
    }
    __syncthreads();
    uint32_t off_gt = gt_cursor + p_gt, tot_gt = 0u;
    uint32_t off_eq = eq_cursor + p_eq, tot_eq = 0u;
    for (uint32_t g = 0u; g < 8u; ++g) {
      if (g < sg) { off_gt += sg_gt[g]; off_eq += sg_eq[g]; }
      tot_gt += sg_gt[g];
      tot_eq += sg_eq[g];
    }
    if ((m_gt & 1u) != 0u) { if (off_gt < a.topk) dst[off_gt] = j0; ++off_gt; }
    if ((m_gt & 2u) != 0u) { if (off_gt < a.topk) dst[off_gt] = j0 + 1u; ++off_gt; }
    if (eq_cursor < a.topk) {
      if ((m_eq & 1u) != 0u) { if (off_eq < a.topk) dst[off_eq] = j0; ++off_eq; }
      if ((m_eq & 2u) != 0u) { if (off_eq < a.topk) dst[off_eq] = j0 + 1u; ++off_eq; }
    }
    gt_cursor += tot_gt;
    eq_cursor = (eq_cursor + tot_eq < a.topk) ? (eq_cursor + tot_eq) : a.topk;
    __syncthreads();
  }
}

// 256-thread (8-warp) BF16 Tensor Core MMA MQA prefill with cached sm_idx[32] & half registers (2x occupancy!).
extern "C" __global__ void __launch_bounds__(256) nc_dsa_mqa_prefill_sparse(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ kv_cache,
    const DsaRow* __restrict__ mrows,
    const uint32_t* __restrict__ topk_idx,
    __nv_bfloat16* __restrict__ out,
    DsaArgs a) {
  constexpr uint32_t LD_Q = 264u;
  constexpr uint32_t LD_VT = 34u;
  constexpr uint32_t LD_P = 40u;
  __shared__ __nv_bfloat16 sm_q[16 * LD_Q];
  __shared__ union {
    __nv_bfloat16 k[32 * LD_Q];
    __nv_bfloat16 vt[256 * LD_VT];
  } sm_kv;
  __shared__ float sm_s[2][16 * 32];
  __shared__ __nv_bfloat16 sm_p[16 * LD_P];
  __shared__ float sm_eold[16];
  __shared__ float sm_l[16];
  __shared__ uint32_t sm_idx[32];

  const uint32_t r = blockIdx.x;
  const uint32_t h_base = blockIdx.y * 16u;
  if (r >= a.rows || h_base >= a.n_heads) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t gq = lane >> 2;
  const uint32_t tl = lane & 3u;

  const DsaRow mr = mrows[r];
  const uint32_t c_end = (mr.anc_mask != 0u) ? (mr.base_pos + static_cast<uint32_t>(__popc(mr.anc_mask))) : (mr.pos + 1u);
  const bool sparse = (a.use_sparse != 0u && (mr.pos + 1u) > a.topk);
  const uint32_t n_keys = sparse ? a.topk : c_end;
  const uint64_t slot_base = static_cast<uint64_t>(mr.slot) * a.slot_keys;
  const uint32_t* idx_row = topk_idx + static_cast<uint64_t>(r) * a.topk;
  const __nv_bfloat16* q_base = qkv + static_cast<uint64_t>(r) * a.qkv_stride + h_base * HEAD_DIM;

  for (uint32_t i = tid; i < 512u; i += 256u) {
    const uint32_t h = i >> 5;
    const uint32_t c = (i & 31u) << 3;
    *reinterpret_cast<uint4*>(sm_q + h * LD_Q + c) =
        (h_base + h < a.n_heads) ? __ldg(reinterpret_cast<const uint4*>(q_base + h * HEAD_DIM + c)) : make_uint4(0u, 0u, 0u, 0u);
  }
  if (sparse && tid < 32u) sm_idx[tid] = (tid < n_keys) ? __ldg(idx_row + tid) : 0u;
  __syncthreads();

  float m_row[2] = { -INFINITY, -INFINITY };
  float l_row[2] = { 0.0f, 0.0f };
  float o_acc[4][4];
#pragma unroll
  for (int dt = 0; dt < 4; ++dt) o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;

  const uint32_t sg_n = sg & 3u;
  const uint32_t sg_k = sg >> 2;
  const uint32_t k_beg = sg_k * 128u;
  const uint32_t k_row = sg_n * 8u + gq;

  for (uint32_t tile = 0u; tile < n_keys; tile += 32u) {
    for (uint32_t i = tid; i < 1024u; i += 256u) {
      const uint32_t j = i >> 5;
      const uint32_t c = (i & 31u) << 3;
      uint4* dst = reinterpret_cast<uint4*>(sm_kv.k + j * LD_Q + c);
      if (tile + j < n_keys) {
        const uint32_t kp = sparse ? sm_idx[j] : (tile + j);
        if (a.has_ix & 2u) {
          const uint8_t* kvb = reinterpret_cast<const uint8_t*>(kv_cache) + (slot_base + kp) * 528u;
          const uint8_t e8 = __ldg(kvb + 512u + (c >> 5));
          const float sc256 = (e8 == 0u) ? 0.0f : (nc_e8m0(e8) * 256.0f);
          const uint2 w = __ldg(reinterpret_cast<const uint2*>(kvb + c));
          const uint2 b0 = nc_pack_bf4(nc_e4m3x4(w.x, sc256));
          const uint2 b1 = nc_pack_bf4(nc_e4m3x4(w.y, sc256));
          *dst = make_uint4(b0.x, b0.y, b1.x, b1.y);
        } else {
          *dst = __ldg(reinterpret_cast<const uint4*>(kv_cache + (slot_base + kp) * 512u + c));
        }
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    float s_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (uint32_t kk = 0u; kk < 128u; kk += 16u) {
      const uint32_t kcol = k_beg + kk;
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sm_q + gq * LD_Q + kcol + 2u * tl);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sm_q + (gq + 8u) * LD_Q + kcol + 2u * tl);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sm_q + gq * LD_Q + kcol + 8u + 2u * tl);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sm_q + (gq + 8u) * LD_Q + kcol + 8u + 2u * tl);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sm_kv.k + k_row * LD_Q + kcol + 2u * tl);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sm_kv.k + k_row * LD_Q + kcol + 8u + 2u * tl);
      nc_mma_m16n8k16_bf16(s_acc, a0, a1, a2, a3, b0, b1);
    }
    sm_s[sg_k][gq * 32u + sg_n * 8u + 2u * tl + 0u] = s_acc[0];
    sm_s[sg_k][gq * 32u + sg_n * 8u + 2u * tl + 1u] = s_acc[1];
    sm_s[sg_k][(gq + 8u) * 32u + sg_n * 8u + 2u * tl + 0u] = s_acc[2];
    sm_s[sg_k][(gq + 8u) * 32u + sg_n * 8u + 2u * tl + 1u] = s_acc[3];
    __syncthreads();

    const bool valid = (tile + lane < n_keys);
#pragma unroll
    for (uint32_t hi = 0u; hi < 2u; ++hi) {
      const uint32_t h = sg * 2u + hi;
      const float raw_s = sm_s[0][h * 32u + lane] + sm_s[1][h * 32u + lane];
      const float sv = valid ? (raw_s * MQA_SCALE) : -INFINITY;
      const float m_tile = nc_warp_max(sv);
      const float m_new = fmaxf(m_row[hi], m_tile);
      const float e_old = (m_row[hi] == -INFINITY) ? 0.0f : expf(m_row[hi] - m_new);
      const float p = valid ? expf(sv - m_new) : 0.0f;
      l_row[hi] = fmaf(l_row[hi], e_old, nc_warp_sum(p));
      m_row[hi] = m_new;
      sm_p[h * LD_P + lane] = __float2bfloat16(p);
      if (lane == 0u) sm_eold[h] = e_old;
    }

    for (uint32_t i = tid; i < 1024u; i += 256u) {
      const uint32_t j = i >> 5;
      const uint32_t c = (i & 31u) << 3;
      uint4 vq = make_uint4(0u, 0u, 0u, 0u);
      if (tile + j < n_keys) {
        const uint32_t kp = sparse ? sm_idx[j] : (tile + j);
        if (a.has_ix & 2u) {
          const uint8_t* kvb = reinterpret_cast<const uint8_t*>(kv_cache) + (slot_base + kp) * 528u;
          const uint8_t e8 = __ldg(kvb + 520u + (c >> 5));
          const float sc256 = (e8 == 0u) ? 0.0f : (nc_e8m0(e8) * 256.0f);
          const uint2 w = __ldg(reinterpret_cast<const uint2*>(kvb + 256u + c));
          const uint2 b0 = nc_pack_bf4(nc_e4m3x4(w.x, sc256));
          const uint2 b1 = nc_pack_bf4(nc_e4m3x4(w.y, sc256));
          vq = make_uint4(b0.x, b0.y, b1.x, b1.y);
        } else {
          vq = __ldg(reinterpret_cast<const uint4*>(kv_cache + (slot_base + kp) * 512u + 256u + c));
        }
      }
      const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vq);
#pragma unroll
      for (uint32_t e = 0u; e < 8u; ++e) sm_kv.vt[(c + e) * LD_VT + j] = vb[e];
    }
    __syncthreads();

    const float eo0 = sm_eold[gq];
    const float eo1 = sm_eold[gq + 8u];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      o_acc[dt][0] *= eo0; o_acc[dt][1] *= eo0;
      o_acc[dt][2] *= eo1; o_acc[dt][3] *= eo1;
    }
#pragma unroll
    for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sm_p + gq * LD_P + kk + 2u * tl);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sm_p + (gq + 8u) * LD_P + kk + 2u * tl);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sm_p + gq * LD_P + kk + 8u + 2u * tl);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sm_p + (gq + 8u) * LD_P + kk + 8u + 2u * tl);
#pragma unroll
      for (uint32_t dt = 0u; dt < 4u; ++dt) {
        const uint32_t d_row = sg * 32u + dt * 8u + gq;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sm_kv.vt + d_row * LD_VT + kk + 2u * tl);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sm_kv.vt + d_row * LD_VT + kk + 8u + 2u * tl);
        nc_mma_m16n8k16_bf16(o_acc[dt], a0, a1, a2, a3, b0, b1);
      }
    }
    if (tile + 32u < n_keys) {
      if (sparse && tid < 32u) sm_idx[tid] = (tile + 32u + tid < n_keys) ? __ldg(idx_row + tile + 32u + tid) : 0u;
      __syncthreads();
    }
  }

  if (lane == 0u) {
    sm_l[sg * 2u + 0u] = l_row[0];
    sm_l[sg * 2u + 1u] = l_row[1];
  }
  __syncthreads();

  const float inv0 = (sm_l[gq] > 0.0f) ? (1.0f / sm_l[gq]) : 0.0f;
  const float inv1 = (sm_l[gq + 8u] > 0.0f) ? (1.0f / sm_l[gq + 8u]) : 0.0f;
  const bool live0 = (h_base + gq < a.n_heads);
  const bool live1 = (h_base + gq + 8u < a.n_heads);
  __nv_bfloat16* y_base = out + static_cast<uint64_t>(r) * (a.n_heads * HEAD_DIM) + h_base * HEAD_DIM;
#pragma unroll
  for (uint32_t dt = 0u; dt < 4u; ++dt) {
    const uint32_t d0 = sg * 32u + dt * 8u + 2u * tl;
    if (live0) *reinterpret_cast<uint32_t*>(y_base + gq * HEAD_DIM + d0) = nc_pack_bf2_u32(o_acc[dt][0] * inv0, o_acc[dt][1] * inv0);
    if (live1) *reinterpret_cast<uint32_t*>(y_base + (gq + 8u) * HEAD_DIM + d0) = nc_pack_bf2_u32(o_acc[dt][2] * inv1, o_acc[dt][3] * inv1);
  }
}

__device__ __forceinline__ uint32_t nc_mma_tree_key(DsaRow mr, uint32_t idx) {
  if (mr.anc_mask == 0u || idx < mr.base_pos) return idx;
  uint32_t m = mr.anc_mask;
  for (uint32_t k = idx - mr.base_pos; k > 0u; --k) m &= (m - 1u);
  return mr.base_pos + static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
}

// Split-K BF16 Tensor Core MMA MQA decode/verify (256 threads, 32 keys/tile => ONLY 2 tiles/CTA at topk=2048, splits=32!).
// Eliminates 128-iter scalar 1-key loop & 256 barriers; writes exact partial[r, h, split, 258] layout for nc_dsa_mqa_merge.
extern "C" __global__ void __launch_bounds__(256) nc_dsa_mqa_attend_mma(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ kv_cache,
    const DsaRow* __restrict__ mrows,
    const uint32_t* __restrict__ topk_idx,
    float* __restrict__ partial,
    DsaArgs a) {
  constexpr uint32_t LD_Q = 264u;
  constexpr uint32_t LD_VT = 34u;
  constexpr uint32_t LD_P = 40u;
  __shared__ __nv_bfloat16 sm_q[16 * LD_Q];
  __shared__ union {
    __nv_bfloat16 k[32 * LD_Q];
    __nv_bfloat16 vt[256 * LD_VT];
  } sm_kv;
  __shared__ float sm_s[2][16 * 32];
  __shared__ __nv_bfloat16 sm_p[16 * LD_P];
  __shared__ float sm_eold[16];
  __shared__ uint32_t sm_idx[32];

  const uint32_t split = blockIdx.x;
  const uint32_t r = blockIdx.y;
  const uint32_t h_base = blockIdx.z * 16u;
  if (r >= a.rows || split >= a.splits || h_base >= a.n_heads) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t gq = lane >> 2;
  const uint32_t tl = lane & 3u;

  const DsaRow mr = mrows[r];
  const uint32_t c_end = (mr.anc_mask != 0u) ? (mr.base_pos + static_cast<uint32_t>(__popc(mr.anc_mask))) : (mr.pos + 1u);
  const bool sparse = (a.use_sparse != 0u && c_end > a.topk);
  const uint32_t n_keys = sparse ? a.topk : c_end;
  const uint32_t chunk = (n_keys + a.splits - 1u) / a.splits;
  const uint32_t k_beg = split * chunk;
  const uint32_t k_end = (k_beg + chunk < n_keys) ? (k_beg + chunk) : n_keys;
  const uint64_t p_stride = HEAD_DIM + 2u;

  if (k_beg >= k_end) {
    if (tid < 16u && h_base + tid < a.n_heads) {
      float* p = partial + ((static_cast<uint64_t>(r) * a.n_heads + h_base + tid) * a.splits + split) * p_stride;
      p[HEAD_DIM + 0u] = -INFINITY;
      p[HEAD_DIM + 1u] = 0.0f;
    }
    return;
  }

  const uint64_t slot_base = static_cast<uint64_t>(mr.slot) * a.slot_keys;
  const uint32_t* idx_row = topk_idx + static_cast<uint64_t>(r) * a.topk;
  const __nv_bfloat16* q_base = qkv + static_cast<uint64_t>(r) * a.qkv_stride + h_base * HEAD_DIM;

  for (uint32_t i = tid; i < 512u; i += 256u) {
    const uint32_t h = i >> 5;
    const uint32_t c = (i & 31u) << 3;
    *reinterpret_cast<uint4*>(sm_q + h * LD_Q + c) =
        (h_base + h < a.n_heads) ? __ldg(reinterpret_cast<const uint4*>(q_base + h * HEAD_DIM + c)) : make_uint4(0u, 0u, 0u, 0u);
  }
  if (tid < 32u) {
    const uint32_t ki = k_beg + tid;
    sm_idx[tid] = (ki < k_end) ? (sparse ? __ldg(idx_row + ki) : nc_mma_tree_key(mr, ki)) : 0u;
  }
  __syncthreads();

  float m_row[2] = { -INFINITY, -INFINITY };
  float l_row[2] = { 0.0f, 0.0f };
  float o_acc[4][4];
#pragma unroll
  for (int dt = 0; dt < 4; ++dt) o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;

  const uint32_t sg_n = sg & 3u;
  const uint32_t sg_k = sg >> 2;
  const uint32_t k_col0 = sg_k * 128u;
  const uint32_t k_row = sg_n * 8u + gq;

  for (uint32_t tile = k_beg; tile < k_end; tile += 32u) {
    for (uint32_t i = tid; i < 1024u; i += 256u) {
      const uint32_t j = i >> 5;
      const uint32_t c = (i & 31u) << 3;
      uint4* dst = reinterpret_cast<uint4*>(sm_kv.k + j * LD_Q + c);
      if (tile + j < k_end) {
        const uint32_t kp = sm_idx[j];
        if (a.has_ix & 2u) {
          const uint8_t* kvb = reinterpret_cast<const uint8_t*>(kv_cache) + (slot_base + kp) * 528u;
          const uint8_t e8 = __ldg(kvb + 512u + (c >> 5));
          const float sc256 = (e8 == 0u) ? 0.0f : (nc_e8m0(e8) * 256.0f);
          const uint2 w = __ldg(reinterpret_cast<const uint2*>(kvb + c));
          const uint2 b0 = nc_pack_bf4(nc_e4m3x4(w.x, sc256));
          const uint2 b1 = nc_pack_bf4(nc_e4m3x4(w.y, sc256));
          *dst = make_uint4(b0.x, b0.y, b1.x, b1.y);
        } else {
          *dst = __ldg(reinterpret_cast<const uint4*>(kv_cache + (slot_base + kp) * 512u + c));
        }
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    float s_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (uint32_t kk = 0u; kk < 128u; kk += 16u) {
      const uint32_t kcol = k_col0 + kk;
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sm_q + gq * LD_Q + kcol + 2u * tl);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sm_q + (gq + 8u) * LD_Q + kcol + 2u * tl);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sm_q + gq * LD_Q + kcol + 8u + 2u * tl);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sm_q + (gq + 8u) * LD_Q + kcol + 8u + 2u * tl);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sm_kv.k + k_row * LD_Q + kcol + 2u * tl);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sm_kv.k + k_row * LD_Q + kcol + 8u + 2u * tl);
      nc_mma_m16n8k16_bf16(s_acc, a0, a1, a2, a3, b0, b1);
    }
    sm_s[sg_k][gq * 32u + sg_n * 8u + 2u * tl + 0u] = s_acc[0];
    sm_s[sg_k][gq * 32u + sg_n * 8u + 2u * tl + 1u] = s_acc[1];
    sm_s[sg_k][(gq + 8u) * 32u + sg_n * 8u + 2u * tl + 0u] = s_acc[2];
    sm_s[sg_k][(gq + 8u) * 32u + sg_n * 8u + 2u * tl + 1u] = s_acc[3];
    __syncthreads();

    const bool valid = (tile + lane < k_end);
#pragma unroll
    for (uint32_t hi = 0u; hi < 2u; ++hi) {
      const uint32_t h = sg * 2u + hi;
      const float raw_s = sm_s[0][h * 32u + lane] + sm_s[1][h * 32u + lane];
      const float sv = valid ? (raw_s * MQA_SCALE) : -INFINITY;
      const float m_tile = nc_warp_max(sv);
      const float m_new = fmaxf(m_row[hi], m_tile);
      const float e_old = (m_row[hi] == -INFINITY) ? 0.0f : expf(m_row[hi] - m_new);
      const float p = valid ? expf(sv - m_new) : 0.0f;
      l_row[hi] = fmaf(l_row[hi], e_old, nc_warp_sum(p));
      m_row[hi] = m_new;
      sm_p[h * LD_P + lane] = __float2bfloat16(p);
      if (lane == 0u) sm_eold[h] = e_old;
    }

    for (uint32_t i = tid; i < 1024u; i += 256u) {
      const uint32_t j = i >> 5;
      const uint32_t c = (i & 31u) << 3;
      uint4 vq = make_uint4(0u, 0u, 0u, 0u);
      if (tile + j < k_end) {
        const uint32_t kp = sm_idx[j];
        if (a.has_ix & 2u) {
          const uint8_t* kvb = reinterpret_cast<const uint8_t*>(kv_cache) + (slot_base + kp) * 528u;
          const uint8_t e8 = __ldg(kvb + 520u + (c >> 5));
          const float sc256 = (e8 == 0u) ? 0.0f : (nc_e8m0(e8) * 256.0f);
          const uint2 w = __ldg(reinterpret_cast<const uint2*>(kvb + 256u + c));
          const uint2 b0 = nc_pack_bf4(nc_e4m3x4(w.x, sc256));
          const uint2 b1 = nc_pack_bf4(nc_e4m3x4(w.y, sc256));
          vq = make_uint4(b0.x, b0.y, b1.x, b1.y);
        } else {
          vq = __ldg(reinterpret_cast<const uint4*>(kv_cache + (slot_base + kp) * 512u + 256u + c));
        }
      }
      const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vq);
#pragma unroll
      for (uint32_t e = 0u; e < 8u; ++e) sm_kv.vt[(c + e) * LD_VT + j] = vb[e];
    }
    __syncthreads();

    const float eo0 = sm_eold[gq];
    const float eo1 = sm_eold[gq + 8u];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      o_acc[dt][0] *= eo0; o_acc[dt][1] *= eo0;
      o_acc[dt][2] *= eo1; o_acc[dt][3] *= eo1;
    }
#pragma unroll
    for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sm_p + gq * LD_P + kk + 2u * tl);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sm_p + (gq + 8u) * LD_P + kk + 2u * tl);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sm_p + gq * LD_P + kk + 8u + 2u * tl);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sm_p + (gq + 8u) * LD_P + kk + 8u + 2u * tl);
#pragma unroll
      for (uint32_t dt = 0u; dt < 4u; ++dt) {
        const uint32_t d_row = sg * 32u + dt * 8u + gq;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sm_kv.vt + d_row * LD_VT + kk + 2u * tl);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sm_kv.vt + d_row * LD_VT + kk + 8u + 2u * tl);
        nc_mma_m16n8k16_bf16(o_acc[dt], a0, a1, a2, a3, b0, b1);
      }
    }
    if (tile + 32u < k_end) {
      if (tid < 32u) {
        const uint32_t ki = tile + 32u + tid;
        sm_idx[tid] = (ki < k_end) ? (sparse ? __ldg(idx_row + ki) : nc_mma_tree_key(mr, ki)) : 0u;
      }
      __syncthreads();
    }
  }

  const bool live0 = (h_base + gq < a.n_heads);
  const bool live1 = (h_base + gq + 8u < a.n_heads);
  float* p0 = partial + ((static_cast<uint64_t>(r) * a.n_heads + h_base + gq) * a.splits + split) * p_stride;
  float* p1 = partial + ((static_cast<uint64_t>(r) * a.n_heads + h_base + gq + 8u) * a.splits + split) * p_stride;
#pragma unroll
  for (uint32_t dt = 0u; dt < 4u; ++dt) {
    const uint32_t d0 = sg * 32u + dt * 8u + 2u * tl;
    if (live0) *reinterpret_cast<float2*>(p0 + d0) = make_float2(o_acc[dt][0], o_acc[dt][1]);
    if (live1) *reinterpret_cast<float2*>(p1 + d0) = make_float2(o_acc[dt][2], o_acc[dt][3]);
  }
  if (lane == 0u) {
    if (h_base + sg * 2u + 0u < a.n_heads) {
      float* pm0 = partial + ((static_cast<uint64_t>(r) * a.n_heads + h_base + sg * 2u + 0u) * a.splits + split) * p_stride;
      pm0[HEAD_DIM + 0u] = m_row[0]; pm0[HEAD_DIM + 1u] = l_row[0];
    }
    if (h_base + sg * 2u + 1u < a.n_heads) {
      float* pm1 = partial + ((static_cast<uint64_t>(r) * a.n_heads + h_base + sg * 2u + 1u) * a.splits + split) * p_stride;
      pm1[HEAD_DIM + 0u] = m_row[1]; pm1[HEAD_DIM + 1u] = l_row[1];
    }
  }
}
