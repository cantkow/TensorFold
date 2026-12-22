// NemoChonk Wide Residual (3 streams), vectorized single-pass RMSNorm/LayerNorm, barrierless 32-thread Router
#include "nc_common.cuh"

struct WideArgs {
  uint32_t D;
  uint32_t rows;
  float eps;
  float max_forget;
  uint32_t has_extra;
  uint32_t has_read2;
};

struct NormArgs {
  uint32_t D;
  uint32_t x_stride;
  uint32_t y_stride;
  float eps;
};

struct RouteArgs {
  uint32_t experts;
  uint32_t topk;
  float routed_scale;
  uint32_t bias_on_logits;
};

// Embed token IDs and replicate across 3 wide residual streams: streams[r, s, d] = tok_emb[ids[r], d]. Grid: ((D/4 +
extern "C" __global__ void __launch_bounds__(32) nc_router_topk(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    uint32_t* __restrict__ topk_ids,
    float* __restrict__ topk_w,
    RouteArgs a) {
  const uint32_t r = blockIdx.x;
  const uint32_t lane = threadIdx.x;
  const float* lr = logits + static_cast<uint64_t>(r) * a.experts;
  float keys[16], scores[16];
#pragma unroll
  for (uint32_t j = 0; j < 16u; ++j) {
    const uint32_t id = lane + (j << 5);
    if (id < a.experts) {
      const float sc = nc_sigmoid(lr[id]);
      float ky = a.bias_on_logits ? (lr[id] + bias[id]) : (sc + bias[id]);
      if (isnan(ky)) ky = INFINITY;
      keys[j] = ky;
      scores[j] = sc;
    } else {
      keys[j] = -INFINITY;
      scores[j] = 0.0f;
    }
  }

  float picked_scores[16];
  uint32_t picked_ids[16];
  for (uint32_t k = 0; k < a.topk; ++k) {
    float bv = -INFINITY;
    uint32_t bid = 0xFFFFFFFFu;
    float bsc = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) {
      const float kv = keys[j];
      const uint32_t id = lane + (j << 5);
      if (kv > bv || (kv == bv && id < bid)) {
        bv = kv; bid = id; bsc = scores[j];
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
      const uint32_t oid = __shfl_xor_sync(0xFFFFFFFFu, bid, off);
      const float osc = __shfl_xor_sync(0xFFFFFFFFu, bsc, off);
      if (ov > bv || (ov == bv && oid < bid)) { bv = ov; bid = oid; bsc = osc; }
    }
    if ((bid & 31u) == lane) keys[bid >> 5] = -INFINITY;
    if (lane == 0u) {
      picked_ids[k] = bid;
      picked_scores[k] = bsc;
    }
  }
  if (lane == 0u) {
    float sum = 0.0f;
    for (uint32_t k = 0; k < a.topk; ++k) sum += picked_scores[k];
    const float inv = (sum > 0.0f) ? (a.routed_scale / sum) : 0.0f;
    for (uint32_t k = 0; k < a.topk; ++k) {
      topk_ids[static_cast<uint64_t>(r) * a.topk + k] = picked_ids[k];
      topk_w[static_cast<uint64_t>(r) * a.topk + k] = picked_scores[k] * inv;
    }
  }
}

// 2-stage 128-block parallel FP32 argmax over V = 262144 (lower id wins tie, NaN ignored). Grid: (128, rows, 1)
extern "C" __global__ void __launch_bounds__(256) nc_argmax_f32_part(
    const float* __restrict__ logits,
    uint2* __restrict__ parts,
    uint32_t V) {
  __shared__ float sg_val[8];
  __shared__ uint32_t sg_id[8];
  const uint32_t p = blockIdx.x;
  const uint32_t r = blockIdx.y;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  const uint32_t chunk = (V + 127u) / 128u;
  const uint32_t lo = p * chunk;
  const uint32_t hi = (lo + chunk < V) ? (lo + chunk) : V;
  const float* row = logits + static_cast<uint64_t>(r) * V;
  float bv = -INFINITY;
  uint32_t bid = 0xFFFFFFFFu;
  for (uint32_t i = lo + t; i < hi; i += 256u) {
    const float v = row[i];
    if (v > bv || (v == bv && i < bid)) { bv = v; bid = i; }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
    const uint32_t oid = __shfl_down_sync(0xFFFFFFFFu, bid, off);
    if (ov > bv || (ov == bv && oid < bid)) { bv = ov; bid = oid; }
  }
  if (lane == 0u) { sg_val[sg] = bv; sg_id[sg] = bid; }
  __syncthreads();
  if (t == 0u) {
    float v = -INFINITY;
    uint32_t id = 0xFFFFFFFFu;
#pragma unroll
    for (uint32_t g = 0; g < 8u; ++g) {
      if (sg_val[g] > v || (sg_val[g] == v && sg_id[g] < id)) { v = sg_val[g]; id = sg_id[g]; }
    }
    parts[static_cast<uint64_t>(r) * 128u + p] = make_uint2(__float_as_uint(v), id);
  }
}

// Grid: (rows, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128) nc_argmax_f32_join(
    const uint2* __restrict__ parts,
    uint32_t* __restrict__ out) {
  __shared__ float sg_val[4];
  __shared__ uint32_t sg_id[4];
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  const uint2 pr = parts[static_cast<uint64_t>(r) * 128u + t];
  float bv = __uint_as_float(pr.x);
  uint32_t bid = pr.y;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
    const uint32_t oid = __shfl_down_sync(0xFFFFFFFFu, bid, off);
    if (ov > bv || (ov == bv && oid < bid)) { bv = ov; bid = oid; }
  }
  if (lane == 0u) { sg_val[sg] = bv; sg_id[sg] = bid; }
  __syncthreads();
  if (t == 0u) {
    float v = -INFINITY;
    uint32_t id = 0u;
#pragma unroll
    for (uint32_t g = 0; g < 4u; ++g) {
      if (sg_val[g] > v || (sg_val[g] == v && sg_id[g] < id)) { v = sg_val[g]; id = sg_id[g]; }
    }
    out[r] = id;
  }
}

// Fused MTP input prep: embed(ids) + rms_norm(e, norm_e) + rms_norm(h, norm_h) -> concat [e_n, h_n]. Grid: (rows, 1
extern "C" __global__ void __launch_bounds__(256) nc_mtp_prep(
    const uint32_t* __restrict__ ids,
    const __nv_bfloat16* __restrict__ tok_emb_lo,
    const __nv_bfloat16* __restrict__ tok_emb_hi,
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ norm_e,
    const __nv_bfloat16* __restrict__ norm_h,
    __nv_bfloat16* __restrict__ cat_out,
    NormArgs a,
    uint32_t half_v) {
  __shared__ float pe[8], ph[8];
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  const uint32_t D = a.D, D4 = D >> 2;
  const uint32_t tok = ids[r];
  const __nv_bfloat16* e_row = (tok < half_v)
      ? (tok_emb_lo + static_cast<uint64_t>(tok) * D)
      : (tok_emb_hi + static_cast<uint64_t>(tok - half_v) * D);
  const uint2* h_row = reinterpret_cast<const uint2*>(h_in + static_cast<uint64_t>(r) * D);
  float4 ev[8], hv[8];
  float sse = 0.0f, ssh = 0.0f;
  uint32_t cnt = 0;
  for (uint32_t d4 = t; d4 < D4; d4 += 256u) {
    const float4 e4 = nc_load_bf16x4(e_row + d4 * 4u);
    const float4 h4 = nc_bf16x4(h_row[d4]);
    ev[cnt] = e4; hv[cnt] = h4;
    sse += nc_dot4(e4, e4);
    ssh += nc_dot4(h4, h4);
    cnt++;
  }
  sse = nc_warp_sum(sse);
  ssh = nc_warp_sum(ssh);
  if (lane == 0u) { pe[sg] = sse; ph[sg] = ssh; }
  __syncthreads();
  float tote = 0.0f, toth = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) { tote += pe[i]; toth += ph[i]; }
  const float rstde = rsqrtf(tote / static_cast<float>(D) + a.eps);
  const float rstdh = rsqrtf(toth / static_cast<float>(D) + a.eps);
  uint2* dst = reinterpret_cast<uint2*>(cat_out + static_cast<uint64_t>(r) * (2u * D));
  cnt = 0;
  for (uint32_t d4 = t; d4 < D4; d4 += 256u) {
    const float4 nwe = nc_load_bf16x4(norm_e + d4 * 4u);
    const float4 nwh = nc_load_bf16x4(norm_h + d4 * 4u);
    dst[d4] = nc_pack_bf4(make_float4(
        ev[cnt].x * rstde * nwe.x, ev[cnt].y * rstde * nwe.y,
        ev[cnt].z * rstde * nwe.z, ev[cnt].w * rstde * nwe.w));
    dst[D4 + d4] = nc_pack_bf4(make_float4(
        hv[cnt].x * rstdh * nwh.x, hv[cnt].y * rstdh * nwh.y,
        hv[cnt].z * rstdh * nwh.z, hv[cnt].w * rstdh * nwh.w));
    cnt++;
  }
}

// Fused MTP input prep taking pre-reduced BF16 x_emb[rows, D] (for TP=2 vocab-sharded embeddings).
extern "C" __global__ void __launch_bounds__(256) nc_mtp_prep_emb(
    const __nv_bfloat16* __restrict__ x_emb,
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ norm_e,
    const __nv_bfloat16* __restrict__ norm_h,
    __nv_bfloat16* __restrict__ cat_out,
    NormArgs a) {
  __shared__ float pe[8], ph[8];
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  const uint32_t D = a.D, D4 = D >> 2;
  const uint2* e_row = reinterpret_cast<const uint2*>(x_emb + static_cast<uint64_t>(r) * D);
  const uint2* h_row = reinterpret_cast<const uint2*>(h_in + static_cast<uint64_t>(r) * D);
  float4 ev[8], hv[8];
  float sse = 0.0f, ssh = 0.0f;
  uint32_t cnt = 0;
  for (uint32_t d4 = t; d4 < D4; d4 += 256u) {
    const float4 e4 = nc_bf16x4(e_row[d4]);
    const float4 h4 = nc_bf16x4(h_row[d4]);
    ev[cnt] = e4; hv[cnt] = h4;
    sse += nc_dot4(e4, e4);
    ssh += nc_dot4(h4, h4);
    cnt++;
  }
  sse = nc_warp_sum(sse);
  ssh = nc_warp_sum(ssh);
  if (lane == 0u) { pe[sg] = sse; ph[sg] = ssh; }
  __syncthreads();
  float tote = 0.0f, toth = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) { tote += pe[i]; toth += ph[i]; }
  const float rstde = rsqrtf(tote / static_cast<float>(D) + a.eps);
  const float rstdh = rsqrtf(toth / static_cast<float>(D) + a.eps);
  uint2* dst = reinterpret_cast<uint2*>(cat_out + static_cast<uint64_t>(r) * (2u * D));
  cnt = 0;
  for (uint32_t d4 = t; d4 < D4; d4 += 256u) {
    const float4 nwe = nc_load_bf16x4(norm_e + d4 * 4u);
    const float4 nwh = nc_load_bf16x4(norm_h + d4 * 4u);
    dst[d4] = nc_pack_bf4(make_float4(
        ev[cnt].x * rstde * nwe.x, ev[cnt].y * rstde * nwe.y,
        ev[cnt].z * rstde * nwe.z, ev[cnt].w * rstde * nwe.w));
    dst[D4 + d4] = nc_pack_bf4(make_float4(
        hv[cnt].x * rstdh * nwh.x, hv[cnt].y * rstdh * nwh.y,
        hv[cnt].z * rstdh * nwh.z, hv[cnt].w * rstdh * nwh.w));
    cnt++;
  }
}

// Compact accepted non-contiguous speculative tree path rows in exact BF16 DSA KV + FP8 IX caches. Grid: 1, Block: 256.
extern "C" __global__ void __launch_bounds__(256) nc_dsa_compact_path(
    __nv_bfloat16* __restrict__ kv_cache,
    uint8_t* __restrict__ ix_cache,
    uint32_t slot,
    uint32_t slot_keys,
    uint32_t base_pos,
    uint32_t kept,
    uint64_t keep_path,
    uint32_t has_ix) {
  const uint32_t t = threadIdx.x;
  const uint32_t do_ix = has_ix & 1u;
  const uint32_t fp8_kv = (has_ix >> 1u) & 1u;
  const uint64_t sbase = static_cast<uint64_t>(slot) * slot_keys + base_pos;
  for (uint32_t k = 1u; k < kept; ++k) {
    const uint32_t src = static_cast<uint32_t>((keep_path >> (k * 4u)) & 0xFu);
    if (src != k) {
      if (fp8_kv != 0u) {
        const uint8_t* ks = reinterpret_cast<const uint8_t*>(kv_cache) + (sbase + src) * 528u;
        uint8_t* kd = reinterpret_cast<uint8_t*>(kv_cache) + (sbase + k) * 528u;
        kd[t] = ks[t];
        kd[256u + t] = ks[256u + t];
        if (t < 16u) kd[512u + t] = ks[512u + t];
      } else {
        const __nv_bfloat16* ks = kv_cache + (sbase + src) * 512u;
        __nv_bfloat16* kd = kv_cache + (sbase + k) * 512u;
        kd[t] = ks[t];
        kd[256u + t] = ks[256u + t];
      }
      if (do_ix != 0u && t < 132u) {
        ix_cache[(sbase + k) * 132u + t] = ix_cache[(sbase + src) * 132u + t];
      }
    }
    __syncthreads();
  }
}

struct Df2TreeWalkArgs {
  uint32_t slots, rank, top, vocab, max_nodes, root_branch, deep_branch;
  float softcap, inv_t, min_prob;
};

// GPU best-first CandidateSelector tree builder (32 warps, parent[m] < m, cum_p desc); parents_out[15] = count.
extern "C" __global__ void __launch_bounds__(1024) nc_df2_tree_walk(
    const float* __restrict__ UV,
    const uint32_t* __restrict__ UI,
    const __nv_bfloat16* __restrict__ H,
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    Df2TreeWalkArgs a,
    uint32_t* __restrict__ seq,
    float* __restrict__ probs_out,
    int32_t* __restrict__ parents_out) {
  constexpr uint32_t FMAX = 64u;
  __shared__ float ah[256], cscore[32], cprob[32], f_cp[FMAX];
  __shared__ uint32_t f_tok[FMAX], f_dep[FMAX], f_used[FMAX];
  __shared__ int32_t f_par[FMAX];
  __shared__ uint32_t f_len, emitted, exp_tok, exp_slot, done_flag;
  __shared__ int32_t exp_idx;
  __shared__ float exp_cp;
  const uint32_t t = threadIdx.x, sg = t >> 5, lane = t & 31u;
  if (t == 0u) {
    exp_tok = seq[0]; exp_idx = -1; exp_slot = 0u; exp_cp = 1.0f;
    f_len = 0u; emitted = 0u;
    done_flag = (exp_tok >= a.vocab || a.max_nodes == 0u || a.slots == 0u) ? 1u : 0u;
  }
  if (t < FMAX) f_used[t] = 0u;
  __syncthreads();
  const uint32_t max_n = (a.max_nodes < 15u) ? a.max_nodes : 15u;
  for (uint32_t step = 0u; step < max_n; ++step) {
    if (done_flag != 0u) break;
    if (exp_tok < a.vocab && exp_slot < a.slots) {
      if (t < a.rank) {
        ah[t] = nc_bf16_round(__bfloat162float(A[static_cast<uint64_t>(exp_tok) * a.rank + t]) *
                              __bfloat162float(H[static_cast<uint64_t>(exp_slot) * a.rank + t]));
      }
      __syncthreads();
      if (sg < a.top) {
        const uint32_t cand = UI[exp_slot * a.top + sg];
        float acc = 0.0f;
        if (cand < a.vocab) {
          const __nv_bfloat16* br = B + static_cast<uint64_t>(cand) * a.rank;
          if (a.rank == 256u) {
            const uint32_t off = lane * 8u;
            const float4 a0 = *reinterpret_cast<const float4*>(ah + off);
            const float4 a1 = *reinterpret_cast<const float4*>(ah + off + 4u);
            acc = nc_dot4(a0, nc_load_bf16x4(br + off)) + nc_dot4(a1, nc_load_bf16x4(br + off + 4u));
          } else {
            for (uint32_t j = lane; j < a.rank; j += 32u) acc = fmaf(ah[j], __bfloat162float(br[j]), acc);
          }
        }
        const float pair = nc_warp_sum(acc);
        if (lane == 0u) {
          float s = -INFINITY;
          if (cand < a.vocab) {
            s = nc_bf16_round(UV[exp_slot * a.top + sg] + nc_bf16_round(pair));
            if (a.softcap > 0.0f) s = a.softcap * tanhf(s / a.softcap);
          }
          cscore[sg] = isfinite(s) ? s : -INFINITY;
        }
      }
      __syncthreads();
      if (sg == 0u) {
        const float my_s = (lane < a.top) ? cscore[lane] : -INFINITY;
        const float best = nc_warp_max(my_s);
        const float p_num = (lane < a.top && isfinite(my_s) && isfinite(best))
            ? expf((my_s - best) * a.inv_t) : 0.0f;
        const float p_den = nc_warp_sum(p_num);
        if (lane < a.top) cprob[lane] = (p_den > 0.0f && isfinite(my_s)) ? (p_num / p_den) : 0.0f;
      }
      __syncthreads();
      if (t == 0u) {
        const uint32_t rb = (exp_idx < 0) ? a.root_branch : a.deep_branch;
        const uint32_t bcap = (rb < a.top) ? rb : a.top;
        uint32_t picked_mask = 0u;
        for (uint32_t rk = 0u; rk < bcap; ++rk) {
          float best_p = -1.0f;
          uint32_t best_c = 32u;
          for (uint32_t c = 0u; c < a.top; ++c) {
            if ((picked_mask & (1u << c)) != 0u) continue;
            const float pc = cprob[c];
            if (pc > best_p && UI[exp_slot * a.top + c] < a.vocab) { best_p = pc; best_c = c; }
          }
          if (best_c >= a.top || best_p <= 0.0f) break;
          picked_mask |= (1u << best_c);
          const float cp = exp_cp * best_p;
          if (cp < a.min_prob && !(emitted == 0u && f_len == 0u && rk == 0u)) break;
          uint32_t ins = FMAX;
          for (uint32_t j = 0u; j < f_len; ++j) if (f_used[j] == 0u) { ins = j; break; }
          if (ins == FMAX && f_len < FMAX) ins = f_len++;
          if (ins == FMAX) {
            float worst_p = cp;
            for (uint32_t j = 0u; j < FMAX; ++j) if (f_used[j] != 0u && f_cp[j] < worst_p) { worst_p = f_cp[j]; ins = j; }
          }
          if (ins < FMAX) {
            f_tok[ins] = UI[exp_slot * a.top + best_c];
            f_par[ins] = exp_idx; f_dep[ins] = exp_slot; f_cp[ins] = cp; f_used[ins] = 1u;
          }
        }
      }
      __syncthreads();
    }
    if (t == 0u) {
      uint32_t best_j = FMAX;
      float best_cp = -1.0f;
      uint32_t best_dep = 99u;
      for (uint32_t j = 0u; j < f_len; ++j) {
        if (f_used[j] == 0u) continue;
        const float cp = f_cp[j];
        if (cp > best_cp || (cp == best_cp && f_dep[j] < best_dep)) {
          best_cp = cp; best_dep = f_dep[j]; best_j = j;
        }
      }
      if (best_j >= FMAX) {
        done_flag = 1u;
      } else {
        f_used[best_j] = 0u;
        const uint32_t m = emitted;
        seq[1u + m] = f_tok[best_j]; parents_out[m] = f_par[best_j]; probs_out[m] = f_cp[best_j];
        emitted = m + 1u;
        exp_tok = f_tok[best_j]; exp_idx = static_cast<int32_t>(m);
        exp_slot = f_dep[best_j] + 1u; exp_cp = f_cp[best_j];
      }
    }
    __syncthreads();
  }
  if (t == 0u) parents_out[15] = static_cast<int32_t>(emitted);
}

// --- TP=2 / EP=2 helpers (rank-order deterministic reduction + zero-sync step broadcast + EP RMSNorm) ---

struct NcPutWords {
  uint32_t w[96];
};

extern "C" __global__ void __launch_bounds__(128) nc_put_words(
    uint32_t* __restrict__ dst,
    uint32_t n,
    NcPutWords words) {
  const uint32_t i = threadIdx.x;
  if (i < n) dst[i] = words.w[i];
}

// Deterministic rank-order sum of `world` gathered BF16 arrays [world, n] -> dst[n].
extern "C" __global__ void __launch_bounds__(256) nc_reduce_add_bf16(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ gathered,
    uint32_t n,
    uint32_t world) {
  const uint32_t idx = (blockIdx.x * 256u + threadIdx.x) * 4u;
  if (idx + 3u < n) {
    float4 acc = nc_bf16x4(__ldg(reinterpret_cast<const uint2*>(gathered + idx)));
    for (uint32_t r = 1u; r < world; ++r) {
      const float4 v = nc_bf16x4(__ldg(reinterpret_cast<const uint2*>(gathered + static_cast<uint64_t>(r) * n + idx)));
      acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    *reinterpret_cast<uint2*>(dst + idx) = nc_pack_bf4(acc);
  } else {
    for (uint32_t i = idx; i < n; ++i) {
      float s = __bfloat162float(gathered[i]);
      for (uint32_t r = 1u; r < world; ++r) s += __bfloat162float(gathered[static_cast<uint64_t>(r) * n + i]);
      dst[i] = __float2bfloat16(s);
    }
  }
}

// Deterministic rank-order sum of `world` gathered FP32 arrays [world, n] -> dst[n].
extern "C" __global__ void __launch_bounds__(256) nc_reduce_add_f32(
    float* __restrict__ dst,
    const float* __restrict__ gathered,
    uint32_t n,
    uint32_t world) {
  const uint32_t i = blockIdx.x * 256u + threadIdx.x;
  if (i >= n) return;
  float s = gathered[i];
  for (uint32_t r = 1u; r < world; ++r) s += gathered[static_cast<uint64_t>(r) * n + i];
  dst[i] = s;
}

// Fused pack: [a_bf16 (na elems), b_f32 (nb elems)] -> contiguous byte buffer for 1 single RoCE allGather!
extern "C" __global__ void __launch_bounds__(256) nc_pack_bf16_f32(
    uint8_t* __restrict__ dst,
    const __nv_bfloat16* __restrict__ a,
    uint32_t na,
    const float* __restrict__ b,
    uint32_t nb) {
  const uint32_t i = blockIdx.x * 256u + threadIdx.x;
  const uint32_t a_u32 = na >> 1;
  const uint32_t total = a_u32 + nb;
  if (i >= total) return;
  uint32_t* d32 = reinterpret_cast<uint32_t*>(dst);
  if (i < a_u32) {
    d32[i] = reinterpret_cast<const uint32_t*>(a)[i];
  } else {
    d32[i] = reinterpret_cast<const uint32_t*>(b)[i - a_u32];
  }
}

// Fused unpack+reduce for world ranks from 1 RoCE allGather -> out_a (BF16) + out_b (FP32).
extern "C" __global__ void __launch_bounds__(256) nc_unpack_reduce_bf16_f32(
    const uint8_t* __restrict__ gathered,
    __nv_bfloat16* __restrict__ out_a,
    uint32_t na,
    float* __restrict__ out_b,
    uint32_t nb,
    uint32_t world) {
  const uint32_t i = blockIdx.x * 256u + threadIdx.x;
  const uint32_t a_u32 = na >> 1;
  const uint32_t stride_u32 = a_u32 + nb;
  if (i >= stride_u32) return;
  const uint32_t* g32 = reinterpret_cast<const uint32_t*>(gathered);
  if (i < a_u32) {
    const uint32_t u0 = g32[i];
    float2 acc = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
    for (uint32_t r = 1u; r < world; ++r) {
      const uint32_t ur = g32[static_cast<uint64_t>(r) * stride_u32 + i];
      const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ur));
      acc.x += v.x;
      acc.y += v.y;
    }
    reinterpret_cast<uint32_t*>(out_a)[i] = nc_pack_bf2_u32(acc.x, acc.y);
  } else {
    const uint32_t j = i - a_u32;
    float s = __uint_as_float(g32[i]);
    for (uint32_t r = 1u; r < world; ++r) s += __uint_as_float(g32[static_cast<uint64_t>(r) * stride_u32 + i]);
    out_b[j] = s;
  }
}

// RMSNorm FP32 [rows, D] -> BF16 [rows, out_len] slice [out_off..out_off+out_len] with BF16 weight [D]. Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nc_rms_norm_f32_to_bf16(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    uint32_t rows,
    uint32_t D,
    uint32_t out_off,
    uint32_t out_len,
    float eps) {
  __shared__ float sg_ss[8];
  const uint32_t r = blockIdx.x;
  if (r >= rows) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const float* xr = x + static_cast<uint64_t>(r) * D;
  __nv_bfloat16* yr = y + static_cast<uint64_t>(r) * out_len;
  float ss = 0.0f;
  for (uint32_t d = tid; d < D; d += 256u) {
    const float v = xr[d];
    ss = fmaf(v, v, ss);
  }
  ss = nc_warp_sum(ss);
  if (lane == 0u) sg_ss[sg] = ss;
  __syncthreads();
  float tot = 0.0f;
  for (uint32_t g = 0u; g < 8u; ++g) tot += sg_ss[g];
  const float rstd = rsqrtf(tot / static_cast<float>(D) + eps);
  for (uint32_t d = tid; d < out_len; d += 256u) {
    const uint32_t s = out_off + d;
    yr[d] = __float2bfloat16(xr[s] * rstd * __bfloat162float(w[s]));
  }
}

// Join `total_parts` ArgmaxPartOut {float val, uint32_t idx} per row -> local best ArgmaxPartOut per row (for TP=2).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nc_argmax_parts_to_pairs(
    const uint2* __restrict__ parts,
    uint2* __restrict__ best_out,
    uint32_t total_parts) {
  __shared__ float s_v[8];
  __shared__ uint32_t s_i[8];
  const uint32_t row = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint2* rp = parts + static_cast<uint64_t>(row) * total_parts;
  float bv = -INFINITY;
  uint32_t bi = 0xFFFFFFFFu;
  for (uint32_t i = tid; i < total_parts; i += 256u) {
    const uint2 p = rp[i];
    const float v = __uint_as_float(p.x);
    const uint32_t idx = p.y;
    if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
    const uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0u) { s_v[sg] = bv; s_i[sg] = bi; }
  __syncthreads();
  if (tid == 0u) {
    float rv = s_v[0];
    uint32_t ri = s_i[0];
    for (uint32_t w = 1u; w < 8u; ++w) {
      if (s_v[w] > rv || (s_v[w] == rv && s_i[w] < ri)) { rv = s_v[w]; ri = s_i[w]; }
    }
    best_out[row] = make_uint2(__float_as_uint(rv), ri);
  }
}

// Reduce gathered [world, pair_stride] ArgmaxPartOut -> global winning token out_tok[rows].
// Grid: (1, 1, 1), Block: (32, 1, 1).
extern "C" __global__ void __launch_bounds__(32) nc_argmax_pairs_reduce(
    const uint2* __restrict__ gathered,
    uint32_t* __restrict__ out_tok,
    uint32_t rows,
    uint32_t pair_stride,
    uint32_t world) {
  const uint32_t r = threadIdx.x;
  if (r >= rows) return;
  uint2 b = gathered[r];
  float bv = __uint_as_float(b.x);
  uint32_t bi = b.y;
  for (uint32_t w = 1u; w < world; ++w) {
    const uint2 p = gathered[static_cast<uint64_t>(w) * pair_stride + r];
    const float v = __uint_as_float(p.x);
    if (v > bv || (v == bv && p.y < bi)) { bv = v; bi = p.y; }
  }
  out_tok[r] = bi;
}

// Reorder gathered [world, rows, v_local] FP32 logits -> [rows, world * v_local] FP32 logits.
// Grid: ((v_local + 255) / 256, rows, world), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nc_deinterleave_logits(
    const float* __restrict__ gathered,
    float* __restrict__ dst,
    uint32_t rows,
    uint32_t v_local,
    uint32_t world) {
  const uint32_t col = blockIdx.x * 256u + threadIdx.x;
  const uint32_t r = blockIdx.y;
  const uint32_t w = blockIdx.z;
  if (col >= v_local || r >= rows || w >= world) return;
  const uint64_t src_idx = (static_cast<uint64_t>(w) * rows + r) * v_local + col;
  const uint64_t dst_idx = static_cast<uint64_t>(r) * (static_cast<uint64_t>(world) * v_local) + static_cast<uint64_t>(w) * v_local + col;
  dst[dst_idx] = gathered[src_idx];
}
