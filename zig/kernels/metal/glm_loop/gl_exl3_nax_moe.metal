// GLM-5.4 Metal 4 NAX K-contiguous double-buffered uint4 TG-SRAM mixed-BPW MoE (SK=8, 2.0/2.5/3.0/4.0 bpw mul1 & mcg)
// plus 0-ULP row-invariant EXL3 Hadamard + norm/SwiGLU fusion kernels for attention, dense MLP, and shared experts.
#pragma METAL fp contract(off)
#include "gl_common.h"

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

constant constexpr uint GL_NAX_MAX_BUCKETS = 1024u;
constant constexpr uint GL_NAX_NUM_CLS = 8u; // 0..3: h4,5,6,8 mul1; 4..7: h4,5,6,8 mcg

// Exact 72-byte ABI match with exl3_projection.ExpertDescriptor.
struct GlExl3Expert {
  const device uchar* trellis;
  const device ushort* su;
  const device ushort* sv;
  const device half* bias;
  ulong tile_k_stride;
  ulong tile_n_stride;
  uint halves;
  uint codebook;
  uint su_signs;
  uint sv_signs;
  uint has_bias;
  uint reserved;
};
static_assert(sizeof(GlExl3Expert) == 72, "GlExl3Expert ABI mismatch");

struct GlExl3NaxBucket {
  uint expert, offset, count, pad;
};
static_assert(sizeof(GlExl3NaxBucket) == 16, "GlExl3NaxBucket ABI mismatch");

struct GlExl3NaxMoeArgs {
  uint rows, hidden, moe_inter, num_experts;
  uint top_k, bmax, has_shared;
  float routed_scale;
};
static_assert(sizeof(GlExl3NaxMoeArgs) == 32, "GlExl3NaxMoeArgs ABI mismatch");

struct GlExl3NaxPlan {
  uint ind_g[GL_NAX_NUM_CLS][4];
  uint ind_u[GL_NAX_NUM_CLS][4];
  uint ind_d[GL_NAX_NUM_CLS][4];
  uint total_buckets, pairs, bmax, pad0;
  GlExl3NaxBucket buckets[GL_NAX_MAX_BUCKETS];
  uint bidx_g[GL_NAX_NUM_CLS][GL_NAX_MAX_BUCKETS];
  uint bidx_u[GL_NAX_NUM_CLS][GL_NAX_MAX_BUCKETS];
  uint bidx_d[GL_NAX_NUM_CLS][GL_NAX_MAX_BUCKETS];
};

struct GlExl3FuseArgs {
  uint rows, dim;
  uint sv_g_signs, sv_u_signs, su_d_signs;
  uint has_bias_g, has_bias_u, write_norm;
  float eps;
  uint pad0, pad1, pad2;
};
static_assert(sizeof(GlExl3FuseArgs) == 48, "GlExl3FuseArgs ABI mismatch");

inline uint gl_nax_width_cls(uint halves, uint codebook) {
  uint h = 4u;
  if (halves == 4u) h = 0u;
  else if (halves == 5u) h = 1u;
  else if (halves == 6u) h = 2u;
  else if (halves == 8u) h = 3u;
  if (h >= 4u) return GL_NAX_NUM_CLS;
  if (codebook == 2u) return h;
  if (codebook == 1u) return 4u + h;
  return GL_NAX_NUM_CLS;
}

inline float gl_nax_exl3_scale(const device ushort* p, uint i, uint signs) {
  if (signs != 0u) return ((p[i >> 4] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}

inline void gl_nax_fwht128(thread float (&v)[4], uint lane) {
  _Pragma("clang loop unroll(full)") for (uint d = 1u; d < 32u; d <<= 1u) {
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? (peer - v[j]) : (v[j] + peer);
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}

struct GlNaxPlanTg {
  atomic_uint counts[512];
  atomic_uint cursors[512];
  uint sg_cnt[8];
  uint sg_bkt[8];
  uint nb;
  atomic_uint cls_g[GL_NAX_NUM_CLS];
  atomic_uint cls_u[GL_NAX_NUM_CLS];
  atomic_uint cls_d[GL_NAX_NUM_CLS];
  uint b_exp[GL_NAX_MAX_BUCKETS];
};

// Shared TG-resident bucket + per-projection mixed-BPW indirect planner (zero cross-simdgroup device reads).
inline void gl_nax_build_plan_from_counts(
    threadgroup GlNaxPlanTg& s,
    const device GlExl3Expert* desc_g,
    const device GlExl3Expert* desc_u,
    const device GlExl3Expert* desc_d,
    device GlExl3NaxPlan* plan,
    constant GlExl3NaxMoeArgs& a,
    uint tid,
    uint sg,
    uint lane) {
  const uint ne = min(a.num_experts, 512u);
  const uint pairs = a.rows * a.top_k;
  const uint bmax = a.bmax;
  if (tid < GL_NAX_NUM_CLS) {
    atomic_store_explicit(&s.cls_g[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&s.cls_u[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&s.cls_d[tid], 0u, memory_order_relaxed);
  }
  const uint e0 = tid, e1 = tid + 256u;
  const uint c0 = (e0 < ne) ? atomic_load_explicit(&s.counts[e0], memory_order_relaxed) : 0u;
  const uint c1 = (e1 < ne) ? atomic_load_explicit(&s.counts[e1], memory_order_relaxed) : 0u;
  const uint c_sum = c0 + c1;
  const uint nb0 = (c0 + bmax - 1u) / bmax;
  const uint nb1 = (c1 + bmax - 1u) / bmax;
  const uint nb_sum = nb0 + nb1;
  const uint pc = simd_prefix_exclusive_sum(c_sum);
  const uint pb = simd_prefix_exclusive_sum(nb_sum);
  if (lane == 31u) { s.sg_cnt[sg] = pc + c_sum; s.sg_bkt[sg] = pb + nb_sum; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 8u) {
    const uint tc = s.sg_cnt[lane], tb = s.sg_bkt[lane];
    s.sg_cnt[lane] = simd_prefix_exclusive_sum(tc);
    const uint pb_sg = simd_prefix_exclusive_sum(tb);
    s.sg_bkt[lane] = pb_sg;
    if (lane == 7u) {
      const uint nb = min(pb_sg + tb, GL_NAX_MAX_BUCKETS);
      s.nb = nb;
      plan->total_buckets = nb;
      plan->pairs = pairs;
      plan->bmax = bmax;
      plan->pad0 = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint off0 = s.sg_cnt[sg] + pc;
  const uint bo0 = s.sg_bkt[sg] + pb;
  if (e0 < ne) {
    atomic_store_explicit(&s.cursors[e0], off0, memory_order_relaxed);
    uint rem = c0, cur = off0, bi = bo0;
    while (rem > 0u && bi < GL_NAX_MAX_BUCKETS) {
      const uint take = min(rem, bmax);
      plan->buckets[bi] = { e0, cur, take, 0u };
      s.b_exp[bi] = e0;
      ++bi; cur += take; rem -= take;
    }
  }
  if (e1 < ne) {
    const uint off1 = off0 + c0;
    atomic_store_explicit(&s.cursors[e1], off1, memory_order_relaxed);
    uint rem = c1, cur = off1, bi = bo0 + nb0;
    while (rem > 0u && bi < GL_NAX_MAX_BUCKETS) {
      const uint take = min(rem, bmax);
      plan->buckets[bi] = { e1, cur, take, 0u };
      s.b_exp[bi] = e1;
      ++bi; cur += take; rem -= take;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint nb = s.nb;
  for (uint bi = tid; bi < nb; bi += 256u) {
    const uint e = s.b_exp[bi];
    const uint cg = gl_nax_width_cls(desc_g[e].halves, desc_g[e].codebook);
    const uint cu = gl_nax_width_cls(desc_u[e].halves, desc_u[e].codebook);
    const uint cd = gl_nax_width_cls(desc_d[e].halves, desc_d[e].codebook);
    if (cg < GL_NAX_NUM_CLS) {
      const uint pos = atomic_fetch_add_explicit(&s.cls_g[cg], 1u, memory_order_relaxed);
      if (pos < GL_NAX_MAX_BUCKETS) plan->bidx_g[cg][pos] = bi;
    }
    if (cu < GL_NAX_NUM_CLS) {
      const uint pos = atomic_fetch_add_explicit(&s.cls_u[cu], 1u, memory_order_relaxed);
      if (pos < GL_NAX_MAX_BUCKETS) plan->bidx_u[cu][pos] = bi;
    }
    if (cd < GL_NAX_NUM_CLS) {
      const uint pos = atomic_fetch_add_explicit(&s.cls_d[cd], 1u, memory_order_relaxed);
      if (pos < GL_NAX_MAX_BUCKETS) plan->bidx_d[cd][pos] = bi;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < GL_NAX_NUM_CLS) {
    const uint gx_gu = (bmax >= 32u) ? (a.moe_inter >> 6) : (a.moe_inter >> 5);
    const uint gx_dn = (bmax >= 32u) ? (a.hidden >> 6) : (a.hidden >> 5);
    plan->ind_g[tid][0] = gx_gu;
    plan->ind_g[tid][1] = atomic_load_explicit(&s.cls_g[tid], memory_order_relaxed);
    plan->ind_g[tid][2] = 1u;
    plan->ind_g[tid][3] = 0u;
    plan->ind_u[tid][0] = gx_gu;
    plan->ind_u[tid][1] = atomic_load_explicit(&s.cls_u[tid], memory_order_relaxed);
    plan->ind_u[tid][2] = 1u;
    plan->ind_u[tid][3] = 0u;
    plan->ind_d[tid][0] = gx_dn;
    plan->ind_d[tid][1] = atomic_load_explicit(&s.cls_d[tid], memory_order_relaxed);
    plan->ind_d[tid][2] = 1u;
    plan->ind_d[tid][3] = 0u;
  }
}

// 1-TG 256-thread parallel bucketer + per-projection mixed-BPW indirect dispatch planner (general rows).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_exl3_nax_bucket_plan(
    const device uint* picks [[buffer(0)]],
    const device GlExl3Expert* desc_g [[buffer(1)]],
    const device GlExl3Expert* desc_u [[buffer(2)]],
    const device GlExl3Expert* desc_d [[buffer(3)]],
    device GlExl3NaxPlan* plan [[buffer(4)]],
    device uint* bucket_pairs [[buffer(5)]],
    device uint* pair_to_slot [[buffer(6)]],
    constant GlExl3NaxMoeArgs& a [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup GlNaxPlanTg s;
  const uint ne = min(a.num_experts, 512u);
  const uint pairs = a.rows * a.top_k;
  for (uint e = tid; e < ne; e += 256u) atomic_store_explicit(&s.counts[e], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = tid; p < pairs; p += 256u) {
    const uint e = picks[p];
    if (e < ne) atomic_fetch_add_explicit(&s.counts[e], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  gl_nax_build_plan_from_counts(s, desc_g, desc_u, desc_d, plan, a, tid, sg, lane);
  for (uint p = tid; p < pairs; p += 256u) {
    const uint e = picks[p];
    if (e < ne) {
      const uint slot = atomic_fetch_add_explicit(&s.cursors[e], 1u, memory_order_relaxed);
      bucket_pairs[slot] = p;
      pair_to_slot[p] = slot;
    }
  }
}

// Fused 1-TG 256-thread GLM-5.4 router + NAX bucketer + mixed-BPW planner (rows<=8, experts<=512, top_k<=16).
// Zero-spill register-unrolled ne==256 fast path (0-ULP bit-exact match with gl_moe_route_f32 + gl_exl3_nax_bucket_plan).
template <uint SK_MODE>
inline void gl_exl3_nax_route_bucket_impl(
    const device float* logits_in,
    const device float* bias,
    device uint* picks,
    device float* wts,
    const device GlExl3Expert* desc_g,
    const device GlExl3Expert* desc_u,
    const device GlExl3Expert* desc_d,
    device GlExl3NaxPlan* plan,
    device uint* bucket_pairs,
    device uint* pair_to_slot,
    constant GlExl3NaxMoeArgs& a,
    uint k_splits,
    uint tid,
    uint sg,
    uint lane,
    threadgroup GlNaxPlanTg& s,
    threadgroup uint* tg_picks) {
  const uint ne = min(a.num_experts, 512u);
  const uint pairs = a.rows * a.top_k;
  for (uint e = tid; e < ne; e += 256u) atomic_store_explicit(&s.counts[e], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (a.rows <= 16u && a.top_k > 0u && a.top_k <= 16u && ne >= a.top_k && (SK_MODE == 0u || k_splits > 0u)) {
    const ulong ks_stride = ulong(a.rows) * a.num_experts;
    for (uint row = sg; row < a.rows; row += 8u) {
      const ulong r_off = ulong(row) * a.num_experts;
      if (ne == 256u) {
        // Register-resident 8-slot fast path for 256 experts (ZERO TG logits buffer, ZERO stack spills!).
        float sig0, sig1, sig2, sig3, sig4, sig5, sig6, sig7;
        float rk0, rk1, rk2, rk3, rk4, rk5, rk6, rk7;
        auto load_one = [&](uint j) -> float {
          const uint e = lane + (j << 5);
          if (SK_MODE == 2u) {
            // Transposed [rows, N, 4]: single coalesced float4 load (16 B/lane, 32 KB L2-resident)!
            const float4 v = *reinterpret_cast<const device float4*>(logits_in + (r_off + e) * 4u);
            return (v.x + v.y) + (v.z + v.w);
          } else if (SK_MODE == 1u) {
            const device float* p = logits_in + r_off + e;
            float lv = 0.0f;
            uint ks = 0u;
            for (; ks + 3u < k_splits; ks += 4u) {
              lv = (((lv + p[ulong(ks) * ks_stride]) + p[ulong(ks + 1u) * ks_stride]) +
                    p[ulong(ks + 2u) * ks_stride]) + p[ulong(ks + 3u) * ks_stride];
            }
            for (; ks < k_splits; ++ks) lv += p[ulong(ks) * ks_stride];
            return lv;
          } else {
            return logits_in[r_off + e];
          }
        };
        auto prep = [&](uint j, thread float& sg_out, thread float& rk_out) {
          const uint e = lane + (j << 5);
          const float sv = gl_sigmoid(load_one(j));
          const float rv = sv + bias[e];
          sg_out = sv;
          rk_out = isnan(rv) ? -INFINITY : rv;
        };
        prep(0u, sig0, rk0); prep(1u, sig1, rk1); prep(2u, sig2, rk2); prep(3u, sig3, rk3);
        prep(4u, sig4, rk4); prep(5u, sig5, rk5); prep(6u, sig6, rk6); prep(7u, sig7, rk7);

        const uint base = row * a.top_k;
        float wsum = 0.0f;
        for (uint k = 0u; k < a.top_k; ++k) {
          float bv = rk0, bs = sig0; uint be = lane;
          auto cmp = [&](float v, float sv, uint e) {
            if (v > bv || (v == bv && e < be)) { bv = v; bs = sv; be = e; }
          };
          cmp(rk1, sig1, lane + 32u); cmp(rk2, sig2, lane + 64u); cmp(rk3, sig3, lane + 96u);
          cmp(rk4, sig4, lane + 128u); cmp(rk5, sig5, lane + 160u); cmp(rk6, sig6, lane + 192u); cmp(rk7, sig7, lane + 224u);
          _Pragma("clang loop unroll(full)") for (ushort off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(bv, off);
            const uint oe = simd_shuffle_xor(be, off);
            const float os = simd_shuffle_xor(bs, off);
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; bs = os; }
          }
          if ((be & 31u) == lane) {
            const uint bj = be >> 5;
            if (bj == 0u) rk0 = -INFINITY; else if (bj == 1u) rk1 = -INFINITY;
            else if (bj == 2u) rk2 = -INFINITY; else if (bj == 3u) rk3 = -INFINITY;
            else if (bj == 4u) rk4 = -INFINITY; else if (bj == 5u) rk5 = -INFINITY;
            else if (bj == 6u) rk6 = -INFINITY; else rk7 = -INFINITY;
          }
          if (lane == 0u) {
            picks[base + k] = be;
            wts[base + k] = bs;
            tg_picks[base + k] = be;
            wsum += bs;
            atomic_fetch_add_explicit(&s.counts[be], 1u, memory_order_relaxed);
          }
        }
        if (lane == 0u) {
          const float inv = a.routed_scale / (wsum + 1e-20f);
          for (uint k = 0u; k < a.top_k; ++k) wts[base + k] *= inv;
        }
      } else {
        const uint slots_e = (ne + 31u) >> 5;
        float s_sig[16], s_rk[16];
        ushort alive = 0u;
        for (uint j = 0u; j < slots_e; ++j) {
          const uint idx = lane + j * 32u;
          if (idx < ne) {
            float lv = 0.0f;
            if (SK_MODE == 2u) {
              const float4 v = *reinterpret_cast<const device float4*>(logits_in + (r_off + idx) * 4u);
              lv = (v.x + v.y) + (v.z + v.w);
            } else if (SK_MODE == 1u) {
              const device float* p = logits_in + r_off + idx;
              for (uint ks = 0u; ks < k_splits; ++ks) lv += p[ulong(ks) * ks_stride];
            } else {
              lv = logits_in[r_off + idx];
            }
            const float sig = gl_sigmoid(lv);
            const float rk = sig + bias[idx];
            s_sig[j] = sig;
            s_rk[j] = isnan(rk) ? -INFINITY : rk;
            alive |= ushort(1u << j);
          } else {
            s_sig[j] = 0.0f;
            s_rk[j] = -INFINITY;
          }
        }
        const uint base = row * a.top_k;
        float wsum = 0.0f;
        for (uint k = 0u; k < a.top_k; ++k) {
          float best_v = -INFINITY;
          uint best_e = 0xFFFFFFFFu;
          float best_s = 0.0f;
          for (uint j = 0u; j < slots_e; ++j) {
            if ((alive & ushort(1u << j)) == 0u) continue;
            const uint e = lane + j * 32u;
            const float v = s_rk[j];
            if (best_e == 0xFFFFFFFFu || v > best_v || (v == best_v && e < best_e)) {
              best_v = v; best_e = e; best_s = s_sig[j];
            }
          }
          _Pragma("clang loop unroll(full)") for (ushort off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(best_v, off);
            const uint oe = simd_shuffle_xor(best_e, off);
            const float os = simd_shuffle_xor(best_s, off);
            if (oe != 0xFFFFFFFFu && (best_e == 0xFFFFFFFFu || ov > best_v || (ov == best_v && oe < best_e))) {
              best_v = ov; best_e = oe; best_s = os;
            }
          }
          if (best_e < ne && (best_e & 31u) == lane) alive &= ushort(~(1u << (best_e >> 5)));
          if (lane == 0u) {
            picks[base + k] = best_e;
            wts[base + k] = best_s;
            tg_picks[base + k] = best_e;
            wsum += best_s;
            if (best_e < ne) atomic_fetch_add_explicit(&s.counts[best_e], 1u, memory_order_relaxed);
          }
        }
        if (lane == 0u) {
          const float inv = a.routed_scale / (wsum + 1e-20f);
          for (uint k = 0u; k < a.top_k; ++k) wts[base + k] *= inv;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  gl_nax_build_plan_from_counts(s, desc_g, desc_u, desc_d, plan, a, tid, sg, lane);
  for (uint p = tid; p < pairs; p += 256u) {
    const uint e = tg_picks[p];
    if (e < ne) {
      const uint slot = atomic_fetch_add_explicit(&s.cursors[e], 1u, memory_order_relaxed);
      bucket_pairs[slot] = p;
      pair_to_slot[p] = slot;
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void gl_exl3_nax_route_bucket(
    const device float* logits [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device uint* picks [[buffer(2)]],
    device float* wts [[buffer(3)]],
    const device GlExl3Expert* desc_g [[buffer(4)]],
    const device GlExl3Expert* desc_u [[buffer(5)]],
    const device GlExl3Expert* desc_d [[buffer(6)]],
    device GlExl3NaxPlan* plan [[buffer(7)]],
    device uint* bucket_pairs [[buffer(8)]],
    device uint* pair_to_slot [[buffer(9)]],
    constant GlExl3NaxMoeArgs& a [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup GlNaxPlanTg s;
  threadgroup uint tg_picks[256];
  gl_exl3_nax_route_bucket_impl<0u>(logits, bias, picks, wts, desc_g, desc_u, desc_d, plan, bucket_pairs, pair_to_slot, a, 1u, tid, sg, lane, s, tg_picks);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void gl_exl3_nax_route_bucket_sk(
    const device float* logits_sk [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device uint* picks [[buffer(2)]],
    device float* wts [[buffer(3)]],
    const device GlExl3Expert* desc_g [[buffer(4)]],
    const device GlExl3Expert* desc_u [[buffer(5)]],
    const device GlExl3Expert* desc_d [[buffer(6)]],
    device GlExl3NaxPlan* plan [[buffer(7)]],
    device uint* bucket_pairs [[buffer(8)]],
    device uint* pair_to_slot [[buffer(9)]],
    constant GlExl3NaxMoeArgs& a [[buffer(10)]],
    constant uint& k_splits [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup GlNaxPlanTg s;
  threadgroup uint tg_picks[256];
  gl_exl3_nax_route_bucket_impl<1u>(logits_sk, bias, picks, wts, desc_g, desc_u, desc_d, plan, bucket_pairs, pair_to_slot, a, k_splits, tid, sg, lane, s, tg_picks);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void gl_exl3_nax_route_bucket_sk4(
    const device float* logits_sk4 [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device uint* picks [[buffer(2)]],
    device float* wts [[buffer(3)]],
    const device GlExl3Expert* desc_g [[buffer(4)]],
    const device GlExl3Expert* desc_u [[buffer(5)]],
    const device GlExl3Expert* desc_d [[buffer(6)]],
    device GlExl3NaxPlan* plan [[buffer(7)]],
    device uint* bucket_pairs [[buffer(8)]],
    device uint* pair_to_slot [[buffer(9)]],
    constant GlExl3NaxMoeArgs& a [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup GlNaxPlanTg s;
  threadgroup uint tg_picks[256];
  gl_exl3_nax_route_bucket_impl<2u>(logits_sk4, bias, picks, wts, desc_g, desc_u, desc_d, plan, bucket_pairs, pair_to_slot, a, 4u, tid, sg, lane, s, tg_picks);
}

// Fused bucket-contiguous Hadamard input rotation for BOTH gate and up in 1 TG (reads x_norm once, halves TGs!).
[[kernel, max_total_threads_per_threadgroup(32)]] void gl_exl3_nax_rot_in_gu(
    const device ushort* x_norm [[buffer(0)]],
    const device uint* picks [[buffer(1)]],
    const device uint* bucket_pairs [[buffer(2)]],
    const device GlExl3Expert* desc_g [[buffer(3)]],
    const device GlExl3Expert* desc_u [[buffer(4)]],
    device half* x_rot_g [[buffer(5)]],
    device half* x_rot_u [[buffer(6)]],
    constant GlExl3NaxMoeArgs& a [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint slot = tg.y;
  const uint pairs = a.rows * a.top_k;
  const uint base = tg.x * 128u;
  if (slot >= pairs || base >= a.hidden) return;
  const uint pair = bucket_pairs[slot];
  const uint row = pair / a.top_k;
  const uint expert = picks[pair];
  if (expert >= a.num_experts) return;
  const device GlExl3Expert* dg = desc_g + expert;
  const device GlExl3Expert* du = desc_u + expert;
  const device ushort* src = x_norm + ulong(row) * a.hidden + base;
  float xv[4], vg[4], vu[4];
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    const uint c = lane + 32u * j;
    xv[j] = as_type<float>(uint(src[c]) << 16);
    vg[j] = xv[j] * gl_nax_exl3_scale(dg->su, base + c, dg->su_signs);
    vu[j] = xv[j] * gl_nax_exl3_scale(du->su, base + c, du->su_signs);
  }
  gl_nax_fwht128(vg, lane);
  gl_nax_fwht128(vu, lane);
  const ulong dst_off = ulong(slot) * a.hidden + base;
  device half* dst_g = x_rot_g + dst_off;
  device half* dst_u = x_rot_u + dst_off;
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    dst_g[lane + 32u * j] = half(vg[j] * 0.08838834764831845f);
    dst_u[lane + 32u * j] = half(vu[j] * 0.08838834764831845f);
  }
}

// Fused gate/up output Hadamard + unclamped BF16 weighted SwiGLU + down input Hadamard -> act_rot (32 thr/TG).
[[kernel, max_total_threads_per_threadgroup(32)]] void gl_exl3_nax_swiglu_rot(
    const device float* sums_g [[buffer(0)]],
    const device float* sums_u [[buffer(1)]],
    const device float* wts [[buffer(2)]],
    const device uint* picks [[buffer(3)]],
    const device uint* bucket_pairs [[buffer(4)]],
    const device GlExl3Expert* desc_g [[buffer(5)]],
    const device GlExl3Expert* desc_u [[buffer(6)]],
    const device GlExl3Expert* desc_d [[buffer(7)]],
    device half* act_rot [[buffer(8)]],
    constant GlExl3NaxMoeArgs& a [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint slot = tg.y;
  const uint pairs = a.rows * a.top_k;
  const uint base = tg.x * 128u;
  if (slot >= pairs || base >= a.moe_inter) return;
  const uint pair = bucket_pairs[slot];
  const uint expert = picks[pair];
  if (expert >= a.num_experts) return;
  const device GlExl3Expert* gd = desc_g + expert;
  const device GlExl3Expert* ud = desc_u + expert;
  const device GlExl3Expert* dd = desc_d + expert;
  const float w = wts[pair];

  const ulong row_base = ulong(slot) * a.moe_inter + base + lane;
  float vg[4], vu[4];
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    vg[j] = sums_g[row_base + 32u * j];
    vu[j] = sums_u[row_base + 32u * j];
  }
  gl_nax_fwht128(vg, lane);
  gl_nax_fwht128(vu, lane);

  float v[4];
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    float go = (vg[j] * 0.08838834764831845f) * gl_nax_exl3_scale(gd->sv, col, gd->sv_signs);
    if (gd->has_bias != 0u) go += float(gd->bias[col]);
    const float g = float(bfloat(go));
    float uo = (vu[j] * 0.08838834764831845f) * gl_nax_exl3_scale(ud->sv, col, ud->sv_signs);
    if (ud->has_bias != 0u) uo += float(ud->bias[col]);
    const float u = float(bfloat(uo));
    const float s = w * ((g / (1.0f + precise::exp(-g))) * u);
    const float act = float(bfloat(s));
    v[j] = act * gl_nax_exl3_scale(dd->su, col, dd->su_signs);
  }
  gl_nax_fwht128(v, lane);
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    act_rot[row_base + 32u * j] = half(v[j] * 0.08838834764831845f);
  }
}

// Fused down output Hadamard + ascending-expert-id combine + shared add -> BF16 out_h (32 thr/TG -> 48+ TGs at r=1).
[[kernel, max_total_threads_per_threadgroup(32)]] void gl_exl3_nax_combine(
    const device float* sums_d [[buffer(0)]],
    const device bfloat* shared_down [[buffer(1)]],
    const device uint* picks [[buffer(2)]],
    const device uint* pair_to_slot [[buffer(3)]],
    const device GlExl3Expert* desc_d [[buffer(4)]],
    device bfloat* out_h [[buffer(5)]],
    constant GlExl3NaxMoeArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.y;
  const uint base = tg.x * 128u;
  if (row >= a.rows || base >= a.hidden) return;
  const uint tk = min(a.top_k, 16u);
  uint ex[16], sl[16];
  const uint p0 = row * a.top_k;
  for (uint k = 0u; k < tk; ++k) {
    ex[k] = picks[p0 + k];
    sl[k] = pair_to_slot[p0 + k];
  }
  for (uint i = 1u; i < tk; ++i) {
    const uint ke = ex[i], ks = sl[i];
    uint j = i;
    while (j > 0u && ex[j - 1u] > ke) {
      ex[j] = ex[j - 1u];
      sl[j] = sl[j - 1u];
      --j;
    }
    ex[j] = ke;
    sl[j] = ks;
  }

  float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  for (uint k = 0u; k < tk; ++k) {
    const uint e = ex[k];
    if (e >= a.num_experts) continue;
    const device GlExl3Expert* dd = desc_d + e;
    const ulong sbase = ulong(sl[k]) * a.hidden + base + lane;
    float v[4];
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) v[j] = sums_d[sbase + 32u * j];
    gl_nax_fwht128(v, lane);
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      float o = (v[j] * 0.08838834764831845f) * gl_nax_exl3_scale(dd->sv, col, dd->sv_signs);
      if (dd->has_bias != 0u) o += float(dd->bias[col]);
      acc[j] += float(bfloat(o));
    }
  }
  const ulong obase = ulong(row) * a.hidden + base + lane;
  if (a.has_shared != 0u) {
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      acc[j] += float(shared_down[obase + 32u * j]);
    }
  }
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    out_h[obase + 32u * j] = bfloat(acc[j]);
  }
}

// Fused routed down output Hadamard + ascending-expert combine + shared down output Hadamard -> BF16 out_h (0-ULP).
[[kernel, max_total_threads_per_threadgroup(32)]] void gl_exl3_nax_combine_sh(
    const device float* sums_d [[buffer(0)]],
    const device float* shared_sums [[buffer(1)]],
    const device ushort* sh_sv [[buffer(2)]],
    const device half* sh_bias [[buffer(3)]],
    const device uint* picks [[buffer(4)]],
    const device uint* pair_to_slot [[buffer(5)]],
    const device GlExl3Expert* desc_d [[buffer(6)]],
    device bfloat* out_h [[buffer(7)]],
    constant GlExl3NaxMoeArgs& a [[buffer(8)]],
    constant uint2& sh_meta [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.y;
  const uint base = tg.x * 128u;
  if (row >= a.rows || base >= a.hidden) return;
  const uint tk = min(a.top_k, 16u);
  uint ex[16], sl[16];
  const uint p0 = row * a.top_k;
  for (uint k = 0u; k < tk; ++k) {
    ex[k] = picks[p0 + k];
    sl[k] = pair_to_slot[p0 + k];
  }
  for (uint i = 1u; i < tk; ++i) {
    const uint ke = ex[i], ks = sl[i];
    uint j = i;
    while (j > 0u && ex[j - 1u] > ke) {
      ex[j] = ex[j - 1u];
      sl[j] = sl[j - 1u];
      --j;
    }
    ex[j] = ke;
    sl[j] = ks;
  }

  float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  for (uint k = 0u; k < tk; ++k) {
    const uint e = ex[k];
    if (e >= a.num_experts) continue;
    const device GlExl3Expert* dd = desc_d + e;
    const ulong sbase = ulong(sl[k]) * a.hidden + base + lane;
    float v[4];
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) v[j] = sums_d[sbase + 32u * j];
    gl_nax_fwht128(v, lane);
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      float o = (v[j] * 0.08838834764831845f) * gl_nax_exl3_scale(dd->sv, col, dd->sv_signs);
      if (dd->has_bias != 0u) o += float(dd->bias[col]);
      acc[j] += float(bfloat(o));
    }
  }
  const ulong obase = ulong(row) * a.hidden + base + lane;
  if (a.has_shared != 0u) {
    float sv[4];
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) sv[j] = shared_sums[obase + 32u * j];
    gl_nax_fwht128(sv, lane);
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      float o = (sv[j] * 0.08838834764831845f) * gl_nax_exl3_scale(sh_sv, col, sh_meta.x);
      if (sh_meta.y != 0u) o += float(sh_bias[col]);
      acc[j] += float(bfloat(o));
    }
  }
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    out_h[obase + 32u * j] = bfloat(acc[j]);
  }
}

struct GlExl3CombFuseArgs {
  uint sh_sv_signs, sh_has_bias, sh_ks, qa_su_signs;
  float eps;
  uint pad0, pad1, pad2;
};

// Fused MoE combine_sh + residual add + next-layer in_norm RMSNorm + next-layer q_a rot_in (512 thr/row, H<=8192).
// Eliminates sc.h round-trip, next in_norm dispatch/barrier, and next q_a rot_in dispatch/barrier!
[[kernel, max_total_threads_per_threadgroup(512)]] void gl_exl3_nax_combine_sh_add_rms_rot(
    const device float* sums_d [[buffer(0)]],
    const device float* shared_sums [[buffer(1)]],
    const device ushort* sh_sv [[buffer(2)]],
    const device half* sh_bias [[buffer(3)]],
    const device uint* picks [[buffer(4)]],
    const device uint* pair_to_slot [[buffer(5)]],
    const device GlExl3Expert* desc_d [[buffer(6)]],
    device bfloat* residual [[buffer(7)]],
    const device bfloat* norm_w [[buffer(8)]],
    const device ushort* qa_su [[buffer(9)]],
    device bfloat* x_norm [[buffer(10)]],
    device half* qa_rot [[buffer(11)]],
    constant GlExl3NaxMoeArgs& a [[buffer(12)]],
    constant GlExl3CombFuseArgs& f [[buffer(13)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const uint nblk = a.hidden >> 7;
  const uint tk = min(a.top_k, 16u);
  uint ex[16], sl[16];
  const uint p0 = row * a.top_k;
  for (uint k = 0u; k < tk; ++k) {
    ex[k] = picks[p0 + k];
    sl[k] = pair_to_slot[p0 + k];
  }
  for (uint i = 1u; i < tk; ++i) {
    const uint ke = ex[i], ks = sl[i];
    uint j = i;
    while (j > 0u && ex[j - 1u] > ke) {
      ex[j] = ex[j - 1u];
      sl[j] = sl[j - 1u];
      --j;
    }
    ex[j] = ke;
    sl[j] = ks;
  }

  threadgroup float part[16];
  const ulong rbase = ulong(row) * a.hidden;
  const ulong sh_ks_stride = ulong(a.rows) * a.hidden;
  const uint sh_ks = max(f.sh_ks, 1u);
  device bfloat* res = residual + rbase;
  device bfloat* xdst = x_norm + rbase;
  device half* qdst = qa_rot + rbase;
  float rval[4][4];
  float ss = 0.0f;

  _Pragma("clang loop unroll(full)") for (uint bi = 0u; bi < 4u; ++bi) {
    const uint blk = sg + bi * 16u;
    if (blk >= nblk) break;
    const uint base = blk * 128u;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint k = 0u; k < tk; ++k) {
      const uint e = ex[k];
      if (e >= a.num_experts) continue;
      const device GlExl3Expert* dd = desc_d + e;
      const ulong sbase = ulong(sl[k]) * a.hidden + base + lane;
      float v[4];
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) v[j] = sums_d[sbase + 32u * j];
      gl_nax_fwht128(v, lane);
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        const uint col = base + lane + 32u * j;
        float o = (v[j] * 0.08838834764831845f) * gl_nax_exl3_scale(dd->sv, col, dd->sv_signs);
        if (dd->has_bias != 0u) o += float(dd->bias[col]);
        acc[j] += float(bfloat(o));
      }
    }
    if (a.has_shared != 0u) {
      float sv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
      for (uint ks = 0u; ks < sh_ks; ++ks) {
        const ulong sb = ulong(ks) * sh_ks_stride + rbase + base + lane;
        _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) sv[j] += shared_sums[sb + 32u * j];
      }
      gl_nax_fwht128(sv, lane);
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        const uint col = base + lane + 32u * j;
        float o = (sv[j] * 0.08838834764831845f) * gl_nax_exl3_scale(sh_sv, col, f.sh_sv_signs);
        if (f.sh_has_bias != 0u) o += float(sh_bias[col]);
        acc[j] += float(bfloat(o));
      }
    }
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      const float sum_v = float(bfloat(float(bfloat(acc[j])) + float(res[col])));
      res[col] = bfloat(sum_v);
      rval[bi][j] = sum_v;
      ss = fma(sum_v, sum_v, ss);
    }
  }

  ss = gl_simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7])) +
                    ((part[8] + part[9]) + (part[10] + part[11])) + ((part[12] + part[13]) + (part[14] + part[15]));
  const float rstd = precise::rsqrt(tot / float(a.hidden) + f.eps);

  _Pragma("clang loop unroll(full)") for (uint bi = 0u; bi < 4u; ++bi) {
    const uint blk = sg + bi * 16u;
    if (blk >= nblk) break;
    const uint base = blk * 128u;
    float v[4];
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      const float xn = float(bfloat(rval[bi][j] * rstd * float(norm_w[col])));
      xdst[col] = bfloat(xn);
      v[j] = xn * gl_nax_exl3_scale(qa_su, col, f.qa_su_signs);
    }
    gl_nax_fwht128(v, lane);
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      qdst[base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
    }
  }
}

// Fast 1-SG zero-barrier EXL3 dense rot_in BF16 -> FP16 (grid (K/128, rows), tg 32, 0-ULP).
[[kernel, max_total_threads_per_threadgroup(32)]] void gl_exl3_rot_in_bf16(
    const device bfloat* x [[buffer(0)]],
    const device ushort* su [[buffer(1)]],
    device half* rot [[buffer(2)]],
    constant GlExl3FuseArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.y, base = tg.x * 128u;
  if (row >= a.rows || base >= a.dim) return;
  const ulong rbase = ulong(row) * a.dim + base + lane;
  float v[4];
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    v[j] = float(x[rbase + 32u * j]) * gl_nax_exl3_scale(su, col, a.su_d_signs);
  }
  gl_nax_fwht128(v, lane);
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    rot[rbase + 32u * j] = half(v[j] * 0.08838834764831845f);
  }
}

// Full-GPU Pass 1 (grid (H/128, rows), tg 32): MoE combine_sh + residual add -> res + deterministic part_ss[row, blk].
[[kernel, max_total_threads_per_threadgroup(32)]] void gl_exl3_nax_combine_sh_add_ss(
    const device float* sums_d [[buffer(0)]],
    const device float* shared_sums [[buffer(1)]],
    const device ushort* sh_sv [[buffer(2)]],
    const device half* sh_bias [[buffer(3)]],
    const device uint* picks [[buffer(4)]],
    const device uint* pair_to_slot [[buffer(5)]],
    const device GlExl3Expert* desc_d [[buffer(6)]],
    device bfloat* residual [[buffer(7)]],
    device float* part_ss [[buffer(8)]],
    constant GlExl3NaxMoeArgs& a [[buffer(9)]],
    constant GlExl3CombFuseArgs& f [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.y, blk = tg.x, nblk = a.hidden >> 7, base = blk * 128u;
  if (row >= a.rows || blk >= nblk) return;
  const uint tk = min(a.top_k, 16u);
  uint ex[16], sl[16];
  const uint p0 = row * a.top_k;
  for (uint k = 0u; k < tk; ++k) { ex[k] = picks[p0 + k]; sl[k] = pair_to_slot[p0 + k]; }
  for (uint i = 1u; i < tk; ++i) {
    const uint ke = ex[i], ks = sl[i];
    uint j = i;
    while (j > 0u && ex[j - 1u] > ke) { ex[j] = ex[j - 1u]; sl[j] = sl[j - 1u]; --j; }
    ex[j] = ke; sl[j] = ks;
  }
  float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  for (uint k = 0u; k < tk; ++k) {
    const uint e = ex[k];
    if (e >= a.num_experts) continue;
    const device GlExl3Expert* dd = desc_d + e;
    const ulong sbase = ulong(sl[k]) * a.hidden + base + lane;
    float v[4];
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) v[j] = sums_d[sbase + 32u * j];
    gl_nax_fwht128(v, lane);
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      float o = (v[j] * 0.08838834764831845f) * gl_nax_exl3_scale(dd->sv, col, dd->sv_signs);
      if (dd->has_bias != 0u) o += float(dd->bias[col]);
      acc[j] += float(bfloat(o));
    }
  }
  const ulong rbase = ulong(row) * a.hidden;
  const ulong sh_ks_stride = ulong(a.rows) * a.hidden;
  const uint sh_ks = max(f.sh_ks, 1u);
  if (a.has_shared != 0u) {
    float sv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint ks = 0u; ks < sh_ks; ++ks) {
      const ulong sb = ulong(ks) * sh_ks_stride + rbase + base + lane;
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) sv[j] += shared_sums[sb + 32u * j];
    }
    gl_nax_fwht128(sv, lane);
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      float o = (sv[j] * 0.08838834764831845f) * gl_nax_exl3_scale(sh_sv, col, f.sh_sv_signs);
      if (f.sh_has_bias != 0u) o += float(sh_bias[col]);
      acc[j] += float(bfloat(o));
    }
  }
  device bfloat* res = residual + rbase;
  float ss = 0.0f;
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    const float sum_v = float(bfloat(float(bfloat(acc[j])) + float(res[col])));
    res[col] = bfloat(sum_v);
    ss = fma(sum_v, sum_v, ss);
  }
  ss = gl_simd_sum(ss);
  if (lane == 0u) part_ss[row * nblk + blk] = ss;
}

// Full-GPU Pass 1 (grid (D/128, rows), tg 32): dense Split-K rot_out (+ optional residual add) -> dst + part_ss.
// a.pad0 = k_splits, a.pad1 = add_residual (1: dst += o_proj; 0: dst = q_a).
[[kernel, max_total_threads_per_threadgroup(32)]] void gl_exl3_rot_out_add_ss_sk(
    const device float* sums_sk [[buffer(0)]],
    const device ushort* sv [[buffer(1)]],
    const device half* bias [[buffer(2)]],
    device bfloat* dst [[buffer(3)]],
    device float* part_ss [[buffer(4)]],
    constant GlExl3FuseArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.y, blk = tg.x, nblk = a.dim >> 7, base = blk * 128u;
  if (row >= a.rows || blk >= nblk) return;
  const uint k_splits = max(a.pad0, 1u);
  const ulong ks_stride = ulong(a.rows) * a.dim;
  const ulong rbase = ulong(row) * a.dim;
  float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  for (uint ks = 0u; ks < k_splits; ++ks) {
    const ulong pbase = ulong(ks) * ks_stride + rbase + base + lane;
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) v[j] += sums_sk[pbase + 32u * j];
  }
  gl_nax_fwht128(v, lane);
  device bfloat* outp = dst + rbase;
  float ss = 0.0f;
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    float o = (v[j] * 0.08838834764831845f) * gl_nax_exl3_scale(sv, col, a.sv_g_signs);
    if (a.has_bias_g != 0u) o += float(bias[col]);
    const float val = (a.pad1 != 0u) ? float(bfloat(float(bfloat(o)) + float(outp[col]))) : float(bfloat(o));
    outp[col] = bfloat(val);
    ss = fma(val, val, ss);
  }
  ss = gl_simd_sum(ss);
  if (lane == 0u) part_ss[row * nblk + blk] = ss;
}

// Full-GPU Pass 2 (grid (D/128, rows), tg 32, D <= 8192): deterministic partial-ss RMSNorm (+ optional rot_in).
// a.write_norm: write x_norm; a.pad1: do_rot (1: write rot_out via su + FWHT-128).
[[kernel, max_total_threads_per_threadgroup(32)]] void gl_exl3_rms_rot_in_part(
    const device bfloat* src [[buffer(0)]],
    const device float* part_ss [[buffer(1)]],
    const device bfloat* norm_w [[buffer(2)]],
    const device ushort* su [[buffer(3)]],
    device bfloat* x_norm [[buffer(4)]],
    device half* rot_out [[buffer(5)]],
    constant GlExl3FuseArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.y, blk = tg.x, nblk = a.dim >> 7, base = blk * 128u;
  if (row >= a.rows || blk >= nblk) return;
  const device float* ps = part_ss + ulong(row) * nblk;
  float ls = (lane < nblk) ? ps[lane] : 0.0f;
  if (lane + 32u < nblk) ls += ps[lane + 32u];
  const float tot = gl_simd_sum(ls);
  const float rstd = precise::rsqrt(tot / float(a.dim) + a.eps);
  const ulong rbase = ulong(row) * a.dim;
  const device bfloat* sp = src + rbase;
  if (a.pad1 != 0u) {
    float v[4];
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      const float xn = float(bfloat(float(sp[col]) * rstd * float(norm_w[col])));
      if (a.write_norm != 0u) x_norm[rbase + col] = bfloat(xn);
      v[j] = xn * gl_nax_exl3_scale(su, col, a.su_d_signs);
    }
    gl_nax_fwht128(v, lane);
    device half* dp = rot_out + rbase + base + lane;
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      dp[32u * j] = half(v[j] * 0.08838834764831845f);
    }
  } else {
    device bfloat* dp = x_norm + rbase;
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      dp[col] = bfloat(float(sp[col]) * rstd * float(norm_w[col]));
    }
  }
}

// Fast 1-SG zero-barrier EXL3 dense rot_out -> BF16 (grid (N/128, rows), tg 32).
[[kernel, max_total_threads_per_threadgroup(32)]] void gl_exl3_rot_out_bf16(
    const device float* sums [[buffer(0)]],
    const device ushort* sv [[buffer(1)]],
    const device half* bias [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant GlExl3FuseArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.y, base = tg.x * 128u;
  if (row >= a.rows || base >= a.dim) return;
  const ulong rb = ulong(row) * a.dim + base + lane;
  float v[4];
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) v[j] = sums[rb + 32u * j];
  gl_nax_fwht128(v, lane);
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    float o = (v[j] * 0.08838834764831845f) * gl_nax_exl3_scale(sv, col, a.sv_g_signs);
    if (a.has_bias_g != 0u) o += float(bias[col]);
    out[rb + 32u * j] = bfloat(o);
  }
}

// Fused dense/shared EXL3: gate rot_out + up rot_out + BF16 SiLU-mul + down rot_in -> rot_d (32 thr/TG, 0-ULP).
[[kernel, max_total_threads_per_threadgroup(32)]] void gl_exl3_rot_out_silu_rot_in(
    const device float* sums_g [[buffer(0)]],
    const device float* sums_u [[buffer(1)]],
    const device ushort* sv_g [[buffer(2)]],
    const device ushort* sv_u [[buffer(3)]],
    const device ushort* su_d [[buffer(4)]],
    const device half* bias_g [[buffer(5)]],
    const device half* bias_u [[buffer(6)]],
    device half* rot_d [[buffer(7)]],
    constant GlExl3FuseArgs& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.y, base = tg.x * 128u;
  if (row >= a.rows || base >= a.dim) return;
  const ulong rb = ulong(row) * a.dim + base + lane;
  float vg[4], vu[4];
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    vg[j] = sums_g[rb + 32u * j];
    vu[j] = sums_u[rb + 32u * j];
  }
  gl_nax_fwht128(vg, lane);
  gl_nax_fwht128(vu, lane);
  float v[4];
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    float go = (vg[j] * 0.08838834764831845f) * gl_nax_exl3_scale(sv_g, col, a.sv_g_signs);
    if (a.has_bias_g != 0u) go += float(bias_g[col]);
    const float g = float(bfloat(go));
    float uo = (vu[j] * 0.08838834764831845f) * gl_nax_exl3_scale(sv_u, col, a.sv_u_signs);
    if (a.has_bias_u != 0u) uo += float(bias_u[col]);
    const float u = float(bfloat(uo));
    const float act = float(bfloat(gl_silu(g) * u));
    v[j] = act * gl_nax_exl3_scale(su_d, col, a.su_d_signs);
  }
  gl_nax_fwht128(v, lane);
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    rot_d[rb + 32u * j] = half(v[j] * 0.08838834764831845f);
  }
}

// Split-K variant of gl_exl3_rot_out_silu_rot_in (a.pad0 = k_splits): sums FP32 partials [k_splits, rows, dim] in-register.
[[kernel, max_total_threads_per_threadgroup(32)]] void gl_exl3_rot_out_silu_rot_in_sk(
    const device float* sums_g [[buffer(0)]],
    const device float* sums_u [[buffer(1)]],
    const device ushort* sv_g [[buffer(2)]],
    const device ushort* sv_u [[buffer(3)]],
    const device ushort* su_d [[buffer(4)]],
    const device half* bias_g [[buffer(5)]],
    const device half* bias_u [[buffer(6)]],
    device half* rot_d [[buffer(7)]],
    constant GlExl3FuseArgs& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.y, base = tg.x * 128u;
  if (row >= a.rows || base >= a.dim) return;
  const uint k_splits = max(a.pad0, 1u);
  const ulong ks_stride = ulong(a.rows) * a.dim;
  const ulong rb = ulong(row) * a.dim + base + lane;
  float vg[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  float vu[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  for (uint ks = 0u; ks < k_splits; ++ks) {
    const ulong pb = ulong(ks) * ks_stride + rb;
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      vg[j] += sums_g[pb + 32u * j];
      vu[j] += sums_u[pb + 32u * j];
    }
  }
  gl_nax_fwht128(vg, lane);
  gl_nax_fwht128(vu, lane);
  float v[4];
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    float go = (vg[j] * 0.08838834764831845f) * gl_nax_exl3_scale(sv_g, col, a.sv_g_signs);
    if (a.has_bias_g != 0u) go += float(bias_g[col]);
    const float g = float(bfloat(go));
    float uo = (vu[j] * 0.08838834764831845f) * gl_nax_exl3_scale(sv_u, col, a.sv_u_signs);
    if (a.has_bias_u != 0u) uo += float(bias_u[col]);
    const float u = float(bfloat(uo));
    const float act = float(bfloat(gl_silu(g) * u));
    v[j] = act * gl_nax_exl3_scale(su_d, col, a.su_d_signs);
  }
  gl_nax_fwht128(v, lane);
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    rot_d[rb + 32u * j] = half(v[j] * 0.08838834764831845f);
  }
}

// Fused q_a rot_out + q_a_layernorm (+ optional q_a_norm write) + q_b rot_in -> q_b_rot (512 thr/row, D<=4096, 0-ULP).
[[kernel, max_total_threads_per_threadgroup(512)]] void gl_exl3_rot_out_rms_rot_in(
    const device float* sums_qa [[buffer(0)]],
    const device ushort* sv_qa [[buffer(1)]],
    const device half* bias_qa [[buffer(2)]],
    const device bfloat* norm_w [[buffer(3)]],
    const device ushort* su_qb [[buffer(4)]],
    device bfloat* q_a_norm [[buffer(5)]],
    device half* q_b_rot [[buffer(6)]],
    constant GlExl3FuseArgs& a [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const uint nblk = a.dim >> 7;
  threadgroup float part[16];
  float vals[2][4];
  float ss = 0.0f;
  const ulong rbase = ulong(row) * a.dim;
  for (uint bi = 0u; bi < 2u; ++bi) {
    const uint blk = sg + bi * 16u;
    if (blk >= nblk) break;
    const uint base = blk * 128u;
    float v[4];
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) v[j] = sums_qa[rbase + base + lane + 32u * j];
    gl_nax_fwht128(v, lane);
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      float o = (v[j] * 0.08838834764831845f) * gl_nax_exl3_scale(sv_qa, col, a.sv_g_signs);
      if (a.has_bias_g != 0u) o += float(bias_qa[col]);
      const float bv = float(bfloat(o));
      vals[bi][j] = bv;
      ss = fma(bv, bv, ss);
    }
  }
  ss = gl_simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7])) +
                    ((part[8] + part[9]) + (part[10] + part[11])) + ((part[12] + part[13]) + (part[14] + part[15]));
  const float rstd = precise::rsqrt(tot / float(a.dim) + a.eps);
  for (uint bi = 0u; bi < 2u; ++bi) {
    const uint blk = sg + bi * 16u;
    if (blk >= nblk) break;
    const uint base = blk * 128u;
    float v[4];
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      const float nw = float(bfloat(vals[bi][j] * rstd * float(norm_w[col])));
      if (a.write_norm != 0u) q_a_norm[rbase + col] = bfloat(nw);
      v[j] = nw * gl_nax_exl3_scale(su_qb, col, a.su_d_signs);
    }
    gl_nax_fwht128(v, lane);
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      q_b_rot[rbase + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
    }
  }
}

// Fused o_proj rot_out + residual += bf16(o_proj) + post_norm RMSNorm -> x_norm (512 thr/row, 0-ULP row-invariant).
[[kernel, max_total_threads_per_threadgroup(512)]] void gl_exl3_rot_out_add_rms(
    const device float* sums_o [[buffer(0)]],
    const device ushort* sv_o [[buffer(1)]],
    const device half* bias_o [[buffer(2)]],
    device bfloat* residual [[buffer(3)]],
    const device bfloat* norm_w [[buffer(4)]],
    device bfloat* x_norm [[buffer(5)]],
    constant GlExl3FuseArgs& a [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const uint nblk = a.dim >> 7;
  threadgroup float part[16];
  const ulong rbase = ulong(row) * a.dim;
  device bfloat* res = residual + rbase;
  device bfloat* dst = x_norm + rbase;
  float ss = 0.0f;
  for (uint blk = sg; blk < nblk; blk += 16u) {
    const uint base = blk * 128u;
    float v[4];
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) v[j] = sums_o[rbase + base + lane + 32u * j];
    gl_nax_fwht128(v, lane);
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      float o = (v[j] * 0.08838834764831845f) * gl_nax_exl3_scale(sv_o, col, a.sv_g_signs);
      if (a.has_bias_g != 0u) o += float(bias_o[col]);
      const float sum_v = float(bfloat(float(bfloat(o)) + float(res[col])));
      res[col] = bfloat(sum_v);
      ss = fma(sum_v, sum_v, ss);
    }
  }
  ss = gl_simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7])) +
                    ((part[8] + part[9]) + (part[10] + part[11])) + ((part[12] + part[13]) + (part[14] + part[15]));
  const float rstd = precise::rsqrt(tot / float(a.dim) + a.eps);
  // Reuse the exact same per-thread (blk, lane, j) ownership so each thread reads only its own res[col] write.
  for (uint blk = sg; blk < nblk; blk += 16u) {
    const uint base = blk * 128u;
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      dst[col] = bfloat(float(res[col]) * rstd * float(norm_w[col]));
    }
  }
}

// Split-K variant of gl_exl3_rot_out_add_rms (a.pad0 = k_splits): sums FP32 partials [k_splits, rows, dim] in-register.
[[kernel, max_total_threads_per_threadgroup(512)]] void gl_exl3_rot_out_add_rms_sk(
    const device float* sums_sk [[buffer(0)]],
    const device ushort* sv_o [[buffer(1)]],
    const device half* bias_o [[buffer(2)]],
    device bfloat* residual [[buffer(3)]],
    const device bfloat* norm_w [[buffer(4)]],
    device bfloat* x_norm [[buffer(5)]],
    constant GlExl3FuseArgs& a [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const uint nblk = a.dim >> 7;
  const uint k_splits = max(a.pad0, 1u);
  const ulong ks_stride = ulong(a.rows) * a.dim;
  threadgroup float part[16];
  const ulong rbase = ulong(row) * a.dim;
  device bfloat* res = residual + rbase;
  device bfloat* dst = x_norm + rbase;
  float ss = 0.0f;
  for (uint blk = sg; blk < nblk; blk += 16u) {
    const uint base = blk * 128u;
    float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint ks = 0u; ks < k_splits; ++ks) {
      const ulong pbase = ulong(ks) * ks_stride + rbase + base + lane;
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) v[j] += sums_sk[pbase + 32u * j];
    }
    gl_nax_fwht128(v, lane);
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      float o = (v[j] * 0.08838834764831845f) * gl_nax_exl3_scale(sv_o, col, a.sv_g_signs);
      if (a.has_bias_g != 0u) o += float(bias_o[col]);
      const float sum_v = float(bfloat(float(bfloat(o)) + float(res[col])));
      res[col] = bfloat(sum_v);
      ss = fma(sum_v, sum_v, ss);
    }
  }
  ss = gl_simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7])) +
                    ((part[8] + part[9]) + (part[10] + part[11])) + ((part[12] + part[13]) + (part[14] + part[15]));
  const float rstd = precise::rsqrt(tot / float(a.dim) + a.eps);
  for (uint blk = sg; blk < nblk; blk += 16u) {
    const uint base = blk * 128u;
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      dst[col] = bfloat(float(res[col]) * rstd * float(norm_w[col]));
    }
  }
}

// Split-K variant of gl_exl3_rot_out_rms_rot_in (a.pad0 = k_splits): sums FP32 partials [k_splits, rows, dim] in-register.
[[kernel, max_total_threads_per_threadgroup(512)]] void gl_exl3_rot_out_rms_rot_in_sk(
    const device float* sums_sk [[buffer(0)]],
    const device ushort* sv_qa [[buffer(1)]],
    const device half* bias_qa [[buffer(2)]],
    const device bfloat* norm_w [[buffer(3)]],
    const device ushort* su_qb [[buffer(4)]],
    device bfloat* q_a_norm [[buffer(5)]],
    device half* q_b_rot [[buffer(6)]],
    constant GlExl3FuseArgs& a [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const uint nblk = a.dim >> 7;
  const uint k_splits = max(a.pad0, 1u);
  const ulong ks_stride = ulong(a.rows) * a.dim;
  threadgroup float part[16];
  float vals[2][4];
  float ss = 0.0f;
  const ulong rbase = ulong(row) * a.dim;
  for (uint bi = 0u; bi < 2u; ++bi) {
    const uint blk = sg + bi * 16u;
    if (blk >= nblk) break;
    const uint base = blk * 128u;
    float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint ks = 0u; ks < k_splits; ++ks) {
      const ulong pbase = ulong(ks) * ks_stride + rbase + base + lane;
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) v[j] += sums_sk[pbase + 32u * j];
    }
    gl_nax_fwht128(v, lane);
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      float o = (v[j] * 0.08838834764831845f) * gl_nax_exl3_scale(sv_qa, col, a.sv_g_signs);
      if (a.has_bias_g != 0u) o += float(bias_qa[col]);
      const float bv = float(bfloat(o));
      vals[bi][j] = bv;
      ss = fma(bv, bv, ss);
    }
  }
  ss = gl_simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7])) +
                    ((part[8] + part[9]) + (part[10] + part[11])) + ((part[12] + part[13]) + (part[14] + part[15]));
  const float rstd = precise::rsqrt(tot / float(a.dim) + a.eps);
  for (uint bi = 0u; bi < 2u; ++bi) {
    const uint blk = sg + bi * 16u;
    if (blk >= nblk) break;
    const uint base = blk * 128u;
    float v[4];
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      const float nw = float(bfloat(vals[bi][j] * rstd * float(norm_w[col])));
      if (a.write_norm != 0u) q_a_norm[rbase + col] = bfloat(nw);
      v[j] = nw * gl_nax_exl3_scale(su_qb, col, a.su_d_signs);
    }
    gl_nax_fwht128(v, lane);
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      q_b_rot[rbase + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
    }
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

inline short2 gl_nax_frag_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

inline half gl_nax_mcg_half(ushort s) {
  const uint x = ((uint(s) * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const half2 p = as_type<half2>(x);
  return p.x + p.y;
}

inline half2 gl_nax_mul1_h2(ushort s0, ushort s1) {
  const uint x0 = uint(s0) * 0x83DCD12Du, x1 = uint(s1) * 0x83DCD12Du;
  const half2 p0 = as_type<half2>(((x0 & 0x00FF00FFu) + ((x0 >> 8u) & 0x00FF00FFu)) ^ 0xE5FF6400u);
  const half2 p1 = as_type<half2>(((x1 & 0x00FF00FFu) + ((x1 >> 8u) & 0x00FF00FFu)) ^ 0xE5FF6400u);
  const half sc = as_type<half>(ushort(0x1EEE)), of = as_type<half>(ushort(0x1D12));
  return half2(fma(p0.x + p0.y, sc, of), fma(p1.x + p1.y, sc, of));
}

template <uint B>
inline ushort gl_nax_ext16(uint w0, uint w1, uint w2) {
  constexpr uint wi = B >> 5, bo = B & 31u;
  const uint hi = (wi == 0u) ? w0 : (wi == 1u ? w1 : w2);
  const uint lo = (wi == 0u) ? w1 : w2;
  if constexpr (bo <= 16u) return ushort(hi >> (16u - bo));
  else return ushort(uint(as_type<ulong>(uint2(lo, hi)) >> (48u - bo)));
}

template <uint HALVES, bool IS_MCG, typename R>
inline void gl_exl3_nax_decode_tg(const threadgroup uint* st, uint w32, uint s0, uint s1, uint s2, uint s3,
                                  uint rs, thread R& right) {
  const uint a0 = st[s0], a1 = st[s1], a2 = st[s2];
  const uint b0 = st[w32 + s0], b1 = st[w32 + s1], b2 = st[w32 + s2];
  const uint w0a = uint(as_type<ulong>(uint2(a1, a0)) >> rs);
  const uint w1a = uint(as_type<ulong>(uint2(a2, a1)) >> rs);
  const uint w0b = uint(as_type<ulong>(uint2(b1, b0)) >> rs);
  const uint w1b = uint(as_type<ulong>(uint2(b2, b1)) >> rs);
  uint w2a = 0u, w2b = 0u;
  if constexpr (HALVES >= 8u) {
    const uint a3 = st[s3], b3 = st[w32 + s3];
    w2a = uint(as_type<ulong>(uint2(a3, a2)) >> rs);
    w2b = uint(as_type<ulong>(uint2(b3, b2)) >> rs);
  }
  constexpr uint H = HALVES, O1 = (H + 1u) >> 1;
  auto pair = [&](ushort sa, ushort sb) -> half2 {
    if constexpr (IS_MCG) return half2(gl_nax_mcg_half(sa), gl_nax_mcg_half(sb));
    else return gl_nax_mul1_h2(sa, sb);
  };
  half2 p;
  p = pair(gl_nax_ext16<0u>(w0a, w1a, w2a), gl_nax_ext16<O1>(w0a, w1a, w2a));
  right[0] = p.x; right[1] = p.y;
  p = pair(gl_nax_ext16<4u * H>(w0a, w1a, w2a), gl_nax_ext16<4u * H + O1>(w0a, w1a, w2a));
  right[2] = p.x; right[3] = p.y;
  p = pair(gl_nax_ext16<2u * H>(w0a, w1a, w2a), gl_nax_ext16<2u * H + O1>(w0a, w1a, w2a));
  right[4] = p.x; right[5] = p.y;
  p = pair(gl_nax_ext16<6u * H>(w0a, w1a, w2a), gl_nax_ext16<6u * H + O1>(w0a, w1a, w2a));
  right[6] = p.x; right[7] = p.y;
  p = pair(gl_nax_ext16<0u>(w0b, w1b, w2b), gl_nax_ext16<O1>(w0b, w1b, w2b));
  right[8] = p.x; right[9] = p.y;
  p = pair(gl_nax_ext16<4u * H>(w0b, w1b, w2b), gl_nax_ext16<4u * H + O1>(w0b, w1b, w2b));
  right[10] = p.x; right[11] = p.y;
  p = pair(gl_nax_ext16<2u * H>(w0b, w1b, w2b), gl_nax_ext16<2u * H + O1>(w0b, w1b, w2b));
  right[12] = p.x; right[13] = p.y;
  p = pair(gl_nax_ext16<6u * H>(w0b, w1b, w2b), gl_nax_ext16<6u * H + O1>(w0b, w1b, w2b));
  right[14] = p.x; right[15] = p.y;
}

// Double-buffered 128-bit uint4 TG-SRAM Metal 4 NAX MoE (SK=8, 256 thr/TG: 0-ULP bit-exact across m1/m8/m16).
template <uint HALVES, bool IS_MCG, uint SK, uint MAX_M>
inline void gl_exl3_nax_moe_u4_impl(
    const device half* X,
    const device GlExl3Expert* desc,
    const device GlExl3NaxPlan* plan,
    const device uint* bidx,
    device float* sums,
    uint k_dim,
    uint n_dim,
    uint2 tg,
    ushort sg,
    ushort lane,
    threadgroup uint* smem,
    threadgroup float* part) {
  constexpr uint W32 = 4u * HALVES, RING = 128u * HALVES, E0 = HALVES >> 1;
  constexpr uint TILE_B = 32u * HALVES, U4P = 4u * HALVES, U4S = 2u * HALVES;
  const GlExl3NaxBucket b = plan->buckets[bidx[tg.y]];
  const uint b_off = b.offset, count = b.count;
  const device GlExl3Expert* d = desc + b.expert;
  const uint w0 = 32u * tg.x, k_tiles = k_dim >> 4;
  const uint kt0 = (k_tiles * uint(sg)) / SK;
  const uint kt1 = (k_tiles * (uint(sg) + 1u)) / SK;
  const uint steps = kt1 - kt0;

  const short2 home = gl_nax_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint p0 = (4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3);
  const uint start0 = ((p0 >> 1) * HALVES + E0 + RING - 16u) % RING;
  const uint s0 = start0 >> 5, rs = 32u - (start0 & 31u);
  const uint s1 = (s0 + 1u == W32) ? 0u : (s0 + 1u);
  const uint s2 = (s1 + 1u == W32) ? 0u : (s1 + 1u);
  const uint s3 = (s2 + 1u == W32) ? 0u : (s2 + 1u);

  const device uchar* r0 = d->trellis + ulong(tg.x) * d->tile_n_stride + ulong(kt0) * ulong(TILE_B);
  const bool live0 = (MAX_M == 1u) ? (hy == 0u) : (hy < count);
  const bool live1 = (MAX_M > 8u) && ((hy + 8u) < count);
  const uint xr0 = b_off + (live0 ? hy : 0u);
  const uint xr1 = b_off + (live1 ? (hy + 8u) : 0u);
  const device half* x0 = X + ulong(xr0) * k_dim + hx + 16u * kt0;
  const device half* x1 = X + ulong(xr1) * k_dim + hx + 16u * kt0;

  threadgroup uint* st_base = smem + uint(sg) * 256u;
  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  _Pragma("clang loop unroll(full)") for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
  if constexpr (MAX_M <= 8u) { left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0); }

  if constexpr (HALVES == 4u) {
    // 4 K-steps per 512 B uint4 burst (all 32 lanes active), ping-ponged -> 0.25 barriers/step!
    const uint quads = steps & ~3u;
    if (quads > 0u) {
      const device uint4* rp = reinterpret_cast<const device uint4*>(r0);
      uint4 reg0 = rp[lane];
      rp += 32u;
      for (uint step = 0u; step < quads; step += 4u) {
        threadgroup uint* st = st_base + (((step >> 2) & 1u) << 7);
        reinterpret_cast<threadgroup uint4*>(st)[lane] = reg0;
        if (step + 4u < quads) { reg0 = rp[lane]; rp += 32u; }
        const half4 lx0 = live0 ? *(const device half4*)(x0 + 0u) : half4(half(0.0));
        const half4 lx1 = live0 ? *(const device half4*)(x0 + 16u) : half4(half(0.0));
        const half4 lx2 = live0 ? *(const device half4*)(x0 + 32u) : half4(half(0.0));
        const half4 lx3 = live0 ? *(const device half4*)(x0 + 48u) : half4(half(0.0));
        x0 += 64u;
        half4 rx0 = half4(half(0.0)), rx1 = half4(half(0.0)), rx2 = half4(half(0.0)), rx3 = half4(half(0.0));
        if constexpr (MAX_M > 8u) if (live1) {
          rx0 = *(const device half4*)(x1 + 0u);
          rx1 = *(const device half4*)(x1 + 16u);
          rx2 = *(const device half4*)(x1 + 32u);
          rx3 = *(const device half4*)(x1 + 48u);
          x1 += 64u;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        gl_exl3_nax_decode_tg<4u, IS_MCG>(st + 0u, W32, s0, s1, s2, s3, rs, right);
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        if constexpr (MAX_M > 8u) { left[4] = rx0[0]; left[5] = rx0[1]; left[6] = rx0[2]; left[7] = rx0[3]; }
        op.run(left, right, acc);
        gl_exl3_nax_decode_tg<4u, IS_MCG>(st + 32u, W32, s0, s1, s2, s3, rs, right);
        left[0] = lx1[0]; left[1] = lx1[1]; left[2] = lx1[2]; left[3] = lx1[3];
        if constexpr (MAX_M > 8u) { left[4] = rx1[0]; left[5] = rx1[1]; left[6] = rx1[2]; left[7] = rx1[3]; }
        op.run(left, right, acc);
        gl_exl3_nax_decode_tg<4u, IS_MCG>(st + 64u, W32, s0, s1, s2, s3, rs, right);
        left[0] = lx2[0]; left[1] = lx2[1]; left[2] = lx2[2]; left[3] = lx2[3];
        if constexpr (MAX_M > 8u) { left[4] = rx2[0]; left[5] = rx2[1]; left[6] = rx2[2]; left[7] = rx2[3]; }
        op.run(left, right, acc);
        gl_exl3_nax_decode_tg<4u, IS_MCG>(st + 96u, W32, s0, s1, s2, s3, rs, right);
        left[0] = lx3[0]; left[1] = lx3[1]; left[2] = lx3[2]; left[3] = lx3[3];
        if constexpr (MAX_M > 8u) { left[4] = rx3[0]; left[5] = rx3[1]; left[6] = rx3[2]; left[7] = rx3[3]; }
        op.run(left, right, acc);
      }
      r0 += ulong(quads) * ulong(TILE_B);
    }
    if (quads > 0u && quads < steps) simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = quads; step < steps; ++step) {
      threadgroup uint* st = st_base + ((step & 1u) << 7);
      const device uint4* rp = reinterpret_cast<const device uint4*>(r0);
      if (lane < 8u) reinterpret_cast<threadgroup uint4*>(st)[lane] = rp[lane];
      r0 += TILE_B;
      const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
      x0 += 16u;
      half4 lx2 = half4(half(0.0));
      if constexpr (MAX_M > 8u) if (live1) { lx2 = *(const device half4*)x1; x1 += 16u; }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      gl_exl3_nax_decode_tg<4u, IS_MCG>(st, W32, s0, s1, s2, s3, rs, right);
      left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
      if constexpr (MAX_M > 8u) { left[4] = lx2[0]; left[5] = lx2[1]; left[6] = lx2[2]; left[7] = lx2[3]; }
      op.run(left, right, acc);
    }
  } else {
    const uint pairs = steps & ~1u;
    if (pairs > 0u) {
      const device uint4* rp = reinterpret_cast<const device uint4*>(r0);
      uint4 reg0 = (U4P >= 32u || lane < U4P) ? rp[lane] : uint4(0u);
      r0 += 2u * TILE_B;
      for (uint step = 0u; step < pairs; step += 2u) {
        threadgroup uint* st = st_base + (((step >> 1) & 1u) << 7);
        threadgroup uint4* sp = reinterpret_cast<threadgroup uint4*>(st);
        if (U4P >= 32u || lane < U4P) sp[lane] = reg0;
        if (step + 2u < pairs) {
          const device uint4* nrp = reinterpret_cast<const device uint4*>(r0);
          if (U4P >= 32u || lane < U4P) reg0 = nrp[lane];
          r0 += 2u * TILE_B;
        }
        const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
        const half4 lx1 = live0 ? *(const device half4*)(x0 + 16u) : half4(half(0.0));
        x0 += 32u;
        half4 lx2 = half4(half(0.0)), lx3 = half4(half(0.0));
        if constexpr (MAX_M > 8u) if (live1) {
          lx2 = *(const device half4*)x1;
          lx3 = *(const device half4*)(x1 + 16u);
          x1 += 32u;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        gl_exl3_nax_decode_tg<HALVES, IS_MCG>(st, W32, s0, s1, s2, s3, rs, right);
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        if constexpr (MAX_M > 8u) { left[4] = lx2[0]; left[5] = lx2[1]; left[6] = lx2[2]; left[7] = lx2[3]; }
        op.run(left, right, acc);
        gl_exl3_nax_decode_tg<HALVES, IS_MCG>(st + 2u * W32, W32, s0, s1, s2, s3, rs, right);
        left[0] = lx1[0]; left[1] = lx1[1]; left[2] = lx1[2]; left[3] = lx1[3];
        if constexpr (MAX_M > 8u) { left[4] = lx3[0]; left[5] = lx3[1]; left[6] = lx3[2]; left[7] = lx3[3]; }
        op.run(left, right, acc);
      }
    }
    if ((steps & 1u) != 0u) {
      threadgroup uint* st = st_base + (((pairs >> 1) & 1u) << 7);
      const device uint4* rp = reinterpret_cast<const device uint4*>(r0);
      threadgroup uint4* sp = reinterpret_cast<threadgroup uint4*>(st);
      if (U4S >= 32u || lane < U4S) sp[lane] = rp[lane];
      const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
      half4 lx2 = half4(half(0.0));
      if constexpr (MAX_M > 8u) if (live1) lx2 = *(const device half4*)x1;
      simdgroup_barrier(mem_flags::mem_threadgroup);
      gl_exl3_nax_decode_tg<HALVES, IS_MCG>(st, W32, s0, s1, s2, s3, rs, right);
      left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
      if constexpr (MAX_M > 8u) { left[4] = lx2[0]; left[5] = lx2[1]; left[6] = lx2[2]; left[7] = lx2[3]; }
      op.run(left, right, acc);
    }
  }

  constexpr uint PM = (MAX_M == 1u) ? 1u : 8u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (live0) {
    const uint pb = (uint(sg) * PM + ((MAX_M == 1u) ? 0u : hy)) * 32u + hx;
    _Pragma("clang loop unroll(full)") for (short e = 0; e < 4; ++e) {
      part[pb + uint(e)] = acc[e];
      part[pb + 16u + uint(e)] = acc[8 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if constexpr (MAX_M == 1u) {
    if (sg == 0u) {
      float v = part[lane];
      _Pragma("clang loop unroll(full)") for (uint o = 1u; o < SK; ++o) v += part[o * 32u + lane];
      sums[ulong(b_off) * n_dim + w0 + lane] = v;
    }
  } else {
    const uint c_lo = min(count, 8u);
    for (uint r = uint(sg); r < c_lo; r += SK) {
      float v = part[r * 32u + lane];
      _Pragma("clang loop unroll(full)") for (uint o = 1u; o < SK; ++o) v += part[(o * 8u + r) * 32u + lane];
      sums[ulong(b_off + r) * n_dim + w0 + lane] = v;
    }
    if constexpr (MAX_M > 8u) if (count > 8u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (live1) {
        const uint pb = (uint(sg) * 8u + hy) * 32u + hx;
        _Pragma("clang loop unroll(full)") for (short e = 0; e < 4; ++e) {
          part[pb + uint(e)] = acc[4 + e];
          part[pb + 16u + uint(e)] = acc[12 + e];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint c_hi = count - 8u;
      for (uint r = uint(sg); r < c_hi; r += SK) {
        float v = part[r * 32u + lane];
        _Pragma("clang loop unroll(full)") for (uint o = 1u; o < SK; ++o) v += part[(o * 8u + r) * 32u + lane];
        sums[ulong(b_off + 8u + r) * n_dim + w0 + lane] = v;
      }
    }
  }
}

#define GL_NAX_MOE_U4(NAME, H, MCG, SK, MAX_M) \
[[kernel, max_total_threads_per_threadgroup((SK) * 32)]] void NAME( \
    const device half* X [[buffer(0)]], const device GlExl3Expert* desc [[buffer(1)]], \
    const device GlExl3NaxPlan* plan [[buffer(2)]], const device uint* bidx [[buffer(3)]], \
    device float* sums [[buffer(4)]], constant uint2& kn [[buffer(5)]], \
    uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
  alignas(16) threadgroup union { uint smem[(SK) * 256u]; float part[(SK) * ((MAX_M) == 1u ? 1u : 8u) * 32u]; } u; \
  gl_exl3_nax_moe_u4_impl<H, MCG, SK, MAX_M>(X, desc, plan, bidx, sums, kn.x, kn.y, tg, sg, lane, u.smem, u.part); \
}

// Grouped Metal 4 NAX p64 EXL3 MoE prefill (2 SGs = 64 thr/TG -> N=64 x M<=64, zero Split-K/TG barriers).
template <uint HALVES, bool IS_MCG>
inline void gl_exl3_nax_moe_p64_impl(
    const device half* X,
    const device GlExl3Expert* desc,
    const device GlExl3NaxPlan* plan,
    const device uint* bidx,
    device float* sums,
    uint k_dim,
    uint n_dim,
    uint2 tg,
    ushort sg,
    ushort lane,
    threadgroup uint* smem) {
  constexpr uint W32 = 4u * HALVES, RING = 128u * HALVES, E0 = HALVES >> 1;
  constexpr uint TILE_B = 32u * HALVES, U4P = 4u * HALVES, U4S = 2u * HALVES;
  const uint n32_idx = tg.x * 2u + uint(sg);
  const uint w0 = n32_idx * 32u;
  if (w0 >= n_dim) return;
  const GlExl3NaxBucket b = plan->buckets[bidx[tg.y]];
  const uint b_off = b.offset, count = b.count;
  if (count == 0u) return;
  const device GlExl3Expert* d = desc + b.expert;
  const uint k_tiles = k_dim >> 4;

  const short2 home = gl_nax_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint p0 = (4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3);
  const uint start0 = ((p0 >> 1) * HALVES + E0 + RING - 16u) % RING;
  const uint s0 = start0 >> 5, rs = 32u - (start0 & 31u);
  const uint s1 = (s0 + 1u == W32) ? 0u : (s0 + 1u);
  const uint s2 = (s1 + 1u == W32) ? 0u : (s1 + 1u);
  const uint s3 = (s2 + 1u == W32) ? 0u : (s2 + 1u);

  const bool c1 = count > 16u, c2 = count > 32u, c3 = count > 48u;
  bool lv[8];
  const device half* xp[8];
  _Pragma("clang loop unroll(full)") for (uint m = 0u; m < 8u; ++m) {
    const uint rr = m * 8u + hy;
    lv[m] = (rr < count);
    xp[m] = X + ulong(b_off + (lv[m] ? rr : 0u)) * k_dim + hx;
  }
  const device uchar* r0 = d->trellis + ulong(n32_idx) * d->tile_n_stride;
  threadgroup uint* st_base = smem + uint(sg) * 256u;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc2 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc3 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  _Pragma("clang loop unroll(full)") for (short e = 0; e < 16; ++e) {
    acc0[e] = 0.0f; acc1[e] = 0.0f; acc2[e] = 0.0f; acc3[e] = 0.0f;
  }

  auto mma_step = [&](uint k_off) {
    {
      const half4 a = lv[0] ? *(const device half4*)(xp[0] + k_off) : half4(half(0.0));
      const half4 b1 = lv[1] ? *(const device half4*)(xp[1] + k_off) : half4(half(0.0));
      left[0] = a[0]; left[1] = a[1]; left[2] = a[2]; left[3] = a[3];
      left[4] = b1[0]; left[5] = b1[1]; left[6] = b1[2]; left[7] = b1[3];
      op.run(left, right, acc0);
    }
    if (c1) {
      const half4 a = lv[2] ? *(const device half4*)(xp[2] + k_off) : half4(half(0.0));
      const half4 b1 = lv[3] ? *(const device half4*)(xp[3] + k_off) : half4(half(0.0));
      left[0] = a[0]; left[1] = a[1]; left[2] = a[2]; left[3] = a[3];
      left[4] = b1[0]; left[5] = b1[1]; left[6] = b1[2]; left[7] = b1[3];
      op.run(left, right, acc1);
    }
    if (c2) {
      const half4 a = lv[4] ? *(const device half4*)(xp[4] + k_off) : half4(half(0.0));
      const half4 b1 = lv[5] ? *(const device half4*)(xp[5] + k_off) : half4(half(0.0));
      left[0] = a[0]; left[1] = a[1]; left[2] = a[2]; left[3] = a[3];
      left[4] = b1[0]; left[5] = b1[1]; left[6] = b1[2]; left[7] = b1[3];
      op.run(left, right, acc2);
    }
    if (c3) {
      const half4 a = lv[6] ? *(const device half4*)(xp[6] + k_off) : half4(half(0.0));
      const half4 b1 = lv[7] ? *(const device half4*)(xp[7] + k_off) : half4(half(0.0));
      left[0] = a[0]; left[1] = a[1]; left[2] = a[2]; left[3] = a[3];
      left[4] = b1[0]; left[5] = b1[1]; left[6] = b1[2]; left[7] = b1[3];
      op.run(left, right, acc3);
    }
  };

  if constexpr (HALVES == 4u) {
    const uint quads = k_tiles & ~3u;
    if (quads > 0u) {
      const device uint4* rp = reinterpret_cast<const device uint4*>(r0);
      uint4 reg0 = rp[lane];
      rp += 32u;
      for (uint step = 0u; step < quads; step += 4u) {
        threadgroup uint* st = st_base + (((step >> 2) & 1u) << 7);
        reinterpret_cast<threadgroup uint4*>(st)[lane] = reg0;
        if (step + 4u < quads) { reg0 = rp[lane]; rp += 32u; }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        gl_exl3_nax_decode_tg<4u, IS_MCG>(st + 0u, W32, s0, s1, s2, s3, rs, right);
        mma_step(step * 16u + 0u);
        gl_exl3_nax_decode_tg<4u, IS_MCG>(st + 32u, W32, s0, s1, s2, s3, rs, right);
        mma_step(step * 16u + 16u);
        gl_exl3_nax_decode_tg<4u, IS_MCG>(st + 64u, W32, s0, s1, s2, s3, rs, right);
        mma_step(step * 16u + 32u);
        gl_exl3_nax_decode_tg<4u, IS_MCG>(st + 96u, W32, s0, s1, s2, s3, rs, right);
        mma_step(step * 16u + 48u);
      }
      r0 += ulong(quads) * ulong(TILE_B);
    }
    if (quads > 0u && quads < k_tiles) simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = quads; step < k_tiles; ++step) {
      threadgroup uint* st = st_base + ((step & 1u) << 7);
      const device uint4* rp = reinterpret_cast<const device uint4*>(r0);
      if (lane < 8u) reinterpret_cast<threadgroup uint4*>(st)[lane] = rp[lane];
      r0 += TILE_B;
      simdgroup_barrier(mem_flags::mem_threadgroup);
      gl_exl3_nax_decode_tg<4u, IS_MCG>(st, W32, s0, s1, s2, s3, rs, right);
      mma_step(step * 16u);
    }
  } else {
    const uint pairs = k_tiles & ~1u;
    if (pairs > 0u) {
      const device uint4* rp = reinterpret_cast<const device uint4*>(r0);
      uint4 reg0 = (U4P >= 32u || lane < U4P) ? rp[lane] : uint4(0u);
      r0 += 2u * TILE_B;
      for (uint step = 0u; step < pairs; step += 2u) {
        threadgroup uint* st = st_base + (((step >> 1) & 1u) << 7);
        threadgroup uint4* sp = reinterpret_cast<threadgroup uint4*>(st);
        if (U4P >= 32u || lane < U4P) sp[lane] = reg0;
        if (step + 2u < pairs) {
          const device uint4* nrp = reinterpret_cast<const device uint4*>(r0);
          if (U4P >= 32u || lane < U4P) reg0 = nrp[lane];
          r0 += 2u * TILE_B;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        gl_exl3_nax_decode_tg<HALVES, IS_MCG>(st, W32, s0, s1, s2, s3, rs, right);
        mma_step(step * 16u + 0u);
        gl_exl3_nax_decode_tg<HALVES, IS_MCG>(st + 2u * W32, W32, s0, s1, s2, s3, rs, right);
        mma_step(step * 16u + 16u);
      }
    }
    if ((k_tiles & 1u) != 0u) {
      threadgroup uint* st = st_base + (((pairs >> 1) & 1u) << 7);
      const device uint4* rp = reinterpret_cast<const device uint4*>(r0);
      threadgroup uint4* sp = reinterpret_cast<threadgroup uint4*>(st);
      if (U4S >= 32u || lane < U4S) sp[lane] = rp[lane];
      simdgroup_barrier(mem_flags::mem_threadgroup);
      gl_exl3_nax_decode_tg<HALVES, IS_MCG>(st, W32, s0, s1, s2, s3, rs, right);
      mma_step(pairs * 16u);
    }
  }

  using AccT = metal::remove_addrspace_t<decltype(acc0)>;
  auto store_acc = [&](uint r_base, thread AccT& acc) {
    if (r_base + hy < count) {
      device float* dst = sums + ulong(b_off + r_base + hy) * n_dim + w0 + hx;
      *reinterpret_cast<device float4*>(dst) = float4(acc[0], acc[1], acc[2], acc[3]);
      *reinterpret_cast<device float4*>(dst + 16u) = float4(acc[8], acc[9], acc[10], acc[11]);
    }
    if (r_base + hy + 8u < count) {
      device float* dst = sums + ulong(b_off + r_base + hy + 8u) * n_dim + w0 + hx;
      *reinterpret_cast<device float4*>(dst) = float4(acc[4], acc[5], acc[6], acc[7]);
      *reinterpret_cast<device float4*>(dst + 16u) = float4(acc[12], acc[13], acc[14], acc[15]);
    }
  };
  store_acc(0u, acc0);
  if (c1) store_acc(16u, acc1);
  if (c2) store_acc(32u, acc2);
  if (c3) store_acc(48u, acc3);
}

#define GL_NAX_MOE_P64(TAG, H, MCG) \
[[kernel, max_total_threads_per_threadgroup(64)]] void gl_exl3_nax_moe_p64_##TAG( \
    const device half* X [[buffer(0)]], const device GlExl3Expert* desc [[buffer(1)]], \
    const device GlExl3NaxPlan* plan [[buffer(2)]], const device uint* bidx [[buffer(3)]], \
    device float* sums [[buffer(4)]], constant uint2& kn [[buffer(5)]], \
    uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
  alignas(16) threadgroup uint smem[2u * 256u]; \
  gl_exl3_nax_moe_p64_impl<H, MCG>(X, desc, plan, bidx, sums, kn.x, kn.y, tg, sg, lane, smem); \
}

#define GL_NAX_MOE_FAMILY(TAG, H, MCG) \
  GL_NAX_MOE_U4(gl_exl3_nax_moe_sk8_m1_##TAG, H, MCG, 8u, 1u) \
  GL_NAX_MOE_U4(gl_exl3_nax_moe_sk8_m8_##TAG, H, MCG, 8u, 8u) \
  GL_NAX_MOE_U4(gl_exl3_nax_moe_sk8_m16_##TAG, H, MCG, 8u, 16u) \
  GL_NAX_MOE_U4(gl_exl3_nax_moe_sk4_m1_##TAG, H, MCG, 4u, 1u) \
  GL_NAX_MOE_U4(gl_exl3_nax_moe_sk4_m8_##TAG, H, MCG, 4u, 8u) \
  GL_NAX_MOE_U4(gl_exl3_nax_moe_sk4_m16_##TAG, H, MCG, 4u, 16u) \
  GL_NAX_MOE_P64(TAG, H, MCG)

GL_NAX_MOE_FAMILY(h4_mul1, 4u, false)
GL_NAX_MOE_FAMILY(h5_mul1, 5u, false)
GL_NAX_MOE_FAMILY(h6_mul1, 6u, false)
GL_NAX_MOE_FAMILY(h8_mul1, 8u, false)
GL_NAX_MOE_FAMILY(h4_mcg, 4u, true)
GL_NAX_MOE_U4(gl_exl3_nax_moe_sk2_m1_h4_mcg, 4u, true, 2u, 1u)
GL_NAX_MOE_U4(gl_exl3_nax_moe_sk2_m8_h4_mcg, 4u, true, 2u, 8u)
GL_NAX_MOE_U4(gl_exl3_nax_moe_sk2_m16_h4_mcg, 4u, true, 2u, 16u)
GL_NAX_MOE_FAMILY(h5_mcg, 5u, true)
GL_NAX_MOE_FAMILY(h6_mcg, 6u, true)
GL_NAX_MOE_FAMILY(h8_mcg, 8u, true)

// Fused bucket-contiguous Hadamard input rotation + per-slot dynamic INT8 quant for gate and up (256 thr/slot).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_exl3_nax_rot_quant_gu(
    const device ushort* x_norm [[buffer(0)]],
    const device uint* picks [[buffer(1)]],
    const device uint* bucket_pairs [[buffer(2)]],
    const device GlExl3Expert* desc_g [[buffer(3)]],
    const device GlExl3Expert* desc_u [[buffer(4)]],
    device int8_t* xq_g [[buffer(5)]],
    device float* xs_g [[buffer(6)]],
    device int8_t* xq_u [[buffer(7)]],
    device float* xs_u [[buffer(8)]],
    constant GlExl3NaxMoeArgs& a [[buffer(9)]],
    uint slot [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint pairs = a.rows * a.top_k;
  if (slot >= pairs) return;
  const uint pair = bucket_pairs[slot];
  const uint row = pair / a.top_k;
  const uint expert = picks[pair];
  if (expert >= a.num_experts) return;
  const device GlExl3Expert* dg = desc_g + expert;
  const device GlExl3Expert* du = desc_u + expert;
  const uint nb = a.hidden >> 7;
  const bool fast = nb <= 48u;
  const device ushort* src_row = x_norm + ulong(row) * a.hidden;

  threadgroup float sm_mg[8], sm_mu[8];
  threadgroup int8_t sm_q[8][128];
  float reg_g[6][4], reg_u[6][4];
  float mg = 0.0f, mu = 0.0f;
  uint bi = 0u;
  for (uint b = sg; b < nb; b += 8u, ++bi) {
    const uint base = b * 128u;
    const device ushort* src = src_row + base;
    float vg[4], vu[4];
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint c = lane + 32u * j;
      const float xv = as_type<float>(uint(src[c]) << 16);
      vg[j] = xv * gl_nax_exl3_scale(dg->su, base + c, dg->su_signs);
      vu[j] = xv * gl_nax_exl3_scale(du->su, base + c, du->su_signs);
    }
    gl_nax_fwht128(vg, lane);
    gl_nax_fwht128(vu, lane);
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      if (fast) { reg_g[bi][j] = vg[j]; reg_u[bi][j] = vu[j]; }
      mg = max(mg, abs(vg[j]));
      mu = max(mu, abs(vu[j]));
    }
  }
  mg = simd_max(mg);
  mu = simd_max(mu);
  if (lane == 0u) { sm_mg[sg] = mg; sm_mu[sg] = mu; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float rmax_g = 0.0f, rmax_u = 0.0f;
  _Pragma("clang loop unroll(full)") for (uint s = 0u; s < 8u; ++s) {
    rmax_g = max(rmax_g, sm_mg[s]);
    rmax_u = max(rmax_u, sm_mu[s]);
  }
  const float inv_g = (rmax_g > 0.0f && isfinite(rmax_g)) ? (127.0f / rmax_g) : 0.0f;
  const float inv_u = (rmax_u > 0.0f && isfinite(rmax_u)) ? (127.0f / rmax_u) : 0.0f;
  device int8_t* dst_g = xq_g + ulong(slot) * a.hidden;
  device int8_t* dst_u = xq_u + ulong(slot) * a.hidden;
  bi = 0u;
  for (uint b = sg; b < nb; b += 8u, ++bi) {
    const uint base = b * 128u;
    float vg[4], vu[4];
    if (fast) {
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) { vg[j] = reg_g[bi][j]; vu[j] = reg_u[bi][j]; }
    } else {
      const device ushort* src = src_row + base;
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        const uint c = lane + 32u * j;
        const float xv = as_type<float>(uint(src[c]) << 16);
        vg[j] = xv * gl_nax_exl3_scale(dg->su, base + c, dg->su_signs);
        vu[j] = xv * gl_nax_exl3_scale(du->su, base + c, du->su_signs);
      }
      gl_nax_fwht128(vg, lane);
      gl_nax_fwht128(vu, lane);
    }
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      sm_q[sg][lane + 32u * j] = int8_t(clamp(rint(vg[j] * inv_g), -127.0f, 127.0f));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    *reinterpret_cast<device char4*>(dst_g + base + lane * 4u) =
        *reinterpret_cast<threadgroup char4*>(&sm_q[sg][lane * 4u]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      sm_q[sg][lane + 32u * j] = int8_t(clamp(rint(vu[j] * inv_u), -127.0f, 127.0f));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    *reinterpret_cast<device char4*>(dst_u + base + lane * 4u) =
        *reinterpret_cast<threadgroup char4*>(&sm_q[sg][lane * 4u]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (sg == 0u && lane == 0u) {
    xs_g[slot] = (rmax_g / 127.0f) * 0.08838834764831845f;
    xs_u[slot] = (rmax_u / 127.0f) * 0.08838834764831845f;
  }
}

// Fused gate/up output Hadamard + weighted BF16 SwiGLU + down input Hadamard + dynamic INT8 quant (256 thr/slot).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_exl3_nax_swiglu_rot_i8(
    const device float* sums_g [[buffer(0)]],
    const device float* sums_u [[buffer(1)]],
    const device float* wts [[buffer(2)]],
    const device uint* picks [[buffer(3)]],
    const device uint* bucket_pairs [[buffer(4)]],
    const device GlExl3Expert* desc_g [[buffer(5)]],
    const device GlExl3Expert* desc_u [[buffer(6)]],
    const device GlExl3Expert* desc_d [[buffer(7)]],
    device int8_t* act_q [[buffer(8)]],
    device float* act_s [[buffer(9)]],
    constant GlExl3NaxMoeArgs& a [[buffer(10)]],
    uint slot [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint pairs = a.rows * a.top_k;
  if (slot >= pairs) return;
  const uint pair = bucket_pairs[slot];
  const uint expert = picks[pair];
  if (expert >= a.num_experts) return;
  const device GlExl3Expert* gd = desc_g + expert;
  const device GlExl3Expert* ud = desc_u + expert;
  const device GlExl3Expert* dd = desc_d + expert;
  const float w = wts[pair];
  const uint nb = a.moe_inter >> 7;
  const bool fast = nb <= 64u;
  const ulong sbase = ulong(slot) * a.moe_inter;

  threadgroup float sm_m[8];
  threadgroup int8_t sm_q[8][128];
  float reg[8][4];
  float m = 0.0f;
  uint bi = 0u;
  for (uint b = sg; b < nb; b += 8u, ++bi) {
    const uint base = b * 128u;
    float vg[4], vu[4];
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      vg[j] = sums_g[sbase + col];
      vu[j] = sums_u[sbase + col];
    }
    gl_nax_fwht128(vg, lane);
    gl_nax_fwht128(vu, lane);
    float va[4];
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      float go = (vg[j] * 0.08838834764831845f) * gl_nax_exl3_scale(gd->sv, col, gd->sv_signs);
      if (gd->has_bias != 0u) go += float(gd->bias[col]);
      const float g = float(bfloat(go));
      float uo = (vu[j] * 0.08838834764831845f) * gl_nax_exl3_scale(ud->sv, col, ud->sv_signs);
      if (ud->has_bias != 0u) uo += float(ud->bias[col]);
      const float u = float(bfloat(uo));
      const float act = float(bfloat(w * ((g / (1.0f + precise::exp(-g))) * u)));
      va[j] = act * gl_nax_exl3_scale(dd->su, col, dd->su_signs);
    }
    gl_nax_fwht128(va, lane);
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      if (fast) reg[bi][j] = va[j];
      m = max(m, abs(va[j]));
    }
  }
  m = simd_max(m);
  if (lane == 0u) sm_m[sg] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float rmax = 0.0f;
  _Pragma("clang loop unroll(full)") for (uint s = 0u; s < 8u; ++s) rmax = max(rmax, sm_m[s]);
  const float inv = (rmax > 0.0f && isfinite(rmax)) ? (127.0f / rmax) : 0.0f;
  device int8_t* dst = act_q + sbase;
  bi = 0u;
  for (uint b = sg; b < nb; b += 8u, ++bi) {
    const uint base = b * 128u;
    float va[4];
    if (fast) {
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) va[j] = reg[bi][j];
    } else {
      float vg[4], vu[4];
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        const uint col = base + lane + 32u * j;
        vg[j] = sums_g[sbase + col];
        vu[j] = sums_u[sbase + col];
      }
      gl_nax_fwht128(vg, lane);
      gl_nax_fwht128(vu, lane);
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        const uint col = base + lane + 32u * j;
        float go = (vg[j] * 0.08838834764831845f) * gl_nax_exl3_scale(gd->sv, col, gd->sv_signs);
        if (gd->has_bias != 0u) go += float(gd->bias[col]);
        const float g = float(bfloat(go));
        float uo = (vu[j] * 0.08838834764831845f) * gl_nax_exl3_scale(ud->sv, col, ud->sv_signs);
        if (ud->has_bias != 0u) uo += float(ud->bias[col]);
        const float u = float(bfloat(uo));
        const float act = float(bfloat(w * ((g / (1.0f + precise::exp(-g))) * u)));
        va[j] = act * gl_nax_exl3_scale(dd->su, col, dd->su_signs);
      }
      gl_nax_fwht128(va, lane);
    }
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      sm_q[sg][lane + 32u * j] = int8_t(clamp(rint(va[j] * inv), -127.0f, 127.0f));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    *reinterpret_cast<device char4*>(dst + base + lane * 4u) =
        *reinterpret_cast<threadgroup char4*>(&sm_q[sg][lane * 4u]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (sg == 0u && lane == 0u) act_s[slot] = (rmax / 127.0f) * 0.08838834764831845f;
}

inline uint gl_exl3_nax_i8_mcg4(ushort s0, ushort s1, ushort s2, ushort s3) {
  const half2 p0 = as_type<half2>((((uint(s0) * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u) + 0x14001400u);
  const half2 p1 = as_type<half2>((((uint(s1) * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u) + 0x14001400u);
  const half2 p2 = as_type<half2>((((uint(s2) * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u) + 0x14001400u);
  const half2 p3 = as_type<half2>((((uint(s3) * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u) + 0x14001400u);
  const half4 r = rint(half4(p0.x, p1.x, p2.x, p3.x) + half4(p0.y, p1.y, p2.y, p3.y));
  return as_type<uint>(char4(int8_t(r.x), int8_t(r.y), int8_t(r.z), int8_t(r.w)));
}

// Grouped Metal 4 NAX INT8 (W*A8) EXL3 h4_mcg MoE prefill (M<=64, 8 SGs = 256 thr, 16.5 KB SRAM, 1 acc -> 2x occ):
// Double-buffered sm_x[2][64*64] + sm_w[2][64*64] matching gl_fq2_nax_moe_p64_i8_fq2, decoding h4_mcg directly
// from K-contiguous trellis via simd_shuffle (zero W8 global buffer, uniform w_scale_mcg = 0.03125).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_exl3_nax_moe_p64_i8_h4_mcg(
    const device int8_t* XQ [[buffer(0)]],
    const device float* XS [[buffer(1)]],
    const device GlExl3Expert* desc [[buffer(2)]],
    const device GlExl3NaxPlan* plan [[buffer(3)]],
    const device uint* bidx [[buffer(4)]],
    device float* sums [[buffer(5)]],
    constant uint2& kn [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  alignas(16) threadgroup int8_t sm_x[2][64 * 64];
  alignas(16) threadgroup int8_t sm_w[2][64 * 64];
  alignas(16) threadgroup float sm_xs[64];

  const uint k_dim = kn.x, n_dim = kn.y;
  const uint n0 = tg.x * 64u;
  const uint n_steps = k_dim >> 6;
  if (n0 >= n_dim || n_steps == 0u) return;
  const GlExl3NaxBucket bkt = plan->buckets[bidx[tg.y]];
  const uint count = bkt.count;
  if (count == 0u) return;
  const uint b_off = bkt.offset;
  const device GlExl3Expert* ex = desc + bkt.expert;

  if (tid < 64u) sm_xs[tid] = (tid < count) ? (XS[b_off + tid] * 0.03125f) : 0.0f;

  const uint s_strip = uint(sg) >> 2;
  const uint s_kt = uint(sg) & 3u;
  const uint n32 = tg.x * 2u + s_strip;
  const device uchar* strip_base = ex->trellis + ulong(n32) * ex->tile_n_stride;

  const uint bit = (16u * uint(lane) + 498u) & 511u;
  const uint s0 = bit >> 5, s1 = (s0 + 1u) & 15u, rs = 32u - (bit & 31u);
  const uint col_lo = uint(lane) >> 2, col_hi = col_lo + 8u, rk = (uint(lane) & 3u) * 2u;
  const uint xr = tid >> 2, xc = (tid & 3u) << 4;

  auto load_x64 = [&](uint buf, uint k0) {
    threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(sm_x[buf] + xr * 64u + xc);
    if (xr < count) {
      *dst = *reinterpret_cast<const device uint4*>(XQ + ulong(b_off + xr) * k_dim + k0 + xc);
    } else {
      *dst = uint4(0u);
    }
  };

  auto decode_w64 = [&](uint buf, uint k0) {
    const uint kt = (k0 >> 4) + s_kt;
    const uint w_raw = reinterpret_cast<const device uint*>(strip_base + ulong(kt) * 128u)[lane];
    const uint k_off = s_kt * 16u + rk;
    _Pragma("clang loop unroll(full)") for (uint sub = 0u; sub < 2u; ++sub) {
      const ushort sub_base = ushort(sub * 16u);
      const uint a0 = simd_shuffle(w_raw, ushort(sub_base + s0));
      const uint a1 = simd_shuffle(w_raw, ushort(sub_base + s1));
      const uint w0 = uint(as_type<ulong>(uint2(a1, a0)) >> rs);
      const uint q_lo = gl_exl3_nax_i8_mcg4(ushort(w0 >> 16u), ushort(w0 >> 14u), ushort(w0 >> 12u), ushort(w0 >> 10u));
      const uint q_hi = gl_exl3_nax_i8_mcg4(ushort(w0 >> 8u), ushort(w0 >> 6u), ushort(w0 >> 4u), ushort(w0 >> 2u));
      const uint r0 = s_strip * 32u + sub * 16u + col_lo;
      const uint r1 = s_strip * 32u + sub * 16u + col_hi;
      *reinterpret_cast<threadgroup ushort*>(sm_w[buf] + r0 * 64u + k_off)      = ushort(q_lo);
      *reinterpret_cast<threadgroup ushort*>(sm_w[buf] + r0 * 64u + k_off + 8u) = ushort(q_lo >> 16u);
      *reinterpret_cast<threadgroup ushort*>(sm_w[buf] + r1 * 64u + k_off)      = ushort(q_hi);
      *reinterpret_cast<threadgroup ushort*>(sm_w[buf] + r1 * 64u + k_off + 8u) = ushort(q_hi >> 16u);
    }
  };

  constexpr auto desc_mm = matmul2d_descriptor(
      64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mm, execution_simdgroups<8>> op;
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tx0(sm_x[0], dextents<int32_t, 2>(64, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tx1(sm_x[1], dextents<int32_t, 2>(64, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tw0(sm_w[0], dextents<int32_t, 2>(64, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tw1(sm_w[1], dextents<int32_t, 2>(64, 64));
  auto acc = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tw0), int32_t>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;

  load_x64(0u, 0u);
  decode_w64(0u, 0u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint st = 0u; st < n_steps; ++st) {
    const uint cur = st & 1u, nxt = cur ^ 1u;
    if (st + 1u < n_steps) {
      load_x64(nxt, (st + 1u) * 64u);
      decode_w64(nxt, (st + 1u) * 64u);
    }
    if (cur == 0u) op.run(tx0, tw0, acc); else op.run(tx1, tw1, acc);
    if (st + 1u < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto at = acc.get_multidimensional_index(i);
      const uint lr = uint(at[1]), lc = uint(at[0]);
      if (lr < count) sums[ulong(b_off + lr) * n_dim + n0 + lc] = float(acc[i]) * sm_xs[lr];
    }
  }
}

// Grouped Metal 4 NAX INT8 (W*A8) EXL3 h4_mcg MoE prefill (M<=128, 16.5 KB SRAM ping-pong, 2x decode reuse):
// Reuses each decoded sm_w[2][64*64] tile across up to 128 rows via sm_x[0]=x0, sm_x[1]=x1 in TG SRAM.
// When count<=64, falls into the 1-barrier double-buffered p64 path with zero extra barriers or x1 loads.
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_exl3_nax_moe_p128_i8_h4_mcg(
    const device int8_t* XQ [[buffer(0)]],
    const device float* XS [[buffer(1)]],
    const device GlExl3Expert* desc [[buffer(2)]],
    const device GlExl3NaxPlan* plan [[buffer(3)]],
    const device uint* bidx [[buffer(4)]],
    device float* sums [[buffer(5)]],
    constant uint2& kn [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  alignas(16) threadgroup int8_t sm_x[2][64 * 64];
  alignas(16) threadgroup int8_t sm_w[2][64 * 64];
  alignas(16) threadgroup float sm_xs[128];

  const uint k_dim = kn.x, n_dim = kn.y;
  const uint n0 = tg.x * 64u;
  const uint n_steps = k_dim >> 6;
  if (n0 >= n_dim || n_steps == 0u) return;
  const GlExl3NaxBucket bkt = plan->buckets[bidx[tg.y]];
  const uint count = bkt.count;
  if (count == 0u) return;
  const uint b_off = bkt.offset;
  const device GlExl3Expert* ex = desc + bkt.expert;

  const uint s_strip = uint(sg) >> 2;
  const uint s_kt = uint(sg) & 3u;
  const uint n32 = tg.x * 2u + s_strip;
  const device uchar* strip_base = ex->trellis + ulong(n32) * ex->tile_n_stride;

  const uint bit = (16u * uint(lane) + 498u) & 511u;
  const uint s0 = bit >> 5, s1 = (s0 + 1u) & 15u, rs = 32u - (bit & 31u);
  const uint col_lo = uint(lane) >> 2, col_hi = col_lo + 8u, rk = (uint(lane) & 3u) * 2u;
  const uint xr = tid >> 2, xc = (tid & 3u) << 4;

  auto decode_w64 = [&](uint buf, uint k0) {
    const uint kt = (k0 >> 4) + s_kt;
    const uint w_raw = reinterpret_cast<const device uint*>(strip_base + ulong(kt) * 128u)[lane];
    const uint k_off = s_kt * 16u + rk;
    _Pragma("clang loop unroll(full)") for (uint sub = 0u; sub < 2u; ++sub) {
      const ushort sub_base = ushort(sub * 16u);
      const uint a0 = simd_shuffle(w_raw, ushort(sub_base + s0));
      const uint a1 = simd_shuffle(w_raw, ushort(sub_base + s1));
      const uint w0 = uint(as_type<ulong>(uint2(a1, a0)) >> rs);
      const uint q_lo = gl_exl3_nax_i8_mcg4(ushort(w0 >> 16u), ushort(w0 >> 14u), ushort(w0 >> 12u), ushort(w0 >> 10u));
      const uint q_hi = gl_exl3_nax_i8_mcg4(ushort(w0 >> 8u), ushort(w0 >> 6u), ushort(w0 >> 4u), ushort(w0 >> 2u));
      const uint r0 = s_strip * 32u + sub * 16u + col_lo;
      const uint r1 = s_strip * 32u + sub * 16u + col_hi;
      *reinterpret_cast<threadgroup ushort*>(sm_w[buf] + r0 * 64u + k_off)      = ushort(q_lo);
      *reinterpret_cast<threadgroup ushort*>(sm_w[buf] + r0 * 64u + k_off + 8u) = ushort(q_lo >> 16u);
      *reinterpret_cast<threadgroup ushort*>(sm_w[buf] + r1 * 64u + k_off)      = ushort(q_hi);
      *reinterpret_cast<threadgroup ushort*>(sm_w[buf] + r1 * 64u + k_off + 8u) = ushort(q_hi >> 16u);
    }
  };

  constexpr auto desc_mm = matmul2d_descriptor(
      64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mm, execution_simdgroups<8>> op;
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tx0(sm_x[0], dextents<int32_t, 2>(64, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tx1(sm_x[1], dextents<int32_t, 2>(64, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tw0(sm_w[0], dextents<int32_t, 2>(64, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tw1(sm_w[1], dextents<int32_t, 2>(64, 64));

  for (uint m0 = 0u; m0 < count; m0 += 128u) {
    const uint rem = min(128u, count - m0);
    const bool has_m1 = (rem > 64u);
    const uint rem0 = min(64u, rem);
    const uint rem1 = has_m1 ? (rem - 64u) : 0u;
    if (tid < 128u) sm_xs[tid] = (tid < rem) ? (XS[b_off + m0 + tid] * 0.03125f) : 0.0f;

    auto load_x_half = [&](uint buf, uint row_base, uint r_lim, uint k0) {
      threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(sm_x[buf] + xr * 64u + xc);
      if (xr < r_lim) {
        *dst = *reinterpret_cast<const device uint4*>(XQ + ulong(b_off + m0 + row_base + xr) * k_dim + k0 + xc);
      } else {
        *dst = uint4(0u);
      }
    };

    auto acc0 = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tw0), int32_t>();
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc0.get_capacity(); ++i) acc0[i] = 0;

    if (!has_m1) {
      load_x_half(0u, 0u, rem0, 0u);
      decode_w64(0u, 0u);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint st = 0u; st < n_steps; ++st) {
        const uint cur = st & 1u, nxt = cur ^ 1u;
        if (st + 1u < n_steps) {
          load_x_half(nxt, 0u, rem0, (st + 1u) * 64u);
          decode_w64(nxt, (st + 1u) * 64u);
        }
        if (cur == 0u) op.run(tx0, tw0, acc0); else op.run(tx1, tw1, acc0);
        if (st + 1u < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    } else {
      auto acc1 = op.template get_destination_cooperative_tensor<decltype(tx1), decltype(tw0), int32_t>();
      _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc1.get_capacity(); ++i) acc1[i] = 0;
      load_x_half(0u, 0u, rem0, 0u);
      decode_w64(0u, 0u);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint st = 0u; st < n_steps; ++st) {
        const uint cur = st & 1u, nxt = cur ^ 1u;
        load_x_half(1u, 64u, rem1, st * 64u);
        if (cur == 0u) op.run(tx0, tw0, acc0); else op.run(tx0, tw1, acc0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (st + 1u < n_steps) {
          load_x_half(0u, 0u, rem0, (st + 1u) * 64u);
          decode_w64(nxt, (st + 1u) * 64u);
        }
        if (cur == 0u) op.run(tx1, tw0, acc1); else op.run(tx1, tw1, acc1);
        if (st + 1u < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc1.get_capacity(); ++i) {
        if (acc1.is_valid_element(i)) {
          const auto at = acc1.get_multidimensional_index(i);
          const uint lr = uint(at[1]), lc = uint(at[0]);
          if (lr < rem1) sums[ulong(b_off + m0 + 64u + lr) * n_dim + n0 + lc] = float(acc1[i]) * sm_xs[64u + lr];
        }
      }
    }

    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc0.get_capacity(); ++i) {
      if (acc0.is_valid_element(i)) {
        const auto at = acc0.get_multidimensional_index(i);
        const uint lr = uint(at[1]), lc = uint(at[0]);
        if (lr < rem0) sums[ulong(b_off + m0 + lr) * n_dim + n0 + lc] = float(acc0[i]) * sm_xs[lr];
      }
    }
    if (m0 + 128u < count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Split-K dense Metal 4 NAX EXL3 kernel (grid=(N/32, k_splits, ceil(rows/8))) -> FP32 partials [k_splits, rows, N].
// Eliminates wave tails on o_proj (N=6144 -> 192 TGs = 2.4 waves on 80 cores) and q_a (N=2048 -> 64 TGs < 80 cores!).
// 0-ULP row-invariant across rows=1..16 (r0 = tg.z * 8; k_splits depends only on (K, N), never on rows).
struct GlExl3DenseSkArgs {
  uint rows, k, n, k_splits;
};

template <uint HALVES, bool IS_MCG, uint SK, uint MAX_M>
inline void gl_exl3_nax_dense_sk_impl(
    const device half* X,
    const device uchar* trellis_k,
    device float* partials,
    constant GlExl3DenseSkArgs& a,
    uint3 tg,
    ushort sg,
    ushort lane,
    threadgroup uint* smem,
    threadgroup float* part) {
  constexpr uint W32 = 4u * HALVES, RING = 128u * HALVES, E0 = HALVES >> 1;
  constexpr uint TILE_B = 32u * HALVES, U4P = 4u * HALVES, U4S = 2u * HALVES;
  const uint w0 = 32u * tg.x, ks = tg.y, r0 = tg.z * MAX_M;
  if (w0 >= a.n || ks >= a.k_splits || r0 >= a.rows) return;
  const uint K = a.k, k_tiles = K >> 4;
  const uint ks_t0 = (k_tiles * ks) / a.k_splits;
  const uint ks_t1 = (k_tiles * (ks + 1u)) / a.k_splits;
  const uint ks_n = ks_t1 - ks_t0;
  const uint kt0 = ks_t0 + (ks_n * uint(sg)) / SK;
  const uint kt1 = ks_t0 + (ks_n * (uint(sg) + 1u)) / SK;
  const uint steps = kt1 - kt0;
  const uint nr = min(MAX_M, a.rows - r0);

  const short2 home = gl_nax_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint p0 = (4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3);
  const uint start0 = ((p0 >> 1) * HALVES + E0 + RING - 16u) % RING;
  const uint s0 = start0 >> 5, rs = 32u - (start0 & 31u);
  const uint s1 = (s0 + 1u == W32) ? 0u : (s0 + 1u);
  const uint s2 = (s1 + 1u == W32) ? 0u : (s1 + 1u);
  const uint s3 = (s2 + 1u == W32) ? 0u : (s2 + 1u);

  const ulong n_stride = ulong(k_tiles) * ulong(TILE_B);
  const device uchar* r_ptr = trellis_k + ulong(tg.x) * n_stride + ulong(kt0) * ulong(TILE_B);
  const bool live0 = hy < nr;
  const bool live1 = (MAX_M > 8u) && ((hy + 8u) < nr);
  const device half* x0 = X + ulong(r0 + (live0 ? hy : 0u)) * K + hx + 16u * kt0;
  const device half* x1 = X + ulong(r0 + (live1 ? (hy + 8u) : 0u)) * K + hx + 16u * kt0;
  threadgroup uint* st_base = smem + uint(sg) * 256u;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  _Pragma("clang loop unroll(full)") for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
  if constexpr (MAX_M <= 8u) { left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0); }

  const uint pairs = steps & ~1u;
  if (pairs > 0u) {
    const device uint4* rp = reinterpret_cast<const device uint4*>(r_ptr);
    uint4 reg0 = (U4P >= 32u || lane < U4P) ? rp[lane] : uint4(0u);
    r_ptr += 2u * TILE_B;
    for (uint step = 0u; step < pairs; step += 2u) {
      threadgroup uint* st = st_base + (((step >> 1) & 1u) << 7);
      threadgroup uint4* sp = reinterpret_cast<threadgroup uint4*>(st);
      if (U4P >= 32u || lane < U4P) sp[lane] = reg0;
      if (step + 2u < pairs) {
        const device uint4* nrp = reinterpret_cast<const device uint4*>(r_ptr);
        if (U4P >= 32u || lane < U4P) reg0 = nrp[lane];
        r_ptr += 2u * TILE_B;
      }
      const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
      const half4 lx1 = live0 ? *(const device half4*)(x0 + 16u) : half4(half(0.0));
      x0 += 32u;
      half4 rx0 = half4(half(0.0)), rx1 = half4(half(0.0));
      if constexpr (MAX_M > 8u) if (live1) {
        rx0 = *(const device half4*)x1;
        rx1 = *(const device half4*)(x1 + 16u);
        x1 += 32u;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      gl_exl3_nax_decode_tg<HALVES, IS_MCG>(st, W32, s0, s1, s2, s3, rs, right);
      left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
      if constexpr (MAX_M > 8u) { left[4] = rx0[0]; left[5] = rx0[1]; left[6] = rx0[2]; left[7] = rx0[3]; }
      op.run(left, right, acc);
      gl_exl3_nax_decode_tg<HALVES, IS_MCG>(st + 2u * W32, W32, s0, s1, s2, s3, rs, right);
      left[0] = lx1[0]; left[1] = lx1[1]; left[2] = lx1[2]; left[3] = lx1[3];
      if constexpr (MAX_M > 8u) { left[4] = rx1[0]; left[5] = rx1[1]; left[6] = rx1[2]; left[7] = rx1[3]; }
      op.run(left, right, acc);
    }
  }
  if ((steps & 1u) != 0u) {
    threadgroup uint* st = st_base + (((pairs >> 1) & 1u) << 7);
    const device uint4* rp = reinterpret_cast<const device uint4*>(r_ptr);
    threadgroup uint4* sp = reinterpret_cast<threadgroup uint4*>(st);
    if (U4S >= 32u || lane < U4S) sp[lane] = rp[lane];
    const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
    half4 rx0 = half4(half(0.0));
    if constexpr (MAX_M > 8u) if (live1) rx0 = *(const device half4*)x1;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    gl_exl3_nax_decode_tg<HALVES, IS_MCG>(st, W32, s0, s1, s2, s3, rs, right);
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    if constexpr (MAX_M > 8u) { left[4] = rx0[0]; left[5] = rx0[1]; left[6] = rx0[2]; left[7] = rx0[3]; }
    op.run(left, right, acc);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (live0) {
    const uint pb = (uint(sg) * 8u + hy) * 32u + hx;
    _Pragma("clang loop unroll(full)") for (short e = 0; e < 4; ++e) {
      part[pb + uint(e)] = acc[e];
      part[pb + 16u + uint(e)] = acc[8 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const ulong ks_off = ulong(ks) * ulong(a.rows) * ulong(a.n);
  const uint nr0 = min(nr, 8u);
  for (uint r = uint(sg); r < nr0; r += SK) {
    float v = part[r * 32u + lane];
    _Pragma("clang loop unroll(full)") for (uint o = 1u; o < SK; ++o) v += part[(o * 8u + r) * 32u + lane];
    partials[ks_off + ulong(r0 + r) * a.n + w0 + lane] = v;
  }
  if constexpr (MAX_M > 8u) if (nr > 8u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live1) {
      const uint pb = (uint(sg) * 8u + hy) * 32u + hx;
      _Pragma("clang loop unroll(full)") for (short e = 0; e < 4; ++e) {
        part[pb + uint(e)] = acc[4 + e];
        part[pb + 16u + uint(e)] = acc[12 + e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nr1 = nr - 8u;
    for (uint r = uint(sg); r < nr1; r += SK) {
      float v = part[r * 32u + lane];
      _Pragma("clang loop unroll(full)") for (uint o = 1u; o < SK; ++o) v += part[(o * 8u + r) * 32u + lane];
      partials[ks_off + ulong(r0 + 8u + r) * a.n + w0 + lane] = v;
    }
  }
}

#define GL_NAX_DENSE_SK(NAME, H, MCG, SK, MAX_M) \
[[kernel, max_total_threads_per_threadgroup((SK) * 32)]] void NAME( \
    const device half* X [[buffer(0)]], const device uchar* trellis_k [[buffer(1)]], \
    device float* partials [[buffer(2)]], constant GlExl3DenseSkArgs& a [[buffer(3)]], \
    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
  alignas(16) threadgroup union { uint smem[(SK) * 256u]; float part[(SK) * 8u * 32u]; } u; \
  gl_exl3_nax_dense_sk_impl<H, MCG, SK, MAX_M>(X, trellis_k, partials, a, tg, sg, lane, u.smem, u.part); \
}

GL_NAX_DENSE_SK(gl_exl3_nax_dense_sk8_m8_h8_mul1, 8u, false, 8u, 8u)
GL_NAX_DENSE_SK(gl_exl3_nax_dense_sk8_m8_h6_mul1, 6u, false, 8u, 8u)
GL_NAX_DENSE_SK(gl_exl3_nax_dense_sk8_m8_h8_mcg, 8u, true, 8u, 8u)
GL_NAX_DENSE_SK(gl_exl3_nax_dense_sk8_m8_h6_mcg, 6u, true, 8u, 8u)
GL_NAX_DENSE_SK(gl_exl3_nax_dense_sk4_m8_h8_mcg, 8u, true, 4u, 8u)
GL_NAX_DENSE_SK(gl_exl3_nax_dense_sk4_m8_h6_mcg, 6u, true, 4u, 8u)
GL_NAX_DENSE_SK(gl_exl3_nax_dense_sk8_m16_h8_mul1, 8u, false, 8u, 16u)
GL_NAX_DENSE_SK(gl_exl3_nax_dense_sk8_m16_h6_mul1, 6u, false, 8u, 16u)
GL_NAX_DENSE_SK(gl_exl3_nax_dense_sk4_m16_h8_mcg, 8u, true, 4u, 16u)
GL_NAX_DENSE_SK(gl_exl3_nax_dense_sk4_m16_h6_mcg, 6u, true, 4u, 16u)

#undef GL_NAX_DENSE_SK
#undef GL_NAX_MOE_FAMILY
#undef GL_NAX_MOE_U4
#endif
