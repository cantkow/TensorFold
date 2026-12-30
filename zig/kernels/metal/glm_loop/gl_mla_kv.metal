// GLM-5.4 (glm_loop) compressed 1M-context MLA KV (Q8 group-32 and WHT-32 Q4) and INT8 WHT indexer kernels.
#include "gl_common.h"

constant constexpr uint GL_KV_A_SPLITS = 16u;
constant constexpr uint GL_KV_TOT_SPLITS = 17u;
constant constexpr uint GL_IDX_Q8_STRIDE = 132u; // 128 int8 + 4-byte float scale
constant constexpr uint GL_KV_Q8_STRIDE = 672u;  // 512 int8 + 16 half scales (32B) + 64 bf16 rope (128B)
constant constexpr uint GL_KV_Q4_STRIDE = 416u;  // 256 packed nibbles + 16 half scales (32B) + 64 bf16 rope (128B)

struct KvRowMeta {
  uint slot, seq_pos, pos_t, pos_h, pos_w, pad0, pad1, pad2;
};

struct KvIndexArgs {
  uint rows, ih, id, rope, topk, max_ctx, score_stride, row_offset;
  float eps, key_scale, head_scale;
  uint pad1;
};

struct KvMlaArgs {
  uint rows, heads, nope, rope, v_dim, kv_lora, kv_width, kvb_scale_cols;
  uint max_ctx, swa_window, topk, is_dual, is_swa_store;
  float eps, scale;
  uint swa_cap;
};

inline float2 glk_mrope(float even, float odd, KvRowMeta rm, device const float* inv_freq,
                        device const uint* axis_map, uint pair_idx) {
  const uint axis = axis_map[pair_idx];
  const uint pos = (axis == 0u) ? rm.pos_t : ((axis == 1u) ? rm.pos_h : rm.pos_w);
  const float a = float(pos) * inv_freq[pair_idx];
  const float c = precise::cos(a);
  const float s = precise::sin(a);
  return float2(fma(even, c, -(odd * s)), fma(odd, c, even * s));
}

inline void glk_wht_tg(threadgroup float* vals, uint id, uint t) {
  for (uint stride = 1u; stride < id; stride <<= 1u) {
    if (t < id) {
      const bool is_left = ((t & stride) == 0u);
      const float self_v = vals[t];
      const float mate_v = vals[t ^ stride];
      const float next_v = is_left ? (self_v + mate_v) : (mate_v - self_v);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      vals[t] = next_v;
    } else {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Orthonormal self-inverse 32-element Walsh-Hadamard transform in registers across 1 simdgroup.
inline float glk_wht32_simd(float v, uint lane) {
  _Pragma("clang loop unroll(full)") for (uint s = 1u; s < 32u; s <<= 1u) {
    const float mate = simd_shuffle_xor(v, ushort(s));
    v = ((lane & s) == 0u) ? (v + mate) : (mate - v);
  }
  return v * 0.1767766952966369f; // 1 / sqrt(32)
}

inline uint2 glk_split_span(uint n, uint s) {
  const uint span = 128u * ((n + 128u * GL_KV_A_SPLITS - 1u) / (128u * GL_KV_A_SPLITS));
  return uint2(min(s * span, n), min((s + 1u) * span, n));
}

// Compressed INT8 WHT indexer key store: 132 B/tok (128 int8 + 1 f32 scale), ~42 dB SNR.
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_index_key_q8(
    device const bfloat* wk_out [[buffer(0)]], device const bfloat* kn_w [[buffer(1)]],
    device const bfloat* kn_b [[buffer(2)]], device const float* inv_freq [[buffer(3)]],
    device const uint* axis_map [[buffer(4)]], device const KvRowMeta* rows [[buffer(5)]],
    device uchar* cache [[buffer(6)]], constant KvIndexArgs& a [[buffer(7)]],
    uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows || a.id != 128u) return;
  threadgroup float tmp[128];
  threadgroup float basis[128];
  threadgroup float sg_max[4];
  device const bfloat* src = wk_out + ulong(r) * 128u;
  tmp[t] = float(src[t]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float stats[2];
  if (t == 0u) {
    float s = 0.0f;
    for (uint i = 0u; i < 128u; ++i) s += tmp[i];
    const float mean = s * (1.0f / 128.0f);
    float v = 0.0f;
    for (uint i = 0u; i < 128u; ++i) {
      const float d = tmp[i] - mean;
      v = fma(d, d, v);
    }
    stats[0] = mean;
    stats[1] = precise::rsqrt(v * (1.0f / 128.0f) + a.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tmp[t] = float(bfloat(fma((tmp[t] - stats[0]) * stats[1], float(kn_w[t]), float(kn_b[t]))));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const KvRowMeta rm = rows[r];
  const uint half_r = a.rope >> 1;
  if (t < half_r) {
    const float2 rot = glk_mrope(tmp[2u * t], tmp[2u * t + 1u], rm, inv_freq, axis_map, t);
    basis[t] = float(bfloat(rot.x));
    basis[half_r + t] = float(bfloat(rot.y));
  } else if (t >= a.rope) {
    basis[t] = tmp[t];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  glk_wht_tg(basis, 128u, t);
  const float val = basis[t] * precise::rsqrt(128.0f);
  const float sm = simd_max(abs(val));
  if (lane == 0u) sg_max[sg] = sm;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float amax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
  const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  device uchar* dst = cache + (ulong(rm.slot) * a.max_ctx + rm.seq_pos) * GL_IDX_Q8_STRIDE;
  const int qi = clamp(int(rint(val * inv)), -127, 127);
  reinterpret_cast<device char*>(dst)[t] = char(qi);
  if (t == 0u) *reinterpret_cast<device float*>(dst + 128u) = sc;
}

// Compressed INT8 WHT indexer scores with row_offset chunking (grid (ceil(keys/8), chunk_rows), tg 256).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_index_scores_q8(
    device const bfloat* q_idx [[buffer(0)]], device const float* weights_proj [[buffer(1)]],
    device const uchar* cache [[buffer(2)]], device const KvRowMeta* rows [[buffer(3)]],
    device float* scores [[buffer(4)]], constant KvIndexArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint r_loc = tg.y;
  if (r_loc >= a.rows || a.id != 128u) return;
  const uint r = a.row_offset + r_loc;
  const KvRowMeta rm = rows[r];
  const uint j = tg.x * 8u + sg;
  threadgroup float ws[64];
  if (t < a.ih) ws[t] = weights_proj[ulong(r) * a.ih + t] * a.head_scale;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (j > rm.seq_pos) return;
  device const uchar* kp = cache + (ulong(rm.slot) * a.max_ctx + j) * GL_IDX_Q8_STRIDE;
  const float k_sc = *reinterpret_cast<device const float*>(kp + 128u);
  const uint c = lane << 2;
  const char4 kb = *reinterpret_cast<device const char4*>(kp + c);
  const float4 kv = float4(kb) * k_sc;
  device const bfloat* qr = q_idx + ulong(r) * a.ih * 128u;
  float total = 0.0f;
  for (uint h = 0u; h < a.ih; ++h) {
    const float4 qv = gl_load_bf4(qr + ulong(h) * 128u + c);
    const float d = fma(qv.w, kv.w, fma(qv.z, kv.z, fma(qv.y, kv.y, qv.x * kv.x)));
    const float sc = gl_simd_sum(d) * a.key_scale;
    if (sc > 0.0f) total = fma(sc, ws[h], total);
  }
  if (lane == 0u) scores[ulong(r_loc) * a.score_stride + j] = total;
}

// Chunk-aware BF16 indexer scores with row_offset (supports 1M context with 64-row score scratch).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_index_scores_bf16_off(
    device const bfloat* q_idx [[buffer(0)]], device const float* weights_proj [[buffer(1)]],
    device const bfloat* cache [[buffer(2)]], device const KvRowMeta* rows [[buffer(3)]],
    device float* scores [[buffer(4)]], constant KvIndexArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint r_loc = tg.y;
  if (r_loc >= a.rows || a.id != 128u) return;
  const uint r = a.row_offset + r_loc;
  const KvRowMeta rm = rows[r];
  const uint j = tg.x * 8u + sg;
  threadgroup float ws[64];
  if (t < a.ih) ws[t] = weights_proj[ulong(r) * a.ih + t] * a.head_scale;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (j > rm.seq_pos) return;
  device const bfloat* k = cache + (ulong(rm.slot) * a.max_ctx + j) * 128u;
  device const bfloat* qr = q_idx + ulong(r) * a.ih * 128u;
  const uint c = lane << 2;
  const float4 kv = gl_load_bf4(k + c);
  float total = 0.0f;
  for (uint h = 0u; h < a.ih; ++h) {
    const float4 qv = gl_load_bf4(qr + ulong(h) * 128u + c);
    const float d = fma(qv.w, kv.w, fma(qv.z, kv.z, fma(qv.y, kv.y, qv.x * kv.x)));
    const float sc = gl_simd_sum(d) * a.key_scale;
    if (sc > 0.0f) total = fma(sc, ws[h], total);
  }
  if (lane == 0u) scores[ulong(r_loc) * a.score_stride + j] = total;
}

inline uint glk_f32_to_ord(float v) {
  if (isnan(v)) return 0u;
  const uint u = as_type<uint>(v);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Chunk-aware deterministic causal Top-K (reads scores[r_loc], writes topk_out[row_offset + r_loc]).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_index_topk_off(
    device const float* scores [[buffer(0)]], device const KvRowMeta* rows [[buffer(1)]],
    device uint* topk_out [[buffer(2)]], device uint* nkeys_out [[buffer(3)]],
    constant KvIndexArgs& a [[buffer(4)]], uint r_loc [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r_loc >= a.rows) return;
  const uint r = a.row_offset + r_loc;
  const KvRowMeta rm = rows[r];
  const uint total = rm.seq_pos + 1u;
  device uint* dst = topk_out + ulong(r) * a.topk;
  if (total <= a.topk) {
    for (uint j = t; j < total; j += 256u) dst[j] = j;
    if (t == 0u) nkeys_out[r] = total;
    return;
  }
  device const float* sr = scores + ulong(r_loc) * a.score_stride;
  threadgroup atomic_uint hist[256];
  threadgroup uint prefix_val, rem_k, sg_eq[8], sg_sel[8];
  if (t == 0u) { prefix_val = 0u; rem_k = a.topk; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint mask = 0u;
  for (int shift = 24; shift >= 0; shift -= 8) {
    atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint pref = prefix_val;
    for (uint j = t; j < total; j += 256u) {
      const uint ord = glk_f32_to_ord(sr[j]);
      if ((ord & mask) == pref) {
        atomic_fetch_add_explicit(&hist[(ord >> uint(shift)) & 0xFFu], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      uint need = rem_k;
      for (int b = 255; b >= 0; --b) {
        const uint cnt = atomic_load_explicit(&hist[b], memory_order_relaxed);
        if (cnt >= need) { prefix_val = pref | (uint(b) << uint(shift)); rem_k = need; break; }
        need -= cnt;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mask |= (0xFFu << uint(shift));
  }
  const uint thresh = prefix_val, eq_need = rem_k;
  uint eq_taken = 0u, out_cur = 0u;
  for (uint base = 0u; base < total && out_cur < a.topk; base += 256u) {
    const uint j = base + t;
    const bool ok = (j < total);
    const uint ord = ok ? glk_f32_to_ord(sr[j]) : 0u;
    const uint is_gt = (ok && ord > thresh) ? 1u : 0u;
    const uint is_eq = (ok && ord == thresh) ? 1u : 0u;
    const uint eq_l = simd_prefix_exclusive_sum(is_eq);
    if (lane == 31u) sg_eq[sg] = eq_l + is_eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint eq_o = 0u, eq_t = 0u;
    for (uint s = 0u; s < 8u; ++s) { if (s < sg) eq_o += sg_eq[s]; eq_t += sg_eq[s]; }
    const uint sel = is_gt | ((is_eq != 0u && (eq_taken + eq_o + eq_l) < eq_need) ? 1u : 0u);
    const uint sel_l = simd_prefix_exclusive_sum(sel);
    if (lane == 31u) sg_sel[sg] = sel_l + sel;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sel_o = 0u, sel_t = 0u;
    for (uint s = 0u; s < 8u; ++s) { if (s < sg) sel_o += sg_sel[s]; sel_t += sg_sel[s]; }
    if (sel != 0u && (out_cur + sel_o + sel_l) < a.topk) dst[out_cur + sel_o + sel_l] = j;
    eq_taken += eq_t;
    out_cur += sel_t;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (t == 0u) nkeys_out[r] = a.topk;
}

// Q8 full-bank MLA KV store: 16 groups of 32 symmetric int8 + 16 half scales + 64 bf16 rope = 672 B/tok.
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_mla_kv_store_q8(
    device const bfloat* kv_a_out [[buffer(0)]], device const bfloat* kv_norm_w [[buffer(1)]],
    device const float* inv_freq [[buffer(2)]], device const uint* axis_map [[buffer(3)]],
    device const KvRowMeta* rows [[buffer(4)]], device uchar* kv_cache [[buffer(5)]],
    constant KvMlaArgs& a [[buffer(6)]], uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows || a.kv_lora != 512u || a.rope != 64u) return;
  threadgroup float part[8];
  device const bfloat* src = kv_a_out + ulong(r) * a.kv_width;
  float ss = 0.0f;
  for (uint d = t; d < 512u; d += 256u) {
    const float v = float(src[d]);
    ss = fma(v, v, ss);
  }
  ss = gl_simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float rstd = precise::rsqrt(tot * (1.0f / 512.0f) + a.eps);
  const KvRowMeta rm = rows[r];
  device uchar* dst = kv_cache + (ulong(rm.slot) * a.max_ctx + rm.seq_pos) * GL_KV_Q8_STRIDE;
  device char* q_dst = reinterpret_cast<device char*>(dst);
  device half* sc_dst = reinterpret_cast<device half*>(dst + 512u);
  device bfloat* rp_dst = reinterpret_cast<device bfloat*>(dst + 544u);
  for (uint pass = 0u; pass < 2u; ++pass) {
    const uint g = sg + pass * 8u;
    const uint d = g * 32u + lane;
    const float v = float(bfloat(float(src[d]) * rstd * float(kv_norm_w[d])));
    const float amax = simd_max(abs(v));
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    q_dst[d] = char(clamp(int(rint(v * inv)), -127, 127));
    if (lane == 0u) sc_dst[g] = half(sc);
  }
  if (t < 32u) {
    const float2 rot = glk_mrope(float(src[512u + 2u * t]), float(src[512u + 2u * t + 1u]),
                                 rm, inv_freq, axis_map, t);
    rp_dst[2u * t] = bfloat(rot.x);
    rp_dst[2u * t + 1u] = bfloat(rot.y);
  }
}

// Q4 WHT-32 full-bank MLA KV store: 16 groups of 32 WHT-32 symmetric Q4 + 16 half scales + 64 bf16 rope = 416 B/tok.
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_mla_kv_store_q4(
    device const bfloat* kv_a_out [[buffer(0)]], device const bfloat* kv_norm_w [[buffer(1)]],
    device const float* inv_freq [[buffer(2)]], device const uint* axis_map [[buffer(3)]],
    device const KvRowMeta* rows [[buffer(4)]], device uchar* kv_cache [[buffer(5)]],
    constant KvMlaArgs& a [[buffer(6)]], uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows || a.kv_lora != 512u || a.rope != 64u) return;
  threadgroup float part[8];
  device const bfloat* src = kv_a_out + ulong(r) * a.kv_width;
  float ss = 0.0f;
  for (uint d = t; d < 512u; d += 256u) {
    const float v = float(src[d]);
    ss = fma(v, v, ss);
  }
  ss = gl_simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float rstd = precise::rsqrt(tot * (1.0f / 512.0f) + a.eps);
  const KvRowMeta rm = rows[r];
  device uchar* dst = kv_cache + (ulong(rm.slot) * a.max_ctx + rm.seq_pos) * GL_KV_Q4_STRIDE;
  device half* sc_dst = reinterpret_cast<device half*>(dst + 256u);
  device bfloat* rp_dst = reinterpret_cast<device bfloat*>(dst + 288u);
  for (uint pass = 0u; pass < 2u; ++pass) {
    const uint g = sg + pass * 8u;
    const uint d = g * 32u + lane;
    const float v = float(bfloat(float(src[d]) * rstd * float(kv_norm_w[d])));
    const float vr = glk_wht32_simd(v, lane);
    const float amax = simd_max(abs(vr));
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 7.0f)) : 0.0f;
    const float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
    const int qi = clamp(int(rint(vr * inv)), -7, 7) + 8;
    const int qi_mate = simd_shuffle_xor(qi, 1u);
    if ((lane & 1u) == 0u) {
      dst[g * 16u + (lane >> 1u)] = uchar((qi & 0xF) | ((qi_mate & 0xF) << 4));
    }
    if (lane == 0u) sc_dst[g] = half(sc);
  }
  if (t < 32u) {
    const float2 rot = glk_mrope(float(src[512u + 2u * t]), float(src[512u + 2u * t + 1u]),
                                 rm, inv_freq, axis_map, t);
    rp_dst[2u * t] = bfloat(rot.x);
    rp_dst[2u * t + 1u] = bfloat(rot.y);
  }
}

// Split-K MLA attend for Q8 Bank A (672 B/tok) + BF16 SWA Bank B; writes unrotated FP32 partials for gl_mla_merge.
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_mla_attend_q8(
    device const bfloat* q_lat [[buffer(0)]], device const bfloat* q_rope [[buffer(1)]],
    device const KvRowMeta* rows [[buffer(2)]], device const uint* keys_a [[buffer(3)]],
    device const uint* nkeys_a [[buffer(4)]], device const uchar* cache_a [[buffer(5)]],
    device const bfloat* cache_b [[buffer(6)]], device float* partial [[buffer(7)]], constant KvMlaArgs& a [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x * 4u + sg;
  const uint s = tg.y;
  const uint r = tg.z;
  if (h >= a.heads || r >= a.rows || a.kv_lora != 512u || a.rope != 64u) return;
  const KvRowMeta rm = rows[r];
  const uint pstride = 514u;
  device float* out = partial + ((ulong(r) * a.heads + h) * GL_KV_TOT_SPLITS + s) * pstride;
  const bool is_bank_b = (s == GL_KV_A_SPLITS);
  uint k_begin = 0u, k_end = 0u;
  if (is_bank_b) { if (!a.is_dual) return; k_end = min(rm.seq_pos + 1u, a.swa_window); }
  else { const uint2 sp = glk_split_span(nkeys_a[r], s); k_begin = sp.x; k_end = sp.y; }
  if (k_begin >= k_end) { if (lane == 0u) { out[0] = -INFINITY; out[1] = 0.0f; } return; }
  device const bfloat* qp = q_lat + (ulong(r) * a.heads + h) * 512u;
  device const bfloat* qrp = q_rope + (ulong(r) * a.heads + h) * 64u;
  float qv[16], ov[16];
  _Pragma("clang loop unroll(full)") for (uint g = 0u; g < 16u; ++g) { qv[g] = float(qp[g * 32u + lane]); ov[g] = 0.0f; }
  const float qr0 = float(qrp[lane]), qr1 = float(qrp[32u + lane]);
  float m = -INFINITY, l = 0.0f;
  if (is_bank_b) {
    const uint start_b = (rm.seq_pos + 1u > a.swa_window) ? (rm.seq_pos + 1u - a.swa_window) : 0u;
    device const bfloat* base_b = cache_b + ulong(rm.slot) * a.swa_cap * a.kv_width;
    for (uint idx = k_begin; idx < k_end; ++idx) {
      device const bfloat* kv = base_b + ulong((start_b + idx) % a.swa_cap) * a.kv_width;
      float kc[16];
      float p = fma(qr0, float(kv[512u + lane]), qr1 * float(kv[544u + lane]));
      _Pragma("clang loop unroll(full)") for (uint g = 0u; g < 16u; ++g) {
        kc[g] = float(kv[g * 32u + lane]);
        p = fma(qv[g], kc[g], p);
      }
      const float sc = gl_simd_sum(p) * a.scale;
      const float mn = max(m, sc);
      const float corr = precise::exp(m - mn), e = precise::exp(sc - mn);
      l = fma(l, corr, e);
      _Pragma("clang loop unroll(full)") for (uint g = 0u; g < 16u; ++g) ov[g] = fma(e, kc[g], ov[g] * corr);
      m = mn;
    }
  } else {
    device const uchar* base_a = cache_a + ulong(rm.slot) * a.max_ctx * GL_KV_Q8_STRIDE;
    for (uint idx = k_begin; idx < k_end; ++idx) {
      device const uchar* kv = base_a + ulong(keys_a[ulong(r) * a.topk + idx]) * GL_KV_Q8_STRIDE;
      device const char* qk = reinterpret_cast<device const char*>(kv);
      device const half* ks = reinterpret_cast<device const half*>(kv + 512u);
      device const bfloat* kr = reinterpret_cast<device const bfloat*>(kv + 544u);
      float kc[16];
      float p = fma(qr0, float(kr[lane]), qr1 * float(kr[32u + lane]));
      _Pragma("clang loop unroll(full)") for (uint g = 0u; g < 16u; ++g) {
        kc[g] = float(qk[g * 32u + lane]) * float(ks[g]);
        p = fma(qv[g], kc[g], p);
      }
      const float sc = gl_simd_sum(p) * a.scale;
      const float mn = max(m, sc);
      const float corr = precise::exp(m - mn), e = precise::exp(sc - mn);
      l = fma(l, corr, e);
      _Pragma("clang loop unroll(full)") for (uint g = 0u; g < 16u; ++g) ov[g] = fma(e, kc[g], ov[g] * corr);
      m = mn;
    }
  }
  if (lane == 0u) { out[0] = m; out[1] = l; }
  _Pragma("clang loop unroll(full)") for (uint g = 0u; g < 16u; ++g) out[2u + g * 32u + lane] = ov[g];
}

// Split-K MLA attend for Q4 WHT-32 Bank A (416 B/tok) + BF16 SWA Bank B; unrotates once before gl_mla_merge.
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_mla_attend_q4(
    device const bfloat* q_lat [[buffer(0)]], device const bfloat* q_rope [[buffer(1)]],
    device const KvRowMeta* rows [[buffer(2)]], device const uint* keys_a [[buffer(3)]],
    device const uint* nkeys_a [[buffer(4)]], device const uchar* cache_a [[buffer(5)]],
    device const bfloat* cache_b [[buffer(6)]], device float* partial [[buffer(7)]], constant KvMlaArgs& a [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x * 4u + sg;
  const uint s = tg.y;
  const uint r = tg.z;
  if (h >= a.heads || r >= a.rows || a.kv_lora != 512u || a.rope != 64u) return;
  const KvRowMeta rm = rows[r];
  const uint pstride = 514u;
  device float* out = partial + ((ulong(r) * a.heads + h) * GL_KV_TOT_SPLITS + s) * pstride;
  const bool is_bank_b = (s == GL_KV_A_SPLITS);
  uint k_begin = 0u, k_end = 0u;
  if (is_bank_b) { if (!a.is_dual) return; k_end = min(rm.seq_pos + 1u, a.swa_window); }
  else { const uint2 sp = glk_split_span(nkeys_a[r], s); k_begin = sp.x; k_end = sp.y; }
  if (k_begin >= k_end) { if (lane == 0u) { out[0] = -INFINITY; out[1] = 0.0f; } return; }
  device const bfloat* qp = q_lat + (ulong(r) * a.heads + h) * 512u;
  device const bfloat* qrp = q_rope + (ulong(r) * a.heads + h) * 64u;
  float qv[16], ov[16];
  _Pragma("clang loop unroll(full)") for (uint g = 0u; g < 16u; ++g) { qv[g] = float(qp[g * 32u + lane]); ov[g] = 0.0f; }
  const float qr0 = float(qrp[lane]), qr1 = float(qrp[32u + lane]);
  float m = -INFINITY, l = 0.0f;
  if (is_bank_b) {
    const uint start_b = (rm.seq_pos + 1u > a.swa_window) ? (rm.seq_pos + 1u - a.swa_window) : 0u;
    device const bfloat* base_b = cache_b + ulong(rm.slot) * a.swa_cap * a.kv_width;
    for (uint idx = k_begin; idx < k_end; ++idx) {
      device const bfloat* kv = base_b + ulong((start_b + idx) % a.swa_cap) * a.kv_width;
      float kc[16];
      float p = fma(qr0, float(kv[512u + lane]), qr1 * float(kv[544u + lane]));
      _Pragma("clang loop unroll(full)") for (uint g = 0u; g < 16u; ++g) {
        kc[g] = float(kv[g * 32u + lane]);
        p = fma(qv[g], kc[g], p);
      }
      const float sc = gl_simd_sum(p) * a.scale;
      const float mn = max(m, sc);
      const float corr = precise::exp(m - mn), e = precise::exp(sc - mn);
      l = fma(l, corr, e);
      _Pragma("clang loop unroll(full)") for (uint g = 0u; g < 16u; ++g) ov[g] = fma(e, kc[g], ov[g] * corr);
      m = mn;
    }
  } else {
    _Pragma("clang loop unroll(full)") for (uint g = 0u; g < 16u; ++g) qv[g] = glk_wht32_simd(qv[g], lane);
    device const uchar* base_a = cache_a + ulong(rm.slot) * a.max_ctx * GL_KV_Q4_STRIDE;
    const uint byte_i = lane >> 1u;
    const bool is_hi = (lane & 1u) != 0u;
    for (uint idx = k_begin; idx < k_end; ++idx) {
      device const uchar* kv = base_a + ulong(keys_a[ulong(r) * a.topk + idx]) * GL_KV_Q4_STRIDE;
      device const half* ks = reinterpret_cast<device const half*>(kv + 256u);
      device const bfloat* kr = reinterpret_cast<device const bfloat*>(kv + 288u);
      float kc[16];
      float p = fma(qr0, float(kr[lane]), qr1 * float(kr[32u + lane]));
      _Pragma("clang loop unroll(full)") for (uint g = 0u; g < 16u; ++g) {
        const uchar pk = kv[g * 16u + byte_i];
        const int qn = is_hi ? int(pk >> 4u) : int(pk & 0xFu);
        kc[g] = float(qn - 8) * float(ks[g]);
        p = fma(qv[g], kc[g], p);
      }
      const float sc = gl_simd_sum(p) * a.scale;
      const float mn = max(m, sc);
      const float corr = precise::exp(m - mn), e = precise::exp(sc - mn);
      l = fma(l, corr, e);
      _Pragma("clang loop unroll(full)") for (uint g = 0u; g < 16u; ++g) ov[g] = fma(e, kc[g], ov[g] * corr);
      m = mn;
    }
    _Pragma("clang loop unroll(full)") for (uint g = 0u; g < 16u; ++g) ov[g] = glk_wht32_simd(ov[g], lane);
  }
  if (lane == 0u) { out[0] = m; out[1] = l; }
  _Pragma("clang loop unroll(full)") for (uint g = 0u; g < 16u; ++g) out[2u + g * 32u + lane] = ov[g];
}
