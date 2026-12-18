// Amazon-FMR/Ergo-dspark Metal kernels: tap pack, norm, RoPE, GQA, SwiGLU, Q8/64 Markov (1x/3x/top3), conf.
#include <metal_stdlib>
using namespace metal;

inline float ds_fma4(float4 a, float4 b, float c) {
  return fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, fma(a.w, b.w, c))));
}

inline float ds_tg_sum(float v, threadgroup float* sh, ushort sg, ushort lane) {
  v = simd_sum(v);
  if (lane == 0) sh[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint g = 0; g < 8; ++g) tot += sh[g];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return tot;
}

inline float4 ds_q8_u4(uchar4 q, float4 sv, float4 bv) { return fma(sv, float4(q), bv); }

struct DsTapArgs {
  uint rows, hidden, num_taps, tap_idx;
};

// Pack target FP32 residual [rows, H] into interleaved BF16 taps [rows, num_taps, H].
kernel void ergo_dspark_tap_pack(const device float* res [[buffer(0)]], device bfloat* taps [[buffer(1)]],
                                 constant DsTapArgs& a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= a.hidden || gid.y >= a.rows) return;
  const ulong src_i = ulong(gid.y) * a.hidden + gid.x;
  const ulong dst_i = (ulong(gid.y) * a.num_taps + a.tap_idx) * a.hidden + gid.x;
  taps[dst_i] = bfloat(res[src_i]);
}

struct DsNormArgs {
  uint rows, hidden;
  float eps;
};

// Standard Qwen3 RMSNorm: BF16 in -> BF16 out (w * x / rms(x)).
kernel void ergo_dspark_rmsnorm(const device bfloat* x [[buffer(0)]], const device float* w [[buffer(1)]],
                                device bfloat* out [[buffer(2)]], constant DsNormArgs& a [[buffer(3)]],
                                uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = gid.y;
  if (row >= a.rows) return;
  const ulong off = ulong(row) * a.hidden;
  threadgroup float sh[8];
  float sq = 0.0f;
  for (uint c = tid; c < a.hidden; c += 256u) {
    float v = float(x[off + c]);
    sq = fma(v, v, sq);
  }
  float inv = rsqrt(ds_tg_sum(sq, sh, sg, lane) / float(a.hidden) + a.eps);
  for (uint c = tid; c < a.hidden; c += 256u) out[off + c] = bfloat(float(x[off + c]) * inv * w[c]);
}

// Local residual add + Qwen3 RMSNorm -> BF16 (float4).
kernel void ergo_dspark_add_rmsnorm(const device float* delta [[buffer(0)]], const device float* w [[buffer(1)]],
                                    device float* residual [[buffer(2)]], device bfloat* out [[buffer(3)]],
                                    constant DsNormArgs& a [[buffer(4)]], uint2 gid [[threadgroup_position_in_grid]],
                                    ushort tid [[thread_index_in_threadgroup]],
                                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = gid.y;
  if (row >= a.rows) return;
  const uint h4 = a.hidden >> 2u;
  const ulong off4 = (ulong(row) * a.hidden) >> 2u;
  const device float4 *d4 = (const device float4*)delta, *w4 = (const device float4*)w;
  device float4* r4 = (device float4*)residual;
  device bfloat4* o4 = (device bfloat4*)out;
  threadgroup float sh[8];
  float sq = 0.0f;
  for (uint c = tid; c < h4; c += 256u) {
    ulong at = off4 + c;
    float4 rn = r4[at] + d4[at];
    r4[at] = rn;
    sq = fma(rn.x, rn.x, fma(rn.y, rn.y, fma(rn.z, rn.z, fma(rn.w, rn.w, sq))));
  }
  float inv = rsqrt(ds_tg_sum(sq, sh, sg, lane) / float(a.hidden) + a.eps);
  for (uint c = tid; c < h4; c += 256u) o4[off4 + c] = bfloat4(r4[off4 + c] * inv * w4[c]);
}

struct DsQkArgs {
  uint rows, num_heads, num_kv_heads, ring_size;
  uint kv_only, blk_size, n_streams, pad;
  float eps, theta;
  uint slots[4];
  uint pos0[4];
};

// Qwen3 QK-norm + split-half RoPE from packed QKV (or packed KV when kv_only != 0); stores K/V into sliding ring.
kernel void ergo_dspark_qk_rope(const device bfloat* qkv_in [[buffer(0)]], const device float* q_norm [[buffer(1)]],
                                const device float* k_norm [[buffer(2)]], device bfloat* q_out [[buffer(3)]],
                                device bfloat* k_ring [[buffer(4)]], device bfloat* v_ring [[buffer(5)]],
                                constant DsQkArgs& a [[buffer(6)]], uint2 gid [[threadgroup_position_in_grid]],
                                ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u;
  const uint unit = gid.x, row = gid.y;
  const uint qh = (a.kv_only != 0) ? 0u : a.num_heads;
  if (row >= a.rows || unit >= qh + a.num_kv_heads) return;
  const bool is_q = unit < qh;
  const uint h = is_q ? unit : (unit - qh);
  const uint st = (a.n_streams > 1u) ? (row / a.blk_size) : 0u;
  const uint lr = (a.n_streams > 1u) ? (row - st * a.blk_size) : row;
  const uint slot = a.slots[st], p_abs = a.pos0[st] + lr;
  const ulong stride = ulong(qh + 2u * a.num_kv_heads) * D;
  const device bfloat* row_p = qkv_in + ulong(row) * stride;
  const device bfloat* src = is_q ? (row_p + ulong(h) * D) : (row_p + ulong(qh + h) * D);
  const device float* nw = is_q ? q_norm : k_norm;

  float v0 = float(src[lane]), v1 = float(src[32 + lane]), v2 = float(src[64 + lane]), v3 = float(src[96 + lane]);
  float sq = simd_sum(fma(v0, v0, fma(v1, v1, fma(v2, v2, v3 * v3))));
  float inv = rsqrt(sq / float(D) + a.eps);
  float n0 = v0 * inv * nw[lane], n1 = v1 * inv * nw[32 + lane];
  float n2 = v2 * inv * nw[64 + lane], n3 = v3 * inv * nw[96 + lane];

  const float pos = float(p_abs);
  const float f0 = pos / precise::pow(a.theta, float(2u * lane) / float(D));
  const float f1 = pos / precise::pow(a.theta, float(2u * (32u + lane)) / float(D));
  const float c0 = precise::cos(f0), s0 = precise::sin(f0);
  const float c1 = precise::cos(f1), s1 = precise::sin(f1);
  const float r0 = n0 * c0 - n2 * s0, r2 = n2 * c0 + n0 * s0;
  const float r1 = n1 * c1 - n3 * s1, r3 = n3 * c1 + n1 * s1;

  if (is_q) {
    device bfloat* dst = q_out + (ulong(row) * a.num_heads + h) * D;
    dst[lane] = bfloat(r0); dst[32 + lane] = bfloat(r1); dst[64 + lane] = bfloat(r2); dst[96 + lane] = bfloat(r3);
  } else {
    const uint rpos = p_abs % a.ring_size;
    const ulong kv_off = ((ulong(slot) * a.ring_size + rpos) * a.num_kv_heads + h) * D;
    device bfloat* kd = k_ring + kv_off;
    kd[lane] = bfloat(r0); kd[32 + lane] = bfloat(r1); kd[64 + lane] = bfloat(r2); kd[96 + lane] = bfloat(r3);
    const device bfloat* vs = row_p + ulong(qh + a.num_kv_heads + h) * D;
    device bfloat* vd = v_ring + kv_off;
    vd[lane] = vs[lane]; vd[32 + lane] = vs[32 + lane]; vd[64 + lane] = vs[64 + lane]; vd[96 + lane] = vs[96 + lane];
  }
}

struct DsAttnArgs {
  uint rows, num_heads, num_kv_heads, ring_size;
  uint blk_size, n_streams;
  float scale, pad;
  uint slots[4];
  uint lo_pos[4];
  uint hi_pos[4];
};

// Bidirectional block GQA over [lo_pos .. hi_pos) in per-slot sliding ring (supports batched streams).
kernel void ergo_dspark_attn(const device bfloat* q_in [[buffer(0)]], const device bfloat* k_ring [[buffer(1)]],
                             const device bfloat* v_ring [[buffer(2)]], device bfloat* out [[buffer(3)]],
                             constant DsAttnArgs& a [[buffer(4)]], uint2 gid [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u;
  const uint head = gid.x, row = gid.y;
  if (head >= a.num_heads || row >= a.rows) return;
  const uint st = (a.n_streams > 1u) ? (row / a.blk_size) : 0u;
  const uint kv_head = head / (a.num_heads / a.num_kv_heads);
  const float4 qv = float4(((const device bfloat4*)(q_in + (ulong(row) * a.num_heads + head) * D))[lane]) * a.scale;

  const ulong slot_base = ulong(a.slots[st]) * a.ring_size;
  const ulong kv_stride = ulong(a.num_kv_heads) * D;
  const ulong kh_off = ulong(kv_head) * D;
  const uint lo = a.lo_pos[st], hi = a.hi_pos[st];

  float m_val = -INFINITY, l_val = 0.0f;
  float4 av = float4(0.0f);
  for (uint t = lo + uint(sg); t < hi; t += 4u) {
    const ulong kv_i = (slot_base + (t % a.ring_size)) * kv_stride + kh_off;
    float4 kv = float4(((const device bfloat4*)(k_ring + kv_i))[lane]);
    float s = simd_sum(fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, qv.w * kv.w))));
    float nm = max(m_val, s);
    float al = (m_val == -INFINITY) ? 0.0f : exp(m_val - nm);
    float pr = exp(s - nm);
    l_val = fma(l_val, al, pr);
    m_val = nm;
    float4 vv = float4(((const device bfloat4*)(v_ring + kv_i))[lane]);
    av = fma(av, float4(al), float4(pr) * vv);
  }

  threadgroup float tg_m[4], tg_l[4];
  threadgroup float4 tg_a[4][32];
  if (lane == 0) { tg_m[sg] = m_val; tg_l[sg] = l_val; }
  tg_a[sg][lane] = av;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;

  float gm = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
  float gl = 0.0f;
  float4 ov = float4(0.0f);
  for (uint s = 0; s < 4; ++s) {
    float w = (tg_l[s] > 0.0f) ? exp(tg_m[s] - gm) : 0.0f;
    gl += tg_l[s] * w;
    ov = fma(tg_a[s][lane], float4(w), ov);
  }
  float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  ((device bfloat4*)(out + (ulong(row) * a.num_heads + head) * D))[lane] = bfloat4(ov * inv_l);
}

// GQA-8 FlashDecoding split-K for DSpark long context (SPLITS=32, 64-tok blocks, 4 rows/TG, 1 SG per Q head).
[[kernel, max_total_threads_per_threadgroup(256)]]
void ergo_dspark_attn_split(const device bfloat* q_in [[buffer(0)]], const device bfloat* k_ring [[buffer(1)]],
                            const device bfloat* v_ring [[buffer(2)]], device float* partials [[buffer(3)]],
                            constant DsAttnArgs& a [[buffer(4)]], uint3 gid [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u, SPLITS = 32u, STRIDE = 132u, BLK = 64u;
  const uint kvh = gid.x, r0 = gid.y * 4u, sp = gid.z, gqa = a.num_heads / a.num_kv_heads;
  if (kvh >= a.num_kv_heads || r0 >= a.rows || sp >= SPLITS || uint(sg) >= gqa) return;
  const uint head = kvh * gqa + uint(sg), st = (a.n_streams > 1u) ? (r0 / a.blk_size) : 0u;
  const uint nr = min(4u, a.rows - r0);
  const ulong slot_base = ulong(a.slots[st]) * a.ring_size, kv_stride = ulong(a.num_kv_heads) * D, kh_off = ulong(kvh) * D;
  const uint lo = a.lo_pos[st], hi = a.hi_pos[st];
  float4 qv[4], av[4];
  float mv[4], lv[4];
  for (uint j = 0u; j < 4u; ++j) {
    mv[j] = -INFINITY; lv[j] = 0.0f; av[j] = float4(0.0f);
    qv[j] = (j < nr) ? (float4(((const device bfloat4*)(q_in + (ulong(r0 + j) * a.num_heads + head) * D))[lane]) * a.scale) : float4(0.0f);
  }
  uint blk0 = lo / BLK, rem = blk0 & (SPLITS - 1u);
  blk0 += (sp >= rem) ? (sp - rem) : (SPLITS - rem + sp);
  for (uint t0 = blk0 * BLK; t0 < hi; t0 += SPLITS * BLK) {
    const uint t_start = max(t0, lo), t_lim = min(t0 + BLK, hi);
    uint rpos = t_start % a.ring_size;
    for (uint t = t_start; t < t_lim; ++t) {
      const ulong kv_i = (slot_base + rpos) * kv_stride + kh_off;
      if (++rpos == a.ring_size) rpos = 0u;
      const float4 kv = float4(((const device bfloat4*)(k_ring + kv_i))[lane]);
      const float4 vv = float4(((const device bfloat4*)(v_ring + kv_i))[lane]);
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        const float s = simd_sum(ds_fma4(qv[j], kv, 0.0f));
        const float nm = max(mv[j], s);
        const float al = (mv[j] == -INFINITY) ? 0.0f : exp(mv[j] - nm);
        const float pr = exp(s - nm);
        lv[j] = fma(lv[j], al, pr); mv[j] = nm;
        av[j] = fma(av[j], float4(al), float4(pr) * vv);
      }
    }
  }
  for (uint j = 0u; j < nr; ++j) {
    device float* dst = partials + (ulong((r0 + j) * a.num_heads + head) * SPLITS + sp) * STRIDE;
    if (lane == 0u) { dst[0] = mv[j]; dst[1] = lv[j]; }
    ((device float4*)(dst + 4u))[lane] = av[j];
  }
}

// Split-K reduction across 32 splits for DSpark bidirectional block attention.
[[kernel, max_total_threads_per_threadgroup(32)]]
void ergo_dspark_attn_reduce(const device float* partials [[buffer(0)]], device bfloat* out [[buffer(1)]],
                             constant DsAttnArgs& a [[buffer(2)]], uint2 gid [[threadgroup_position_in_grid]],
                             ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u, SPLITS = 32u, STRIDE = 132u;
  const uint head = gid.x, row = gid.y;
  if (head >= a.num_heads || row >= a.rows) return;
  const device float* base = partials + ulong(row * a.num_heads + head) * SPLITS * STRIDE;
  float gm = -INFINITY;
  for (uint sp = 0u; sp < SPLITS; ++sp) gm = max(gm, base[sp * STRIDE]);
  float gl = 0.0f;
  float4 ov = float4(0.0f);
  for (uint sp = 0u; sp < SPLITS; ++sp) {
    const device float* p = base + sp * STRIDE;
    const float ls = p[1];
    if (ls > 0.0f) {
      const float w = exp(p[0] - gm);
      gl += ls * w;
      ov = fma(((const device float4*)(p + 4u))[lane], float4(w), ov);
    }
  }
  const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  ((device bfloat4*)(out + (ulong(row) * a.num_heads + head) * D))[lane] = bfloat4(ov * inv_l);
}

// Vectorized bfloat4 SwiGLU over packed gate_up [rows, 2*mp] -> out [rows, mp] (mp % 4 == 0).
kernel void ergo_dspark_swiglu(const device bfloat4* gate_up [[buffer(0)]], device bfloat4* out [[buffer(1)]],
                               constant uint2& rm [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
  const uint mp4 = rm.y >> 2u, total4 = rm.x * mp4;
  if (tid >= total4) return;
  const uint row = tid / mp4, col = tid - row * mp4;
  const ulong row_base = ulong(row) * (mp4 << 1);
  const float4 g = float4(gate_up[row_base + col]);
  const float4 u = float4(gate_up[row_base + mp4 + col]);
  const float4 silu = g / (1.0f + exp(-g));
  out[tid] = bfloat4(silu * u);
}

struct DsConfHidArgs {
  uint rows, hidden;
  float bias;
};

// Hidden part of confidence_head: dot(conf_w[0..H], normed_hidden[row]) + bias -> hid_out[row].
kernel void ergo_dspark_conf_hid(const device bfloat* x [[buffer(0)]], const device float* conf_w [[buffer(1)]],
                                 device float* hid_out [[buffer(2)]], constant DsConfHidArgs& a [[buffer(3)]],
                                 uint row [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                                 ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const uint h4 = a.hidden >> 2u;
  const device bfloat4* x4 = (const device bfloat4*)(x + ulong(row) * a.hidden);
  const device float4* w4 = (const device float4*)conf_w;
  threadgroup float sh[8];
  float acc = 0.0f;
  for (uint c = tid; c < h4; c += 256u) acc = ds_fma4(float4(x4[c]), w4[c], acc);
  float tot = ds_tg_sum(acc, sh, sg, lane);
  if (tid == 0u) hid_out[row] = tot + a.bias;
}

struct DsMarkovArgs {
  uint vlen, rank, step, parts;
};

// Coalesced Q8/64 full-vocab Markov argmax part (8 simdgroups/TG, 8B uint2/lane at rank=256).
[[max_total_threads_per_threadgroup(256)]]
kernel void ergo_dspark_markov_part(const device float* logits [[buffer(0)]], const device bfloat* w1 [[buffer(1)]],
                                    const device uint2* w2q [[buffer(2)]], const device bfloat* w2s [[buffer(3)]],
                                    const device bfloat* w2b [[buffer(4)]], const device uint* seq [[buffer(5)]],
                                    device float* part_val [[buffer(6)]], device uint* part_id [[buffer(7)]],
                                    constant DsMarkovArgs& a [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
  const uint prev = seq[a.step], gpr = a.rank >> 6u, stride = a.parts * 8u;
  const device float* lrow = logits + ulong(a.step) * a.vlen;
  float best = -INFINITY;
  uint best_id = 0xFFFFFFFFu;
  if (a.rank == 256u) {
    const device bfloat4* w1p = (const device bfloat4*)(w1 + ulong(prev) * 256u) + lane * 2u;
    const float4 e0 = float4(w1p[0]), e1 = float4(w1p[1]);
    const uint g = lane >> 3u;
    for (uint v = tg * 8u + sg; v < a.vlen; v += stride) {
      const uint2 u = w2q[ulong(v) * 32ul + lane];
      const float4 sv = float4(float(w2s[ulong(v) * 4ul + g])), bv = float4(float(w2b[ulong(v) * 4ul + g]));
      float dot = ds_fma4(ds_q8_u4(as_type<uchar4>(u.x), sv, bv), e0, ds_fma4(ds_q8_u4(as_type<uchar4>(u.y), sv, bv), e1, 0.0f));
      float tot = simd_sum(dot) + lrow[v];
      if (tot > best || (tot == best && v < best_id)) { best = tot; best_id = v; }
    }
  } else {
    const device bfloat* w1_row = w1 + ulong(prev) * a.rank;
    const device uchar* w2u = (const device uchar*)w2q;
    for (uint v = tg * 8u + sg; v < a.vlen; v += stride) {
      float dot = 0.0f;
      for (uint i = lane; i < a.rank; i += 32u) {
        const uint g = i >> 6u;
        float wv = fma(float(w2s[ulong(v) * gpr + g]), float(w2u[ulong(v) * a.rank + i]), float(w2b[ulong(v) * gpr + g]));
        dot = fma(wv, float(w1_row[i]), dot);
      }
      float tot = simd_sum(dot) + lrow[v];
      if (tot > best || (tot == best && v < best_id)) { best = tot; best_id = v; }
    }
  }
  threadgroup float vb[8];
  threadgroup uint vi[8];
  if (lane == 0u) { vb[sg] = best; vi[sg] = best_id; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  best = (lane < 8u) ? vb[lane] : -INFINITY;
  best_id = (lane < 8u) ? vi[lane] : 0xFFFFFFFFu;
  for (ushort o = 4; o > 0; o >>= 1) {
    float ob = simd_shuffle_xor(best, o);
    uint oi = simd_shuffle_xor(best_id, o);
    if (ob > best || (ob == best && oi < best_id)) { best = ob; best_id = oi; }
  }
  if (lane == 0u) { part_val[tg] = best; part_id[tg] = best_id; }
}

// Fused 3-query Q8/64 Markov argmax (main + 2 siblings in ONE single pass over markov_w2 at step 1..2).
[[max_total_threads_per_threadgroup(256)]]
kernel void ergo_dspark_markov_part3(const device float* logits [[buffer(0)]], const device bfloat* w1 [[buffer(1)]],
                                     const device uint2* w2q [[buffer(2)]], const device bfloat* w2s [[buffer(3)]],
                                     const device bfloat* w2b [[buffer(4)]], const device uint* seq [[buffer(5)]],
                                     const device uint* sib_seq [[buffer(6)]], device float* part_val [[buffer(7)]],
                                     device uint* part_id [[buffer(8)]], constant DsMarkovArgs& a [[buffer(9)]],
                                     uint tg [[threadgroup_position_in_grid]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
  const uint p0 = seq[a.step], p1 = sib_seq[a.step], p2 = sib_seq[4u + a.step];
  const device float* lrow = logits + ulong(a.step) * a.vlen;
  const uint stride = a.parts * 8u, g = lane >> 3u;
  const device bfloat4* w10 = (const device bfloat4*)(w1 + ulong(p0) * 256u) + lane * 2u;
  const device bfloat4* w11 = (const device bfloat4*)(w1 + ulong(p1) * 256u) + lane * 2u;
  const device bfloat4* w12 = (const device bfloat4*)(w1 + ulong(p2) * 256u) + lane * 2u;
  const float4 e00 = float4(w10[0]), e01 = float4(w10[1]);
  const float4 e10 = float4(w11[0]), e11 = float4(w11[1]);
  const float4 e20 = float4(w12[0]), e21 = float4(w12[1]);
  float b0 = -INFINITY, b1 = -INFINITY, b2 = -INFINITY;
  uint i0 = 0xFFFFFFFFu, i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu;
  for (uint v = tg * 8u + sg; v < a.vlen; v += stride) {
    const uint2 u = w2q[ulong(v) * 32ul + lane];
    const float4 sv = float4(float(w2s[ulong(v) * 4ul + g])), bv = float4(float(w2b[ulong(v) * 4ul + g]));
    const float4 q0 = ds_q8_u4(as_type<uchar4>(u.x), sv, bv), q1 = ds_q8_u4(as_type<uchar4>(u.y), sv, bv);
    const float lv = lrow[v];
    float t0 = simd_sum(ds_fma4(q0, e00, ds_fma4(q1, e01, 0.0f))) + lv;
    float t1 = simd_sum(ds_fma4(q0, e10, ds_fma4(q1, e11, 0.0f))) + lv;
    float t2 = simd_sum(ds_fma4(q0, e20, ds_fma4(q1, e21, 0.0f))) + lv;
    if (t0 > b0 || (t0 == b0 && v < i0)) { b0 = t0; i0 = v; }
    if (t1 > b1 || (t1 == b1 && v < i1)) { b1 = t1; i1 = v; }
    if (t2 > b2 || (t2 == b2 && v < i2)) { b2 = t2; i2 = v; }
  }
  threadgroup float vb[24];
  threadgroup uint vi[24];
  if (lane == 0u) {
    vb[sg] = b0; vi[sg] = i0; vb[8u + sg] = b1; vi[8u + sg] = i1; vb[16u + sg] = b2; vi[16u + sg] = i2;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < 3u) {
    float bv = (lane < 8u) ? vb[sg * 8u + lane] : -INFINITY;
    uint iv = (lane < 8u) ? vi[sg * 8u + lane] : 0xFFFFFFFFu;
    for (ushort o = 4; o > 0; o >>= 1) {
      float ob = simd_shuffle_xor(bv, o); uint oi = simd_shuffle_xor(iv, o);
      if (ob > bv || (ob == bv && oi < iv)) { bv = ob; iv = oi; }
    }
    if (lane == 0u) { part_val[ulong(sg) * a.parts + tg] = bv; part_id[ulong(sg) * a.parts + tg] = iv; }
  }
}

struct DsReduceArgs {
  uint parts, step, hidden, rank;
  uint has_conf;
};

// Reduce Markov parts -> seq[step + 1] and optionally compute confidence sigmoid(hid + dot(conf_w, w1[prev])).
[[max_total_threads_per_threadgroup(32)]]
kernel void ergo_dspark_markov_reduce(const device float* part_val [[buffer(0)]], const device uint* part_id [[buffer(1)]],
                                      const device bfloat* w1 [[buffer(2)]], const device float* conf_w [[buffer(3)]],
                                      const device float* conf_hid [[buffer(4)]], device uint* seq [[buffer(5)]],
                                      device float* conf_out [[buffer(6)]], constant DsReduceArgs& a [[buffer(7)]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
  float best = -INFINITY;
  uint best_id = 0xFFFFFFFFu;
  for (uint p = lane; p < a.parts; p += 32u) {
    float v = part_val[p];
    uint id = part_id[p];
    if (v > best || (v == best && id < best_id)) { best = v; best_id = id; }
  }
  for (ushort o = 16; o > 0; o >>= 1) {
    float ob = simd_shuffle_xor(best, o);
    uint oi = simd_shuffle_xor(best_id, o);
    if (ob > best || (ob == best && oi < best_id)) { best = ob; best_id = oi; }
  }
  float mdot = 0.0f;
  if (a.has_conf != 0u) {
    const uint prev = seq[a.step];
    const device bfloat* w1_row = w1 + ulong(prev) * a.rank;
    const device float* mw = conf_w + a.hidden;
    float s = 0.0f;
    for (uint i = lane; i < a.rank; i += 32u) s = fma(float(w1_row[i]), mw[i], s);
    mdot = simd_sum(s);
  }
  if (lane == 0u) {
    seq[a.step + 1u] = best_id;
    if (a.has_conf != 0u) conf_out[a.step] = 1.0f / (1.0f + precise::exp(-(conf_hid[a.step] + mdot)));
  }
}

// Coalesced step-0 top-3 Q8/64 Markov + exact full-vocab log-sum-exp (zero extra DRAM passes).
[[max_total_threads_per_threadgroup(256)]]
kernel void ergo_dspark_markov_top3(const device float* logits [[buffer(0)]], const device bfloat* w1 [[buffer(1)]],
                                    const device uint2* w2q [[buffer(2)]], const device bfloat* w2s [[buffer(3)]],
                                    const device bfloat* w2b [[buffer(4)]], const device uint* seq [[buffer(5)]],
                                    device float* part_val [[buffer(6)]], device uint* part_id [[buffer(7)]],
                                    device float* part_lse [[buffer(8)]], constant DsMarkovArgs& a [[buffer(9)]],
                                    uint tg [[threadgroup_position_in_grid]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
  const uint prev = seq[0], gpr = a.rank >> 6u, stride = a.parts * 8u, g256 = lane >> 3u;
  float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, lm = -INFINITY, ll = 0.0f;
  uint i0 = 0xFFFFFFFFu, i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu;
  const device bfloat4* w1p = (const device bfloat4*)(w1 + ulong(prev) * 256u) + lane * 2u;
  const float4 e0 = (a.rank == 256u) ? float4(w1p[0]) : float4(0.0f);
  const float4 e1 = (a.rank == 256u) ? float4(w1p[1]) : float4(0.0f);
  const device bfloat* w1_row = w1 + ulong(prev) * a.rank;
  const device uchar* w2u = (const device uchar*)w2q;
  for (uint v = tg * 8u + sg; v < a.vlen; v += stride) {
    float dot = 0.0f;
    if (a.rank == 256u) {
      const uint2 u = w2q[ulong(v) * 32ul + lane];
      const float4 sv = float4(float(w2s[ulong(v) * 4ul + g256])), bv = float4(float(w2b[ulong(v) * 4ul + g256]));
      dot = ds_fma4(ds_q8_u4(as_type<uchar4>(u.x), sv, bv), e0, ds_fma4(ds_q8_u4(as_type<uchar4>(u.y), sv, bv), e1, 0.0f));
    } else {
      for (uint i = lane; i < a.rank; i += 32u) {
        const uint g = i >> 6u;
        float wv = fma(float(w2s[ulong(v) * gpr + g]), float(w2u[ulong(v) * a.rank + i]), float(w2b[ulong(v) * gpr + g]));
        dot = fma(wv, float(w1_row[i]), dot);
      }
    }
    float tot = simd_sum(dot) + logits[v];
    if (tot > lm) { ll = (lm == -INFINITY) ? 1.0f : fma(ll, exp(lm - tot), 1.0f); lm = tot; }
    else { ll += exp(tot - lm); }
    if (tot > v0 || (tot == v0 && v < i0)) { v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = tot; i0 = v; }
    else if (tot > v1 || (tot == v1 && v < i1)) { v2 = v1; i2 = i1; v1 = tot; i1 = v; }
    else if (tot > v2 || (tot == v2 && v < i2)) { v2 = tot; i2 = v; }
  }
  threadgroup float tv[24], tm[8], tl[8];
  threadgroup uint ti[24];
  if (lane == 0u) {
    tv[sg * 3u] = v0; tv[sg * 3u + 1u] = v1; tv[sg * 3u + 2u] = v2;
    ti[sg * 3u] = i0; ti[sg * 3u + 1u] = i1; ti[sg * 3u + 2u] = i2;
    tm[sg] = lm; tl[sg] = ll;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane == 0u) {
    float g0 = -INFINITY, g1 = -INFINITY, g2 = -INFINITY, gm = -INFINITY, gl = 0.0f;
    uint gi0 = 0xFFFFFFFFu, gi1 = 0xFFFFFFFFu, gi2 = 0xFFFFFFFFu;
    for (uint s = 0u; s < 8u; ++s) {
      if (tl[s] > 0.0f) {
        if (tm[s] > gm) { gl = (gm == -INFINITY) ? tl[s] : fma(gl, exp(gm - tm[s]), tl[s]); gm = tm[s]; }
        else { gl += tl[s] * exp(tm[s] - gm); }
      }
      for (uint k = 0u; k < 3u; ++k) {
        float cv = tv[s * 3u + k]; uint ci = ti[s * 3u + k];
        if (cv > g0 || (cv == g0 && ci < gi0)) { g2 = g1; gi2 = gi1; g1 = g0; gi1 = gi0; g0 = cv; gi0 = ci; }
        else if (cv > g1 || (cv == g1 && ci < gi1)) { g2 = g1; gi2 = gi1; g1 = cv; gi1 = ci; }
        else if (cv > g2 || (cv == g2 && ci < gi2)) { g2 = cv; gi2 = ci; }
      }
    }
    part_val[tg * 3u] = g0; part_val[tg * 3u + 1u] = g1; part_val[tg * 3u + 2u] = g2;
    part_id[tg * 3u] = gi0; part_id[tg * 3u + 1u] = gi1; part_id[tg * 3u + 2u] = gi2;
    part_lse[tg] = gm + log(max(gl, 1e-30f));
  }
}

// Reduce step-0 top-3 Markov parts -> seq[1], conf_out[0], and sib_out[0..5] = {id1, id2, p1, p2, 0, 0}.
[[max_total_threads_per_threadgroup(32)]]
kernel void ergo_dspark_markov_reduce_top3(const device float* part_val [[buffer(0)]], const device uint* part_id [[buffer(1)]],
                                           const device float* part_lse [[buffer(2)]], const device bfloat* w1 [[buffer(3)]],
                                           const device float* conf_w [[buffer(4)]], const device float* conf_hid [[buffer(5)]],
                                           device uint* seq [[buffer(6)]], device float* conf_out [[buffer(7)]],
                                           device uint* sib_seq [[buffer(8)]], device uint* sib_out [[buffer(9)]],
                                           constant DsReduceArgs& a [[buffer(10)]], ushort lane [[thread_index_in_simdgroup]]) {
  float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, lm = -INFINITY, ll = 0.0f;
  uint i0 = 0xFFFFFFFFu, i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu;
  for (uint p = lane; p < a.parts; p += 32u) {
    float e = part_lse[p];
    if (e > lm) { ll = (lm == -INFINITY) ? 1.0f : fma(ll, exp(lm - e), 1.0f); lm = e; }
    else { ll += exp(e - lm); }
    for (uint k = 0u; k < 3u; ++k) {
      float cv = part_val[p * 3u + k]; uint ci = part_id[p * 3u + k];
      if (cv > v0 || (cv == v0 && ci < i0)) { v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = cv; i0 = ci; }
      else if (cv > v1 || (cv == v1 && ci < i1)) { v2 = v1; i2 = i1; v1 = cv; i1 = ci; }
      else if (cv > v2 || (cv == v2 && ci < i2)) { v2 = cv; i2 = ci; }
    }
  }
  threadgroup float tv[96], tm[32], tl[32];
  threadgroup uint ti[96];
  tv[lane * 3u] = v0; tv[lane * 3u + 1u] = v1; tv[lane * 3u + 2u] = v2;
  ti[lane * 3u] = i0; ti[lane * 3u + 1u] = i1; ti[lane * 3u + 2u] = i2;
  tm[lane] = lm; tl[lane] = ll;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  float mdot = 0.0f;
  if (a.has_conf != 0u) {
    const device bfloat* w1_row = w1 + ulong(seq[0]) * a.rank;
    const device float* mw = conf_w + a.hidden;
    float s = 0.0f;
    for (uint i = lane; i < a.rank; i += 32u) s = fma(float(w1_row[i]), mw[i], s);
    mdot = simd_sum(s);
  }
  if (lane == 0u) {
    float g0 = -INFINITY, g1 = -INFINITY, g2 = -INFINITY, gm = -INFINITY, gl = 0.0f;
    uint gi0 = 0xFFFFFFFFu, gi1 = 0xFFFFFFFFu, gi2 = 0xFFFFFFFFu;
    for (uint s = 0u; s < 32u; ++s) {
      if (tl[s] > 0.0f) {
        if (tm[s] > gm) { gl = (gm == -INFINITY) ? tl[s] : fma(gl, exp(gm - tm[s]), tl[s]); gm = tm[s]; }
        else { gl += tl[s] * exp(tm[s] - gm); }
      }
      for (uint k = 0u; k < 3u; ++k) {
        float cv = tv[s * 3u + k]; uint ci = ti[s * 3u + k];
        if (cv > g0 || (cv == g0 && ci < gi0)) { g2 = g1; gi2 = gi1; g1 = g0; gi1 = gi0; g0 = cv; gi0 = ci; }
        else if (cv > g1 || (cv == g1 && ci < gi1)) { g2 = g1; gi2 = gi1; g1 = cv; gi1 = ci; }
        else if (cv > g2 || (cv == g2 && ci < gi2)) { g2 = cv; gi2 = ci; }
      }
    }
    const float lse = gm + log(max(gl, 1e-30f));
    seq[1] = gi0;
    if (a.has_conf != 0u) conf_out[0] = 1.0f / (1.0f + precise::exp(-(conf_hid[0] + mdot)));
    sib_seq[1] = gi1; sib_seq[5] = gi2;
    sib_out[0] = gi1; sib_out[1] = gi2;
    sib_out[2] = as_type<uint>(exp(g1 - lse)); sib_out[3] = as_type<uint>(exp(g2 - lse));
  }
}
