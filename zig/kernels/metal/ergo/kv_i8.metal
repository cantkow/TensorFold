// Symmetric per-token-head INT8 global KV cache kernels (NoPE global layers) for Amazon-FMR/Ergo.
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct ErgoQkI8Args {
  uint rows, num_heads, num_kv_heads, head_dim;
  uint qkv_stride, use_rope, ring_size, kv_slot_stride;
  float eps, qk_scale;
};

struct ErgoAttnI8Args {
  uint rows, num_heads, num_kv_heads, ring_size;
  uint sliding_window, kv_slot_stride;
  float scale;
  uint kv_mode;
};

struct ErgoKvCompactI8Args {
  uint slot, base, kept, ring_size, kv_slot_stride, k_row_c4, v_row_c4, sc_row;
  uint k_layer_stride_c4, v_layer_stride_c4, sc_layer_stride, pad0;
  uint path[16];
};

struct ErgoDeqSlabArgs {
  uint slot, kv_base, count, num_kv_heads;
  uint kv_slot_stride, kv_mode, pad0, pad1;
};

struct ErgoSlabAttnArgs {
  uint rows, num_heads, num_kv_heads, kv_base;
  uint slab_len, save_ml, pad0;
  float scale;
};

union ErgoI8SmSP128 {
  float s[64 * 128];
  bfloat p[64 * 256];
};

struct ErgoQkI8Exl3Args {
  uint rows, num_heads, num_kv_heads, head_dim;
  uint qkv_stride, use_rope, ring_size, kv_slot_stride;
  float eps, qk_scale;
  uint sv_signs, pad0;
};

inline float ergo_i8_sv_scale(const device ushort* p, uint i, uint signs) {
  if (signs) return ((p[i >> 4] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}
inline void ergo_i8_h128(thread float (&v)[4], uint lane) {
  for (uint d = 1u; d < 32u; d <<= 1) {
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? (peer - v[j]) : (v[j] + peer);
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}

inline float4 kv_load4(const device char* buf, ulong sc_i, uint lane, half4 sc, bool is_i4) {
  const float s = float(sc[lane >> 3]);
  if (is_i4) {
    const ushort u = ((const device ushort*)(buf + sc_i * 64ul))[lane];
    return float4(float(int(u & 15u) - 8), float(int((u >> 4) & 15u) - 8),
                  float(int((u >> 8) & 15u) - 8), float(int((u >> 12) & 15u) - 8)) * s;
  }
  return float4(((const device char4*)(buf + sc_i * 128ul))[lane]) * s;
}

inline void kv_store_group32(device char* buf, device half4* sc_buf, ulong sc_idx,
                             float v0, float v1, float v2, float v3, ushort lane, bool is_i4) {
  const float m0 = simd_max(fabs(v0)), m1 = simd_max(fabs(v1)), m2 = simd_max(fabs(v2)), m3 = simd_max(fabs(v3));
  if (is_i4) {
    device uchar* dst = reinterpret_cast<device uchar*>(buf + sc_idx * 64ul);
    const uint q0 = uint(clamp(int(rint(v0 * ((m0 > 0.0f) ? (7.0f / m0) : 0.0f))), -7, 7) + 8);
    const uint q1 = uint(clamp(int(rint(v1 * ((m1 > 0.0f) ? (7.0f / m1) : 0.0f))), -7, 7) + 8);
    const uint q2 = uint(clamp(int(rint(v2 * ((m2 > 0.0f) ? (7.0f / m2) : 0.0f))), -7, 7) + 8);
    const uint q3 = uint(clamp(int(rint(v3 * ((m3 > 0.0f) ? (7.0f / m3) : 0.0f))), -7, 7) + 8);
    const uint p0 = simd_shuffle_xor(q0, 1), p1 = simd_shuffle_xor(q1, 1);
    const uint p2 = simd_shuffle_xor(q2, 1), p3 = simd_shuffle_xor(q3, 1);
    if ((lane & 1u) == 0u) {
      const uint b = uint(lane) >> 1;
      dst[b] = uchar(q0 | (p0 << 4)); dst[16u + b] = uchar(q1 | (p1 << 4));
      dst[32u + b] = uchar(q2 | (p2 << 4)); dst[48u + b] = uchar(q3 | (p3 << 4));
    }
    if (lane == 0u) sc_buf[sc_idx] = half4(float4(m0, m1, m2, m3) * (1.0f / 7.0f));
  } else {
    device char* dst = buf + sc_idx * 128ul;
    dst[lane] = char(rint(clamp(v0 * ((m0 > 0.0f) ? (127.0f / m0) : 0.0f), -127.0f, 127.0f)));
    dst[32 + lane] = char(rint(clamp(v1 * ((m1 > 0.0f) ? (127.0f / m1) : 0.0f), -127.0f, 127.0f)));
    dst[64 + lane] = char(rint(clamp(v2 * ((m2 > 0.0f) ? (127.0f / m2) : 0.0f), -127.0f, 127.0f)));
    dst[96 + lane] = char(rint(clamp(v3 * ((m3 > 0.0f) ? (127.0f / m3) : 0.0f), -127.0f, 127.0f)));
    if (lane == 0u) sc_buf[sc_idx] = half4(float4(m0, m1, m2, m3) * (1.0f / 127.0f));
  }
}

// QK RMSNorm (NoPE global) writing BF16 Q and Group-32 symmetric INT8 K/V + half4 scales (32 th/head).
kernel void ergo_qk_norm_global_i8(const device bfloat* qkv [[buffer(0)]], const device float* q_norm [[buffer(1)]],
                                   const device float* k_norm [[buffer(2)]], const device uint* positions [[buffer(3)]],
                                   const device uint* slots [[buffer(4)]], device bfloat* q_out [[buffer(5)]],
                                   device char* k_i8 [[buffer(6)]], device char* v_i8 [[buffer(7)]],
                                   device half4* k_sc [[buffer(8)]], device half4* v_sc [[buffer(9)]],
                                   constant ErgoQkI8Args& a [[buffer(10)]],
                                   uint2 gid [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint h = gid.x, row = gid.y;
  if (row >= a.rows || h >= a.num_heads + a.num_kv_heads) return;
  const uint D = a.head_dim;
  const ulong row_base = ulong(row) * a.qkv_stride;
  const bool is_q = h < a.num_heads;
  const uint kvh = is_q ? 0u : (h - a.num_heads);
  const device bfloat* src = qkv + row_base + ulong(h) * D;
  const device float* nw = is_q ? q_norm : k_norm;
  float v0 = float(src[lane]), v1 = float(src[32 + lane]), v2 = float(src[64 + lane]), v3 = float(src[96 + lane]);
  const float sq = simd_sum(fma(v0, v0, fma(v1, v1, fma(v2, v2, v3 * v3))));
  const float inv = rsqrt(sq / float(D) + a.eps);
  v0 *= inv * nw[lane];
  v1 *= inv * nw[32 + lane];
  v2 *= inv * nw[64 + lane];
  v3 *= inv * nw[96 + lane];
  if (a.qk_scale != 0.0f) {
    v0 = float(bfloat(v0)) * a.qk_scale;
    v1 = float(bfloat(v1)) * a.qk_scale;
    v2 = float(bfloat(v2)) * a.qk_scale;
    v3 = float(bfloat(v3)) * a.qk_scale;
  }
  if (is_q) {
    device bfloat* dst = q_out + (ulong(row) * a.num_heads + h) * D;
    dst[lane] = bfloat(v0);
    dst[32 + lane] = bfloat(v1);
    dst[64 + lane] = bfloat(v2);
    dst[96 + lane] = bfloat(v3);
    return;
  }
  const ulong tok_idx = ulong(slots[row]) * a.kv_slot_stride + ulong(positions[row]);
  const ulong sc_idx = tok_idx * ulong(a.num_kv_heads) + ulong(kvh);
  // a.use_rope carries kv_mode on NoPE global layers: 0=i8, 1=k8v4, 2=i4.
  const bool k_i4 = (a.use_rope == 2u), v_i4 = (a.use_rope >= 1u);
  kv_store_group32(k_i8, k_sc, sc_idx, v0, v1, v2, v3, lane, k_i4);
  const device bfloat* vsrc = qkv + row_base + ulong(a.num_heads + a.num_kv_heads + kvh) * D;
  kv_store_group32(v_i8, v_sc, sc_idx, float(vsrc[lane]), float(vsrc[32 + lane]), float(vsrc[64 + lane]), float(vsrc[96 + lane]), lane, v_i4);
}

// Fused EXL3 wqkv rotate_out + NoPE QK RMSNorm + Group-32 INT8/K8V4/INT4 global KV write (0-ULP exact).
[[kernel, max_total_threads_per_threadgroup(32)]]
void ergo_qk_norm_global_i8_exl3(const device float* wqkv_sums [[buffer(0)]], const device ushort* svh [[buffer(1)]],
                                 const device float* q_norm [[buffer(2)]], const device float* k_norm [[buffer(3)]],
                                 const device uint* positions [[buffer(4)]], const device uint* slots [[buffer(5)]],
                                 device bfloat* q_out [[buffer(6)]], device char* k_i8 [[buffer(7)]],
                                 device char* v_i8 [[buffer(8)]], device half4* k_sc [[buffer(9)]],
                                 device half4* v_sc [[buffer(10)]], constant ErgoQkI8Exl3Args& a [[buffer(11)]],
                                 uint2 gid [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint h = gid.x, row = gid.y;
  if (row >= a.rows || h >= a.num_heads + a.num_kv_heads) return;
  const uint D = a.head_dim;
  const ulong row_base = ulong(row) * a.qkv_stride;
  const bool is_q = h < a.num_heads;
  const uint kvh = is_q ? 0u : (h - a.num_heads);
  auto dec_head = [&](uint blk, thread float (&v)[4]) {
    const uint base = blk * D;
    for (uint j = 0u; j < 4u; ++j) v[j] = wqkv_sums[row_base + base + lane + 32u * j];
    ergo_i8_h128(v, lane);
    for (uint j = 0u; j < 4u; ++j) {
      const uint n = base + lane + 32u * j;
      v[j] = float(bfloat((v[j] * 0.08838834764831845f) * ergo_i8_sv_scale(svh, n, a.sv_signs)));
    }
  };
  float v[4];
  dec_head(h, v);
  const device float* nw = is_q ? q_norm : k_norm;
  const float sq = simd_sum(fma(v[0], v[0], fma(v[1], v[1], fma(v[2], v[2], v[3] * v[3]))));
  const float inv = rsqrt(sq / float(D) + a.eps);
  v[0] *= inv * nw[lane]; v[1] *= inv * nw[32 + lane]; v[2] *= inv * nw[64 + lane]; v[3] *= inv * nw[96 + lane];
  if (a.qk_scale != 0.0f) {
    for (uint j = 0u; j < 4u; ++j) v[j] = float(bfloat(v[j])) * a.qk_scale;
  }
  if (is_q) {
    device bfloat* dst = q_out + (ulong(row) * a.num_heads + h) * D;
    dst[lane] = bfloat(v[0]); dst[32 + lane] = bfloat(v[1]); dst[64 + lane] = bfloat(v[2]); dst[96 + lane] = bfloat(v[3]);
    return;
  }
  const ulong tok_idx = ulong(slots[row]) * a.kv_slot_stride + ulong(positions[row]);
  const ulong sc_idx = tok_idx * ulong(a.num_kv_heads) + ulong(kvh);
  const bool k_i4 = (a.use_rope == 2u), v_i4 = (a.use_rope >= 1u);
  kv_store_group32(k_i8, k_sc, sc_idx, v[0], v[1], v[2], v[3], lane, k_i4);
  float vv[4];
  dec_head(a.num_heads + a.num_kv_heads + kvh, vv);
  kv_store_group32(v_i8, v_sc, sc_idx, vv[0], vv[1], vv[2], vv[3], lane, v_i4);
}

// GQA-8 FlashDecoding split-K over Group-32 INT8/K8V4/INT4 global KV (TG-shared K/V + exp2, SPLITS=64).
[[kernel, max_total_threads_per_threadgroup(256)]]
void ergo_flash_attn_split_i8(const device bfloat* q_in [[buffer(0)]], const device char* k_i8 [[buffer(1)]],
                              const device char* v_i8 [[buffer(2)]], const device uint* seq_lens [[buffer(3)]],
                              const device uint* slots [[buffer(4)]], device float* partials [[buffer(5)]],
                              constant ErgoAttnI8Args& a [[buffer(6)]], const device uint4* tree_info [[buffer(7)]],
                              const device half4* k_sc [[buffer(8)]], const device half4* v_sc [[buffer(9)]],
                              uint3 gid [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u, SPLITS = 64u, STRIDE = 132u, BLK = 64u;
  constexpr float LOG2E = 1.4426950408889634f, LN2 = 0.6931471805599453f;
  const uint kvh = gid.x, r0 = gid.y * 8u, sp = gid.z, gqa = a.num_heads / a.num_kv_heads;
  if (kvh >= a.num_kv_heads || r0 >= a.rows || sp >= SPLITS || uint(sg) >= gqa) return;
  const uint head = kvh * gqa + uint(sg), nr = min(8u, a.rows - r0);
  const ulong n_kvh = ulong(a.num_kv_heads);
  const float scale_l2 = a.scale * LOG2E;
  float4 qv[8], av[8];
  float mv[8], lv[8];
  uint p_end[8], slot_id[8];
  uint4 ti[8];
  bool same_slot = true;
  uint max_pend = 0u;
  for (uint j = 0u; j < 8u; ++j) {
    mv[j] = -INFINITY; lv[j] = 0.0f; av[j] = float4(0.0f);
    if (j < nr) {
      const uint row = r0 + j;
      qv[j] = float4(((const device bfloat4*)(q_in + (ulong(row) * a.num_heads + head) * D))[lane]) * scale_l2;
      slot_id[j] = slots[row];
      if (j > 0u && slot_id[j] != slot_id[0]) same_slot = false;
      ti[j] = tree_info[row];
      p_end[j] = (ti[j].z != 0u) ? ti[j].y : seq_lens[row];
      max_pend = max(max_pend, p_end[j]);
    } else {
      qv[j] = float4(0.0f); slot_id[j] = slot_id[0]; ti[j] = uint4(0u); p_end[j] = 0u;
    }
  }
  auto upd = [&](uint j, float4 kv, float4 vv) {
    const float s = simd_sum(fma(qv[j].x, kv.x, fma(qv[j].y, kv.y, fma(qv[j].z, kv.z, qv[j].w * kv.w))));
    const float nm = max(mv[j], s);
    const float al = (mv[j] == -INFINITY) ? 0.0f : exp2(mv[j] - nm);
    const float pr = exp2(s - nm);
    lv[j] = fma(lv[j], al, pr);
    mv[j] = nm;
    av[j] = fma(av[j], float4(al), float4(pr) * vv);
  };
  const bool k_i4 = (a.kv_mode == 2u), v_i4 = (a.kv_mode >= 1u);
  threadgroup float4 tk[8][32], tv[8][32];
  if (same_slot && gqa == 8u) {
    const ulong slot_base = ulong(slot_id[0]) * a.kv_slot_stride;
    for (uint t0 = sp * BLK; t0 < max_pend; t0 += SPLITS * BLK) {
      const uint t_lim = min(t0 + BLK, max_pend);
      for (uint tb = t0; tb < t_lim; tb += 8u) {
        const uint t = tb + uint(sg);
        if (t < t_lim) {
          const ulong sc_i = (slot_base + t) * n_kvh + ulong(kvh);
          tk[sg][lane] = kv_load4(k_i8, sc_i, lane, k_sc[sc_i], k_i4);
          tv[sg][lane] = kv_load4(v_i8, sc_i, lane, v_sc[sc_i], v_i4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint n_in = min(8u, t_lim - tb);
        for (uint dt = 0u; dt < n_in; ++dt) {
          const float4 kv = tk[dt][lane], vv = tv[dt][lane];
          const uint tt = tb + dt;
          if (tt < p_end[0]) upd(0u, kv, vv);
          if (nr > 1u && tt < p_end[1]) upd(1u, kv, vv);
          if (nr > 2u && tt < p_end[2]) upd(2u, kv, vv);
          if (nr > 3u && tt < p_end[3]) upd(3u, kv, vv);
          if (nr > 4u && tt < p_end[4]) upd(4u, kv, vv);
          if (nr > 5u && tt < p_end[5]) upd(5u, kv, vv);
          if (nr > 6u && tt < p_end[6]) upd(6u, kv, vv);
          if (nr > 7u && tt < p_end[7]) upd(7u, kv, vv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    for (uint j = 0u; j < nr; ++j) {
      for (uint m = ti[j].z, lp = ti[j].y; m != 0u; m &= m - 1u, ++lp) {
        if (((lp >> 6u) & (SPLITS - 1u)) == sp) {
          const ulong sc_i = (slot_base + ti[j].y + ctz(m)) * n_kvh + ulong(kvh);
          upd(j, kv_load4(k_i8, sc_i, lane, k_sc[sc_i], k_i4), kv_load4(v_i8, sc_i, lane, v_sc[sc_i], v_i4));
        }
      }
    }
  } else {
    for (uint j = 0u; j < nr; ++j) {
      const ulong slot_base = ulong(slot_id[j]) * a.kv_slot_stride;
      for (uint t0 = sp * BLK; t0 < p_end[j]; t0 += SPLITS * BLK) {
        const uint t_lim = min(t0 + BLK, p_end[j]);
        for (uint t = t0; t < t_lim; ++t) {
          const ulong sc_i = (slot_base + t) * n_kvh + ulong(kvh);
          upd(j, kv_load4(k_i8, sc_i, lane, k_sc[sc_i], k_i4), kv_load4(v_i8, sc_i, lane, v_sc[sc_i], v_i4));
        }
      }
      for (uint m = ti[j].z, lp = ti[j].y; m != 0u; m &= m - 1u, ++lp) {
        if (((lp >> 6u) & (SPLITS - 1u)) == sp) {
          const ulong sc_i = (slot_base + ti[j].y + ctz(m)) * n_kvh + ulong(kvh);
          upd(j, kv_load4(k_i8, sc_i, lane, k_sc[sc_i], k_i4), kv_load4(v_i8, sc_i, lane, v_sc[sc_i], v_i4));
        }
      }
    }
  }
  for (uint j = 0u; j < nr; ++j) {
    device float* dst = partials + (ulong((r0 + j) * a.num_heads + head) * SPLITS + sp) * STRIDE;
    if (lane == 0u) { dst[0] = (mv[j] == -INFINITY) ? -INFINITY : (mv[j] * LN2); dst[1] = lv[j]; }
    ((device float4*)(dst + 4u))[lane] = av[j];
  }
}

// Fallback causal Flash Attention over Group-32 INT8 global KV (4 simdgroups per (head, row)).
kernel void ergo_flash_attn_i8(const device bfloat* q_in [[buffer(0)]], const device char* k_i8 [[buffer(1)]],
                               const device char* v_i8 [[buffer(2)]], const device uint* seq_lens [[buffer(3)]],
                               const device uint* slots [[buffer(4)]], device bfloat* out [[buffer(5)]],
                               constant ErgoAttnI8Args& a [[buffer(6)]], const device uint4* tree_info [[buffer(7)]],
                               const device half4* k_sc [[buffer(8)]], const device half4* v_sc [[buffer(9)]],
                               uint2 gid [[threadgroup_position_in_grid]],
                               ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u;
  const uint head = gid.x, row = gid.y;
  if (head >= a.num_heads || row >= a.rows) return;
  const uint kvh = head / (a.num_heads / a.num_kv_heads);
  const float4 qv = float4(((const device bfloat4*)(q_in + (ulong(row) * a.num_heads + head) * D))[lane]) * a.scale;
  const ulong slot_base = ulong(slots[row]) * a.kv_slot_stride, n_kvh = ulong(a.num_kv_heads);
  const uint4 ti = tree_info[row];
  const uint p_end = (ti.z != 0u) ? ti.y : seq_lens[row];
  float m_val = -INFINITY, l_val = 0.0f;
  float4 av = float4(0.0f);
  const bool k_i4 = (a.kv_mode == 2u), v_i4 = (a.kv_mode >= 1u);
  auto step = [&](uint phys_t) {
    const ulong sc_i = (slot_base + phys_t) * n_kvh + ulong(kvh);
    const float4 kv = kv_load4(k_i8, sc_i, lane, k_sc[sc_i], k_i4);
    const float s = simd_sum(fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, qv.w * kv.w))));
    const float nm = max(m_val, s);
    const float al = (m_val == -INFINITY) ? 0.0f : exp(m_val - nm);
    const float pr = exp(s - nm);
    l_val = fma(l_val, al, pr);
    m_val = nm;
    const float4 vv = kv_load4(v_i8, sc_i, lane, v_sc[sc_i], v_i4);
    av = fma(av, float4(al), float4(pr) * vv);
  };
  for (uint t = uint(sg); t < p_end; t += 4u) step(t);
  for (uint m = ti.z, lp = ti.y; m != 0u; m &= m - 1u, ++lp)
    if ((lp & 3u) == uint(sg)) step(ti.y + ctz(m));
  threadgroup float tg_m[4], tg_l[4];
  threadgroup float4 tg_a[4][32];
  if (lane == 0u) { tg_m[sg] = m_val; tg_l[sg] = l_val; }
  tg_a[sg][lane] = av;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  const float gm = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
  float gl = 0.0f;
  float4 ov = float4(0.0f);
  for (uint s = 0u; s < 4u; ++s) {
    const float w = (tg_l[s] > 0.0f) ? exp(tg_m[s] - gm) : 0.0f;
    gl += tg_l[s] * w;
    ov = fma(tg_a[s][lane], float4(w), ov);
  }
  const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  ((device bfloat4*)(out + (ulong(row) * a.num_heads + head) * D))[lane] = bfloat4(ov * inv_l);
}

// Compact accepted speculative tree positions in Group-32 INT8 global KV + half4 scales (1 TG per global layer).
kernel void ergo_kv_compact_i8(device char4* k_i8 [[buffer(0)]], device char4* v_i8 [[buffer(1)]],
                               device half4* k_sc [[buffer(2)]], device half4* v_sc [[buffer(3)]],
                               constant ErgoKvCompactI8Args& a [[buffer(4)]],
                               uint layer [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
  const ulong kbase = ulong(layer) * ulong(a.k_layer_stride_c4) + ulong(a.slot) * ulong(a.kv_slot_stride) * ulong(a.k_row_c4);
  const ulong vbase = ulong(layer) * ulong(a.v_layer_stride_c4) + ulong(a.slot) * ulong(a.kv_slot_stride) * ulong(a.v_row_c4);
  const ulong sbase = ulong(layer) * ulong(a.sc_layer_stride) + ulong(a.slot) * ulong(a.kv_slot_stride) * ulong(a.sc_row);
  for (uint k = 1u; k < a.kept; ++k) {
    const uint src_r = a.path[k];
    if (src_r == k) continue;
    const uint sp = a.base + src_r, dp = a.base + k;
    for (uint i = tid; i < a.k_row_c4; i += 256u) k_i8[kbase + ulong(dp) * a.k_row_c4 + i] = k_i8[kbase + ulong(sp) * a.k_row_c4 + i];
    for (uint i = tid; i < a.v_row_c4; i += 256u) v_i8[vbase + ulong(dp) * a.v_row_c4 + i] = v_i8[vbase + ulong(sp) * a.v_row_c4 + i];
    if (tid < a.sc_row) {
      k_sc[sbase + ulong(dp) * a.sc_row + tid] = k_sc[sbase + ulong(sp) * a.sc_row + tid];
      v_sc[sbase + ulong(dp) * a.sc_row + tid] = v_sc[sbase + ulong(sp) * a.sc_row + tid];
    }
    threadgroup_barrier(mem_flags::mem_device);
  }
}

// Dequantize [kv_base .. kv_base+count) of one slot's quantized global KV into an SLC-resident BF16 slab (8 tokens/TG).
[[kernel, max_total_threads_per_threadgroup(256)]]
void ergo_kv_deq_slab_i8(const device char* k_i8 [[buffer(0)]], const device char* v_i8 [[buffer(1)]],
                         const device half4* k_sc [[buffer(2)]], const device half4* v_sc [[buffer(3)]],
                         device bfloat* k_slab [[buffer(4)]], device bfloat* v_slab [[buffer(5)]],
                         constant ErgoDeqSlabArgs& a [[buffer(6)]], uint2 gid [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint kvh = gid.x, t = gid.y * 8u + uint(sg);
  if (kvh >= a.num_kv_heads || t >= a.count) return;
  const ulong sc_i = (ulong(a.slot) * a.kv_slot_stride + ulong(a.kv_base + t)) * ulong(a.num_kv_heads) + ulong(kvh);
  const bool k_i4 = (a.kv_mode == 2u), v_i4 = (a.kv_mode >= 1u);
  const ulong dst_i = (ulong(kvh) * ulong(a.count) + ulong(t)) * 32ul + ulong(lane);
  ((device bfloat4*)k_slab)[dst_i] = bfloat4(kv_load4(k_i8, sc_i, lane, k_sc[sc_i], k_i4));
  ((device bfloat4*)v_slab)[dst_i] = bfloat4(kv_load4(v_i8, sc_i, lane, v_sc[sc_i], v_i4));
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Metal 4 NAX BQ=64 x BKV=128 FlashAttention-2 prefill over an SLC-resident BF16 KV slab (32 KiB TG, 8 SGs).
[[kernel, max_total_threads_per_threadgroup(256)]]
void ergo_flash_attn_prefill_slab_m4(const device bfloat* q_in [[buffer(0)]], const device bfloat* k_slab [[buffer(1)]],
                                     const device bfloat* v_slab [[buffer(2)]], const device uint* seq_lens [[buffer(3)]],
                                     device bfloat* out [[buffer(4)]], device float2* ml_buf [[buffer(5)]],
                                     constant ErgoSlabAttnArgs& a [[buffer(6)]], uint2 gid [[threadgroup_position_in_grid]],
                                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  constexpr uint BQ = 64u, BKV = 128u, HD = 128u;
  const uint q0 = gid.x * BQ, head = gid.y;
  if (head >= a.num_heads || q0 >= a.rows) return;
  const uint m_rem = min(BQ, a.rows - q0);
  const uint kv_head = head / (a.num_heads / a.num_kv_heads);
  const ulong q_stride = ulong(a.num_heads) * HD, head_base = ulong(kv_head) * ulong(a.slab_len) * HD;

  uint seq_r[8];
  float m_r[8], l_r[8];
  uint max_kv = 0u, min_kv_seq = 0xFFFFFFFFu;
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 8u; ++j) {
    const uint r = uint(sg) + j * 8u;
    const uint sq = (r < m_rem) ? seq_lens[q0 + r] : 0u;
    seq_r[j] = sq;
    m_r[j] = -INFINITY;
    l_r[j] = 0.0f;
  }
  for (uint r = 0u; r < m_rem; ++r) {
    const uint sq = seq_lens[q0 + r];
    max_kv = max(max_kv, sq);
    min_kv_seq = min(min_kv_seq, sq);
  }
  if (a.kv_base >= max_kv) return;
  const uint local_end = min(a.slab_len, max_kv - a.kv_base);

  threadgroup ErgoI8SmSP128 sm;
  const device bfloat* q_base = q_in + ulong(q0) * q_stride + ulong(head) * HD;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ((device bfloat*)q_base, dextents<int32_t, 2>(int(q_stride), int(m_rem)));
  tensor<threadgroup float, extents<int32_t, 128, 64>, tensor_inline> tS(sm.s, extents<int32_t, 128, 64>());
  tensor<threadgroup bfloat, extents<int32_t, 256, 64>, tensor_inline> tP(sm.p, extents<int32_t, 256, 64>());
  tensor<device bfloat, extents<int32_t, 128, 128>, tensor_inline> tKV_d((device bfloat*)k_slab, extents<int32_t, 128, 128>());
  constexpr auto descQK = matmul2d_descriptor(64, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto descPV = matmul2d_descriptor(64, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descQK, execution_simdgroups<8>> opQK;
  matmul2d<descPV, execution_simdgroups<8>> opPV;
  auto oT = opPV.template get_destination_cooperative_tensor<decltype(tP.slice<128, 64>(0, 0)), decltype(tKV_d), float>();
  constexpr ushort C_OUT = (BQ * HD) / 256u;
  short orow[C_OUT], ocol[C_OUT];
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < C_OUT; ++i) {
    auto idx = oT.get_multidimensional_index(i);
    ocol[i] = short(idx[0]); orow[i] = short(idx[1]); oT[i] = 0.0f;
  }
  auto sQ = tQ.slice(0, 0);
  const float scale_log2e = a.scale * 1.4426950408889634f;

  for (uint kv0 = 0u; kv0 < local_end; kv0 += BKV) {
    const uint k_rem = min(BKV, local_end - kv0);
    const device bfloat* k_ptr = k_slab + head_base + ulong(kv0) * HD;
    const device bfloat* v_ptr = v_slab + head_base + ulong(kv0) * HD;
    if (k_rem == BKV && m_rem == BQ) {
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQf((device bfloat*)q_base, dextents<int32_t, 2>(int(q_stride), BQ));
      tensor<device bfloat, extents<int32_t, 128, 128>, tensor_inline> tKf((device bfloat*)k_ptr, extents<int32_t, 128, 128>());
      auto sQf = tQf.slice<128, 64>(0, 0);
      opQK.run(sQf, tKf, tS);
    } else {
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK((device bfloat*)k_ptr, dextents<int32_t, 2>(int(HD), int(k_rem)));
      auto sK = tK.slice(0, 0);
      opQK.run(sQ, sK, tS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool sg_rescale = false;
    const bool interior = (k_rem == BKV && m_rem == BQ && (a.kv_base + kv0 + BKV) <= min_kv_seq);
    if (interior) {
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 8u; ++j) {
        const uint r = uint(sg) + j * 8u, c0 = uint(lane);
        const float s0 = sm.s[r * BKV + c0] * scale_log2e, s1 = sm.s[r * BKV + c0 + 32u] * scale_log2e;
        const float s2 = sm.s[r * BKV + c0 + 64u] * scale_log2e, s3 = sm.s[r * BKV + c0 + 96u] * scale_log2e;
        const float rm = simd_max(max(max(s0, s1), max(s2, s3)));
        const float old_m = m_r[j];
        float nm = old_m, al = 1.0f;
        if (old_m == -INFINITY) { nm = rm; al = 0.0f; }
        else if (rm > old_m + 16.0f) { nm = rm; al = exp2(old_m - nm); sg_rescale = true; }
        const float p0 = exp2(s0 - nm), p1 = exp2(s1 - nm), p2 = exp2(s2 - nm), p3 = exp2(s3 - nm);
        m_r[j] = nm;
        l_r[j] = fma(l_r[j], al, simd_sum((p0 + p1) + (p2 + p3)));
        sm.p[r * 256u + c0] = bfloat(p0); sm.p[r * 256u + c0 + 32u] = bfloat(p1);
        sm.p[r * 256u + c0 + 64u] = bfloat(p2); sm.p[r * 256u + c0 + 96u] = bfloat(p3);
        if (lane == 0u) sm.s[r * BKV + 64u] = al;
      }
    } else {
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 8u; ++j) {
        const uint r = uint(sg) + j * 8u;
        if (r < m_rem) {
          const uint c0 = uint(lane), c1 = c0 + 32u, c2 = c0 + 64u, c3 = c0 + 96u;
          const float r0 = sm.s[r * BKV + c0], r1 = sm.s[r * BKV + c1], r2 = sm.s[r * BKV + c2], r3 = sm.s[r * BKV + c3];
          const uint kp0 = a.kv_base + kv0 + c0, kp1 = kp0 + 32u, kp2 = kp0 + 64u, kp3 = kp0 + 96u;
          const bool v0 = (c0 < k_rem) && (kp0 < seq_r[j]), v1 = (c1 < k_rem) && (kp1 < seq_r[j]);
          const bool v2 = (c2 < k_rem) && (kp2 < seq_r[j]), v3 = (c3 < k_rem) && (kp3 < seq_r[j]);
          const float s0 = v0 ? (r0 * scale_log2e) : -INFINITY, s1 = v1 ? (r1 * scale_log2e) : -INFINITY;
          const float s2 = v2 ? (r2 * scale_log2e) : -INFINITY, s3 = v3 ? (r3 * scale_log2e) : -INFINITY;
          const float rm = simd_max(max(max(s0, s1), max(s2, s3)));
          const float old_m = m_r[j];
          float nm = old_m, al = 1.0f;
          if (rm > -INFINITY) {
            if (old_m == -INFINITY) { nm = rm; al = 0.0f; }
            else if (rm > old_m + 16.0f) { nm = rm; al = exp2(old_m - nm); sg_rescale = true; }
          }
          const float p0 = v0 ? exp2(s0 - nm) : 0.0f, p1 = v1 ? exp2(s1 - nm) : 0.0f;
          const float p2 = v2 ? exp2(s2 - nm) : 0.0f, p3 = v3 ? exp2(s3 - nm) : 0.0f;
          m_r[j] = nm;
          l_r[j] = fma(l_r[j], al, simd_sum((p0 + p1) + (p2 + p3)));
          sm.p[r * 256u + c0] = bfloat(p0); sm.p[r * 256u + c1] = bfloat(p1);
          sm.p[r * 256u + c2] = bfloat(p2); sm.p[r * 256u + c3] = bfloat(p3);
          if (lane == 0u) sm.s[r * BKV + 64u] = al;
        } else {
          const uint c0 = uint(lane);
          sm.p[r * 256u + c0] = bfloat(0.0f); sm.p[r * 256u + c0 + 32u] = bfloat(0.0f);
          sm.p[r * 256u + c0 + 64u] = bfloat(0.0f); sm.p[r * 256u + c0 + 96u] = bfloat(0.0f);
          if (lane == 0u) sm.s[r * BKV + 64u] = 1.0f;
        }
      }
    }
    if (lane == 0u) sm.s[uint(sg) * BKV + 65u] = sg_rescale ? 1.0f : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((sm.s[65u] + sm.s[193u] + sm.s[321u] + sm.s[449u] + sm.s[577u] + sm.s[705u] + sm.s[833u] + sm.s[961u]) > 0.0f) {
      #pragma clang loop unroll(full)
      for (ushort i = 0; i < C_OUT; ++i) oT[i] *= sm.s[uint(orow[i]) * BKV + 64u];
    }
    auto sP = tP.slice<128, 64>(0, 0);
    if (k_rem == BKV) {
      tensor<device bfloat, extents<int32_t, 128, 128>, tensor_inline> tVf((device bfloat*)v_ptr, extents<int32_t, 128, 128>());
      opPV.run(sP, tVf, oT);
    } else {
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV((device bfloat*)v_ptr, dextents<int32_t, 2>(int(HD), int(k_rem)));
      auto sV = tV.slice(0, 0);
      opPV.run(sP, sV, oT);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (lane == 0u) {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
      const uint r = uint(sg) + j * 8u;
      if (r >= m_rem) continue;
      const ulong rh = ulong(q0 + r) * a.num_heads + head;
      if (a.kv_base == 0u) {
        const float gl = l_r[j];
        sm.s[r * BKV + 64u] = 0.0f;
        sm.s[r * BKV + 66u] = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        if (a.save_ml != 0u) ml_buf[rh] = float2(m_r[j], gl);
      } else if (l_r[j] > 0.0f) {
        const float2 prev = ml_buf[rh];
        const float gm = max(prev.x, m_r[j]);
        const float wp = (prev.y > 0.0f) ? (exp2(prev.x - gm) * prev.y) : 0.0f;
        const float wc = exp2(m_r[j] - gm);
        const float gl = wp + wc * l_r[j];
        const float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        sm.s[r * BKV + 64u] = wp * inv;
        sm.s[r * BKV + 66u] = wc * inv;
        if (a.save_ml != 0u) ml_buf[rh] = float2(gm, gl);
      } else {
        sm.s[r * BKV + 64u] = 1.0f;
        sm.s[r * BKV + 66u] = 0.0f;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < C_OUT; ++i) {
    const uint qr = uint(orow[i]);
    if (qr < m_rem) {
      const float wp_i = sm.s[qr * BKV + 64u], wc_i = sm.s[qr * BKV + 66u];
      const ulong oidx = (ulong(q0 + qr) * a.num_heads + head) * HD + uint(ocol[i]);
      if (a.kv_base == 0u) out[oidx] = bfloat(oT[i] * wc_i);
      else if (wc_i > 0.0f) out[oidx] = bfloat(fma(float(out[oidx]), wp_i, oT[i] * wc_i));
    }
  }
}
#endif
