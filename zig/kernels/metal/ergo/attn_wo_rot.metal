// Fused Ergo decode attention + EXL3 wo rotate_in kernels after attn_prefill.metal.

inline float ergo_attn_wo_scale(const device ushort* p, uint i, uint signs) {
  if (signs != 0u) return ((p[i >> 4] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}
inline void ergo_attn_wo_rot_store(float4 ov, float inv_l, const device ushort* su, uint base, uint su_signs,
                                   ushort lane, device half* dst_head) {
  const bfloat4 bf = bfloat4(ov * inv_l);
  const uint idx0 = base + uint(lane) * 4u;
  float v0 = float(bf.x) * ergo_attn_wo_scale(su, idx0, su_signs);
  float v1 = float(bf.y) * ergo_attn_wo_scale(su, idx0 + 1u, su_signs);
  float v2 = float(bf.z) * ergo_attn_wo_scale(su, idx0 + 2u, su_signs);
  float v3 = float(bf.w) * ergo_attn_wo_scale(su, idx0 + 3u, su_signs);
  const float a = v0 + v1, b = v0 - v1, c = v2 + v3, d = v2 - v3;
  v0 = a + c; v1 = b + d; v2 = a - c; v3 = b - d;
  for (ushort o = 1u; o < 32u; o <<= 1) {
    const float p0 = simd_shuffle_xor(v0, o), p1 = simd_shuffle_xor(v1, o);
    const float p2 = simd_shuffle_xor(v2, o), p3 = simd_shuffle_xor(v3, o);
    const bool neg = (lane & o) != 0u;
    v0 = neg ? (p0 - v0) : (v0 + p0); v1 = neg ? (p1 - v1) : (v1 + p1);
    v2 = neg ? (p2 - v2) : (v2 + p2); v3 = neg ? (p3 - v3) : (v3 + p3);
  }
  constexpr float inv_s = 0.08838834764831845f;
  ((device half4*)dst_head)[lane] = half4(half(v0 * inv_s), half(v1 * inv_s), half(v2 * inv_s), half(v3 * inv_s));
}

// Fused decode FlashGQA + EXL3 wo rotate_in (eliminates attn_out_bf16 round-trip and barrier on local layers).
[[kernel, max_total_threads_per_threadgroup(128)]]
void ergo_flash_attn_wo_rot(const device bfloat* q_in [[buffer(0)]], const device bfloat* k_cache [[buffer(1)]],
                            const device bfloat* v_cache [[buffer(2)]], const device uint* seq_lens [[buffer(3)]],
                            const device uint* slots [[buffer(4)]], device half* rot_out [[buffer(5)]],
                            constant ErgoPrefillAttnArgs& a [[buffer(6)]], const device uint4* tree_info [[buffer(7)]],
                            const device ushort* wo_su [[buffer(8)]], constant uint& su_signs [[buffer(9)]],
                            uint2 gid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u;
  const uint head = gid.x, row = gid.y;
  if (head >= a.num_heads || row >= a.rows) return;
  const uint kv_head = head / (a.num_heads / a.num_kv_heads);
  const float4 qv = float4(((const device bfloat4*)(q_in + (ulong(row) * a.num_heads + head) * D))[lane]) * a.scale;
  const uint slot = slots[row], total_seq = seq_lens[row];
  const uint4 ti = tree_info[row];
  const uint log_seq = (ti.z != 0u) ? ti.x : total_seq;
  const uint sw_start = (a.sliding_window != 0u && log_seq > a.sliding_window) ? (log_seq - a.sliding_window) : 0u;
  const ulong slot_base = ulong(slot) * a.kv_slot_stride, kv_stride = ulong(a.num_kv_heads) * D, kh_off = ulong(kv_head) * D;
  float m_val = -INFINITY, l_val = 0.0f;
  float4 av = float4(0.0f);
  auto step_pos = [&](uint pos) {
    const ulong kv_i = (slot_base + pos) * kv_stride + kh_off;
    const float s = simd_sum(ergo_m4_fma4(qv, float4(((const device bfloat4*)(k_cache + kv_i))[lane]), 0.0f));
    const float nm = max(m_val, s), al = (m_val == -INFINITY) ? 0.0f : exp(m_val - nm), pr = exp(s - nm);
    l_val = fma(l_val, al, pr); m_val = nm;
    av = fma(av, float4(al), float4(pr) * float4(((const device bfloat4*)(v_cache + kv_i))[lane]));
  };
  const uint p_end = (ti.z != 0u) ? ti.y : total_seq;
  uint t = uint(sg);
  if (t < sw_start) t += ((sw_start - t + 3u) & ~3u);
  uint pos = (a.ring_size != 0u && t < p_end) ? (t % a.ring_size) : t;
  for (; t < p_end; t += 4u) {
    step_pos(pos);
    pos += 4u;
    if (a.ring_size != 0u && pos >= a.ring_size) pos -= a.ring_size;
  }
  for (uint m = ti.z, lp = ti.y; m != 0u; m &= m - 1u, ++lp)
    if (lp >= sw_start && (lp & 3u) == uint(sg)) {
      const uint phys_t = ti.y + ctz(m);
      step_pos((a.ring_size != 0u) ? (phys_t % a.ring_size) : phys_t);
    }
  threadgroup float tg_m[4], tg_l[4];
  threadgroup float4 tg_a[4][32];
  if (lane == 0u) { tg_m[sg] = m_val; tg_l[sg] = l_val; }
  tg_a[sg][lane] = av;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  const float gm = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
  float gl = 0.0f; float4 ov = float4(0.0f);
  for (uint s = 0u; s < 4u; ++s) {
    const float w = (tg_l[s] > 0.0f) ? exp(tg_m[s] - gm) : 0.0f;
    gl += tg_l[s] * w; ov = fma(tg_a[s][lane], float4(w), ov);
  }
  const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  ergo_attn_wo_rot_store(ov, inv_l, wo_su, head * D, su_signs, lane, rot_out + (ulong(row) * a.num_heads + head) * D);
}

// Fused FlashDecoding split-K reduce + EXL3 wo rotate_in (eliminates attn_out_bf16 round-trip on global layers).
[[kernel, max_total_threads_per_threadgroup(32)]]
void ergo_flash_attn_reduce_wo_rot(const device float* partials [[buffer(0)]], device half* rot_out [[buffer(1)]],
                                   constant ErgoPrefillAttnArgs& a [[buffer(2)]], const device ushort* wo_su [[buffer(3)]],
                                   constant uint& su_signs [[buffer(4)]], uint2 gid [[threadgroup_position_in_grid]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u, SPLITS = 64u, STRIDE = 132u;
  const uint head = gid.x, row = gid.y;
  if (head >= a.num_heads || row >= a.rows) return;
  const device float* base = partials + ulong(row * a.num_heads + head) * SPLITS * STRIDE;
  float gm = -INFINITY;
  for (uint sp = 0u; sp < SPLITS; ++sp) gm = max(gm, base[sp * STRIDE]);
  float gl = 0.0f; float4 ov = float4(0.0f);
  for (uint sp = 0u; sp < SPLITS; ++sp) {
    const device float* p = base + sp * STRIDE;
    const float ls = p[1];
    if (ls > 0.0f) { const float w = exp(p[0] - gm); gl += ls * w; ov = fma(((const device float4*)(p + 4u))[lane], float4(w), ov); }
  }
  const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  ergo_attn_wo_rot_store(ov, inv_l, wo_su, head * D, su_signs, lane, rot_out + (ulong(row) * a.num_heads + head) * D);
}
