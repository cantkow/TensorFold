// Ergo bf16 cast, argmax, pair pick, and fused EXL3 wqkv rotate_out kernels after core.metal.

kernel void ergo_f32_to_bf16(const device float* src [[buffer(0)]], device bfloat* dst [[buffer(1)]],
                             constant uint& count [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
  if (tid < count) dst[tid] = bfloat(src[tid]);
}

// Single-Mac greedy argmax over logits[rows, vocab] fp32 -> picks[rows] u32.
kernel void ergo_argmax_single(const device float* logits [[buffer(0)]], constant uint2& rv [[buffer(1)]],
                               device uint* picks [[buffer(2)]], uint r [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
  if (r >= rv.x) return;
  const device float* row = logits + ulong(r) * rv.y;
  float best = -INFINITY; uint best_i = 0u;
  const uint v4 = rv.y >> 2;
  const device float4* row4 = reinterpret_cast<const device float4*>(row);
  for (uint i = tid; i < v4; i += 1024u) {
    const float4 v = row4[i]; const uint b = i << 2;
    if (v.x > best) { best = v.x; best_i = b; } if (v.y > best) { best = v.y; best_i = b + 1u; }
    if (v.z > best) { best = v.z; best_i = b + 2u; } if (v.w > best) { best = v.w; best_i = b + 3u; }
  }
  for (uint i = (v4 << 2) + tid; i < rv.y; i += 1024u) { float v = row[i]; if (v > best) { best = v; best_i = i; } }
  for (ushort o = 16; o > 0; o >>= 1) {
    float ob = simd_shuffle_xor(best, o); uint oi = simd_shuffle_xor(best_i, o);
    if (ob > best || (ob == best && oi < best_i)) { best = ob; best_i = oi; }
  }
  threadgroup float vb[32]; threadgroup uint vi[32];
  if (lane == 0) { vb[sg] = best; vi[sg] = best_i; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  best = vb[lane]; best_i = vi[lane];
  for (ushort o = 16; o > 0; o >>= 1) {
    float ob = simd_shuffle_xor(best, o); uint oi = simd_shuffle_xor(best_i, o);
    if (ob > best || (ob == best && oi < best_i)) { best = ob; best_i = oi; }
  }
  if (lane == 0) picks[r] = best_i;
}

// Local-shard argmax for 2-Mac vocab TP=2: writes (float_bits, global_id) into pair.part().
kernel void ergo_pair_argmax(const device float* logits [[buffer(0)]], constant uint4& dims [[buffer(1)]],
                             device uint* out [[buffer(2)]], uint r [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
  const device float* row = logits + ulong(r) * dims.x;
  float best = -INFINITY; uint at = 0xFFFFFFFFu;
  for (uint i = tid; i < dims.z; i += 1024u) { float v = row[i]; if (v > best) { best = v; at = dims.y + i; } }
  for (ushort o = 16; o > 0; o >>= 1) {
    float ob = simd_shuffle_xor(best, o); uint oa = simd_shuffle_xor(at, o);
    if (ob > best || (ob == best && oa < at)) { best = ob; at = oa; }
  }
  threadgroup float vb[32]; threadgroup uint va[32];
  if (lane == 0) { vb[sg] = best; va[sg] = at; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  best = vb[lane]; at = va[lane];
  for (ushort o = 16; o > 0; o >>= 1) {
    float ob = simd_shuffle_xor(best, o); uint oa = simd_shuffle_xor(at, o);
    if (ob > best || (ob == best && oa < at)) { best = ob; at = oa; }
  }
  if (lane == 0) { out[2 * r] = as_type<uint>(best); out[2 * r + 1] = at; }
}

// Merge local and peer shard argmax pairs after async SharedEvent wait (atomic peer read); lower global id wins ties.
kernel void ergo_pair_pick(const device uint* mine [[buffer(0)]], device atomic_uint* peer [[buffer(1)]],
                           constant uint& rows [[buffer(2)]], device uint* picks [[buffer(3)]],
                           uint tid [[thread_position_in_grid]]) {
  if (tid >= rows) return;
  float vm = as_type<float>(mine[2u * tid]);
  uint am = mine[2u * tid + 1u];
  float vp = as_type<float>(atomic_load_explicit(&peer[2u * tid], memory_order_relaxed));
  uint ap = atomic_load_explicit(&peer[2u * tid + 1u], memory_order_relaxed);
  picks[tid] = (vp > vm || (vp == vm && ap < am)) ? ap : am;
}

struct ErgoQkExl3Args {
  uint rows, num_heads, num_kv_heads, head_dim;
  uint qkv_stride, use_rope, ring_size, kv_slot_stride;
  float eps, qk_scale;
  uint sv_signs, pad0;
};

inline float ergo_core_sv_scale(const device ushort* p, uint i, uint signs) {
  if (signs) return ((p[i >> 4] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}
inline void ergo_core_h128(thread float (&v)[4], uint lane) {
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

// Fused EXL3 wqkv rotate_out + Q/K RMSNorm + RoPE + BF16 K/V write (0-ULP bit-identical to rotate_out + qk_norm_rope).
[[kernel, max_total_threads_per_threadgroup(32)]]
void ergo_qk_norm_rope_exl3(const device float* wqkv_sums [[buffer(0)]], const device ushort* svh [[buffer(1)]],
                            const device float* q_norm [[buffer(2)]], const device float* k_norm [[buffer(3)]],
                            const device float2* cos_sin [[buffer(4)]], const device uint* positions [[buffer(5)]],
                            const device uint* slots [[buffer(6)]], device bfloat* q_out [[buffer(7)]],
                            device bfloat* k_cache [[buffer(8)]], device bfloat* v_cache [[buffer(9)]],
                            constant ErgoQkExl3Args& a [[buffer(10)]],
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
    ergo_core_h128(v, lane);
    for (uint j = 0u; j < 4u; ++j) {
      const uint n = base + lane + 32u * j;
      v[j] = float(bfloat((v[j] * 0.08838834764831845f) * ergo_core_sv_scale(svh, n, a.sv_signs)));
    }
  };
  float v[4];
  dec_head(h, v);
  const device float* nw = is_q ? q_norm : k_norm;
  const float sq = simd_sum(fma(v[0], v[0], fma(v[1], v[1], fma(v[2], v[2], v[3] * v[3]))));
  const float inv = rsqrt(sq / float(D) + a.eps);
  v[0] *= inv * nw[lane]; v[1] *= inv * nw[32 + lane]; v[2] *= inv * nw[64 + lane]; v[3] *= inv * nw[96 + lane];
  if (a.use_rope != 0u) {
    const device float2* cs = cos_sin + ulong(row) * (D / 2u);
    const bool odd = (lane & 1u) != 0u;
    float o0 = simd_shuffle_xor(v[0], 1), o1 = simd_shuffle_xor(v[1], 1);
    float o2 = simd_shuffle_xor(v[2], 1), o3 = simd_shuffle_xor(v[3], 1);
    float2 c0 = cs[lane >> 1], c1 = cs[(32u + lane) >> 1], c2 = cs[(64u + lane) >> 1], c3 = cs[(96u + lane) >> 1];
    v[0] = odd ? (v[0] * c0.x + o0 * c0.y) : (v[0] * c0.x - o0 * c0.y);
    v[1] = odd ? (v[1] * c1.x + o1 * c1.y) : (v[1] * c1.x - o1 * c1.y);
    v[2] = odd ? (v[2] * c2.x + o2 * c2.y) : (v[2] * c2.x - o2 * c2.y);
    v[3] = odd ? (v[3] * c3.x + o3 * c3.y) : (v[3] * c3.x - o3 * c3.y);
  } else if (a.qk_scale != 0.0f) {
    for (uint j = 0u; j < 4u; ++j) v[j] = float(bfloat(v[j])) * a.qk_scale;
  }
  if (is_q) {
    device bfloat* dst = q_out + (ulong(row) * a.num_heads + h) * D;
    dst[lane] = bfloat(v[0]); dst[32 + lane] = bfloat(v[1]); dst[64 + lane] = bfloat(v[2]); dst[96 + lane] = bfloat(v[3]);
  } else {
    const uint slot = slots[row], pos = positions[row];
    const uint kv_pos = (a.ring_size != 0u) ? (pos % a.ring_size) : pos;
    const ulong kv_base = (ulong(slot) * a.kv_slot_stride + ulong(kv_pos)) * ulong(a.num_kv_heads) * D + ulong(kvh) * D;
    device bfloat* kdst = k_cache + kv_base;
    kdst[lane] = bfloat(v[0]); kdst[32 + lane] = bfloat(v[1]); kdst[64 + lane] = bfloat(v[2]); kdst[96 + lane] = bfloat(v[3]);
    float vv[4];
    dec_head(a.num_heads + a.num_kv_heads + kvh, vv);
    device bfloat* vdst = v_cache + kv_base;
    vdst[lane] = bfloat(vv[0]); vdst[32 + lane] = bfloat(vv[1]); vdst[64 + lane] = bfloat(vv[2]); vdst[96 + lane] = bfloat(vv[3]);
  }
}
