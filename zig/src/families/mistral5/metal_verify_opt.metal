// Fused verify routing+plan, FP32 grammar mask, and argmax+probability helpers.

struct RoutePlanArgs {
  uint rows, E, topk, bias_in_logit, tile_m;
  float routed_scale;
};

// Single-TG fused topk + grouped tile plan for verify (rows <= 16, E <= 512, rows*topk <= 512).
[[kernel, max_total_threads_per_threadgroup(512)]] void m5_route_topk_plan(
    device const float* logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device uint* out_ids [[buffer(2)]],
    device float* out_w [[buffer(3)]],
    device uint* tiles [[buffer(4)]],
    device uint* ntiles [[buffer(5)]],
    device uint* pairs [[buffer(6)]],
    device uint* where [[buffer(7)]],
    constant RoutePlanArgs& a [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint count[512];
  threadgroup atomic_uint cursor[512];
  threadgroup uint start[512];
  threadgroup uint sh_ids[512];
  threadgroup uint part_n[16];
  threadgroup uint part_t[16];

  if (tid < a.E) {
    atomic_store_explicit(&count[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&cursor[tid], 0u, memory_order_relaxed);
  }

  uint picked[32];
  float picked_s[32];
  float sum = 0.0f;
  if (sg < a.rows) {
    device const float* lr = logits + uint64_t(sg) * a.E;
    float kv[16];
    float sv[16];
    uint ev[16];
    bool alive[16];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 16u; ++i) {
      const uint e = lane + i * 32u;
      if (e < a.E) {
        const float sc = m5_sigmoid(lr[e]);
        const float k = (a.bias_in_logit != 0u) ? (lr[e] + bias[e]) : (sc + bias[e]);
        kv[i] = isnan(k) ? INFINITY : k;
        sv[i] = sc;
        ev[i] = e;
        alive[i] = true;
      } else {
        kv[i] = -INFINITY;
        sv[i] = 0.0f;
        ev[i] = 0xFFFFFFFFu;
        alive[i] = false;
      }
    }
    for (uint k = 0u; k < a.topk; ++k) {
      float bk = -INFINITY;
      float bs = 0.0f;
      uint be = 0xFFFFFFFFu;
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 16u; ++i) {
        if (alive[i] && (kv[i] > bk || (kv[i] == bk && ev[i] < be))) {
          bk = kv[i];
          bs = sv[i];
          be = ev[i];
        }
      }
      #pragma clang loop unroll(full)
      for (ushort d = 16u; d > 0u; d >>= 1u) {
        const float ok = simd_shuffle_xor(bk, d);
        const float os = simd_shuffle_xor(bs, d);
        const uint oe = simd_shuffle_xor(be, d);
        if (ok > bk || (ok == bk && oe < be)) {
          bk = ok;
          bs = os;
          be = oe;
        }
      }
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 16u; ++i) {
        if (ev[i] == be) alive[i] = false;
      }
      if (lane == 0u) {
        picked[k] = be;
        picked_s[k] = bs;
        sum += bs;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg < a.rows && lane == 0u) {
    const float inv = sum > 0.0f ? (a.routed_scale / sum) : 0.0f;
    for (uint k = 0u; k < a.topk; ++k) {
      const uint p = sg * a.topk + k;
      const uint e = picked[k];
      out_ids[p] = e;
      out_w[p] = picked_s[k] * inv;
      sh_ids[p] = e;
      atomic_fetch_add_explicit(&count[e], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint c = tid < a.E ? atomic_load_explicit(&count[tid], memory_order_relaxed) : 0u;
  const uint nt = (c == 0u) ? 0u : ((a.tile_m > 0u) ? ((c + a.tile_m - 1u) / a.tile_m) : 1u);
  const uint bn = simd_prefix_exclusive_sum(c);
  const uint bt = simd_prefix_exclusive_sum(nt);
  if (lane == 31u) {
    part_n[sg] = bn + c;
    part_t[sg] = bt + nt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint off_n = 0u, off_t = 0u;
  for (uint g = 0u; g < sg; ++g) {
    off_n += part_n[g];
    off_t += part_t[g];
  }
  const uint st = off_n + bn;
  const uint ti0 = off_t + bt;
  if (tid < a.E) {
    start[tid] = st;
    if (a.tile_m > 0u) {
      for (uint j = 0u; j < nt; ++j) {
        const uint r0 = j * a.tile_m;
        tiles[(ti0 + j) * 3u + 0u] = tid;
        tiles[(ti0 + j) * 3u + 1u] = st + r0;
        tiles[(ti0 + j) * 3u + 2u] = min(a.tile_m, c - r0);
      }
    } else if (c > 0u) {
      tiles[ti0 * 3u + 0u] = tid;
      tiles[ti0 * 3u + 1u] = st;
      tiles[ti0 * 3u + 2u] = c;
    }
  }
  if (tid == 511u) {
    uint tot = 0u;
    for (uint g = 0u; g < 16u; ++g) tot += part_t[g];
    ntiles[0] = tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_pairs = a.rows * a.topk;
  if (tid < total_pairs) {
    const uint e = sh_ids[tid];
    const uint pos = start[e] + atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
    pairs[pos] = tid;
    where[tid] = pos;
  }
}

// Mask disallowed tokens in FP32 logits rows to -INFINITY using LSB-first u32 bitset.
[[kernel, max_total_threads_per_threadgroup(256)]] void m5_grammar_mask_f32(
    device float* logits [[buffer(0)]],
    device const uint* bits [[buffer(1)]],
    constant uint4& dims [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint w = tg.x * 256u + tid;
  const uint r = tg.y;
  if (w >= dims.y || r >= dims.z) return;
  const uint allowed = bits[uint64_t(r) * dims.y + w];
  if (allowed == 0xFFFFFFFFu) return;
  device float* row = logits + uint64_t(r) * dims.x;
  for (uint b = 0u; b < 32u; ++b) {
    const uint t = w * 32u + b;
    if (t < dims.x && ((allowed >> b) & 1u) == 0u) row[t] = -INFINITY;
  }
}

// FP32 argmax + top-1 softmax probability for MTP draft confidence gating. Grid: (1,rows,1), TG: (1024,1,1).
[[kernel, max_total_threads_per_threadgroup(1024)]] void m5_argmax_prob_f32(
    device const float4* logits [[buffer(0)]],
    device uint* out_id [[buffer(1)]],
    device float* out_prob [[buffer(2)]],
    constant uint& vocab [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint v4 = vocab >> 2u;
  device const float4* row = logits + uint64_t(tg.y) * v4;
  float best = -INFINITY;
  uint at = 0u;
  for (uint i = tid; i < v4; i += 1024u) {
    const float4 v = row[i];
    const uint base = i << 2u;
    if (v.x > best || (v.x == best && base < at)) { best = v.x; at = base; }
    if (v.y > best || (v.y == best && base + 1u < at)) { best = v.y; at = base + 1u; }
    if (v.z > best || (v.z == best && base + 2u < at)) { best = v.z; at = base + 2u; }
    if (v.w > best || (v.w == best && base + 3u < at)) { best = v.w; at = base + 3u; }
  }
  for (ushort d = 16u; d > 0u; d >>= 1u) {
    const float ov = simd_shuffle_xor(best, d);
    const uint oi = simd_shuffle_xor(at, d);
    if (ov > best || (ov == best && oi < at)) { best = ov; at = oi; }
  }
  threadgroup float vals[32];
  threadgroup uint idxs[32];
  threadgroup float sh_max;
  if (lane == 0u) { vals[sg] = best; idxs[sg] = at; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    best = vals[lane];
    at = idxs[lane];
    for (ushort d = 16u; d > 0u; d >>= 1u) {
      const float ov = simd_shuffle_xor(best, d);
      const uint oi = simd_shuffle_xor(at, d);
      if (ov > best || (ov == best && oi < at)) { best = ov; at = oi; }
    }
    if (lane == 0u) {
      out_id[tg.y] = at;
      sh_max = best;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float mx = sh_max;
  const float cut = mx - 20.0f;
  float se = 0.0f;
  if (isfinite(mx)) {
    for (uint i = tid; i < v4; i += 1024u) {
      const float4 v = row[i];
      if (v.x > cut) se += metal::exp(v.x - mx);
      if (v.y > cut) se += metal::exp(v.y - mx);
      if (v.z > cut) se += metal::exp(v.z - mx);
      if (v.w > cut) se += metal::exp(v.w - mx);
    }
  }
  const float s_se = simd_sum(se);
  if (lane == 0u) vals[sg] = s_se;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float total = simd_sum(vals[lane]);
    if (lane == 0u) {
      out_prob[tg.y] = (total > 0.0f && isfinite(total)) ? clamp(1.0f / total, 0.0f, 1.0f) : 0.0f;
    }
  }
}

struct PickProbArgs {
  uint vocab;
  float inv_t;
};

// Temperature-scaled softmax probability of an already-sampled draft token. Grid: (1,1,1), TG: (1024,1,1).
[[kernel, max_total_threads_per_threadgroup(1024)]] void m5_picked_prob_f32(
    device const float4* logits [[buffer(0)]],
    device const uint* picked_id [[buffer(1)]],
    device float* out_prob [[buffer(2)]],
    constant PickProbArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint v4 = a.vocab >> 2u;
  float best = -INFINITY;
  for (uint i = tid; i < v4; i += 1024u) {
    const float4 v = logits[i] * a.inv_t;
    best = max(best, max(max(v.x, v.y), max(v.z, v.w)));
  }
  best = simd_max(best);
  threadgroup float vals[32];
  threadgroup float sh_max;
  if (lane == 0u) vals[sg] = best;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float mx = simd_max(vals[lane]);
    if (lane == 0u) sh_max = mx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float mx = sh_max;
  const float cut = mx - 20.0f;
  float se = 0.0f;
  if (isfinite(mx)) {
    for (uint i = tid; i < v4; i += 1024u) {
      const float4 v = logits[i] * a.inv_t;
      if (v.x > cut) se += metal::exp(v.x - mx);
      if (v.y > cut) se += metal::exp(v.y - mx);
      if (v.z > cut) se += metal::exp(v.z - mx);
      if (v.w > cut) se += metal::exp(v.w - mx);
    }
  }
  const float s_se = simd_sum(se);
  if (lane == 0u) vals[sg] = s_se;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float total = simd_sum(vals[lane]);
    if (lane == 0u) {
      const uint tok = picked_id[0];
      const float lv = (tok < a.vocab) ? (((device const float*)logits)[tok] * a.inv_t) : -INFINITY;
      const float num = (isfinite(mx) && lv > cut) ? metal::exp(lv - mx) : 0.0f;
      out_prob[0] = (total > 0.0f && isfinite(total)) ? clamp(num / total, 0.0f, 1.0f) : 0.0f;
    }
  }
}

// Fused M=1 Q4a draft lm_head + partial top-1 argmax & local sum_exp (8 cols/TG). Grid: (ceil(N/8),1,1), TG: (128,1,1).
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_q4a_lm_top1_part(
    device const uint4* X [[buffer(0)]],
    device const uint4* Wq [[buffer(1)]],
    device const half2* S [[buffer(2)]],
    device uint4* parts [[buffer(3)]],
    constant LinearArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n0 = (tg * 4u + sg) * 2u;
  const uint k32 = a.K >> 5u;
  const bool ok0 = n0 < a.N;
  const bool ok1 = (n0 + 1u) < a.N;
  device const uint4* wp0 = Wq + uint64_t(ok0 ? n0 : 0u) * k32 + lane;
  device const uint4* wp1 = Wq + uint64_t(ok1 ? (n0 + 1u) : 0u) * k32 + lane;
  device const half2* sp0 = S + uint64_t(ok0 ? n0 : 0u) * k32 + lane;
  device const half2* sp1 = S + uint64_t(ok1 ? (n0 + 1u) : 0u) * k32 + lane;
  float acc0 = 0.0f, acc1 = 0.0f;
  uint b = 0u;
  for (; b + 32u <= k32; b += 32u) {
    const uint xb = (b + lane) << 2u;
    const uint4 q0 = X[xb + 0u], q1 = X[xb + 1u], q2 = X[xb + 2u], q3 = X[xb + 3u];
    const float4 x0 = float4(as_type<bfloat4>(q0.xy)), x1 = float4(as_type<bfloat4>(q0.zw));
    const float4 x2 = float4(as_type<bfloat4>(q1.xy)), x3 = float4(as_type<bfloat4>(q1.zw));
    const float4 x4 = float4(as_type<bfloat4>(q2.xy)), x5 = float4(as_type<bfloat4>(q2.zw));
    const float4 x6 = float4(as_type<bfloat4>(q3.xy)), x7 = float4(as_type<bfloat4>(q3.zw));
    const float4 xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
    const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
    if (ok0) {
      const uint4 wq = wp0[b];
      const float2 sb = float2(sp0[b]);
      float4 w0, w1, w2, w3, w4, w5, w6, w7;
      m5_u4_unpack8(wq.x, w0, w1); m5_u4_unpack8(wq.y, w2, w3);
      m5_u4_unpack8(wq.z, w4, w5); m5_u4_unpack8(wq.w, w6, w7);
      const float d = ((dot(w0, x0) + dot(w1, x1)) + (dot(w2, x2) + dot(w3, x3))) +
                      ((dot(w4, x4) + dot(w5, x5)) + (dot(w6, x6) + dot(w7, x7)));
      acc0 = fma(d, sb.x, fma(xsum, sb.y, acc0));
    }
    if (ok1) {
      const uint4 wq = wp1[b];
      const float2 sb = float2(sp1[b]);
      float4 w0, w1, w2, w3, w4, w5, w6, w7;
      m5_u4_unpack8(wq.x, w0, w1); m5_u4_unpack8(wq.y, w2, w3);
      m5_u4_unpack8(wq.z, w4, w5); m5_u4_unpack8(wq.w, w6, w7);
      const float d = ((dot(w0, x0) + dot(w1, x1)) + (dot(w2, x2) + dot(w3, x3))) +
                      ((dot(w4, x4) + dot(w5, x5)) + (dot(w6, x6) + dot(w7, x7)));
      acc1 = fma(d, sb.x, fma(xsum, sb.y, acc1));
    }
  }
  if (b + lane < k32) {
    const uint xb = (b + lane) << 2u;
    const uint4 q0 = X[xb + 0u], q1 = X[xb + 1u], q2 = X[xb + 2u], q3 = X[xb + 3u];
    const float4 x0 = float4(as_type<bfloat4>(q0.xy)), x1 = float4(as_type<bfloat4>(q0.zw));
    const float4 x2 = float4(as_type<bfloat4>(q1.xy)), x3 = float4(as_type<bfloat4>(q1.zw));
    const float4 x4 = float4(as_type<bfloat4>(q2.xy)), x5 = float4(as_type<bfloat4>(q2.zw));
    const float4 x6 = float4(as_type<bfloat4>(q3.xy)), x7 = float4(as_type<bfloat4>(q3.zw));
    const float4 xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
    const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
    if (ok0) {
      const uint4 wq = wp0[b];
      const float2 sb = float2(sp0[b]);
      float4 w0, w1, w2, w3, w4, w5, w6, w7;
      m5_u4_unpack8(wq.x, w0, w1); m5_u4_unpack8(wq.y, w2, w3);
      m5_u4_unpack8(wq.z, w4, w5); m5_u4_unpack8(wq.w, w6, w7);
      const float d = ((dot(w0, x0) + dot(w1, x1)) + (dot(w2, x2) + dot(w3, x3))) +
                      ((dot(w4, x4) + dot(w5, x5)) + (dot(w6, x6) + dot(w7, x7)));
      acc0 = fma(d, sb.x, fma(xsum, sb.y, acc0));
    }
    if (ok1) {
      const uint4 wq = wp1[b];
      const float2 sb = float2(sp1[b]);
      float4 w0, w1, w2, w3, w4, w5, w6, w7;
      m5_u4_unpack8(wq.x, w0, w1); m5_u4_unpack8(wq.y, w2, w3);
      m5_u4_unpack8(wq.z, w4, w5); m5_u4_unpack8(wq.w, w6, w7);
      const float d = ((dot(w0, x0) + dot(w1, x1)) + (dot(w2, x2) + dot(w3, x3))) +
                      ((dot(w4, x4) + dot(w5, x5)) + (dot(w6, x6) + dot(w7, x7)));
      acc1 = fma(d, sb.x, fma(xsum, sb.y, acc1));
    }
  }
  const float v0 = ok0 ? simd_sum(acc0) : -INFINITY;
  const float v1 = ok1 ? simd_sum(acc1) : -INFINITY;
  threadgroup float tv[8];
  threadgroup uint ti[8];
  if (lane == 0u) {
    tv[sg * 2u] = v0; ti[sg * 2u] = n0;
    tv[sg * 2u + 1u] = v1; ti[sg * 2u + 1u] = n0 + 1u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane == 0u) {
    float best = -INFINITY;
    uint at = 0u;
    for (uint i = 0u; i < 8u; ++i) {
      const float v = tv[i];
      const uint id = ti[i];
      if (v > best || (v == best && id < at)) { best = v; at = id; }
    }
    float se = 0.0f;
    if (isfinite(best)) {
      const float cut = best - 20.0f;
      for (uint i = 0u; i < 8u; ++i) {
        if (tv[i] > cut) se += metal::exp(tv[i] - best);
      }
    }
    parts[tg] = uint4(as_type<uint>(best), at, as_type<uint>(se), 0u);
  }
}

// Stage 2 reduce for m5_q4a_lm_top1_part: exact greedy argmax + softmax prob. Grid: (1,1,1), TG: (1024,1,1).
[[kernel, max_total_threads_per_threadgroup(1024)]] void m5_top1_prob_reduce(
    device const uint4* parts [[buffer(0)]],
    device uint* out_id [[buffer(1)]],
    device float* out_prob [[buffer(2)]],
    constant uint& n_parts [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  float best = -INFINITY;
  uint at = 0u;
  for (uint i = tid; i < n_parts; i += 1024u) {
    const uint4 p = parts[i];
    const float v = as_type<float>(p.x);
    const uint id = p.y;
    if (v > best || (v == best && id < at)) { best = v; at = id; }
  }
  for (ushort d = 16u; d > 0u; d >>= 1u) {
    const float ov = simd_shuffle_xor(best, d);
    const uint oi = simd_shuffle_xor(at, d);
    if (ov > best || (ov == best && oi < at)) { best = ov; at = oi; }
  }
  threadgroup float vals[32];
  threadgroup uint idxs[32];
  threadgroup float sh_max;
  if (lane == 0u) { vals[sg] = best; idxs[sg] = at; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    best = vals[lane]; at = idxs[lane];
    for (ushort d = 16u; d > 0u; d >>= 1u) {
      const float ov = simd_shuffle_xor(best, d);
      const uint oi = simd_shuffle_xor(at, d);
      if (ov > best || (ov == best && oi < at)) { best = ov; at = oi; }
    }
    if (lane == 0u) { out_id[0] = at; sh_max = best; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float mx = sh_max;
  const float cut = mx - 20.0f;
  float se = 0.0f;
  if (isfinite(mx)) {
    for (uint i = tid; i < n_parts; i += 1024u) {
      const uint4 p = parts[i];
      const float pm = as_type<float>(p.x);
      if (pm > cut) se += as_type<float>(p.z) * metal::exp(pm - mx);
    }
  }
  const float s_se = simd_sum(se);
  if (lane == 0u) vals[sg] = s_se;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float total = simd_sum(vals[lane]);
    if (lane == 0u) out_prob[0] = (total > 0.0f && isfinite(total)) ? clamp(1.0f / total, 0.0f, 1.0f) : 0.0f;
  }
}
