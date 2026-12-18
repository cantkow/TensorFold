// --- MoE routing, tile plan, MXFP4 experts (w1 clamped_relu2, w2 linear), and combine+RMSNorm ---

struct RouteArgs {
  uint rows, E, topk, bias_in_logit;
  float routed_scale;
};

// Parallel score-space sigmoid + bias top-k routing (E <= 1024, lower index wins ties). 128 threads = 4 SGs, up to.
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_route_topk(
    device const float* logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device uint* out_ids [[buffer(2)]],
    device float* out_w [[buffer(3)]],
    constant RouteArgs& a [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  device const float* lr = logits + uint64_t(r) * a.E;
  float kv[8];
  float sv[8];
  uint ev[8];
  bool alive[8];
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 8u; ++i) {
    const uint e = tid + i * 128u;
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

  threadgroup float sg_k[4];
  threadgroup float sg_s[4];
  threadgroup uint sg_e[4];
  uint picked[32];
  float picked_s[32];
  float sum = 0.0f;

  for (uint k = 0u; k < a.topk; ++k) {
    float bk = -INFINITY;
    float bs = 0.0f;
    uint be = 0xFFFFFFFFu;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
      if (alive[i] && (kv[i] > bk || (kv[i] == bk && ev[i] < be))) {
        bk = kv[i]; bs = sv[i]; be = ev[i];
      }
    }
    #pragma clang loop unroll(full)
    for (ushort d = 16u; d > 0u; d >>= 1u) {
      const float ok = simd_shuffle_xor(bk, d);
      const float os = simd_shuffle_xor(bs, d);
      const uint oe = simd_shuffle_xor(be, d);
      if (ok > bk || (ok == bk && oe < be)) { bk = ok; bs = os; be = oe; }
    }
    if (lane == 0u) { sg_k[sg] = bk; sg_s[sg] = bs; sg_e[sg] = be; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gk = sg_k[0], gs = sg_s[0];
    uint ge = sg_e[0];
    #pragma clang loop unroll(full)
    for (uint s = 1u; s < 4u; ++s) {
      const float ok = sg_k[s];
      const uint oe = sg_e[s];
      if (ok > gk || (ok == gk && oe < ge)) { gk = ok; gs = sg_s[s]; ge = oe; }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
      if (ev[i] == ge) alive[i] = false;
    }
    if (tid == 0u) {
      picked[k] = ge;
      picked_s[k] = gs;
      sum += gs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    const float inv = sum > 0.0f ? (a.routed_scale / sum) : 0.0f;
    for (uint k = 0u; k < a.topk; ++k) {
      out_ids[uint64_t(r) * a.topk + k] = picked[k];
      out_w[uint64_t(r) * a.topk + k] = picked_s[k] * inv;
    }
  }
}

struct PlanArgs {
  uint pairs, E, tile_m;
};

// Parallel group (row, k) pairs by expert id AND emit balanced (expert, first, rn) tiles of size <= tile_m. Grid.
[[kernel, max_total_threads_per_threadgroup(512)]] void m5_route_plan(
    device const uint* ids [[buffer(0)]],
    device uint* tiles [[buffer(1)]],
    device uint* ntiles [[buffer(2)]],
    device uint* pairs [[buffer(3)]],
    device uint* where [[buffer(4)]],
    constant PlanArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint count[1024];
  threadgroup atomic_uint cursor[1024];
  threadgroup uint start[1024];
  threadgroup uint part_n[16];
  threadgroup uint part_t[16];
  for (uint e = tid; e < a.E; e += 512u) {
    atomic_store_explicit(&count[e], 0u, memory_order_relaxed);
    atomic_store_explicit(&cursor[e], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = tid; p < a.pairs; p += 512u) {
    atomic_fetch_add_explicit(&count[ids[p]], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Supports E <= 512 directly in one parallel prefix pass (fallback loop if E > 512).
  if (a.E <= 512u) {
    const uint c = tid < a.E ? atomic_load_explicit(&count[tid], memory_order_relaxed) : 0u;
    const uint nt = (c == 0u) ? 0u : ((a.tile_m > 0u) ? ((c + a.tile_m - 1u) / a.tile_m) : 1u);
    const uint bn = simd_prefix_exclusive_sum(c);
    const uint bt = simd_prefix_exclusive_sum(nt);
    if (lane == 31u) { part_n[sg] = bn + c; part_t[sg] = bt + nt; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint off_n = 0u, off_t = 0u;
    for (uint g = 0u; g < sg; ++g) { off_n += part_n[g]; off_t += part_t[g]; }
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
  } else if (tid == 0u) {
    uint acc = 0u, ns = 0u;
    for (uint e = 0u; e < a.E; ++e) {
      const uint c = atomic_load_explicit(&count[e], memory_order_relaxed);
      start[e] = acc;
      if (c > 0u) {
        if (a.tile_m > 0u) {
          for (uint r0 = 0u; r0 < c; r0 += a.tile_m) {
            tiles[ns * 3u + 0u] = e;
            tiles[ns * 3u + 1u] = acc + r0;
            tiles[ns * 3u + 2u] = min(a.tile_m, c - r0);
            ns++;
          }
        } else {
          tiles[ns * 3u + 0u] = e;
          tiles[ns * 3u + 1u] = acc;
          tiles[ns * 3u + 2u] = c;
          ns++;
        }
      }
      acc += c;
    }
    ntiles[0] = ns;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = tid; p < a.pairs; p += 512u) {
    const uint e = ids[p];
    const uint pos = start[e] + atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
    pairs[pos] = p;
    where[p] = pos;
  }
}

struct Mxfp4Args {
  uint K, N, topk;
  float clamp_scale;
};

// Decode M=1 MXFP4 matvec: grid (ceil(N/16), topk, 1), threads (128, 1, 1). W_q is [E, N, K/2] (uint4 aligned), W_.
template <bool ACT, bool BY_PAIR_IN>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_mxfp4_mv1_impl(
    device const uint4* X [[buffer(0)]],
    device const uint4* Wq [[buffer(1)]],
    device const uchar* Ws [[buffer(2)]],
    device const uint* topk_ids [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant Mxfp4Args& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint c = lane & 7u;
  const uint n = (tg.x * 4u + sg) * 4u + (lane >> 3u);
  const uint k_idx = tg.y;
  if (n >= a.N || k_idx >= a.topk) return;
  const uint e = topk_ids[k_idx];
  const uint ng = a.K / 32u;
  device const uint4* wqp = Wq + (uint64_t(e) * a.N + n) * ng;
  device const uchar* wsp = Ws + (uint64_t(e) * a.N + n) * ng;
  device const uint4* xp = BY_PAIR_IN ? (X + uint64_t(k_idx) * (a.K / 8u)) : X;

  float acc = 0.0f;
  for (uint g = c; g < ng; g += 8u) {
    const uint4 q = wqp[g];
    const float sc = m5_e8m0(wsp[g]);
    float p = 0.0f;
    #pragma clang loop unroll(full)
    for (int w = 0; w < 4; ++w) {
      const uint word = q[w];
      const uint4 xv = xp[g * 4u + uint(w)];
      const float4 x0 = float4(as_type<bfloat4>(xv.xy));
      const float4 x1 = float4(as_type<bfloat4>(xv.zw));
      const float4 f0 = float4(m5_fp4_pair(word & 0xFFu), m5_fp4_pair((word >> 8) & 0xFFu));
      const float4 f1 = float4(m5_fp4_pair((word >> 16) & 0xFFu), m5_fp4_pair((word >> 24) & 0xFFu));
      p += dot(x0, f0) + dot(x1, f1);
    }
    acc = fma(p, sc, acc);
  }
  acc += simd_shuffle_xor(acc, 1);
  acc += simd_shuffle_xor(acc, 2);
  acc += simd_shuffle_xor(acc, 4);
  if (c == 0u) {
    if (ACT) acc = m5_clamped_relu2(acc, a.clamp_scale);
    Y[uint64_t(k_idx) * a.N + n] = bfloat(acc);
  }
}

template [[host_name("m5_mxfp4_mv1_w1")]] kernel void m5_mxfp4_mv1_impl<true, false>(
    device const uint4*, device const uint4*, device const uchar*, device const uint*,
    device bfloat*, constant Mxfp4Args&, uint2, uint, uint);
template [[host_name("m5_mxfp4_mv1_w2")]] kernel void m5_mxfp4_mv1_impl<false, true>(
    device const uint4*, device const uint4*, device const uchar*, device const uint*,
    device bfloat*, constant Mxfp4Args&, uint2, uint, uint);

// Coalesced MXFP4 decode GEMV: 8 lanes/row x COLS output rows (shares X across COLS rows, 4*COLS*4 = 32 rows/TG fo.
template <bool ACT, bool BY_PAIR_IN, int COLS>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_mxfp4_mv1_mr_impl(
    device const uint4* X [[buffer(0)]],
    device const uint4* Wq [[buffer(1)]],
    device const uchar* Ws [[buffer(2)]],
    device const uint* topk_ids [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant Mxfp4Args& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint c = lane & 7u;
  const uint n_base = ((tg.x * 4u + sg) * 4u + (lane >> 3u)) * uint(COLS);
  const uint k_idx = tg.y;
  if (n_base >= a.N || k_idx >= a.topk) return;
  const uint e = topk_ids[k_idx];
  const uint ng = a.K >> 5u;
  device const uint4* xp = BY_PAIR_IN ? (X + uint64_t(k_idx) * (a.K >> 3u)) : X;
  device const uint4* wqp[COLS];
  device const uchar* wsp[COLS];
  bool ok[COLS];
  float acc[COLS];
  #pragma clang loop unroll(full)
  for (int r = 0; r < COLS; ++r) {
    ok[r] = (n_base + uint(r)) < a.N;
    const uint ni = ok[r] ? (n_base + uint(r)) : 0u;
    wqp[r] = Wq + (uint64_t(e) * a.N + ni) * ng;
    wsp[r] = Ws + (uint64_t(e) * a.N + ni) * ng;
    acc[r] = 0.0f;
  }
  for (uint g = c; g < ng; g += 8u) {
    const uint4 xv0 = xp[g * 4u + 0u], xv1 = xp[g * 4u + 1u], xv2 = xp[g * 4u + 2u], xv3 = xp[g * 4u + 3u];
    const float4 x0a = float4(as_type<bfloat4>(xv0.xy)), x0b = float4(as_type<bfloat4>(xv0.zw));
    const float4 x1a = float4(as_type<bfloat4>(xv1.xy)), x1b = float4(as_type<bfloat4>(xv1.zw));
    const float4 x2a = float4(as_type<bfloat4>(xv2.xy)), x2b = float4(as_type<bfloat4>(xv2.zw));
    const float4 x3a = float4(as_type<bfloat4>(xv3.xy)), x3b = float4(as_type<bfloat4>(xv3.zw));
    #pragma clang loop unroll(full)
    for (int r = 0; r < COLS; ++r) {
      if (ok[r]) {
        const uint4 q = wqp[r][g];
        const float sc = m5_e8m0(wsp[r][g]);
        float p = dot(x0a, float4(m5_fp4_pair(q.x & 0xFFu), m5_fp4_pair((q.x >> 8) & 0xFFu))) +
                  dot(x0b, float4(m5_fp4_pair((q.x >> 16) & 0xFFu), m5_fp4_pair((q.x >> 24) & 0xFFu))) +
                  dot(x1a, float4(m5_fp4_pair(q.y & 0xFFu), m5_fp4_pair((q.y >> 8) & 0xFFu))) +
                  dot(x1b, float4(m5_fp4_pair((q.y >> 16) & 0xFFu), m5_fp4_pair((q.y >> 24) & 0xFFu))) +
                  dot(x2a, float4(m5_fp4_pair(q.z & 0xFFu), m5_fp4_pair((q.z >> 8) & 0xFFu))) +
                  dot(x2b, float4(m5_fp4_pair((q.z >> 16) & 0xFFu), m5_fp4_pair((q.z >> 24) & 0xFFu))) +
                  dot(x3a, float4(m5_fp4_pair(q.w & 0xFFu), m5_fp4_pair((q.w >> 8) & 0xFFu))) +
                  dot(x3b, float4(m5_fp4_pair((q.w >> 16) & 0xFFu), m5_fp4_pair((q.w >> 24) & 0xFFu)));
        acc[r] = fma(p, sc, acc[r]);
      }
    }
  }
  #pragma clang loop unroll(full)
  for (int r = 0; r < COLS; ++r) {
    float v = acc[r];
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 4);
    if (c == 0u && ok[r]) {
      if (ACT) v = m5_clamped_relu2(v, a.clamp_scale);
      Y[uint64_t(k_idx) * a.N + n_base + uint(r)] = bfloat(v);
    }
  }
}

template [[host_name("m5_mxfp4_mv1_w1_c2")]] kernel void m5_mxfp4_mv1_mr_impl<true, false, 2>(
    device const uint4*, device const uint4*, device const uchar*, device const uint*,
    device bfloat*, constant Mxfp4Args&, uint2, uint, uint);
template [[host_name("m5_mxfp4_mv1_w2_c2")]] kernel void m5_mxfp4_mv1_mr_impl<false, true, 2>(
    device const uint4*, device const uint4*, device const uchar*, device const uint*,
    device bfloat*, constant Mxfp4Args&, uint2, uint, uint);
template [[host_name("m5_mxfp4_mv1_w1_c4")]] kernel void m5_mxfp4_mv1_mr_impl<true, false, 4>(
    device const uint4*, device const uint4*, device const uchar*, device const uint*,
    device bfloat*, constant Mxfp4Args&, uint2, uint, uint);
template [[host_name("m5_mxfp4_mv1_w2_c4")]] kernel void m5_mxfp4_mv1_mr_impl<false, true, 4>(
    device const uint4*, device const uint4*, device const uchar*, device const uint*,
    device bfloat*, constant Mxfp4Args&, uint2, uint, uint);

// Zero-barrier MXFP4 verify GEMM for M = 2..4 (1 <= count <= 4): 8 lanes/row x COLS rows (32 rows/TG for COLS=2)..
template <bool ACT, bool BY_PAIR_IN, int COLS>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_mxfp4_ver_impl(
    device const uint4* X [[buffer(0)]],
    device const uint4* Wq [[buffer(1)]],
    device const uchar* Ws [[buffer(2)]],
    device const uint* slots [[buffer(3)]],
    device const uint* nslots [[buffer(4)]],
    device const uint* pairs [[buffer(5)]],
    device bfloat* Y [[buffer(6)]],
    constant Mxfp4Args& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint s = tg.y;
  if (s >= nslots[0]) return;
  const uint c = lane & 7u;
  const uint n_base = ((tg.x * 4u + sg) * 4u + (lane >> 3u)) * uint(COLS);
  if (n_base >= a.N) return;
  const uint e = slots[s * 3u + 0u];
  const uint first = slots[s * 3u + 1u];
  const uint count = slots[s * 3u + 2u];
  const uint ng = a.K >> 5u;
  const uint k8 = a.K >> 3u;

  device const uint4* wqp[COLS];
  device const uchar* wsp[COLS];
  bool ok[COLS];
  #pragma clang loop unroll(full)
  for (int col = 0; col < COLS; ++col) {
    ok[col] = (n_base + uint(col)) < a.N;
    const uint ni = ok[col] ? (n_base + uint(col)) : 0u;
    wqp[col] = Wq + (uint64_t(e) * a.N + ni) * ng;
    wsp[col] = Ws + (uint64_t(e) * a.N + ni) * ng;
  }

  if (count == 1u) {
    const uint src_row = BY_PAIR_IN ? first : (pairs[first] / a.topk);
    device const uint4* xp = X + uint64_t(src_row) * k8;
    float acc[COLS];
    #pragma clang loop unroll(full)
    for (int col = 0; col < COLS; ++col) acc[col] = 0.0f;
    for (uint g = c; g < ng; g += 8u) {
      const uint4 xv0 = xp[g * 4u + 0u], xv1 = xp[g * 4u + 1u], xv2 = xp[g * 4u + 2u], xv3 = xp[g * 4u + 3u];
      const float4 x0a = float4(as_type<bfloat4>(xv0.xy)), x0b = float4(as_type<bfloat4>(xv0.zw));
      const float4 x1a = float4(as_type<bfloat4>(xv1.xy)), x1b = float4(as_type<bfloat4>(xv1.zw));
      const float4 x2a = float4(as_type<bfloat4>(xv2.xy)), x2b = float4(as_type<bfloat4>(xv2.zw));
      const float4 x3a = float4(as_type<bfloat4>(xv3.xy)), x3b = float4(as_type<bfloat4>(xv3.zw));
      #pragma clang loop unroll(full)
      for (int col = 0; col < COLS; ++col) {
        if (ok[col]) {
          const uint4 q = wqp[col][g];
          const float sc = m5_e8m0(wsp[col][g]);
          float p = dot(x0a, float4(m5_fp4_pair(q.x & 0xFFu), m5_fp4_pair((q.x >> 8) & 0xFFu))) +
                    dot(x0b, float4(m5_fp4_pair((q.x >> 16) & 0xFFu), m5_fp4_pair((q.x >> 24) & 0xFFu))) +
                    dot(x1a, float4(m5_fp4_pair(q.y & 0xFFu), m5_fp4_pair((q.y >> 8) & 0xFFu))) +
                    dot(x1b, float4(m5_fp4_pair((q.y >> 16) & 0xFFu), m5_fp4_pair((q.y >> 24) & 0xFFu))) +
                    dot(x2a, float4(m5_fp4_pair(q.z & 0xFFu), m5_fp4_pair((q.z >> 8) & 0xFFu))) +
                    dot(x2b, float4(m5_fp4_pair((q.z >> 16) & 0xFFu), m5_fp4_pair((q.z >> 24) & 0xFFu))) +
                    dot(x3a, float4(m5_fp4_pair(q.w & 0xFFu), m5_fp4_pair((q.w >> 8) & 0xFFu))) +
                    dot(x3b, float4(m5_fp4_pair((q.w >> 16) & 0xFFu), m5_fp4_pair((q.w >> 24) & 0xFFu)));
          acc[col] = fma(p, sc, acc[col]);
        }
      }
    }
    #pragma clang loop unroll(full)
    for (int col = 0; col < COLS; ++col) {
      float v = acc[col];
      v += simd_shuffle_xor(v, 1);
      v += simd_shuffle_xor(v, 2);
      v += simd_shuffle_xor(v, 4);
      if (c == 0u && ok[col]) {
        if (ACT) v = m5_clamped_relu2(v, a.clamp_scale);
        Y[uint64_t(first) * a.N + n_base + uint(col)] = bfloat(v);
      }
    }
    return;
  }

  device const uint4* xp[4];
  for (uint r = 0u; r < count; ++r) {
    const uint src_row = BY_PAIR_IN ? (first + r) : (pairs[first + r] / a.topk);
    xp[r] = X + uint64_t(src_row) * k8;
  }
  float acc[COLS][4];
  #pragma clang loop unroll(full)
  for (int col = 0; col < COLS; ++col)
    for (int r = 0; r < 4; ++r) acc[col][r] = 0.0f;

  for (uint g = c; g < ng; g += 8u) {
    #pragma clang loop unroll(full)
    for (int col = 0; col < COLS; ++col) {
      if (ok[col]) {
        const uint4 q = wqp[col][g];
        const float sc = m5_e8m0(wsp[col][g]);
        const float4 f0a = float4(m5_fp4_pair(q.x & 0xFFu), m5_fp4_pair((q.x >> 8) & 0xFFu));
        const float4 f0b = float4(m5_fp4_pair((q.x >> 16) & 0xFFu), m5_fp4_pair((q.x >> 24) & 0xFFu));
        const float4 f1a = float4(m5_fp4_pair(q.y & 0xFFu), m5_fp4_pair((q.y >> 8) & 0xFFu));
        const float4 f1b = float4(m5_fp4_pair((q.y >> 16) & 0xFFu), m5_fp4_pair((q.y >> 24) & 0xFFu));
        const float4 f2a = float4(m5_fp4_pair(q.z & 0xFFu), m5_fp4_pair((q.z >> 8) & 0xFFu));
        const float4 f2b = float4(m5_fp4_pair((q.z >> 16) & 0xFFu), m5_fp4_pair((q.z >> 24) & 0xFFu));
        const float4 f3a = float4(m5_fp4_pair(q.w & 0xFFu), m5_fp4_pair((q.w >> 8) & 0xFFu));
        const float4 f3b = float4(m5_fp4_pair((q.w >> 16) & 0xFFu), m5_fp4_pair((q.w >> 24) & 0xFFu));
        for (uint r = 0u; r < count; ++r) {
          const uint4 xv0 = xp[r][g * 4u + 0u], xv1 = xp[r][g * 4u + 1u], xv2 = xp[r][g * 4u + 2u], xv3 = xp[r][g * 4u + 3u];
          float p = dot(float4(as_type<bfloat4>(xv0.xy)), f0a) + dot(float4(as_type<bfloat4>(xv0.zw)), f0b) +
                    dot(float4(as_type<bfloat4>(xv1.xy)), f1a) + dot(float4(as_type<bfloat4>(xv1.zw)), f1b) +
                    dot(float4(as_type<bfloat4>(xv2.xy)), f2a) + dot(float4(as_type<bfloat4>(xv2.zw)), f2b) +
                    dot(float4(as_type<bfloat4>(xv3.xy)), f3a) + dot(float4(as_type<bfloat4>(xv3.zw)), f3b);
          acc[col][r] = fma(p, sc, acc[col][r]);
        }
      }
    }
  }
  #pragma clang loop unroll(full)
  for (int col = 0; col < COLS; ++col) {
    for (uint r = 0u; r < count; ++r) {
      float v = acc[col][r];
      v += simd_shuffle_xor(v, 1);
      v += simd_shuffle_xor(v, 2);
      v += simd_shuffle_xor(v, 4);
      if (c == 0u && ok[col]) {
        if (ACT) v = m5_clamped_relu2(v, a.clamp_scale);
        Y[uint64_t(first + r) * a.N + n_base + uint(col)] = bfloat(v);
      }
    }
  }
}

template [[host_name("m5_mxfp4_ver_w1")]] kernel void m5_mxfp4_ver_impl<true, false, 2>(
    device const uint4*, device const uint4*, device const uchar*, device const uint*,
    device const uint*, device const uint*, device bfloat*, constant Mxfp4Args&, uint2, uint, uint);
template [[host_name("m5_mxfp4_ver_w2")]] kernel void m5_mxfp4_ver_impl<false, true, 2>(
    device const uint4*, device const uint4*, device const uchar*, device const uint*,
    device const uint*, device const uint*, device bfloat*, constant Mxfp4Args&, uint2, uint, uint);

// Legacy grouped MXFP4 fallback (M1-M4): grid (ceil(N/16), ntiles_max, 1), threads (128, 1, 1).
template <bool ACT, bool BY_PAIR_IN, int RP>
kernel void m5_mxfp4_grp_impl(device const uint4* X [[buffer(0)]],
                              device const uint4* Wq [[buffer(1)]],
                              device const uchar* Ws [[buffer(2)]],
                              device const uint* slots [[buffer(3)]],
                              device const uint* nslots [[buffer(4)]],
                              device const uint* pairs [[buffer(5)]],
                              device bfloat* Y [[buffer(6)]],
                              constant Mxfp4Args& a [[buffer(7)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  const uint s = tg.y;
  if (s >= nslots[0]) return;
  const uint c = lane & 7u;
  const uint n = (tg.x * 4u + sg) * 4u + (lane >> 3u);
  const uint e = slots[s * 3u + 0u];
  const uint first = slots[s * 3u + 1u];
  const uint count = slots[s * 3u + 2u];
  const uint ng = a.K / 32u;
  const uint k8 = a.K / 8u;
  const bool live = n < a.N;
  device const uint4* wqp = Wq + (uint64_t(e) * a.N + (live ? n : 0u)) * ng;
  device const uchar* wsp = Ws + (uint64_t(e) * a.N + (live ? n : 0u)) * ng;

  constexpr uint KG = 32u; // 32 MXFP4 scale groups = 1024 elems = 128 uint4/row (<= 8 KB TG SRAM)
  threadgroup uint4 xs[RP * KG * 4u];

  for (uint r0 = 0; r0 < count; r0 += uint(RP)) {
    const uint rn = min(uint(RP), count - r0);
    float acc[RP];
    for (int r = 0; r < RP; ++r) acc[r] = 0.0f;
    for (uint g0 = 0u; g0 < ng; g0 += KG) {
      const uint gn = min(KG, ng - g0);
      const uint xw = gn * 4u;
      for (uint r = 0; r < rn; ++r) {
        const uint src_row = BY_PAIR_IN ? (first + r0 + r) : (pairs[first + r0 + r] / a.topk);
        device const uint4* src = X + uint64_t(src_row) * k8 + g0 * 4u;
        for (uint i = tid; i < xw; i += 128u) xs[r * (KG * 4u) + i] = src[i];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (live) {
        for (uint dg = c; dg < gn; dg += 8u) {
          const uint g = g0 + dg;
          const uint4 q = wqp[g];
          const float sc = m5_e8m0(wsp[g]);
          float p[RP];
          for (int r = 0; r < RP; ++r) p[r] = 0.0f;
          for (int w = 0; w < 4; ++w) {
            const uint word = q[w];
            const float4 f0 = float4(m5_fp4_pair(word & 0xFFu), m5_fp4_pair((word >> 8) & 0xFFu));
            const float4 f1 = float4(m5_fp4_pair((word >> 16) & 0xFFu), m5_fp4_pair((word >> 24) & 0xFFu));
            for (int r = 0; r < RP; ++r) {
              if (uint(r) >= rn) break;
              const uint4 xv = xs[uint(r) * (KG * 4u) + dg * 4u + uint(w)];
              p[r] += dot(float4(as_type<bfloat4>(xv.xy)), f0) + dot(float4(as_type<bfloat4>(xv.zw)), f1);
            }
          }
          for (int r = 0; r < RP; ++r) acc[r] = fma(p[r], sc, acc[r]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (live) {
      for (int r = 0; r < RP; ++r) {
        if (uint(r) >= rn) break;
        float v = acc[r];
        v += simd_shuffle_xor(v, 1);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 4);
        if (c == 0u) {
          if (ACT) v = m5_clamped_relu2(v, a.clamp_scale);
          Y[uint64_t(first + r0 + uint(r)) * a.N + n] = bfloat(v);
        }
      }
    }
  }
}

template [[host_name("m5_mxfp4_grp_w1")]] kernel void m5_mxfp4_grp_impl<true, false, 4>(
    device const uint4*, device const uint4*, device const uchar*, device const uint*,
    device const uint*, device const uint*, device bfloat*, constant Mxfp4Args&, uint2, uint, uint, uint);
template [[host_name("m5_mxfp4_grp_w2")]] kernel void m5_mxfp4_grp_impl<false, true, 2>(
    device const uint4*, device const uint4*, device const uchar*, device const uint*,
    device const uint*, device const uint*, device bfloat*, constant Mxfp4Args&, uint2, uint, uint, uint);

