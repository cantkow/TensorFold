// --- Gated DeltaProduct (GDP) linear attention ---

struct ConvArgs {
  uint rows, C, qkv_stride;
};

// Decode / small-row sequential conv1d + SiLU (updates conv_state in place).
kernel void m5_conv1d_silu(device const bfloat* qkv_in [[buffer(0)]],
                           device const bfloat* conv_w [[buffer(1)]],
                           device bfloat* conv_state [[buffer(2)]],
                           device bfloat* qkv_out [[buffer(3)]],
                           constant ConvArgs& a [[buffer(4)]],
                           uint c [[thread_position_in_grid]]) {
  if (c >= a.C) return;
  const float4 w = float4(*(device const bfloat4*)(conv_w + c * 4u));
  bfloat h0 = conv_state[c * 3u + 0u];
  bfloat h1 = conv_state[c * 3u + 1u];
  bfloat h2 = conv_state[c * 3u + 2u];
  for (uint t = 0u; t < a.rows; ++t) {
    const bfloat xb = qkv_in[uint64_t(t) * a.qkv_stride + c];
    float y = fma(float(xb), w.w, fma(float(h2), w.z, fma(float(h1), w.y, float(h0) * w.x)));
    y = y * m5_sigmoid(y);
    qkv_out[uint64_t(t) * a.C + c] = bfloat(y);
    h0 = h1; h1 = h2; h2 = xb;
  }
  conv_state[c * 3u + 0u] = h0;
  conv_state[c * 3u + 1u] = h1;
  conv_state[c * 3u + 2u] = h2;
}

// Prefill row-parallel conv1d + SiLU (does not write conv_state). Grid: (ceil(C/256), rows, 1), threads: (256,1,1).
kernel void m5_conv1d_silu_pf(device const bfloat* qkv_in [[buffer(0)]],
                              device const bfloat4* conv_w [[buffer(1)]],
                              device const bfloat* conv_state [[buffer(2)]],
                              device bfloat* qkv_out [[buffer(3)]],
                              constant ConvArgs& a [[buffer(4)]],
                              uint2 gid [[thread_position_in_grid]]) {
  const uint c = gid.x, t = gid.y;
  if (c >= a.C || t >= a.rows) return;
  const float4 w = float4(conv_w[c]);
  const float x0 = (t >= 3u) ? float(qkv_in[uint64_t(t - 3u) * a.qkv_stride + c]) : float(conv_state[c * 3u + t]);
  const float x1 = (t >= 2u) ? float(qkv_in[uint64_t(t - 2u) * a.qkv_stride + c]) : float(conv_state[c * 3u + t + 1u]);
  const float x2 = (t >= 1u) ? float(qkv_in[uint64_t(t - 1u) * a.qkv_stride + c]) : float(conv_state[c * 3u + 2u]);
  const float x3 = float(qkv_in[uint64_t(t) * a.qkv_stride + c]);
  float y = fma(x3, w.w, fma(x2, w.z, fma(x1, w.y, x0 * w.x)));
  qkv_out[uint64_t(t) * a.C + c] = bfloat(y * m5_sigmoid(y));
}

// Save last 3 rows of qkv_in into conv_state after m5_conv1d_silu_pf. Grid: (ceil(C/256), 1, 1), threads: (256,1,1).
kernel void m5_conv1d_tail(device const bfloat* qkv_in [[buffer(0)]],
                           device bfloat* conv_state [[buffer(1)]],
                           constant ConvArgs& a [[buffer(2)]],
                           uint c [[thread_position_in_grid]]) {
  if (c >= a.C) return;
  const uint R = a.rows;
  const bfloat s0 = (R >= 3u) ? qkv_in[uint64_t(R - 3u) * a.qkv_stride + c] : conv_state[c * 3u + R];
  const bfloat s1 = (R >= 2u) ? qkv_in[uint64_t(R - 2u) * a.qkv_stride + c] : conv_state[c * 3u + R + 1u];
  const bfloat s2 = (R >= 1u) ? qkv_in[uint64_t(R - 1u) * a.qkv_stride + c] : conv_state[c * 3u + 2u];
  conv_state[c * 3u + 0u] = s0;
  conv_state[c * 3u + 1u] = s1;
  conv_state[c * 3u + 2u] = s2;
}

struct GdpArgs {
  uint rows, n_heads, num_hh, q_dim, k_dim, qkv_c, db_stride;
  float decay_lower_bound;
};

// Fixed head_k_dim=128, head_v_dim=64, 4 SGs/TG (128 threads), RPS vi rows per SG. RPS=2 -> 8 TGs/head * 24 heads.
template <int RPS>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_gdp_recur_impl(
    device const bfloat* qkv [[buffer(0)]],
    device const float* db [[buffer(1)]],
    device const float* a_log [[buffer(2)]],
    device const float* dt_bias [[buffer(3)]],
    device float4* ssm [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant GdpArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint vb = tg.x;
  const uint h = tg.y;
  if (h >= a.n_heads) return;
  const uint v_base = vb * uint(4 * RPS) + sg * uint(RPS);
  device float4* sh = ssm + uint64_t(h) * 64u * 32u;

  float4 S[RPS];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RPS; ++r) S[r] = sh[(v_base + uint(r)) * 32u + lane];

  const float neg_exp_a = -metal::exp(a_log[h]);
  const float bias = dt_bias[h];
  const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)
  const uint out_dim = a.n_heads * 64u;
  const uint num_hh = a.num_hh;

  for (uint t = 0u; t < a.rows; ++t) {
    device const float* dbt = db + uint64_t(t) * a.db_stride;
    const float dec = metal::exp(max(neg_exp_a * m5_softplus(dbt[h] + bias), a.decay_lower_bound));
    #pragma clang loop unroll(full)
    for (int r = 0; r < RPS; ++r) S[r] *= dec;

    device const bfloat* tok = qkv + uint64_t(t) * a.qkv_c;
    device const bfloat4* kh_base = (device const bfloat4*)(tok + a.q_dim + h * num_hh * 128u);
    device const bfloat* vh_base = tok + a.q_dim + a.k_dim + h * num_hh * 64u;
    device const float* bh_base = dbt + a.n_heads + h * num_hh;

    for (uint hh = 0u; hh < num_hh; ++hh) {
      float4 kv = float4(kh_base[hh * 32u + lane]);
      const float inv_kn = metal::rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
      kv *= inv_kn;
      const float beta = m5_sigmoid(bh_base[hh]);
      device const bfloat* vp = vh_base + hh * 64u;
      #pragma clang loop unroll(full)
      for (int r = 0; r < RPS; ++r) {
        const float pred = simd_sum(dot(S[r], kv));
        const float delta = beta * (float(vp[v_base + uint(r)]) - pred);
        S[r] = fma(kv, delta, S[r]);
      }
    }

    device const bfloat4* qp = (device const bfloat4*)(tok + h * 128u);
    float4 qv = float4(qp[lane]);
    qv *= metal::rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * q_scale;
    #pragma clang loop unroll(full)
    for (int r = 0; r < RPS; ++r) {
      const float o = simd_sum(dot(S[r], qv));
      if (lane == 0u) out[uint64_t(t) * out_dim + h * 64u + v_base + uint(r)] = bfloat(o);
    }
  }

  #pragma clang loop unroll(full)
  for (int r = 0; r < RPS; ++r) sh[(v_base + uint(r)) * 32u + lane] = S[r];
}

template [[host_name("m5_gdp_recur_r4")]] kernel void m5_gdp_recur_impl<4>(
    device const bfloat*, device const float*, device const float*, device const float*,
    device float4*, device bfloat*, constant GdpArgs&, uint2, uint, uint);
template [[host_name("m5_gdp_recur_r2")]] kernel void m5_gdp_recur_impl<2>(
    device const bfloat*, device const float*, device const float*, device const float*,
    device float4*, device bfloat*, constant GdpArgs&, uint2, uint, uint);
template [[host_name("m5_gdp_recur_r1")]] kernel void m5_gdp_recur_impl<1>(
    device const bfloat*, device const float*, device const float*, device const float*,
    device float4*, device bfloat*, constant GdpArgs&, uint2, uint, uint);



struct GatedNormArgs {
  uint rows, n_heads, qkv_stride, gate_off;
  float eps;
};

// RMSNormGated(norm_before_gate=False, activation="silu", group_size=64). 1 SG (32 lanes) per head, 2 elements/lan.
[[kernel, max_total_threads_per_threadgroup(32)]] void m5_rmsnorm_gated(
    device bfloat2* x [[buffer(0)]],
    device const bfloat2* qkv_in [[buffer(1)]],
    device const bfloat2* w [[buffer(2)]],
    device float* out_xsum [[buffer(3)]],
    constant GatedNormArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x, r = tg.y;
  if (h >= a.n_heads || r >= a.rows) return;
  const uint out_d2 = a.n_heads * 32u;
  const uint idx = h * 32u + lane;
  const float2 xv = float2(x[uint64_t(r) * out_d2 + idx]);
  const float2 gv = float2(qkv_in[uint64_t(r) * (a.qkv_stride >> 1u) + (a.gate_off >> 1u) + idx]);
  const float2 u = float2(xv.x * gv.x * m5_sigmoid(gv.x), xv.y * gv.y * m5_sigmoid(gv.y));
  const float inv = metal::rsqrt(simd_sum(dot(u, u)) / 64.0f + a.eps);
  const bfloat2 ov = bfloat2(u * inv * float2(w[idx]));
  x[uint64_t(r) * out_d2 + idx] = ov;
  if (r < 16u) {
    float s32 = float(ov.x) + float(ov.y);
    s32 += simd_shuffle_xor(s32, 1);
    s32 += simd_shuffle_xor(s32, 2);
    s32 += simd_shuffle_xor(s32, 4);
    s32 += simd_shuffle_xor(s32, 8);
    if ((lane & 15u) == 0u) out_xsum[(h * 2u + (lane >> 4u)) * 16u + r] = s32;
  }
}


struct ConvSaveArgs {
  uint rows, C, qkv_stride, _pad;
  uint64_t hist_stride;
};

// Sequential conv1d + SiLU saving post-step snapshots for t = 0..rows-2 into hist (bit-identical to m5_conv1d_silu).
kernel void m5_conv1d_silu_save(device const bfloat* qkv_in [[buffer(0)]],
                                device const bfloat* conv_w [[buffer(1)]],
                                device bfloat* conv_state [[buffer(2)]],
                                device bfloat* hist [[buffer(3)]],
                                device bfloat* qkv_out [[buffer(4)]],
                                constant ConvSaveArgs& a [[buffer(5)]],
                                uint c [[thread_position_in_grid]]) {
  if (c >= a.C) return;
  const float4 w = float4(*(device const bfloat4*)(conv_w + c * 4u));
  bfloat h0 = conv_state[c * 3u + 0u];
  bfloat h1 = conv_state[c * 3u + 1u];
  bfloat h2 = conv_state[c * 3u + 2u];
  for (uint t = 0u; t < a.rows; ++t) {
    const bfloat xb = qkv_in[uint64_t(t) * a.qkv_stride + c];
    float y = fma(float(xb), w.w, fma(float(h2), w.z, fma(float(h1), w.y, float(h0) * w.x)));
    y = y * m5_sigmoid(y);
    qkv_out[uint64_t(t) * a.C + c] = bfloat(y);
    h0 = h1; h1 = h2; h2 = xb;
    if (t + 1u < a.rows) {
      device bfloat* hs = hist + uint64_t(t) * a.hist_stride + c * 3u;
      hs[0] = h0; hs[1] = h1; hs[2] = h2;
    }
  }
  conv_state[c * 3u + 0u] = h0;
  conv_state[c * 3u + 1u] = h1;
  conv_state[c * 3u + 2u] = h2;
}

struct GdpSaveArgs {
  uint rows, n_heads, num_hh, q_dim, k_dim, qkv_c, db_stride;
  float decay_lower_bound;
  uint64_t hist_stride_f4;
};

// Sequential GDP recurrence saving post-step SSM snapshots for t = 0..rows-2 (bit-identical to m5_gdp_recur).
template <int RPS>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_gdp_recur_save_impl(
    device const bfloat* qkv [[buffer(0)]],
    device const float* db [[buffer(1)]],
    device const float* a_log [[buffer(2)]],
    device const float* dt_bias [[buffer(3)]],
    device float4* ssm [[buffer(4)]],
    device float4* ssm_hist [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    constant GdpSaveArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint vb = tg.x;
  const uint h = tg.y;
  if (h >= a.n_heads) return;
  const uint v_base = vb * uint(4 * RPS) + sg * uint(RPS);
  device float4* sh = ssm + uint64_t(h) * 64u * 32u;

  float4 S[RPS];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RPS; ++r) S[r] = sh[(v_base + uint(r)) * 32u + lane];

  const float neg_exp_a = -metal::exp(a_log[h]);
  const float bias = dt_bias[h];
  const float q_scale = 0.08838834764831845f;
  const uint out_dim = a.n_heads * 64u;
  const uint num_hh = a.num_hh;

  for (uint t = 0u; t < a.rows; ++t) {
    device const float* dbt = db + uint64_t(t) * a.db_stride;
    const float dec = metal::exp(max(neg_exp_a * m5_softplus(dbt[h] + bias), a.decay_lower_bound));
    #pragma clang loop unroll(full)
    for (int r = 0; r < RPS; ++r) S[r] *= dec;

    device const bfloat* tok = qkv + uint64_t(t) * a.qkv_c;
    device const bfloat4* kh_base = (device const bfloat4*)(tok + a.q_dim + h * num_hh * 128u);
    device const bfloat* vh_base = tok + a.q_dim + a.k_dim + h * num_hh * 64u;
    device const float* bh_base = dbt + a.n_heads + h * num_hh;

    for (uint hh = 0u; hh < num_hh; ++hh) {
      float4 kv = float4(kh_base[hh * 32u + lane]);
      const float inv_kn = metal::rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
      kv *= inv_kn;
      const float beta = m5_sigmoid(bh_base[hh]);
      device const bfloat* vp = vh_base + hh * 64u;
      #pragma clang loop unroll(full)
      for (int r = 0; r < RPS; ++r) {
        const float pred = simd_sum(dot(S[r], kv));
        const float delta = beta * (float(vp[v_base + uint(r)]) - pred);
        S[r] = fma(kv, delta, S[r]);
      }
    }

    device const bfloat4* qp = (device const bfloat4*)(tok + h * 128u);
    float4 qv = float4(qp[lane]);
    qv *= metal::rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * q_scale;
    #pragma clang loop unroll(full)
    for (int r = 0; r < RPS; ++r) {
      const float o = simd_sum(dot(S[r], qv));
      if (lane == 0u) out[uint64_t(t) * out_dim + h * 64u + v_base + uint(r)] = bfloat(o);
    }

    if (t + 1u < a.rows) {
      device float4* hs = ssm_hist + uint64_t(t) * a.hist_stride_f4 + uint64_t(h) * 64u * 32u;
      #pragma clang loop unroll(full)
      for (int r = 0; r < RPS; ++r) hs[(v_base + uint(r)) * 32u + lane] = S[r];
    }
  }

  #pragma clang loop unroll(full)
  for (int r = 0; r < RPS; ++r) sh[(v_base + uint(r)) * 32u + lane] = S[r];
}

template [[host_name("m5_gdp_recur_r4_save")]] kernel void m5_gdp_recur_save_impl<4>(
    device const bfloat*, device const float*, device const float*, device const float*,
    device float4*, device float4*, device bfloat*, constant GdpSaveArgs&, uint2, uint, uint);
template [[host_name("m5_gdp_recur_r2_save")]] kernel void m5_gdp_recur_save_impl<2>(
    device const bfloat*, device const float*, device const float*, device const float*,
    device float4*, device float4*, device bfloat*, constant GdpSaveArgs&, uint2, uint, uint);

struct GdpGatedArgs {
  uint rows, n_heads, num_hh, q_dim, k_dim, qkv_c, qkv_stride, gate_off, db_stride;
  float decay_lower_bound, eps;
  uint _pad;
  uint64_t hist_stride_f4;
};

// Fused GDP recurrence + gated RMSNorm for non-MoE GDP blocks (eliminates rmsnorm_gated dispatch & barrier). 1 TG.
template <bool SAVE_HIST>
[[kernel, max_total_threads_per_threadgroup(256)]] void m5_gdp_recur_gated_impl(
    device const bfloat* qkv [[buffer(0)]],
    device const float* db [[buffer(1)]],
    device const float* a_log [[buffer(2)]],
    device const float* dt_bias [[buffer(3)]],
    device float4* ssm [[buffer(4)]],
    device float4* ssm_hist [[buffer(5)]],
    device const bfloat2* qkv_in [[buffer(6)]],
    device const bfloat2* o_norm [[buffer(7)]],
    device bfloat2* out [[buffer(8)]],
    device float* out_xsum [[buffer(9)]],
    constant GdpGatedArgs& a [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int RPS = 8;
  const uint h = tg.y;
  if (h >= a.n_heads) return;
  const uint v_base = sg * uint(RPS);
  device float4* sh = ssm + uint64_t(h) * 64u * 32u;

  float4 S[RPS];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RPS; ++r) S[r] = sh[(v_base + uint(r)) * 32u + lane];

  const float neg_exp_a = -metal::exp(a_log[h]);
  const float bias = dt_bias[h];
  const float q_scale = 0.08838834764831845f;
  const uint out_d2 = a.n_heads * 32u;
  const uint num_hh = a.num_hh;
  threadgroup float ov[64];

  for (uint t = 0u; t < a.rows; ++t) {
    device const float* dbt = db + uint64_t(t) * a.db_stride;
    const float dec = metal::exp(max(neg_exp_a * m5_softplus(dbt[h] + bias), a.decay_lower_bound));
    #pragma clang loop unroll(full)
    for (int r = 0; r < RPS; ++r) S[r] *= dec;

    device const bfloat* tok = qkv + uint64_t(t) * a.qkv_c;
    device const bfloat4* kh_base = (device const bfloat4*)(tok + a.q_dim + h * num_hh * 128u);
    device const bfloat* vh_base = tok + a.q_dim + a.k_dim + h * num_hh * 64u;
    device const float* bh_base = dbt + a.n_heads + h * num_hh;

    for (uint hh = 0u; hh < num_hh; ++hh) {
      float4 kv = float4(kh_base[hh * 32u + lane]);
      kv *= metal::rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
      const float beta = m5_sigmoid(bh_base[hh]);
      device const bfloat* vp = vh_base + hh * 64u;
      #pragma clang loop unroll(full)
      for (int r = 0; r < RPS; ++r) {
        const float pred = simd_sum(dot(S[r], kv));
        const float delta = beta * (float(vp[v_base + uint(r)]) - pred);
        S[r] = fma(kv, delta, S[r]);
      }
    }

    device const bfloat4* qp = (device const bfloat4*)(tok + h * 128u);
    float4 qv = float4(qp[lane]);
    qv *= metal::rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * q_scale;
    #pragma clang loop unroll(full)
    for (int r = 0; r < RPS; ++r) {
      const float o = simd_sum(dot(S[r], qv));
      if (lane == 0u) ov[v_base + uint(r)] = float(bfloat(o));
    }

    if (SAVE_HIST && t + 1u < a.rows) {
      device float4* hs = ssm_hist + uint64_t(t) * a.hist_stride_f4 + uint64_t(h) * 64u * 32u;
      #pragma clang loop unroll(full)
      for (int r = 0; r < RPS; ++r) hs[(v_base + uint(r)) * 32u + lane] = S[r];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint idx = h * 32u + lane;
      const float2 xv = float2(ov[lane * 2u], ov[lane * 2u + 1u]);
      const float2 gv = float2(qkv_in[uint64_t(t) * (a.qkv_stride >> 1u) + (a.gate_off >> 1u) + idx]);
      const float2 u = float2(xv.x * gv.x * m5_sigmoid(gv.x), xv.y * gv.y * m5_sigmoid(gv.y));
      const float inv = metal::rsqrt(simd_sum(dot(u, u)) / 64.0f + a.eps);
      const bfloat2 outv = bfloat2(u * inv * float2(o_norm[idx]));
      out[uint64_t(t) * out_d2 + idx] = outv;
      if (t < 16u) {
        float s32 = float(outv.x) + float(outv.y);
        s32 += simd_shuffle_xor(s32, 1);
        s32 += simd_shuffle_xor(s32, 2);
        s32 += simd_shuffle_xor(s32, 4);
        s32 += simd_shuffle_xor(s32, 8);
        if ((lane & 15u) == 0u) out_xsum[(h * 2u + (lane >> 4u)) * 16u + t] = s32;
      }
    }
    if (t + 1u < a.rows) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma clang loop unroll(full)
  for (int r = 0; r < RPS; ++r) sh[(v_base + uint(r)) * 32u + lane] = S[r];
}

template [[host_name("m5_gdp_recur_gated")]] kernel void m5_gdp_recur_gated_impl<false>(
    device const bfloat*, device const float*, device const float*, device const float*,
    device float4*, device float4*, device const bfloat2*, device const bfloat2*, device bfloat2*,
    device float*, constant GdpGatedArgs&, uint2, uint, uint);
template [[host_name("m5_gdp_recur_gated_save")]] kernel void m5_gdp_recur_gated_impl<true>(
    device const bfloat*, device const float*, device const float*, device const float*,
    device float4*, device float4*, device const bfloat2*, device const bfloat2*, device bfloat2*,
    device float*, constant GdpGatedArgs&, uint2, uint, uint);

