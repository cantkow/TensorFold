// Mistral 5 (NemoChonk) Metal kernels: wide residual, BF16 MV/MMA, MXFP4 experts,
// Gated DeltaProduct (GDP) linear attention, and DSA sparse MQA (NoPE).
#include <metal_stdlib>
using namespace metal;

inline float m5_sigmoid(float x) {
  return 1.0f / (1.0f + precise::exp(-x));
}

inline float m5_softplus(float x) {
  return x > 20.0f ? x : (x < -20.0f ? precise::exp(x) : precise::log(1.0f + precise::exp(x)));
}

inline float m5_clamped_relu2(float x, float scale) {
  if (x <= 0.0f) return 0.0f;
  float c = float(bfloat(scale * precise::tanh(x / scale)));
  return c * c;
}

inline float4 m5_bf16x4(uint2 w) {
  return float4(float2(as_type<bfloat2>(w.x)), float2(as_type<bfloat2>(w.y)));
}

// Two E2M1 codes of a byte as half2 scaled by 2^-14, low nibble first.
inline float2 m5_fp4_pair(uint b) {
  const uint mags = ((b & 0x77u) * 0x00200200u) & 0x0E000E00u;
  const uint signs = ((b & 0x88u) * 0x01001000u) & 0x80008000u;
  return float2(as_type<half2>(mags | signs));
}

// E8M0 scale 2^(e-127) * 2^14 (undoing m5_fp4_pair's 2^-14 scale).
inline float m5_e8m0(uchar e) {
  return e == 255u ? NAN : as_type<float>((uint(e) + 14u) << 23);
}

// --- Embedding & 3-stream wide residual ---

struct EmbedArgs {
  uint rows, D;
};

kernel void m5_embed_wide(device const uint* ids [[buffer(0)]],
                          device const uint4* emb [[buffer(1)]],
                          device uint4* streams [[buffer(2)]],
                          constant EmbedArgs& a [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
  const uint d8 = a.D / 8;
  const uint c = gid.x, r = gid.y;
  if (c >= d8 || r >= a.rows) return;
  const uint4 v = emb[uint64_t(ids[r]) * d8 + c];
  const uint64_t base = uint64_t(r) * 3 * d8;
  streams[base + c] = v;
  streams[base + d8 + c] = v;
  streams[base + 2 * d8 + c] = v;
}

struct WideReadArgs {
  uint rows, D;
  float r0, r1, r2, eps;
};

// One threadgroup of 256 threads per row (D <= 8192, D % 8 == 0).
kernel void m5_wide_read_norm(device const bfloat* streams [[buffer(0)]],
                              device const bfloat* weight [[buffer(1)]],
                              device bfloat* out [[buffer(2)]],
                              constant WideReadArgs& a [[buffer(3)]],
                              uint r [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  const float f0 = float(bfloat(a.r0));
  const float f1 = float(bfloat(a.r1));
  const float f2 = float(bfloat(a.r2));
  const uint64_t sbase = uint64_t(r) * 3 * a.D;
  device const bfloat* s0 = streams + sbase;
  device const bfloat* s1 = streams + sbase + a.D;
  device const bfloat* s2 = streams + sbase + 2 * a.D;
  device bfloat* dst = out + uint64_t(r) * a.D;

  float sum2 = 0.0f;
  for (uint d = tid; d < a.D; d += 256) {
    float mix = fma(f2, float(s2[d]), fma(f1, float(s1[d]), f0 * float(s0[d])));
    float x = float(bfloat(mix));
    dst[d] = bfloat(x);
    sum2 = fma(x, x, sum2);
  }
  threadgroup float sg_sum[8];
  float ss = simd_sum(sum2);
  if (lane == 0) sg_sum[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (int i = 0; i < 8; ++i) total += sg_sum[i];
  const float inv = precise::rsqrt(total / float(a.D) + a.eps);
  for (uint d = tid; d < a.D; d += 256) {
    dst[d] = bfloat(float(dst[d]) * inv * float(weight[d]));
  }
}

struct WideWriteArgs {
  uint rows, D, has_extra;
  float w0, w1, w2;
  float t0, t1, t2;
};

kernel void m5_wide_write(device bfloat* streams [[buffer(0)]],
                          device const bfloat* upd [[buffer(1)]],
                          device const bfloat* extra [[buffer(2)]],
                          constant WideWriteArgs& a [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
  const uint d = gid.x, r = gid.y;
  if (d >= a.D || r >= a.rows) return;
  float u = float(upd[uint64_t(r) * a.D + d]);
  if (a.has_extra) u += float(extra[uint64_t(r) * a.D + d]);
  const uint64_t base = uint64_t(r) * 3 * a.D + d;
  streams[base] = bfloat(fma(u, a.w0, float(streams[base]) * a.t0));
  streams[base + a.D] = bfloat(fma(u, a.w1, float(streams[base + a.D]) * a.t1));
  streams[base + 2 * a.D] = bfloat(fma(u, a.w2, float(streams[base + 2 * a.D]) * a.t2));
}

// --- LayerNorm (used by DSA indexer q_input_norm and k_norm) ---

struct LnArgs {
  uint rows, D, x_stride, y_stride;
  float eps;
};

kernel void m5_layernorm(device const bfloat* X [[buffer(0)]],
                         device const bfloat* W [[buffer(1)]],
                         device const bfloat* B [[buffer(2)]],
                         device bfloat* Y [[buffer(3)]],
                         constant LnArgs& a [[buffer(4)]],
                         uint r [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint nt [[threads_per_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  device const bfloat* xr = X + uint64_t(r) * a.x_stride;
  device bfloat* yr = Y + uint64_t(r) * a.y_stride;
  float s = 0.0f;
  for (uint d = tid; d < a.D; d += nt) s += float(xr[d]);
  threadgroup float tgs[8];
  const uint nsg = nt / 32;
  float ss = simd_sum(s);
  if (lane == 0) tgs[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mean = 0.0f;
  for (uint i = 0; i < nsg; ++i) mean += tgs[i];
  mean /= float(a.D);

  float v = 0.0f;
  for (uint d = tid; d < a.D; d += nt) {
    float diff = float(xr[d]) - mean;
    v = fma(diff, diff, v);
  }
  float sv = simd_sum(v);
  if (lane == 0) tgs[sg] = sv;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float var = 0.0f;
  for (uint i = 0; i < nsg; ++i) var += tgs[i];
  const float inv = precise::rsqrt(var / float(a.D) + a.eps);
  for (uint d = tid; d < a.D; d += nt) {
    yr[d] = bfloat(fma((float(xr[d]) - mean) * inv, float(W[d]), float(B[d])));
  }
}

// --- Dense BF16 linear (row-major 16-byte aligned W[N, K] and X[M, x_stride]) ---

struct LinearArgs {
  uint M, N, K, x_stride, y_stride, flags;
  float clamp_scale;
};

// flags: bit 0 = relu2_clamp, bit 1 = add_to_y
template <typename OutT, int RB>
kernel void m5_bf16_mv_impl(device const uint4* X [[buffer(0)]],
                            device const uint4* W [[buffer(1)]],
                            device OutT* Y [[buffer(2)]],
                            constant LinearArgs& a [[buffer(3)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  // 4 simdgroups = 128 threads, 4 outputs per simdgroup, 8 lanes per output -> 16 outputs per tg.
  const uint c = lane & 7u;
  const uint n = (tg.x * 4u + sg) * 4u + (lane >> 3u);
  const uint r0 = tg.y * uint(RB);
  if (n >= a.N || r0 >= a.M) return;
  const uint k8 = a.K / 8u;
  const uint xs8 = a.x_stride / 8u;
  device const uint4* wr = W + uint64_t(n) * k8;

  float acc[RB];
  for (int r = 0; r < RB; ++r) acc[r] = 0.0f;

  for (uint b = c; b < k8; b += 8u) {
    const uint4 wq = wr[b];
    const float4 w0 = m5_bf16x4(wq.xy);
    const float4 w1 = m5_bf16x4(wq.zw);
    for (int r = 0; r < RB; ++r) {
      if (r0 + uint(r) >= a.M) break;
      const uint4 xq = X[uint64_t(r0 + uint(r)) * xs8 + b];
      const float4 x0 = m5_bf16x4(xq.xy);
      const float4 x1 = m5_bf16x4(xq.zw);
      acc[r] = fma(x0.x, w0.x, acc[r]);
      acc[r] = fma(x0.y, w0.y, acc[r]);
      acc[r] = fma(x0.z, w0.z, acc[r]);
      acc[r] = fma(x0.w, w0.w, acc[r]);
      acc[r] = fma(x1.x, w1.x, acc[r]);
      acc[r] = fma(x1.y, w1.y, acc[r]);
      acc[r] = fma(x1.z, w1.z, acc[r]);
      acc[r] = fma(x1.w, w1.w, acc[r]);
    }
  }
  const bool do_act = (a.flags & 1u) != 0u;
  const bool do_add = (a.flags & 2u) != 0u;
  for (int r = 0; r < RB; ++r) {
    float v = acc[r];
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 4);
    if (c == 0u && r0 + uint(r) < a.M) {
      if (do_act) v = m5_clamped_relu2(v, a.clamp_scale);
      const uint64_t yi = uint64_t(r0 + uint(r)) * a.y_stride + n;
      Y[yi] = do_add ? OutT(float(Y[yi]) + v) : OutT(v);
    }
  }
}

template [[host_name("m5_bf16_mv_bf16_r1")]] kernel void m5_bf16_mv_impl<bfloat, 1>(
    device const uint4*, device const uint4*, device bfloat*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_bf16_mv_bf16_r4")]] kernel void m5_bf16_mv_impl<bfloat, 4>(
    device const uint4*, device const uint4*, device bfloat*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_bf16_mv_f32_r1")]] kernel void m5_bf16_mv_impl<float, 1>(
    device const uint4*, device const uint4*, device float*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_bf16_mv_f32_r4")]] kernel void m5_bf16_mv_impl<float, 4>(
    device const uint4*, device const uint4*, device float*, constant LinearArgs&, uint2, uint, uint);

// Tiled simdgroup MMA BF16 GEMM: BM=32, BN=64, BK=32, 128 threads (2x2 simdgroups).
// Requires K % 32 == 0, N % 64 == 0, x_stride % 8 == 0.
constant constexpr uint MM_LD = 40;

template <typename OutT>
kernel void m5_bf16_mm_impl(device const uint4* X [[buffer(0)]],
                            device const uint4* W [[buffer(1)]],
                            device OutT* Y [[buffer(2)]],
                            constant LinearArgs& a [[buffer(3)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat xs[2][32 * MM_LD];
  threadgroup bfloat ws[2][64 * MM_LD];
  threadgroup float cs[32 * 64];

  const uint n0 = tg.x * 64u;
  const uint r0 = tg.y * 32u;
  const uint sr = sg >> 1u; // 0..1 -> 16 rows
  const uint sn = sg & 1u;  // 0..1 -> 32 cols
  const uint k8 = a.K / 8u;
  const uint xs8 = a.x_stride / 8u;
  const uint steps = a.K / 32u;

  simdgroup_float8x8 acc[2][4];
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

  auto stage = [&](uint buf, uint step) {
    const uint kb = step * 4u;
    const uint xr = tid >> 2u; // 0..31
    const uint xc = tid & 3u;  // 0..3
    uint4 xv = uint4(0);
    if (r0 + xr < a.M) xv = X[uint64_t(r0 + xr) * xs8 + kb + xc];
    *(threadgroup uint4*)(xs[buf] + xr * MM_LD + xc * 8u) = xv;
    for (uint i = tid; i < 256u; i += 128u) {
      const uint wr = i >> 2u; // 0..63
      const uint wc = i & 3u;  // 0..3
      uint4 wv = uint4(0);
      if (n0 + wr < a.N) wv = W[uint64_t(n0 + wr) * k8 + kb + wc];
      *(threadgroup uint4*)(ws[buf] + wr * MM_LD + wc * 8u) = wv;
    }
  };

  stage(0u, 0u);
  for (uint s = 0; s < steps; ++s) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s + 1u < steps) stage((s + 1u) & 1u, s + 1u);
    const uint b = s & 1u;
    for (uint kk = 0; kk < 4u; ++kk) {
      simdgroup_bfloat8x8 xa[2], wb[4];
      for (int i = 0; i < 2; ++i)
        simdgroup_load(xa[i], xs[b] + (sr * 16u + uint(i) * 8u) * MM_LD + kk * 8u, MM_LD);
      for (int j = 0; j < 4; ++j)
        simdgroup_load(wb[j], ws[b] + (sn * 32u + uint(j) * 8u) * MM_LD + kk * 8u, MM_LD, ulong2(0, 0), true);
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
          simdgroup_multiply_accumulate(acc[i][j], xa[i], wb[j], acc[i][j]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j)
      simdgroup_store(acc[i][j], cs + (sr * 16u + uint(i) * 8u) * 64u + sn * 32u + uint(j) * 8u, 64u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const bool do_act = (a.flags & 1u) != 0u;
  const bool do_add = (a.flags & 2u) != 0u;
  for (uint i = tid; i < 32u * 64u; i += 128u) {
    const uint r = i >> 6u;
    const uint n = i & 63u;
    if (r0 + r < a.M && n0 + n < a.N) {
      float v = cs[i];
      if (do_act) v = m5_clamped_relu2(v, a.clamp_scale);
      const uint64_t yi = uint64_t(r0 + r) * a.y_stride + (n0 + n);
      Y[yi] = do_add ? OutT(float(Y[yi]) + v) : OutT(v);
    }
  }
}

template [[host_name("m5_bf16_mm_bf16")]] kernel void m5_bf16_mm_impl<bfloat>(
    device const uint4*, device const uint4*, device bfloat*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_bf16_mm_f32")]] kernel void m5_bf16_mm_impl<float>(
    device const uint4*, device const uint4*, device float*, constant LinearArgs&, uint2, uint, uint);

// --- Gated DeltaProduct (GDP) linear attention ---

struct ConvArgs {
  uint rows, C, qkv_stride;
};

kernel void m5_conv1d_silu(device const bfloat* qkv_in [[buffer(0)]],
                           device const bfloat* conv_w [[buffer(1)]],
                           device bfloat* conv_state [[buffer(2)]],
                           device bfloat* qkv_out [[buffer(3)]],
                           constant ConvArgs& a [[buffer(4)]],
                           uint c [[thread_position_in_grid]]) {
  if (c >= a.C) return;
  const float w0 = float(conv_w[c * 4u + 0u]);
  const float w1 = float(conv_w[c * 4u + 1u]);
  const float w2 = float(conv_w[c * 4u + 2u]);
  const float w3 = float(conv_w[c * 4u + 3u]);
  bfloat h0 = conv_state[c * 3u + 0u];
  bfloat h1 = conv_state[c * 3u + 1u];
  bfloat h2 = conv_state[c * 3u + 2u];
  for (uint t = 0; t < a.rows; ++t) {
    const bfloat xb = qkv_in[uint64_t(t) * a.qkv_stride + c];
    const float x = float(xb);
    float y = fma(x, w3, fma(float(h2), w2, fma(float(h1), w1, float(h0) * w0)));
    y = y * m5_sigmoid(y);
    qkv_out[uint64_t(t) * a.C + c] = bfloat(y);
    h0 = h1;
    h1 = h2;
    h2 = xb;
  }
  conv_state[c * 3u + 0u] = h0;
  conv_state[c * 3u + 1u] = h1;
  conv_state[c * 3u + 2u] = h2;
}

struct GdpArgs {
  uint rows, n_heads, num_hh, q_dim, k_dim, qkv_c, db_stride;
};

// Fixed head_k_dim=128, head_v_dim=64.
// Grid: (4, n_heads, 1), threads: (128, 1, 1) -> 4 simdgroups per tg, 4 vi rows per sg, 4 ki cols per lane.
kernel void m5_gdp_recur(device const bfloat* qkv [[buffer(0)]],
                         device const float* db [[buffer(1)]],
                         device const float* a_log [[buffer(2)]],
                         device const float* dt_bias [[buffer(3)]],
                         device float* ssm [[buffer(4)]],
                         device bfloat* out [[buffer(5)]],
                         constant GdpArgs& a [[buffer(6)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  const uint vb = tg.x;
  const uint h = tg.y;
  if (h >= a.n_heads) return;
  const uint v_base = vb * 16u + sg * 4u;
  device float* sh = ssm + uint64_t(h) * 64u * 128u;

  float S[4][4];
  for (uint r = 0; r < 4u; ++r) {
    device const float* sr = sh + (v_base + r) * 128u;
    for (uint c = 0; c < 4u; ++c) S[r][c] = sr[lane + c * 32u];
  }

  const float neg_exp_a = -precise::exp(a_log[h]);
  const float bias = dt_bias[h];
  const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)
  const uint out_dim = a.n_heads * 64u;

  for (uint t = 0; t < a.rows; ++t) {
    device const float* dbt = db + uint64_t(t) * a.db_stride;
    const float g = neg_exp_a * m5_softplus(dbt[h] + bias);
    const float dec = precise::exp(g);
    for (uint r = 0; r < 4u; ++r)
      for (uint c = 0; c < 4u; ++c) S[r][c] *= dec;

    device const bfloat* tok = qkv + uint64_t(t) * a.qkv_c;
    device const bfloat* kh_base = tok + a.q_dim + h * a.num_hh * 128u;
    device const bfloat* vh_base = tok + a.q_dim + a.k_dim + h * a.num_hh * 64u;
    device const float* bh_base = dbt + a.n_heads + h * a.num_hh;

    for (uint hh = 0; hh < a.num_hh; ++hh) {
      device const bfloat* kp = kh_base + hh * 128u;
      device const bfloat* vp = vh_base + hh * 64u;
      float kv[4];
      float k2 = 0.0f;
      for (uint c = 0; c < 4u; ++c) {
        kv[c] = float(kp[lane + c * 32u]);
        k2 = fma(kv[c], kv[c], k2);
      }
      const float inv_kn = precise::rsqrt(simd_sum(k2) + 1e-6f);
      for (uint c = 0; c < 4u; ++c) kv[c] *= inv_kn;

      const float beta = m5_sigmoid(bh_base[hh]);
      for (uint r = 0; r < 4u; ++r) {
        float dot = 0.0f;
        for (uint c = 0; c < 4u; ++c) dot = fma(S[r][c], kv[c], dot);
        const float pred = simd_sum(dot);
        const float delta = beta * (float(vp[v_base + r]) - pred);
        for (uint c = 0; c < 4u; ++c) S[r][c] = fma(delta, kv[c], S[r][c]);
      }
    }

    device const bfloat* qp = tok + h * 128u;
    float qv[4];
    float q2 = 0.0f;
    for (uint c = 0; c < 4u; ++c) {
      qv[c] = float(qp[lane + c * 32u]);
      q2 = fma(qv[c], qv[c], q2);
    }
    const float inv_qn = precise::rsqrt(simd_sum(q2) + 1e-6f) * q_scale;
    for (uint c = 0; c < 4u; ++c) qv[c] *= inv_qn;

    for (uint r = 0; r < 4u; ++r) {
      float dot = 0.0f;
      for (uint c = 0; c < 4u; ++c) dot = fma(S[r][c], qv[c], dot);
      const float o = simd_sum(dot);
      if (lane == 0u) out[uint64_t(t) * out_dim + h * 64u + v_base + r] = bfloat(o);
    }
  }

  for (uint r = 0; r < 4u; ++r) {
    device float* sr = sh + (v_base + r) * 128u;
    for (uint c = 0; c < 4u; ++c) sr[lane + c * 32u] = S[r][c];
  }
}

struct GatedNormArgs {
  uint rows, n_heads, qkv_stride, gate_off;
  float eps;
};

// RMSNormGated(norm_before_gate=False, activation="silu", group_size=64).
// Grid: (n_heads, rows, 1), threads: (64, 1, 1).
kernel void m5_rmsnorm_gated(device bfloat* x [[buffer(0)]],
                             device const bfloat* qkv_in [[buffer(1)]],
                             device const bfloat* w [[buffer(2)]],
                             constant GatedNormArgs& a [[buffer(3)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x, r = tg.y;
  if (h >= a.n_heads || r >= a.rows) return;
  const uint out_dim = a.n_heads * 64u;
  const uint idx = h * 64u + tid;
  const float xv = float(x[uint64_t(r) * out_dim + idx]);
  const float gv = float(qkv_in[uint64_t(r) * a.qkv_stride + a.gate_off + idx]);
  const float u = xv * (gv * m5_sigmoid(gv));
  threadgroup float tgs[2];
  float ss = simd_sum(u * u);
  if (lane == 0u) tgs[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = precise::rsqrt((tgs[0] + tgs[1]) / 64.0f + a.eps);
  x[uint64_t(r) * out_dim + idx] = bfloat(u * inv * float(w[idx]));
}

// --- DSA sparse MQA (NoPE, n_kv_heads=1, head_dim=256, index_n_heads=4, index_head_dim=128) ---

struct KvStoreArgs {
  uint rows, pos, qkv_stride, q_dim;
};

kernel void m5_kv_store(device const bfloat* qkv [[buffer(0)]],
                        device const bfloat* ik [[buffer(1)]],
                        device bfloat* k_cache [[buffer(2)]],
                        device bfloat* v_cache [[buffer(3)]],
                        device bfloat* ik_cache [[buffer(4)]],
                        constant KvStoreArgs& a [[buffer(5)]],
                        uint2 gid [[thread_position_in_grid]]) {
  const uint d = gid.x, r = gid.y;
  if (d >= 256u || r >= a.rows) return;
  const uint64_t src = uint64_t(r) * a.qkv_stride + a.q_dim;
  const uint64_t dst = uint64_t(a.pos + r) * 256u + d;
  k_cache[dst] = qkv[src + d];
  v_cache[dst] = qkv[src + 256u + d];
  if (d < 128u) ik_cache[uint64_t(a.pos + r) * 128u + d] = ik[uint64_t(r) * 128u + d];
}

struct DsaScoreArgs {
  uint rows, pos, row_off, stride;
};

// Grid: (ceil(max_kv / 4), batch_rows, 1), threads: (128, 1, 1) -> 1 simdgroup (32 lanes) per key j.
kernel void m5_dsa_scores(device const bfloat* iq [[buffer(0)]],
                          device const float* iw [[buffer(1)]],
                          device const bfloat* ik_cache [[buffer(2)]],
                          device uint* scores_u [[buffer(3)]],
                          constant DsaScoreArgs& a [[buffer(4)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  const uint j = tg.x * 4u + sg;
  const uint br = tg.y;
  const uint r = a.row_off + br;
  if (br >= a.rows) return;
  const uint kv_len = a.pos + r + 1u;
  if (j >= kv_len) return;

  device const bfloat* kp = ik_cache + uint64_t(j) * 128u;
  float kv[4];
  for (uint c = 0; c < 4u; ++c) kv[c] = float(kp[lane + c * 32u]);

  const float w_scale = 0.04419417382415922f; // 1 / sqrt(128 * 4)
  float total = 0.0f;
  for (uint h = 0; h < 4u; ++h) {
    device const bfloat* qp = iq + (uint64_t(r) * 4u + h) * 128u;
    float dot = 0.0f;
    for (uint c = 0; c < 4u; ++c) dot = fma(float(qp[lane + c * 32u]), kv[c], dot);
    const float ds = simd_sum(dot);
    total = fma(iw[uint64_t(r) * 4u + h] * w_scale, max(0.0f, ds), total);
  }
  if (lane == 0u) {
    uint u = as_type<uint>(isnan(total) ? -INFINITY : total);
    u = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    scores_u[uint64_t(br) * a.stride + j] = u;
  }
}

struct DsaTopkArgs {
  uint rows, pos, row_off, stride, topk;
};

// Exact 4-pass 256-bin radix select per row. Grid: (batch_rows, 1, 1), threads: (256, 1, 1).
kernel void m5_dsa_topk(device const uint* scores_u [[buffer(0)]],
                        device uint* out_idx [[buffer(1)]],
                        constant DsaTopkArgs& a [[buffer(2)]],
                        uint br [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
  if (br >= a.rows) return;
  const uint r = a.row_off + br;
  const uint kv_len = a.pos + r + 1u;
  if (kv_len <= a.topk) return;
  device const uint* su = scores_u + uint64_t(br) * a.stride;
  device uint* dst = out_idx + uint64_t(r) * a.topk;

  threadgroup atomic_uint hist[256];
  threadgroup uint prefix[256];
  threadgroup uint chosen_prefix;
  threadgroup uint chosen_rem;
  threadgroup atomic_uint write_gt;
  threadgroup atomic_uint write_eq;

  if (tid == 0u) {
    chosen_prefix = 0u;
    chosen_rem = a.topk;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int pass = 0; pass < 4; ++pass) {
    const uint shift = uint(24 - pass * 8);
    const uint mask = pass == 0 ? 0u : (~0u << (shift + 8u));
    const uint pref = chosen_prefix;
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < kv_len; j += 256u) {
      const uint u = su[j];
      if ((u & mask) == pref) {
        atomic_fetch_add_explicit(&hist[(u >> shift) & 255u], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      uint rem = chosen_rem;
      for (int b = 255; b >= 0; --b) {
        const uint cnt = atomic_load_explicit(&hist[b], memory_order_relaxed);
        if (cnt >= rem) {
          chosen_prefix = pref | (uint(b) << shift);
          chosen_rem = rem;
          break;
        }
        rem -= cnt;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint thresh = chosen_prefix;
  if (tid == 0u) {
    atomic_store_explicit(&write_gt, 0u, memory_order_relaxed);
    atomic_store_explicit(&write_eq, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = tid; j < kv_len; j += 256u) {
    if (su[j] > thresh) {
      const uint p = atomic_fetch_add_explicit(&write_gt, 1u, memory_order_relaxed);
      if (p < a.topk) dst[p] = j;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n_gt = atomic_load_explicit(&write_gt, memory_order_relaxed);
  for (uint j = tid; j < kv_len; j += 256u) {
    if (su[j] == thresh) {
      const uint p = n_gt + atomic_fetch_add_explicit(&write_eq, 1u, memory_order_relaxed);
      if (p < a.topk) dst[p] = j;
    }
  }
  (void)prefix;
}

struct MqaArgs {
  uint rows, pos, n_heads, qkv_stride, topk, splits;
  float scale;
};

// Prefill & general MQA: grid (n_heads, rows, 1), threads (256, 1, 1) -> 1 thread per head_dim=256.
kernel void m5_mqa_attn(device const bfloat* qkv [[buffer(0)]],
                        device const bfloat* k_cache [[buffer(1)]],
                        device const bfloat* v_cache [[buffer(2)]],
                        device const uint* topk_idx [[buffer(3)]],
                        device bfloat* out [[buffer(4)]],
                        constant MqaArgs& a [[buffer(5)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x, r = tg.y;
  if (h >= a.n_heads || r >= a.rows) return;
  const uint kv_len = a.pos + r + 1u;
  const bool sparse = kv_len > a.topk;
  const uint n_keys = sparse ? a.topk : kv_len;
  const float qv = float(qkv[uint64_t(r) * a.qkv_stride + h * 256u + tid]) * a.scale;
  device const uint* idx = sparse ? (topk_idx + uint64_t(r) * a.topk) : nullptr;

  float m = -INFINITY;
  float l = 0.0f;
  float acc = 0.0f;
  threadgroup float tgs[8];

  for (uint i = 0; i < n_keys; ++i) {
    const uint j = sparse ? idx[i] : i;
    const float kv = float(k_cache[uint64_t(j) * 256u + tid]);
    float ds = simd_sum(qv * kv);
    if (lane == 0u) tgs[sg] = ds;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float score = 0.0f;
    for (int s = 0; s < 8; ++s) score += tgs[s];
    const float nm = max(m, score);
    const float alpha = m == -INFINITY ? 0.0f : precise::exp(m - nm);
    const float p = precise::exp(score - nm);
    l = fma(l, alpha, p);
    acc = fma(acc, alpha, p * float(v_cache[uint64_t(j) * 256u + tid]));
    m = nm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  out[uint64_t(r) * (a.n_heads * 256u) + h * 256u + tid] = bfloat(l > 0.0f ? acc / l : 0.0f);
}

// Split-K decode MQA for rows==1: grid (n_heads, splits, 1), threads (256, 1, 1).
kernel void m5_mqa_split(device const bfloat* qkv [[buffer(0)]],
                         device const bfloat* k_cache [[buffer(1)]],
                         device const bfloat* v_cache [[buffer(2)]],
                         device const uint* topk_idx [[buffer(3)]],
                         device float* part_o [[buffer(4)]],
                         device float* part_ml [[buffer(5)]],
                         constant MqaArgs& a [[buffer(6)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x, sp = tg.y;
  if (h >= a.n_heads || sp >= a.splits) return;
  const uint kv_len = a.pos + 1u;
  const bool sparse = kv_len > a.topk;
  const uint n_keys = sparse ? a.topk : kv_len;
  const uint chunk = (n_keys + a.splits - 1u) / a.splits;
  const uint start = sp * chunk;
  const uint end = min(n_keys, start + chunk);

  const float qv = float(qkv[h * 256u + tid]) * a.scale;
  float m = -INFINITY;
  float l = 0.0f;
  float acc = 0.0f;
  threadgroup float tgs[8];

  for (uint i = start; i < end; ++i) {
    const uint j = sparse ? topk_idx[i] : i;
    const float kv = float(k_cache[uint64_t(j) * 256u + tid]);
    float ds = simd_sum(qv * kv);
    if (lane == 0u) tgs[sg] = ds;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float score = 0.0f;
    for (int s = 0; s < 8; ++s) score += tgs[s];
    const float nm = max(m, score);
    const float alpha = m == -INFINITY ? 0.0f : precise::exp(m - nm);
    const float p = precise::exp(score - nm);
    l = fma(l, alpha, p);
    acc = fma(acc, alpha, p * float(v_cache[uint64_t(j) * 256u + tid]));
    m = nm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint slot = h * a.splits + sp;
  part_o[uint64_t(slot) * 256u + tid] = acc;
  if (tid == 0u) {
    part_ml[slot * 2u] = m;
    part_ml[slot * 2u + 1u] = l;
  }
}

kernel void m5_mqa_merge(device const float* part_o [[buffer(0)]],
                         device const float* part_ml [[buffer(1)]],
                         device bfloat* out [[buffer(2)]],
                         constant MqaArgs& a [[buffer(3)]],
                         uint h [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
  if (h >= a.n_heads) return;
  float gm = -INFINITY;
  for (uint sp = 0; sp < a.splits; ++sp) {
    gm = max(gm, part_ml[(h * a.splits + sp) * 2u]);
  }
  float gl = 0.0f;
  float go = 0.0f;
  if (gm > -INFINITY) {
    for (uint sp = 0; sp < a.splits; ++sp) {
      const uint slot = h * a.splits + sp;
      const float m = part_ml[slot * 2u];
      const float l = part_ml[slot * 2u + 1u];
      if (l > 0.0f) {
        const float s = precise::exp(m - gm);
        gl = fma(l, s, gl);
        go = fma(part_o[uint64_t(slot) * 256u + tid], s, go);
      }
    }
  }
  out[h * 256u + tid] = bfloat(gl > 0.0f ? go / gl : 0.0f);
}

// --- MoE routing, MXFP4 experts (w1 clamped_relu2, w2 linear), and combine+RMSNorm ---

struct RouteArgs {
  uint rows, E, topk;
  float routed_scale;
};

// Score-space sigmoid + bias top-k routing (E <= 1024, lower index wins ties).
// Grid: (rows, 1, 1), threads: (512, 1, 1).
kernel void m5_route_topk(device const float* logits [[buffer(0)]],
                          device const float* bias [[buffer(1)]],
                          device uint* out_ids [[buffer(2)]],
                          device float* out_w [[buffer(3)]],
                          constant RouteArgs& a [[buffer(4)]],
                          uint r [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
  if (r >= a.rows) return;
  threadgroup uint64_t keys[1024];
  threadgroup float scores[1024];
  device const float* lr = logits + uint64_t(r) * a.E;
  for (uint e = tid; e < 1024u; e += 512u) {
    if (e < a.E) {
      const float sc = m5_sigmoid(lr[e]);
      scores[e] = sc;
      const float k = sc + bias[e];
      uint u = as_type<uint>(isnan(k) ? INFINITY : k);
      u = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
      keys[e] = (uint64_t(u) << 32) | uint64_t(1023u - e);
    } else {
      keys[e] = 0ull;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float sum = 0.0f;
    uint picked[32];
    for (uint k = 0; k < a.topk; ++k) {
      uint64_t best = 0ull;
      uint best_e = 0u;
      for (uint e = 0; e < a.E; ++e) {
        if (keys[e] > best) {
          best = keys[e];
          best_e = e;
        }
      }
      keys[best_e] = 0ull;
      picked[k] = best_e;
      sum += scores[best_e];
    }
    const float inv = sum > 0.0f ? (a.routed_scale / sum) : 0.0f;
    for (uint k = 0; k < a.topk; ++k) {
      out_ids[uint64_t(r) * a.topk + k] = picked[k];
      out_w[uint64_t(r) * a.topk + k] = scores[picked[k]] * inv;
    }
  }
}

struct PlanArgs {
  uint pairs, E;
};

// Group (row, k) pairs by expert id for batched MXFP4 reads. Grid: (1,1,1), threads: (512,1,1).
kernel void m5_route_plan(device const uint* ids [[buffer(0)]],
                          device uint* slots [[buffer(1)]],
                          device uint* nslots [[buffer(2)]],
                          device uint* pairs [[buffer(3)]],
                          device uint* where [[buffer(4)]],
                          constant PlanArgs& a [[buffer(5)]],
                          uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint count[1024];
  threadgroup atomic_uint cursor[1024];
  threadgroup uint start[1024];
  for (uint e = tid; e < a.E; e += 512u) {
    atomic_store_explicit(&count[e], 0u, memory_order_relaxed);
    atomic_store_explicit(&cursor[e], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = tid; p < a.pairs; p += 512u) {
    atomic_fetch_add_explicit(&count[ids[p]], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint acc = 0u;
    uint ns = 0u;
    for (uint e = 0; e < a.E; ++e) {
      const uint c = atomic_load_explicit(&count[e], memory_order_relaxed);
      start[e] = acc;
      if (c > 0u) {
        slots[ns * 3u + 0u] = e;
        slots[ns * 3u + 1u] = acc;
        slots[ns * 3u + 2u] = c;
        ns += 1u;
      }
      acc += c;
    }
    nslots[0] = ns;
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

// Decode M=1 MXFP4 matvec: grid (ceil(N/16), topk, 1), threads (128, 1, 1).
// W_q is [E, N, K/2] (uint4 aligned), W_s is [E, N, K/32] (uchar).
template <bool ACT, bool BY_PAIR_IN>
kernel void m5_mxfp4_mv1_impl(device const uint4* X [[buffer(0)]],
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
  const uint ng = a.K / 32u; // 16 bytes (1 uint4) per group of 32 FP4
  device const uint4* wqp = Wq + (uint64_t(e) * a.N + n) * ng;
  device const uchar* wsp = Ws + (uint64_t(e) * a.N + n) * ng;
  device const uint4* xp = BY_PAIR_IN ? (X + uint64_t(k_idx) * (a.K / 8u)) : X;

  float acc = 0.0f;
  for (uint g = c; g < ng; g += 8u) {
    const uint4 q = wqp[g];
    const float sc = m5_e8m0(wsp[g]);
    float p = 0.0f;
    for (int w = 0; w < 4; ++w) {
      const uint word = q[w];
      const uint4 xv = xp[g * 4u + uint(w)];
      const float4 x0 = m5_bf16x4(xv.xy);
      const float4 x1 = m5_bf16x4(xv.zw);
      const float2 f0 = m5_fp4_pair(word & 0xFFu);
      const float2 f1 = m5_fp4_pair((word >> 8) & 0xFFu);
      const float2 f2 = m5_fp4_pair((word >> 16) & 0xFFu);
      const float2 f3 = m5_fp4_pair((word >> 24) & 0xFFu);
      p = fma(x0.x, f0.x, p);
      p = fma(x0.y, f0.y, p);
      p = fma(x0.z, f1.x, p);
      p = fma(x0.w, f1.y, p);
      p = fma(x1.x, f2.x, p);
      p = fma(x1.y, f2.y, p);
      p = fma(x1.z, f3.x, p);
      p = fma(x1.w, f3.y, p);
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

// Grouped MXFP4 for prefill (M >= 2): grid (ceil(N/16), E, 1), threads (128, 1, 1).
// RP=4 for w1 (K=768 -> 6 KB tg), RP=2 for w2 (K=4096 -> 16 KB tg).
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

  threadgroup uint4 xs[RP * (BY_PAIR_IN ? 512 : 96)]; // 4096/8=512, 768/8=96

  for (uint r0 = 0; r0 < count; r0 += uint(RP)) {
    const uint rn = min(uint(RP), count - r0);
    for (uint r = 0; r < rn; ++r) {
      const uint src_row = BY_PAIR_IN ? (first + r0 + r) : (pairs[first + r0 + r] / a.topk);
      device const uint4* src = X + uint64_t(src_row) * k8;
      for (uint i = tid; i < k8; i += 128u) xs[r * k8 + i] = src[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[RP];
    for (int r = 0; r < RP; ++r) acc[r] = 0.0f;
    if (live) {
      for (uint g = c; g < ng; g += 8u) {
        const uint4 q = wqp[g];
        const float sc = m5_e8m0(wsp[g]);
        float p[RP];
        for (int r = 0; r < RP; ++r) p[r] = 0.0f;
        for (int w = 0; w < 4; ++w) {
          const uint word = q[w];
          const float2 f0 = m5_fp4_pair(word & 0xFFu);
          const float2 f1 = m5_fp4_pair((word >> 8) & 0xFFu);
          const float2 f2 = m5_fp4_pair((word >> 16) & 0xFFu);
          const float2 f3 = m5_fp4_pair((word >> 24) & 0xFFu);
          for (int r = 0; r < RP; ++r) {
            if (uint(r) >= rn) break;
            const uint4 xv = xs[uint(r) * k8 + g * 4u + uint(w)];
            const float4 x0 = m5_bf16x4(xv.xy);
            const float4 x1 = m5_bf16x4(xv.zw);
            p[r] = fma(x0.x, f0.x, p[r]);
            p[r] = fma(x0.y, f0.y, p[r]);
            p[r] = fma(x0.z, f1.x, p[r]);
            p[r] = fma(x0.w, f1.y, p[r]);
            p[r] = fma(x1.x, f2.x, p[r]);
            p[r] = fma(x1.y, f2.y, p[r]);
            p[r] = fma(x1.z, f3.x, p[r]);
            p[r] = fma(x1.w, f3.y, p[r]);
          }
        }
        for (int r = 0; r < RP; ++r) acc[r] = fma(p[r], sc, acc[r]);
      }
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template [[host_name("m5_mxfp4_grp_w1")]] kernel void m5_mxfp4_grp_impl<true, false, 4>(
    device const uint4*, device const uint4*, device const uchar*, device const uint*,
    device const uint*, device const uint*, device bfloat*, constant Mxfp4Args&, uint2, uint, uint, uint);
template [[host_name("m5_mxfp4_grp_w2")]] kernel void m5_mxfp4_grp_impl<false, true, 2>(
    device const uint4*, device const uint4*, device const uchar*, device const uint*,
    device const uint*, device const uint*, device bfloat*, constant Mxfp4Args&, uint2, uint, uint, uint);

struct CombineArgs {
  uint rows, D, topk, use_where;
  float eps;
};

// Combine routed expert outputs in latent space, round to BF16, then RMSNorm with routed_expert_norm.
// Grid: (rows, 1, 1), threads: (256, 1, 1).
kernel void m5_moe_combine_norm(device const bfloat* z [[buffer(0)]],
                                device const float* w [[buffer(1)]],
                                device const uint* where [[buffer(2)]],
                                device const bfloat* norm_w [[buffer(3)]],
                                device bfloat* out [[buffer(4)]],
                                constant CombineArgs& a [[buffer(5)]],
                                uint r [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  device bfloat* dst = out + uint64_t(r) * a.D;
  float sum2 = 0.0f;
  for (uint d = tid; d < a.D; d += 256u) {
    float s = 0.0f;
    for (uint k = 0; k < a.topk; ++k) {
      const uint p = r * a.topk + k;
      const uint pos = a.use_where ? where[p] : p;
      s = fma(w[p], float(z[uint64_t(pos) * a.D + d]), s);
    }
    const float sb = float(bfloat(s));
    dst[d] = bfloat(sb);
    sum2 = fma(sb, sb, sum2);
  }
  threadgroup float tgs[8];
  float ss = simd_sum(sum2);
  if (lane == 0u) tgs[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (int i = 0; i < 8; ++i) total += tgs[i];
  const float inv = precise::rsqrt(total / float(a.D) + a.eps);
  for (uint d = tid; d < a.D; d += 256u) {
    dst[d] = bfloat(float(dst[d]) * inv * float(norm_w[d]));
  }
}
