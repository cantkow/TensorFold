// Ideogram 4.6 dev DiT MRoPE, timestep conditioning, sandwich norms, and Euler step Metal kernels.
#include <metal_stdlib>
using namespace metal;

inline float id46_dit_bf(float x) { return float(bfloat(x)); }

// Compute cos/sin [L, 128] f32 for Ideogram MRoPE from position_ids [L, 3] i32 and inv_freq [128] f32.
[[kernel, max_total_threads_per_threadgroup(128)]] void id46_build_mrope(
    device const int* pos_ids [[buffer(0)]],
    device const float* inv_freq [[buffer(1)]],
    device float* cos_out [[buffer(2)]],
    device float* sin_out [[buffer(3)]],
    constant uint& L [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint j [[thread_index_in_threadgroup]]) {
  if (r >= L || j >= 128u) return;
  uint axis = 0u;
  if (j < 60u) {
    const uint rem = j % 3u;
    if (rem == 1u) axis = 1u;
    else if (rem == 2u) axis = 2u;
  }
  const float p = float(pos_ids[ulong(r) * 3u + axis]);
  const float ang = p * inv_freq[j];
  float c;
  const float s = metal::precise::sincos(ang, c);
  cos_out[ulong(r) * 128u + j] = c;
  sin_out[ulong(r) * 128u + j] = s;
}

// Ideogram4_6EmbedScalar sinusoidal input [4608] in BF16.
[[kernel, max_total_threads_per_threadgroup(256)]] void id46_t_sinusoidal(
    device bfloat* out [[buffer(0)]],
    constant float& t_scalar [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
  constexpr uint half_dim = 2304u;
  if (i >= half_dim) return;
  const float t_bf = id46_dit_bf(t_scalar);
  const float scaled = 1.0e4f * t_bf;
  const float log_1e4 = metal::precise::log(1.0e4f);
  const float freq = metal::precise::exp(-log_1e4 * (float(i) / float(half_dim - 1u)));
  const float ang = scaled * freq;
  float c;
  const float s = metal::precise::sincos(ang, c);
  out[i] = bfloat(s);
  out[i + half_dim] = bfloat(c);
}

// Modulated tanh on adaln_modulation output [18432]: chunks [scale_msa | gate_msa | scale_mlp | gate_mlp].
[[kernel, max_total_threads_per_threadgroup(256)]] void id46_mod_tanh(
    device bfloat* mod [[buffer(0)]],
    uint c [[thread_position_in_grid]]) {
  if (c >= 4608u) return;
  mod[4608u + c] = bfloat(metal::precise::tanh(float(mod[4608u + c])));
  mod[3u * 4608u + c] = bfloat(metal::precise::tanh(float(mod[3u * 4608u + c])));
}

struct Id46CondBiasArgs {
  uint cond_len;
  uint L;
  uint has_ref;
  uint pad0;
};

// Build static cond_bias[L, 4608] from llm_proj, optional ref_proj, and img/ref indicator embeddings.
[[kernel, max_total_threads_per_threadgroup(288)]] void id46_prepare_cond_bias(
    device const bfloat* llm_proj [[buffer(0)]],
    device const bfloat* ref_proj [[buffer(1)]],
    device const bfloat* img_ind [[buffer(2)]],
    device const bfloat* ref_ind [[buffer(3)]],
    device const int* indicator [[buffer(4)]],
    device bfloat* cond_bias [[buffer(5)]],
    constant Id46CondBiasArgs& a [[buffer(6)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (r >= a.L) return;
  const uint base = tid * 16u;
  const int ind = indicator[r];
  const uint img_idx = (ind == 2) ? 1u : 0u;
  const uint ref_idx = (ind == 5) ? 1u : 0u;

  for (uint g = 0u; g < 4u; ++g) {
    const uint off = base + g * 4u;
    float4 acc = float4(*(device const bfloat4*)(img_ind + ulong(img_idx) * 4608u + off))
               + float4(*(device const bfloat4*)(ref_ind + ulong(ref_idx) * 4608u + off));
    if (ind == 3 && r < a.cond_len) {
      acc += float4(*(device const bfloat4*)(llm_proj + ulong(r) * 4608u + off));
    } else if (ind == 5 && a.has_ref != 0u && r < a.cond_len) {
      acc += float4(*(device const bfloat4*)(ref_proj + ulong(r) * 4608u + off));
    }
    *(device bfloat4*)(cond_bias + ulong(r) * 4608u + off) = bfloat4(acc);
  }
}

struct Id46PackZArgs {
  uint cond_len;
  uint L;
};

// Convert F32 latent [n_tok, 128] -> packed BF16 [L, 128].
[[kernel, max_total_threads_per_threadgroup(128)]] void id46_pack_z_bf16(
    device const float* z_f32 [[buffer(0)]],
    device bfloat* x_bf16 [[buffer(1)]],
    constant Id46PackZArgs& a [[buffer(2)]],
    uint r [[threadgroup_position_in_grid]],
    uint c [[thread_index_in_threadgroup]]) {
  if (r >= a.L || c >= 128u) return;
  x_bf16[ulong(r) * 128u + c] = (r < a.cond_len) ? bfloat(0.0f) : bfloat(z_f32[ulong(r - a.cond_len) * 128u + c]);
}

// Combine H = cond_bias + (r >= cond_len ? Xproj : 0) for width=4608.
[[kernel, max_total_threads_per_threadgroup(288)]] void id46_combine_step_input(
    device const bfloat* Xproj [[buffer(0)]],
    device const bfloat* CondBias [[buffer(1)]],
    device bfloat* H [[buffer(2)]],
    constant Id46PackZArgs& a [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (r >= a.L) return;
  const uint base = tid * 16u;
  const ulong row_off = ulong(r) * 4608u + base;
  for (uint g = 0u; g < 4u; ++g) {
    const uint off = g * 4u;
    const bfloat4 cv = *(device const bfloat4*)(CondBias + row_off + off);
    if (r < a.cond_len) {
      *(device bfloat4*)(H + row_off + off) = cv;
    } else {
      const bfloat4 xv = *(device const bfloat4*)(Xproj + row_off + off);
      *(device bfloat4*)(H + row_off + off) = bfloat4(float4(xv) + float4(cv));
    }
  }
}

struct Id46ModNormArgs {
  uint rows;
  float eps;
  uint has_next;
  uint pad0;
};

// Pre-Attn modulated RMSNorm: Y = bf16(bf16(bf16(X * inv) * W) * (1 + S)), width=4608.
[[kernel, max_total_threads_per_threadgroup(288)]] void id46_mod_rmsnorm(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant Id46ModNormArgs& a [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  threadgroup float part[9];
  const uint base = tid * 16u;
  device const bfloat* xr = X + ulong(r) * 4608u + base;
  device bfloat* yr = Y + ulong(r) * 4608u + base;

  float xs[16];
  float ss = 0.0f;
  for (uint g = 0u; g < 4u; ++g) {
    const bfloat4 v = *(device const bfloat4*)(xr + g * 4u);
    for (uint j = 0u; j < 4u; ++j) {
      const float f = float(v[j]);
      xs[g * 4u + j] = f;
      ss += f * f;
    }
  }
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint w = 0u; w < 9u; ++w) tot += part[w];
  const float inv = metal::precise::rsqrt(tot / 4608.0f + a.eps);

  for (uint g = 0u; g < 4u; ++g) {
    const bfloat4 wv = *(device const bfloat4*)(W + base + g * 4u);
    const bfloat4 sv = *(device const bfloat4*)(S + base + g * 4u);
    bfloat4 out;
    for (uint j = 0u; j < 4u; ++j) {
      const float n0 = id46_dit_bf(xs[g * 4u + j] * inv) * float(wv[j]);
      out[j] = bfloat(id46_dit_bf(n0) * (1.0f + float(sv[j])));
    }
    *(device bfloat4*)(yr + g * 4u) = out;
  }
}

// Sandwich Post-Op (X += G * rms_norm(Y, W2)) fused with optional Next Mod-RMSNorm, width=4608.
[[kernel, max_total_threads_per_threadgroup(288)]] void id46_sandwich_add_mod_rmsnorm(
    device bfloat* X [[buffer(0)]],
    device const bfloat* Y [[buffer(1)]],
    device const bfloat* W2 [[buffer(2)]],
    device const bfloat* G [[buffer(3)]],
    device const bfloat* Wnext [[buffer(4)]],
    device const bfloat* Snext [[buffer(5)]],
    device bfloat* Out [[buffer(6)]],
    constant Id46ModNormArgs& a [[buffer(7)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  threadgroup float part[9];
  const uint base = tid * 16u;
  device bfloat* xp = X + ulong(r) * 4608u + base;
  device const bfloat* yp = Y + ulong(r) * 4608u + base;

  float ys[16];
  float yss = 0.0f;
  for (uint g = 0u; g < 4u; ++g) {
    const bfloat4 v = *(device const bfloat4*)(yp + g * 4u);
    for (uint j = 0u; j < 4u; ++j) {
      const float f = float(v[j]);
      ys[g * 4u + j] = f;
      yss += f * f;
    }
  }
  yss = simd_sum(yss);
  if (lane == 0u) part[sg] = yss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float ytot = 0.0f;
  for (uint w = 0u; w < 9u; ++w) ytot += part[w];
  const float yinv = metal::precise::rsqrt(ytot / 4608.0f + a.eps);

  float xs[16];
  float xss = 0.0f;
  for (uint g = 0u; g < 4u; ++g) {
    const uint off = g * 4u;
    const bfloat4 xv = *(device const bfloat4*)(xp + off);
    const bfloat4 w2v = *(device const bfloat4*)(W2 + base + off);
    const bfloat4 gv = *(device const bfloat4*)(G + base + off);
    bfloat4 ox;
    for (uint j = 0u; j < 4u; ++j) {
      const float n0 = id46_dit_bf(id46_dit_bf(ys[off + j] * yinv) * float(w2v[j]));
      const float val = id46_dit_bf(float(xv[j]) + id46_dit_bf(float(gv[j]) * n0));
      xs[off + j] = val;
      xss += val * val;
      ox[j] = bfloat(val);
    }
    *(device bfloat4*)(xp + off) = ox;
  }
  if (a.has_next == 0u) return;

  threadgroup_barrier(mem_flags::mem_threadgroup);
  xss = simd_sum(xss);
  if (lane == 0u) part[sg] = xss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float xtot = 0.0f;
  for (uint w = 0u; w < 9u; ++w) xtot += part[w];
  const float xinv = metal::precise::rsqrt(xtot / 4608.0f + a.eps);

  device bfloat* outp = Out + ulong(r) * 4608u + base;
  for (uint g = 0u; g < 4u; ++g) {
    const uint off = g * 4u;
    const bfloat4 wnv = *(device const bfloat4*)(Wnext + base + off);
    const bfloat4 snv = *(device const bfloat4*)(Snext + base + off);
    bfloat4 ov;
    for (uint j = 0u; j < 4u; ++j) {
      const float nn = id46_dit_bf(xs[off + j] * xinv) * float(wnv[j]);
      ov[j] = bfloat(id46_dit_bf(nn) * (1.0f + float(snv[j])));
    }
    *(device bfloat4*)(outp + off) = ov;
  }
}

// Final LayerNorm(4608, elementwise_affine=False, eps=1e-6) * (1 + scale).
[[kernel, max_total_threads_per_threadgroup(288)]] void id46_final_norm_mod(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* S [[buffer(1)]],
    device bfloat* Out [[buffer(2)]],
    constant Id46ModNormArgs& a [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  threadgroup float part_sum[9];
  threadgroup float part_sq[9];
  const uint base = tid * 16u;
  device const bfloat* xr = X + ulong(r) * 4608u + base;

  float xs[16];
  float sum = 0.0f;
  for (uint g = 0u; g < 4u; ++g) {
    const bfloat4 v = *(device const bfloat4*)(xr + g * 4u);
    for (uint j = 0u; j < 4u; ++j) {
      const float f = float(v[j]);
      xs[g * 4u + j] = f;
      sum += f;
    }
  }
  sum = simd_sum(sum);
  if (lane == 0u) part_sum[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot_sum = 0.0f;
  for (uint w = 0u; w < 9u; ++w) tot_sum += part_sum[w];
  const float mean = tot_sum / 4608.0f;

  float vsum = 0.0f;
  for (uint i = 0u; i < 16u; ++i) {
    const float d = xs[i] - mean;
    vsum += d * d;
  }
  vsum = simd_sum(vsum);
  if (lane == 0u) part_sq[sg] = vsum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot_var = 0.0f;
  for (uint w = 0u; w < 9u; ++w) tot_var += part_sq[w];
  const float inv = metal::precise::rsqrt(tot_var / 4608.0f + a.eps);

  device bfloat* outp = Out + ulong(r) * 4608u + base;
  for (uint g = 0u; g < 4u; ++g) {
    const uint off = g * 4u;
    const bfloat4 sv = *(device const bfloat4*)(S + base + off);
    bfloat4 ov;
    for (uint j = 0u; j < 4u; ++j) {
      const float n0 = id46_dit_bf((xs[off + j] - mean) * inv);
      ov[j] = bfloat(n0 * (1.0f + float(sv[j])));
    }
    *(device bfloat4*)(outp + off) = ov;
  }
}

struct Id46Qk256Args {
  uint rows;
  uint heads;
  float eps;
  uint pad0;
};

// DiT per-head Q/K RMSNorm (D=256) + split-half (half=128) 3D MRoPE + head-major Q/K/V [H, L, 256].
[[kernel, max_total_threads_per_threadgroup(256)]] void id46_qk_mrope_d256(
    device const bfloat* QKV [[buffer(0)]],
    device const bfloat* NQ [[buffer(1)]],
    device const bfloat* NK [[buffer(2)]],
    device const float* CS [[buffer(3)]],
    device const float* SN [[buffer(4)]],
    device bfloat* Qout [[buffer(5)]],
    device bfloat* Kout [[buffer(6)]],
    device bfloat* Vout [[buffer(7)]],
    constant Id46Qk256Args& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.x;
  const uint h = tg.y * 8u + sg;
  if (r >= a.rows || h >= a.heads) return;
  const uint hidden = a.heads * 256u;
  const ulong in_off = ulong(r) * (3u * hidden) + ulong(h) * 256u + lane * 8u;
  const ulong out_off = (ulong(h) * a.rows + r) * 256u + lane * 8u;

  const bfloat4 v0 = *(device const bfloat4*)(QKV + in_off + 2u * hidden);
  const bfloat4 v1 = *(device const bfloat4*)(QKV + in_off + 2u * hidden + 4u);
  *(device bfloat4*)(Vout + out_off) = v0;
  *(device bfloat4*)(Vout + out_off + 4u) = v1;

  const bfloat4 q0 = *(device const bfloat4*)(QKV + in_off);
  const bfloat4 q1 = *(device const bfloat4*)(QKV + in_off + 4u);
  const bfloat4 k0 = *(device const bfloat4*)(QKV + in_off + hidden);
  const bfloat4 k1 = *(device const bfloat4*)(QKV + in_off + hidden + 4u);
  const bfloat4 nq0 = *(device const bfloat4*)(NQ + lane * 8u);
  const bfloat4 nq1 = *(device const bfloat4*)(NQ + lane * 8u + 4u);
  const bfloat4 nk0 = *(device const bfloat4*)(NK + lane * 8u);
  const bfloat4 nk1 = *(device const bfloat4*)(NK + lane * 8u + 4u);

  float q[8], k[8];
  float qq = 0.0f, kk = 0.0f;
  for (uint i = 0u; i < 4u; ++i) {
    q[i] = float(q0[i]); q[i + 4u] = float(q1[i]);
    k[i] = float(k0[i]); k[i + 4u] = float(k1[i]);
    qq += q[i] * q[i] + q[i + 4u] * q[i + 4u];
    kk += k[i] * k[i] + k[i + 4u] * k[i + 4u];
  }
  const float qinv = metal::precise::rsqrt(simd_sum(qq) / 256.0f + a.eps);
  const float kinv = metal::precise::rsqrt(simd_sum(kk) / 256.0f + a.eps);
  for (uint i = 0u; i < 4u; ++i) {
    q[i] = id46_dit_bf(q[i] * qinv * float(nq0[i]));
    q[i + 4u] = id46_dit_bf(q[i + 4u] * qinv * float(nq1[i]));
    k[i] = id46_dit_bf(k[i] * kinv * float(nk0[i]));
    k[i + 4u] = id46_dit_bf(k[i + 4u] * kinv * float(nk1[i]));
  }

  const float sign = (lane < 16u) ? -1.0f : 1.0f;
  const uint j_base = (lane & 15u) * 8u;
  device const float* cs_row = CS + ulong(r) * 128u + j_base;
  device const float* sn_row = SN + ulong(r) * 128u + j_base;
  bfloat4 qo0, qo1, ko0, ko1;
  for (uint i = 0u; i < 4u; ++i) {
    const float qp0 = sign * simd_shuffle_xor(q[i], ushort(16));
    const float kp0 = sign * simd_shuffle_xor(k[i], ushort(16));
    qo0[i] = bfloat(q[i] * cs_row[i] + qp0 * sn_row[i]);
    ko0[i] = bfloat(k[i] * cs_row[i] + kp0 * sn_row[i]);

    const float qp1 = sign * simd_shuffle_xor(q[i + 4u], ushort(16));
    const float kp1 = sign * simd_shuffle_xor(k[i + 4u], ushort(16));
    qo1[i] = bfloat(q[i + 4u] * cs_row[i + 4u] + qp1 * sn_row[i + 4u]);
    ko1[i] = bfloat(k[i + 4u] * cs_row[i + 4u] + kp1 * sn_row[i + 4u]);
  }
  *(device bfloat4*)(Qout + out_off) = qo0;
  *(device bfloat4*)(Qout + out_off + 4u) = qo1;
  *(device bfloat4*)(Kout + out_off) = ko0;
  *(device bfloat4*)(Kout + out_off + 4u) = ko1;
}

struct Id46EulerArgs {
  uint cond_len;
  uint n_tok;
  float delta;
  uint write_v;
};

// Extract v [n_tok, 128] f32 from final_out [L, 128] bf16 and update z_f32 += v * delta.
[[kernel, max_total_threads_per_threadgroup(128)]] void id46_slice_v_euler_f32(
    device const bfloat* final_out [[buffer(0)]],
    device float* v_out [[buffer(1)]],
    device float* z_f32 [[buffer(2)]],
    constant Id46EulerArgs& a [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint c [[thread_index_in_threadgroup]]) {
  if (r >= a.n_tok || c >= 128u) return;
  const ulong idx = ulong(r) * 128u + c;
  const float v = float(final_out[ulong(a.cond_len + r) * 128u + c]);
  if (a.write_v != 0u) v_out[idx] = v;
  z_f32[idx] += v * a.delta;
}
