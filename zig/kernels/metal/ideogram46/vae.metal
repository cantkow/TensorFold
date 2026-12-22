// Ideogram 4.6 dev AutoencoderKLFlux2 2D VAE Metal kernels (NHWC BF16 Decoder + Encoder).
#include <metal_stdlib>
using namespace metal;

struct Id46VaeGridArgs {
  uint grid_h;
  uint grid_w;
};

// Unpatchify DiT latent z_f32 [grid_h * grid_w, 128] * scale + shift -> NHWC BF16 [grid_h*2, grid_w*2, 32]
[[kernel, max_total_threads_per_threadgroup(128)]] void id46_vae_unpatchify(
    device const float* z_f32 [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device const float* shift [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant Id46VaeGridArgs& a [[buffer(4)]],
    uint tok [[threadgroup_position_in_grid]],
    uint i [[thread_index_in_threadgroup]]) {
  const uint n_tok = a.grid_h * a.grid_w;
  if (tok >= n_tok || i >= 128u) return;
  const uint gy = tok / a.grid_w;
  const uint gx = tok % a.grid_w;
  const uint py = i >> 6u;
  const uint px = (i >> 5u) & 1u;
  const uint c = i & 31u;
  const uint y = gy * 2u + py;
  const uint x = gx * 2u + px;
  const uint lw = a.grid_w * 2u;
  const float v = z_f32[ulong(tok) * 128u + i] * scale[i] + shift[i];
  out[(ulong(y) * lw + x) * 32u + c] = bfloat(v);
}

// Patchify encoder output NHWC BF16 [H/8, W/8, 64] (first 32 ch mean) -> [H/32 * W/32, 512] f32
[[kernel, max_total_threads_per_threadgroup(512)]] void id46_vae_patchify_ref(
    device const bfloat* enc_out [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device const float* shift [[buffer(2)]],
    device float* ref_f32 [[buffer(3)]],
    constant Id46VaeGridArgs& a [[buffer(4)]],
    uint tok [[threadgroup_position_in_grid]],
    uint i [[thread_index_in_threadgroup]]) {
  const uint n_tok = a.grid_h * a.grid_w;
  if (tok >= n_tok || i >= 512u) return;
  const uint rgy = tok / a.grid_w;
  const uint rgx = tok % a.grid_w;
  const uint ry = i >> 7u;
  const uint rx = (i >> 5u) & 3u;
  const uint c = i & 31u;
  const uint y = rgy * 4u + ry;
  const uint x = rgx * 4u + rx;
  const uint lw = a.grid_w * 4u;
  const uint stat_idx = ((ry & 1u) * 2u + (rx & 1u)) * 32u + c;
  const float v = float(enc_out[(ulong(y) * lw + x) * 64u + c]);
  ref_f32[ulong(tok) * 512u + i] = (v - shift[stat_idx]) / scale[stat_idx];
}

struct Id46Im2ColS1Args {
  uint H;
  uint W;
  uint C;
  uint y0;
  uint strip_h;
};

// Striped 3x3 im2col stride=1, pad=1 (C % 4 == 0 fast path + scalar C=3 fallback).
[[kernel, max_total_threads_per_threadgroup(256)]] void id46_vae_im2col_3x3_s1(
    device const bfloat* src [[buffer(0)]],
    device bfloat* col [[buffer(1)]],
    constant Id46Im2ColS1Args& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint spix = a.strip_h * a.W;
  const uint p = gid.y;
  const uint k_dim = 9u * a.C;
  const uint kidx = gid.x;
  if (p >= spix || kidx >= k_dim) return;

  const int oy = int(a.y0 + (p / a.W));
  const int ox = int(p % a.W);
  const uint tap = kidx / a.C;
  const uint ch = kidx % a.C;
  const int iy = oy + int(tap / 3u) - 1;
  const int ix = ox + int(tap % 3u) - 1;
  bfloat v = bfloat(0.0f);
  if (iy >= 0 && iy < int(a.H) && ix >= 0 && ix < int(a.W)) {
    v = src[(ulong(iy) * a.W + uint(ix)) * a.C + ch];
  }
  col[ulong(p) * k_dim + kidx] = v;
}

[[kernel, max_total_threads_per_threadgroup(256)]] void id46_vae_im2col_3x3_s1_vec4(
    device const bfloat* src [[buffer(0)]],
    device bfloat* col [[buffer(1)]],
    constant Id46Im2ColS1Args& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint spix = a.strip_h * a.W;
  const uint p = gid.y;
  const uint c4 = a.C >> 2u;
  const uint tot4 = 9u * c4;
  const uint vidx = gid.x;
  if (p >= spix || vidx >= tot4) return;

  const int oy = int(a.y0 + (p / a.W));
  const int ox = int(p % a.W);
  const uint tap = vidx / c4;
  const uint vc = vidx % c4;
  const int iy = oy + int(tap / 3u) - 1;
  const int ix = ox + int(tap % 3u) - 1;
  bfloat4 val = bfloat4(bfloat(0.0f));
  if (iy >= 0 && iy < int(a.H) && ix >= 0 && ix < int(a.W)) {
    val = ((device const bfloat4*)(src + (ulong(iy) * a.W + uint(ix)) * a.C))[vc];
  }
  ((device bfloat4*)(col + ulong(p) * (9u * a.C)))[vidx] = val;
}

struct Id46Im2ColS2Args {
  uint H_in;
  uint W_in;
  uint H_out;
  uint W_out;
  uint C;
  uint y0;
  uint strip_h;
};

// Striped 3x3 im2col stride=2, asymmetric pad (0, 1, 0, 1), vectorized bfloat4 (C % 4 == 0).
[[kernel, max_total_threads_per_threadgroup(256)]] void id46_vae_im2col_3x3_s2_asym(
    device const bfloat* src [[buffer(0)]],
    device bfloat* col [[buffer(1)]],
    constant Id46Im2ColS2Args& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint spix = a.strip_h * a.W_out;
  const uint p = gid.y;
  const uint c4 = a.C >> 2u;
  const uint tot4 = 9u * c4;
  const uint vidx = gid.x;
  if (p >= spix || vidx >= tot4) return;

  const uint oy = a.y0 + (p / a.W_out);
  const uint ox = p % a.W_out;
  if (oy >= a.H_out) return;
  const uint tap = vidx / c4;
  const uint vc = vidx % c4;
  const uint iy = oy * 2u + (tap / 3u);
  const uint ix = ox * 2u + (tap % 3u);
  bfloat4 val = bfloat4(bfloat(0.0f));
  if (iy < a.H_in && ix < a.W_in) {
    val = ((device const bfloat4*)(src + (ulong(iy) * a.W_in + ix) * a.C))[vc];
  }
  ((device bfloat4*)(col + ulong(p) * (9u * a.C)))[vidx] = val;
}

struct Id46BiasResArgs {
  uint n_pix;
  uint C;
  uint has_res;
  uint pad0;
};

// Add 1D bias [C] and optional residual res [n_pix, C] into out [n_pix, C].
[[kernel, max_total_threads_per_threadgroup(256)]] void id46_vae_add_bias_res(
    device bfloat* out [[buffer(0)]],
    device const bfloat* bias [[buffer(1)]],
    device const bfloat* res [[buffer(2)]],
    constant Id46BiasResArgs& a [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  const ulong total = ulong(a.n_pix) * a.C;
  if (ulong(gid) >= total) return;
  const uint c = uint(ulong(gid) % a.C);
  float v = float(out[gid]) + float(bias[c]);
  if (a.has_res != 0u) v += float(res[gid]);
  out[gid] = bfloat(v);
}

struct Id46UpArgs {
  uint H;
  uint W;
  uint C;
};

// Nearest-neighbor 2x spatial upsample [H, W, C] -> [2H, 2W, C], C % 4 == 0.
[[kernel, max_total_threads_per_threadgroup(256)]] void id46_vae_upsample2x(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant Id46UpArgs& a [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const uint H2 = a.H * 2u;
  const uint W2 = a.W * 2u;
  const uint c4 = a.C >> 2u;
  const ulong tot4 = ulong(H2) * W2 * c4;
  if (ulong(gid) >= tot4) return;
  const uint vc = uint(ulong(gid) % c4);
  const ulong pix = ulong(gid) / c4;
  const uint oy = uint(pix / W2);
  const uint ox = uint(pix % W2);
  const uint iy = oy >> 1u;
  const uint ix = ox >> 1u;
  ((device bfloat4*)dst)[gid] = ((device const bfloat4*)src)[(ulong(iy) * a.W + ix) * c4 + vc];
}

struct Id46TransArgs {
  uint rows;
  uint cols;
};

// Transpose [rows, cols] BF16 -> [cols, rows] BF16 for tiled mid-attention V_T.
[[kernel, max_total_threads_per_threadgroup(256)]] void id46_vae_transpose_bf16(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant Id46TransArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup bfloat tile[32][33];
  const uint x0 = tg.x * 32u;
  const uint y0 = tg.y * 32u;
  const uint lx = tid & 31u;
  const uint ly_base = tid >> 5u;
  for (uint j = 0u; j < 4u; ++j) {
    const uint ly = ly_base + j * 8u;
    const uint r = y0 + ly;
    const uint c = x0 + lx;
    tile[ly][lx] = (r < a.rows && c < a.cols) ? src[ulong(r) * a.cols + c] : bfloat(0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = 0u; j < 4u; ++j) {
    const uint ly = ly_base + j * 8u;
    const uint dr = x0 + ly;
    const uint dc = y0 + lx;
    if (dr < a.cols && dc < a.rows) {
      dst[ulong(dr) * a.rows + dc] = tile[lx][ly];
    }
  }
}

struct Id46SoftArgs {
  uint rows;
  uint cols;
  float scale;
  uint pad0;
};

// Exact FP32 row softmax on [rows, cols] scores -> BF16 probs.
[[kernel, max_total_threads_per_threadgroup(256)]] void id46_vae_softmax_rows(
    device const float* scores [[buffer(0)]],
    device bfloat* probs [[buffer(1)]],
    constant Id46SoftArgs& a [[buffer(2)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  threadgroup float sbuf_m[8];
  threadgroup float sbuf_s[8];
  device const float* sr = scores + ulong(r) * a.cols;
  device bfloat* pr = probs + ulong(r) * a.cols;

  float mx = -INFINITY;
  for (uint c = tid; c < a.cols; c += 256u) mx = max(mx, sr[c] * a.scale);
  mx = simd_max(mx);
  if (lane == 0u) sbuf_m[sg] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float row_max = -INFINITY;
  for (uint w = 0u; w < 8u; ++w) row_max = max(row_max, sbuf_m[w]);

  float sum = 0.0f;
  for (uint c = tid; c < a.cols; c += 256u) sum += metal::exp(sr[c] * a.scale - row_max);
  sum = simd_sum(sum);
  if (lane == 0u) sbuf_s[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint w = 0u; w < 8u; ++w) tot += sbuf_s[w];
  const float inv_sum = 1.0f / max(tot, 1e-12f);

  for (uint c = tid; c < a.cols; c += 256u) {
    pr[c] = bfloat(metal::exp(sr[c] * a.scale - row_max) * inv_sum);
  }
}

// NHWC BF16 [-1, 1] -> RGB u8 [0..255]
[[kernel, max_total_threads_per_threadgroup(256)]] void id46_vae_nhwc_to_u8(
    device const bfloat* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= count) return;
  float v = clamp(float(src[i]), -1.0f, 1.0f);
  const float q = metal::round((v + 1.0f) * 127.5f);
  dst[i] = uchar(clamp(q, 0.0f, 255.0f));
}

struct Id46U8Args {
  uint n_pix;
  uint in_channels;
};

// RGB or RGBA u8 -> NHWC BF16 [H, W, 3]
[[kernel, max_total_threads_per_threadgroup(256)]] void id46_vae_u8_to_nhwc(
    device const uchar* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant Id46U8Args& a [[buffer(2)]],
    uint p [[thread_position_in_grid]]) {
  if (p >= a.n_pix) return;
  device const uchar* sp = src + ulong(p) * a.in_channels;
  device bfloat* dp = dst + ulong(p) * 3u;
  dp[0] = bfloat(float(sp[0]) / 127.5f - 1.0f);
  dp[1] = bfloat(float(sp[1]) / 127.5f - 1.0f);
  dp[2] = bfloat(float(sp[2]) / 127.5f - 1.0f);
}

struct Id46GnArgs {
  uint n_pix;
  uint C;
  uint n_stripes;
  float eps;
  uint do_swish;
};

// Deterministic zero-atomic GroupNorm(32) Part 1: partial mean sum [32 * n_stripes].
[[kernel, max_total_threads_per_threadgroup(256)]] void id46_vae_gn_sum_part(
    device const bfloat* x [[buffer(0)]],
    device float* partial_sum [[buffer(1)]],
    constant Id46GnArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sbuf[8];
  const uint stripe = tg.x;
  const uint g = tg.y;
  const uint gs = a.C >> 5u;
  const uint c0 = g * gs;
  const uint p_start = uint((ulong(a.n_pix) * stripe) / a.n_stripes);
  const uint p_end = uint((ulong(a.n_pix) * (stripe + 1u)) / a.n_stripes);

  float acc = 0.0f;
  for (uint p = p_start + tid; p < p_end; p += 256u) {
    device const bfloat* row = x + ulong(p) * a.C + c0;
    for (uint j = 0u; j < gs; j += 4u) {
      const float4 v = float4(*(device const bfloat4*)(row + j));
      acc += (v[0] + v[1]) + (v[2] + v[3]);
    }
  }
  acc = simd_sum(acc);
  if (lane == 0u) sbuf[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float tot = 0.0f;
    for (uint w = 0u; w < 8u; ++w) tot += sbuf[w];
    partial_sum[g * a.n_stripes + stripe] = tot;
  }
}

// Part 2: reduce partial_sum -> mean[32], then compute exact partial centered variance sum per (group, stripe).
[[kernel, max_total_threads_per_threadgroup(256)]] void id46_vae_gn_var_part(
    device const bfloat* x [[buffer(0)]],
    device const float* partial_sum [[buffer(1)]],
    device float* mean_out [[buffer(2)]],
    device float* partial_var [[buffer(3)]],
    constant Id46GnArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sbuf_m[8];
  threadgroup float sbuf_v[8];
  const uint stripe = tg.x;
  const uint g = tg.y;
  const uint gs = a.C >> 5u;
  const uint c0 = g * gs;

  float msum = 0.0f;
  for (uint s = tid; s < a.n_stripes; s += 256u) msum += partial_sum[g * a.n_stripes + s];
  msum = simd_sum(msum);
  if (lane == 0u) sbuf_m[sg] = msum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot_m = 0.0f;
  for (uint w = 0u; w < 8u; ++w) tot_m += sbuf_m[w];
  const float mean = tot_m / float(ulong(a.n_pix) * gs);
  if (stripe == 0u && tid == 0u) mean_out[g] = mean;

  const uint p_start = uint((ulong(a.n_pix) * stripe) / a.n_stripes);
  const uint p_end = uint((ulong(a.n_pix) * (stripe + 1u)) / a.n_stripes);
  float v_acc = 0.0f;
  for (uint p = p_start + tid; p < p_end; p += 256u) {
    device const bfloat* row = x + ulong(p) * a.C + c0;
    for (uint j = 0u; j < gs; j += 4u) {
      const float4 d = float4(*(device const bfloat4*)(row + j)) - mean;
      v_acc += dot(d, d);
    }
  }
  v_acc = simd_sum(v_acc);
  if (lane == 0u) sbuf_v[sg] = v_acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float tot = 0.0f;
    for (uint w = 0u; w < 8u; ++w) tot += sbuf_v[w];
    partial_var[g * a.n_stripes + stripe] = tot;
  }
}

// Part 3: finalize inv_std[32] and apply affine + optional Swish across all pixels (C % 4 == 0, C <= 512).
[[kernel, max_total_threads_per_threadgroup(256)]] void id46_vae_gn_apply(
    device const bfloat* x [[buffer(0)]],
    device const float* mean_buf [[buffer(1)]],
    device const float* partial_var [[buffer(2)]],
    device const bfloat* gamma [[buffer(3)]],
    device const bfloat* beta [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant Id46GnArgs& a [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threadgroups_per_grid]]) {
  threadgroup float sh_mean[512];
  threadgroup float sh_inv[512];
  threadgroup float sh_gam[512];
  threadgroup float sh_bet[512];

  const uint gs = a.C >> 5u;
  const float n_grp = float(ulong(a.n_pix) * gs);
  if (tid < 32u) {
    const uint g = tid;
    float vtot = 0.0f;
    for (uint s = 0u; s < a.n_stripes; ++s) vtot += partial_var[g * a.n_stripes + s];
    const float inv = metal::precise::rsqrt(max(vtot / n_grp, 0.0f) + a.eps);
    const float m = mean_buf[g];
    for (uint j = 0u; j < gs; ++j) {
      sh_mean[g * gs + j] = m;
      sh_inv[g * gs + j] = inv;
    }
  }
  for (uint c = tid; c < a.C; c += 256u) {
    sh_gam[c] = float(gamma[c]);
    sh_bet[c] = float(beta[c]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint c4 = a.C >> 2u;
  const ulong n_vec = ulong(a.n_pix) * c4;
  const ulong stride = ulong(tgs) * 256u;
  device const bfloat4* xv = (device const bfloat4*)x;
  device bfloat4* yv = (device bfloat4*)y;

  for (ulong i = ulong(tg) * 256u + tid; i < n_vec; i += stride) {
    const uint c0 = uint(i % c4) << 2u;
    const bfloat4 xb = xv[i];
    bfloat4 yb;
    for (uint j = 0u; j < 4u; ++j) {
      const uint c = c0 + j;
      float v = (float(xb[j]) - sh_mean[c]) * sh_inv[c] * sh_gam[c] + sh_bet[c];
      if (a.do_swish != 0u) v = v / (1.0f + metal::precise::exp(-v));
      yb[j] = bfloat(v);
    }
    yv[i] = yb;
  }
}
