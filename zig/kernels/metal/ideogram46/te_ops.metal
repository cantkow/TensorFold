// Ideogram 4.6 dev shared elementwise, norm, and Qwen3-VL-8B DeepStack Text Encoder Metal kernels.
#include <metal_stdlib>
using namespace metal;

inline float id46_bf(float x) { return float(bfloat(x)); }

struct Id46RmsArgs {
  uint rows;
  uint width;
  float eps;
  uint pad0;
};

// Row-wise RMSNorm for width == 4608 (288 threads = 9 simdgroups, 16 cols/thread).
[[kernel, max_total_threads_per_threadgroup(288)]] void id46_rmsnorm_4608(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    constant Id46RmsArgs& a [[buffer(3)]],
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
    bfloat4 out;
    for (uint j = 0u; j < 4u; ++j) {
      out[j] = bfloat(id46_bf(xs[g * 4u + j] * inv) * float(wv[j]));
    }
    *(device bfloat4*)(yr + g * 4u) = out;
  }
}

// Generic vectorized RMSNorm (width % 4 == 0, e.g. 4096 or 53248). 256 threads/row.
[[kernel, max_total_threads_per_threadgroup(256)]] void id46_rmsnorm(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    constant Id46RmsArgs& a [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  threadgroup float part[8];
  const uint n4 = a.width >> 2u;
  device const bfloat4* xv = (device const bfloat4*)(X + ulong(r) * a.width);
  device const bfloat4* wv = (device const bfloat4*)W;
  device bfloat4* yv = (device bfloat4*)(Y + ulong(r) * a.width);

  float ss = 0.0f;
  for (uint i = tid; i < n4; i += 256u) {
    const float4 v = float4(xv[i]);
    ss += dot(v, v);
  }
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint w = 0u; w < 8u; ++w) tot += part[w];
  const float inv = metal::precise::rsqrt(tot / float(a.width) + a.eps);

  for (uint i = tid; i < n4; i += 256u) {
    const bfloat4 xb = xv[i];
    const bfloat4 wb = wv[i];
    bfloat4 yb;
    for (uint j = 0u; j < 4u; ++j) {
      yb[j] = bfloat(id46_bf(float(xb[j]) * inv) * float(wb[j]));
    }
    yv[i] = yb;
  }
}

// Elementwise SiLU: Y = bf16(x / (1 + exp(-x)))
[[kernel, max_total_threads_per_threadgroup(256)]] void id46_silu(
    device const bfloat* X [[buffer(0)]],
    device bfloat* Y [[buffer(1)]],
    constant uint64_t& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (uint64_t(gid) >= count) return;
  const float x = float(X[gid]);
  Y[gid] = bfloat(x / (1.0f + metal::precise::exp(-x)));
}

struct Id46SwigluArgs {
  uint rows;
  uint width;
};

// Vectorized SwiGLU: Out[r, c] = bf16(bf16(silu(w1)) * w3) from [rows, 2 * width] input.
[[kernel, max_total_threads_per_threadgroup(256)]] void id46_swiglu(
    device const bfloat* W13 [[buffer(0)]],
    device bfloat* Out [[buffer(1)]],
    constant Id46SwigluArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint r = gid.y;
  const uint base = gid.x * 4u;
  if (r >= a.rows || base >= a.width) return;
  const ulong row_off = ulong(r) * (2u * a.width) + base;
  const bfloat4 w1 = *(device const bfloat4*)(W13 + row_off);
  const bfloat4 w3 = *(device const bfloat4*)(W13 + row_off + a.width);
  bfloat4 ov;
  for (uint j = 0u; j < 4u; ++j) {
    const float g = float(w1[j]);
    const float u = float(w3[j]);
    ov[j] = bfloat(id46_bf(g / (1.0f + metal::precise::exp(-g))) * u);
  }
  *(device bfloat4*)(Out + ulong(r) * a.width + base) = ov;
}

// Residual add in-place: X += Y
[[kernel, max_total_threads_per_threadgroup(256)]] void id46_residual_add(
    device bfloat* X [[buffer(0)]],
    device const bfloat* Y [[buffer(1)]],
    constant uint64_t& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (uint64_t(gid) >= count) return;
  X[gid] = bfloat(float(X[gid]) + float(Y[gid]));
}

struct Id46BiasArgs {
  uint rows;
  uint width;
};

// Add bias row broadcast: Y[r, c] += B[c]
[[kernel, max_total_threads_per_threadgroup(256)]] void id46_add_bias(
    device const bfloat* B [[buffer(0)]],
    device bfloat* Y [[buffer(1)]],
    constant Id46BiasArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.y >= a.rows || gid.x >= a.width) return;
  const ulong idx = ulong(gid.y) * a.width + gid.x;
  Y[idx] = bfloat(float(Y[idx]) + float(B[gid.x]));
}

[[kernel, max_total_threads_per_threadgroup(256)]] void id46_f32_to_bf16(
    device const float* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant uint64_t& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (uint64_t(gid) < count) dst[gid] = bfloat(src[gid]);
}

// Embedding gather [rows, width] from i32 token ids
[[kernel, max_total_threads_per_threadgroup(256)]] void id46_embed_gather(
    device const int* ids [[buffer(0)]],
    device const bfloat* emb [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant Id46BiasArgs& a [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.y >= a.rows || gid.x >= a.width) return;
  const int id = ids[gid.y];
  y[ulong(gid.y) * a.width + gid.x] = emb[ulong(id) * a.width + gid.x];
}

struct Id46TapArgs {
  uint rows;
  uint hidden;
  uint num_taps;
  uint tap_idx;
};

// Scatter one Qwen3-VL tap [rows, 4096] into interleaved [rows, 4096 * num_taps] at tap_idx.
[[kernel, max_total_threads_per_threadgroup(256)]] void id46_scatter_tap(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant Id46TapArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.y >= a.rows || gid.x >= a.hidden) return;
  dst[(ulong(gid.y) * a.hidden + gid.x) * a.num_taps + a.tap_idx] = src[ulong(gid.y) * a.hidden + gid.x];
}

struct Id46QwenQkArgs {
  uint rows;
  uint h_q;
  uint h_kv;
  float eps;
};

// Qwen3-VL TE per-head Q/K RMSNorm (D=128) + split-half (j, j+64) 1D RoPE + head-major Q/K/V scatter.
[[kernel, max_total_threads_per_threadgroup(256)]] void id46_qwen3_qk_rope(
    device const bfloat* QKV [[buffer(0)]],
    device const bfloat* NQ [[buffer(1)]],
    device const bfloat* NK [[buffer(2)]],
    device const float* CS [[buffer(3)]],
    device const float* SN [[buffer(4)]],
    device bfloat* Qout [[buffer(5)]],
    device bfloat* Kout [[buffer(6)]],
    device bfloat* Vout [[buffer(7)]],
    constant Id46QwenQkArgs& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.x;
  const uint ghead = tg.y * 8u + sg;
  const uint total_heads = a.h_q + 2u * a.h_kv;
  if (r >= a.rows || ghead >= total_heads) return;

  const ulong src_off = (ulong(r) * total_heads + ghead) * 128u + lane * 4u;
  const bfloat4 raw = *(device const bfloat4*)(QKV + src_off);
  if (ghead >= a.h_q + a.h_kv) {
    const uint hv = ghead - a.h_q - a.h_kv;
    const ulong dst = (ulong(hv) * a.rows + r) * 128u + lane * 4u;
    *(device bfloat4*)(Vout + dst) = raw;
    return;
  }

  const bool is_k = ghead >= a.h_q;
  device const bfloat* norm_w = is_k ? NK : NQ;
  const bfloat4 nw = *(device const bfloat4*)(norm_w + lane * 4u);

  float val[4];
  float ss = 0.0f;
  for (uint i = 0u; i < 4u; ++i) {
    val[i] = float(raw[i]);
    ss += val[i] * val[i];
  }
  const float inv = metal::precise::rsqrt(simd_sum(ss) / 128.0f + a.eps);
  for (uint i = 0u; i < 4u; ++i) {
    val[i] = id46_bf(val[i] * inv * float(nw[i]));
  }

  const float sign = (lane < 16u) ? -1.0f : 1.0f;
  const uint j_base = (lane & 15u) * 4u;
  device const float* cs_row = CS + ulong(r) * 64u + j_base;
  device const float* sn_row = SN + ulong(r) * 64u + j_base;
  bfloat4 out_w;
  for (uint i = 0u; i < 4u; ++i) {
    const float partner = sign * simd_shuffle_xor(val[i], ushort(16));
    out_w[i] = bfloat(val[i] * cs_row[i] + partner * sn_row[i]);
  }
  if (is_k) {
    const uint hk = ghead - a.h_q;
    *(device bfloat4*)(Kout + (ulong(hk) * a.rows + r) * 128u + lane * 4u) = out_w;
  } else {
    *(device bfloat4*)(Qout + (ulong(ghead) * a.rows + r) * 128u + lane * 4u) = out_w;
  }
}
