// Mistral 5 (NemoChonk) Metal kernels: wide residual, BF16 MV/MMA/NAX, MXFP4 experts (MV1 + NAX grouped),
// Gated DeltaProduct (GDP) linear attention, and DSA sparse MQA (NoPE, barrier-free split-K + NAX).
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

inline float m5_sigmoid(float x) {
  return 1.0f / (1.0f + metal::exp(-x));
}

inline float m5_softplus(float x) {
  return x > 20.0f ? x : (x < -20.0f ? metal::exp(x) : metal::log(1.0f + metal::exp(x)));
}

inline float m5_clamped_relu2(float x, float scale) {
  if (x <= 0.0f) return 0.0f;
  float c = float(bfloat(scale * metal::tanh(x / scale)));
  return c * c;
}

inline float4 m5_bf16x4(uint2 w) {
  return float4(as_type<bfloat4>(w));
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

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// M5 (applegpu_g17) cooperative tensor operand layout: lane l owns rows (hy, hy+8), cols hx..hx+3.
inline short2 m5_nax_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

inline uint2 m5_swizzle_tg(uint2 tg, uint2 tgs, uint gm_max) {
  const uint lin = tg.y * tgs.x + tg.x;
  const uint band_tiles = gm_max * tgs.x;
  const uint band = lin / band_tiles;
  const uint m_start = band * gm_max;
  const uint gm = min(gm_max, tgs.y - m_start);
  const uint rem = lin - band * band_tiles;
  const uint tn = rem / gm;
  const uint tm = m_start + (rem - tn * gm);
  return uint2(tn, tm);
}
#endif

// --- Embedding, argmax & 3-stream wide residual ---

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

// FP32 argmax matching greedy() (strict `>`, ties to lower id). Grid: (1,rows,1), threads: (1024,1,1).
[[kernel, max_total_threads_per_threadgroup(1024)]] void m5_argmax_f32(
    device const float4* logits [[buffer(0)]],
    device uint* out_id [[buffer(1)]],
    constant uint& vocab [[buffer(2)]],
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
  if (lane == 0u) { vals[sg] = best; idxs[sg] = at; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  best = vals[lane];
  at = idxs[lane];
  for (ushort d = 16u; d > 0u; d >>= 1u) {
    const float ov = simd_shuffle_xor(best, d);
    const uint oi = simd_shuffle_xor(at, d);
    if (ov > best || (ov == best && oi < at)) { best = ov; at = oi; }
  }
  if (lane == 0u) out_id[tg.y] = at;
}

struct WideReadArgs {
  uint rows, D;
  float r0, r1, r2, eps;
};

// One threadgroup of 256 threads per row (D <= 8192, D % 8 == 0). Register-buffered, zero global re-read.
[[kernel, max_total_threads_per_threadgroup(256)]] void m5_wide_read_norm(
    device const bfloat4* streams [[buffer(0)]],
    device const bfloat4* weight [[buffer(1)]],
    device bfloat4* out [[buffer(2)]],
    constant WideReadArgs& a [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  const float f0 = float(bfloat(a.r0));
  const float f1 = float(bfloat(a.r1));
  const float f2 = float(bfloat(a.r2));
  const uint d4 = a.D >> 2u;
  const uint64_t sbase = uint64_t(r) * 3u * d4;
  device const bfloat4* s0 = streams + sbase;
  device const bfloat4* s1 = streams + sbase + d4;
  device const bfloat4* s2 = streams + sbase + 2u * d4;
  device bfloat4* dst = out + uint64_t(r) * d4;

  float4 buf[8]; // up to 8 * 4 * 256 = 8192 dims
  float sum2 = 0.0f;
  uint n_it = 0u;
  for (uint d = tid; d < d4; d += 256u) {
    float4 mix = fma(f2, float4(s2[d]), fma(f1, float4(s1[d]), f0 * float4(s0[d])));
    float4 x = float4(bfloat4(mix));
    buf[n_it++] = x;
    sum2 += dot(x, x);
  }
  threadgroup float sg_sum[8];
  float ss = simd_sum(sum2);
  if (lane == 0u) sg_sum[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3] + sg_sum[4] + sg_sum[5] + sg_sum[6] + sg_sum[7];
  const float inv = metal::rsqrt(total / float(a.D) + a.eps);
  uint it = 0u;
  for (uint d = tid; d < d4; d += 256u) {
    dst[d] = bfloat4(buf[it++] * inv * float4(weight[d]));
  }
}

struct WideReadPairArgs {
  uint rows, D;
  float a0, a1, a2;
  float s0, s1, s2;
  float eps;
};

// Fused pre-mixer + shortcut MoE wide read and RMSNorm in one pass over `streams`.
[[kernel, max_total_threads_per_threadgroup(256)]] void m5_wide_read_norm_pair(
    device const bfloat4* streams [[buffer(0)]],
    device const bfloat4* w_a [[buffer(1)]],
    device const bfloat4* w_s [[buffer(2)]],
    device bfloat4* out_a [[buffer(3)]],
    device bfloat4* out_s [[buffer(4)]],
    constant WideReadPairArgs& p [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= p.rows) return;
  const float fa0 = float(bfloat(p.a0)), fa1 = float(bfloat(p.a1)), fa2 = float(bfloat(p.a2));
  const float fs0 = float(bfloat(p.s0)), fs1 = float(bfloat(p.s1)), fs2 = float(bfloat(p.s2));
  const uint d4 = p.D >> 2u;
  const uint64_t sbase = uint64_t(r) * 3u * d4;
  device const bfloat4* st0 = streams + sbase;
  device const bfloat4* st1 = streams + sbase + d4;
  device const bfloat4* st2 = streams + sbase + 2u * d4;
  device bfloat4* da = out_a + uint64_t(r) * d4;
  device bfloat4* ds = out_s + uint64_t(r) * d4;

  float4 ba[8], bs[8];
  float sa2 = 0.0f, ss2 = 0.0f;
  uint n_it = 0u;
  for (uint d = tid; d < d4; d += 256u) {
    const float4 v0 = float4(st0[d]);
    const float4 v1 = float4(st1[d]);
    const float4 v2 = float4(st2[d]);
    const float4 xa = float4(bfloat4(fma(fa2, v2, fma(fa1, v1, fa0 * v0))));
    const float4 xs = float4(bfloat4(fma(fs2, v2, fma(fs1, v1, fs0 * v0))));
    ba[n_it] = xa;
    bs[n_it] = xs;
    n_it++;
    sa2 += dot(xa, xa);
    ss2 += dot(xs, xs);
  }
  threadgroup float tga[8], tgs[8];
  const float ra = simd_sum(sa2);
  const float rs = simd_sum(ss2);
  if (lane == 0u) { tga[sg] = ra; tgs[sg] = rs; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float ta = tga[0] + tga[1] + tga[2] + tga[3] + tga[4] + tga[5] + tga[6] + tga[7];
  const float ts = tgs[0] + tgs[1] + tgs[2] + tgs[3] + tgs[4] + tgs[5] + tgs[6] + tgs[7];
  const float inv_a = metal::rsqrt(ta / float(p.D) + p.eps);
  const float inv_s = metal::rsqrt(ts / float(p.D) + p.eps);
  uint it = 0u;
  for (uint d = tid; d < d4; d += 256u) {
    da[d] = bfloat4(ba[it] * inv_a * float4(w_a[d]));
    ds[d] = bfloat4(bs[it] * inv_s * float4(w_s[d]));
    it++;
  }
}

struct WideWriteArgs {
  uint rows, D, has_extra;
  float w0, w1, w2;
  float t0, t1, t2;
};

// Vectorized 4-bf16 wide residual update. Grid: (ceil(D/4 / 128), rows, 1), threads: (128, 1, 1).
kernel void m5_wide_write(device bfloat4* streams [[buffer(0)]],
                          device const bfloat4* upd [[buffer(1)]],
                          device const bfloat4* extra [[buffer(2)]],
                          constant WideWriteArgs& a [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
  const uint d4 = a.D >> 2u;
  const uint d = gid.x, r = gid.y;
  if (d >= d4 || r >= a.rows) return;
  float4 u = float4(upd[uint64_t(r) * d4 + d]);
  if (a.has_extra) u += float4(extra[uint64_t(r) * d4 + d]);
  const uint64_t base = uint64_t(r) * 3u * d4 + d;
  streams[base] = bfloat4(fma(u, a.w0, float4(streams[base]) * a.t0));
  streams[base + d4] = bfloat4(fma(u, a.w1, float4(streams[base + d4]) * a.t1));
  streams[base + 2u * d4] = bfloat4(fma(u, a.w2, float4(streams[base + 2u * d4]) * a.t2));
}

// Fused wide residual write + next sub-block read + RMSNorm (single pass, eliminates 1 barrier & global re-read).
// Grid: (rows, 1, 1), threads: (256, 1, 1).
struct WideWriteReadArgs {
  uint rows, D, has_extra;
  float w0, w1, w2;
  float t0, t1, t2;
  float r0, r1, r2;
  float eps;
};

[[kernel, max_total_threads_per_threadgroup(256)]] void m5_wide_write_read_norm(
    device bfloat4* streams [[buffer(0)]],
    device const bfloat4* upd [[buffer(1)]],
    device const bfloat4* extra [[buffer(2)]],
    device const bfloat4* norm_w [[buffer(3)]],
    device bfloat4* out [[buffer(4)]],
    constant WideWriteReadArgs& a [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  const uint d4 = a.D >> 2u;
  const uint64_t rbase = uint64_t(r) * d4;
  const uint64_t sbase = uint64_t(r) * 3u * d4;
  device bfloat4* st0 = streams + sbase;
  device bfloat4* st1 = streams + sbase + d4;
  device bfloat4* st2 = streams + sbase + 2u * d4;
  device bfloat4* dst = out + rbase;
  const float f0 = float(bfloat(a.r0)), f1 = float(bfloat(a.r1)), f2 = float(bfloat(a.r2));

  float4 buf[8];
  float sum2 = 0.0f;
  uint n_it = 0u;
  for (uint d = tid; d < d4; d += 256u) {
    float4 u = float4(upd[rbase + d]);
    if (a.has_extra) u += float4(extra[rbase + d]);
    const bfloat4 ns0 = bfloat4(fma(u, a.w0, float4(st0[d]) * a.t0));
    const bfloat4 ns1 = bfloat4(fma(u, a.w1, float4(st1[d]) * a.t1));
    const bfloat4 ns2 = bfloat4(fma(u, a.w2, float4(st2[d]) * a.t2));
    st0[d] = ns0;
    st1[d] = ns1;
    st2[d] = ns2;
    const float4 x = float4(bfloat4(fma(f2, float4(ns2), fma(f1, float4(ns1), f0 * float4(ns0)))));
    buf[n_it++] = x;
    sum2 += dot(x, x);
  }
  threadgroup float tgs[8];
  const float ss = simd_sum(sum2);
  if (lane == 0u) tgs[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = tgs[0] + tgs[1] + tgs[2] + tgs[3] + tgs[4] + tgs[5] + tgs[6] + tgs[7];
  const float inv = metal::rsqrt(total / float(a.D) + a.eps);
  uint it = 0u;
  for (uint d = tid; d < d4; d += 256u) {
    dst[d] = bfloat4(buf[it++] * inv * float4(norm_w[d]));
  }
}

struct WideWriteReadPairArgs {
  uint rows, D, has_extra;
  float w0, w1, w2;
  float t0, t1, t2;
  float a0, a1, a2;
  float s0, s1, s2;
  float eps;
};

[[kernel, max_total_threads_per_threadgroup(256)]] void m5_wide_write_read_norm_pair(
    device bfloat4* streams [[buffer(0)]],
    device const bfloat4* upd [[buffer(1)]],
    device const bfloat4* extra [[buffer(2)]],
    device const bfloat4* w_a [[buffer(3)]],
    device const bfloat4* w_s [[buffer(4)]],
    device bfloat4* out_a [[buffer(5)]],
    device bfloat4* out_s [[buffer(6)]],
    constant WideWriteReadPairArgs& p [[buffer(7)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= p.rows) return;
  const uint d4 = p.D >> 2u;
  const uint64_t rbase = uint64_t(r) * d4;
  const uint64_t sbase = uint64_t(r) * 3u * d4;
  device bfloat4* st0 = streams + sbase;
  device bfloat4* st1 = streams + sbase + d4;
  device bfloat4* st2 = streams + sbase + 2u * d4;
  device bfloat4* da = out_a + rbase;
  device bfloat4* ds = out_s + rbase;
  const float fa0 = float(bfloat(p.a0)), fa1 = float(bfloat(p.a1)), fa2 = float(bfloat(p.a2));
  const float fs0 = float(bfloat(p.s0)), fs1 = float(bfloat(p.s1)), fs2 = float(bfloat(p.s2));

  float4 ba[8], bs[8];
  float sa2 = 0.0f, ss2 = 0.0f;
  uint n_it = 0u;
  for (uint d = tid; d < d4; d += 256u) {
    float4 u = float4(upd[rbase + d]);
    if (p.has_extra) u += float4(extra[rbase + d]);
    const bfloat4 ns0 = bfloat4(fma(u, p.w0, float4(st0[d]) * p.t0));
    const bfloat4 ns1 = bfloat4(fma(u, p.w1, float4(st1[d]) * p.t1));
    const bfloat4 ns2 = bfloat4(fma(u, p.w2, float4(st2[d]) * p.t2));
    st0[d] = ns0;
    st1[d] = ns1;
    st2[d] = ns2;
    const float4 v0 = float4(ns0), v1 = float4(ns1), v2 = float4(ns2);
    const float4 xa = float4(bfloat4(fma(fa2, v2, fma(fa1, v1, fa0 * v0))));
    const float4 xs = float4(bfloat4(fma(fs2, v2, fma(fs1, v1, fs0 * v0))));
    ba[n_it] = xa;
    bs[n_it] = xs;
    n_it++;
    sa2 += dot(xa, xa);
    ss2 += dot(xs, xs);
  }
  threadgroup float tga[8], tgs[8];
  const float ra = simd_sum(sa2), rs = simd_sum(ss2);
  if (lane == 0u) { tga[sg] = ra; tgs[sg] = rs; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float ta = tga[0] + tga[1] + tga[2] + tga[3] + tga[4] + tga[5] + tga[6] + tga[7];
  const float ts = tgs[0] + tgs[1] + tgs[2] + tgs[3] + tgs[4] + tgs[5] + tgs[6] + tgs[7];
  const float inv_a = metal::rsqrt(ta / float(p.D) + p.eps);
  const float inv_s = metal::rsqrt(ts / float(p.D) + p.eps);
  uint it = 0u;
  for (uint d = tid; d < d4; d += 256u) {
    da[d] = bfloat4(ba[it] * inv_a * float4(w_a[d]));
    ds[d] = bfloat4(bs[it] * inv_s * float4(w_s[d]));
    it++;
  }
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
  float buf[32];
  float s = 0.0f;
  uint n_it = 0u;
  for (uint d = tid; d < a.D; d += nt) {
    const float xv = float(xr[d]);
    buf[n_it++] = xv;
    s += xv;
  }
  threadgroup float tgs[8];
  threadgroup float tgv[8];
  const uint nsg = nt / 32u;
  float ss = simd_sum(s);
  if (lane == 0u) tgs[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mean = 0.0f;
  for (uint i = 0u; i < nsg; ++i) mean += tgs[i];
  mean /= float(a.D);

  float v = 0.0f;
  for (uint i = 0u; i < n_it; ++i) {
    const float diff = buf[i] - mean;
    v = fma(diff, diff, v);
  }
  float sv = simd_sum(v);
  if (lane == 0u) tgv[sg] = sv;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float var = 0.0f;
  for (uint i = 0u; i < nsg; ++i) var += tgv[i];
  const float inv = metal::rsqrt(var / float(a.D) + a.eps);
  uint it = 0u;
  for (uint d = tid; d < a.D; d += nt) {
    yr[d] = bfloat(fma((buf[it++] - mean) * inv, float(W[d]), float(B[d])));
  }
}

// --- Dense BF16 linear (row-major 16-byte aligned W[N, K] and X[M, x_stride]) ---

struct LinearArgs {
  uint M, N, K, x_stride, y_stride, flags;
  float clamp_scale;
};

// flags: bit 0 = relu2_clamp, bit 1 = add_to_y

// Small-N decode GEMV (M = 1..RB, N <= 1024): 8 SGs (256 threads) collaborate across K on 1 output row per TG.
// Bit-for-bit identical reduction order across M = 1..RB.
template <typename OutT, int RB>
[[kernel, max_total_threads_per_threadgroup(256)]] void m5_bf16_mv_sk_impl(
    device const uint4* X [[buffer(0)]],
    device const uint4* W [[buffer(1)]],
    device OutT* Y [[buffer(2)]],
    constant LinearArgs& a [[buffer(3)]],
    uint n [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (n >= a.N) return;
  const uint k8 = a.K >> 3u;
  const uint xs8 = a.x_stride >> 3u;
  device const uint4* wr = W + uint64_t(n) * k8;
  float acc[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
  for (uint b = tid; b < k8; b += 256u) {
    const uint4 wq = wr[b];
    const float4 w0 = float4(as_type<bfloat4>(wq.xy));
    const float4 w1 = float4(as_type<bfloat4>(wq.zw));
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      if (RB == 1 || uint(r) < a.M) {
        const uint4 xq = X[uint64_t(r) * xs8 + b];
        acc[r] += dot(w0, float4(as_type<bfloat4>(xq.xy))) +
                  dot(w1, float4(as_type<bfloat4>(xq.zw)));
      }
    }
  }
  threadgroup float red[RB][8];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) {
    const float ss = simd_sum(acc[r]);
    if (lane == 0u) red[r][sg] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      if (RB == 1 || uint(r) < a.M) {
        float v = red[r][0] + red[r][1] + red[r][2] + red[r][3] + red[r][4] + red[r][5] + red[r][6] + red[r][7];
        if ((a.flags & 1u) != 0u) v = m5_clamped_relu2(v, a.clamp_scale);
        const uint64_t yi = uint64_t(r) * a.y_stride + n;
        Y[yi] = (a.flags & 2u) != 0u ? OutT(float(Y[yi]) + v) : OutT(v);
      }
    }
  }
}

template [[host_name("m5_bf16_mv_bf16_sk")]] kernel void m5_bf16_mv_sk_impl<bfloat, 1>(
    device const uint4*, device const uint4*, device bfloat*, constant LinearArgs&, uint, uint, uint, uint);
template [[host_name("m5_bf16_mv_f32_sk")]] kernel void m5_bf16_mv_sk_impl<float, 1>(
    device const uint4*, device const uint4*, device float*, constant LinearArgs&, uint, uint, uint, uint);
template [[host_name("m5_bf16_mv_bf16_sk_r4")]] kernel void m5_bf16_mv_sk_impl<bfloat, 4>(
    device const uint4*, device const uint4*, device bfloat*, constant LinearArgs&, uint, uint, uint, uint);
template [[host_name("m5_bf16_mv_f32_sk_r4")]] kernel void m5_bf16_mv_sk_impl<float, 4>(
    device const uint4*, device const uint4*, device float*, constant LinearArgs&, uint, uint, uint, uint);

// Coalesced decode GEMV (M==1): 4 SGs x COLS rows/SG, 32 lanes/row, 2x K-unrolled uint4 loads.
template <typename OutT, int COLS>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_bf16_mv1_impl(
    device const uint4* X [[buffer(0)]],
    device const uint4* W [[buffer(1)]],
    device OutT* Y [[buffer(2)]],
    constant LinearArgs& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n0 = (tg * 4u + sg) * uint(COLS);
  if (n0 >= a.N) return;
  const uint k8 = a.K >> 3u;
  device const uint4* wp[COLS];
  bool ok[COLS];
  float acc[COLS];
  #pragma clang loop unroll(full)
  for (int c = 0; c < COLS; ++c) {
    ok[c] = (n0 + uint(c)) < a.N;
    wp[c] = ok[c] ? (W + uint64_t(n0 + uint(c)) * k8) : W;
    acc[c] = 0.0f;
  }
  uint b = lane;
  for (; b + 32u < k8; b += 64u) {
    const uint4 xa = X[b], xb = X[b + 32u];
    const float4 xa0 = float4(as_type<bfloat4>(xa.xy)), xa1 = float4(as_type<bfloat4>(xa.zw));
    const float4 xb0 = float4(as_type<bfloat4>(xb.xy)), xb1 = float4(as_type<bfloat4>(xb.zw));
    #pragma clang loop unroll(full)
    for (int c = 0; c < COLS; ++c) {
      if (COLS == 1 || ok[c]) {
        const uint4 wa = wp[c][b], wb = wp[c][b + 32u];
        acc[c] += dot(float4(as_type<bfloat4>(wa.xy)), xa0) + dot(float4(as_type<bfloat4>(wa.zw)), xa1);
        acc[c] += dot(float4(as_type<bfloat4>(wb.xy)), xb0) + dot(float4(as_type<bfloat4>(wb.zw)), xb1);
      }
    }
  }
  for (; b < k8; b += 32u) {
    const uint4 xq = X[b];
    const float4 x0 = float4(as_type<bfloat4>(xq.xy)), x1 = float4(as_type<bfloat4>(xq.zw));
    #pragma clang loop unroll(full)
    for (int c = 0; c < COLS; ++c) {
      if (COLS == 1 || ok[c]) {
        const uint4 wq = wp[c][b];
        acc[c] += dot(float4(as_type<bfloat4>(wq.xy)), x0) + dot(float4(as_type<bfloat4>(wq.zw)), x1);
      }
    }
  }
  const bool do_act = (a.flags & 1u) != 0u;
  const bool do_add = (a.flags & 2u) != 0u;
  #pragma clang loop unroll(full)
  for (int c = 0; c < COLS; ++c) {
    float v = simd_sum(acc[c]);
    if (lane == 0u && ok[c]) {
      if (do_act) v = m5_clamped_relu2(v, a.clamp_scale);
      const uint ni = n0 + uint(c);
      Y[ni] = do_add ? OutT(float(Y[ni]) + v) : OutT(v);
    }
  }
}

template [[host_name("m5_bf16_mv_bf16_c1")]] kernel void m5_bf16_mv1_impl<bfloat, 1>(
    device const uint4*, device const uint4*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_bf16_mv_bf16_c2")]] kernel void m5_bf16_mv1_impl<bfloat, 2>(
    device const uint4*, device const uint4*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_bf16_mv_bf16_c4")]] kernel void m5_bf16_mv1_impl<bfloat, 4>(
    device const uint4*, device const uint4*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_bf16_mv_f32_c1")]] kernel void m5_bf16_mv1_impl<float, 1>(
    device const uint4*, device const uint4*, device float*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_bf16_mv_f32_c2")]] kernel void m5_bf16_mv1_impl<float, 2>(
    device const uint4*, device const uint4*, device float*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_bf16_mv_f32_c4")]] kernel void m5_bf16_mv1_impl<float, 4>(
    device const uint4*, device const uint4*, device float*, constant LinearArgs&, uint, uint, uint);

// 8-lane/row decode GEMV (16 rows/TG, 4 rows/SG): saturates lm_head at 1,135 GB/s on M5 Ultra.
template <typename OutT>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_bf16_mv_8l_impl(
    device const uint4* X [[buffer(0)]],
    device const uint4* W [[buffer(1)]],
    device OutT* Y [[buffer(2)]],
    constant LinearArgs& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint c = lane & 7u;
  const uint n = (tg * 4u + sg) * 4u + (lane >> 3u);
  if (n >= a.N) return;
  const uint k8 = a.K >> 3u;
  device const uint4* wr = W + uint64_t(n) * k8;
  float acc = 0.0f;
  for (uint b = c; b < k8; b += 8u) {
    const uint4 wq = wr[b], xq = X[b];
    acc += dot(float4(as_type<bfloat4>(wq.xy)), float4(as_type<bfloat4>(xq.xy))) +
           dot(float4(as_type<bfloat4>(wq.zw)), float4(as_type<bfloat4>(xq.zw)));
  }
  acc += simd_shuffle_xor(acc, 1);
  acc += simd_shuffle_xor(acc, 2);
  acc += simd_shuffle_xor(acc, 4);
  if (c == 0u) {
    if ((a.flags & 1u) != 0u) acc = m5_clamped_relu2(acc, a.clamp_scale);
    Y[n] = (a.flags & 2u) != 0u ? OutT(float(Y[n]) + acc) : OutT(acc);
  }
}

template [[host_name("m5_bf16_mv_bf16_8l")]] kernel void m5_bf16_mv_8l_impl<bfloat>(
    device const uint4*, device const uint4*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_bf16_mv_f32_8l")]] kernel void m5_bf16_mv_8l_impl<float>(
    device const uint4*, device const uint4*, device float*, constant LinearArgs&, uint, uint, uint);

// --- On-the-fly group-64 symmetric int8 (Q8) quantization & coalesced uint4 decode GEMV ---

struct Q8QuantArgs {
  uint N, K;
};

// Quantize BF16 W[N, K] (K % 64 == 0) into int8 Wq[N, K] + FP16 S[N, K/64]. Grid: (K/64, N, 1), TG: (32,1,1).
[[kernel, max_total_threads_per_threadgroup(32)]] void m5_q8_quant(
    device const bfloat2* W [[buffer(0)]],
    device char4* Wq [[buffer(1)]],
    device half* S [[buffer(2)]],
    constant Q8QuantArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint g = tg.x, row = tg.y, groups = a.K >> 6u;
  if (g >= groups || row >= a.N) return;
  const float2 w = float2(W[(uint64_t(row) * groups + g) * 32u + lane]);
  const float am = simd_max(max(fabs(w.x), fabs(w.y)));
  const float sc = am > 0.0f ? (am / 127.0f) : 0.0f;
  const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
  const int q0 = int(clamp(rint(w.x * inv), -127.0f, 127.0f));
  const int q1 = int(clamp(rint(w.y * inv), -127.0f, 127.0f));
  const int q2 = simd_shuffle_down(q0, 1u);
  const int q3 = simd_shuffle_down(q1, 1u);
  if ((lane & 1u) == 0u) {
    Wq[uint64_t(row) * (a.K >> 2u) + uint64_t(g) * 16u + (lane >> 1u)] = char4(char(q0), char(q1), char(q2), char(q3));
  }
  if (lane == 0u) S[uint64_t(row) * groups + g] = half(sc);
}

// Single-row Q8 GEMV (K % 512 == 0): 4 SGs x COLS rows/SG, 32 lanes/row, 16 int8 (uint4)/lane, 1 half scale/4 lanes.
template <typename OutT, int COLS>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_q8_mv1_impl(
    device const uint4* X [[buffer(0)]],
    device const uint4* Wq [[buffer(1)]],
    device const half* S [[buffer(2)]],
    device OutT* Y [[buffer(3)]],
    constant LinearArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n0 = (tg * 4u + sg) * uint(COLS);
  if (n0 >= a.N) return;
  const uint k16 = a.K >> 4u;
  const uint kg = a.K >> 6u;
  device const uint4* wp[COLS];
  device const half* sp[COLS];
  bool ok[COLS];
  float acc[COLS];
  #pragma clang loop unroll(full)
  for (int c = 0; c < COLS; ++c) {
    ok[c] = (n0 + uint(c)) < a.N;
    const uint ni = ok[c] ? (n0 + uint(c)) : 0u;
    wp[c] = Wq + uint64_t(ni) * k16 + lane;
    sp[c] = S + uint64_t(ni) * kg + (lane >> 2u);
    acc[c] = 0.0f;
  }
  for (uint b = 0u; b < k16; b += 32u) {
    const uint xb = (b + lane) << 1u;
    const uint4 xa = X[xb], xbb = X[xb + 1u];
    const float4 x0 = float4(as_type<bfloat4>(xa.xy));
    const float4 x1 = float4(as_type<bfloat4>(xa.zw));
    const float4 x2 = float4(as_type<bfloat4>(xbb.xy));
    const float4 x3 = float4(as_type<bfloat4>(xbb.zw));
    const uint si = b >> 2u;
    #pragma clang loop unroll(full)
    for (int c = 0; c < COLS; ++c) {
      if (ok[c]) {
        const uint4 wq = wp[c][b];
        const float sc = float(sp[c][si]);
        const float d = dot(float4(as_type<char4>(wq.x)), x0) +
                        dot(float4(as_type<char4>(wq.y)), x1) +
                        dot(float4(as_type<char4>(wq.z)), x2) +
                        dot(float4(as_type<char4>(wq.w)), x3);
        acc[c] = fma(d, sc, acc[c]);
      }
    }
  }
  const bool do_act = (a.flags & 1u) != 0u;
  const bool do_add = (a.flags & 2u) != 0u;
  #pragma clang loop unroll(full)
  for (int c = 0; c < COLS; ++c) {
    float v = simd_sum(acc[c]);
    if (lane == 0u && ok[c]) {
      if (do_act) v = m5_clamped_relu2(v, a.clamp_scale);
      const uint ni = n0 + uint(c);
      Y[ni] = do_add ? OutT(float(Y[ni]) + v) : OutT(v);
    }
  }
}

template [[host_name("m5_q8_mv_bf16_c1")]] kernel void m5_q8_mv1_impl<bfloat, 1>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q8_mv_bf16_c2")]] kernel void m5_q8_mv1_impl<bfloat, 2>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q8_mv_bf16_c4")]] kernel void m5_q8_mv1_impl<bfloat, 4>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q8_mv_f32_c1")]] kernel void m5_q8_mv1_impl<float, 1>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q8_mv_f32_c2")]] kernel void m5_q8_mv1_impl<float, 2>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q8_mv_f32_c4")]] kernel void m5_q8_mv1_impl<float, 4>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint, uint, uint);

// Quantize BF16 W[N, K] (K % 32 == 0) into biased 4-bit Wq[N, K/8] uint + half S[N, K/32] (symmetric [-7..7] + 8).
// Used exclusively for the MTP draft lm_head (target verify always uses full Q8/BF16 lm_head). Grid: (K/32, N, 1), TG: (32,1,1).
[[kernel, max_total_threads_per_threadgroup(32)]] void m5_q4_quant(
    device const bfloat* W [[buffer(0)]],
    device uint* Wq [[buffer(1)]],
    device half* S [[buffer(2)]],
    constant Q8QuantArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint g = tg.x, row = tg.y, groups = a.K >> 5u;
  if (g >= groups || row >= a.N) return;
  const float w = float(W[(uint64_t(row) * groups + g) * 32u + lane]);
  const float am = simd_max(fabs(w));
  const float sc = am > 0.0f ? (am / 7.0f) : 0.0f;
  const float inv = am > 0.0f ? (7.0f / am) : 0.0f;
  const uint q0 = uint(int(clamp(rint(w * inv), -7.0f, 7.0f)) + 8);
  const uint q1 = simd_shuffle_down(q0, 1u);
  const uint b0 = q0 | (q1 << 4u);
  const uint b1 = simd_shuffle_down(b0, 2u);
  const uint h0 = b0 | (b1 << 8u);
  const uint h1 = simd_shuffle_down(h0, 4u);
  if ((lane & 7u) == 0u) {
    Wq[(uint64_t(row) * groups + g) * 4u + (lane >> 3u)] = h0 | (h1 << 16u);
  }
  if (lane == 0u) S[uint64_t(row) * groups + g] = half(sc);
}

inline float4 m5_s4_lo(uint w) {
  return float4(float(w & 15u), float((w >> 4u) & 15u), float((w >> 8u) & 15u), float((w >> 12u) & 15u)) - 8.0f;
}
inline float4 m5_s4_hi(uint w) {
  return float4(float((w >> 16u) & 15u), float((w >> 20u) & 15u), float((w >> 24u) & 15u), float((w >> 28u) & 15u)) - 8.0f;
}

inline float m5_q4_dot32_w(float4 w0, float4 w1, float4 w2, float4 w3,
                           float4 w4, float4 w5, float4 w6, float4 w7,
                           device const uint4* xp) {
  const uint4 q0 = xp[0];
  float d = dot(w0, float4(as_type<bfloat4>(q0.xy))) + dot(w1, float4(as_type<bfloat4>(q0.zw)));
  const uint4 q1 = xp[1];
  d = (d + dot(w2, float4(as_type<bfloat4>(q1.xy)))) + dot(w3, float4(as_type<bfloat4>(q1.zw)));
  const uint4 q2 = xp[2];
  d = (d + dot(w4, float4(as_type<bfloat4>(q2.xy)))) + dot(w5, float4(as_type<bfloat4>(q2.zw)));
  const uint4 q3 = xp[3];
  d = (d + dot(w6, float4(as_type<bfloat4>(q3.xy)))) + dot(w7, float4(as_type<bfloat4>(q3.zw)));
  return d;
}

inline float m5_q4_dot32_s4(uint4 wq, device const uint4* xp) {
  return m5_q4_dot32_w(m5_s4_lo(wq.x), m5_s4_hi(wq.x), m5_s4_lo(wq.y), m5_s4_hi(wq.y),
                       m5_s4_lo(wq.z), m5_s4_hi(wq.z), m5_s4_lo(wq.w), m5_s4_hi(wq.w), xp);
}

// Single-row Q4 GEMV (K % 32 == 0): 4 SGs x COLS rows/SG, 32 lanes/row, 32 nibbles (uint4) + 1 half scale per lane.
template <typename OutT, int COLS>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_q4_mv1_impl(
    device const uint4* X [[buffer(0)]],
    device const uint4* Wq [[buffer(1)]],
    device const half* S [[buffer(2)]],
    device OutT* Y [[buffer(3)]],
    constant LinearArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n0 = (tg * 4u + sg) * uint(COLS);
  if (n0 >= a.N) return;
  const uint k32 = a.K >> 5u;
  device const uint4* wp[COLS];
  device const half* sp[COLS];
  bool ok[COLS];
  float acc[COLS];
  #pragma clang loop unroll(full)
  for (int c = 0; c < COLS; ++c) {
    ok[c] = (n0 + uint(c)) < a.N;
    const uint ni = ok[c] ? (n0 + uint(c)) : 0u;
    wp[c] = Wq + uint64_t(ni) * k32;
    sp[c] = S + uint64_t(ni) * k32;
    acc[c] = 0.0f;
  }
  for (uint b = lane; b < k32; b += 32u) {
    const uint xb = b << 2u;
    if (COLS == 1) {
      acc[0] = fma(m5_q4_dot32_s4(wp[0][b], X + xb), float(sp[0][b]), acc[0]);
    } else {
      const uint4 q0 = X[xb + 0u], q1 = X[xb + 1u], q2 = X[xb + 2u], q3 = X[xb + 3u];
      const float4 x0 = float4(as_type<bfloat4>(q0.xy)), x1 = float4(as_type<bfloat4>(q0.zw));
      const float4 x2 = float4(as_type<bfloat4>(q1.xy)), x3 = float4(as_type<bfloat4>(q1.zw));
      const float4 x4 = float4(as_type<bfloat4>(q2.xy)), x5 = float4(as_type<bfloat4>(q2.zw));
      const float4 x6 = float4(as_type<bfloat4>(q3.xy)), x7 = float4(as_type<bfloat4>(q3.zw));
      #pragma clang loop unroll(full)
      for (int c = 0; c < COLS; ++c) {
        if (ok[c]) {
          const uint4 wq = wp[c][b];
          const float sc = float(sp[c][b]);
          const float d = ((((((dot(m5_s4_lo(wq.x), x0) + dot(m5_s4_hi(wq.x), x1)) +
                                dot(m5_s4_lo(wq.y), x2)) + dot(m5_s4_hi(wq.y), x3)) +
                              dot(m5_s4_lo(wq.z), x4)) + dot(m5_s4_hi(wq.z), x5)) +
                            dot(m5_s4_lo(wq.w), x6)) + dot(m5_s4_hi(wq.w), x7);
          acc[c] = fma(d, sc, acc[c]);
        }
      }
    }
  }
  const bool do_act = (a.flags & 1u) != 0u;
  const bool do_add = (a.flags & 2u) != 0u;
  #pragma clang loop unroll(full)
  for (int c = 0; c < COLS; ++c) {
    float v = simd_sum(acc[c]);
    if (lane == 0u && ok[c]) {
      if (do_act) v = m5_clamped_relu2(v, a.clamp_scale);
      const uint ni = n0 + uint(c);
      Y[ni] = do_add ? OutT(float(Y[ni]) + v) : OutT(v);
    }
  }
}

template [[host_name("m5_q4_mv_bf16_c1")]] kernel void m5_q4_mv1_impl<bfloat, 1>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q4_mv_bf16_c2")]] kernel void m5_q4_mv1_impl<bfloat, 2>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q4_mv_bf16_c4")]] kernel void m5_q4_mv1_impl<bfloat, 4>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q4_mv_f32_c1")]] kernel void m5_q4_mv1_impl<float, 1>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q4_mv_f32_c2")]] kernel void m5_q4_mv1_impl<float, 2>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q4_mv_f32_c4")]] kernel void m5_q4_mv1_impl<float, 4>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint, uint, uint);

// Multi-row Q4 GEMV (M = 1..RB, 1 row/SG, low-register streaming X): bit-for-bit identical to m5_q4_mv1_impl<*, 1>.
template <typename OutT, int RB>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_q4_mv_mr_impl(
    device const uint4* X [[buffer(0)]],
    device const uint4* Wq [[buffer(1)]],
    device const half* S [[buffer(2)]],
    device OutT* Y [[buffer(3)]],
    constant LinearArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint ni = tg * 4u + sg;
  if (ni >= a.N) return;
  const uint k32 = a.K >> 5u;
  const uint k8 = a.K >> 3u;
  device const uint4* wp = Wq + uint64_t(ni) * k32;
  device const half* sp = S + uint64_t(ni) * k32;
  float acc[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
  for (uint b = lane; b < k32; b += 32u) {
    const uint4 wq = wp[b];
    const float sc = float(sp[b]);
    const float4 w0 = m5_s4_lo(wq.x), w1 = m5_s4_hi(wq.x);
    const float4 w2 = m5_s4_lo(wq.y), w3 = m5_s4_hi(wq.y);
    const float4 w4 = m5_s4_lo(wq.z), w5 = m5_s4_hi(wq.z);
    const float4 w6 = m5_s4_lo(wq.w), w7 = m5_s4_hi(wq.w);
    const uint xb = b << 2u;
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      if (uint(r) < a.M) {
        acc[r] = fma(m5_q4_dot32_w(w0, w1, w2, w3, w4, w5, w6, w7, X + uint64_t(r) * k8 + xb), sc, acc[r]);
      }
    }
  }
  const bool do_act = (a.flags & 1u) != 0u;
  const bool do_add = (a.flags & 2u) != 0u;
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) {
    float v = simd_sum(acc[r]);
    if (lane == 0u && uint(r) < a.M) {
      if (do_act) v = m5_clamped_relu2(v, a.clamp_scale);
      const uint64_t yi = uint64_t(r) * a.y_stride + ni;
      Y[yi] = do_add ? OutT(float(Y[yi]) + v) : OutT(v);
    }
  }
}

template [[host_name("m5_q4_mv_bf16_r2")]] kernel void m5_q4_mv_mr_impl<bfloat, 2>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q4_mv_f32_r2")]] kernel void m5_q4_mv_mr_impl<float, 2>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q4_mv_bf16_r3")]] kernel void m5_q4_mv_mr_impl<bfloat, 3>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q4_mv_f32_r3")]] kernel void m5_q4_mv_mr_impl<float, 3>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q4_mv_bf16_r4")]] kernel void m5_q4_mv_mr_impl<bfloat, 4>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q4_mv_f32_r4")]] kernel void m5_q4_mv_mr_impl<float, 4>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint, uint, uint);

// Multi-row Q8 GEMV (M = 1..RB, 1 row/SG, low-register streaming X): bit-for-bit identical to m5_q8_mv1_impl.
template <typename OutT, int RB>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_q8_mv_mr_impl(
    device const uint4* X [[buffer(0)]],
    device const uint4* Wq [[buffer(1)]],
    device const half* S [[buffer(2)]],
    device OutT* Y [[buffer(3)]],
    constant LinearArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint ni = tg * 4u + sg;
  if (ni >= a.N) return;
  const uint k16 = a.K >> 4u;
  const uint k8 = a.K >> 3u;
  const uint kg = a.K >> 6u;
  device const uint4* wp = Wq + uint64_t(ni) * k16 + lane;
  device const half* sp = S + uint64_t(ni) * kg + (lane >> 2u);
  float acc[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
  for (uint b = 0u; b < k16; b += 32u) {
    const uint4 wq = wp[b];
    const float sc = float(sp[b >> 2u]);
    const float4 w0 = float4(as_type<char4>(wq.x));
    const float4 w1 = float4(as_type<char4>(wq.y));
    const float4 w2 = float4(as_type<char4>(wq.z));
    const float4 w3 = float4(as_type<char4>(wq.w));
    const uint xb = (b + lane) << 1u;
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      if (uint(r) < a.M) {
        device const uint4* xr = X + uint64_t(r) * k8;
        const uint4 xa = xr[xb], xbb = xr[xb + 1u];
        const float d = dot(w0, float4(as_type<bfloat4>(xa.xy))) +
                        dot(w1, float4(as_type<bfloat4>(xa.zw))) +
                        dot(w2, float4(as_type<bfloat4>(xbb.xy))) +
                        dot(w3, float4(as_type<bfloat4>(xbb.zw)));
        acc[r] = fma(d, sc, acc[r]);
      }
    }
  }
  const bool do_act = (a.flags & 1u) != 0u;
  const bool do_add = (a.flags & 2u) != 0u;
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) {
    float v = simd_sum(acc[r]);
    if (lane == 0u && uint(r) < a.M) {
      if (do_act) v = m5_clamped_relu2(v, a.clamp_scale);
      const uint64_t yi = uint64_t(r) * a.y_stride + ni;
      Y[yi] = do_add ? OutT(float(Y[yi]) + v) : OutT(v);
    }
  }
}

template [[host_name("m5_q8_mv_bf16_r2")]] kernel void m5_q8_mv_mr_impl<bfloat, 2>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q8_mv_f32_r2")]] kernel void m5_q8_mv_mr_impl<float, 2>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q8_mv_bf16_r3")]] kernel void m5_q8_mv_mr_impl<bfloat, 3>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q8_mv_f32_r3")]] kernel void m5_q8_mv_mr_impl<float, 3>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q8_mv_bf16_r4")]] kernel void m5_q8_mv_mr_impl<bfloat, 4>(
    device const uint4*, device const uint4*, device const half*, device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("m5_q8_mv_f32_r4")]] kernel void m5_q8_mv_mr_impl<float, 4>(
    device const uint4*, device const uint4*, device const half*, device float*, constant LinearArgs&, uint, uint, uint);

// Small-M batched GEMV (M = 2..15, or tiny N during prefill like weights_proj N=4).
template <typename OutT, int RB>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_bf16_mv_impl(
    device const uint4* X [[buffer(0)]],
    device const uint4* W [[buffer(1)]],
    device OutT* Y [[buffer(2)]],
    constant LinearArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 4u + sg;
  const uint r0 = tg.y * uint(RB);
  if (n >= a.N || r0 >= a.M) return;
  const uint k8 = a.K >> 3u;
  const uint xs8 = a.x_stride >> 3u;
  device const uint4* wr = W + uint64_t(n) * k8;
  float acc[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) acc[r] = 0.0f;

  for (uint b = lane; b < k8; b += 32u) {
    const uint4 wq = wr[b];
    const float4 w0 = float4(as_type<bfloat4>(wq.xy));
    const float4 w1 = float4(as_type<bfloat4>(wq.zw));
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      if (r0 + uint(r) < a.M) {
        const uint4 xq = X[uint64_t(r0 + uint(r)) * xs8 + b];
        acc[r] += dot(float4(as_type<bfloat4>(xq.xy)), w0) + dot(float4(as_type<bfloat4>(xq.zw)), w1);
      }
    }
  }
  const bool do_act = (a.flags & 1u) != 0u;
  const bool do_add = (a.flags & 2u) != 0u;
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) {
    float v = simd_sum(acc[r]);
    if (lane == 0u && r0 + uint(r) < a.M) {
      if (do_act) v = m5_clamped_relu2(v, a.clamp_scale);
      const uint64_t yi = uint64_t(r0 + uint(r)) * a.y_stride + n;
      Y[yi] = do_add ? OutT(float(Y[yi]) + v) : OutT(v);
    }
  }
}

template [[host_name("m5_bf16_mv_bf16_r4")]] kernel void m5_bf16_mv_impl<bfloat, 4>(
    device const uint4*, device const uint4*, device bfloat*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_bf16_mv_f32_r4")]] kernel void m5_bf16_mv_impl<float, 4>(
    device const uint4*, device const uint4*, device float*, constant LinearArgs&, uint2, uint, uint);
template [[host_name("m5_bf16_mv_f32_r8")]] kernel void m5_bf16_mv_impl<float, 8>(
    device const uint4*, device const uint4*, device float*, constant LinearArgs&, uint2, uint, uint);

// Legacy tiled simdgroup MMA BF16 GEMM (fallback for M1-M4): BM=32, BN=64, BK=32, 128 threads.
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
  const uint sr = sg >> 1u;
  const uint sn = sg & 1u;
  const uint k8 = a.K / 8u;
  const uint xs8 = a.x_stride / 8u;
  const uint steps = a.K / 32u;

  simdgroup_float8x8 acc[2][4];
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

  auto stage = [&](uint buf, uint step) {
    const uint kb = step * 4u;
    const uint xr = tid >> 2u;
    const uint xc = tid & 3u;
    uint4 xv = uint4(0);
    if (r0 + xr < a.M) xv = X[uint64_t(r0 + xr) * xs8 + kb + xc];
    *(threadgroup uint4*)(xs[buf] + xr * MM_LD + xc * 8u) = xv;
    for (uint i = tid; i < 256u; i += 128u) {
      const uint wr = i >> 2u;
      const uint wc = i & 3u;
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

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Native Metal 4 NAX BF16 GEMM (0 B TG SRAM, 2D L2 swizzle, relaxed FP32 accumulation).
// Requires x_stride == K (always true for Mistral 5 scratch).
template <typename OutT, int BM, int BN, int NSG>
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]] void m5_bf16_nax_impl(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device OutT* Y [[buffer(2)]],
    constant LinearArgs& a [[buffer(3)]],
    uint2 tg_in [[threadgroup_position_in_grid]],
    uint2 tgs [[threadgroups_per_grid]]) {
  const uint2 tg = m5_swizzle_tg(tg_in, tgs, 8u);
  const uint m0 = tg.y * uint(BM);
  const uint n0 = tg.x * uint(BN);
  if (m0 >= a.M || n0 >= a.N) return;

  using namespace mpp::tensor_ops;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
      const_cast<device bfloat*>(X), dextents<int32_t, 2>(int(a.K), int(a.M)));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(
      const_cast<device bfloat*>(W), dextents<int32_t, 2>(int(a.K), int(a.N)));
  constexpr auto desc = matmul2d_descriptor(
      BM, BN, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto sA = tA.slice(0, int(m0));
  auto sB = tB.slice(0, int(n0));
  auto acc = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
  op.run(sA, sB, acc);

  const uint flags = a.flags;
  const uint64_t ldy = uint64_t(a.y_stride);
  const bool interior = (m0 + uint(BM) <= a.M) && (n0 + uint(BN) <= a.N);
  if (flags == 0u && interior) {
    device OutT* Yb = Y + uint64_t(m0) * ldy + n0;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        const auto idx = acc.get_multidimensional_index(i);
        Yb[uint64_t(idx[1]) * ldy + uint(idx[0])] = OutT(acc[i]);
      }
    }
    return;
  }
  const bool do_act = (flags & 1u) != 0u;
  const bool do_add = (flags & 2u) != 0u;
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto idx = acc.get_multidimensional_index(i);
      const uint r = m0 + uint(idx[1]);
      const uint c = n0 + uint(idx[0]);
      if (r < a.M && c < a.N) {
        float v = acc[i];
        if (do_act) v = m5_clamped_relu2(v, a.clamp_scale);
        const uint64_t yi = uint64_t(r) * ldy + c;
        Y[yi] = do_add ? OutT(float(Y[yi]) + v) : OutT(v);
      }
    }
  }
}

template [[host_name("m5_bf16_nax_bf16")]] kernel void m5_bf16_nax_impl<bfloat, 64, 128, 4>(
    device const bfloat*, device const bfloat*, device bfloat*, constant LinearArgs&, uint2, uint2);
template [[host_name("m5_bf16_nax_bf16_s")]] kernel void m5_bf16_nax_impl<bfloat, 32, 64, 4>(
    device const bfloat*, device const bfloat*, device bfloat*, constant LinearArgs&, uint2, uint2);
template [[host_name("m5_bf16_nax_f32")]] kernel void m5_bf16_nax_impl<float, 64, 64, 4>(
    device const bfloat*, device const bfloat*, device float*, constant LinearArgs&, uint2, uint2);
#endif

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

// Fixed head_k_dim=128, head_v_dim=64, 4 SGs/TG (128 threads), RPS vi rows per SG.
// RPS=2 -> 8 TGs/head * 24 heads = 192 TGs (fills all 80 M5 Ultra cores with 2.4 TGs/core).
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
template [[host_name("m5_gdp_recur_r1")]] kernel void m5_gdp_recur_impl<1>(
    device const bfloat*, device const float*, device const float*, device const float*,
    device float4*, device bfloat*, constant GdpArgs&, uint2, uint, uint);

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// --- Chunkwise WY Parallel Gated DeltaProduct (nh=3 flattened to 3*T, C=64, DK=128, DV=64) on Metal 4 NAX ---

struct GdpChunkArgs {
  uint rows, n_heads, q_dim, k_dim, qkv_c, qkv_stride, db_stride, nc;
  float decay_lower_bound;
  uint _pad;
  uint64_t off_q, off_k, off_v, off_w, off_u, off_kdt, off_m, off_lg, off_bt, off_gend;
};

// Stage 1: Fused row-parallel Conv1d+SiLU + L2-norm + scatter into flattened 3*rows GDN layout (padded to nc*64).
// Grid: (n_heads, ceil(nc*64 / 3), 1), threads: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_gdp_chunk_prep(
    device const bfloat* qkv_in [[buffer(0)]],
    device const bfloat4* conv_w [[buffer(1)]],
    device const bfloat* conv_state [[buffer(2)]],
    device const float* db [[buffer(3)]],
    device const float* a_log [[buffer(4)]],
    device const float* dt_bias [[buffer(5)]],
    device uchar* scr [[buffer(6)]],
    constant GdpChunkArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint DK = 128u, DV = 64u;
  const uint h = tg.x, t = tg.y;
  const uint s_pad = a.nc * 64u;
  const uint s0 = t * 3u;
  if (h >= a.n_heads || s0 >= s_pad) return;

  device bfloat* Q_buf = reinterpret_cast<device bfloat*>(scr + a.off_q) + uint64_t(h) * s_pad * DK;
  device bfloat* K_buf = reinterpret_cast<device bfloat*>(scr + a.off_k) + uint64_t(h) * s_pad * DK;
  device bfloat* V_buf = reinterpret_cast<device bfloat*>(scr + a.off_v) + uint64_t(h) * s_pad * DV;
  device float* LG_buf = reinterpret_cast<device float*>(scr + a.off_lg) + uint64_t(h) * s_pad;
  device float* BT_buf = reinterpret_cast<device float*>(scr + a.off_bt) + uint64_t(h) * s_pad;

  if (t >= a.rows) {
    #pragma clang loop unroll(full)
    for (uint hh = 0u; hh < 3u; ++hh) {
      const uint s = s0 + hh;
      if (s < s_pad) {
        Q_buf[uint64_t(s) * DK + tid] = bfloat(0.0f);
        K_buf[uint64_t(s) * DK + tid] = bfloat(0.0f);
        if (tid < DV) V_buf[uint64_t(s) * DV + tid] = bfloat(0.0f);
        if (tid == 0u) { LG_buf[s] = 0.0f; BT_buf[s] = 0.0f; }
      }
    }
    return;
  }

  auto conv_silu = [&](uint c) -> float {
    const float4 w = float4(conv_w[c]);
    const float x0 = (t >= 3u) ? float(qkv_in[uint64_t(t - 3u) * a.qkv_stride + c]) : float(conv_state[c * 3u + t]);
    const float x1 = (t >= 2u) ? float(qkv_in[uint64_t(t - 2u) * a.qkv_stride + c]) : float(conv_state[c * 3u + t + 1u]);
    const float x2 = (t >= 1u) ? float(qkv_in[uint64_t(t - 1u) * a.qkv_stride + c]) : float(conv_state[c * 3u + 2u]);
    const float x3 = float(qkv_in[uint64_t(t) * a.qkv_stride + c]);
    const float y = fma(x3, w.w, fma(x2, w.z, fma(x1, w.y, x0 * w.x)));
    return float(bfloat(y * m5_sigmoid(y)));
  };

  const float qv = conv_silu(h * DK + tid);
  const uint kb = a.q_dim + h * 3u * DK + tid;
  const float k0 = conv_silu(kb);
  const float k1 = conv_silu(kb + DK);
  const float k2 = conv_silu(kb + 2u * DK);

  threadgroup float4 sg_sq[4];
  const float4 my_sq = float4(simd_sum(qv * qv), simd_sum(k0 * k0), simd_sum(k1 * k1), simd_sum(k2 * k2));
  if (lane == 0u) sg_sq[sg] = my_sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float4 tot = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3] + 1e-6f;
  const float iq = metal::rsqrt(tot.x) * 0.08838834764831845f; // 1 / sqrt(128)
  const float ik0 = metal::rsqrt(tot.y), ik1 = metal::rsqrt(tot.z), ik2 = metal::rsqrt(tot.w);

  Q_buf[uint64_t(s0 + 0u) * DK + tid] = bfloat(0.0f);
  Q_buf[uint64_t(s0 + 1u) * DK + tid] = bfloat(0.0f);
  Q_buf[uint64_t(s0 + 2u) * DK + tid] = bfloat(qv * iq);
  K_buf[uint64_t(s0 + 0u) * DK + tid] = bfloat(k0 * ik0);
  K_buf[uint64_t(s0 + 1u) * DK + tid] = bfloat(k1 * ik1);
  K_buf[uint64_t(s0 + 2u) * DK + tid] = bfloat(k2 * ik2);

  if (tid < DV) {
    const uint vb = a.q_dim + a.k_dim + h * 3u * DV + tid;
    V_buf[uint64_t(s0 + 0u) * DV + tid] = bfloat(conv_silu(vb));
    V_buf[uint64_t(s0 + 1u) * DV + tid] = bfloat(conv_silu(vb + DV));
    V_buf[uint64_t(s0 + 2u) * DV + tid] = bfloat(conv_silu(vb + 2u * DV));
  }
  if (tid == 0u) {
    device const float* dbt = db + uint64_t(t) * a.db_stride;
    const float lg = max(-metal::exp(a_log[h]) * m5_softplus(dbt[h] + dt_bias[h]), a.decay_lower_bound);
    LG_buf[s0 + 0u] = lg;
    LG_buf[s0 + 1u] = 0.0f;
    LG_buf[s0 + 2u] = 0.0f;
    device const float* bh = dbt + a.n_heads + h * 3u;
    BT_buf[s0 + 0u] = m5_sigmoid(bh[0]);
    BT_buf[s0 + 1u] = m5_sigmoid(bh[1]);
    BT_buf[s0 + 2u] = m5_sigmoid(bh[2]);
  }
}

// Stage 2: Parallel WY prep per (h, chunk) on Metal 4 NAX: T=(I+A)^-1, M, W, U, Qd, KdT.
// Grid: (n_heads, nc, 1), threads: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_gdp_chunk_wy(
    device uchar* scr [[buffer(0)]],
    constant GdpChunkArgs& a [[buffer(1)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint C = 64u, DK = 128u, DV = 64u;
  const uint hv = tg.x, ch = tg.y;
  if (hv >= a.n_heads || ch >= a.nc) return;
  const uint s_pad = a.nc * C;
  const uint64_t row_base = uint64_t(hv) * s_pad + uint64_t(ch) * C;

  device bfloat* Q_c = reinterpret_cast<device bfloat*>(scr + a.off_q) + row_base * DK;
  device const bfloat* K_c = reinterpret_cast<device const bfloat*>(scr + a.off_k) + row_base * DK;
  device const bfloat* V_c = reinterpret_cast<device const bfloat*>(scr + a.off_v) + row_base * DV;
  device bfloat* W_c = reinterpret_cast<device bfloat*>(scr + a.off_w) + row_base * DK;
  device bfloat* U_c = reinterpret_cast<device bfloat*>(scr + a.off_u) + row_base * DV;
  device bfloat* KdT_c = reinterpret_cast<device bfloat*>(scr + a.off_kdt) + (uint64_t(hv) * a.nc + ch) * DK * C;
  device bfloat* M_c = reinterpret_cast<device bfloat*>(scr + a.off_m) + (uint64_t(hv) * a.nc + ch) * C * C;
  device const float* LG_c = reinterpret_cast<device const float*>(scr + a.off_lg) + row_base;
  device const float* BT_c = reinterpret_cast<device const float*>(scr + a.off_bt) + row_base;
  device float* Gend_buf = reinterpret_cast<device float*>(scr + a.off_gend);

  threadgroup float Tm[C * C];
  threadgroup float Tmp[32u * 32u];
  threadgroup float Gp[C];
  threadgroup float Bt[C];
  threadgroup float ExpG[C];

  if (tid < C) { Gp[tid] = LG_c[tid]; Bt[tid] = BT_c[tid]; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float acc = 0.0f;
    for (uint i = 0u; i < C; ++i) { acc += Gp[i]; Gp[i] = acc; }
    Gend_buf[uint64_t(hv) * a.nc + ch] = metal::exp(acc);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < C) ExpG[tid] = metal::exp(Gp[tid]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const short2 h = m5_nax_home(ushort(lane));
  const uint r0 = sg * 16u;
  using namespace mpp::tensor_ops;
  {
    constexpr auto shape_nt = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape_nt, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto kk0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto kk1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto qk0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto qk1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { kk0[e] = 0.0f; kk1[e] = 0.0f; qk0[e] = 0.0f; qk1[e] = 0.0f; }

    auto load_l = [&](thread decltype(left)& dst_l, device const bfloat* mat, uint mr, uint mc) {
      device const bfloat* p0 = mat + uint64_t(mr + uint(h.y)) * DK + mc + uint(h.x);
      const bfloat4 v0 = *(device const bfloat4*)p0;
      const bfloat4 v1 = *(device const bfloat4*)(p0 + 8u * DK);
      dst_l[0] = v0[0]; dst_l[1] = v0[1]; dst_l[2] = v0[2]; dst_l[3] = v0[3];
      dst_l[4] = v1[0]; dst_l[5] = v1[1]; dst_l[6] = v1[2]; dst_l[7] = v1[3];
    };
    auto load_r = [&](thread decltype(right)& dst_r, device const bfloat* mat, uint nr, uint mc) {
      device const bfloat* p0 = mat + uint64_t(nr + uint(h.y)) * DK + mc + uint(h.x);
      device const bfloat* p1 = p0 + 16u * DK;
      const bfloat4 v0 = *(device const bfloat4*)p0, v1 = *(device const bfloat4*)(p0 + 8u * DK);
      const bfloat4 v2 = *(device const bfloat4*)p1, v3 = *(device const bfloat4*)(p1 + 8u * DK);
      dst_r[0] = v0[0]; dst_r[1] = v0[1]; dst_r[2] = v0[2]; dst_r[3] = v0[3];
      dst_r[4] = v1[0]; dst_r[5] = v1[1]; dst_r[6] = v1[2]; dst_r[7] = v1[3];
      dst_r[8] = v2[0]; dst_r[9] = v2[1]; dst_r[10] = v2[2]; dst_r[11] = v2[3];
      dst_r[12] = v3[0]; dst_r[13] = v3[1]; dst_r[14] = v3[2]; dst_r[15] = v3[3];
    };
    for (uint k0 = 0u; k0 < DK; k0 += 16u) {
      load_r(right, K_c, 0u, k0);
      load_l(left, K_c, r0, k0); op.run(left, right, kk0);
      load_l(left, Q_c, r0, k0); op.run(left, right, qk0);
      load_r(right, K_c, 32u, k0);
      op.run(left, right, qk1);
      load_l(left, K_c, r0, k0); op.run(left, right, kk1);
    }
    auto write_am = [&](thread const decltype(kk0)& kk, thread const decltype(qk0)& qk, uint c0) {
      const uint ra = r0 + uint(h.y), rb = ra + 8u;
      const uint ca = c0 + uint(h.x), cb = ca + 16u;
      const float ga = Gp[ra], gb = Gp[rb], ba = Bt[ra], bb = Bt[rb];
      bfloat4 maa, mab, mba, mbb;
      #pragma clang loop unroll(full)
      for (short e = 0; e < 4; ++e) {
        const uint ja = ca + uint(e), jb = cb + uint(e);
        const float d_aa = (ja <= ra) ? metal::exp(ga - Gp[ja]) : 0.0f;
        const float d_ab = (jb <= ra) ? metal::exp(ga - Gp[jb]) : 0.0f;
        const float d_ba = (ja <= rb) ? metal::exp(gb - Gp[ja]) : 0.0f;
        const float d_bb = (jb <= rb) ? metal::exp(gb - Gp[jb]) : 0.0f;
        Tm[ra * C + ja] = (ja < ra) ? (ba * d_aa * kk[e]) : ((ja == ra) ? 1.0f : 0.0f);
        Tm[ra * C + jb] = (jb < ra) ? (ba * d_ab * kk[8 + e]) : ((jb == ra) ? 1.0f : 0.0f);
        Tm[rb * C + ja] = (ja < rb) ? (bb * d_ba * kk[4 + e]) : ((ja == rb) ? 1.0f : 0.0f);
        Tm[rb * C + jb] = (jb < rb) ? (bb * d_bb * kk[12 + e]) : ((jb == rb) ? 1.0f : 0.0f);
        maa[e] = bfloat((ja <= ra) ? (d_aa * qk[e]) : 0.0f);
        mab[e] = bfloat((jb <= ra) ? (d_ab * qk[8 + e]) : 0.0f);
        mba[e] = bfloat((ja <= rb) ? (d_ba * qk[4 + e]) : 0.0f);
        mbb[e] = bfloat((jb <= rb) ? (d_bb * qk[12 + e]) : 0.0f);
      }
      *(device bfloat4*)(M_c + ra * C + ca) = maa;
      *(device bfloat4*)(M_c + ra * C + cb) = mab;
      *(device bfloat4*)(M_c + rb * C + ca) = mba;
      *(device bfloat4*)(M_c + rb * C + cb) = mbb;
    };
    write_am(kk0, qk0, 0u);
    write_am(kk1, qk1, 32u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Block-16 inversion T = (I + A)^{-1} in Tm[64][64].
  {
    const uint b0 = sg * 16u;
    for (uint i = 1u; i < 16u; ++i) {
      float val = 0.0f;
      if (lane < i) {
        float acc = 0.0f;
        for (uint m = lane; m < i; ++m) acc = fma(Tm[(b0 + i) * C + (b0 + m)], Tm[(b0 + m) * C + (b0 + lane)], acc);
        val = -acc;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (lane < i) Tm[(b0 + i) * C + (b0 + lane)] = val;
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {
    const uint pair_id = sg >> 1u;
    const uint r_hi = (pair_id * 2u + 1u) * 16u, c_lo = (pair_id * 2u) * 16u;
    const uint ltid = (sg & 1u) * 32u + lane;
    threadgroup float* Bsub = Tmp + pair_id * 256u;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
      const uint idx = ltid + k * 64u, ri = idx >> 4u, ci = idx & 15u;
      float acc = 0.0f;
      for (uint m = ci; m < 16u; ++m) acc = fma(Tm[(r_hi + ri) * C + (c_lo + m)], Tm[(c_lo + m) * C + (c_lo + ci)], acc);
      Bsub[idx] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
      const uint idx = ltid + k * 64u, ri = idx >> 4u, ci = idx & 15u;
      float acc = 0.0f;
      for (uint m = 0u; m <= ri; ++m) acc = fma(Tm[(r_hi + ri) * C + (r_hi + m)], Bsub[m * 16u + ci], acc);
      Tm[(r_hi + ri) * C + (c_lo + ci)] = -acc;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
      const uint idx = tid + k * 128u, ri = idx >> 5u, ci = idx & 31u;
      float acc = 0.0f;
      for (uint m = ci; m < 32u; ++m) acc = fma(Tm[(32u + ri) * C + m], Tm[m * C + ci], acc);
      Tmp[idx] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
      const uint idx = tid + k * 128u, ri = idx >> 5u, ci = idx & 31u;
      float acc = 0.0f;
      for (uint m = 0u; m <= ri; ++m) acc = fma(Tm[(32u + ri) * C + (32u + m)], Tmp[m * 32u + ci], acc);
      Tm[(32u + ri) * C + ci] = -acc;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // W = T @ (beta * exp(G) * K) [64, 128], U = T @ (beta * V) [64, 64] via NAX.
  {
    constexpr auto shape_nn = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape_nn, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    for (uint n0 = 0u; n0 < DK; n0 += 32u) {
      const bool do_u = (n0 < DV);
      auto acc_w = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
      auto acc_u = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
      #pragma clang loop unroll(full)
      for (short e = 0; e < 16; ++e) { acc_w[e] = 0.0f; acc_u[e] = 0.0f; }
      for (uint k0 = 0u; k0 <= r0; k0 += 16u) {
        const threadgroup float* t0 = Tm + (r0 + uint(h.y)) * C + k0 + uint(h.x);
        #pragma clang loop unroll(full)
        for (short e = 0; e < 4; ++e) { left[e] = bfloat(t0[e]); left[4 + e] = bfloat(t0[8u * C + e]); }
        const uint kr0 = k0 + uint(h.y), kr1 = kr0 + 8u;
        const float bw0 = Bt[kr0] * ExpG[kr0], bw1 = Bt[kr1] * ExpG[kr1];
        {
          device const bfloat* p0 = K_c + uint64_t(kr0) * DK + n0 + uint(h.x);
          device const bfloat* p1 = K_c + uint64_t(kr1) * DK + n0 + uint(h.x);
          const bfloat4 a0 = *(device const bfloat4*)p0, a1 = *(device const bfloat4*)p1;
          const bfloat4 b0 = *(device const bfloat4*)(p0 + 16u), b1 = *(device const bfloat4*)(p1 + 16u);
          #pragma clang loop unroll(full)
          for (short e = 0; e < 4; ++e) {
            right[e] = bfloat(float(a0[e]) * bw0); right[4 + e] = bfloat(float(a1[e]) * bw1);
            right[8 + e] = bfloat(float(b0[e]) * bw0); right[12 + e] = bfloat(float(b1[e]) * bw1);
          }
          op.run(left, right, acc_w);
        }
        if (do_u) {
          const float bu0 = Bt[kr0], bu1 = Bt[kr1];
          device const bfloat* p0 = V_c + uint64_t(kr0) * DV + n0 + uint(h.x);
          device const bfloat* p1 = V_c + uint64_t(kr1) * DV + n0 + uint(h.x);
          const bfloat4 a0 = *(device const bfloat4*)p0, a1 = *(device const bfloat4*)p1;
          const bfloat4 b0 = *(device const bfloat4*)(p0 + 16u), b1 = *(device const bfloat4*)(p1 + 16u);
          #pragma clang loop unroll(full)
          for (short e = 0; e < 4; ++e) {
            right[e] = bfloat(float(a0[e]) * bu0); right[4 + e] = bfloat(float(a1[e]) * bu1);
            right[8 + e] = bfloat(float(b0[e]) * bu0); right[12 + e] = bfloat(float(b1[e]) * bu1);
          }
          op.run(left, right, acc_u);
        }
      }
      const uint ra = r0 + uint(h.y), rb = ra + 8u, ca = n0 + uint(h.x), cb = ca + 16u;
      device bfloat* wa = W_c + uint64_t(ra) * DK, *wb = W_c + uint64_t(rb) * DK;
      *(device bfloat4*)(wa + ca) = bfloat4(bfloat(acc_w[0]), bfloat(acc_w[1]), bfloat(acc_w[2]), bfloat(acc_w[3]));
      *(device bfloat4*)(wa + cb) = bfloat4(bfloat(acc_w[8]), bfloat(acc_w[9]), bfloat(acc_w[10]), bfloat(acc_w[11]));
      *(device bfloat4*)(wb + ca) = bfloat4(bfloat(acc_w[4]), bfloat(acc_w[5]), bfloat(acc_w[6]), bfloat(acc_w[7]));
      *(device bfloat4*)(wb + cb) = bfloat4(bfloat(acc_w[12]), bfloat(acc_w[13]), bfloat(acc_w[14]), bfloat(acc_w[15]));
      if (do_u) {
        device bfloat* ua = U_c + uint64_t(ra) * DV, *ub = U_c + uint64_t(rb) * DV;
        *(device bfloat4*)(ua + ca) = bfloat4(bfloat(acc_u[0]), bfloat(acc_u[1]), bfloat(acc_u[2]), bfloat(acc_u[3]));
        *(device bfloat4*)(ua + cb) = bfloat4(bfloat(acc_u[8]), bfloat(acc_u[9]), bfloat(acc_u[10]), bfloat(acc_u[11]));
        *(device bfloat4*)(ub + ca) = bfloat4(bfloat(acc_u[4]), bfloat(acc_u[5]), bfloat(acc_u[6]), bfloat(acc_u[7]));
        *(device bfloat4*)(ub + cb) = bfloat4(bfloat(acc_u[12]), bfloat(acc_u[13]), bfloat(acc_u[14]), bfloat(acc_u[15]));
      }
    }
  }

  // Scale Q -> Qd = exp(G) * Q in-place, and write KdT[dk, t] = exp(G_end - G[t]) * K[t, dk].
  const float g_end = Gp[C - 1u];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup bfloat* Ktg = reinterpret_cast<threadgroup bfloat*>(Tm);
  const uint q_r = tid >> 5u, q_c = (tid & 31u) << 2u;
  #pragma clang loop unroll(full)
  for (uint ti = 0u; ti < 16u; ++ti) {
    const uint t = q_r + ti * 4u;
    device bfloat4* qp = reinterpret_cast<device bfloat4*>(Q_c + uint64_t(t) * DK + q_c);
    *qp = bfloat4(float4(*qp) * ExpG[t]);
  }
  #pragma clang loop unroll(full)
  for (uint half_d = 0u; half_d < 2u; ++half_d) {
    const uint d0 = half_d * 64u, r_ld = tid >> 4u, c_ld = (tid & 15u) << 2u;
    #pragma clang loop unroll(full)
    for (uint ti = 0u; ti < 8u; ++ti) {
      const uint t = r_ld + ti * 8u;
      const bfloat4 kv = *(device const bfloat4*)(K_c + uint64_t(t) * DK + d0 + c_ld);
      *(threadgroup bfloat4*)(Ktg + t * 68u + c_ld) = bfloat4(float4(kv) * metal::exp(g_end - Gp[t]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint d_st = tid >> 4u, t_st = (tid & 15u) << 2u;
    #pragma clang loop unroll(full)
    for (uint di = 0u; di < 8u; ++di) {
      const uint d = d_st + di * 8u;
      *(device bfloat4*)(KdT_c + uint64_t(d0 + d) * C + t_st) =
          bfloat4(Ktg[(t_st + 0u) * 68u + d], Ktg[(t_st + 1u) * 68u + d],
                  Ktg[(t_st + 2u) * 68u + d], Ktg[(t_st + 3u) * 68u + d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Stage 3: Inter-chunk state recurrence + output emit (only s % 3 == 2) on Metal 4 NAX.
// Grid: (2, n_heads, 1), threads: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_gdp_chunk_recur(
    device float* ssm [[buffer(0)]],
    device const uchar* scr [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant GdpChunkArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint C = 64u, DK = 128u, DV = 64u, LD = 36u;
  const uint sub = tg.x, hv = tg.y;
  if (hv >= a.n_heads || sub >= 2u) return;
  const uint v0 = sub * 32u, s_pad = a.nc * C;
  const short2 h = m5_nax_home(ushort(lane));

  device const bfloat* Qd_h = reinterpret_cast<device const bfloat*>(scr + a.off_q) + uint64_t(hv) * s_pad * DK;
  device const bfloat* W_h = reinterpret_cast<device const bfloat*>(scr + a.off_w) + uint64_t(hv) * s_pad * DK;
  device const bfloat* U_h = reinterpret_cast<device const bfloat*>(scr + a.off_u) + uint64_t(hv) * s_pad * DV;
  device const bfloat* KdT_h = reinterpret_cast<device const bfloat*>(scr + a.off_kdt) + uint64_t(hv) * a.nc * DK * C;
  device const bfloat* M_h = reinterpret_cast<device const bfloat*>(scr + a.off_m) + uint64_t(hv) * a.nc * C * C;
  device const float* Gend_h = reinterpret_cast<device const float*>(scr + a.off_gend) + uint64_t(hv) * a.nc;

  threadgroup bfloat Hb[DK * LD];
  threadgroup bfloat Unet[C * LD];

  using namespace mpp::tensor_ops;
  constexpr auto shape_nn = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_nn, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto h0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto h1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

  const uint dk0 = sg * 32u;
  device float* Sh = ssm + uint64_t(hv) * DV * DK;
  auto load_h = [&](thread decltype(h0)& hh, uint dkb) {
    const uint k_a = dkb + uint(h.y), k_b = k_a + 8u, v_a = v0 + uint(h.x), v_b = v_a + 16u;
    #pragma clang loop unroll(full)
    for (short e = 0; e < 4; ++e) {
      hh[e] = Sh[uint64_t(v_a + uint(e)) * DK + k_a];
      hh[4 + e] = Sh[uint64_t(v_a + uint(e)) * DK + k_b];
      hh[8 + e] = Sh[uint64_t(v_b + uint(e)) * DK + k_a];
      hh[12 + e] = Sh[uint64_t(v_b + uint(e)) * DK + k_b];
    }
  };
  load_h(h0, dk0); load_h(h1, dk0 + 16u);

  auto load_tg_r = [&](thread decltype(right)& dst_r, const threadgroup bfloat* base, uint k0) {
    const threadgroup bfloat* q0 = base + (k0 + uint(h.y)) * LD + uint(h.x);
    const bfloat4 a0 = *(const threadgroup bfloat4*)q0, a1 = *(const threadgroup bfloat4*)(q0 + 8u * LD);
    const bfloat4 b0 = *(const threadgroup bfloat4*)(q0 + 16u), b1 = *(const threadgroup bfloat4*)(q0 + 16u + 8u * LD);
    dst_r[0] = a0[0]; dst_r[1] = a0[1]; dst_r[2] = a0[2]; dst_r[3] = a0[3];
    dst_r[4] = a1[0]; dst_r[5] = a1[1]; dst_r[6] = a1[2]; dst_r[7] = a1[3];
    dst_r[8] = b0[0]; dst_r[9] = b0[1]; dst_r[10] = b0[2]; dst_r[11] = b0[3];
    dst_r[12] = b1[0]; dst_r[13] = b1[1]; dst_r[14] = b1[2]; dst_r[15] = b1[3];
  };
  auto load_dev_l = [&](thread decltype(left)& dst_l, device const bfloat* mat, uint ld, uint r0, uint k0) {
    device const bfloat* p0 = mat + uint64_t(r0 + uint(h.y)) * ld + k0 + uint(h.x);
    const bfloat4 v0b = *(device const bfloat4*)p0, v1b = *(device const bfloat4*)(p0 + 8u * ld);
    dst_l[0] = v0b[0]; dst_l[1] = v0b[1]; dst_l[2] = v0b[2]; dst_l[3] = v0b[3];
    dst_l[4] = v1b[0]; dst_l[5] = v1b[1]; dst_l[6] = v1b[2]; dst_l[7] = v1b[3];
  };

  const uint r_sg = sg * 16u;
  for (uint ch = 0u; ch < a.nc; ++ch) {
    auto stage_h = [&](thread const decltype(h0)& hh, uint dkb) {
      threadgroup bfloat* qa = Hb + (dkb + uint(h.y)) * LD + uint(h.x);
      threadgroup bfloat* qb = qa + 8u * LD;
      *(threadgroup bfloat4*)qa = bfloat4(bfloat(hh[0]), bfloat(hh[1]), bfloat(hh[2]), bfloat(hh[3]));
      *(threadgroup bfloat4*)(qa + 16u) = bfloat4(bfloat(hh[8]), bfloat(hh[9]), bfloat(hh[10]), bfloat(hh[11]));
      *(threadgroup bfloat4*)qb = bfloat4(bfloat(hh[4]), bfloat(hh[5]), bfloat(hh[6]), bfloat(hh[7]));
      *(threadgroup bfloat4*)(qb + 16u) = bfloat4(bfloat(hh[12]), bfloat(hh[13]), bfloat(hh[14]), bfloat(hh[15]));
    };
    stage_h(h0, dk0); stage_h(h1, dk0 + 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint64_t c_off = uint64_t(ch) * C;
    device const bfloat* W_c = W_h + c_off * DK;
    device const bfloat* U_c = U_h + c_off * DV;
    device const bfloat* Qd_c = Qd_h + c_off * DK;
    device const bfloat* KdT_c = KdT_h + uint64_t(ch) * DK * C;
    device const bfloat* M_c = M_h + uint64_t(ch) * C * C;

    auto u_acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto o_acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { u_acc[e] = 0.0f; o_acc[e] = 0.0f; }
    for (uint k0 = 0u; k0 < DK; k0 += 16u) {
      load_tg_r(right, Hb, k0);
      load_dev_l(left, W_c, DK, r_sg, k0); op.run(left, right, u_acc);
      load_dev_l(left, Qd_c, DK, r_sg, k0); op.run(left, right, o_acc);
    }
    {
      const uint ra = r_sg + uint(h.y), rb = ra + 8u, ca = uint(h.x), cb = ca + 16u;
      device const bfloat* ua = U_c + uint64_t(ra) * DV + v0;
      device const bfloat* ub = U_c + uint64_t(rb) * DV + v0;
      threadgroup bfloat* da = Unet + ra * LD, *db_t = Unet + rb * LD;
      *(threadgroup bfloat4*)(da + ca) = bfloat4(float4(*(device const bfloat4*)(ua + ca)) - float4(u_acc[0], u_acc[1], u_acc[2], u_acc[3]));
      *(threadgroup bfloat4*)(da + cb) = bfloat4(float4(*(device const bfloat4*)(ua + cb)) - float4(u_acc[8], u_acc[9], u_acc[10], u_acc[11]));
      *(threadgroup bfloat4*)(db_t + ca) = bfloat4(float4(*(device const bfloat4*)(ub + ca)) - float4(u_acc[4], u_acc[5], u_acc[6], u_acc[7]));
      *(threadgroup bfloat4*)(db_t + cb) = bfloat4(float4(*(device const bfloat4*)(ub + cb)) - float4(u_acc[12], u_acc[13], u_acc[14], u_acc[15]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t0 = 0u; t0 <= r_sg; t0 += 16u) {
      load_dev_l(left, M_c, C, r_sg, t0);
      load_tg_r(right, Unet, t0);
      op.run(left, right, o_acc);
    }
    {
      const uint ra = uint(c_off) + r_sg + uint(h.y), rb = ra + 8u;
      const uint ca = v0 + uint(h.x), cb = ca + 16u;
      if ((ra % 3u) == 2u) {
        const uint tr = ra / 3u;
        if (tr < a.rows) {
          device bfloat* oa = out + (uint64_t(tr) * a.n_heads + hv) * DV;
          *(device bfloat4*)(oa + ca) = bfloat4(bfloat(o_acc[0]), bfloat(o_acc[1]), bfloat(o_acc[2]), bfloat(o_acc[3]));
          *(device bfloat4*)(oa + cb) = bfloat4(bfloat(o_acc[8]), bfloat(o_acc[9]), bfloat(o_acc[10]), bfloat(o_acc[11]));
        }
      }
      if ((rb % 3u) == 2u) {
        const uint tr = rb / 3u;
        if (tr < a.rows) {
          device bfloat* ob = out + (uint64_t(tr) * a.n_heads + hv) * DV;
          *(device bfloat4*)(ob + ca) = bfloat4(bfloat(o_acc[4]), bfloat(o_acc[5]), bfloat(o_acc[6]), bfloat(o_acc[7]));
          *(device bfloat4*)(ob + cb) = bfloat4(bfloat(o_acc[12]), bfloat(o_acc[13]), bfloat(o_acc[14]), bfloat(o_acc[15]));
        }
      }
    }

    const float g_end = Gend_h[ch];
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { h0[e] *= g_end; h1[e] *= g_end; }
    for (uint t0 = 0u; t0 < C; t0 += 16u) {
      load_tg_r(right, Unet, t0);
      load_dev_l(left, KdT_c, C, dk0, t0); op.run(left, right, h0);
      load_dev_l(left, KdT_c, C, dk0 + 16u, t0); op.run(left, right, h1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  auto store_h = [&](thread const decltype(h0)& hh, uint dkb) {
    const uint k_a = dkb + uint(h.y), k_b = k_a + 8u, v_a = v0 + uint(h.x), v_b = v_a + 16u;
    #pragma clang loop unroll(full)
    for (short e = 0; e < 4; ++e) {
      Sh[uint64_t(v_a + uint(e)) * DK + k_a] = hh[e];
      Sh[uint64_t(v_a + uint(e)) * DK + k_b] = hh[4 + e];
      Sh[uint64_t(v_b + uint(e)) * DK + k_a] = hh[8 + e];
      Sh[uint64_t(v_b + uint(e)) * DK + k_b] = hh[12 + e];
    }
  };
  store_h(h0, dk0); store_h(h1, dk0 + 16u);
}
#endif

struct GatedNormArgs {
  uint rows, n_heads, qkv_stride, gate_off;
  float eps;
};

// RMSNormGated(norm_before_gate=False, activation="silu", group_size=64).
// 1 SG (32 lanes) per head, 2 elements/lane -> ZERO threadgroup barriers!
// Grid: (n_heads, rows, 1), threads: (32, 1, 1).
[[kernel, max_total_threads_per_threadgroup(32)]] void m5_rmsnorm_gated(
    device bfloat2* x [[buffer(0)]],
    device const bfloat2* qkv_in [[buffer(1)]],
    device const bfloat2* w [[buffer(2)]],
    constant GatedNormArgs& a [[buffer(3)]],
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
  x[uint64_t(r) * out_d2 + idx] = bfloat2(u * inv * float2(w[idx]));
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
  uint rows, pos, row_off, stride, n_heads;
  float scale;
};

// Grid: (ceil(max_kv / 4), batch_rows, 1), threads: (128, 1, 1) -> 1 simdgroup (32 lanes) per key j.
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_dsa_scores(
    device const bfloat4* iq [[buffer(0)]],
    device const float* iw [[buffer(1)]],
    device const bfloat4* ik_cache [[buffer(2)]],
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

  const float4 kv = float4(ik_cache[uint64_t(j) * 32u + lane]);
  device const float* wr = iw + uint64_t(r) * a.n_heads;
  device const bfloat4* qp = iq + uint64_t(r) * a.n_heads * 32u + lane;
  float total = 0.0f;
  for (uint hd = 0u; hd < a.n_heads; ++hd) {
    total = fma(wr[hd] * a.scale, max(0.0f, simd_sum(dot(float4(qp[hd * 32u]), kv))), total);
  }
  if (lane == 0u) {
    uint u = as_type<uint>(isnan(total) ? -INFINITY : total);
    u = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    scores_u[uint64_t(br) * a.stride + j] = u;
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Metal 4 NAX DSA indexer scores: BM=16 query rows, BN=128 keys (4 SGs x 32 keys), 0 B TG SRAM.
// Grid: (ceil(max_kv / 128), ceil(batch_rows / 16), 1), threads: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_dsa_scores_nax(
    device const bfloat* iq [[buffer(0)]],
    device const float* iw [[buffer(1)]],
    device const bfloat* ik_cache [[buffer(2)]],
    device uint* scores_u [[buffer(3)]],
    constant DsaScoreArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint j_base = tg.x * 128u + sg * 32u;
  const uint br_base = tg.y * 16u;
  if (br_base >= a.rows) return;
  const short2 h = m5_nax_home(ushort(lane));
  const uint hy = uint(h.y), hx = uint(h.x);
  const uint br0 = br_base + hy, br1 = br0 + 8u;
  const uint r0 = a.row_off + br0, r1 = a.row_off + br1;
  const bool rok0 = br0 < a.rows, rok1 = br1 < a.rows;
  const uint max_kv = a.pos + a.row_off + min(br_base + 16u, a.rows);
  if (j_base >= max_kv) return;
  const uint j0 = j_base + hy, j1 = j0 + 8u, j2 = j0 + 16u, j3 = j0 + 24u;
  const bool jok0 = j0 < max_kv, jok1 = j1 < max_kv, jok2 = j2 < max_kv, jok3 = j3 < max_kv;

  device const float* w0p = rok0 ? (iw + uint64_t(r0) * a.n_heads) : nullptr;
  device const float* w1p = rok1 ? (iw + uint64_t(r1) * a.n_heads) : nullptr;

  float tot[16];
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) tot[e] = 0.0f;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto lq = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto rk = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  const bfloat4 zbf = bfloat4(bfloat(0.0f));
  device const bfloat* kp0 = ik_cache + uint64_t(jok0 ? j0 : 0u) * 128u + hx;
  device const bfloat* kp1 = ik_cache + uint64_t(jok1 ? j1 : 0u) * 128u + hx;
  device const bfloat* kp2 = ik_cache + uint64_t(jok2 ? j2 : 0u) * 128u + hx;
  device const bfloat* kp3 = ik_cache + uint64_t(jok3 ? j3 : 0u) * 128u + hx;

  for (uint hd = 0u; hd < a.n_heads; ++hd) {
    auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lq)>, metal::remove_addrspace_t<decltype(rk)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
    device const bfloat* qp0 = iq + (uint64_t(rok0 ? r0 : 0u) * a.n_heads + hd) * 128u + hx;
    device const bfloat* qp1 = iq + (uint64_t(rok1 ? r1 : 0u) * a.n_heads + hd) * 128u + hx;
    for (uint k0 = 0u; k0 < 128u; k0 += 16u) {
      const bfloat4 qa = rok0 ? *(device const bfloat4*)(qp0 + k0) : zbf;
      const bfloat4 qb = rok1 ? *(device const bfloat4*)(qp1 + k0) : zbf;
      lq[0] = qa[0]; lq[1] = qa[1]; lq[2] = qa[2]; lq[3] = qa[3];
      lq[4] = qb[0]; lq[5] = qb[1]; lq[6] = qb[2]; lq[7] = qb[3];
      const bfloat4 k_0 = jok0 ? *(device const bfloat4*)(kp0 + k0) : zbf;
      const bfloat4 k_1 = jok1 ? *(device const bfloat4*)(kp1 + k0) : zbf;
      const bfloat4 k_2 = jok2 ? *(device const bfloat4*)(kp2 + k0) : zbf;
      const bfloat4 k_3 = jok3 ? *(device const bfloat4*)(kp3 + k0) : zbf;
      rk[0] = k_0[0]; rk[1] = k_0[1]; rk[2] = k_0[2]; rk[3] = k_0[3];
      rk[4] = k_1[0]; rk[5] = k_1[1]; rk[6] = k_1[2]; rk[7] = k_1[3];
      rk[8] = k_2[0]; rk[9] = k_2[1]; rk[10] = k_2[2]; rk[11] = k_2[3];
      rk[12] = k_3[0]; rk[13] = k_3[1]; rk[14] = k_3[2]; rk[15] = k_3[3];
      op.run(lq, rk, acc);
    }
    const float f0 = rok0 ? (w0p[hd] * a.scale) : 0.0f;
    const float f1 = rok1 ? (w1p[hd] * a.scale) : 0.0f;
    #pragma clang loop unroll(full)
    for (short e = 0; e < 4; ++e) {
      tot[e] = fma(f0, max(0.0f, acc[e]), tot[e]);
      tot[8 + e] = fma(f0, max(0.0f, acc[8 + e]), tot[8 + e]);
      tot[4 + e] = fma(f1, max(0.0f, acc[4 + e]), tot[4 + e]);
      tot[12 + e] = fma(f1, max(0.0f, acc[12 + e]), tot[12 + e]);
    }
  }

  auto enc = [](float v) -> uint {
    uint u = as_type<uint>(isnan(v) ? -INFINITY : v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
  };
  auto store_r = [&](uint br, uint r, bool rok, short o_lo, short o_hi) {
    if (!rok) return;
    const uint kv_len = a.pos + r + 1u;
    device uint* dst = scores_u + uint64_t(br) * a.stride;
    const uint c_lo = j_base + hx, c_hi = c_lo + 16u;
    if (c_lo + 4u <= kv_len) {
      *(device uint4*)(dst + c_lo) = uint4(enc(tot[o_lo]), enc(tot[o_lo + 1]), enc(tot[o_lo + 2]), enc(tot[o_lo + 3]));
    } else {
      for (uint e = 0u; e < 4u; ++e) if (c_lo + e < kv_len) dst[c_lo + e] = enc(tot[o_lo + short(e)]);
    }
    if (c_hi + 4u <= kv_len) {
      *(device uint4*)(dst + c_hi) = uint4(enc(tot[o_hi]), enc(tot[o_hi + 1]), enc(tot[o_hi + 2]), enc(tot[o_hi + 3]));
    } else {
      for (uint e = 0u; e < 4u; ++e) if (c_hi + e < kv_len) dst[c_hi + e] = enc(tot[o_hi + short(e)]);
    }
  };
  store_r(br0, r0, rok0, 0, 8);
  store_r(br1, r1, rok1, 4, 12);
}
#endif

struct DsaTopkArgs {
  uint rows, pos, row_off, stride, topk;
};

// Exact 4-pass 256-bin radix select per row. Grid: (batch_rows, 1, 1), threads: (256, 1, 1).
kernel void m5_dsa_topk(device const uint* scores_u [[buffer(0)]],
                        device uint* out_idx [[buffer(1)]],
                        constant DsaTopkArgs& a [[buffer(2)]],
                        uint br [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  if (br >= a.rows) return;
  const uint r = a.row_off + br;
  const uint kv_len = a.pos + r + 1u;
  if (kv_len <= a.topk) return;
  device const uint* su = scores_u + uint64_t(br) * a.stride;
  device uint* dst = out_idx + uint64_t(r) * a.topk;

  threadgroup atomic_uint hist[256];
  threadgroup uint sg_tot[8];
  threadgroup uint chosen_prefix;
  threadgroup uint chosen_rem;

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
    // Parallel descending prefix sum over 256 bins (bin = 255 - tid).
    const uint rev_b = 255u - tid;
    const uint cnt = atomic_load_explicit(&hist[rev_b], memory_order_relaxed);
    const uint incl = simd_prefix_inclusive_sum(cnt);
    if (lane == 31u) sg_tot[sg] = incl;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0u;
    for (uint g = 0u; g < sg; ++g) base += sg_tot[g];
    const uint hi = base + incl;
    const uint lo = hi - cnt;
    const uint rem = chosen_rem;
    if (lo < rem && rem <= hi) {
      chosen_prefix = pref | (rev_b << shift);
      chosen_rem = rem - lo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Deterministic ascending compaction via chunked prefix sums (no atomic races on order or ties).
  const uint thresh = chosen_prefix;
  const uint rem_eq = chosen_rem;
  uint eq_seen = 0u;
  uint out_pos = 0u;
  for (uint base = 0u; base < kv_len && out_pos < a.topk; base += 256u) {
    const uint j = base + tid;
    const uint u = (j < kv_len) ? su[j] : 0u;
    const bool gt = (j < kv_len) && (u > thresh);
    const bool eq = (j < kv_len) && (u == thresh);
    const uint eq_ex = simd_prefix_exclusive_sum(uint(eq));
    if (lane == 31u) sg_tot[sg] = eq_ex + uint(eq);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint eq_base = 0u, eq_total = 0u;
    for (uint g = 0u; g < 8u; ++g) {
      if (g < sg) eq_base += sg_tot[g];
      eq_total += sg_tot[g];
    }
    const bool take = gt || (eq && (eq_seen + eq_base + eq_ex) < rem_eq);
    eq_seen += eq_total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tk_ex = simd_prefix_exclusive_sum(uint(take));
    if (lane == 31u) sg_tot[sg] = tk_ex + uint(take);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tk_base = 0u, tk_total = 0u;
    for (uint g = 0u; g < 8u; ++g) {
      if (g < sg) tk_base += sg_tot[g];
      tk_total += sg_tot[g];
    }
    if (take && (out_pos + tk_base + tk_ex) < a.topk) {
      dst[out_pos + tk_base + tk_ex] = j;
    }
    out_pos += tk_total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

struct MqaArgs {
  uint rows, pos, n_heads, qkv_stride, topk, splits;
  float scale;
};

inline uint m5_mqa_row_splits(uint kv_len, uint topk, uint max_splits) {
  const uint eff = min(kv_len, topk);
  const uint want = (eff <= 128u) ? 1u : (eff <= 512u ? 8u : (eff <= 1024u ? 16u : max_splits));
  return min(want, max_splits);
}

// Barrier-free split-K MQA for decode (rows==1..4): bit-for-bit identical per row via per-row split count.
// 1 SG (32 lanes) per (head, split, row), 8 dims/lane (two float4s = 256 dims).
// Grid: (ceil(n_heads/4), splits, rows), threads: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_mqa_split(
    device const uint4* qkv [[buffer(0)]],
    device const uint4* k_cache [[buffer(1)]],
    device const uint4* v_cache [[buffer(2)]],
    device const uint* topk_idx [[buffer(3)]],
    device float4* part_o [[buffer(4)]],
    device float* part_ml [[buffer(5)]],
    constant MqaArgs& a [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x * 4u + sg;
  const uint sp = tg.y;
  const uint r = tg.z;
  if (h >= a.n_heads || r >= a.rows) return;
  const uint kv_len = a.pos + r + 1u;
  const uint r_splits = m5_mqa_row_splits(kv_len, a.topk, a.splits);
  if (sp >= r_splits) return;
  const bool sparse = kv_len > a.topk;
  const uint n_keys = sparse ? a.topk : kv_len;
  const uint chunk = (n_keys + r_splits - 1u) / r_splits;
  const uint start = sp * chunk;
  const uint end = min(n_keys, start + chunk);

  const uint4 qq = qkv[uint64_t(r) * (a.qkv_stride >> 3u) + h * 32u + lane];
  const float4 q0 = float4(as_type<bfloat4>(qq.xy)) * a.scale;
  const float4 q1 = float4(as_type<bfloat4>(qq.zw)) * a.scale;
  device const uint* idx = sparse ? (topk_idx + uint64_t(r) * a.topk) : nullptr;

  float m = -INFINITY;
  float l = 0.0f;
  float4 acc0 = float4(0.0f);
  float4 acc1 = float4(0.0f);

  for (uint i = start; i < end; ++i) {
    const uint j = sparse ? idx[i] : i;
    const uint64_t off = uint64_t(j) * 32u + lane;
    const uint4 kk = k_cache[off];
    const float score = simd_sum(dot(q0, float4(as_type<bfloat4>(kk.xy))) + dot(q1, float4(as_type<bfloat4>(kk.zw))));
    const float nm = max(m, score);
    const float alpha = (m == -INFINITY) ? 0.0f : metal::exp(m - nm);
    const float p = metal::exp(score - nm);
    l = fma(l, alpha, p);
    const uint4 vv = v_cache[off];
    acc0 = fma(p, float4(as_type<bfloat4>(vv.xy)), acc0 * alpha);
    acc1 = fma(p, float4(as_type<bfloat4>(vv.zw)), acc1 * alpha);
    m = nm;
  }
  const uint slot = (r * a.n_heads + h) * a.splits + sp;
  part_o[uint64_t(slot) * 64u + lane * 2u + 0u] = acc0;
  part_o[uint64_t(slot) * 64u + lane * 2u + 1u] = acc1;
  if (lane == 0u) {
    part_ml[slot * 2u] = m;
    part_ml[slot * 2u + 1u] = l;
  }
}

kernel void m5_mqa_merge(device const float* part_o [[buffer(0)]],
                         device const float* part_ml [[buffer(1)]],
                         device bfloat* out [[buffer(2)]],
                         constant MqaArgs& a [[buffer(3)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
  const uint h = tg.x;
  const uint r = tg.y;
  if (h >= a.n_heads || r >= a.rows) return;
  const uint kv_len = a.pos + r + 1u;
  const uint r_splits = m5_mqa_row_splits(kv_len, a.topk, a.splits);
  const uint base_slot = (r * a.n_heads + h) * a.splits;
  float gm = -INFINITY;
  for (uint sp = 0u; sp < r_splits; ++sp) {
    gm = max(gm, part_ml[(base_slot + sp) * 2u]);
  }
  float gl = 0.0f;
  float go = 0.0f;
  if (gm > -INFINITY) {
    for (uint sp = 0u; sp < r_splits; ++sp) {
      const uint slot = base_slot + sp;
      const float m = part_ml[slot * 2u];
      const float l = part_ml[slot * 2u + 1u];
      if (l > 0.0f) {
        const float s = metal::exp(m - gm);
        gl = fma(l, s, gl);
        go = fma(part_o[uint64_t(slot) * 256u + tid], s, go);
      }
    }
  }
  out[(uint64_t(r) * a.n_heads + h) * 256u + tid] = bfloat(gl > 0.0f ? go / gl : 0.0f);
}

// Barrier-free general MQA fallback (M1-M4): 1 SG per (head, row), 8 dims/lane.
// Grid: (ceil(n_heads/4), rows, 1), threads: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_mqa_attn(
    device const uint4* qkv [[buffer(0)]],
    device const uint4* k_cache [[buffer(1)]],
    device const uint4* v_cache [[buffer(2)]],
    device const uint* topk_idx [[buffer(3)]],
    device uint4* out [[buffer(4)]],
    constant MqaArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x * 4u + sg;
  const uint r = tg.y;
  if (h >= a.n_heads || r >= a.rows) return;
  const uint kv_len = a.pos + r + 1u;
  const bool sparse = kv_len > a.topk;
  const uint n_keys = sparse ? a.topk : kv_len;
  const uint4 qq = qkv[uint64_t(r) * (a.qkv_stride >> 3u) + h * 32u + lane];
  const float4 q0 = float4(as_type<bfloat4>(qq.xy)) * a.scale;
  const float4 q1 = float4(as_type<bfloat4>(qq.zw)) * a.scale;
  device const uint* idx = sparse ? (topk_idx + uint64_t(r) * a.topk) : nullptr;

  float m = -INFINITY;
  float l = 0.0f;
  float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
  for (uint i = 0u; i < n_keys; ++i) {
    const uint j = sparse ? idx[i] : i;
    const uint64_t off = uint64_t(j) * 32u + lane;
    const uint4 kk = k_cache[off];
    const float score = simd_sum(dot(q0, float4(as_type<bfloat4>(kk.xy))) + dot(q1, float4(as_type<bfloat4>(kk.zw))));
    const float nm = max(m, score);
    const float alpha = (m == -INFINITY) ? 0.0f : metal::exp(m - nm);
    const float p = metal::exp(score - nm);
    l = fma(l, alpha, p);
    const uint4 vv = v_cache[off];
    acc0 = fma(p, float4(as_type<bfloat4>(vv.xy)), acc0 * alpha);
    acc1 = fma(p, float4(as_type<bfloat4>(vv.zw)), acc1 * alpha);
    m = nm;
  }
  const float inv = l > 0.0f ? (1.0f / l) : 0.0f;
  out[uint64_t(r) * (a.n_heads * 32u) + h * 32u + lane] =
      uint4(as_type<uint2>(bfloat4(acc0 * inv)), as_type<uint2>(bfloat4(acc1 * inv)));
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Metal 4 NAX FlashAttention for MQA (n_heads % 16 == 0, n_kv_heads=1, head_dim=256), dense & sparse.
// 1 TG per (16-head block, query row r) so all head blocks of row r co-launch and share K/V hot in L2/SLC.
// Grid: (n_heads / 16, rows, 1), threads: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_mqa_nax(
    device const bfloat* qkv [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device const uint* topk_idx [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant MqaArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BK = 32u, D = 256u, LD_P = 40u;
  const uint h0 = tg.x * 16u, r = tg.y;
  if (r >= a.rows || h0 >= a.n_heads) return;
  const uint kv_len = a.pos + r + 1u;
  const bool sparse = kv_len > a.topk;
  const uint n_keys = sparse ? a.topk : kv_len;
  const uint d_base = sg * 64u;
  const short2 hm = m5_nax_home(ushort(lane));
  const uint hy = uint(hm.y), hx = uint(hm.x);
  device const uint* ids_row = sparse ? (topk_idx + uint64_t(r) * a.topk) : nullptr;

  threadgroup float Spart[4u * 16u * 32u]; // 8,192 B
  threadgroup bfloat Ps[16u * LD_P];       // 1,280 B
  threadgroup float Alpha[16u];
  threadgroup float InvL[16u];

  device const bfloat* qr = qkv + uint64_t(r) * a.qkv_stride + uint64_t(h0) * D;
  device const bfloat* qp0 = qr + hy * D + d_base + hx;
  device const bfloat* qp1 = qr + (hy + 8u) * D + d_base + hx;
  bfloat4 q_lo[4], q_hi[4];
  #pragma clang loop unroll(full)
  for (uint qi = 0u; qi < 4u; ++qi) {
    q_lo[qi] = *(device const bfloat4*)(qp0 + qi * 16u);
    q_hi[qi] = *(device const bfloat4*)(qp1 + qi * 16u);
  }

  using namespace mpp::tensor_ops;
  constexpr auto shape_qk = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto shape_pv = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_qk, execution_simdgroup> op_qk;
  matmul2d<shape_pv, execution_simdgroup> op_pv;
  auto lq = op_qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto rk = op_qk.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto lp = op_pv.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto rv = op_pv.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto o0 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  auto o1 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; }

  float m_s[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
  float l_s[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  const bfloat4 zbf = bfloat4(bfloat(0.0f));
  const uint64_t kv_off_base = uint64_t(d_base + hx);

  for (uint k0 = 0u; k0 < n_keys; k0 += BK) {
    const uint j0 = k0 + hy, j1 = j0 + 8u, j2 = j0 + 16u, j3 = j0 + 24u;
    const bool ok0 = j0 < n_keys, ok1 = j1 < n_keys, ok2 = j2 < n_keys, ok3 = j3 < n_keys;
    const uint64_t off0 = ok0 ? (uint64_t(sparse ? ids_row[j0] : j0) * D + kv_off_base) : 0ull;
    const uint64_t off1 = ok1 ? (uint64_t(sparse ? ids_row[j1] : j1) * D + kv_off_base) : 0ull;
    const uint64_t off2 = ok2 ? (uint64_t(sparse ? ids_row[j2] : j2) * D + kv_off_base) : 0ull;
    const uint64_t off3 = ok3 ? (uint64_t(sparse ? ids_row[j3] : j3) * D + kv_off_base) : 0ull;

    auto s_acc = op_qk.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lq)>, metal::remove_addrspace_t<decltype(rk)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) s_acc[e] = 0.0f;

    device const bfloat* kp0 = k_cache + off0;
    device const bfloat* kp1 = k_cache + off1;
    device const bfloat* kp2 = k_cache + off2;
    device const bfloat* kp3 = k_cache + off3;
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < 4u; ++qi) {
      const uint dk = qi * 16u;
      const bfloat4 qa = q_lo[qi], qb = q_hi[qi];
      lq[0] = qa[0]; lq[1] = qa[1]; lq[2] = qa[2]; lq[3] = qa[3];
      lq[4] = qb[0]; lq[5] = qb[1]; lq[6] = qb[2]; lq[7] = qb[3];
      const bfloat4 r0 = ok0 ? *(device const bfloat4*)(kp0 + dk) : zbf;
      const bfloat4 r1 = ok1 ? *(device const bfloat4*)(kp1 + dk) : zbf;
      const bfloat4 r2 = ok2 ? *(device const bfloat4*)(kp2 + dk) : zbf;
      const bfloat4 r3 = ok3 ? *(device const bfloat4*)(kp3 + dk) : zbf;
      rk[0] = r0[0]; rk[1] = r0[1]; rk[2] = r0[2]; rk[3] = r0[3];
      rk[4] = r1[0]; rk[5] = r1[1]; rk[6] = r1[2]; rk[7] = r1[3];
      rk[8] = r2[0]; rk[9] = r2[1]; rk[10] = r2[2]; rk[11] = r2[3];
      rk[12] = r3[0]; rk[13] = r3[1]; rk[14] = r3[2]; rk[15] = r3[3];
      op_qk.run(lq, rk, s_acc);
    }

    threadgroup float* sp = Spart + sg * 512u;
    #pragma clang loop unroll(full)
    for (short e = 0; e < 4; ++e) {
      sp[hy * 32u + hx + uint(e)] = s_acc[e];
      sp[(hy + 8u) * 32u + hx + uint(e)] = s_acc[4 + e];
      sp[hy * 32u + 16u + hx + uint(e)] = s_acc[8 + e];
      sp[(hy + 8u) * 32u + 16u + hx + uint(e)] = s_acc[12 + e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4-SG parallel online softmax: each SG owns 4 Q heads, 1 lane per key (0..31).
    const bool col_ok = (k0 + lane) < n_keys;
    #pragma clang loop unroll(full)
    for (uint hi = 0u; hi < 4u; ++hi) {
      const uint hh = sg * 4u + hi;
      const uint soff = hh * 32u + lane;
      const float tot = Spart[soff] + Spart[512u + soff] + Spart[1024u + soff] + Spart[1536u + soff];
      const float sc = col_ok ? (tot * a.scale) : -INFINITY;
      const float mx = simd_max(sc);
      const float mn = max(m_s[hi], mx);
      const float al = (m_s[hi] == -INFINITY) ? 0.0f : metal::exp(m_s[hi] - mn);
      const float pv = col_ok ? metal::exp(sc - mn) : 0.0f;
      l_s[hi] = fma(l_s[hi], al, simd_sum(pv));
      m_s[hi] = mn;
      Ps[hh * LD_P + lane] = bfloat(pv);
      if (lane == 0u) Alpha[hh] = al;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sc0 = Alpha[hy], sc1 = Alpha[hy + 8u];
    #pragma clang loop unroll(full)
    for (short e = 0; e < 4; ++e) {
      o0[e] *= sc0; o0[8 + e] *= sc0; o0[4 + e] *= sc1; o0[12 + e] *= sc1;
      o1[e] *= sc0; o1[8 + e] *= sc0; o1[4 + e] *= sc1; o1[12 + e] *= sc1;
    }

    device const bfloat* vp0 = v_cache + off0;
    device const bfloat* vp1 = v_cache + off1;
    device const bfloat* vp2 = v_cache + off2;
    device const bfloat* vp3 = v_cache + off3;
    // pk = 0 (keys j0, j1)
    {
      const bfloat4 pa = *(threadgroup const bfloat4*)(Ps + hy * LD_P + hx);
      const bfloat4 pb = *(threadgroup const bfloat4*)(Ps + (hy + 8u) * LD_P + hx);
      lp[0] = pa[0]; lp[1] = pa[1]; lp[2] = pa[2]; lp[3] = pa[3];
      lp[4] = pb[0]; lp[5] = pb[1]; lp[6] = pb[2]; lp[7] = pb[3];
      const bfloat4 a0 = ok0 ? *(device const bfloat4*)(vp0) : zbf;
      const bfloat4 a1 = ok1 ? *(device const bfloat4*)(vp1) : zbf;
      const bfloat4 b0 = ok0 ? *(device const bfloat4*)(vp0 + 16u) : zbf;
      const bfloat4 b1 = ok1 ? *(device const bfloat4*)(vp1 + 16u) : zbf;
      rv[0] = a0[0]; rv[1] = a0[1]; rv[2] = a0[2]; rv[3] = a0[3];
      rv[4] = a1[0]; rv[5] = a1[1]; rv[6] = a1[2]; rv[7] = a1[3];
      rv[8] = b0[0]; rv[9] = b0[1]; rv[10] = b0[2]; rv[11] = b0[3];
      rv[12] = b1[0]; rv[13] = b1[1]; rv[14] = b1[2]; rv[15] = b1[3];
      op_pv.run(lp, rv, o0);
      const bfloat4 c0 = ok0 ? *(device const bfloat4*)(vp0 + 32u) : zbf;
      const bfloat4 c1 = ok1 ? *(device const bfloat4*)(vp1 + 32u) : zbf;
      const bfloat4 d0 = ok0 ? *(device const bfloat4*)(vp0 + 48u) : zbf;
      const bfloat4 d1 = ok1 ? *(device const bfloat4*)(vp1 + 48u) : zbf;
      rv[0] = c0[0]; rv[1] = c0[1]; rv[2] = c0[2]; rv[3] = c0[3];
      rv[4] = c1[0]; rv[5] = c1[1]; rv[6] = c1[2]; rv[7] = c1[3];
      rv[8] = d0[0]; rv[9] = d0[1]; rv[10] = d0[2]; rv[11] = d0[3];
      rv[12] = d1[0]; rv[13] = d1[1]; rv[14] = d1[2]; rv[15] = d1[3];
      op_pv.run(lp, rv, o1);
    }
    // pk = 16 (keys j2, j3)
    {
      const bfloat4 pa = *(threadgroup const bfloat4*)(Ps + hy * LD_P + 16u + hx);
      const bfloat4 pb = *(threadgroup const bfloat4*)(Ps + (hy + 8u) * LD_P + 16u + hx);
      lp[0] = pa[0]; lp[1] = pa[1]; lp[2] = pa[2]; lp[3] = pa[3];
      lp[4] = pb[0]; lp[5] = pb[1]; lp[6] = pb[2]; lp[7] = pb[3];
      const bfloat4 a0 = ok2 ? *(device const bfloat4*)(vp2) : zbf;
      const bfloat4 a1 = ok3 ? *(device const bfloat4*)(vp3) : zbf;
      const bfloat4 b0 = ok2 ? *(device const bfloat4*)(vp2 + 16u) : zbf;
      const bfloat4 b1 = ok3 ? *(device const bfloat4*)(vp3 + 16u) : zbf;
      rv[0] = a0[0]; rv[1] = a0[1]; rv[2] = a0[2]; rv[3] = a0[3];
      rv[4] = a1[0]; rv[5] = a1[1]; rv[6] = a1[2]; rv[7] = a1[3];
      rv[8] = b0[0]; rv[9] = b0[1]; rv[10] = b0[2]; rv[11] = b0[3];
      rv[12] = b1[0]; rv[13] = b1[1]; rv[14] = b1[2]; rv[15] = b1[3];
      op_pv.run(lp, rv, o0);
      const bfloat4 c0 = ok2 ? *(device const bfloat4*)(vp2 + 32u) : zbf;
      const bfloat4 c1 = ok3 ? *(device const bfloat4*)(vp3 + 32u) : zbf;
      const bfloat4 d0 = ok2 ? *(device const bfloat4*)(vp2 + 48u) : zbf;
      const bfloat4 d1 = ok3 ? *(device const bfloat4*)(vp3 + 48u) : zbf;
      rv[0] = c0[0]; rv[1] = c0[1]; rv[2] = c0[2]; rv[3] = c0[3];
      rv[4] = c1[0]; rv[5] = c1[1]; rv[6] = c1[2]; rv[7] = c1[3];
      rv[8] = d0[0]; rv[9] = d0[1]; rv[10] = d0[2]; rv[11] = d0[3];
      rv[12] = d1[0]; rv[13] = d1[1]; rv[14] = d1[2]; rv[15] = d1[3];
      op_pv.run(lp, rv, o1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (lane == 0u) {
    #pragma clang loop unroll(full)
    for (uint hi = 0u; hi < 4u; ++hi) InvL[sg * 4u + hi] = l_s[hi] > 0.0f ? (1.0f / l_s[hi]) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float il0 = InvL[hy], il1 = InvL[hy + 8u];
  device bfloat* y0 = out + (uint64_t(r) * a.n_heads + h0 + hy) * D + d_base + hx;
  device bfloat* y1 = out + (uint64_t(r) * a.n_heads + h0 + hy + 8u) * D + d_base + hx;
  *(device bfloat4*)(y0 + 0u) = bfloat4(float4(o0[0], o0[1], o0[2], o0[3]) * il0);
  *(device bfloat4*)(y0 + 16u) = bfloat4(float4(o0[8], o0[9], o0[10], o0[11]) * il0);
  *(device bfloat4*)(y0 + 32u) = bfloat4(float4(o1[0], o1[1], o1[2], o1[3]) * il0);
  *(device bfloat4*)(y0 + 48u) = bfloat4(float4(o1[8], o1[9], o1[10], o1[11]) * il0);
  *(device bfloat4*)(y1 + 0u) = bfloat4(float4(o0[4], o0[5], o0[6], o0[7]) * il1);
  *(device bfloat4*)(y1 + 16u) = bfloat4(float4(o0[12], o0[13], o0[14], o0[15]) * il1);
  *(device bfloat4*)(y1 + 32u) = bfloat4(float4(o1[4], o1[5], o1[6], o1[7]) * il1);
  *(device bfloat4*)(y1 + 48u) = bfloat4(float4(o1[12], o1[13], o1[14], o1[15]) * il1);
}
#endif

// --- MoE routing, tile plan, MXFP4 experts (w1 clamped_relu2, w2 linear), and combine+RMSNorm ---

struct RouteArgs {
  uint rows, E, topk, bias_in_logit;
  float routed_scale;
};

// Parallel score-space sigmoid + bias top-k routing (E <= 1024, lower index wins ties).
// 128 threads = 4 SGs, up to 8 experts/thread in registers, 1 barrier per k.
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

// Parallel group (row, k) pairs by expert id AND emit balanced (expert, first, rn) tiles of size <= tile_m.
// Grid: (1,1,1), threads: (512,1,1). Supports E <= 1024 (tile_m=32 for NAX, 0/large for legacy).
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

// Decode M=1 MXFP4 matvec: grid (ceil(N/16), topk, 1), threads (128, 1, 1).
// W_q is [E, N, K/2] (uint4 aligned), W_s is [E, N, K/32] (uchar).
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

// Coalesced MXFP4 decode GEMV: 8 lanes/row x COLS output rows (shares X across COLS rows, 4*COLS*4 = 32 rows/TG for COLS=2).
// Grid: (ceil(N / (16 * COLS)), topk, 1), threads: (128, 1, 1).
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

// Zero-barrier MXFP4 verify GEMM for M = 2..4 (1 <= count <= 4): 8 lanes/row x COLS rows (32 rows/TG for COLS=2).
// Bit-for-bit identical reduction order to m5_mxfp4_mv1_impl / m5_mxfp4_mv1_mr_impl.
// Grid: (ceil(N / (16 * COLS)), max_tiles, 1), threads: (128, 1, 1).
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

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Metal 4 NAX tiled grouped MXFP4 GEMM: BM=32, BN=64, BK=32 (1 MXFP4 scale group), 128 threads (2x2 SGs).
// Each tile reads its expert weights ONCE for up to 32 tokens. Every normal E2M1*E8M0 value is exact in bfloat16.
// Grid: (ceil(N/64), max_tiles, 1), threads: (128, 1, 1). TG SRAM: (32 + 64) * 40 * 2 = 7,680 B.
template <bool ACT, bool BY_PAIR_IN>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_mxfp4_nax_impl(
    device const uint4* X [[buffer(0)]],
    device const uint2* Wq [[buffer(1)]],
    device const uchar* Ws [[buffer(2)]],
    device const uint* tiles [[buffer(3)]],
    device const uint* ntiles [[buffer(4)]],
    device const uint* pairs [[buffer(5)]],
    device bfloat* Y [[buffer(6)]],
    constant Mxfp4Args& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint LD = 40u; // 40 bf16 = 80 B (16-byte aligned for uint4, bank-conflict-free)
  const uint ti = tg.y;
  if (ti >= ntiles[0]) return;
  const uint n0 = tg.x * 64u;
  if (n0 >= a.N) return;

  const uint e = tiles[ti * 3u + 0u];
  const uint first = tiles[ti * 3u + 1u];
  const uint rn = tiles[ti * 3u + 2u];
  const uint ng = a.K >> 5u; // K / 32
  const uint k8 = a.K >> 3u; // K / 8

  threadgroup bfloat Xs[32u * LD];
  threadgroup bfloat Ws_tg[64u * LD];

  // Cooperative X row index for this thread (xr in 0..31, xc in 0..3 -> 1 uint4 = 8 bf16).
  const uint xr = tid >> 2u;
  const uint xc = tid & 3u;
  const bool x_ok = xr < rn;
  const uint x_src_row = x_ok ? (BY_PAIR_IN ? (first + xr) : (pairs[first + xr] / a.topk)) : 0u;
  device const uint4* x_row_ptr = X + uint64_t(x_src_row) * k8 + xc;
  threadgroup uint4* xs_dst = (threadgroup uint4*)(Xs + xr * LD + xc * 8u);

  // Cooperative W row for this thread (wr in 0..63, wh in 0..1 -> 1 uint2 = 16 FP4 nibbles).
  const uint wr = tid >> 1u;
  const uint wh = tid & 1u;
  const uint gn = n0 + wr;
  const bool w_ok = gn < a.N;
  device const uint2* wq_row = Wq + (uint64_t(e) * a.N + (w_ok ? gn : 0u)) * (ng * 2u) + wh;
  device const uchar* ws_row = Ws + (uint64_t(e) * a.N + (w_ok ? gn : 0u)) * ng;
  threadgroup bfloat4* ws_dst = (threadgroup bfloat4*)(Ws_tg + wr * LD + wh * 16u);

  const uint sg_m = (sg >> 1u) * 16u;
  const uint sg_n = (sg & 1u) * 32u;
  const short2 hm = m5_nax_home(ushort(lane));
  const uint hy = uint(hm.y), hx = uint(hm.x);

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto la = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto rb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(la)>, metal::remove_addrspace_t<decltype(rb)>, float>();
  #pragma clang loop unroll(full)
  for (short i = 0; i < 16; ++i) acc[i] = 0.0f;

  const bfloat4 zbf = bfloat4(bfloat(0.0f));
  const threadgroup bfloat* xp_a = Xs + (sg_m + hy) * LD + hx;
  const threadgroup bfloat* xp_b = xp_a + 8u * LD;
  const threadgroup bfloat* wp_0 = Ws_tg + (sg_n + hy) * LD + hx;
  const threadgroup bfloat* wp_1 = wp_0 + 8u * LD;
  const threadgroup bfloat* wp_2 = wp_0 + 16u * LD;
  const threadgroup bfloat* wp_3 = wp_0 + 24u * LD;

  for (uint g = 0u; g < ng; ++g) {
    *xs_dst = x_ok ? x_row_ptr[g * 4u] : uint4(0u);
    if (w_ok) {
      const uint2 q = wq_row[g * 2u];
      const float sc = m5_e8m0(ws_row[g]);
      const uint w0 = q.x, w1 = q.y;
      ws_dst[0] = bfloat4(float4(m5_fp4_pair(w0 & 0xFFu), m5_fp4_pair((w0 >> 8) & 0xFFu)) * sc);
      ws_dst[1] = bfloat4(float4(m5_fp4_pair((w0 >> 16) & 0xFFu), m5_fp4_pair((w0 >> 24) & 0xFFu)) * sc);
      ws_dst[2] = bfloat4(float4(m5_fp4_pair(w1 & 0xFFu), m5_fp4_pair((w1 >> 8) & 0xFFu)) * sc);
      ws_dst[3] = bfloat4(float4(m5_fp4_pair((w1 >> 16) & 0xFFu), m5_fp4_pair((w1 >> 24) & 0xFFu)) * sc);
    } else {
      ws_dst[0] = zbf; ws_dst[1] = zbf; ws_dst[2] = zbf; ws_dst[3] = zbf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint kk = 0u; kk < 32u; kk += 16u) {
      const bfloat4 a0 = *(const threadgroup bfloat4*)(xp_a + kk);
      const bfloat4 a1 = *(const threadgroup bfloat4*)(xp_b + kk);
      la[0] = a0[0]; la[1] = a0[1]; la[2] = a0[2]; la[3] = a0[3];
      la[4] = a1[0]; la[5] = a1[1]; la[6] = a1[2]; la[7] = a1[3];
      const bfloat4 b0 = *(const threadgroup bfloat4*)(wp_0 + kk);
      const bfloat4 b1 = *(const threadgroup bfloat4*)(wp_1 + kk);
      const bfloat4 b2 = *(const threadgroup bfloat4*)(wp_2 + kk);
      const bfloat4 b3 = *(const threadgroup bfloat4*)(wp_3 + kk);
      rb[0] = b0[0]; rb[1] = b0[1]; rb[2] = b0[2]; rb[3] = b0[3];
      rb[4] = b1[0]; rb[5] = b1[1]; rb[6] = b1[2]; rb[7] = b1[3];
      rb[8] = b2[0]; rb[9] = b2[1]; rb[10] = b2[2]; rb[11] = b2[3];
      rb[12] = b3[0]; rb[13] = b3[1]; rb[14] = b3[2]; rb[15] = b3[3];
      op.run(la, rb, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint r_lo = sg_m + hy, r_hi = r_lo + 8u;
  const uint c_lo = n0 + sg_n + hx, c_hi = c_lo + 16u;
  auto store_row = [&](uint rr, float4 v0, float4 v1) {
    if (rr >= rn) return;
    if (ACT) {
      v0.x = m5_clamped_relu2(v0.x, a.clamp_scale);
      v0.y = m5_clamped_relu2(v0.y, a.clamp_scale);
      v0.z = m5_clamped_relu2(v0.z, a.clamp_scale);
      v0.w = m5_clamped_relu2(v0.w, a.clamp_scale);
      v1.x = m5_clamped_relu2(v1.x, a.clamp_scale);
      v1.y = m5_clamped_relu2(v1.y, a.clamp_scale);
      v1.z = m5_clamped_relu2(v1.z, a.clamp_scale);
      v1.w = m5_clamped_relu2(v1.w, a.clamp_scale);
    }
    device bfloat* yr = Y + uint64_t(first + rr) * a.N;
    if (c_lo + 4u <= a.N) *(device bfloat4*)(yr + c_lo) = bfloat4(v0);
    if (c_hi + 4u <= a.N) *(device bfloat4*)(yr + c_hi) = bfloat4(v1);
  };
  store_row(r_lo, float4(acc[0], acc[1], acc[2], acc[3]), float4(acc[8], acc[9], acc[10], acc[11]));
  store_row(r_hi, float4(acc[4], acc[5], acc[6], acc[7]), float4(acc[12], acc[13], acc[14], acc[15]));
}

template [[host_name("m5_mxfp4_nax_w1")]] kernel void m5_mxfp4_nax_impl<true, false>(
    device const uint4*, device const uint2*, device const uchar*, device const uint*,
    device const uint*, device const uint*, device bfloat*, constant Mxfp4Args&, uint2, uint, uint, uint);
template [[host_name("m5_mxfp4_nax_w2")]] kernel void m5_mxfp4_nax_impl<false, true>(
    device const uint4*, device const uint2*, device const uchar*, device const uint*,
    device const uint*, device const uint*, device bfloat*, constant Mxfp4Args&, uint2, uint, uint, uint);

// BM=64, BN=64, BK=32 variant for large prefill chunks (gpu_rows >= 2048): reads each expert tile once for up to 64 tokens.
// TG SRAM: (64 + 64) * 40 * 2 = 10,240 B. Grid: (ceil(N/64), max_tiles, 1), threads: (128, 1, 1).
template <bool ACT, bool BY_PAIR_IN>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_mxfp4_nax64_impl(
    device const uint4* X [[buffer(0)]],
    device const uint2* Wq [[buffer(1)]],
    device const uchar* Ws [[buffer(2)]],
    device const uint* tiles [[buffer(3)]],
    device const uint* ntiles [[buffer(4)]],
    device const uint* pairs [[buffer(5)]],
    device bfloat* Y [[buffer(6)]],
    constant Mxfp4Args& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint LD = 40u;
  const uint ti = tg.y;
  if (ti >= ntiles[0]) return;
  const uint n0 = tg.x * 64u;
  if (n0 >= a.N) return;

  const uint e = tiles[ti * 3u + 0u];
  const uint first = tiles[ti * 3u + 1u];
  const uint rn = tiles[ti * 3u + 2u];
  const uint ng = a.K >> 5u;
  const uint k8 = a.K >> 3u;

  threadgroup bfloat Xs[64u * LD];
  threadgroup bfloat Ws_tg[64u * LD];

  const uint xr0 = tid >> 2u, xr1 = xr0 + 32u, xc = tid & 3u;
  const bool x_ok0 = xr0 < rn, x_ok1 = xr1 < rn;
  const uint x_src0 = x_ok0 ? (BY_PAIR_IN ? (first + xr0) : (pairs[first + xr0] / a.topk)) : 0u;
  const uint x_src1 = x_ok1 ? (BY_PAIR_IN ? (first + xr1) : (pairs[first + xr1] / a.topk)) : 0u;
  device const uint4* x_ptr0 = X + uint64_t(x_src0) * k8 + xc;
  device const uint4* x_ptr1 = X + uint64_t(x_src1) * k8 + xc;
  threadgroup uint4* xs_dst0 = (threadgroup uint4*)(Xs + xr0 * LD + xc * 8u);
  threadgroup uint4* xs_dst1 = (threadgroup uint4*)(Xs + xr1 * LD + xc * 8u);

  const uint wr = tid >> 1u, wh = tid & 1u, gn = n0 + wr;
  const bool w_ok = gn < a.N;
  device const uint2* wq_row = Wq + (uint64_t(e) * a.N + (w_ok ? gn : 0u)) * (ng * 2u) + wh;
  device const uchar* ws_row = Ws + (uint64_t(e) * a.N + (w_ok ? gn : 0u)) * ng;
  threadgroup bfloat4* ws_dst = (threadgroup bfloat4*)(Ws_tg + wr * LD + wh * 16u);

  const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 32u;
  const short2 hm = m5_nax_home(ushort(lane));
  const uint hy = uint(hm.y), hx = uint(hm.x);

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto la = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto rb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(la)>, metal::remove_addrspace_t<decltype(rb)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(la)>, metal::remove_addrspace_t<decltype(rb)>, float>();
  #pragma clang loop unroll(full)
  for (short i = 0; i < 16; ++i) { acc0[i] = 0.0f; acc1[i] = 0.0f; }

  const bfloat4 zbf = bfloat4(bfloat(0.0f));
  const threadgroup bfloat* xp_0 = Xs + (sg_m + hy) * LD + hx;
  const threadgroup bfloat* wp_0 = Ws_tg + (sg_n + hy) * LD + hx;

  for (uint g = 0u; g < ng; ++g) {
    *xs_dst0 = x_ok0 ? x_ptr0[g * 4u] : uint4(0u);
    *xs_dst1 = x_ok1 ? x_ptr1[g * 4u] : uint4(0u);
    if (w_ok) {
      const uint2 q = wq_row[g * 2u];
      const float sc = m5_e8m0(ws_row[g]);
      const uint w0 = q.x, w1 = q.y;
      ws_dst[0] = bfloat4(float4(m5_fp4_pair(w0 & 0xFFu), m5_fp4_pair((w0 >> 8) & 0xFFu)) * sc);
      ws_dst[1] = bfloat4(float4(m5_fp4_pair((w0 >> 16) & 0xFFu), m5_fp4_pair((w0 >> 24) & 0xFFu)) * sc);
      ws_dst[2] = bfloat4(float4(m5_fp4_pair(w1 & 0xFFu), m5_fp4_pair((w1 >> 8) & 0xFFu)) * sc);
      ws_dst[3] = bfloat4(float4(m5_fp4_pair((w1 >> 16) & 0xFFu), m5_fp4_pair((w1 >> 24) & 0xFFu)) * sc);
    } else {
      ws_dst[0] = zbf; ws_dst[1] = zbf; ws_dst[2] = zbf; ws_dst[3] = zbf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_m < rn) {
      #pragma clang loop unroll(full)
      for (uint kk = 0u; kk < 32u; kk += 16u) {
        const bfloat4 b0 = *(const threadgroup bfloat4*)(wp_0 + kk);
        const bfloat4 b1 = *(const threadgroup bfloat4*)(wp_0 + 8u * LD + kk);
        const bfloat4 b2 = *(const threadgroup bfloat4*)(wp_0 + 16u * LD + kk);
        const bfloat4 b3 = *(const threadgroup bfloat4*)(wp_0 + 24u * LD + kk);
        rb[0] = b0[0]; rb[1] = b0[1]; rb[2] = b0[2]; rb[3] = b0[3];
        rb[4] = b1[0]; rb[5] = b1[1]; rb[6] = b1[2]; rb[7] = b1[3];
        rb[8] = b2[0]; rb[9] = b2[1]; rb[10] = b2[2]; rb[11] = b2[3];
        rb[12] = b3[0]; rb[13] = b3[1]; rb[14] = b3[2]; rb[15] = b3[3];
        const bfloat4 a0 = *(const threadgroup bfloat4*)(xp_0 + kk);
        const bfloat4 a1 = *(const threadgroup bfloat4*)(xp_0 + 8u * LD + kk);
        la[0] = a0[0]; la[1] = a0[1]; la[2] = a0[2]; la[3] = a0[3];
        la[4] = a1[0]; la[5] = a1[1]; la[6] = a1[2]; la[7] = a1[3];
        op.run(la, rb, acc0);
        if (sg_m + 16u < rn) {
          const bfloat4 a2 = *(const threadgroup bfloat4*)(xp_0 + 16u * LD + kk);
          const bfloat4 a3 = *(const threadgroup bfloat4*)(xp_0 + 24u * LD + kk);
          la[0] = a2[0]; la[1] = a2[1]; la[2] = a2[2]; la[3] = a2[3];
          la[4] = a3[0]; la[5] = a3[1]; la[6] = a3[2]; la[7] = a3[3];
          op.run(la, rb, acc1);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint c_lo = n0 + sg_n + hx, c_hi = c_lo + 16u;
  auto store_row = [&](uint rr, float4 v0, float4 v1) {
    if (rr >= rn) return;
    if (ACT) {
      v0.x = m5_clamped_relu2(v0.x, a.clamp_scale); v0.y = m5_clamped_relu2(v0.y, a.clamp_scale);
      v0.z = m5_clamped_relu2(v0.z, a.clamp_scale); v0.w = m5_clamped_relu2(v0.w, a.clamp_scale);
      v1.x = m5_clamped_relu2(v1.x, a.clamp_scale); v1.y = m5_clamped_relu2(v1.y, a.clamp_scale);
      v1.z = m5_clamped_relu2(v1.z, a.clamp_scale); v1.w = m5_clamped_relu2(v1.w, a.clamp_scale);
    }
    device bfloat* yr = Y + uint64_t(first + rr) * a.N;
    if (c_lo + 4u <= a.N) *(device bfloat4*)(yr + c_lo) = bfloat4(v0);
    if (c_hi + 4u <= a.N) *(device bfloat4*)(yr + c_hi) = bfloat4(v1);
  };
  store_row(sg_m + hy, float4(acc0[0], acc0[1], acc0[2], acc0[3]), float4(acc0[8], acc0[9], acc0[10], acc0[11]));
  store_row(sg_m + hy + 8u, float4(acc0[4], acc0[5], acc0[6], acc0[7]), float4(acc0[12], acc0[13], acc0[14], acc0[15]));
  store_row(sg_m + 16u + hy, float4(acc1[0], acc1[1], acc1[2], acc1[3]), float4(acc1[8], acc1[9], acc1[10], acc1[11]));
  store_row(sg_m + 24u + hy, float4(acc1[4], acc1[5], acc1[6], acc1[7]), float4(acc1[12], acc1[13], acc1[14], acc1[15]));
}

template [[host_name("m5_mxfp4_nax64_w1")]] kernel void m5_mxfp4_nax64_impl<true, false>(
    device const uint4*, device const uint2*, device const uchar*, device const uint*,
    device const uint*, device const uint*, device bfloat*, constant Mxfp4Args&, uint2, uint, uint, uint);
template [[host_name("m5_mxfp4_nax64_w2")]] kernel void m5_mxfp4_nax64_impl<false, true>(
    device const uint4*, device const uint2*, device const uchar*, device const uint*,
    device const uint*, device const uint*, device bfloat*, constant Mxfp4Args&, uint2, uint, uint, uint);
#endif

struct CombineArgs {
  uint rows, D, topk, use_where;
  float eps;
};

// Combine routed expert outputs in latent space, round to BF16, then RMSNorm with routed_expert_norm.
// Register-buffered (zero global re-read), caches weights & indices in registers.
// Grid: (rows, 1, 1), threads: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void m5_moe_combine_norm(
    device const bfloat* z [[buffer(0)]],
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
  const uint topk = a.topk;
  const uint p0 = r * topk;
  float wk[16];
  uint pk[16];
  for (uint k = 0u; k < topk; ++k) {
    wk[k] = w[p0 + k];
    pk[k] = a.use_where ? where[p0 + k] : (p0 + k);
  }
  device bfloat* dst = out + uint64_t(r) * a.D;
  float buf[8]; // D=768 / 256 = 3 elements/thread
  float sum2 = 0.0f;
  uint n_it = 0u;
  for (uint d = tid; d < a.D; d += 256u) {
    float s = 0.0f;
    for (uint k = 0u; k < topk; ++k) {
      s = fma(wk[k], float(z[uint64_t(pk[k]) * a.D + d]), s);
    }
    const float sb = float(bfloat(s));
    buf[n_it++] = sb;
    sum2 = fma(sb, sb, sum2);
  }
  threadgroup float tgs[8];
  const float ss = simd_sum(sum2);
  if (lane == 0u) tgs[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = tgs[0] + tgs[1] + tgs[2] + tgs[3] + tgs[4] + tgs[5] + tgs[6] + tgs[7];
  const float inv = metal::rsqrt(total / float(a.D) + a.eps);
  uint it = 0u;
  for (uint d = tid; d < a.D; d += 256u) {
    dst[d] = bfloat(buf[it++] * inv * float(norm_w[d]));
  }
}

// --- MTP-3, state snapshot/rollback, and Pixtral vision kernels ---

struct ScatterVisArgs {
  uint count, D, dst_off, src_off;
};

kernel void m5_scatter_vis_wide(device const uint4* vis [[buffer(0)]],
                                device uint4* streams [[buffer(1)]],
                                constant ScatterVisArgs& a [[buffer(2)]],
                                uint2 gid [[thread_position_in_grid]]) {
  const uint d8 = a.D >> 3u;
  const uint c = gid.x, r = gid.y;
  if (c >= d8 || r >= a.count) return;
  const uint4 v = vis[uint64_t(a.src_off + r) * d8 + c];
  const uint64_t base = uint64_t(a.dst_off + r) * 3u * d8;
  streams[base + c] = v;
  streams[base + d8 + c] = v;
  streams[base + 2u * d8 + c] = v;
}

struct WideReadSaveArgs {
  uint rows, D, write_norm, _pad;
  float r0, r1, r2, eps;
};

// Reads wide residual, writes pre-norm readout to raw_h, and optionally writes RMSNorm'd readout to out.
[[kernel, max_total_threads_per_threadgroup(256)]] void m5_wide_read_norm_save(
    device const bfloat4* streams [[buffer(0)]],
    device const bfloat4* weight [[buffer(1)]],
    device bfloat4* raw_h [[buffer(2)]],
    device bfloat4* out [[buffer(3)]],
    constant WideReadSaveArgs& a [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  const float f0 = float(bfloat(a.r0));
  const float f1 = float(bfloat(a.r1));
  const float f2 = float(bfloat(a.r2));
  const uint d4 = a.D >> 2u;
  const uint64_t sbase = uint64_t(r) * 3u * d4;
  device const bfloat4* s0 = streams + sbase;
  device const bfloat4* s1 = streams + sbase + d4;
  device const bfloat4* s2 = streams + sbase + 2u * d4;
  device bfloat4* rdst = raw_h + uint64_t(r) * d4;

  float4 buf[8];
  float sum2 = 0.0f;
  uint n_it = 0u;
  for (uint d = tid; d < d4; d += 256u) {
    float4 mix = fma(f2, float4(s2[d]), fma(f1, float4(s1[d]), f0 * float4(s0[d])));
    bfloat4 xb = bfloat4(mix);
    if ((a.write_norm & 2u) == 0u) rdst[d] = xb;
    if (a.write_norm != 0u) {
      float4 x = float4(xb);
      buf[n_it++] = x;
      sum2 += dot(x, x);
    }
  }
  if (a.write_norm == 0u) return;
  threadgroup float sg_sum[8];
  float ss = simd_sum(sum2);
  if (lane == 0u) sg_sum[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3] + sg_sum[4] + sg_sum[5] + sg_sum[6] + sg_sum[7];
  const float inv = metal::rsqrt(total / float(a.D) + a.eps);
  device bfloat4* dst = out + uint64_t(r) * d4;
  uint it = 0u;
  for (uint d = tid; d < d4; d += 256u) {
    bfloat4 nv = bfloat4(buf[it++] * inv * float4(weight[d]));
    if ((a.write_norm & 1u) != 0u) dst[d] = nv;
    if ((a.write_norm & 2u) != 0u) rdst[d] = nv;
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

// Sequential GDP recurrence (RPS=4) saving post-step SSM snapshots for t = 0..rows-2 (bit-identical to m5_gdp_recur_r4).
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_gdp_recur_r4_save(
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
  constexpr int RPS = 4;
  const uint vb = tg.x;
  const uint h = tg.y;
  if (h >= a.n_heads) return;
  const uint v_base = vb * 16u + sg * 4u;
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

struct GdpGatedArgs {
  uint rows, n_heads, num_hh, q_dim, k_dim, qkv_c, qkv_stride, gate_off, db_stride;
  float decay_lower_bound, eps;
  uint _pad;
  uint64_t hist_stride_f4;
};

// Fused GDP recurrence + gated RMSNorm for non-MoE GDP blocks (eliminates rmsnorm_gated dispatch & barrier).
// 1 TG per head, 8 SGs (256 threads), 8 v-rows/SG = all 64 v-rows of head h in 1 TG. Bit-for-bit identical to gdp_recur_r4 + rmsnorm_gated.
// Grid: (1, n_heads, 1), threads: (256, 1, 1).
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
    constant GdpGatedArgs& a [[buffer(9)]],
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
      out[uint64_t(t) * out_d2 + idx] = bfloat2(u * inv * float2(o_norm[idx]));
    }
    if (t + 1u < a.rows) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma clang loop unroll(full)
  for (int r = 0; r < RPS; ++r) sh[(v_base + uint(r)) * 32u + lane] = S[r];
}

template [[host_name("m5_gdp_recur_gated")]] kernel void m5_gdp_recur_gated_impl<false>(
    device const bfloat*, device const float*, device const float*, device const float*,
    device float4*, device float4*, device const bfloat2*, device const bfloat2*, device bfloat2*,
    constant GdpGatedArgs&, uint2, uint, uint);
template [[host_name("m5_gdp_recur_gated_save")]] kernel void m5_gdp_recur_gated_impl<true>(
    device const bfloat*, device const float*, device const float*, device const float*,
    device float4*, device float4*, device const bfloat2*, device const bfloat2*, device bfloat2*,
    constant GdpGatedArgs&, uint2, uint, uint);

struct RmsArgs {
  uint rows, D, has_extra, _pad;
  float eps;
};

[[kernel, max_total_threads_per_threadgroup(256)]] void m5_rmsnorm(
    device const bfloat4* x [[buffer(0)]],
    device const bfloat4* w [[buffer(1)]],
    device bfloat4* y [[buffer(2)]],
    constant RmsArgs& a [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  const uint d4 = a.D >> 2u;
  device const bfloat4* xr = x + uint64_t(r) * d4;
  float4 buf[8];
  float sum2 = 0.0f;
  uint n_it = 0u;
  for (uint d = tid; d < d4; d += 256u) {
    float4 v = float4(xr[d]);
    buf[n_it++] = v;
    sum2 += dot(v, v);
  }
  threadgroup float tgs[8];
  float ss = simd_sum(sum2);
  if (lane == 0u) tgs[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = tgs[0] + tgs[1] + tgs[2] + tgs[3] + tgs[4] + tgs[5] + tgs[6] + tgs[7];
  const float inv = metal::rsqrt(total / float(a.D) + a.eps);
  device bfloat4* yr = y + uint64_t(r) * d4;
  uint it = 0u;
  for (uint d = tid; d < d4; d += 256u) {
    yr[d] = bfloat4(buf[it++] * inv * float4(w[d]));
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void m5_rmsnorm_pair(
    device const bfloat4* x [[buffer(0)]],
    device const bfloat4* w0 [[buffer(1)]],
    device const bfloat4* w1 [[buffer(2)]],
    device bfloat4* y0 [[buffer(3)]],
    device bfloat4* y1 [[buffer(4)]],
    constant RmsArgs& a [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  const uint d4 = a.D >> 2u;
  device const bfloat4* xr = x + uint64_t(r) * d4;
  float4 buf[8];
  float sum2 = 0.0f;
  uint n_it = 0u;
  for (uint d = tid; d < d4; d += 256u) {
    float4 v = float4(xr[d]);
    buf[n_it++] = v;
    sum2 += dot(v, v);
  }
  threadgroup float tgs[8];
  float ss = simd_sum(sum2);
  if (lane == 0u) tgs[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = tgs[0] + tgs[1] + tgs[2] + tgs[3] + tgs[4] + tgs[5] + tgs[6] + tgs[7];
  const float inv = metal::rsqrt(total / float(a.D) + a.eps);
  device bfloat4* o0 = y0 + uint64_t(r) * d4;
  device bfloat4* o1 = y1 + uint64_t(r) * d4;
  uint it = 0u;
  for (uint d = tid; d < d4; d += 256u) {
    float4 v = buf[it++] * inv;
    o0[d] = bfloat4(v * float4(w0[d]));
    o1[d] = bfloat4(v * float4(w1[d]));
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void m5_add_rmsnorm(
    device bfloat4* x [[buffer(0)]],
    device const bfloat4* upd [[buffer(1)]],
    device const bfloat4* extra [[buffer(2)]],
    device const bfloat4* w [[buffer(3)]],
    device bfloat4* y [[buffer(4)]],
    constant RmsArgs& a [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  const uint d4 = a.D >> 2u;
  const uint64_t base = uint64_t(r) * d4;
  device bfloat4* xr = x + base;
  device const bfloat4* ur = upd + base;
  device const bfloat4* er = extra + base;
  float4 buf[8];
  float sum2 = 0.0f;
  uint n_it = 0u;
  for (uint d = tid; d < d4; d += 256u) {
    float4 v = float4(xr[d]) + float4(ur[d]);
    if (a.has_extra != 0u) v += float4(er[d]);
    bfloat4 vb = bfloat4(v);
    xr[d] = vb;
    float4 vf = float4(vb);
    buf[n_it++] = vf;
    sum2 += dot(vf, vf);
  }
  threadgroup float tgs[8];
  float ss = simd_sum(sum2);
  if (lane == 0u) tgs[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = tgs[0] + tgs[1] + tgs[2] + tgs[3] + tgs[4] + tgs[5] + tgs[6] + tgs[7];
  const float inv = metal::rsqrt(total / float(a.D) + a.eps);
  device bfloat4* yr = y + base;
  uint it = 0u;
  for (uint d = tid; d < d4; d += 256u) {
    yr[d] = bfloat4(buf[it++] * inv * float4(w[d]));
  }
}

kernel void m5_add_inplace(device bfloat4* x [[buffer(0)]],
                           device const bfloat4* upd [[buffer(1)]],
                           device const bfloat4* extra [[buffer(2)]],
                           constant RmsArgs& a [[buffer(3)]],
                           uint2 gid [[thread_position_in_grid]]) {
  const uint d4 = a.D >> 2u;
  if (gid.x >= d4 || gid.y >= a.rows) return;
  const uint64_t i = uint64_t(gid.y) * d4 + gid.x;
  float4 v = float4(x[i]) + float4(upd[i]);
  if (a.has_extra != 0u) v += float4(extra[i]);
  x[i] = bfloat4(v);
}

struct MtpFuseArgs {
  uint rows, D, tok_off, swap_eh;
  float eps;
};

// Concatenates [RMSNorm(embed[ids[tok_off+r]], norm_e), RMSNorm(raw_h[r], norm_h)] into out[r, 2*D].
[[kernel, max_total_threads_per_threadgroup(256)]] void m5_mtp_fuse(
    device const uint* ids [[buffer(0)]],
    device const bfloat4* embed [[buffer(1)]],
    device const bfloat4* raw_h [[buffer(2)]],
    device const bfloat4* norm_e [[buffer(3)]],
    device const bfloat4* norm_h [[buffer(4)]],
    device bfloat4* out [[buffer(5)]],
    constant MtpFuseArgs& a [[buffer(6)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  const uint d4 = a.D >> 2u;
  const uint tok = ids[a.tok_off + r];
  device const bfloat4* er = embed + uint64_t(tok) * d4;
  device const bfloat4* hr = raw_h + uint64_t(r) * d4;
  float4 eb[8], hb[8];
  float se = 0.0f, sh = 0.0f;
  uint n_it = 0u;
  for (uint d = tid; d < d4; d += 256u) {
    float4 ev = float4(er[d]);
    float4 hv = float4(hr[d]);
    eb[n_it] = ev;
    hb[n_it] = hv;
    n_it++;
    se += dot(ev, ev);
    sh += dot(hv, hv);
  }
  threadgroup float tge[8], tgh[8];
  const float sse = simd_sum(se);
  const float ssh = simd_sum(sh);
  if (lane == 0u) { tge[sg] = sse; tgh[sg] = ssh; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tote = tge[0] + tge[1] + tge[2] + tge[3] + tge[4] + tge[5] + tge[6] + tge[7];
  float toth = tgh[0] + tgh[1] + tgh[2] + tgh[3] + tgh[4] + tgh[5] + tgh[6] + tgh[7];
  const float inve = metal::rsqrt(tote / float(a.D) + a.eps);
  const float invh = metal::rsqrt(toth / float(a.D) + a.eps);
  device bfloat4* yr = out + uint64_t(r) * (2u * d4);
  uint it = 0u;
  for (uint d = tid; d < d4; d += 256u) {
    bfloat4 en = bfloat4(eb[it] * inve * float4(norm_e[d]));
    bfloat4 hn = bfloat4(hb[it] * invh * float4(norm_h[d]));
    it++;
    if (a.swap_eh == 0u) {
      yr[d] = en;
      yr[d4 + d] = hn;
    } else {
      yr[d] = hn;
      yr[d4 + d] = en;
    }
  }
}

struct VisRopeArgs {
  uint N, H, gw, half_mode;
  float theta;
};

// Pixtral 2D RoPE + pack Q/K/V from [N, 3*H*128] into head-major [H, N, 128]. Grid: (N, H, 1), threads: (64, 1, 1).
kernel void m5_vis_rope2d_pack(device const bfloat* qkv [[buffer(0)]],
                               device bfloat* qh [[buffer(1)]],
                               device bfloat* kh [[buffer(2)]],
                               device bfloat* vh [[buffer(3)]],
                               constant VisRopeArgs& a [[buffer(4)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint j [[thread_index_in_threadgroup]]) {
  const uint r = tg.x, h = tg.y;
  if (r >= a.N || h >= a.H || j >= 64u) return;
  const uint y = r / a.gw;
  const uint x = r % a.gw;
  const bool is_h = (j < 32u);
  const float exp_v = is_h ? (-float(4u * j) / 128.0f) : (-float(4u * (j - 32u) + 2u) / 128.0f);
  const float angle = float(is_h ? y : x) * metal::pow(a.theta, exp_v);
  float cs;
  const float sn = metal::sincos(angle, cs);
  const uint hd = a.H * 128u;
  const uint64_t row_base = uint64_t(r) * (3u * hd) + uint64_t(h) * 128u;
  const uint64_t dst = (uint64_t(h) * a.N + r) * 128u;
  const uint i0 = (a.half_mode == 0u) ? (2u * j) : j;
  const uint i1 = (a.half_mode == 0u) ? (2u * j + 1u) : (j + 64u);
  const float q0 = float(qkv[row_base + i0]);
  const float q1 = float(qkv[row_base + i1]);
  qh[dst + i0] = bfloat(q0 * cs - q1 * sn);
  qh[dst + i1] = bfloat(q0 * sn + q1 * cs);
  const float k0 = float(qkv[row_base + hd + i0]);
  const float k1 = float(qkv[row_base + hd + i1]);
  kh[dst + i0] = bfloat(k0 * cs - k1 * sn);
  kh[dst + i1] = bfloat(k0 * sn + k1 * cs);
  vh[dst + i0] = qkv[row_base + 2u * hd + i0];
  vh[dst + i1] = qkv[row_base + 2u * hd + i1];
}

struct VisAttnArgs {
  uint N, H;
  float scale;
};

// Bidirectional MHA (D=128) fallback: 1 SG per (head, row), 4 dims/lane. Grid: (ceil(H/4), N, 1), threads: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_vis_attn(
    device const bfloat4* qh [[buffer(0)]],
    device const bfloat4* kh [[buffer(1)]],
    device const bfloat4* vh [[buffer(2)]],
    device bfloat4* out [[buffer(3)]],
    constant VisAttnArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x * 4u + sg;
  const uint r = tg.y;
  if (h >= a.H || r >= a.N) return;
  const uint64_t hbase = uint64_t(h) * a.N * 32u;
  const float4 q = float4(qh[hbase + uint64_t(r) * 32u + lane]) * a.scale;
  float m = -INFINITY;
  float l = 0.0f;
  float4 acc = float4(0.0f);
  for (uint j = 0u; j < a.N; ++j) {
    const uint64_t off = hbase + uint64_t(j) * 32u + lane;
    const float sc = simd_sum(dot(q, float4(kh[off])));
    const float nm = max(m, sc);
    const float al = (m == -INFINITY) ? 0.0f : metal::exp(m - nm);
    const float pv = metal::exp(sc - nm);
    l = fma(l, al, pv);
    acc = fma(pv, float4(vh[off]), acc * al);
    m = nm;
  }
  out[(uint64_t(r) * a.H + h) * 32u + lane] = bfloat4(acc * (l > 0.0f ? (1.0f / l) : 0.0f));
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Metal 4 NAX FlashAttention for Pixtral vision (D=128, bidirectional, zero cross-SG barrier).
// 4 SGs/TG (64 Q rows per TG), BK=32, 12.25 KB TG SRAM. Grid: (ceil(N/64), H, 1), threads: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_vis_attn_nax(
    device const bfloat* qh [[buffer(0)]],
    device const bfloat* kh [[buffer(1)]],
    device const bfloat* vh [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant VisAttnArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u, BK = 32u;
  const uint q0 = tg.x * 64u + sg * 16u;
  const uint h = tg.y;
  if (q0 >= a.N || h >= a.H) return;
  const short2 hm = m5_nax_home(ushort(lane));
  const uint hy = uint(hm.y), hx = uint(hm.x);
  const uint qr0 = q0 + hy, qr1 = q0 + hy + 8u;
  const bool qok0 = qr0 < a.N, qok1 = qr1 < a.N;
  const uint64_t hbase = uint64_t(h) * a.N * D;
  const bfloat4 zbf = bfloat4(bfloat(0.0f));

  device const bfloat* qp0 = qh + hbase + uint64_t(qok0 ? qr0 : 0u) * D + hx;
  device const bfloat* qp1 = qh + hbase + uint64_t(qok1 ? qr1 : 0u) * D + hx;
  bfloat4 q_lo[8], q_hi[8];
  #pragma clang loop unroll(full)
  for (uint qi = 0u; qi < 8u; ++qi) {
    q_lo[qi] = qok0 ? *(device const bfloat4*)(qp0 + qi * 16u) : zbf;
    q_hi[qi] = qok1 ? *(device const bfloat4*)(qp1 + qi * 16u) : zbf;
  }

  using namespace mpp::tensor_ops;
  constexpr auto shape_qk = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto shape_pv = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_qk, execution_simdgroup> op_qk;
  matmul2d<shape_pv, execution_simdgroup> op_pv;
  auto lq = op_qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto rk = op_qk.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto lp = op_pv.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto rv = op_pv.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto o0 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  auto o1 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  auto o2 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  auto o3 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }

  threadgroup float Sf_all[4u * 16u * 32u];
  threadgroup bfloat Ps_all[4u * 16u * 32u];
  threadgroup float Al_all[4u * 16u];
  threadgroup float* sf = Sf_all + sg * 512u;
  threadgroup bfloat* ps = Ps_all + sg * 512u;
  threadgroup float* al_tg = Al_all + sg * 16u;

  float m_r[16], l_r[16];
  #pragma clang loop unroll(full)
  for (uint ri = 0u; ri < 16u; ++ri) { m_r[ri] = -INFINITY; l_r[ri] = 0.0f; }

  for (uint k0 = 0u; k0 < a.N; k0 += BK) {
    const uint j0 = k0 + hy, j1 = j0 + 8u, j2 = j0 + 16u, j3 = j0 + 24u;
    const bool ok0 = j0 < a.N, ok1 = j1 < a.N, ok2 = j2 < a.N, ok3 = j3 < a.N;
    const uint64_t off0 = hbase + uint64_t(ok0 ? j0 : 0u) * D + hx;
    const uint64_t off1 = hbase + uint64_t(ok1 ? j1 : 0u) * D + hx;
    const uint64_t off2 = hbase + uint64_t(ok2 ? j2 : 0u) * D + hx;
    const uint64_t off3 = hbase + uint64_t(ok3 ? j3 : 0u) * D + hx;

    auto s_acc = op_qk.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lq)>, metal::remove_addrspace_t<decltype(rk)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) s_acc[e] = 0.0f;

    device const bfloat* kp0 = kh + off0;
    device const bfloat* kp1 = kh + off1;
    device const bfloat* kp2 = kh + off2;
    device const bfloat* kp3 = kh + off3;
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < 8u; ++qi) {
      const uint dk = qi * 16u;
      const bfloat4 qa = q_lo[qi], qb = q_hi[qi];
      lq[0] = qa[0]; lq[1] = qa[1]; lq[2] = qa[2]; lq[3] = qa[3];
      lq[4] = qb[0]; lq[5] = qb[1]; lq[6] = qb[2]; lq[7] = qb[3];
      const bfloat4 r0 = ok0 ? *(device const bfloat4*)(kp0 + dk) : zbf;
      const bfloat4 r1 = ok1 ? *(device const bfloat4*)(kp1 + dk) : zbf;
      const bfloat4 r2 = ok2 ? *(device const bfloat4*)(kp2 + dk) : zbf;
      const bfloat4 r3 = ok3 ? *(device const bfloat4*)(kp3 + dk) : zbf;
      rk[0] = r0[0]; rk[1] = r0[1]; rk[2] = r0[2]; rk[3] = r0[3];
      rk[4] = r1[0]; rk[5] = r1[1]; rk[6] = r1[2]; rk[7] = r1[3];
      rk[8] = r2[0]; rk[9] = r2[1]; rk[10] = r2[2]; rk[11] = r2[3];
      rk[12] = r3[0]; rk[13] = r3[1]; rk[14] = r3[2]; rk[15] = r3[3];
      op_qk.run(lq, rk, s_acc);
    }

    #pragma clang loop unroll(full)
    for (short e = 0; e < 4; ++e) {
      sf[hy * 32u + hx + uint(e)] = s_acc[e];
      sf[(hy + 8u) * 32u + hx + uint(e)] = s_acc[4 + e];
      sf[hy * 32u + 16u + hx + uint(e)] = s_acc[8 + e];
      sf[(hy + 8u) * 32u + 16u + hx + uint(e)] = s_acc[12 + e];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const bool col_ok = (k0 + lane) < a.N;
    #pragma clang loop unroll(full)
    for (uint ri = 0u; ri < 16u; ++ri) {
      const float sc = col_ok ? (sf[ri * 32u + lane] * a.scale) : -INFINITY;
      const float mx = simd_max(sc);
      const float mn = max(m_r[ri], mx);
      const float al = (m_r[ri] == -INFINITY) ? 0.0f : metal::exp(m_r[ri] - mn);
      const float pv = col_ok ? metal::exp(sc - mn) : 0.0f;
      l_r[ri] = fma(l_r[ri], al, simd_sum(pv));
      m_r[ri] = mn;
      ps[ri * 32u + lane] = bfloat(pv);
      if (lane == 0u) al_tg[ri] = al;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const float sc0 = al_tg[hy], sc1 = al_tg[hy + 8u];
    #pragma clang loop unroll(full)
    for (short e = 0; e < 4; ++e) {
      o0[e] *= sc0; o0[8 + e] *= sc0; o0[4 + e] *= sc1; o0[12 + e] *= sc1;
      o1[e] *= sc0; o1[8 + e] *= sc0; o1[4 + e] *= sc1; o1[12 + e] *= sc1;
      o2[e] *= sc0; o2[8 + e] *= sc0; o2[4 + e] *= sc1; o2[12 + e] *= sc1;
      o3[e] *= sc0; o3[8 + e] *= sc0; o3[4 + e] *= sc1; o3[12 + e] *= sc1;
    }

    device const bfloat* vp0 = vh + off0;
    device const bfloat* vp1 = vh + off1;
    device const bfloat* vp2 = vh + off2;
    device const bfloat* vp3 = vh + off3;
    #define M5_VIS_PV_ONE(DOFF, OD, VA, VB, OKA, OKB) do { \
      const bfloat4 a0 = (OKA) ? *(device const bfloat4*)((VA) + (DOFF)) : zbf; \
      const bfloat4 a1 = (OKB) ? *(device const bfloat4*)((VB) + (DOFF)) : zbf; \
      const bfloat4 b0 = (OKA) ? *(device const bfloat4*)((VA) + (DOFF) + 16u) : zbf; \
      const bfloat4 b1 = (OKB) ? *(device const bfloat4*)((VB) + (DOFF) + 16u) : zbf; \
      rv[0] = a0[0]; rv[1] = a0[1]; rv[2] = a0[2]; rv[3] = a0[3]; \
      rv[4] = a1[0]; rv[5] = a1[1]; rv[6] = a1[2]; rv[7] = a1[3]; \
      rv[8] = b0[0]; rv[9] = b0[1]; rv[10] = b0[2]; rv[11] = b0[3]; \
      rv[12] = b1[0]; rv[13] = b1[1]; rv[14] = b1[2]; rv[15] = b1[3]; \
      op_pv.run(lp, rv, (OD)); \
    } while (0)
    #define M5_VIS_PV(PK, VA, VB, OKA, OKB) do { \
      const bfloat4 pa = *(threadgroup const bfloat4*)(ps + hy * 32u + (PK) + hx); \
      const bfloat4 pb = *(threadgroup const bfloat4*)(ps + (hy + 8u) * 32u + (PK) + hx); \
      lp[0] = pa[0]; lp[1] = pa[1]; lp[2] = pa[2]; lp[3] = pa[3]; \
      lp[4] = pb[0]; lp[5] = pb[1]; lp[6] = pb[2]; lp[7] = pb[3]; \
      M5_VIS_PV_ONE(0u, o0, VA, VB, OKA, OKB); \
      M5_VIS_PV_ONE(32u, o1, VA, VB, OKA, OKB); \
      M5_VIS_PV_ONE(64u, o2, VA, VB, OKA, OKB); \
      M5_VIS_PV_ONE(96u, o3, VA, VB, OKA, OKB); \
    } while (0)
    M5_VIS_PV(0u, vp0, vp1, ok0, ok1);
    M5_VIS_PV(16u, vp2, vp3, ok2, ok3);
    #undef M5_VIS_PV
    #undef M5_VIS_PV_ONE
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (lane == 0u) {
    #pragma clang loop unroll(full)
    for (uint ri = 0u; ri < 16u; ++ri) al_tg[ri] = l_r[ri] > 0.0f ? (1.0f / l_r[ri]) : 0.0f;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  const float il0 = al_tg[hy], il1 = al_tg[hy + 8u];
  if (qok0) {
    device bfloat* y0 = out + (uint64_t(qr0) * a.H + h) * D + hx;
    *(device bfloat4*)(y0 + 0u) = bfloat4(float4(o0[0], o0[1], o0[2], o0[3]) * il0);
    *(device bfloat4*)(y0 + 16u) = bfloat4(float4(o0[8], o0[9], o0[10], o0[11]) * il0);
    *(device bfloat4*)(y0 + 32u) = bfloat4(float4(o1[0], o1[1], o1[2], o1[3]) * il0);
    *(device bfloat4*)(y0 + 48u) = bfloat4(float4(o1[8], o1[9], o1[10], o1[11]) * il0);
    *(device bfloat4*)(y0 + 64u) = bfloat4(float4(o2[0], o2[1], o2[2], o2[3]) * il0);
    *(device bfloat4*)(y0 + 80u) = bfloat4(float4(o2[8], o2[9], o2[10], o2[11]) * il0);
    *(device bfloat4*)(y0 + 96u) = bfloat4(float4(o3[0], o3[1], o3[2], o3[3]) * il0);
    *(device bfloat4*)(y0 + 112u) = bfloat4(float4(o3[8], o3[9], o3[10], o3[11]) * il0);
  }
  if (qok1) {
    device bfloat* y1 = out + (uint64_t(qr1) * a.H + h) * D + hx;
    *(device bfloat4*)(y1 + 0u) = bfloat4(float4(o0[4], o0[5], o0[6], o0[7]) * il1);
    *(device bfloat4*)(y1 + 16u) = bfloat4(float4(o0[12], o0[13], o0[14], o0[15]) * il1);
    *(device bfloat4*)(y1 + 32u) = bfloat4(float4(o1[4], o1[5], o1[6], o1[7]) * il1);
    *(device bfloat4*)(y1 + 48u) = bfloat4(float4(o1[12], o1[13], o1[14], o1[15]) * il1);
    *(device bfloat4*)(y1 + 64u) = bfloat4(float4(o2[4], o2[5], o2[6], o2[7]) * il1);
    *(device bfloat4*)(y1 + 80u) = bfloat4(float4(o2[12], o2[13], o2[14], o2[15]) * il1);
    *(device bfloat4*)(y1 + 96u) = bfloat4(float4(o3[4], o3[5], o3[6], o3[7]) * il1);
    *(device bfloat4*)(y1 + 112u) = bfloat4(float4(o3[12], o3[13], o3[14], o3[15]) * il1);
  }
}
#endif

struct VisSwigluArgs {
  uint N, I;
};

kernel void m5_vis_swiglu(device const bfloat4* gate_up [[buffer(0)]],
                          device bfloat4* out [[buffer(1)]],
                          constant VisSwigluArgs& a [[buffer(2)]],
                          uint2 gid [[thread_position_in_grid]]) {
  const uint i4 = a.I >> 2u;
  if (gid.x >= i4 || gid.y >= a.N) return;
  const uint64_t sb = uint64_t(gid.y) * (2u * i4);
  const float4 g = float4(gate_up[sb + gid.x]);
  const float4 u = float4(gate_up[sb + i4 + gid.x]);
  const float4 s = g / (1.0f + metal::exp(-g));
  out[uint64_t(gid.y) * i4 + gid.x] = bfloat4(s * u);
}

struct VisMergeArgs {
  uint gh, gw, D;
};

// Channel-first 2x2 patch merge matching Mistral3PatchMerger (F.unfold(permute(2,0,1), 2, 2).t()).
kernel void m5_vis_patch_merge(device const bfloat* x [[buffer(0)]],
                               device bfloat* out [[buffer(1)]],
                               constant VisMergeArgs& a [[buffer(2)]],
                               uint2 gid [[thread_position_in_grid]]) {
  const uint mh = a.gh >> 1u;
  const uint mw = a.gw >> 1u;
  const uint tokens = mh * mw;
  const uint per = a.D * 4u;
  const uint within = gid.x;
  const uint tok = gid.y;
  if (within >= per || tok >= tokens) return;
  const uint ch = within >> 2u;
  const uint lane = within & 3u;
  const uint row = (tok / mw) * 2u + (lane >> 1u);
  const uint col = (tok % mw) * 2u + (lane & 1u);
  out[uint64_t(tok) * per + within] = x[(uint64_t(row) * a.gw + col) * a.D + ch];
}

struct GeluArgs {
  uint total4;
};

kernel void m5_gelu_tanh(device bfloat4* x [[buffer(0)]],
                         constant GeluArgs& a [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
  if (i >= a.total4) return;
  const float4 v = float4(x[i]);
  const float4 inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
  x[i] = bfloat4(0.5f * v * (1.0f + metal::tanh(inner)));
}
