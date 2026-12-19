// Mistral 5 (NemoChonk) Metal kernels: wide residual, BF16 MV/MMA/NAX, MXFP4 experts (MV1 + NAX grouped), Gated De.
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
    device float* out_xsum [[buffer(3)]],
    constant WideReadArgs& a [[buffer(4)]],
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
    const bfloat4 ov = bfloat4(buf[it++] * inv * float4(weight[d]));
    dst[d] = ov;
    if (r < 16u) {
      const float4 fv = float4(ov);
      float s32 = (fv.x + fv.y) + (fv.z + fv.w);
      s32 += simd_shuffle_xor(s32, 1);
      s32 += simd_shuffle_xor(s32, 2);
      s32 += simd_shuffle_xor(s32, 4);
      if ((lane & 7u) == 0u) out_xsum[(d >> 3u) * 16u + r] = s32;
    }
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
    device float* xsum_a [[buffer(5)]],
    device float* xsum_s [[buffer(6)]],
    constant WideReadPairArgs& p [[buffer(7)]],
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
    const bfloat4 oa = bfloat4(ba[it] * inv_a * float4(w_a[d]));
    const bfloat4 os = bfloat4(bs[it] * inv_s * float4(w_s[d]));
    da[d] = oa;
    ds[d] = os;
    it++;
    if (r < 16u) {
      const float4 fa = float4(oa), fs = float4(os);
      float sa = (fa.x + fa.y) + (fa.z + fa.w);
      float ss = (fs.x + fs.y) + (fs.z + fs.w);
      sa += simd_shuffle_xor(sa, 1); sa += simd_shuffle_xor(sa, 2); sa += simd_shuffle_xor(sa, 4);
      ss += simd_shuffle_xor(ss, 1); ss += simd_shuffle_xor(ss, 2); ss += simd_shuffle_xor(ss, 4);
      if ((lane & 7u) == 0u) {
        xsum_a[(d >> 3u) * 16u + r] = sa;
        xsum_s[(d >> 3u) * 16u + r] = ss;
      }
    }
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

// Fused wide residual write + next sub-block read + RMSNorm (single pass, eliminates 1 barrier & global re-read)..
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
    device float* out_xsum [[buffer(5)]],
    constant WideWriteReadArgs& a [[buffer(6)]],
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
    const bfloat4 ov = bfloat4(buf[it++] * inv * float4(norm_w[d]));
    dst[d] = ov;
    if (r < 16u) {
      const float4 fv = float4(ov);
      float s32 = (fv.x + fv.y) + (fv.z + fv.w);
      s32 += simd_shuffle_xor(s32, 1);
      s32 += simd_shuffle_xor(s32, 2);
      s32 += simd_shuffle_xor(s32, 4);
      if ((lane & 7u) == 0u) out_xsum[(d >> 3u) * 16u + r] = s32;
    }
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
    device float* xsum_a [[buffer(7)]],
    device float* xsum_s [[buffer(8)]],
    constant WideWriteReadPairArgs& p [[buffer(9)]],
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
    const bfloat4 oa = bfloat4(ba[it] * inv_a * float4(w_a[d]));
    const bfloat4 os = bfloat4(bs[it] * inv_s * float4(w_s[d]));
    da[d] = oa;
    ds[d] = os;
    it++;
    if (r < 16u) {
      const float4 fa = float4(oa), fs = float4(os);
      float sa = (fa.x + fa.y) + (fa.z + fa.w);
      float ss = (fs.x + fs.y) + (fs.z + fs.w);
      sa += simd_shuffle_xor(sa, 1); sa += simd_shuffle_xor(sa, 2); sa += simd_shuffle_xor(sa, 4);
      ss += simd_shuffle_xor(ss, 1); ss += simd_shuffle_xor(ss, 2); ss += simd_shuffle_xor(ss, 4);
      if ((lane & 7u) == 0u) {
        xsum_a[(d >> 3u) * 16u + r] = sa;
        xsum_s[(d >> 3u) * 16u + r] = ss;
      }
    }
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

