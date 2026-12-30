// GLM-5.4 (glm_loop) native Metal DFlash2 drafter kernels (Metal 3.2 + Metal 4 NAX 16x64x32).
#include "gl_common.h"

struct Df2TapArgs { uint rows, hidden, ntaps, tap_idx; };
struct Df2NormArgs { uint rows, width, x_stride, y_stride; float eps; uint pad0, pad1, pad2; };
struct Df2ConvArgs { uint rows, width, block, groups, side, taps, add_res, pad0; };
struct Df2ConvRmsArgs { uint rows, width, block, groups, side, taps, skip_row0, pad0; float eps; uint pad1, pad2, pad3; };
struct Df2QkRopeArgs { uint rows, heads, kv_heads, head_dim, pos0, ring, mode; float eps; };
struct Df2AttnArgs {
  uint rows, heads, kv_heads, head_dim, pos0, hi, window, ring;
  uint floor, blocks, chunk, first;
  float scale;
  uint pad0;
};
struct Df2LinearArgs { uint rows, K, N, x_stride, y_stride, pad0, pad1, pad2; };
struct Df2QuantArgs { uint N, K, pad0, pad1; };
struct Df2TopkArgs { uint rows, vocab, k, stride, chunks, pad0, pad1, pad2; };
struct Df2WalkArgs { uint slots, rank, top, vocab, anchor_tok; float inv_t; uint pad0, pad1; };

// Copy target boundary residual [rows, hidden] into taps[rows, ntaps, hidden] at tap_idx.
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_df2_tap(
    device const bfloat* src [[buffer(0)]], device bfloat* dst [[buffer(1)]],
    constant Df2TapArgs& a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint r = tg.y;
  if (r >= a.rows) return;
  const uint d4 = tg.x * 256u + tid, h4 = a.hidden >> 2;
  if (d4 < h4) {
    const uint ch = d4 << 2;
    gl_store_bf4(dst + (ulong(r) * a.ntaps + a.tap_idx) * a.hidden + ch,
                 gl_load_bf4(src + ulong(r) * a.hidden + ch));
    return;
  }
  const uint tail = h4 << 2;
  if (tg.x == 0u && tail + tid < a.hidden) {
    const uint ch = tail + tid;
    dst[(ulong(r) * a.ntaps + a.tap_idx) * a.hidden + ch] = src[ulong(r) * a.hidden + ch];
  }
}

// Qwen3-exact RMSNorm for DFlash2: y = bf16(w * bf16(x * rstd)).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_df2_rms_norm(
    device const bfloat* x [[buffer(0)]], device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]], constant Df2NormArgs& a [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  threadgroup float part[8];
  device const bfloat* src = x + ulong(r) * a.x_stride;
  device bfloat* dst = y + ulong(r) * a.y_stride;
  float ss = 0.0f;
  for (uint d = t; d < a.width; d += 256u) { const float v = float(src[d]); ss = fma(v, v, ss); }
  const float sg_s = gl_simd_sum(ss);
  if (lane == 0u) part[sg] = sg_s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float rstd = precise::rsqrt(tot / float(a.width) + a.eps);
  for (uint d = t; d < a.width; d += 256u) {
    dst[d] = bfloat(float(w[d]) * float(bfloat(float(src[d]) * rstd)));
  }
}

// Local grouped dynamic causal conv within each block (side 0 = pre-sublayer, side 1 = post + optional residual).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_df2_conv(
    device const bfloat* x [[buffer(0)]], device const bfloat* dyn [[buffer(1)]],
    device const bfloat* base [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant Df2ConvArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint ch = tg.x * 256u + tid, r = tg.y;
  if (ch >= a.width || r >= a.rows) return;
  const uint gsize = a.width / a.groups, g = ch / gsize, half_n = a.taps * a.groups;
  device const bfloat* dr = dyn + ulong(r) * (2u * half_n) + ulong(a.side) * half_n;
  device const bfloat* bs = base + ulong(a.side) * a.taps * a.width;
  const uint r_mod = r % a.block;
  float y = 0.0f;
  for (uint tap = 0u; tap < a.taps; ++tap) {
    if (r_mod < tap) break;
    const float xv = float(x[ulong(r - tap) * a.width + ch]);
    const float bv = float(bs[ulong(tap) * a.width + ch]);
    const float dv = float(dr[tap * a.groups + g]);
    y = float(bfloat(y + float(bfloat(bv * xv))));
    y = float(bfloat(fma(dv, xv, y)));
  }
  const ulong idx = ulong(r) * a.width + ch;
  out[idx] = a.add_res != 0u ? bfloat(float(out[idx]) + float(bfloat(y))) : bfloat(y);
}

// Fused post-sublayer dynamic conv + residual add -> x + next RMSNorm -> xn (0-ULP identical to conv + rms_norm).
// Grid: (rows, 1, 1), tg: 256. Supports width <= 8192 in registers (with generic fallback above 8192).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_df2_conv_add_rms(
    device const bfloat* x_in [[buffer(0)]], device const bfloat* dyn [[buffer(1)]],
    device const bfloat* base [[buffer(2)]], device bfloat* res [[buffer(3)]],
    device const bfloat* norm_w [[buffer(4)]], device bfloat* norm_out [[buffer(5)]],
    constant Df2ConvRmsArgs& a [[buffer(6)]], uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  const uint gsize = a.width / a.groups, half_n = a.taps * a.groups;
  device const bfloat* dr = dyn + ulong(r) * (2u * half_n) + ulong(a.side) * half_n;
  device const bfloat* bs = base + ulong(a.side) * a.taps * a.width;
  const uint r_mod = r % a.block;
  const ulong row_off = ulong(r) * a.width;
  const bool do_norm = !(a.skip_row0 != 0u && r == 0u);
  const ulong out_off = ulong(r - a.skip_row0) * a.width;

  bfloat rv[32];
  float ss = 0.0f;
  uint n_loc = 0u;
  for (uint ch = t; ch < a.width; ch += 256u) {
    const uint g = ch / gsize;
    float y = 0.0f;
    for (uint tap = 0u; tap < a.taps; ++tap) {
      if (r_mod < tap) break;
      const float xv = float(x_in[ulong(r - tap) * a.width + ch]);
      const float bv = float(bs[ulong(tap) * a.width + ch]);
      const float dv = float(dr[tap * a.groups + g]);
      y = float(bfloat(y + float(bfloat(bv * xv))));
      y = float(bfloat(fma(dv, xv, y)));
    }
    const bfloat sum_bf = bfloat(float(res[row_off + ch]) + float(bfloat(y)));
    res[row_off + ch] = sum_bf;
    if (do_norm) {
      const float sf = float(sum_bf);
      ss = fma(sf, sf, ss);
      if (n_loc < 32u) rv[n_loc] = sum_bf;
      n_loc++;
    }
  }
  if (!do_norm) return;
  threadgroup float part[8];
  const float sg_s = gl_simd_sum(ss);
  if (lane == 0u) part[sg] = sg_s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float rstd = precise::rsqrt(tot / float(a.width) + a.eps);
  uint j = 0u;
  for (uint ch = t; ch < a.width; ch += 256u) {
    const float sf = (j < 32u) ? float(rv[j]) : float(res[row_off + ch]);
    norm_out[out_off + ch] = bfloat(float(norm_w[ch]) * float(bfloat(sf * rstd)));
    j++;
  }
}

// Per-head Qwen3 QK-RMSNorm + NeoX split-half RoPE + KV ring write (head_dim 64 or 128).
[[kernel, max_total_threads_per_threadgroup(32)]] void gl_df2_qk_rope_kv(
    device bfloat* q [[buffer(0)]], device const bfloat* k_in [[buffer(1)]],
    device const bfloat* v_in [[buffer(2)]], device const bfloat* qw [[buffer(3)]],
    device const bfloat* kw [[buffer(4)]], device const float* inv_freq [[buffer(5)]],
    device bfloat* k_ring [[buffer(6)]], device bfloat* v_ring [[buffer(7)]],
    constant Df2QkRopeArgs& a [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint unit = tg.x, row = tg.y;
  const uint max_units = (a.mode == 0u) ? a.kv_heads : (a.heads + a.kv_heads);
  if (unit >= max_units || row >= a.rows) return;
  const bool is_q = (a.mode == 1u) && (unit < a.heads);
  const uint head = (a.mode == 0u) ? unit : (is_q ? unit : (unit - a.heads));
  const uint hd = a.head_dim, half_d = hd >> 1, iters = half_d >> 5, pos = a.pos0 + row;
  device bfloat* q_ptr = q + (ulong(row) * a.heads + head) * hd;
  device const bfloat* k_ptr = k_in + (ulong(row) * a.kv_heads + head) * hd;
  device const bfloat* w = is_q ? qw : kw;
  float x0[2], x1[2], ss = 0.0f;
  for (uint j = 0u; j < iters; ++j) {
    const uint p = lane + 32u * j;
    x0[j] = float(is_q ? q_ptr[p] : k_ptr[p]);
    x1[j] = float(is_q ? q_ptr[p + half_d] : k_ptr[p + half_d]);
    ss = fma(x0[j], x0[j], fma(x1[j], x1[j], ss));
  }
  const float rstd = precise::rsqrt(gl_simd_sum(ss) / float(hd) + a.eps);
  const ulong kv_off = (ulong(pos % a.ring) * a.kv_heads + head) * hd;
  device bfloat* k_dst = k_ring + kv_off;
  device bfloat* v_dst = v_ring + kv_off;
  device const bfloat* v_ptr = v_in + (ulong(row) * a.kv_heads + head) * hd;
  for (uint j = 0u; j < iters; ++j) {
    const uint p = lane + 32u * j;
    const float y0 = float(bfloat(float(w[p]) * float(bfloat(x0[j] * rstd))));
    const float y1 = float(bfloat(float(w[p + half_d]) * float(bfloat(x1[j] * rstd))));
    const float ang = float(pos) * inv_freq[p], c = precise::cos(ang), s = precise::sin(ang);
    const float ry0 = fma(y0, c, -(y1 * s)), ry1 = fma(y1, c, y0 * s);
    if (is_q) {
      q_ptr[p] = bfloat(ry0); q_ptr[p + half_d] = bfloat(ry1);
    } else {
      k_dst[p] = bfloat(ry0); k_dst[p + half_d] = bfloat(ry1);
      v_dst[p] = v_ptr[p]; v_dst[p + half_d] = v_ptr[p + half_d];
    }
  }
}

// Split-K non-causal sliding/full GQA attention over context + draft block (head_dim 64 or 128).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_df2_attn(
    device const bfloat* Q [[buffer(0)]], device const bfloat* K [[buffer(1)]],
    device const bfloat* V [[buffer(2)]], constant Df2AttnArgs& a [[buffer(3)]],
    device float* PM [[buffer(4)]], device float* PL [[buffer(5)]],
    device float* PO [[buffer(6)]], device bfloat* direct_out [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]], uint3 tid [[thread_position_in_threadgroup]]) {
  const uint G = a.heads / a.kv_heads, gt = (G + 3u) >> 2, kv = tg.x / gt;
  const uint g = (tg.x % gt) * 4u + tid.y, row = tg.y, z = tg.z, lane = tid.x;
  if (kv >= a.kv_heads || row >= a.rows || z >= a.blocks || g >= G) return;
  const uint head = kv * G + g, hd = a.head_dim, elems = hd >> 5, d0 = lane * elems;
  const ulong slot = (ulong(head) * a.rows + row) * a.blocks + z;
  const uint p = a.pos0 + row;
  const uint lo = max((p + 1u > a.window) ? (p + 1u - a.window) : 0u, a.floor);
  const uint blk = a.first + z, from = max(lo, blk * a.chunk), to = min(a.hi, (blk + 1u) * a.chunk);
  if (from >= to) {
    if (a.blocks == 1u) {
      device bfloat* dst = direct_out + (ulong(row) * a.heads + head) * hd + d0;
      for (uint j = 0u; j < elems; ++j) dst[j] = bfloat(0.0f);
    } else if (lane == 0u) { PM[slot] = -INFINITY; PL[slot] = 0.0f; }
    return;
  }
  device const bfloat* qp = Q + (ulong(row) * a.heads + head) * hd + d0;
  float qv[4], acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint j = 0u; j < elems; ++j) qv[j] = float(qp[j]) * a.scale;
  const ulong ld = ulong(a.kv_heads) * hd, kv_base = ulong(kv) * hd + d0;
  float top = -INFINITY, mass = 0.0f;
  for (uint i = from; i < to; ++i) {
    const ulong at = ulong(i % a.ring) * ld + kv_base;
    device const bfloat* kp = K + at;
    device const bfloat* vp = V + at;
    float dp = 0.0f;
    for (uint j = 0u; j < elems; ++j) dp = fma(qv[j], float(kp[j]), dp);
    const float sc = gl_simd_sum(dp), pk = max(top, sc);
    const float rs = (top == -INFINITY) ? 0.0f : precise::exp(top - pk);
    const float w = precise::exp(sc - pk);
    mass = fma(mass, rs, w);
    for (uint j = 0u; j < elems; ++j) acc[j] = fma(acc[j], rs, w * float(vp[j]));
    top = pk;
  }
  if (a.blocks == 1u) {
    device bfloat* dst = direct_out + (ulong(row) * a.heads + head) * hd + d0;
    const float inv = (mass > 0.0f) ? (1.0f / mass) : 0.0f;
    for (uint j = 0u; j < elems; ++j) dst[j] = bfloat(acc[j] * inv);
    return;
  }
  if (lane == 0u) { PM[slot] = top; PL[slot] = mass; }
  device float* po = PO + slot * hd + d0;
  for (uint j = 0u; j < elems; ++j) po[j] = acc[j];
}

// Merge Split-K attention partials across blocks in FP32.
[[kernel, max_total_threads_per_threadgroup(32)]] void gl_df2_attn_merge(
    device const float* PM [[buffer(0)]], device const float* PL [[buffer(1)]],
    device const float* PO [[buffer(2)]], constant Df2AttnArgs& a [[buffer(3)]],
    device bfloat* out [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint head = tg.x, row = tg.y;
  if (head >= a.heads || row >= a.rows) return;
  const uint hd = a.head_dim, elems = hd >> 5, d0 = lane * elems;
  const ulong base = (ulong(head) * a.rows + row) * a.blocks;
  float top = -INFINITY;
  for (uint z = 0u; z < a.blocks; ++z) {
    const float m = PM[base + z];
    top = (isnan(top) || isnan(m)) ? NAN : max(top, m);
  }
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}, mass = 0.0f;
  for (uint z = 0u; z < a.blocks; ++z) {
    const float m = PM[base + z];
    if (m == -INFINITY) continue;
    const float w = precise::exp(m - top);
    mass = fma(PL[base + z], w, mass);
    device const float* po = PO + (base + z) * hd + d0;
    for (uint j = 0u; j < elems; ++j) acc[j] = fma(po[j], w, acc[j]);
  }
  device bfloat* dst = out + (ulong(row) * a.heads + head) * hd + d0;
  const float inv = (mass > 0.0f) ? (1.0f / mass) : 0.0f;
  for (uint j = 0u; j < elems; ++j) dst[j] = bfloat(acc[j] * inv);
}

inline float gl_df2_dot16(uint4 w0, uint4 w1, uint4 x0, uint4 x1, float acc) {
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    const float2 wf0 = float2(as_type<bfloat2>(w0[j])), xf0 = float2(as_type<bfloat2>(x0[j]));
    const float2 wf1 = float2(as_type<bfloat2>(w1[j])), xf1 = float2(as_type<bfloat2>(x1[j]));
    acc = fma(xf0.x, wf0.x, fma(xf0.y, wf0.y, fma(xf1.x, wf1.x, fma(xf1.y, wf1.y, acc))));
  }
  return acc;
}

// 4-SG 1-pass-per-8-rows BF16 linear (reads each weight once for block <= 8).
template <typename OutT>
inline void gl_df2_linear_impl(
    device const bfloat* x, device const bfloat* w, device OutT* y, constant Df2LinearArgs& a,
    uint2 tg, uint sg, uint lane) {
  const uint n = tg.x * 4u + sg, r0 = tg.y * 8u;
  if (n >= a.N || r0 >= a.rows) return;
  const uint nr = min(8u, a.rows - r0);
  device const bfloat* wr = w + ulong(n) * a.K;
  device const bfloat* xr0 = x + ulong(r0) * a.x_stride;
  const ulong xs = a.x_stride;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if ((a.K & 15u) == 0u) {
    const uint n16 = a.K >> 4;
    for (uint g = lane; g < n16; g += 32u) {
      device const uchar* wp = reinterpret_cast<device const uchar*>(wr + (g << 4));
      const uint4 w0 = gl_load_u32x4(wp), w1 = gl_load_u32x4(wp + 16u);
      device const uchar* xp0 = reinterpret_cast<device const uchar*>(xr0 + (g << 4));
      for (uint r = 0u; r < nr; ++r) {
        device const uchar* xp = xp0 + ulong(r) * xs * 2u;
        acc[r] = gl_df2_dot16(w0, w1, gl_load_u32x4(xp), gl_load_u32x4(xp + 16u), acc[r]);
      }
    }
  } else {
    for (uint k = lane; k < a.K; k += 32u) {
      const float wf = float(wr[k]);
      for (uint r = 0u; r < nr; ++r) acc[r] = fma(float(xr0[ulong(r) * xs + k]), wf, acc[r]);
    }
  }
  for (uint r = 0u; r < nr; ++r) acc[r] = gl_simd_sum(acc[r]);
  if (lane == 0u) {
    for (uint r = 0u; r < nr; ++r) y[ulong(r0 + r) * a.y_stride + n] = OutT(acc[r]);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void gl_df2_linear_bf16(
    device const bfloat* x [[buffer(0)]], device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]], constant Df2LinearArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  gl_df2_linear_impl<bfloat>(x, w, y, a, tg, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void gl_df2_linear_bf16_f32(
    device const bfloat* x [[buffer(0)]], device const bfloat* w [[buffer(1)]],
    device float* y [[buffer(2)]], constant Df2LinearArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  gl_df2_linear_impl<float>(x, w, y, a, tg, sg, lane);
}

// GPU load-time symmetric Q8 per-32 quantizer: BF16 [N, K] -> int8 [N, K] + half [N, K/32].
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_df2_quant_q8(
    device const bfloat* w [[buffer(0)]], device char* q [[buffer(1)]],
    device half* sc [[buffer(2)]], constant Df2QuantArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.y;
  const uint g = tg.x * 8u + sg;
  const uint ng = a.K >> 5;
  if (n >= a.N || g >= ng) return;
  const ulong off = ulong(n) * a.K + (g << 5) + lane;
  const float v = float(w[off]);
  const float amax = simd_max(abs(v));
  const float s = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  q[off] = char(clamp(int(rint(v * inv)), -127, 127));
  if (lane == 0u) sc[ulong(n) * ng + g] = half(s);
}

// GPU load-time affine Q4 per-32 quantizer: BF16 [N, K] -> packed u8 [N, K/2] + half2(scale, min) [N, K/32].
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_df2_quant_q4(
    device const bfloat* w [[buffer(0)]], device uchar* q [[buffer(1)]],
    device half2* sm [[buffer(2)]], constant Df2QuantArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.y;
  const uint g = tg.x * 8u + sg;
  const uint ng = a.K >> 5;
  if (n >= a.N || g >= ng) return;
  const float v = float(w[ulong(n) * a.K + (g << 5) + lane]);
  const float vmin = simd_min(v);
  const float vmax = simd_max(v);
  const float rng = vmax - vmin;
  const float s = (rng > 0.0f) ? (rng * (1.0f / 15.0f)) : 0.0f;
  const float inv = (rng > 0.0f) ? (15.0f / rng) : 0.0f;
  const int qi = clamp(int(rint((v - vmin) * inv)), 0, 15);
  const int qi_mate = simd_shuffle_xor(qi, ushort(1));
  if ((lane & 1u) == 0u) {
    q[ulong(n) * (a.K >> 1) + g * 16u + (lane >> 1)] = uchar((qi & 0xF) | ((qi_mate & 0xF) << 4));
  }
  if (lane == 0u) sm[ulong(n) * ng + g] = half2(half(s), half(vmin));
}

inline float gl_df2_q8_dot16(uint4 q, uint4 x0, uint4 x1) {
  float acc = 0.0f;
  const char4 q0 = as_type<char4>(q.x), q1 = as_type<char4>(q.y);
  const char4 q2 = as_type<char4>(q.z), q3 = as_type<char4>(q.w);
  const float2 a0 = float2(as_type<bfloat2>(x0.x)), a1 = float2(as_type<bfloat2>(x0.y));
  const float2 a2 = float2(as_type<bfloat2>(x0.z)), a3 = float2(as_type<bfloat2>(x0.w));
  const float2 b0 = float2(as_type<bfloat2>(x1.x)), b1 = float2(as_type<bfloat2>(x1.y));
  const float2 b2 = float2(as_type<bfloat2>(x1.z)), b3 = float2(as_type<bfloat2>(x1.w));
  acc = fma(a0.x, float(q0.x), fma(a0.y, float(q0.y), fma(a1.x, float(q0.z), fma(a1.y, float(q0.w), acc))));
  acc = fma(a2.x, float(q1.x), fma(a2.y, float(q1.y), fma(a3.x, float(q1.z), fma(a3.y, float(q1.w), acc))));
  acc = fma(b0.x, float(q2.x), fma(b0.y, float(q2.y), fma(b1.x, float(q2.z), fma(b1.y, float(q2.w), acc))));
  acc = fma(b2.x, float(q3.x), fma(b2.y, float(q3.y), fma(b3.x, float(q3.z), fma(b3.y, float(q3.w), acc))));
  return acc;
}

// 4-SG 8-row symmetric Q8 per-32 linear -> BF16 (reads Q8 weights once per 8 rows).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_df2_linear_q8(
    device const bfloat* x [[buffer(0)]], device const uchar* qw [[buffer(1)]],
    device const half* sc [[buffer(2)]], device bfloat* y [[buffer(3)]],
    constant Df2LinearArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 4u + sg, r0 = tg.y * 8u;
  if (n >= a.N || r0 >= a.rows) return;
  const uint nr = min(8u, a.rows - r0);
  const uint ng = a.K >> 5;
  device const uchar* qr = qw + ulong(n) * a.K;
  device const half* sr = sc + ulong(n) * ng;
  device const bfloat* xr0 = x + ulong(r0) * a.x_stride;
  const ulong xs = a.x_stride;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint g = lane; g < ng; g += 32u) {
    const uint off = g << 5;
    const uint4 q0 = gl_load_u32x4(qr + off);
    const uint4 q1 = gl_load_u32x4(qr + off + 16u);
    const float s = float(sr[g]);
    device const uchar* xp0 = reinterpret_cast<device const uchar*>(xr0 + off);
    for (uint r = 0u; r < nr; ++r) {
      device const uchar* xp = xp0 + ulong(r) * xs * 2u;
      const float d0 = gl_df2_q8_dot16(q0, gl_load_u32x4(xp), gl_load_u32x4(xp + 16u));
      const float d1 = gl_df2_q8_dot16(q1, gl_load_u32x4(xp + 32u), gl_load_u32x4(xp + 48u));
      acc[r] = fma(d0 + d1, s, acc[r]);
    }
  }
  for (uint r = 0u; r < nr; ++r) acc[r] = gl_simd_sum(acc[r]);
  if (lane == 0u) {
    for (uint r = 0u; r < nr; ++r) y[ulong(r0 + r) * a.y_stride + n] = bfloat(acc[r]);
  }
}

inline void gl_df2_q4_dot8(uint pk_word, uint4 x0, thread float& dq, thread float& sx) {
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    const uint b = (pk_word >> (j * 8u)) & 0xFFu;
    const float2 xf = float2(as_type<bfloat2>(x0[j]));
    dq = fma(xf.x, float(b & 0xFu), fma(xf.y, float(b >> 4u), dq));
    sx += xf.x + xf.y;
  }
}

// 4-SG 8-row affine Q4 per-32 linear -> BF16 (1 uint4 + 1 half2 load per 32 weights, shared across 8 rows).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_df2_linear_q4(
    device const bfloat* x [[buffer(0)]], device const uchar* qw [[buffer(1)]],
    device const half2* sm [[buffer(2)]], device bfloat* y [[buffer(3)]],
    constant Df2LinearArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 4u + sg, r0 = tg.y * 8u;
  if (n >= a.N || r0 >= a.rows) return;
  const uint nr = min(8u, a.rows - r0);
  const uint ng = a.K >> 5;
  device const uchar* qr = qw + ulong(n) * (a.K >> 1);
  device const half2* sr = sm + ulong(n) * ng;
  device const bfloat* xr0 = x + ulong(r0) * a.x_stride;
  const ulong xs = a.x_stride;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint g = lane; g < ng; g += 32u) {
    const uint4 pk = gl_load_u32x4(qr + (g << 4));
    const float2 smv = float2(sr[g]);
    device const uchar* xp0 = reinterpret_cast<device const uchar*>(xr0 + (g << 5));
    for (uint r = 0u; r < nr; ++r) {
      device const uchar* xp = xp0 + ulong(r) * xs * 2u;
      float dq = 0.0f, sx = 0.0f;
      gl_df2_q4_dot8(pk.x, gl_load_u32x4(xp), dq, sx);
      gl_df2_q4_dot8(pk.y, gl_load_u32x4(xp + 16u), dq, sx);
      gl_df2_q4_dot8(pk.z, gl_load_u32x4(xp + 32u), dq, sx);
      gl_df2_q4_dot8(pk.w, gl_load_u32x4(xp + 48u), dq, sx);
      acc[r] = fma(dq, smv.x, fma(sx, smv.y, acc[r]));
    }
  }
  for (uint r = 0u; r < nr; ++r) acc[r] = gl_simd_sum(acc[r]);
  if (lane == 0u) {
    for (uint r = 0u; r < nr; ++r) y[ulong(r0 + r) * a.y_stride + n] = bfloat(acc[r]);
  }
}

// Pass 1: chunked top-K over FP32 logits (2048 elems per chunk, 8 elems per thread).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_df2_topk_part(
    device const float* logits [[buffer(0)]], constant Df2TopkArgs& p [[buffer(1)]],
    device float* pvals [[buffer(2)]], device uint* pids [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint chunk = tg.x, row = tg.y;
  if (chunk >= p.chunks || row >= p.rows) return;
  device const float* x = logits + ulong(row) * p.stride;
  const uint idx0 = chunk * 2048u + t * 8u;
  float rv[8], lv = -INFINITY;
  uint ri[8], li = 0xffffffffu, bad = 0u;
  for (uint j = 0u; j < 8u; ++j) {
    const uint tok = idx0 + j;
    if (tok < p.vocab) {
      const float v = x[tok];
      if (isnan(v)) { bad = 1u; rv[j] = -INFINITY; ri[j] = 0xffffffffu; }
      else { rv[j] = v; ri[j] = tok; if (v > lv) { lv = v; li = tok; } }
    } else { rv[j] = -INFINITY; ri[j] = 0xffffffffu; }
  }
  threadgroup float sm_v[8];
  threadgroup uint sm_i[8], sm_bad[8], win_i;
  const uint sg_bad = simd_or(bad);
  if (lane == 0u) sm_bad[sg] = sg_bad;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint any_bad = 0u;
  for (uint s = 0u; s < 8u; ++s) any_bad |= sm_bad[s];
  if (any_bad != 0u) {
    if (t < p.k) { const ulong o = (ulong(row) * p.chunks + chunk) * p.k + t; pvals[o] = NAN; pids[o] = 0xffffffffu; }
    return;
  }
  for (uint k = 0u; k < p.k; ++k) {
    const float sv = simd_max(lv);
    const uint si = simd_min(lv == sv ? li : 0xffffffffu);
    if (lane == 0u) { sm_v[sg] = sv; sm_i[sg] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float g = (lane < 8u) ? sm_v[lane] : -INFINITY;
      const uint gi = (lane < 8u) ? sm_i[lane] : 0xffffffffu;
      const float bv = simd_max(g);
      const uint bi = simd_min(g == bv ? gi : 0xffffffffu);
      if (lane == 0u) {
        win_i = bi;
        const ulong o = (ulong(row) * p.chunks + chunk) * p.k + k;
        pvals[o] = bv; pids[o] = bi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (li == win_i) {
      lv = -INFINITY; li = 0xffffffffu;
      for (uint j = 0u; j < 8u; ++j) {
        if (ri[j] == win_i) { rv[j] = -INFINITY; ri[j] = 0xffffffffu; }
        else if (rv[j] > lv) { lv = rv[j]; li = ri[j]; }
      }
    }
  }
}

// Pass 2: merge chunk top-K candidates into exact descending top-K per row.
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_df2_topk_join(
    device const float* pvals [[buffer(0)]], device const uint* pids [[buffer(1)]],
    constant Df2TopkArgs& p [[buffer(2)]], device float* vals_out [[buffer(3)]],
    device uint* ids_out [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= p.rows) return;
  const uint total = p.chunks * p.k;
  const ulong row_base = ulong(row) * total;
  float rv[16], lv = -INFINITY;
  uint ri[16], li = 0xffffffffu, n_loc = 0u, bad = 0u;
  for (uint i = t; i < total && n_loc < 16u; i += 256u) {
    const float v = pvals[row_base + i];
    const uint id = pids[row_base + i];
    if (isnan(v)) bad = 1u;
    rv[n_loc] = v; ri[n_loc] = id;
    if (!isnan(v) && (v > lv || (v == lv && id < li))) { lv = v; li = id; }
    n_loc++;
  }
  threadgroup float sm_v[8];
  threadgroup uint sm_i[8], sm_bad[8], win_i;
  const uint sg_bad = simd_or(bad);
  if (lane == 0u) sm_bad[sg] = sg_bad;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint any_bad = 0u;
  for (uint s = 0u; s < 8u; ++s) any_bad |= sm_bad[s];
  if (any_bad != 0u) {
    if (t < p.k) { vals_out[ulong(row) * p.k + t] = NAN; ids_out[ulong(row) * p.k + t] = 0xffffffffu; }
    return;
  }
  for (uint k = 0u; k < p.k; ++k) {
    const float sv = simd_max(lv);
    const uint si = simd_min(lv == sv ? li : 0xffffffffu);
    if (lane == 0u) { sm_v[sg] = sv; sm_i[sg] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float g = (lane < 8u) ? sm_v[lane] : -INFINITY;
      const uint gi = (lane < 8u) ? sm_i[lane] : 0xffffffffu;
      const float bv = simd_max(g);
      const uint bi = simd_min(g == bv ? gi : 0xffffffffu);
      if (lane == 0u) { win_i = bi; vals_out[ulong(row) * p.k + k] = bv; ids_out[ulong(row) * p.k + k] = bi; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (li == win_i) {
      lv = -INFINITY; li = 0xffffffffu;
      for (uint j = 0u; j < n_loc; ++j) {
        if (ri[j] == win_i) { rv[j] = -INFINITY; ri[j] = 0xffffffffu; }
        else if (rv[j] > lv || (rv[j] == lv && ri[j] < li)) { lv = rv[j]; li = ri[j]; }
      }
    }
  }
}

// DFlash2 CandidateSelector greedy chain walk + conditional top-K probabilities (rank <= 256, top <= 32).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_df2_walk(
    device const float* UV [[buffer(0)]], device const uint* UI [[buffer(1)]],
    device const bfloat* H [[buffer(2)]], device const bfloat* A [[buffer(3)]],
    device const bfloat* B [[buffer(4)]], constant Df2WalkArgs& a [[buffer(5)]],
    device uint* seq [[buffer(6)]], device float* probs_out [[buffer(7)]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float ah[256], cscore[32];
  threadgroup uint prev;
  if (t == 0u) { prev = a.anchor_tok; seq[0] = prev; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = 0u; e < a.slots; ++e) {
    if (prev >= a.vocab) {
      if (t == 0u) { seq[1u + e] = 0xffffffffu; probs_out[e] = 0.0f; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      continue;
    }
    if (t < a.rank) {
      ah[t] = float(bfloat(float(A[ulong(prev) * a.rank + t]) * float(H[ulong(e) * a.rank + t])));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = sg; c < a.top; c += 8u) {
      const uint cand = UI[e * a.top + c];
      float acc = 0.0f;
      if (cand < a.vocab) {
        device const bfloat* br = B + ulong(cand) * a.rank;
        for (uint j = lane; j < a.rank; j += 32u) acc = fma(ah[j], float(br[j]), acc);
      }
      const float pair = gl_simd_sum(acc);
      if (lane == 0u) {
        const float s = (cand < a.vocab) ? (UV[e * a.top + c] + pair) : -INFINITY;
        cscore[c] = isfinite(s) ? s : -INFINITY;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float my_s = (lane < a.top) ? cscore[lane] : -INFINITY;
      const float best = simd_max(my_s);
      const uint best_c = simd_min((lane < a.top && my_s == best) ? lane : 32u);
      const float p_num =
          (lane < a.top && isfinite(my_s) && isfinite(best)) ? precise::exp((my_s - best) * a.inv_t) : 0.0f;
      const float p_den = gl_simd_sum(p_num);
      if (lane == 0u) {
        const bool ok = (best_c < a.top && isfinite(best));
        prev = ok ? UI[e * a.top + best_c] : 0xffffffffu;
        seq[1u + e] = prev;
        probs_out[e] = (ok && p_den > 0.0f) ? (1.0f / p_den) : 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// Direct-device 8x32 dynamic-K Metal 4 NAX BF16 linear (0 B TG mem, 2 SGs/TG).
template <typename OutT>
inline void gl_df2_nax_linear_impl(
    device const bfloat* X, device const bfloat* W, device OutT* Y, constant Df2LinearArgs& a, uint2 tg) {
  using namespace mpp::tensor_ops;
  constexpr int BM = 8, BN = 32;
  const uint n0 = tg.x * uint(BN), r0 = tg.y * uint(BM);
  if (r0 >= a.rows || n0 >= a.N) return;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
      const_cast<device bfloat*>(X), dextents<int32_t, 2>(int(a.K), int(a.rows)));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(
      const_cast<device bfloat*>(W), dextents<int32_t, 2>(int(a.K), int(a.N)));
  constexpr auto desc =
      matmul2d_descriptor(BM, BN, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<2>> op;
  auto sA = tA.slice(0, int(r0));
  auto sB = tB.slice(0, int(n0));
  auto acc = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
  op.run(sA, sB, acc);
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto idx = acc.get_multidimensional_index(i);
      const uint rr = r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr < a.rows && cc < a.N) Y[ulong(rr) * a.y_stride + cc] = OutT(acc[i]);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(64)]] void gl_df2_nax_linear_bf16(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]], constant Df2LinearArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  gl_df2_nax_linear_impl<bfloat>(X, W, Y, a, tg);
}

[[kernel, max_total_threads_per_threadgroup(64)]] void gl_df2_nax_linear_bf16_f32(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]], constant Df2LinearArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  gl_df2_nax_linear_impl<float>(X, W, Y, a, tg);
}

inline void gl_df2_nax_zero16(threadgroup bfloat* dst) {
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 16u; j += 4u)
    *reinterpret_cast<threadgroup bfloat4*>(dst + j) = bfloat4(0);
}

inline void gl_df2_stage16_q8(threadgroup bfloat* dst, uint4 q, float sc) {
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    const char4 qb = as_type<char4>(q[j]);
    *reinterpret_cast<threadgroup bfloat4*>(dst + j * 4u) =
        bfloat4(bfloat(float(qb.x) * sc), bfloat(float(qb.y) * sc),
                bfloat(float(qb.z) * sc), bfloat(float(qb.w) * sc));
  }
}

inline void gl_df2_stage32_q8(threadgroup bfloat* dst, uint4 q0, uint4 q1, float sc) {
  gl_df2_stage16_q8(dst, q0, sc);
  gl_df2_stage16_q8(dst + 16u, q1, sc);
}

inline void gl_df2_stage32_q4(threadgroup bfloat* dst, uint4 pk, float2 smv) {
  _Pragma("clang loop unroll(full)") for (uint w = 0u; w < 4u; ++w) {
    const uint v = pk[w];
    const uint b0 = v & 0xFFu, b1 = (v >> 8u) & 0xFFu;
    const uint b2 = (v >> 16u) & 0xFFu, b3 = v >> 24u;
    *reinterpret_cast<threadgroup bfloat4*>(dst + w * 8u) = bfloat4(
        bfloat(fma(float(b0 & 0xFu), smv.x, smv.y)), bfloat(fma(float(b0 >> 4u), smv.x, smv.y)),
        bfloat(fma(float(b1 & 0xFu), smv.x, smv.y)), bfloat(fma(float(b1 >> 4u), smv.x, smv.y)));
    *reinterpret_cast<threadgroup bfloat4*>(dst + w * 8u + 4u) = bfloat4(
        bfloat(fma(float(b2 & 0xFu), smv.x, smv.y)), bfloat(fma(float(b2 >> 4u), smv.x, smv.y)),
        bfloat(fma(float(b3 & 0xFu), smv.x, smv.y)), bfloat(fma(float(b3 >> 4u), smv.x, smv.y)));
  }
}

// 64x64x32 Metal 4 NAX Q8 per-32 linear -> BF16 (for long prompt absorb rows > 16; grid (ceil(N/64), ceil(rows/64)), tg 128).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_df2_nax_linear_q8_pf(
    device const bfloat* X [[buffer(0)]], device const uchar* Q [[buffer(1)]],
    device const half* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant Df2LinearArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  alignas(16) threadgroup bfloat sm_w[64 * 32];
  alignas(16) threadgroup bfloat sm_x[64 * 32];
  const uint n0 = tg.x * 64u, r0 = tg.y * 64u, groups = a.K >> 5;
  const uint e0 = tid * 16u, wrow = e0 >> 5, wcol = e0 & 31u;
  const bool wlive = (n0 + wrow) < a.N;
  const uint wn = min(n0 + wrow, a.N - 1u);
  device const uchar* Qt = Q + ulong(wn) * a.K + wcol;
  device const half* Sn = S + ulong(wn) * groups;
  const uint xr = tid >> 1, xc = (tid & 1u) << 4;

  constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx(sm_x, dextents<int32_t, 2>(32, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw(sm_w, dextents<int32_t, 2>(32, 64));
  auto tot = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  for (uint g = 0u; g < groups; ++g) {
    if (wlive) gl_df2_stage16_q8(sm_w + e0, gl_load_u32x4(Qt + g * 32u), float(Sn[g]));
    else gl_df2_nax_zero16(sm_w + e0);
    if (r0 + xr < a.rows) {
      device const uchar* src = reinterpret_cast<device const uchar*>(X + ulong(r0 + xr) * a.x_stride + g * 32u + xc);
      *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 32u + xc) = gl_load_u32x4(src);
      *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 32u + xc + 8u) = gl_load_u32x4(src + 16u);
    } else gl_df2_nax_zero16(sm_x + xr * 32u + xc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tx, tw, tot);
    if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      const auto idx = tot.get_multidimensional_index(i);
      const uint rr = r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr < a.rows && cc < a.N) Y[ulong(rr) * a.y_stride + cc] = bfloat(tot[i]);
    }
  }
}

// 64x64x32 Metal 4 NAX affine Q4 per-32 linear -> BF16 (for long prompt absorb rows > 16; grid (ceil(N/64), ceil(rows/64)), tg 128).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_df2_nax_linear_q4_pf(
    device const bfloat* X [[buffer(0)]], device const uchar* Q [[buffer(1)]],
    device const half2* SM [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant Df2LinearArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  alignas(16) threadgroup bfloat sm_w[64 * 32];
  alignas(16) threadgroup bfloat sm_x[64 * 32];
  const uint n0 = tg.x * 64u, r0 = tg.y * 64u, groups = a.K >> 5;
  const uint xr = tid >> 1, xc = (tid & 1u) << 4;

  constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx(sm_x, dextents<int32_t, 2>(32, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw(sm_w, dextents<int32_t, 2>(32, 64));
  auto tot = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  for (uint g = 0u; g < groups; ++g) {
    if (tid < 64u) {
      const uint wn = n0 + tid;
      if (wn < a.N) {
        gl_df2_stage32_q4(sm_w + tid * 32u, gl_load_u32x4(Q + ulong(wn) * (a.K >> 1) + (g << 4)), float2(SM[ulong(wn) * groups + g]));
      } else {
        gl_df2_nax_zero16(sm_w + tid * 32u);
        gl_df2_nax_zero16(sm_w + tid * 32u + 16u);
      }
    }
    if (r0 + xr < a.rows) {
      device const uchar* src = reinterpret_cast<device const uchar*>(X + ulong(r0 + xr) * a.x_stride + g * 32u + xc);
      *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 32u + xc) = gl_load_u32x4(src);
      *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 32u + xc + 8u) = gl_load_u32x4(src + 16u);
    } else gl_df2_nax_zero16(sm_x + xr * 32u + xc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tx, tw, tot);
    if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      const auto idx = tot.get_multidimensional_index(i);
      const uint rr = r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr < a.rows && cc < a.N) Y[ulong(rr) * a.y_stride + cc] = bfloat(tot[i]);
    }
  }
}

// Split-K 8x16x64 Metal 4 NAX Q8 per-32 linear -> BF16 (SK independent SGs, 0 TG barriers in K-loop, double-buffered prefetch).
template <uint SK>
inline void gl_df2_nax_q8_m8_impl(
    device const bfloat* X, device const uchar* Q, device const half* S, device bfloat* Y,
    constant Df2LinearArgs& a, uint2 tg, uint sg, uint lane,
    threadgroup bfloat* sm_w_all, threadgroup bfloat* sm_x_all, threadgroup float* part) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 16u, r0 = tg.y * 8u, pairs = a.K >> 6, groups = a.K >> 5;
  const uint p0 = (pairs * sg) / SK, p1 = (pairs * (sg + 1u)) / SK;
  const uint wrow = lane >> 1, wgrp = lane & 1u;
  const bool wlive = (n0 + wrow) < a.N;
  const uint wn = min(n0 + wrow, a.N - 1u);
  device const uchar* Qt = Q + ulong(wn) * a.K;
  device const half* Sn = S + ulong(wn) * groups;
  const uint xr = lane >> 2, xc = (lane & 3u) << 4;
  const bool xlive = (r0 + xr) < a.rows;

  threadgroup bfloat* sm_w = sm_w_all + sg * (16u * 64u);
  threadgroup bfloat* sm_x = sm_x_all + sg * (8u * 64u);
  constexpr auto desc = matmul2d_descriptor(8, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx(sm_x, dextents<int32_t, 2>(64, 8));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw(sm_w, dextents<int32_t, 2>(64, 16));
  auto tot = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  uint4 q0_reg = uint4(0u), q1_reg = uint4(0u);
  float sc_reg = 0.0f;
  uint4 x0_reg = uint4(0u), x1_reg = uint4(0u);
  if (p0 < p1) {
    const uint g = p0 * 2u + wgrp;
    if (wlive) {
      device const uchar* qp = Qt + g * 32u;
      q0_reg = gl_load_u32x4(qp);
      q1_reg = gl_load_u32x4(qp + 16u);
      sc_reg = float(Sn[g]);
    }
    if (xlive) {
      device const uchar* xp = reinterpret_cast<device const uchar*>(X + ulong(r0 + xr) * a.x_stride + p0 * 64u + xc);
      x0_reg = gl_load_u32x4(xp);
      x1_reg = gl_load_u32x4(xp + 16u);
    }
  }

  for (uint g2 = p0; g2 < p1; ++g2) {
    threadgroup bfloat* wdst = sm_w + wrow * 64u + wgrp * 32u;
    if (wlive) gl_df2_stage32_q8(wdst, q0_reg, q1_reg, sc_reg);
    else { gl_df2_nax_zero16(wdst); gl_df2_nax_zero16(wdst + 16u); }
    *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 64u + xc) = x0_reg;
    *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 64u + xc + 8u) = x1_reg;
    if (g2 + 1u < p1) {
      const uint ng = (g2 + 1u) * 2u + wgrp;
      if (wlive) {
        device const uchar* qp = Qt + ng * 32u;
        q0_reg = gl_load_u32x4(qp);
        q1_reg = gl_load_u32x4(qp + 16u);
        sc_reg = float(Sn[ng]);
      }
      if (xlive) {
        device const uchar* xp = reinterpret_cast<device const uchar*>(X + ulong(r0 + xr) * a.x_stride + (g2 + 1u) * 64u + xc);
        x0_reg = gl_load_u32x4(xp);
        x1_reg = gl_load_u32x4(xp + 16u);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tx, tw, tot);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* sp = part + sg * 128u;
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      const auto idx = tot.get_multidimensional_index(i);
      sp[uint(idx[1]) * 16u + uint(idx[0])] = tot[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = sg * 32u + lane; idx < 128u; idx += SK * 32u) {
    const uint r = idx >> 4, c = idx & 15u;
    const uint rr = r0 + r, cc = n0 + c;
    if (rr < a.rows && cc < a.N) {
      float sum = part[idx];
      _Pragma("clang loop unroll(full)") for (uint o = 1u; o < SK; ++o) sum += part[o * 128u + idx];
      Y[ulong(rr) * a.y_stride + cc] = bfloat(sum);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(64)]] void gl_df2_nax_linear_q8_m8(
    device const bfloat* X [[buffer(0)]], device const uchar* Q [[buffer(1)]],
    device const half* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant Df2LinearArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup union {
    struct { alignas(16) bfloat w[2 * 16 * 64]; alignas(16) bfloat x[2 * 8 * 64]; } s;
    float part[2 * 128];
  } u;
  gl_df2_nax_q8_m8_impl<2u>(X, Q, S, Y, a, tg, sg, lane, u.s.w, u.s.x, u.part);
}

// Ping-pong double-buffered Split-K 8x16x32 Metal 4 NAX Q8 per-32 linear -> BF16.
// 0 TG barriers in K-loop, 1 simdgroup_barrier per K-step, 100% dequant/matmul overlap.
// SK=4 uses 12 KB SRAM (2 TGs/core); SK=8 uses 24 KB SRAM (saturates narrow N <= 1536).
template <uint SK>
inline void gl_df2_nax_q8_m8_k32_impl(
    device const bfloat* X, device const uchar* Q, device const half* S, device bfloat* Y,
    constant Df2LinearArgs& a, uint2 tg, uint sg, uint lane,
    threadgroup bfloat (*sm_w_all)[2][16 * 32], threadgroup bfloat (*sm_x_all)[2][8 * 32],
    threadgroup float* part) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 16u, r0 = tg.y * 8u, groups = a.K >> 5;
  const uint g0 = (groups * sg) / SK, g1 = (groups * (sg + 1u)) / SK;
  // 32 lanes cover W[16, 32] = 512 elems -> 16 elems/lane (1 uint4 Q8 + 1 half scale).
  const uint wrow = lane >> 1, wcol = (lane & 1u) << 4;
  const bool wlive = (n0 + wrow) < a.N;
  const uint wn = min(n0 + wrow, a.N - 1u);
  device const uchar* Qt = Q + ulong(wn) * a.K + wcol;
  device const half* Sn = S + ulong(wn) * groups;
  // 32 lanes cover X[8, 32] = 256 bf16 -> 8 bf16/lane (1 uint4).
  const uint xr = lane >> 2, xc = (lane & 3u) << 3;
  const bool xlive = (r0 + xr) < a.rows;
  device const uchar* Xt = xlive
      ? reinterpret_cast<device const uchar*>(X + ulong(r0 + xr) * a.x_stride + xc)
      : nullptr;

  constexpr auto desc = matmul2d_descriptor(8, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx0(sm_x_all[sg][0], dextents<int32_t, 2>(32, 8));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx1(sm_x_all[sg][1], dextents<int32_t, 2>(32, 8));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw0(sm_w_all[sg][0], dextents<int32_t, 2>(32, 16));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw1(sm_w_all[sg][1], dextents<int32_t, 2>(32, 16));
  auto tot = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tw0), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  if (g0 < g1) {
    if (wlive) gl_df2_stage16_q8(sm_w_all[sg][0] + wrow * 32u + wcol, gl_load_u32x4(Qt + g0 * 32u), float(Sn[g0]));
    else gl_df2_nax_zero16(sm_w_all[sg][0] + wrow * 32u + wcol);
    *reinterpret_cast<threadgroup uint4*>(sm_x_all[sg][0] + xr * 32u + xc) =
        xlive ? gl_load_u32x4(Xt + ulong(g0) * 64u) : uint4(0u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint cur = 0u;
    for (uint g = g0; g < g1; ++g) {
      const bool more = (g + 1u) < g1;
      uint4 nq = uint4(0u), nx = uint4(0u);
      float ns = 0.0f;
      if (more) {
        if (wlive) { nq = gl_load_u32x4(Qt + (g + 1u) * 32u); ns = float(Sn[g + 1u]); }
        if (xlive) nx = gl_load_u32x4(Xt + ulong(g + 1u) * 64u);
      }
      if (cur == 0u) op.run(tx0, tw0, tot); else op.run(tx1, tw1, tot);
      if (more) {
        const uint nxt = cur ^ 1u;
        if (wlive) gl_df2_stage16_q8(sm_w_all[sg][nxt] + wrow * 32u + wcol, nq, ns);
        else gl_df2_nax_zero16(sm_w_all[sg][nxt] + wrow * 32u + wcol);
        *reinterpret_cast<threadgroup uint4*>(sm_x_all[sg][nxt] + xr * 32u + xc) = nx;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        cur = nxt;
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* sp = part + sg * 128u;
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      const auto idx = tot.get_multidimensional_index(i);
      sp[uint(idx[1]) * 16u + uint(idx[0])] = tot[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = sg * 32u + lane; idx < 128u; idx += SK * 32u) {
    const uint r = idx >> 4, c = idx & 15u;
    const uint rr = r0 + r, cc = n0 + c;
    if (rr < a.rows && cc < a.N) {
      float sum = part[idx];
      _Pragma("clang loop unroll(full)") for (uint o = 1u; o < SK; ++o) sum += part[o * 128u + idx];
      Y[ulong(rr) * a.y_stride + cc] = bfloat(sum);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void gl_df2_nax_linear_q8_m8_sk4_k32(
    device const bfloat* X [[buffer(0)]], device const uchar* Q [[buffer(1)]],
    device const half* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant Df2LinearArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup union {
    struct { alignas(16) bfloat w[4][2][16 * 32]; alignas(16) bfloat x[4][2][8 * 32]; } s;
    float part[4 * 128];
  } u;
  gl_df2_nax_q8_m8_k32_impl<4u>(X, Q, S, Y, a, tg, sg, lane, u.s.w, u.s.x, u.part);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void gl_df2_nax_linear_q8_m8_sk8_k32(
    device const bfloat* X [[buffer(0)]], device const uchar* Q [[buffer(1)]],
    device const half* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant Df2LinearArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup union {
    struct { alignas(16) bfloat w[8][2][16 * 32]; alignas(16) bfloat x[8][2][8 * 32]; } s;
    float part[8 * 128];
  } u;
  gl_df2_nax_q8_m8_k32_impl<8u>(X, Q, S, Y, a, tg, sg, lane, u.s.w, u.s.x, u.part);
}

// Wide BN=32 Split-K=4 8x32x32 ping-ponged Metal 4 NAX Q8 linear: 1 lane = 1 complete 32-weight Q8 group!
// Halves scale reads, X reads, and TG count vs BN=16 (20 KB SRAM, 128 thr, 4 independent SGs).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_df2_nax_linear_q8_m8_n32_sk4_k32(
    device const bfloat* X [[buffer(0)]], device const uchar* Q [[buffer(1)]],
    device const half* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant Df2LinearArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 32u, r0 = tg.y * 8u, groups = a.K >> 5;
  const uint g0 = (groups * sg) >> 2, g1 = (groups * (sg + 1u)) >> 2;
  const uint wrow = lane;
  const bool wlive = (n0 + wrow) < a.N;
  const uint wn = min(n0 + wrow, a.N - 1u);
  device const uchar* Qt = Q + ulong(wn) * a.K;
  device const half* Sn = S + ulong(wn) * groups;
  const uint xr = lane >> 2, xc = (lane & 3u) << 3;
  const bool xlive = (r0 + xr) < a.rows;
  device const uchar* Xt = xlive
      ? reinterpret_cast<device const uchar*>(X + ulong(r0 + xr) * a.x_stride + xc)
      : nullptr;

  threadgroup union {
    struct { alignas(16) bfloat w[4][2][32 * 32]; alignas(16) bfloat x[4][2][8 * 32]; } s;
    float part[4 * 256];
  } u;

  constexpr auto desc = matmul2d_descriptor(8, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx0(u.s.x[sg][0], dextents<int32_t, 2>(32, 8));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx1(u.s.x[sg][1], dextents<int32_t, 2>(32, 8));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw0(u.s.w[sg][0], dextents<int32_t, 2>(32, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw1(u.s.w[sg][1], dextents<int32_t, 2>(32, 32));
  auto tot = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tw0), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  if (g0 < g1) {
    if (wlive) {
      device const uchar* qp = Qt + g0 * 32u;
      gl_df2_stage32_q8(u.s.w[sg][0] + wrow * 32u, gl_load_u32x4(qp), gl_load_u32x4(qp + 16u), float(Sn[g0]));
    } else {
      gl_df2_nax_zero16(u.s.w[sg][0] + wrow * 32u);
      gl_df2_nax_zero16(u.s.w[sg][0] + wrow * 32u + 16u);
    }
    *reinterpret_cast<threadgroup uint4*>(u.s.x[sg][0] + xr * 32u + xc) =
        xlive ? gl_load_u32x4(Xt + ulong(g0) * 64u) : uint4(0u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint cur = 0u;
    for (uint g = g0; g < g1; ++g) {
      const bool more = (g + 1u) < g1;
      uint4 nq0 = uint4(0u), nq1 = uint4(0u), nx = uint4(0u);
      float ns = 0.0f;
      if (more) {
        if (wlive) {
          device const uchar* qp = Qt + (g + 1u) * 32u;
          nq0 = gl_load_u32x4(qp);
          nq1 = gl_load_u32x4(qp + 16u);
          ns = float(Sn[g + 1u]);
        }
        if (xlive) nx = gl_load_u32x4(Xt + ulong(g + 1u) * 64u);
      }
      if (cur == 0u) op.run(tx0, tw0, tot); else op.run(tx1, tw1, tot);
      if (more) {
        const uint nxt = cur ^ 1u;
        if (wlive) gl_df2_stage32_q8(u.s.w[sg][nxt] + wrow * 32u, nq0, nq1, ns);
        else { gl_df2_nax_zero16(u.s.w[sg][nxt] + wrow * 32u); gl_df2_nax_zero16(u.s.w[sg][nxt] + wrow * 32u + 16u); }
        *reinterpret_cast<threadgroup uint4*>(u.s.x[sg][nxt] + xr * 32u + xc) = nx;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        cur = nxt;
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* sp = u.part + sg * 256u;
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      const auto idx = tot.get_multidimensional_index(i);
      sp[uint(idx[1]) * 32u + uint(idx[0])] = tot[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = sg * 32u + lane; idx < 256u; idx += 128u) {
    const uint r = idx >> 5, c = idx & 31u;
    const uint rr = r0 + r, cc = n0 + c;
    if (rr < a.rows && cc < a.N) {
      const float sum = (u.part[idx] + u.part[256u + idx]) + (u.part[512u + idx] + u.part[768u + idx]);
      Y[ulong(rr) * a.y_stride + cc] = bfloat(sum);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void gl_df2_nax_linear_q8_m8_sk4(
    device const bfloat* X [[buffer(0)]], device const uchar* Q [[buffer(1)]],
    device const half* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant Df2LinearArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup union {
    struct { alignas(16) bfloat w[4 * 16 * 64]; alignas(16) bfloat x[4 * 8 * 64]; } s;
    float part[4 * 128];
  } u;
  gl_df2_nax_q8_m8_impl<4u>(X, Q, S, Y, a, tg, sg, lane, u.s.w, u.s.x, u.part);
}

// 8x32x64 Metal 4 NAX affine Q4 per-32 linear -> BF16 (64 thr, 2 SGs, 1 full 32-elem group/thr, K % 64 == 0).
[[kernel, max_total_threads_per_threadgroup(64)]] void gl_df2_nax_linear_q4_m8(
    device const bfloat* X [[buffer(0)]], device const uchar* Q [[buffer(1)]],
    device const half2* SM [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant Df2LinearArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  alignas(16) threadgroup bfloat sm_w[32 * 64];
  alignas(16) threadgroup bfloat sm_x[8 * 64];
  const uint n0 = tg.x * 32u, r0 = tg.y * 8u, pairs = a.K >> 6, groups = a.K >> 5;
  const uint wrow = tid >> 1, wgrp = tid & 1u;
  const bool wlive = (n0 + wrow) < a.N;
  const uint wn = min(n0 + wrow, a.N - 1u);
  device const uchar* Qt = Q + ulong(wn) * (a.K >> 1);
  device const half2* SMn = SM + ulong(wn) * groups;
  const uint xr = tid >> 3, xc = (tid & 7u) << 3;
  const bool xlive = (r0 + xr) < a.rows;

  constexpr auto desc = matmul2d_descriptor(8, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<2>> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx(sm_x, dextents<int32_t, 2>(64, 8));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw(sm_w, dextents<int32_t, 2>(64, 32));
  auto tot = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  for (uint g2 = 0u; g2 < pairs; ++g2) {
    const uint g = g2 * 2u + wgrp;
    threadgroup bfloat* wdst = sm_w + wrow * 64u + wgrp * 32u;
    if (wlive) {
      gl_df2_stage32_q4(wdst, gl_load_u32x4(Qt + (g << 4)), float2(SMn[g]));
    } else {
      gl_df2_nax_zero16(wdst);
      gl_df2_nax_zero16(wdst + 16u);
    }
    if (xlive) {
      device const uchar* src = reinterpret_cast<device const uchar*>(X + ulong(r0 + xr) * a.x_stride + g2 * 64u + xc);
      *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 64u + xc) = gl_load_u32x4(src);
    } else {
      *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 64u + xc) = uint4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tx, tw, tot);
    if (g2 + 1u < pairs) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      const auto idx = tot.get_multidimensional_index(i);
      const uint rr = r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr < a.rows && cc < a.N) Y[ulong(rr) * a.y_stride + cc] = bfloat(tot[i]);
    }
  }
}
#endif
