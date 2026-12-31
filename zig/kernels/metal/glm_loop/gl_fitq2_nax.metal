// GLM-5.4 FITQ 2.0 Metal 3.2 + Metal 4 NAX K-contiguous dense & MoE kernels (fq2/fq3/fq4/fq6/plain8).
// 0-ULP row-invariant across rows=1..16 via 16x32x16 in-TG Split-K NAX + 1-SG zero-barrier FWHT-128 fusions.
#pragma METAL fp contract(off)
#include "gl_common.h"

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

constant constexpr uint GL_FQ2_MAX_BUCKETS = 1024u;
constant constexpr uint GL_FQ2_NUM_CLS = 2u; // 0: fq2 (code 6), 1: any other code (0..15)

constant uint gl_fq2_words[16] = {
    4u, 6u, 8u, 10u, 12u, 14u, 16u, 20u, 24u, 28u, 32u, 36u, 40u, 44u, 48u, 64u};
constant uint gl_fq2_wc[15] = {
    4u, 6u, 8u, 10u, 12u, 14u, 16u, 20u, 16u, 12u, 16u, 20u, 16u, 12u, 16u};
constant uint gl_fq2_ks[15] = {
    8u, 12u, 8u, 10u, 12u, 7u, 8u, 10u, 8u, 6u, 8u, 10u, 8u, 6u, 8u};
constant uint gl_fq2_fbits[15] = {
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 1u, 2u, 2u, 2u, 3u, 4u, 4u};
constant uint gl_fq2_sc[15] = {
    1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 4u, 3u, 3u};
constant uint gl_fq2_delta[15] = {
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 8u, 4u, 4u, 4u, 7u, 4u, 4u};
constant float gl_fq2_centre[16] = {
    1.5f, 1.0f, 7.5f, 15.0f, 15.0f, 15.0f, 22.5f, 22.5f,
    19.0f, 21.0f, 28.5f, 28.5f, 114.5f, 97.5f, 120.0f, 128.0f};
constant uint gl_fq2_k0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constant uint gl_fq2_k1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

struct GlFq2RepackArgs {
  uint n_tiles, k_tiles, words, is_plain8;
};
static_assert(sizeof(GlFq2RepackArgs) == 16, "GlFq2RepackArgs ABI mismatch");

struct GlFq2DenseArgs {
  uint rows, k, n, code;
  uint rot_in, rot_out, k_splits, pad0;
  float unit;
  uint pad1, pad2, pad3;
};
static_assert(sizeof(GlFq2DenseArgs) == 48, "GlFq2DenseArgs ABI mismatch");

struct GlFq2FuseArgs {
  uint rows, dim, code, rot_out;
  uint k_splits, write_norm, code_u, rot_out_u;
  float unit, unit_u, eps;
  uint pad0;
};
static_assert(sizeof(GlFq2FuseArgs) == 48, "GlFq2FuseArgs ABI mismatch");

struct GlFq2Expert {
  const device uint* w_k;
  const device float* s_row;
  const device uint* sign_out;
  ulong n32_stride;
  float unit;
  uint code;
  uint rot_out;
  uint pad0;
};
static_assert(sizeof(GlFq2Expert) == 48, "GlFq2Expert ABI mismatch");

struct GlFq2NaxBucket {
  uint expert, offset, count, pad;
};
static_assert(sizeof(GlFq2NaxBucket) == 16, "GlFq2NaxBucket ABI mismatch");

struct GlFq2NaxMoeArgs {
  uint rows, hidden, moe_inter, num_experts;
  uint top_k, bmax, has_shared;
  float routed_scale;
};
static_assert(sizeof(GlFq2NaxMoeArgs) == 32, "GlFq2NaxMoeArgs ABI mismatch");

struct GlFq2NaxPlan {
  uint ind_g[GL_FQ2_NUM_CLS][4];
  uint ind_u[GL_FQ2_NUM_CLS][4];
  uint ind_d[GL_FQ2_NUM_CLS][4];
  uint total_buckets, pairs, bmax, pad0;
  GlFq2NaxBucket buckets[GL_FQ2_MAX_BUCKETS];
  uint bidx_g[GL_FQ2_NUM_CLS][GL_FQ2_MAX_BUCKETS];
  uint bidx_u[GL_FQ2_NUM_CLS][GL_FQ2_MAX_BUCKETS];
  uint bidx_d[GL_FQ2_NUM_CLS][GL_FQ2_MAX_BUCKETS];
};

inline uint gl_fq2_sign(const device uint* signs, uint i) { return (signs[i >> 5] >> (i & 31u)) & 1u; }
inline float gl_fq2_neg(float x, uint s) { return as_type<float>(as_type<uint>(x) ^ (s << 31)); }
inline half gl_fq2_to_half(float v) { return isfinite(v) ? half(clamp(v, -65504.0f, 65504.0f)) : half(v); }
inline uint gl_fq2_nib(uint u) { return (u & 0x0F0F0F0Fu) + ((u >> 4) & 0x0F0F0F0Fu); }
inline float gl_fq2_scale(float acc, uint code, float unit, float s_row) {
  return (code == 15u) ? (acc * s_row) : ((acc * unit) * s_row);
}
inline float gl_fq2_inv_sqrt128() { return 1.0f / as_type<float>(0x413504F3u); }

// 1-simdgroup zero-barrier 128-point Sylvester FWHT (4 floats/lane).
inline void gl_fq2_fwht128(thread float (&v)[4], uint lane) {
  _Pragma("clang loop unroll(full)") for (uint d = 1u; d < 32u; d <<= 1u) {
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? (peer - v[j]) : (v[j] + peer);
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}

inline float gl_fq2_simd_sum(float v) {
  v += simd_shuffle_xor(v, ushort(16u));
  v += simd_shuffle_xor(v, ushort(8u));
  v += simd_shuffle_xor(v, ushort(4u));
  v += simd_shuffle_xor(v, ushort(2u));
  v += simd_shuffle_xor(v, ushort(1u));
  return v;
}

// Generic FITQ 2.0 tile window/fine helpers for rare codes (0..14).
inline uint gl_fq2_win(const device uint* tile, uint wc, uint end) {
  const uint nbits = wc << 5;
  const uint b = (end >= 32u) ? (end - 32u) : (end + nbits - 32u);
  const uint j = b >> 5;
  const uint r = b & 31u;
  const uint a = tile[j];
  if (r == 0u) return a;
  const uint j1 = (j + 1u == wc) ? 0u : (j + 1u);
  return (a << r) | (tile[j1] >> (32u - r));
}

inline uint gl_fq2_fine(const device uint* fine, uint t, uint fbits) {
  if (fbits == 1u) return (fine[t >> 3] >> (t & 7u)) & 0x01010101u;
  if (fbits == 2u) return (fine[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
  if (fbits == 4u) return (fine[t >> 1] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
  const uint g = 3u * (t >> 3), u0 = fine[g], u1 = fine[g + 1u], u2 = fine[g + 2u];
  switch (t & 7u) {
    case 0u: return u0 & 0x07070707u;
    case 1u: return (u0 >> 3) & 0x07070707u;
    case 2u: return u1 & 0x07070707u;
    case 3u: return (u1 >> 3) & 0x07070707u;
    case 4u: return u2 & 0x07070707u;
    case 5u: return (u2 >> 3) & 0x07070707u;
    case 6u: return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
    default: return ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
  }
}

inline uint4 gl_fq2_decode_rare(const device uint* tile, uint code, uint rn) {
  const uint wc = gl_fq2_wc[code], ks = gl_fq2_ks[code];
  if (code >= 5u) {
    const uint fbits = gl_fq2_fbits[code], sc = gl_fq2_sc[code], delta = gl_fq2_delta[code];
    const bool mask24 = (code == 9u || code == 13u);
    const bool is_q2 = (code == 5u || code == 8u || code == 9u);
    const bool is_q4 = (code == 14u);
    const device uint* fine = tile + wc;
    uint o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u;
    _Pragma("clang loop unroll(full)") for (uint s = 0u; s < 4u; ++s) {
      const uint t = 4u * rn + s;
      uint x = gl_fq2_win(tile, wc, (t + 1u) * ks);
      if (mask24) x &= 0x00FFFFFFu;
      uint c = gl_fq2_nib(x * gl_fq2_k0[t & 3u]);
      if (!is_q2) {
        const uint b = x * gl_fq2_k1[t & 3u];
        c += is_q4 ? gl_fq2_nib(b) : (b & 0x0F0F0F0Fu);
      }
      const uint v = (fbits != 0u) ? (sc * c + delta * gl_fq2_fine(fine, t, fbits)) : c;
      if (s == 0u) o0 = v; else if (s == 1u) o1 = v; else if (s == 2u) o2 = v; else o3 = v;
    }
    return uint4(o0, o1, o2, o3);
  }
  if (code <= 1u) {
    const uint t = rn;
    const uint a = gl_fq2_win(tile, wc, (t + 1u) * ks) * gl_fq2_k0[t & 3u];
    const uint u = (code == 0u) ? a : (a - ((a >> 1) & 0x55555555u));
    return uint4(u & 0x03030303u, (u >> 2) & 0x03030303u, (u >> 4) & 0x03030303u, (u >> 6) & 0x03030303u);
  }
  const uint t0 = 2u * rn, t1 = t0 + 1u;
  const uint x0 = gl_fq2_win(tile, wc, (t0 + 1u) * ks), a0 = x0 * gl_fq2_k0[t0 & 3u];
  const uint x1 = gl_fq2_win(tile, wc, (t1 + 1u) * ks), a1 = x1 * gl_fq2_k0[t1 & 3u];
  return uint4(
      (code == 2u) ? (a0 & 0x0F0F0F0Fu) : gl_fq2_nib(a0),
      (code == 2u) ? ((a0 >> 4) & 0x0F0F0F0Fu) : gl_fq2_nib(x0 * gl_fq2_k1[t0 & 3u]),
      (code == 2u) ? (a1 & 0x0F0F0F0Fu) : gl_fq2_nib(a1),
      (code == 2u) ? ((a1 >> 4) & 0x0F0F0F0Fu) : gl_fq2_nib(x1 * gl_fq2_k1[t1 & 3u]));
}

// Specialized zero-branch coalesced decoders (16-lane half-warp -> one 16x16 FITQ 2.0 tile).
// fq2 (code 6: wc=16, words=16, ks=8, fbits=0, q3, centre=22.5).
inline uint4 gl_fq2_decode_c6_words(uint w_c, uint rn, uint hb) {
  const uint w0 = simd_shuffle(w_c, ushort(hb | ((rn + 15u) & 15u)));
  const uint x0 = (w0 << 8) | (w_c >> 24), x1 = (w0 << 16) | (w_c >> 16), x2 = (w0 << 24) | (w_c >> 8);
  return uint4(
      gl_fq2_nib(x0 * gl_fq2_k0[0]) + ((x0 * gl_fq2_k1[0]) & 0x0F0F0F0Fu),
      gl_fq2_nib(x1 * gl_fq2_k0[1]) + ((x1 * gl_fq2_k1[1]) & 0x0F0F0F0Fu),
      gl_fq2_nib(x2 * gl_fq2_k0[2]) + ((x2 * gl_fq2_k1[2]) & 0x0F0F0F0Fu),
      gl_fq2_nib(w_c * gl_fq2_k0[3]) + ((w_c * gl_fq2_k1[3]) & 0x0F0F0F0Fu));
}

// fq3 (code 8: wc=16, fine=8, words=24, ks=8, fbits=1, q2, delta=8, centre=19.0; 1 imul / 4 weights).
inline uint4 gl_fq2_decode_c8_words(uint w_c, uint f_raw, uint rn, uint hb) {
  const uint w0 = simd_shuffle(w_c, ushort(hb | ((rn + 15u) & 15u)));
  const uint f = simd_shuffle(f_raw, ushort(hb | (rn >> 1)));
  const uint fv = ((rn & 1u) != 0u) ? (f >> 4) : f;
  const uint x0 = (w0 << 8) | (w_c >> 24), x1 = (w0 << 16) | (w_c >> 16), x2 = (w0 << 24) | (w_c >> 8);
  return uint4(
      gl_fq2_nib(x0 * gl_fq2_k0[0]) + ((fv & 0x01010101u) << 3),
      gl_fq2_nib(x1 * gl_fq2_k0[1]) + ((fv & 0x02020202u) << 2),
      gl_fq2_nib(x2 * gl_fq2_k0[2]) + ((fv & 0x04040404u) << 1),
      gl_fq2_nib(w_c * gl_fq2_k0[3]) + (fv & 0x08080808u));
}

// fq4 (code 10: wc=16, fine=16, words=32, ks=8, fbits=2, q3, delta=4, centre=28.5).
inline uint4 gl_fq2_decode_c10_words(uint w_c, uint f0, uint rn, uint hb) {
  const uint w0 = simd_shuffle(w_c, ushort(hb | ((rn + 15u) & 15u)));
  const uint x0 = (w0 << 8) | (w_c >> 24), x1 = (w0 << 16) | (w_c >> 16), x2 = (w0 << 24) | (w_c >> 8);
  const uint c0 = gl_fq2_nib(x0 * gl_fq2_k0[0]) + ((x0 * gl_fq2_k1[0]) & 0x0F0F0F0Fu);
  const uint c1 = gl_fq2_nib(x1 * gl_fq2_k0[1]) + ((x1 * gl_fq2_k1[1]) & 0x0F0F0F0Fu);
  const uint c2 = gl_fq2_nib(x2 * gl_fq2_k0[2]) + ((x2 * gl_fq2_k1[2]) & 0x0F0F0F0Fu);
  const uint c3 = gl_fq2_nib(w_c * gl_fq2_k0[3]) + ((w_c * gl_fq2_k1[3]) & 0x0F0F0F0Fu);
  return uint4(
      c0 + ((f0 & 0x03030303u) << 2),
      c1 + (((f0 >> 2) & 0x03030303u) << 2),
      c2 + (((f0 >> 4) & 0x03030303u) << 2),
      c3 + (((f0 >> 6) & 0x03030303u) << 2));
}

// fq6 (code 14: wc=16, fine=32, words=48, ks=8, fbits=4, q4, sc=3, delta=4, centre=120.0).
inline uint4 gl_fq2_decode_c14_words(uint w_c, uint f0, uint f1, uint rn, uint hb) {
  const uint w0 = simd_shuffle(w_c, ushort(hb | ((rn + 15u) & 15u)));
  const uint x0 = (w0 << 8) | (w_c >> 24), x1 = (w0 << 16) | (w_c >> 16), x2 = (w0 << 24) | (w_c >> 8);
  const uint c0 = gl_fq2_nib(x0 * gl_fq2_k0[0]) + gl_fq2_nib(x0 * gl_fq2_k1[0]);
  const uint c1 = gl_fq2_nib(x1 * gl_fq2_k0[1]) + gl_fq2_nib(x1 * gl_fq2_k1[1]);
  const uint c2 = gl_fq2_nib(x2 * gl_fq2_k0[2]) + gl_fq2_nib(x2 * gl_fq2_k1[2]);
  const uint c3 = gl_fq2_nib(w_c * gl_fq2_k0[3]) + gl_fq2_nib(w_c * gl_fq2_k1[3]);
  return uint4(
      3u * c0 + ((f0 & 0x0F0F0F0Fu) << 2),
      3u * c1 + (((f0 >> 4) & 0x0F0F0F0Fu) << 2),
      3u * c2 + ((f1 & 0x0F0F0F0Fu) << 2),
      3u * c3 + (((f1 >> 4) & 0x0F0F0F0Fu) << 2));
}

// Load one row of 16 weights from a K-contiguous N=32 strip p = w_k + tg_n32 * n32_stride + kt * (2 * words).
inline uint4 gl_fq2_load_strip32_any(const device uint* p, uint code, uint lane) {
  const uint rn = lane & 15u, hb = lane & 16u;
  if (code == 15u) return reinterpret_cast<const device uint4*>(p)[lane];
  if (code == 6u) return gl_fq2_decode_c6_words(p[lane], rn, hb);
  const uint w = gl_fq2_words[code];
  const device uint* tile = p + ((lane >= 16u) ? w : 0u);
  if (code == 8u) return gl_fq2_decode_c8_words(tile[rn], (rn < 8u) ? tile[16u + rn] : 0u, rn, hb);
  if (code == 10u) return gl_fq2_decode_c10_words(tile[rn], tile[16u + rn], rn, hb);
  if (code == 14u) {
    const uint2 f = *reinterpret_cast<const device uint2*>(tile + 16u + 2u * rn);
    return gl_fq2_decode_c14_words(tile[rn], f.x, f.y, rn, hb);
  }
  return gl_fq2_decode_rare(tile, code, rn);
}

// 1. Streaming K-contiguous repack: [K/16, N/16, words] u32 -> [N/32, K/16, 2, words] u32
//    (or plain8 u8[N, K] -> [N/32, K/16, 32, 4] u32). Grid (N/32, K/16, 1), tg 128.
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_fq2_repack_n32_kcontig(
    const device uint* src [[buffer(0)]],
    device uint* dst [[buffer(1)]],
    constant GlFq2RepackArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint n32 = tg.x, tk = tg.y;
  const uint n_pairs = a.n_tiles >> 1;
  if (n32 >= n_pairs || tk >= a.k_tiles) return;
  if (a.is_plain8 != 0u) {
    const uint row_in_32 = tid >> 2, col_u32 = tid & 3u;
    const uint row = (n32 << 5) + row_in_32;
    const ulong k_u32 = ulong(a.k_tiles) * 4u;
    const ulong dst_off = (ulong(n32) * a.k_tiles + tk) * 128u + tid;
    dst[dst_off] = src[ulong(row) * k_u32 + ulong(tk) * 4u + col_u32];
    return;
  }
  const uint w = a.words;
  const uint total = 2u * w;
  const ulong dst_base = (ulong(n32) * a.k_tiles + tk) * total;
  const ulong src_row0 = (ulong(tk) * a.n_tiles + (n32 << 1)) * w;
  for (uint i = tid; i < total; i += 128u) {
    dst[dst_base + i] = src[src_row0 + i];
  }
}

// 2. Fast 1-SG zero-barrier input rotation: BF16 [rows, K] -> FP16 [rows, K] (grid (K/128, rows, 1), tg 32).
[[kernel, max_total_threads_per_threadgroup(32)]] void gl_fq2_rot_in_bf16(
    const device bfloat* x [[buffer(0)]],
    const device uint* signs [[buffer(1)]],
    device half* y [[buffer(2)]],
    constant GlFq2DenseArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint base = tg.x * 128u, r = tg.y;
  if (base >= a.k || r >= a.rows) return;
  const ulong off = ulong(r) * a.k + base;
  if (a.rot_in != 128u) {
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint c = lane + 32u * j;
      y[off + c] = gl_fq2_to_half(float(x[off + c]));
    }
    return;
  }
  float v[4];
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    const uint c = lane + 32u * j;
    v[j] = gl_fq2_neg(float(x[off + c]), gl_fq2_sign(signs, base + c));
  }
  gl_fq2_fwht128(v, lane);
  const float inv_r = gl_fq2_inv_sqrt128();
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    y[off + lane + 32u * j] = gl_fq2_to_half(v[j] * inv_r);
  }
}

// 3. Fast 1-SG zero-barrier dense Split-K reduce + scale + FWHT-128 + sign_out -> BF16 or FP32.
template <bool OUT_F32>
inline void gl_fq2_dense_rot_out_impl(
    const device float* partials,
    const device float* s_row,
    const device uint* sign_out,
    device void* y_raw,
    constant GlFq2DenseArgs& a,
    uint2 tg,
    uint lane) {
  const uint base = tg.x * 128u, r = tg.y;
  if (base >= a.n || r >= a.rows) return;
  const uint ks_n = max(1u, a.k_splits);
  const ulong ks_stride = ulong(a.rows) * a.n;
  const ulong rbase = ulong(r) * a.n;
  float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint ks = 0u; ks < ks_n; ++ks) {
    const ulong p = ulong(ks) * ks_stride + rbase + base + lane;
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) v[j] += partials[p + 32u * j];
  }
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    v[j] = gl_fq2_scale(v[j], a.code, a.unit, s_row[base + lane + 32u * j]);
  }
  if (a.rot_out == 128u) {
    gl_fq2_fwht128(v, lane);
    const float inv_r = gl_fq2_inv_sqrt128();
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      v[j] = gl_fq2_neg(v[j] * inv_r, gl_fq2_sign(sign_out, base + lane + 32u * j));
    }
  }
  if (OUT_F32) {
    device float* dst = reinterpret_cast<device float*>(y_raw) + rbase + base + lane;
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) dst[32u * j] = v[j];
  } else {
    device bfloat* dst = reinterpret_cast<device bfloat*>(y_raw) + rbase + base + lane;
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) dst[32u * j] = bfloat(v[j]);
  }
}

[[kernel, max_total_threads_per_threadgroup(32)]] void gl_fq2_dense_rot_out_bf16(
    const device float* partials [[buffer(0)]], const device float* s_row [[buffer(1)]],
    const device uint* sign_out [[buffer(2)]], device bfloat* y [[buffer(3)]],
    constant GlFq2DenseArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  gl_fq2_dense_rot_out_impl<false>(partials, s_row, sign_out, y, a, tg, lane);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void gl_fq2_dense_rot_out_f32(
    const device float* partials [[buffer(0)]], const device float* s_row [[buffer(1)]],
    const device uint* sign_out [[buffer(2)]], device float* y [[buffer(3)]],
    constant GlFq2DenseArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  gl_fq2_dense_rot_out_impl<true>(partials, s_row, sign_out, y, a, tg, lane);
}

// 4. Fused q_a Split-K reduce + rot_out + q_a_norm RMS + q_b rot_in -> q_a_norm BF16 & q_b_rot FP16.
//    Grid (rows, 1, 1), tg 512 (16 SGs, dim <= 4096, dim % 128 == 0).
[[kernel, max_total_threads_per_threadgroup(512)]] void gl_fq2_qa_rot_out_norm_rot_in(
    const device float* sums_sk [[buffer(0)]],
    const device float* s_row_qa [[buffer(1)]],
    const device uint* sign_out_qa [[buffer(2)]],
    const device bfloat* norm_w [[buffer(3)]],
    const device uint* sign_in_qb [[buffer(4)]],
    device bfloat* q_a_norm [[buffer(5)]],
    device half* q_b_rot [[buffer(6)]],
    constant GlFq2FuseArgs& a [[buffer(7)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg_x;
  if (r >= a.rows || a.dim == 0u || a.dim > 4096u || (a.dim & 127u) != 0u) return;
  const uint nblk = a.dim >> 7;
  const uint ks_n = max(1u, a.k_splits);
  const ulong ks_stride = ulong(a.rows) * a.dim;
  const ulong rbase = ulong(r) * a.dim;
  const float inv_r = gl_fq2_inv_sqrt128();
  threadgroup float part[16];
  float vals[2][4];
  float ss = 0.0f;
  for (uint bi = 0u; bi < 2u; ++bi) {
    const uint blk = sg + bi * 16u;
    if (blk >= nblk) break;
    const uint base = blk * 128u;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint ks = 0u; ks < ks_n; ++ks) {
      const ulong p = ulong(ks) * ks_stride + rbase + base + lane;
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) v[j] += sums_sk[p + 32u * j];
    }
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      v[j] = gl_fq2_scale(v[j], a.code, a.unit, s_row_qa[base + lane + 32u * j]);
    }
    if (a.rot_out == 128u) {
      gl_fq2_fwht128(v, lane);
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        v[j] = gl_fq2_neg(v[j] * inv_r, gl_fq2_sign(sign_out_qa, base + lane + 32u * j));
      }
    }
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const float bv = float(bfloat(v[j]));
      vals[bi][j] = bv;
      ss = fma(bv, bv, ss);
    }
  }
  ss = gl_fq2_simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7])) +
                    ((part[8] + part[9]) + (part[10] + part[11])) + ((part[12] + part[13]) + (part[14] + part[15]));
  const float rstd = precise::rsqrt(tot / float(a.dim) + a.eps);
  for (uint bi = 0u; bi < 2u; ++bi) {
    const uint blk = sg + bi * 16u;
    if (blk >= nblk) break;
    const uint base = blk * 128u;
    float v[4];
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      const float nw = float(bfloat(vals[bi][j] * rstd * float(norm_w[col])));
      if (a.write_norm != 0u) q_a_norm[rbase + col] = bfloat(nw);
      v[j] = gl_fq2_neg(nw, gl_fq2_sign(sign_in_qb, col));
    }
    gl_fq2_fwht128(v, lane);
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      q_b_rot[rbase + base + lane + 32u * j] = gl_fq2_to_half(v[j] * inv_r);
    }
  }
}

// 5. Fused o_proj Split-K reduce + rot_out + residual add + post_norm RMS -> x_norm BF16.
//    Grid (rows, 1, 1), tg 512 (16 SGs, dim <= 8192, dim % 128 == 0).
[[kernel, max_total_threads_per_threadgroup(512)]] void gl_fq2_o_rot_out_add_rms(
    const device float* sums_sk [[buffer(0)]],
    const device float* s_row [[buffer(1)]],
    const device uint* sign_out [[buffer(2)]],
    device bfloat* residual [[buffer(3)]],
    const device bfloat* norm_w [[buffer(4)]],
    device bfloat* x_norm [[buffer(5)]],
    constant GlFq2FuseArgs& a [[buffer(6)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg_x;
  if (r >= a.rows || a.dim == 0u || a.dim > 8192u || (a.dim & 127u) != 0u) return;
  const uint nblk = a.dim >> 7;
  const uint ks_n = max(1u, a.k_splits);
  const ulong ks_stride = ulong(a.rows) * a.dim;
  const ulong rbase = ulong(r) * a.dim;
  const float inv_r = gl_fq2_inv_sqrt128();
  threadgroup float part[16];
  float vals[4][4];
  float ss = 0.0f;
  for (uint bi = 0u; bi < 4u; ++bi) {
    const uint blk = sg + bi * 16u;
    if (blk >= nblk) break;
    const uint base = blk * 128u;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint ks = 0u; ks < ks_n; ++ks) {
      const ulong p = ulong(ks) * ks_stride + rbase + base + lane;
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) v[j] += sums_sk[p + 32u * j];
    }
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      v[j] = gl_fq2_scale(v[j], a.code, a.unit, s_row[base + lane + 32u * j]);
    }
    if (a.rot_out == 128u) {
      gl_fq2_fwht128(v, lane);
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        v[j] = gl_fq2_neg(v[j] * inv_r, gl_fq2_sign(sign_out, base + lane + 32u * j));
      }
    }
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      const float rv = float(bfloat(float(residual[rbase + col]) + float(bfloat(v[j]))));
      residual[rbase + col] = bfloat(rv);
      vals[bi][j] = rv;
      ss = fma(rv, rv, ss);
    }
  }
  ss = gl_fq2_simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7])) +
                    ((part[8] + part[9]) + (part[10] + part[11])) + ((part[12] + part[13]) + (part[14] + part[15]));
  const float rstd = precise::rsqrt(tot / float(a.dim) + a.eps);
  for (uint bi = 0u; bi < 4u; ++bi) {
    const uint blk = sg + bi * 16u;
    if (blk >= nblk) break;
    const uint base = blk * 128u;
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      x_norm[rbase + col] = bfloat(vals[bi][j] * rstd * float(norm_w[col]));
    }
  }
}

// 5b. Full-GPU Pass 1 (grid (dim/128, rows), tg 32): dense Split-K rot_out (+ optional residual add) -> dst + part_ss.
//     a.write_norm: 1 = residual add (o_proj); 0 = overwrite (q_a).
[[kernel, max_total_threads_per_threadgroup(32)]] void gl_fq2_dense_rot_out_ss(
    const device float* sums_sk [[buffer(0)]],
    const device float* s_row [[buffer(1)]],
    const device uint* sign_out [[buffer(2)]],
    device bfloat* dst [[buffer(3)]],
    device float* part_ss [[buffer(4)]],
    constant GlFq2FuseArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.y, blk = tg.x, nblk = a.dim >> 7, base = blk * 128u;
  if (r >= a.rows || blk >= nblk) return;
  const uint ks_n = max(1u, a.k_splits);
  const ulong ks_stride = ulong(a.rows) * a.dim;
  const ulong rbase = ulong(r) * a.dim;
  const float inv_r = gl_fq2_inv_sqrt128();
  float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint ks = 0u; ks < ks_n; ++ks) {
    const ulong p = ulong(ks) * ks_stride + rbase + base + lane;
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) v[j] += sums_sk[p + 32u * j];
  }
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    v[j] = gl_fq2_scale(v[j], a.code, a.unit, s_row[base + lane + 32u * j]);
  }
  if (a.rot_out == 128u) {
    gl_fq2_fwht128(v, lane);
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      v[j] = gl_fq2_neg(v[j] * inv_r, gl_fq2_sign(sign_out, base + lane + 32u * j));
    }
  }
  device bfloat* outp = dst + rbase;
  float ss = 0.0f;
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    const float val = (a.write_norm != 0u) ? float(bfloat(float(outp[col]) + float(bfloat(v[j])))) : float(bfloat(v[j]));
    outp[col] = bfloat(val);
    ss = fma(val, val, ss);
  }
  ss = gl_fq2_simd_sum(ss);
  if (lane == 0u) part_ss[r * nblk + blk] = ss;
}

// 5c. Full-GPU Pass 2 (grid (dim/128, rows), tg 32, dim <= 8192): deterministic partial-ss RMSNorm (+ optional rot_in).
//     a.write_norm: write x_norm; a.rot_out: do_rot (1: write rot_out with a.rot_out_u == 128 or copy).
[[kernel, max_total_threads_per_threadgroup(32)]] void gl_fq2_rms_rot_in_part(
    const device bfloat* src [[buffer(0)]],
    const device float* part_ss [[buffer(1)]],
    const device bfloat* norm_w [[buffer(2)]],
    const device uint* sign_in [[buffer(3)]],
    device bfloat* x_norm [[buffer(4)]],
    device half* rot_out [[buffer(5)]],
    constant GlFq2FuseArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.y, blk = tg.x, nblk = a.dim >> 7, base = blk * 128u;
  if (r >= a.rows || blk >= nblk) return;
  const device float* ps = part_ss + ulong(r) * nblk;
  float ls = (lane < nblk) ? ps[lane] : 0.0f;
  if (lane + 32u < nblk) ls += ps[lane + 32u];
  const float tot = gl_fq2_simd_sum(ls);
  const float rstd = precise::rsqrt(tot / float(a.dim) + a.eps);
  const ulong rbase = ulong(r) * a.dim;
  const device bfloat* sp = src + rbase;
  if (a.rot_out != 0u) {
    const float inv_r = gl_fq2_inv_sqrt128();
    float v[4];
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      const float xn = float(bfloat(float(sp[col]) * rstd * float(norm_w[col])));
      if (a.write_norm != 0u) x_norm[rbase + col] = bfloat(xn);
      v[j] = (a.rot_out_u == 128u) ? gl_fq2_neg(xn, gl_fq2_sign(sign_in, col)) : xn;
    }
    device half* dp = rot_out + rbase + base + lane;
    if (a.rot_out_u == 128u) {
      gl_fq2_fwht128(v, lane);
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) dp[32u * j] = gl_fq2_to_half(v[j] * inv_r);
    } else {
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) dp[32u * j] = gl_fq2_to_half(v[j]);
    }
  } else {
    device bfloat* dp = x_norm + rbase;
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      dp[col] = bfloat(float(sp[col]) * rstd * float(norm_w[col]));
    }
  }
}

// 6. Fused dense/shared gate+up Split-K reduce + rot_out + SwiGLU + down rot_in -> act_rot FP16.
//    Grid (dim/128, rows, 1), tg 32.
[[kernel, max_total_threads_per_threadgroup(32)]] void gl_fq2_gu_swiglu_rot_in(
    const device float* sums_g [[buffer(0)]],
    const device float* sums_u [[buffer(1)]],
    const device float* s_row_g [[buffer(2)]],
    const device uint* sign_out_g [[buffer(3)]],
    const device float* s_row_u [[buffer(4)]],
    const device uint* sign_out_u [[buffer(5)]],
    const device uint* sign_in_d [[buffer(6)]],
    device half* act_rot [[buffer(7)]],
    constant GlFq2FuseArgs& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint base = tg.x * 128u, r = tg.y;
  if (base >= a.dim || r >= a.rows) return;
  const uint ks_n = max(1u, a.k_splits);
  const ulong ks_stride = ulong(a.rows) * a.dim;
  const ulong rbase = ulong(r) * a.dim;
  const float inv_r = gl_fq2_inv_sqrt128();
  float vg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float vu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint ks = 0u; ks < ks_n; ++ks) {
    const ulong p = ulong(ks) * ks_stride + rbase + base + lane;
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      vg[j] += sums_g[p + 32u * j];
      vu[j] += sums_u[p + 32u * j];
    }
  }
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    vg[j] = gl_fq2_scale(vg[j], a.code, a.unit, s_row_g[col]);
    vu[j] = gl_fq2_scale(vu[j], a.code_u, a.unit_u, s_row_u[col]);
  }
  if (a.rot_out == 128u) {
    gl_fq2_fwht128(vg, lane);
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      vg[j] = gl_fq2_neg(vg[j] * inv_r, gl_fq2_sign(sign_out_g, base + lane + 32u * j));
    }
  }
  if (a.rot_out_u == 128u) {
    gl_fq2_fwht128(vu, lane);
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      vu[j] = gl_fq2_neg(vu[j] * inv_r, gl_fq2_sign(sign_out_u, base + lane + 32u * j));
    }
  }
  float va[4];
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    const float g = float(bfloat(vg[j]));
    const float u = float(bfloat(vu[j]));
    const float act = float(bfloat(gl_silu(g) * u));
    va[j] = (a.write_norm != 0u) ? gl_fq2_neg(act, gl_fq2_sign(sign_in_d, col)) : act;
  }
  if (a.write_norm != 0u) {
    gl_fq2_fwht128(va, lane);
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      act_rot[rbase + base + lane + 32u * j] = gl_fq2_to_half(va[j] * inv_r);
    }
  } else {
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      act_rot[rbase + base + lane + 32u * j] = gl_fq2_to_half(va[j]);
    }
  }
}

// 7. MoE TG-resident bucket + 2-class (fq2 vs any) indirect dispatch planner.
struct GlFq2PlanTg {
  atomic_uint counts[512];
  atomic_uint cursors[512];
  uint sg_cnt[8];
  uint sg_bkt[8];
  uint nb;
  atomic_uint cls_g[GL_FQ2_NUM_CLS];
  atomic_uint cls_u[GL_FQ2_NUM_CLS];
  atomic_uint cls_d[GL_FQ2_NUM_CLS];
  uint b_exp[GL_FQ2_MAX_BUCKETS];
};

inline uint gl_fq2_moe_cls(uint code) { return (code == 6u) ? 0u : 1u; }

inline void gl_fq2_build_plan_from_counts(
    threadgroup GlFq2PlanTg& s,
    const device GlFq2Expert* desc_g,
    const device GlFq2Expert* desc_u,
    const device GlFq2Expert* desc_d,
    device GlFq2NaxPlan* plan,
    constant GlFq2NaxMoeArgs& a,
    uint tid,
    uint sg,
    uint lane) {
  const uint ne = min(a.num_experts, 512u);
  const uint pairs = a.rows * a.top_k;
  const uint bmax = a.bmax;
  if (tid < GL_FQ2_NUM_CLS) {
    atomic_store_explicit(&s.cls_g[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&s.cls_u[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&s.cls_d[tid], 0u, memory_order_relaxed);
  }
  const uint e0 = tid, e1 = tid + 256u;
  const uint c0 = (e0 < ne) ? atomic_load_explicit(&s.counts[e0], memory_order_relaxed) : 0u;
  const uint c1 = (e1 < ne) ? atomic_load_explicit(&s.counts[e1], memory_order_relaxed) : 0u;
  const uint c_sum = c0 + c1;
  const uint nb0 = (c0 + bmax - 1u) / bmax;
  const uint nb1 = (c1 + bmax - 1u) / bmax;
  const uint nb_sum = nb0 + nb1;
  const uint pc = simd_prefix_exclusive_sum(c_sum);
  const uint pb = simd_prefix_exclusive_sum(nb_sum);
  if (lane == 31u) { s.sg_cnt[sg] = pc + c_sum; s.sg_bkt[sg] = pb + nb_sum; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 8u) {
    const uint tc = s.sg_cnt[lane], tb = s.sg_bkt[lane];
    s.sg_cnt[lane] = simd_prefix_exclusive_sum(tc);
    const uint pb_sg = simd_prefix_exclusive_sum(tb);
    s.sg_bkt[lane] = pb_sg;
    if (lane == 7u) {
      const uint nb = min(pb_sg + tb, GL_FQ2_MAX_BUCKETS);
      s.nb = nb;
      plan->total_buckets = nb;
      plan->pairs = pairs;
      plan->bmax = bmax;
      plan->pad0 = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint off0 = s.sg_cnt[sg] + pc;
  const uint bo0 = s.sg_bkt[sg] + pb;
  if (e0 < ne) {
    atomic_store_explicit(&s.cursors[e0], off0, memory_order_relaxed);
    uint rem = c0, cur = off0, bi = bo0;
    while (rem > 0u && bi < GL_FQ2_MAX_BUCKETS) {
      const uint take = min(rem, bmax);
      plan->buckets[bi] = {e0, cur, take, 0u};
      s.b_exp[bi] = e0;
      ++bi; cur += take; rem -= take;
    }
  }
  if (e1 < ne) {
    const uint off1 = off0 + c0;
    atomic_store_explicit(&s.cursors[e1], off1, memory_order_relaxed);
    uint rem = c1, cur = off1, bi = bo0 + nb0;
    while (rem > 0u && bi < GL_FQ2_MAX_BUCKETS) {
      const uint take = min(rem, bmax);
      plan->buckets[bi] = {e1, cur, take, 0u};
      s.b_exp[bi] = e1;
      ++bi; cur += take; rem -= take;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint nb = s.nb;
  for (uint bi = tid; bi < nb; bi += 256u) {
    const uint e = s.b_exp[bi];
    const uint cg = gl_fq2_moe_cls(desc_g[e].code);
    const uint cu = gl_fq2_moe_cls(desc_u[e].code);
    const uint cd = gl_fq2_moe_cls(desc_d[e].code);
    const uint pg = atomic_fetch_add_explicit(&s.cls_g[cg], 1u, memory_order_relaxed);
    if (pg < GL_FQ2_MAX_BUCKETS) plan->bidx_g[cg][pg] = bi;
    const uint pu = atomic_fetch_add_explicit(&s.cls_u[cu], 1u, memory_order_relaxed);
    if (pu < GL_FQ2_MAX_BUCKETS) plan->bidx_u[cu][pu] = bi;
    const uint pd = atomic_fetch_add_explicit(&s.cls_d[cd], 1u, memory_order_relaxed);
    if (pd < GL_FQ2_MAX_BUCKETS) plan->bidx_d[cd][pd] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < GL_FQ2_NUM_CLS) {
    const uint gx_gu = (bmax >= 32u) ? (a.moe_inter >> 6) : (a.moe_inter >> 5);
    const uint gx_dn = (bmax >= 32u) ? (a.hidden >> 6) : (a.hidden >> 5);
    plan->ind_g[tid][0] = gx_gu;
    plan->ind_g[tid][1] = atomic_load_explicit(&s.cls_g[tid], memory_order_relaxed);
    plan->ind_g[tid][2] = 1u;
    plan->ind_g[tid][3] = 0u;
    plan->ind_u[tid][0] = gx_gu;
    plan->ind_u[tid][1] = atomic_load_explicit(&s.cls_u[tid], memory_order_relaxed);
    plan->ind_u[tid][2] = 1u;
    plan->ind_u[tid][3] = 0u;
    plan->ind_d[tid][0] = gx_dn;
    plan->ind_d[tid][1] = atomic_load_explicit(&s.cls_d[tid], memory_order_relaxed);
    plan->ind_d[tid][2] = 1u;
    plan->ind_d[tid][3] = 0u;
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void gl_fq2_nax_bucket_plan(
    const device uint* picks [[buffer(0)]],
    const device GlFq2Expert* desc_g [[buffer(1)]],
    const device GlFq2Expert* desc_u [[buffer(2)]],
    const device GlFq2Expert* desc_d [[buffer(3)]],
    device GlFq2NaxPlan* plan [[buffer(4)]],
    device uint* bucket_pairs [[buffer(5)]],
    device uint* pair_to_slot [[buffer(6)]],
    constant GlFq2NaxMoeArgs& a [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup GlFq2PlanTg s;
  const uint ne = min(a.num_experts, 512u);
  const uint pairs = a.rows * a.top_k;
  for (uint e = tid; e < ne; e += 256u) atomic_store_explicit(&s.counts[e], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = tid; p < pairs; p += 256u) {
    const uint e = picks[p];
    if (e < ne) atomic_fetch_add_explicit(&s.counts[e], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  gl_fq2_build_plan_from_counts(s, desc_g, desc_u, desc_d, plan, a, tid, sg, lane);
  for (uint p = tid; p < pairs; p += 256u) {
    const uint e = picks[p];
    if (e < ne) {
      const uint slot = atomic_fetch_add_explicit(&s.cursors[e], 1u, memory_order_relaxed);
      bucket_pairs[slot] = p;
      pair_to_slot[p] = slot;
    }
  }
}

template <uint SK_MODE>
inline void gl_fq2_nax_route_bucket_impl(
    const device float* logits_in,
    const device float* bias,
    device uint* picks,
    device float* wts,
    const device GlFq2Expert* desc_g,
    const device GlFq2Expert* desc_u,
    const device GlFq2Expert* desc_d,
    device GlFq2NaxPlan* plan,
    device uint* bucket_pairs,
    device uint* pair_to_slot,
    constant GlFq2NaxMoeArgs& a,
    uint k_splits,
    uint tid,
    uint sg,
    uint lane,
    threadgroup GlFq2PlanTg& s,
    threadgroup uint* tg_picks) {
  const uint ne = min(a.num_experts, 512u);
  const uint pairs = a.rows * a.top_k;
  for (uint e = tid; e < ne; e += 256u) atomic_store_explicit(&s.counts[e], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (a.rows <= 16u && a.top_k > 0u && a.top_k <= 16u && ne >= a.top_k && (SK_MODE == 0u || k_splits > 0u)) {
    const ulong ks_stride = ulong(a.rows) * a.num_experts;
    for (uint row = sg; row < a.rows; row += 8u) {
      const ulong r_off = ulong(row) * a.num_experts;
      if (ne == 256u) {
        float sig0, sig1, sig2, sig3, sig4, sig5, sig6, sig7;
        float rk0, rk1, rk2, rk3, rk4, rk5, rk6, rk7;
        auto load_one = [&](uint j) -> float {
          const uint e = lane + (j << 5);
          if (SK_MODE == 2u) {
            const float4 v = *reinterpret_cast<const device float4*>(logits_in + (r_off + e) * 4u);
            return (v.x + v.y) + (v.z + v.w);
          } else if (SK_MODE == 1u) {
            const device float* p = logits_in + r_off + e;
            float lv = 0.0f;
            uint ks = 0u;
            for (; ks + 3u < k_splits; ks += 4u) {
              lv = (((lv + p[ulong(ks) * ks_stride]) + p[ulong(ks + 1u) * ks_stride]) +
                    p[ulong(ks + 2u) * ks_stride]) + p[ulong(ks + 3u) * ks_stride];
            }
            for (; ks < k_splits; ++ks) lv += p[ulong(ks) * ks_stride];
            return lv;
          } else {
            return logits_in[r_off + e];
          }
        };
        auto prep = [&](uint j, thread float& sg_out, thread float& rk_out) {
          const uint e = lane + (j << 5);
          const float sv = gl_sigmoid(load_one(j));
          const float rv = sv + bias[e];
          sg_out = sv;
          rk_out = isnan(rv) ? -INFINITY : rv;
        };
        prep(0u, sig0, rk0); prep(1u, sig1, rk1); prep(2u, sig2, rk2); prep(3u, sig3, rk3);
        prep(4u, sig4, rk4); prep(5u, sig5, rk5); prep(6u, sig6, rk6); prep(7u, sig7, rk7);

        const uint base = row * a.top_k;
        float wsum = 0.0f;
        for (uint k = 0u; k < a.top_k; ++k) {
          float bv = rk0, bs = sig0; uint be = lane;
          auto cmp = [&](float v, float sv, uint e) {
            if (v > bv || (v == bv && e < be)) { bv = v; bs = sv; be = e; }
          };
          cmp(rk1, sig1, lane + 32u); cmp(rk2, sig2, lane + 64u); cmp(rk3, sig3, lane + 96u);
          cmp(rk4, sig4, lane + 128u); cmp(rk5, sig5, lane + 160u); cmp(rk6, sig6, lane + 192u); cmp(rk7, sig7, lane + 224u);
          _Pragma("clang loop unroll(full)") for (ushort off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(bv, off);
            const uint oe = simd_shuffle_xor(be, off);
            const float os = simd_shuffle_xor(bs, off);
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; bs = os; }
          }
          if ((be & 31u) == lane) {
            const uint bj = be >> 5;
            if (bj == 0u) rk0 = -INFINITY; else if (bj == 1u) rk1 = -INFINITY;
            else if (bj == 2u) rk2 = -INFINITY; else if (bj == 3u) rk3 = -INFINITY;
            else if (bj == 4u) rk4 = -INFINITY; else if (bj == 5u) rk5 = -INFINITY;
            else if (bj == 6u) rk6 = -INFINITY; else rk7 = -INFINITY;
          }
          if (lane == 0u) {
            picks[base + k] = be;
            wts[base + k] = bs;
            tg_picks[base + k] = be;
            wsum += bs;
            atomic_fetch_add_explicit(&s.counts[be], 1u, memory_order_relaxed);
          }
        }
        if (lane == 0u) {
          const float inv = a.routed_scale / (wsum + 1e-20f);
          for (uint k = 0u; k < a.top_k; ++k) wts[base + k] *= inv;
        }
      } else {
        const uint slots_e = (ne + 31u) >> 5;
        float s_sig[16], s_rk[16];
        ushort alive = 0u;
        for (uint j = 0u; j < slots_e; ++j) {
          const uint idx = lane + j * 32u;
          if (idx < ne) {
            float lv = 0.0f;
            if (SK_MODE == 2u) {
              const float4 v = *reinterpret_cast<const device float4*>(logits_in + (r_off + idx) * 4u);
              lv = (v.x + v.y) + (v.z + v.w);
            } else if (SK_MODE == 1u) {
              const device float* p = logits_in + r_off + idx;
              for (uint ks = 0u; ks < k_splits; ++ks) lv += p[ulong(ks) * ks_stride];
            } else {
              lv = logits_in[r_off + idx];
            }
            const float sig = gl_sigmoid(lv);
            const float rk = sig + bias[idx];
            s_sig[j] = sig;
            s_rk[j] = isnan(rk) ? -INFINITY : rk;
            alive |= ushort(1u << j);
          } else {
            s_sig[j] = 0.0f;
            s_rk[j] = -INFINITY;
          }
        }
        const uint base = row * a.top_k;
        float wsum = 0.0f;
        for (uint k = 0u; k < a.top_k; ++k) {
          float best_v = -INFINITY;
          uint best_e = 0xFFFFFFFFu;
          float best_s = 0.0f;
          for (uint j = 0u; j < slots_e; ++j) {
            if ((alive & ushort(1u << j)) == 0u) continue;
            const uint e = lane + j * 32u;
            const float v = s_rk[j];
            if (best_e == 0xFFFFFFFFu || v > best_v || (v == best_v && e < best_e)) {
              best_v = v; best_e = e; best_s = s_sig[j];
            }
          }
          _Pragma("clang loop unroll(full)") for (ushort off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(best_v, off);
            const uint oe = simd_shuffle_xor(best_e, off);
            const float os = simd_shuffle_xor(best_s, off);
            if (oe != 0xFFFFFFFFu && (best_e == 0xFFFFFFFFu || ov > best_v || (ov == best_v && oe < best_e))) {
              best_v = ov; best_e = oe; best_s = os;
            }
          }
          if (best_e < ne && (best_e & 31u) == lane) alive &= ushort(~(1u << (best_e >> 5)));
          if (lane == 0u) {
            picks[base + k] = best_e;
            wts[base + k] = best_s;
            tg_picks[base + k] = best_e;
            wsum += best_s;
            if (best_e < ne) atomic_fetch_add_explicit(&s.counts[best_e], 1u, memory_order_relaxed);
          }
        }
        if (lane == 0u) {
          const float inv = a.routed_scale / (wsum + 1e-20f);
          for (uint k = 0u; k < a.top_k; ++k) wts[base + k] *= inv;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  gl_fq2_build_plan_from_counts(s, desc_g, desc_u, desc_d, plan, a, tid, sg, lane);
  for (uint p = tid; p < pairs; p += 256u) {
    const uint e = tg_picks[p];
    if (e < ne) {
      const uint slot = atomic_fetch_add_explicit(&s.cursors[e], 1u, memory_order_relaxed);
      bucket_pairs[slot] = p;
      pair_to_slot[p] = slot;
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void gl_fq2_nax_route_bucket(
    const device float* logits [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device uint* picks [[buffer(2)]],
    device float* wts [[buffer(3)]],
    const device GlFq2Expert* desc_g [[buffer(4)]],
    const device GlFq2Expert* desc_u [[buffer(5)]],
    const device GlFq2Expert* desc_d [[buffer(6)]],
    device GlFq2NaxPlan* plan [[buffer(7)]],
    device uint* bucket_pairs [[buffer(8)]],
    device uint* pair_to_slot [[buffer(9)]],
    constant GlFq2NaxMoeArgs& a [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup GlFq2PlanTg s;
  threadgroup uint tg_picks[256];
  gl_fq2_nax_route_bucket_impl<0u>(logits, bias, picks, wts, desc_g, desc_u, desc_d, plan, bucket_pairs, pair_to_slot, a, 1u, tid, sg, lane, s, tg_picks);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void gl_fq2_nax_route_bucket_sk(
    const device float* logits_sk [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device uint* picks [[buffer(2)]],
    device float* wts [[buffer(3)]],
    const device GlFq2Expert* desc_g [[buffer(4)]],
    const device GlFq2Expert* desc_u [[buffer(5)]],
    const device GlFq2Expert* desc_d [[buffer(6)]],
    device GlFq2NaxPlan* plan [[buffer(7)]],
    device uint* bucket_pairs [[buffer(8)]],
    device uint* pair_to_slot [[buffer(9)]],
    constant GlFq2NaxMoeArgs& a [[buffer(10)]],
    constant uint& k_splits [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup GlFq2PlanTg s;
  threadgroup uint tg_picks[256];
  gl_fq2_nax_route_bucket_impl<1u>(logits_sk, bias, picks, wts, desc_g, desc_u, desc_d, plan, bucket_pairs, pair_to_slot, a, k_splits, tid, sg, lane, s, tg_picks);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void gl_fq2_nax_route_bucket_sk4(
    const device float* logits_sk4 [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device uint* picks [[buffer(2)]],
    device float* wts [[buffer(3)]],
    const device GlFq2Expert* desc_g [[buffer(4)]],
    const device GlFq2Expert* desc_u [[buffer(5)]],
    const device GlFq2Expert* desc_d [[buffer(6)]],
    device GlFq2NaxPlan* plan [[buffer(7)]],
    device uint* bucket_pairs [[buffer(8)]],
    device uint* pair_to_slot [[buffer(9)]],
    constant GlFq2NaxMoeArgs& a [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup GlFq2PlanTg s;
  threadgroup uint tg_picks[256];
  gl_fq2_nax_route_bucket_impl<2u>(logits_sk4, bias, picks, wts, desc_g, desc_u, desc_d, plan, bucket_pairs, pair_to_slot, a, 4u, tid, sg, lane, s, tg_picks);
}

// 8. Fused MoE gate+up rot_out + unclamped BF16 SwiGLU + shared down_sign_in rot_in -> act_rot FP16 (32 thr/TG).
[[kernel, max_total_threads_per_threadgroup(32)]] void gl_fq2_nax_swiglu_rot(
    const device float* sums_g [[buffer(0)]],
    const device float* sums_u [[buffer(1)]],
    const device uint* picks [[buffer(2)]],
    const device uint* bucket_pairs [[buffer(3)]],
    const device GlFq2Expert* desc_g [[buffer(4)]],
    const device GlFq2Expert* desc_u [[buffer(5)]],
    const device uint* down_sign_in [[buffer(6)]],
    device half* act_rot [[buffer(7)]],
    constant GlFq2NaxMoeArgs& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint slot = tg.y, pairs = a.rows * a.top_k, base = tg.x * 128u;
  if (slot >= pairs || base >= a.moe_inter) return;
  const uint pair = bucket_pairs[slot];
  const uint expert = picks[pair];
  if (expert >= a.num_experts) return;
  const device GlFq2Expert* gd = desc_g + expert;
  const device GlFq2Expert* ud = desc_u + expert;
  const ulong row_base = ulong(slot) * a.moe_inter + base + lane;
  const float inv_r = gl_fq2_inv_sqrt128();
  float vg[4], vu[4];
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    vg[j] = gl_fq2_scale(sums_g[row_base + 32u * j], gd->code, gd->unit, gd->s_row[col]);
    vu[j] = gl_fq2_scale(sums_u[row_base + 32u * j], ud->code, ud->unit, ud->s_row[col]);
  }
  if (gd->rot_out == 128u) {
    gl_fq2_fwht128(vg, lane);
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      vg[j] = gl_fq2_neg(vg[j] * inv_r, gl_fq2_sign(gd->sign_out, base + lane + 32u * j));
    }
  }
  if (ud->rot_out == 128u) {
    gl_fq2_fwht128(vu, lane);
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      vu[j] = gl_fq2_neg(vu[j] * inv_r, gl_fq2_sign(ud->sign_out, base + lane + 32u * j));
    }
  }
  float va[4];
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    const float g = float(bfloat(vg[j]));
    const float u = float(bfloat(vu[j]));
    const float act = float(bfloat(gl_silu(g) * u));
    va[j] = gl_fq2_neg(act, gl_fq2_sign(down_sign_in, col));
  }
  gl_fq2_fwht128(va, lane);
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    act_rot[row_base + 32u * j] = gl_fq2_to_half(va[j] * inv_r);
  }
}

// 9. Fused MoE down rot_out + weighted sum (in router top-k order) + shared add -> BF16 out_h (32 thr/TG).
[[kernel, max_total_threads_per_threadgroup(32)]] void gl_fq2_nax_combine(
    const device float* sums_d [[buffer(0)]],
    const device uint* picks [[buffer(1)]],
    const device float* wts [[buffer(2)]],
    const device uint* pair_to_slot [[buffer(3)]],
    const device GlFq2Expert* desc_d [[buffer(4)]],
    const device bfloat* shared [[buffer(5)]],
    device bfloat* out_h [[buffer(6)]],
    constant GlFq2NaxMoeArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.y, base = tg.x * 128u;
  if (r >= a.rows || base >= a.hidden) return;
  const float inv_r = gl_fq2_inv_sqrt128();
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint k = 0u; k < a.top_k; ++k) {
    const uint pair = r * a.top_k + k;
    const uint expert = picks[pair];
    if (expert >= a.num_experts) continue;
    const uint slot = pair_to_slot[pair];
    const float w = wts[pair];
    const device GlFq2Expert* dd = desc_d + expert;
    const ulong sbase = ulong(slot) * a.hidden + base + lane;
    float v[4];
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      v[j] = gl_fq2_scale(sums_d[sbase + 32u * j], dd->code, dd->unit, dd->s_row[base + lane + 32u * j]);
    }
    if (dd->rot_out == 128u) {
      gl_fq2_fwht128(v, lane);
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        v[j] = gl_fq2_neg(v[j] * inv_r, gl_fq2_sign(dd->sign_out, base + lane + 32u * j));
      }
    }
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      acc[j] = fma(w, float(bfloat(v[j])), acc[j]);
    }
  }
  const ulong obase = ulong(r) * a.hidden + base + lane;
  if (a.has_shared != 0u) {
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      acc[j] += float(shared[obase + 32u * j]);
    }
  }
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    out_h[obase + 32u * j] = bfloat(acc[j]);
  }
}

struct GlFq2CombShArgs {
  uint sh_code, sh_rot_out, sh_ks, qa_rot_in;
  float sh_unit, eps;
  uint pad0, pad1;
};

// 9b. Fused MoE down rot_out + weighted sum + shared down rot_out -> BF16 out_h (zero mlp_shared round-trip!).
[[kernel, max_total_threads_per_threadgroup(32)]] void gl_fq2_nax_combine_sh(
    const device float* sums_d [[buffer(0)]],
    const device uint* picks [[buffer(1)]],
    const device float* wts [[buffer(2)]],
    const device uint* pair_to_slot [[buffer(3)]],
    const device GlFq2Expert* desc_d [[buffer(4)]],
    const device float* sh_sums [[buffer(5)]],
    const device float* sh_s_row [[buffer(6)]],
    const device uint* sh_sign_out [[buffer(7)]],
    device bfloat* out_h [[buffer(8)]],
    constant GlFq2NaxMoeArgs& a [[buffer(9)]],
    constant GlFq2CombShArgs& f [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.y, base = tg.x * 128u;
  if (r >= a.rows || base >= a.hidden) return;
  const float inv_r = gl_fq2_inv_sqrt128();
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint k = 0u; k < a.top_k; ++k) {
    const uint pair = r * a.top_k + k;
    const uint expert = picks[pair];
    if (expert >= a.num_experts) continue;
    const uint slot = pair_to_slot[pair];
    const float w = wts[pair];
    const device GlFq2Expert* dd = desc_d + expert;
    const ulong sbase = ulong(slot) * a.hidden + base + lane;
    float v[4];
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      v[j] = gl_fq2_scale(sums_d[sbase + 32u * j], dd->code, dd->unit, dd->s_row[base + lane + 32u * j]);
    }
    if (dd->rot_out == 128u) {
      gl_fq2_fwht128(v, lane);
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        v[j] = gl_fq2_neg(v[j] * inv_r, gl_fq2_sign(dd->sign_out, base + lane + 32u * j));
      }
    }
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      acc[j] = fma(w, float(bfloat(v[j])), acc[j]);
    }
  }
  const ulong obase = ulong(r) * a.hidden + base + lane;
  if (a.has_shared != 0u) {
    const ulong ks_stride = ulong(a.rows) * a.hidden;
    const uint sh_ks = max(f.sh_ks, 1u);
    float sv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint ks = 0u; ks < sh_ks; ++ks) {
      const ulong sb = ulong(ks) * ks_stride + obase;
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) sv[j] += sh_sums[sb + 32u * j];
    }
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      sv[j] = gl_fq2_scale(sv[j], f.sh_code, f.sh_unit, sh_s_row[base + lane + 32u * j]);
    }
    if (f.sh_rot_out == 128u) {
      gl_fq2_fwht128(sv, lane);
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        sv[j] = gl_fq2_neg(sv[j] * inv_r, gl_fq2_sign(sh_sign_out, base + lane + 32u * j));
      }
    }
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) acc[j] += float(bfloat(sv[j]));
  }
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    out_h[obase + 32u * j] = bfloat(acc[j]);
  }
}

// 9c. Fused FITQ 2.0 MoE combine_sh + residual add + next-layer in_norm + next-layer q_a rot_in (512 thr/row, H<=8192).
[[kernel, max_total_threads_per_threadgroup(512)]] void gl_fq2_nax_combine_sh_add_rms_rot(
    const device float* sums_d [[buffer(0)]],
    const device uint* picks [[buffer(1)]],
    const device float* wts [[buffer(2)]],
    const device uint* pair_to_slot [[buffer(3)]],
    const device GlFq2Expert* desc_d [[buffer(4)]],
    const device float* sh_sums [[buffer(5)]],
    const device float* sh_s_row [[buffer(6)]],
    const device uint* sh_sign_out [[buffer(7)]],
    device bfloat* residual [[buffer(8)]],
    const device bfloat* norm_w [[buffer(9)]],
    const device uint* qa_sign_in [[buffer(10)]],
    device bfloat* x_norm [[buffer(11)]],
    device half* qa_rot [[buffer(12)]],
    constant GlFq2NaxMoeArgs& a [[buffer(13)]],
    constant GlFq2CombShArgs& f [[buffer(14)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const uint nblk = a.hidden >> 7;
  const uint tk = min(a.top_k, 16u);
  uint ex[16], sl[16];
  float rw[16];
  const uint p0 = row * a.top_k;
  for (uint k = 0u; k < tk; ++k) {
    ex[k] = picks[p0 + k];
    sl[k] = pair_to_slot[p0 + k];
    rw[k] = wts[p0 + k];
  }

  threadgroup float part[16];
  const float inv_r = gl_fq2_inv_sqrt128();
  const ulong rbase = ulong(row) * a.hidden;
  const ulong sh_ks_stride = ulong(a.rows) * a.hidden;
  const uint sh_ks = max(f.sh_ks, 1u);
  device bfloat* res = residual + rbase;
  device bfloat* xdst = x_norm + rbase;
  device half* qdst = qa_rot + rbase;
  float rval[4][4];
  float ss = 0.0f;

  _Pragma("clang loop unroll(full)") for (uint bi = 0u; bi < 4u; ++bi) {
    const uint blk = sg + bi * 16u;
    if (blk >= nblk) break;
    const uint base = blk * 128u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < tk; ++k) {
      const uint e = ex[k];
      if (e >= a.num_experts) continue;
      const device GlFq2Expert* dd = desc_d + e;
      const ulong sbase = ulong(sl[k]) * a.hidden + base + lane;
      float v[4];
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        v[j] = gl_fq2_scale(sums_d[sbase + 32u * j], dd->code, dd->unit, dd->s_row[base + lane + 32u * j]);
      }
      if (dd->rot_out == 128u) {
        gl_fq2_fwht128(v, lane);
        _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
          v[j] = gl_fq2_neg(v[j] * inv_r, gl_fq2_sign(dd->sign_out, base + lane + 32u * j));
        }
      }
      const float w = rw[k];
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        acc[j] = fma(w, float(bfloat(v[j])), acc[j]);
      }
    }
    if (a.has_shared != 0u) {
      float sv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (uint ks = 0u; ks < sh_ks; ++ks) {
        const ulong sb = ulong(ks) * sh_ks_stride + rbase + base + lane;
        _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) sv[j] += sh_sums[sb + 32u * j];
      }
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        sv[j] = gl_fq2_scale(sv[j], f.sh_code, f.sh_unit, sh_s_row[base + lane + 32u * j]);
      }
      if (f.sh_rot_out == 128u) {
        gl_fq2_fwht128(sv, lane);
        _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
          sv[j] = gl_fq2_neg(sv[j] * inv_r, gl_fq2_sign(sh_sign_out, base + lane + 32u * j));
        }
      }
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) acc[j] += float(bfloat(sv[j]));
    }
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      const float sum_v = float(bfloat(float(bfloat(acc[j])) + float(res[col])));
      res[col] = bfloat(sum_v);
      rval[bi][j] = sum_v;
      ss = fma(sum_v, sum_v, ss);
    }
  }

  ss = gl_simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7])) +
                    ((part[8] + part[9]) + (part[10] + part[11])) + ((part[12] + part[13]) + (part[14] + part[15]));
  const float rstd = precise::rsqrt(tot / float(a.hidden) + f.eps);

  _Pragma("clang loop unroll(full)") for (uint bi = 0u; bi < 4u; ++bi) {
    const uint blk = sg + bi * 16u;
    if (blk >= nblk) break;
    const uint base = blk * 128u;
    float v[4];
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      const float xn = float(bfloat(rval[bi][j] * rstd * float(norm_w[col])));
      xdst[col] = bfloat(xn);
      v[j] = (f.qa_rot_in == 128u) ? gl_fq2_neg(xn, gl_fq2_sign(qa_sign_in, col)) : xn;
    }
    if (f.qa_rot_in == 128u) {
      gl_fq2_fwht128(v, lane);
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        qdst[base + lane + 32u * j] = gl_fq2_to_half(v[j] * inv_r);
      }
    } else {
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        qdst[base + lane + 32u * j] = gl_fq2_to_half(v[j]);
      }
    }
  }
}

// 9d. Full-GPU Pass 1 (grid (H/128, rows), tg 32): FITQ 2.0 combine_sh + residual add -> res + part_ss[row, blk].
[[kernel, max_total_threads_per_threadgroup(32)]] void gl_fq2_nax_combine_sh_add_ss(
    const device float* sums_d [[buffer(0)]],
    const device uint* picks [[buffer(1)]],
    const device float* wts [[buffer(2)]],
    const device uint* pair_to_slot [[buffer(3)]],
    const device GlFq2Expert* desc_d [[buffer(4)]],
    const device float* sh_sums [[buffer(5)]],
    const device float* sh_s_row [[buffer(6)]],
    const device uint* sh_sign_out [[buffer(7)]],
    device bfloat* residual [[buffer(8)]],
    device float* part_ss [[buffer(9)]],
    constant GlFq2NaxMoeArgs& a [[buffer(10)]],
    constant GlFq2CombShArgs& f [[buffer(11)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.y, blk = tg.x, nblk = a.hidden >> 7, base = blk * 128u;
  if (row >= a.rows || blk >= nblk) return;
  const uint tk = min(a.top_k, 16u);
  uint ex[16], sl[16];
  float rw[16];
  const uint p0 = row * a.top_k;
  for (uint k = 0u; k < tk; ++k) {
    ex[k] = picks[p0 + k];
    sl[k] = pair_to_slot[p0 + k];
    rw[k] = wts[p0 + k];
  }
  const float inv_r = gl_fq2_inv_sqrt128();
  const ulong rbase = ulong(row) * a.hidden;
  const ulong sh_ks_stride = ulong(a.rows) * a.hidden;
  const uint sh_ks = max(f.sh_ks, 1u);
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint k = 0u; k < tk; ++k) {
    const uint e = ex[k];
    if (e >= a.num_experts) continue;
    const device GlFq2Expert* dd = desc_d + e;
    const ulong sbase = ulong(sl[k]) * a.hidden + base + lane;
    float v[4];
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      v[j] = gl_fq2_scale(sums_d[sbase + 32u * j], dd->code, dd->unit, dd->s_row[base + lane + 32u * j]);
    }
    if (dd->rot_out == 128u) {
      gl_fq2_fwht128(v, lane);
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        v[j] = gl_fq2_neg(v[j] * inv_r, gl_fq2_sign(dd->sign_out, base + lane + 32u * j));
      }
    }
    const float w = rw[k];
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      acc[j] = fma(w, float(bfloat(v[j])), acc[j]);
    }
  }
  if (a.has_shared != 0u) {
    float sv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint ks = 0u; ks < sh_ks; ++ks) {
      const ulong sb = ulong(ks) * sh_ks_stride + rbase + base + lane;
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) sv[j] += sh_sums[sb + 32u * j];
    }
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      sv[j] = gl_fq2_scale(sv[j], f.sh_code, f.sh_unit, sh_s_row[base + lane + 32u * j]);
    }
    if (f.sh_rot_out == 128u) {
      gl_fq2_fwht128(sv, lane);
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        sv[j] = gl_fq2_neg(sv[j] * inv_r, gl_fq2_sign(sh_sign_out, base + lane + 32u * j));
      }
    }
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) acc[j] += float(bfloat(sv[j]));
  }
  device bfloat* res = residual + rbase;
  float ss = 0.0f;
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    const float sum_v = float(bfloat(float(bfloat(acc[j])) + float(res[col])));
    res[col] = bfloat(sum_v);
    ss = fma(sum_v, sum_v, ss);
  }
  ss = gl_fq2_simd_sum(ss);
  if (lane == 0u) part_ss[row * nblk + blk] = ss;
}

// 10. Metal 3.2 scalar fallback for dense Split-K (K-contiguous N=32 strips, grid (N/32, k_splits, rows), tg 256).
inline float gl_fq2_dot16_h(half4 q0, half4 q1, half4 q2, half4 q3, const device half* xp, float acc) {
  const device half4* x4 = reinterpret_cast<const device half4*>(xp);
  const float4 s = fma(float4(q3), float4(x4[3]),
                       fma(float4(q2), float4(x4[2]), fma(float4(q1), float4(x4[1]), float4(q0) * float4(x4[0]))));
  return acc + ((s.x + s.y) + (s.z + s.w));
}

[[kernel, max_total_threads_per_threadgroup(256)]] void gl_fq2_m3_dense_sk(
    const device half* X [[buffer(0)]],
    const device uint* w_k [[buffer(1)]],
    device float* partials [[buffer(2)]],
    constant GlFq2DenseArgs& a [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[8][32];
  const uint n32 = tg.x, ks = tg.y, r = tg.z;
  if ((n32 << 5) >= a.n || ks >= a.k_splits || r >= a.rows || a.code > 15u) return;
  const uint k_tiles = a.k >> 4;
  const uint ks_t0 = (k_tiles * ks) / a.k_splits;
  const uint ks_t1 = (k_tiles * (ks + 1u)) / a.k_splits;
  const uint step_words = 2u * gl_fq2_words[a.code];
  const ulong n32_stride = ulong(k_tiles) * step_words;
  const device uint* base = w_k + ulong(n32) * n32_stride;
  const device half* xr = X + ulong(r) * a.k;
  const half hc = half(gl_fq2_centre[a.code]);
  float acc = 0.0f;
  for (uint kt = ks_t0 + uint(sg); kt < ks_t1; kt += 8u) {
    const uint4 q = gl_fq2_load_strip32_any(base + ulong(kt) * step_words, a.code, lane);
    const half4 q0 = half4(as_type<uchar4>(q.x)) - hc;
    const half4 q1 = half4(as_type<uchar4>(q.y)) - hc;
    const half4 q2 = half4(as_type<uchar4>(q.z)) - hc;
    const half4 q3 = half4(as_type<uchar4>(q.w)) - hc;
    acc = gl_fq2_dot16_h(q0, q1, q2, q3, xr + ulong(kt) * 16u, acc);
  }
  red[sg][lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float sum = ((red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane])) +
                      ((red[4][lane] + red[5][lane]) + (red[6][lane] + red[7][lane]));
    partials[(ulong(ks) * a.rows + r) * a.n + (n32 << 5) + lane] = sum;
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

inline short2 gl_fq2_frag_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

inline void gl_fq2_stage_row16(threadgroup half* dst, uint4 q, half hc) {
  *reinterpret_cast<threadgroup half4*>(dst + 0u) = half4(as_type<uchar4>(q.x)) - hc;
  *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(as_type<uchar4>(q.y)) - hc;
  *reinterpret_cast<threadgroup half4*>(dst + 8u) = half4(as_type<uchar4>(q.z)) - hc;
  *reinterpret_cast<threadgroup half4*>(dst + 12u) = half4(as_type<uchar4>(q.w)) - hc;
}

template <uint SPEC_CODE>
inline uint4 gl_fq2_load_strip32_spec(const device uint* p, uint code, uint lane) {
  const uint rn = lane & 15u, hb = lane & 16u;
  if constexpr (SPEC_CODE == 6u) {
    return gl_fq2_decode_c6_words(p[lane], rn, hb);
  } else if constexpr (SPEC_CODE == 8u) {
    const device uint* tile = p + ((lane >= 16u) ? 24u : 0u);
    return gl_fq2_decode_c8_words(tile[rn], (rn < 8u) ? tile[16u + rn] : 0u, rn, hb);
  } else if constexpr (SPEC_CODE == 10u) {
    const device uint* tile = p + ((lane >= 16u) ? 32u : 0u);
    return gl_fq2_decode_c10_words(tile[rn], tile[16u + rn], rn, hb);
  } else if constexpr (SPEC_CODE == 14u) {
    const device uint* tile = p + ((lane >= 16u) ? 48u : 0u);
    const uint2 f = *reinterpret_cast<const device uint2*>(tile + 16u + 2u * rn);
    return gl_fq2_decode_c14_words(tile[rn], f.x, f.y, rn, hb);
  } else {
    return gl_fq2_load_strip32_any(p, code, lane);
  }
}

// Direct-to-register Metal 4 NAX right-fragment decoder (ZERO sm_w half staging, ZERO right.load!).
// For matmul2d(16, 32, 16, false, true, false), lane's right[0..15] maps 1-to-1 to 4 FITQ 2.0 4-weight steps:
//   right[0..3]=tile0[hy, hx..hx+3], right[4..7]=tile0[hy+8], right[8..11]=tile1[hy], right[12..15]=tile1[hy+8].
template <uint SPEC_CODE, typename R>
inline void gl_fq2_decode_right_tg(
    const threadgroup uint* st,
    uint hy,
    uint s,
    uint rsh,
    uint k0,
    uint k1,
    half hc,
    thread R& right) {
  constexpr uint W = (SPEC_CODE == 6u) ? 16u : ((SPEC_CODE == 8u) ? 24u : ((SPEC_CODE == 10u) ? 32u : 48u));
  const uint hy_p = (hy + 15u) & 15u;
  const uint hy8 = hy + 8u;
  const uint hy8_p = hy + 7u;
  const half2 hc2 = half2(half(512.0h) + hc);
  auto dec4 = [&](const threadgroup uint* tile, uint r_p, uint r_c) -> half4 {
    const uint x = uint(as_type<ulong>(uint2(tile[r_c], tile[r_p])) >> rsh);
    uint c;
    if constexpr (SPEC_CODE == 6u) {
      c = gl_fq2_nib(x * k0) + ((x * k1) & 0x0F0F0F0Fu);
    } else if constexpr (SPEC_CODE == 8u) {
      const uint f_sh = ((r_c & 1u) << 2) + s;
      const uint fv = ((tile[16u + (r_c >> 1)] >> f_sh) & 0x01010101u) << 3;
      c = gl_fq2_nib(x * k0) + fv;
    } else if constexpr (SPEC_CODE == 10u) {
      const uint fv = ((tile[16u + r_c] >> (2u * s)) & 0x03030303u) << 2;
      c = gl_fq2_nib(x * k0) + ((x * k1) & 0x0F0F0F0Fu) + fv;
    } else {
      const uint f_w = tile[16u + 2u * r_c + (s >> 1)];
      const uint fv = ((f_w >> ((s & 1u) << 2)) & 0x0F0F0F0Fu) << 2;
      c = 3u * (gl_fq2_nib(x * k0) + gl_fq2_nib(x * k1)) + fv;
    }
    const half2 ev = as_type<half2>(((c << 1) & 0x01FE01FEu) | 0x60006000u) - hc2;
    const half2 od = as_type<half2>(((c >> 7) & 0x01FE01FEu) | 0x60006000u) - hc2;
    return half4(ev.x, od.x, ev.y, od.y);
  };
  const half4 v0 = dec4(st, hy_p, hy);
  const half4 v1 = dec4(st, hy8_p, hy8);
  const half4 v2 = dec4(st + W, hy_p, hy);
  const half4 v3 = dec4(st + W, hy8_p, hy8);
  right[0] = v0[0]; right[1] = v0[1]; right[2] = v0[2]; right[3] = v0[3];
  right[4] = v1[0]; right[5] = v1[1]; right[6] = v1[2]; right[7] = v1[3];
  right[8] = v2[0]; right[9] = v2[1]; right[10] = v2[2]; right[11] = v2[3];
  right[12] = v3[0]; right[13] = v3[1]; right[14] = v3[2]; right[15] = v3[3];
}

// 11. Metal 4 NAX 16x32x16 in-TG Split-K dense kernel (0-ULP row-invariant across rows=1..16).
//     Direct-to-register right[0..15] with coalesced 128-bit uint4 multi-step prefetch for fq2/fq3/fq4/fq6.
template <uint SPEC_CODE, uint SK, uint MAX_M>
inline void gl_fq2_nax_dense_sk_impl(
    const device half* X,
    const device uint* w_k,
    device float* partials,
    constant GlFq2DenseArgs& a,
    uint3 tg,
    ushort sg,
    ushort lane,
    threadgroup uint* smem_all,
    threadgroup float* part) {
  const uint w0 = 32u * tg.x, ks = tg.y, r0 = tg.z * MAX_M;
  if (w0 >= a.n || ks >= a.k_splits || r0 >= a.rows || a.code > 15u) return;
  const uint K = a.k, k_tiles = K >> 4;
  const uint ks_t0 = (k_tiles * ks) / a.k_splits;
  const uint ks_t1 = (k_tiles * (ks + 1u)) / a.k_splits;
  const uint ks_n = ks_t1 - ks_t0;
  const uint kt0 = ks_t0 + (ks_n * uint(sg)) / SK;
  const uint kt1 = ks_t0 + (ks_n * (uint(sg) + 1u)) / SK;
  const uint steps = kt1 - kt0;
  const uint nr = min(MAX_M, a.rows - r0);

  const uint step_words = (SPEC_CODE == 6u) ? 32u
                        : ((SPEC_CODE == 8u) ? 48u
                        : ((SPEC_CODE == 10u) ? 64u
                        : ((SPEC_CODE == 14u) ? 96u : (2u * gl_fq2_words[a.code]))));
  const half hc = (SPEC_CODE == 6u) ? half(22.5h)
                : ((SPEC_CODE == 8u) ? half(19.0h)
                : ((SPEC_CODE == 10u) ? half(28.5h)
                : ((SPEC_CODE == 14u) ? half(120.0h) : half(gl_fq2_centre[a.code]))));

  const short2 home = gl_fq2_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint s = hx >> 2, rsh = (3u - s) << 3;
  const uint k0 = gl_fq2_k0[s], k1 = gl_fq2_k1[s];
  const bool live0 = hy < nr;
  const bool live1 = (MAX_M > 8u) && ((hy + 8u) < nr);
  const device half* x0 = X + ulong(r0 + (live0 ? hy : 0u)) * K + hx + 16u * kt0;
  const device half* x1 = X + ulong(r0 + (live1 ? (hy + 8u) : 0u)) * K + hx + 16u * kt0;
  const device uint* wp = w_k + (ulong(tg.x) * k_tiles + kt0) * step_words;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  _Pragma("clang loop unroll(full)") for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
  if constexpr (MAX_M <= 8u) { left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0); }

  if constexpr (SPEC_CODE == 6u) {
    // 4 K-steps per 128-bit uint4 burst, ping-ponged -> ONLY 1 barrier per 4 K-steps (0.25 barriers/step)!
    threadgroup uint* st_base = smem_all + uint(sg) * 256u;
    const uint quads = steps & ~3u;
    if (quads > 0u) {
      const device uint4* rp = reinterpret_cast<const device uint4*>(wp);
      uint4 reg0 = rp[lane];
      rp += 32u;
      for (uint step = 0u; step < quads; step += 4u) {
        threadgroup uint* st = st_base + (((step >> 2) & 1u) << 7);
        reinterpret_cast<threadgroup uint4*>(st)[lane] = reg0;
        if (step + 4u < quads) { reg0 = rp[lane]; rp += 32u; }
        const half4 lx0 = live0 ? *(const device half4*)(x0 + 0u) : half4(half(0.0));
        const half4 lx1 = live0 ? *(const device half4*)(x0 + 16u) : half4(half(0.0));
        const half4 lx2 = live0 ? *(const device half4*)(x0 + 32u) : half4(half(0.0));
        const half4 lx3 = live0 ? *(const device half4*)(x0 + 48u) : half4(half(0.0));
        x0 += 64u;
        half4 rx0 = half4(half(0.0)), rx1 = half4(half(0.0)), rx2 = half4(half(0.0)), rx3 = half4(half(0.0));
        if constexpr (MAX_M > 8u) if (live1) {
          rx0 = *(const device half4*)(x1 + 0u);
          rx1 = *(const device half4*)(x1 + 16u);
          rx2 = *(const device half4*)(x1 + 32u);
          rx3 = *(const device half4*)(x1 + 48u);
          x1 += 64u;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        gl_fq2_decode_right_tg<6u>(st + 0u, hy, s, rsh, k0, k1, hc, right);
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        if constexpr (MAX_M > 8u) { left[4] = rx0[0]; left[5] = rx0[1]; left[6] = rx0[2]; left[7] = rx0[3]; }
        op.run(left, right, acc);
        gl_fq2_decode_right_tg<6u>(st + 32u, hy, s, rsh, k0, k1, hc, right);
        left[0] = lx1[0]; left[1] = lx1[1]; left[2] = lx1[2]; left[3] = lx1[3];
        if constexpr (MAX_M > 8u) { left[4] = rx1[0]; left[5] = rx1[1]; left[6] = rx1[2]; left[7] = rx1[3]; }
        op.run(left, right, acc);
        gl_fq2_decode_right_tg<6u>(st + 64u, hy, s, rsh, k0, k1, hc, right);
        left[0] = lx2[0]; left[1] = lx2[1]; left[2] = lx2[2]; left[3] = lx2[3];
        if constexpr (MAX_M > 8u) { left[4] = rx2[0]; left[5] = rx2[1]; left[6] = rx2[2]; left[7] = rx2[3]; }
        op.run(left, right, acc);
        gl_fq2_decode_right_tg<6u>(st + 96u, hy, s, rsh, k0, k1, hc, right);
        left[0] = lx3[0]; left[1] = lx3[1]; left[2] = lx3[2]; left[3] = lx3[3];
        if constexpr (MAX_M > 8u) { left[4] = rx3[0]; left[5] = rx3[1]; left[6] = rx3[2]; left[7] = rx3[3]; }
        op.run(left, right, acc);
      }
      wp += ulong(quads) * 32u;
    }
    if (quads < steps) simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = quads; step < steps; ++step) {
      threadgroup uint* st = st_base + ((step & 1u) << 7);
      const device uint4* rp = reinterpret_cast<const device uint4*>(wp);
      if (lane < 8u) reinterpret_cast<threadgroup uint4*>(st)[lane] = rp[lane];
      wp += 32u;
      const half4 lx = live0 ? *(const device half4*)x0 : half4(half(0.0));
      x0 += 16u;
      half4 rx = half4(half(0.0));
      if constexpr (MAX_M > 8u) if (live1) { rx = *(const device half4*)x1; x1 += 16u; }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      gl_fq2_decode_right_tg<6u>(st, hy, s, rsh, k0, k1, hc, right);
      left[0] = lx[0]; left[1] = lx[1]; left[2] = lx[2]; left[3] = lx[3];
      if constexpr (MAX_M > 8u) { left[4] = rx[0]; left[5] = rx[1]; left[6] = rx[2]; left[7] = rx[3]; }
      op.run(left, right, acc);
    }
  } else if constexpr (SPEC_CODE == 8u || SPEC_CODE == 10u) {
    // 2 K-steps per uint4 burst, ping-ponged -> ONLY 1 barrier per 2 K-steps (0.5 barriers/step)!
    constexpr uint SW = (SPEC_CODE == 8u) ? 48u : 64u;
    constexpr uint U4P = (2u * SW) >> 2; // 24 for fq3, 32 for fq4
    constexpr uint U4S = SW >> 2;        // 12 for fq3, 16 for fq4
    threadgroup uint* st_base = smem_all + uint(sg) * 256u;
    const uint pairs = steps & ~1u;
    if (pairs > 0u) {
      const device uint4* rp = reinterpret_cast<const device uint4*>(wp);
      uint4 reg0 = (U4P >= 32u || lane < U4P) ? rp[lane] : uint4(0u);
      rp += U4P;
      for (uint step = 0u; step < pairs; step += 2u) {
        threadgroup uint* st = st_base + (((step >> 1) & 1u) << 7);
        if (U4P >= 32u || lane < U4P) reinterpret_cast<threadgroup uint4*>(st)[lane] = reg0;
        if (step + 2u < pairs) {
          if (U4P >= 32u || lane < U4P) reg0 = rp[lane];
          rp += U4P;
        }
        const half4 lx0 = live0 ? *(const device half4*)(x0 + 0u) : half4(half(0.0));
        const half4 lx1 = live0 ? *(const device half4*)(x0 + 16u) : half4(half(0.0));
        x0 += 32u;
        half4 rx0 = half4(half(0.0)), rx1 = half4(half(0.0));
        if constexpr (MAX_M > 8u) if (live1) {
          rx0 = *(const device half4*)(x1 + 0u);
          rx1 = *(const device half4*)(x1 + 16u);
          x1 += 32u;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        gl_fq2_decode_right_tg<SPEC_CODE>(st, hy, s, rsh, k0, k1, hc, right);
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        if constexpr (MAX_M > 8u) { left[4] = rx0[0]; left[5] = rx0[1]; left[6] = rx0[2]; left[7] = rx0[3]; }
        op.run(left, right, acc);
        gl_fq2_decode_right_tg<SPEC_CODE>(st + SW, hy, s, rsh, k0, k1, hc, right);
        left[0] = lx1[0]; left[1] = lx1[1]; left[2] = lx1[2]; left[3] = lx1[3];
        if constexpr (MAX_M > 8u) { left[4] = rx1[0]; left[5] = rx1[1]; left[6] = rx1[2]; left[7] = rx1[3]; }
        op.run(left, right, acc);
      }
      wp += ulong(pairs) * SW;
    }
    if ((steps & 1u) != 0u) {
      threadgroup uint* st = st_base + (((pairs >> 1) & 1u) << 7);
      const device uint4* rp = reinterpret_cast<const device uint4*>(wp);
      if (lane < U4S) reinterpret_cast<threadgroup uint4*>(st)[lane] = rp[lane];
      const half4 lx = live0 ? *(const device half4*)x0 : half4(half(0.0));
      half4 rx = half4(half(0.0));
      if constexpr (MAX_M > 8u) if (live1) rx = *(const device half4*)x1;
      simdgroup_barrier(mem_flags::mem_threadgroup);
      gl_fq2_decode_right_tg<SPEC_CODE>(st, hy, s, rsh, k0, k1, hc, right);
      left[0] = lx[0]; left[1] = lx[1]; left[2] = lx[2]; left[3] = lx[3];
      if constexpr (MAX_M > 8u) { left[4] = rx[0]; left[5] = rx[1]; left[6] = rx[2]; left[7] = rx[3]; }
      op.run(left, right, acc);
    }
  } else if constexpr (SPEC_CODE == 14u) {
    // 1 K-step per 24x uint4 burst, ping-ponged -> 1 barrier per K-step, ZERO WAR barrier!
    threadgroup uint* st_base = smem_all + uint(sg) * 256u;
    const device uint4* rp = reinterpret_cast<const device uint4*>(wp);
    uint4 reg0 = (steps > 0u && lane < 24u) ? rp[lane] : uint4(0u);
    rp += 24u;
    for (uint step = 0u; step < steps; ++step) {
      threadgroup uint* st = st_base + ((step & 1u) << 7);
      if (lane < 24u) reinterpret_cast<threadgroup uint4*>(st)[lane] = reg0;
      if (step + 1u < steps) { if (lane < 24u) reg0 = rp[lane]; rp += 24u; }
      const half4 lx = live0 ? *(const device half4*)x0 : half4(half(0.0));
      x0 += 16u;
      half4 rx = half4(half(0.0));
      if constexpr (MAX_M > 8u) if (live1) { rx = *(const device half4*)x1; x1 += 16u; }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      gl_fq2_decode_right_tg<14u>(st, hy, s, rsh, k0, k1, hc, right);
      left[0] = lx[0]; left[1] = lx[1]; left[2] = lx[2]; left[3] = lx[3];
      if constexpr (MAX_M > 8u) { left[4] = rx[0]; left[5] = rx[1]; left[6] = rx[2]; left[7] = rx[3]; }
      op.run(left, right, acc);
    }
  } else {
    threadgroup half* sm_w = reinterpret_cast<threadgroup half*>(smem_all) + uint(sg) * 512u;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tw(sm_w, dextents<int32_t, 2>(16, 32));
    for (uint kt = kt0; kt < kt1; ++kt) {
      const half4 lx = live0 ? *(const device half4*)x0 : half4(half(0.0));
      x0 += 16u;
      half4 rx = half4(half(0.0));
      if constexpr (MAX_M > 8u) if (live1) { rx = *(const device half4*)x1; x1 += 16u; }
      gl_fq2_stage_row16(sm_w + uint(lane) * 16u, gl_fq2_load_strip32_spec<SPEC_CODE>(wp, a.code, lane), hc);
      wp += step_words;
      simdgroup_barrier(mem_flags::mem_threadgroup);
      right.load(tw);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      left[0] = lx[0]; left[1] = lx[1]; left[2] = lx[2]; left[3] = lx[3];
      if constexpr (MAX_M > 8u) { left[4] = rx[0]; left[5] = rx[1]; left[6] = rx[2]; left[7] = rx[3]; }
      op.run(left, right, acc);
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (live0) {
    const uint pb = (uint(sg) * 8u + hy) * 32u + hx;
    _Pragma("clang loop unroll(full)") for (short e = 0; e < 4; ++e) {
      part[pb + uint(e)] = acc[e];
      part[pb + 16u + uint(e)] = acc[8 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const ulong ks_off = ulong(ks) * ulong(a.rows) * ulong(a.n);
  const uint nr0 = min(nr, 8u);
  for (uint r = uint(sg); r < nr0; r += SK) {
    float v = part[r * 32u + lane];
    _Pragma("clang loop unroll(full)") for (uint o = 1u; o < SK; ++o) v += part[(o * 8u + r) * 32u + lane];
    partials[ks_off + ulong(r0 + r) * a.n + w0 + lane] = v;
  }
  if constexpr (MAX_M > 8u) if (nr > 8u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live1) {
      const uint pb = (uint(sg) * 8u + hy) * 32u + hx;
      _Pragma("clang loop unroll(full)") for (short e = 0; e < 4; ++e) {
        part[pb + uint(e)] = acc[4 + e];
        part[pb + 16u + uint(e)] = acc[12 + e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nr1 = nr - 8u;
    for (uint r = uint(sg); r < nr1; r += SK) {
      float v = part[r * 32u + lane];
      _Pragma("clang loop unroll(full)") for (uint o = 1u; o < SK; ++o) v += part[(o * 8u + r) * 32u + lane];
      partials[ks_off + ulong(r0 + 8u + r) * a.n + w0 + lane] = v;
    }
  }
}

#define GL_FQ2_NAX_DENSE_SK(NAME, SPEC_CODE, SK, MAX_M) \
[[kernel, max_total_threads_per_threadgroup((SK) * 32)]] void NAME( \
    const device half* X [[buffer(0)]], const device uint* w_k [[buffer(1)]], \
    device float* partials [[buffer(2)]], constant GlFq2DenseArgs& a [[buffer(3)]], \
    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
  alignas(16) threadgroup union { \
    uint smem[(SK) * 256u]; \
    float part[(SK) * 256u]; \
  } u; \
  gl_fq2_nax_dense_sk_impl<SPEC_CODE, SK, MAX_M>(X, w_k, partials, a, tg, sg, lane, u.smem, u.part); \
}

GL_FQ2_NAX_DENSE_SK(gl_fq2_nax_dense_sk8_m8_fq2, 6u, 8u, 8u)
GL_FQ2_NAX_DENSE_SK(gl_fq2_nax_dense_sk8_m8_fq3, 8u, 8u, 8u)
GL_FQ2_NAX_DENSE_SK(gl_fq2_nax_dense_sk8_m8_fq4, 10u, 8u, 8u)
GL_FQ2_NAX_DENSE_SK(gl_fq2_nax_dense_sk8_m8_fq6, 14u, 8u, 8u)
GL_FQ2_NAX_DENSE_SK(gl_fq2_nax_dense_sk8_m8_any, 99u, 8u, 8u)
GL_FQ2_NAX_DENSE_SK(gl_fq2_nax_dense_sk4_m8_fq2, 6u, 4u, 8u)
GL_FQ2_NAX_DENSE_SK(gl_fq2_nax_dense_sk4_m8_fq3, 8u, 4u, 8u)
GL_FQ2_NAX_DENSE_SK(gl_fq2_nax_dense_sk4_m8_fq4, 10u, 4u, 8u)
GL_FQ2_NAX_DENSE_SK(gl_fq2_nax_dense_sk4_m8_fq6, 14u, 4u, 8u)
GL_FQ2_NAX_DENSE_SK(gl_fq2_nax_dense_sk2_m8_fq3, 8u, 2u, 8u)
GL_FQ2_NAX_DENSE_SK(gl_fq2_nax_dense_sk8_m16_fq2, 6u, 8u, 16u)
GL_FQ2_NAX_DENSE_SK(gl_fq2_nax_dense_sk8_m16_fq3, 8u, 8u, 16u)
GL_FQ2_NAX_DENSE_SK(gl_fq2_nax_dense_sk8_m16_fq4, 10u, 8u, 16u)
GL_FQ2_NAX_DENSE_SK(gl_fq2_nax_dense_sk8_m16_fq6, 14u, 8u, 16u)
GL_FQ2_NAX_DENSE_SK(gl_fq2_nax_dense_sk8_m16_any, 99u, 8u, 16u)
GL_FQ2_NAX_DENSE_SK(gl_fq2_nax_dense_sk4_m16_fq3, 8u, 4u, 16u)
GL_FQ2_NAX_DENSE_SK(gl_fq2_nax_dense_sk4_m16_fq6, 14u, 4u, 16u)
GL_FQ2_NAX_DENSE_SK(gl_fq2_nax_dense_sk2_m16_fq3, 8u, 2u, 16u)

// 12. Metal 4 NAX 64x64x32 double-buffered dense prefill (K-contiguous N=32 strips, grid (N/64, ceil(rows/64), 1), tg 128).
template <uint SPEC_CODE>
inline void gl_fq2_nax_dense_m64_impl(
    const device half* X,
    const device uint* w_k,
    device float* partials,
    constant GlFq2DenseArgs& a,
    uint2 tg,
    uint tid,
    threadgroup half (&sm_x)[2][64 * 32],
    threadgroup half (&sm_w)[2][64 * 32]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 64u, r0 = tg.y * 64u;
  if (n0 >= a.n || r0 >= a.rows || a.code > 15u || (a.k & 31u) != 0u) return;
  const uint nm = min(64u, a.rows - r0);
  const uint k_tiles = a.k >> 4;
  const uint groups = a.k >> 5;
  const uint step_words = (SPEC_CODE == 6u) ? 32u
                        : ((SPEC_CODE == 8u) ? 48u
                        : ((SPEC_CODE == 10u) ? 64u
                        : ((SPEC_CODE == 14u) ? 96u : (2u * gl_fq2_words[a.code]))));
  const half hc = (SPEC_CODE == 6u) ? half(22.5h)
                : ((SPEC_CODE == 8u) ? half(19.0h)
                : ((SPEC_CODE == 10u) ? half(28.5h)
                : ((SPEC_CODE == 14u) ? half(120.0h) : half(gl_fq2_centre[a.code]))));

  // 4 simdgroups = 128 threads: sg 0,1 decode n32_0 (kt0, kt1), sg 2,3 decode n32_1 (kt0, kt1).
  const uint sg = tid >> 5, lane = tid & 31u;
  const uint n_half = sg >> 1;   // 0 -> rows 0..31, 1 -> rows 32..63
  const uint k_half = sg & 1u;   // 0 -> cols 0..15, 1 -> cols 16..31
  const uint n32_idx = (n0 >> 5) + n_half;
  const ulong n32_stride = ulong(k_tiles) * step_words;
  const device uint* w_base = w_k + ulong(n32_idx) * n32_stride;
  const uint w_row = (n_half << 5) + lane;

  // X load: 128 threads load 64x32 = 2048 halfs (16 halfs = 2x uint4 per thread: 2 rows of 16? Or 1 row of 16 x 2).
  // Thread tid loads row xr = tid >> 1 (0..63), half-col xc = (tid & 1) * 16 (16 halfs = 2x uint4 = 32 bytes).
  const uint xr = tid >> 1, xc = (tid & 1u) << 4;
  const bool xlive = xr < nm;
  const device half* x_ptr = xlive ? (X + ulong(r0 + xr) * a.k + xc) : nullptr;
  if (!xlive) {
    *reinterpret_cast<threadgroup uint4*>(sm_x[0] + xr * 32u + xc) = uint4(0u);
    *reinterpret_cast<threadgroup uint4*>(sm_x[0] + xr * 32u + xc + 8u) = uint4(0u);
    *reinterpret_cast<threadgroup uint4*>(sm_x[1] + xr * 32u + xc) = uint4(0u);
    *reinterpret_cast<threadgroup uint4*>(sm_x[1] + xr * 32u + xc + 8u) = uint4(0u);
  }

  constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tx0(sm_x[0], dextents<int32_t, 2>(32, 64));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tx1(sm_x[1], dextents<int32_t, 2>(32, 64));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tw0(sm_w[0], dextents<int32_t, 2>(32, 64));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tw1(sm_w[1], dextents<int32_t, 2>(32, 64));
  auto acc = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tw0), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

  auto stage = [&](uint slot, uint grp) {
    if (xlive) {
      const device half* xp = x_ptr + ulong(grp) * 32u;
      *reinterpret_cast<threadgroup uint4*>(sm_x[slot] + xr * 32u + xc) = *reinterpret_cast<const device uint4*>(xp);
      *reinterpret_cast<threadgroup uint4*>(sm_x[slot] + xr * 32u + xc + 8u) = *reinterpret_cast<const device uint4*>(xp + 8u);
    }
    const uint4 q = gl_fq2_load_strip32_spec<SPEC_CODE>(w_base + ulong(2u * grp + k_half) * step_words, a.code, lane);
    gl_fq2_stage_row16(sm_w[slot] + w_row * 32u + (k_half << 4), q, hc);
  };

  if (groups > 0u) {
    stage(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint g = 0u; g < groups; ++g) {
    const uint cur = g & 1u, nxt = cur ^ 1u;
    if (g + 1u < groups) stage(nxt, g + 1u);
    if (cur == 0u) op.run(tx0, tw0, acc); else op.run(tx1, tw1, acc);
    if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      auto idx = acc.get_multidimensional_index(i);
      const uint rr = r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr < a.rows && cc < a.n) partials[ulong(rr) * a.n + cc] = acc[i];
    }
  }
}

#define GL_FQ2_NAX_DENSE_M64(NAME, SPEC_CODE) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device half* X [[buffer(0)]], const device uint* w_k [[buffer(1)]], \
    device float* partials [[buffer(2)]], constant GlFq2DenseArgs& a [[buffer(3)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
  alignas(16) threadgroup half sm_x[2][64 * 32]; \
  alignas(16) threadgroup half sm_w[2][64 * 32]; \
  gl_fq2_nax_dense_m64_impl<SPEC_CODE>(X, w_k, partials, a, tg, tid, sm_x, sm_w); \
}

GL_FQ2_NAX_DENSE_M64(gl_fq2_nax_dense_m64_fq2, 6u)
GL_FQ2_NAX_DENSE_M64(gl_fq2_nax_dense_m64_fq3, 8u)
GL_FQ2_NAX_DENSE_M64(gl_fq2_nax_dense_m64_fq4, 10u)
GL_FQ2_NAX_DENSE_M64(gl_fq2_nax_dense_m64_fq6, 14u)
GL_FQ2_NAX_DENSE_M64(gl_fq2_nax_dense_m64_any, 99u)

// 13. Metal 4 NAX 16x32x16 in-TG Split-K MoE (IS_GU=true reads X[bucket_pairs[slot]/top_k] directly -> zero gather!).
//     Direct-to-register right[0..15] + 4-step ping-pong uint4 bursts for fq2 (0.25 barriers/step, 0-ULP m1/m8/m16).
template <uint SPEC_CODE, bool IS_GU, uint SK, uint MAX_M>
inline void gl_fq2_nax_moe_impl(
    const device half* X,
    const device GlFq2Expert* desc,
    const device GlFq2NaxPlan* plan,
    const device uint* bidx,
    const device uint* bucket_pairs,
    device float* sums,
    uint4 kn_tk, // x=k_dim, y=n_dim, z=top_k
    uint2 tg,
    ushort sg,
    ushort lane,
    threadgroup uint* smem_all,
    threadgroup float* part) {
  const uint k_dim = kn_tk.x, n_dim = kn_tk.y, top_k = kn_tk.z;
  const GlFq2NaxBucket b = plan->buckets[bidx[tg.y]];
  const uint b_off = b.offset, count = b.count;
  const device GlFq2Expert* d = desc + b.expert;
  const uint w0 = 32u * tg.x, k_tiles = k_dim >> 4;
  const uint kt0 = (k_tiles * uint(sg)) / SK;
  const uint kt1 = (k_tiles * (uint(sg) + 1u)) / SK;
  const uint steps = kt1 - kt0;

  const uint code = (SPEC_CODE == 6u) ? 6u : d->code;
  const uint step_words = (SPEC_CODE == 6u) ? 32u : (2u * gl_fq2_words[code]);
  const half hc = (SPEC_CODE == 6u) ? half(22.5h) : half(gl_fq2_centre[code]);

  const short2 home = gl_fq2_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint s = hx >> 2, rsh = (3u - s) << 3;
  const uint k0 = gl_fq2_k0[s], k1 = gl_fq2_k1[s];
  const bool live0 = (MAX_M == 1u) ? (hy == 0u) : (hy < count);
  const bool live1 = (MAX_M > 8u) && ((hy + 8u) < count);
  const uint s0_idx = b_off + (live0 ? hy : 0u);
  const uint s1_idx = b_off + (live1 ? (hy + 8u) : 0u);
  const uint xr0 = IS_GU ? (bucket_pairs[s0_idx] / top_k) : s0_idx;
  const uint xr1 = IS_GU ? (bucket_pairs[s1_idx] / top_k) : s1_idx;
  const device half* x0 = X + ulong(xr0) * k_dim + hx + 16u * kt0;
  const device half* x1 = X + ulong(xr1) * k_dim + hx + 16u * kt0;
  const device uint* wp = d->w_k + ulong(tg.x) * d->n32_stride + ulong(kt0) * step_words;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  _Pragma("clang loop unroll(full)") for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
  if constexpr (MAX_M <= 8u) { left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0); }

  if constexpr (SPEC_CODE == 6u) {
    threadgroup uint* st_base = smem_all + uint(sg) * 256u;
    const uint quads = steps & ~3u;
    if (quads > 0u) {
      const device uint4* rp = reinterpret_cast<const device uint4*>(wp);
      uint4 reg0 = rp[lane];
      rp += 32u;
      for (uint step = 0u; step < quads; step += 4u) {
        threadgroup uint* st = st_base + (((step >> 2) & 1u) << 7);
        reinterpret_cast<threadgroup uint4*>(st)[lane] = reg0;
        if (step + 4u < quads) { reg0 = rp[lane]; rp += 32u; }
        const half4 lx0 = live0 ? *(const device half4*)(x0 + 0u) : half4(half(0.0));
        const half4 lx1 = live0 ? *(const device half4*)(x0 + 16u) : half4(half(0.0));
        const half4 lx2 = live0 ? *(const device half4*)(x0 + 32u) : half4(half(0.0));
        const half4 lx3 = live0 ? *(const device half4*)(x0 + 48u) : half4(half(0.0));
        x0 += 64u;
        half4 rx0 = half4(half(0.0)), rx1 = half4(half(0.0)), rx2 = half4(half(0.0)), rx3 = half4(half(0.0));
        if constexpr (MAX_M > 8u) if (live1) {
          rx0 = *(const device half4*)(x1 + 0u);
          rx1 = *(const device half4*)(x1 + 16u);
          rx2 = *(const device half4*)(x1 + 32u);
          rx3 = *(const device half4*)(x1 + 48u);
          x1 += 64u;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        gl_fq2_decode_right_tg<6u>(st + 0u, hy, s, rsh, k0, k1, hc, right);
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        if constexpr (MAX_M > 8u) { left[4] = rx0[0]; left[5] = rx0[1]; left[6] = rx0[2]; left[7] = rx0[3]; }
        op.run(left, right, acc);
        gl_fq2_decode_right_tg<6u>(st + 32u, hy, s, rsh, k0, k1, hc, right);
        left[0] = lx1[0]; left[1] = lx1[1]; left[2] = lx1[2]; left[3] = lx1[3];
        if constexpr (MAX_M > 8u) { left[4] = rx1[0]; left[5] = rx1[1]; left[6] = rx1[2]; left[7] = rx1[3]; }
        op.run(left, right, acc);
        gl_fq2_decode_right_tg<6u>(st + 64u, hy, s, rsh, k0, k1, hc, right);
        left[0] = lx2[0]; left[1] = lx2[1]; left[2] = lx2[2]; left[3] = lx2[3];
        if constexpr (MAX_M > 8u) { left[4] = rx2[0]; left[5] = rx2[1]; left[6] = rx2[2]; left[7] = rx2[3]; }
        op.run(left, right, acc);
        gl_fq2_decode_right_tg<6u>(st + 96u, hy, s, rsh, k0, k1, hc, right);
        left[0] = lx3[0]; left[1] = lx3[1]; left[2] = lx3[2]; left[3] = lx3[3];
        if constexpr (MAX_M > 8u) { left[4] = rx3[0]; left[5] = rx3[1]; left[6] = rx3[2]; left[7] = rx3[3]; }
        op.run(left, right, acc);
      }
      wp += ulong(quads) * 32u;
    }
    if (quads < steps) simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = quads; step < steps; ++step) {
      threadgroup uint* st = st_base + ((step & 1u) << 7);
      const device uint4* rp = reinterpret_cast<const device uint4*>(wp);
      if (lane < 8u) reinterpret_cast<threadgroup uint4*>(st)[lane] = rp[lane];
      wp += 32u;
      const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
      x0 += 16u;
      half4 lx2 = half4(half(0.0));
      if constexpr (MAX_M > 8u) if (live1) { lx2 = *(const device half4*)x1; x1 += 16u; }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      gl_fq2_decode_right_tg<6u>(st, hy, s, rsh, k0, k1, hc, right);
      left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
      if constexpr (MAX_M > 8u) { left[4] = lx2[0]; left[5] = lx2[1]; left[6] = lx2[2]; left[7] = lx2[3]; }
      op.run(left, right, acc);
    }
  } else {
    threadgroup half* sm_w = reinterpret_cast<threadgroup half*>(smem_all) + uint(sg) * 512u;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tw(sm_w, dextents<int32_t, 2>(16, 32));
    for (uint kt = kt0; kt < kt1; ++kt) {
      const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
      x0 += 16u;
      half4 lx2 = half4(half(0.0));
      if constexpr (MAX_M > 8u) if (live1) { lx2 = *(const device half4*)x1; x1 += 16u; }
      gl_fq2_stage_row16(sm_w + uint(lane) * 16u, gl_fq2_load_strip32_any(wp, code, lane), hc);
      wp += step_words;
      simdgroup_barrier(mem_flags::mem_threadgroup);
      right.load(tw);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
      if constexpr (MAX_M > 8u) { left[4] = lx2[0]; left[5] = lx2[1]; left[6] = lx2[2]; left[7] = lx2[3]; }
      op.run(left, right, acc);
    }
  }

  constexpr uint PM = (MAX_M == 1u) ? 1u : 8u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (live0) {
    const uint pb = (uint(sg) * PM + ((MAX_M == 1u) ? 0u : hy)) * 32u + hx;
    _Pragma("clang loop unroll(full)") for (short e = 0; e < 4; ++e) {
      part[pb + uint(e)] = acc[e];
      part[pb + 16u + uint(e)] = acc[8 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if constexpr (MAX_M == 1u) {
    if (sg == 0u) {
      float v = part[lane];
      _Pragma("clang loop unroll(full)") for (uint o = 1u; o < SK; ++o) v += part[o * 32u + lane];
      sums[ulong(b_off) * n_dim + w0 + lane] = v;
    }
  } else {
    const uint c_lo = min(count, 8u);
    for (uint r = uint(sg); r < c_lo; r += SK) {
      float v = part[r * 32u + lane];
      _Pragma("clang loop unroll(full)") for (uint o = 1u; o < SK; ++o) v += part[(o * 8u + r) * 32u + lane];
      sums[ulong(b_off + r) * n_dim + w0 + lane] = v;
    }
    if constexpr (MAX_M > 8u) if (count > 8u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (live1) {
        const uint pb = (uint(sg) * 8u + hy) * 32u + hx;
        _Pragma("clang loop unroll(full)") for (short e = 0; e < 4; ++e) {
          part[pb + uint(e)] = acc[4 + e];
          part[pb + 16u + uint(e)] = acc[12 + e];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint c_hi = count - 8u;
      for (uint r = uint(sg); r < c_hi; r += SK) {
        float v = part[r * 32u + lane];
        _Pragma("clang loop unroll(full)") for (uint o = 1u; o < SK; ++o) v += part[(o * 8u + r) * 32u + lane];
        sums[ulong(b_off + 8u + r) * n_dim + w0 + lane] = v;
      }
    }
  }
}

#define GL_FQ2_NAX_MOE(NAME, SPEC_CODE, IS_GU, SK, MAX_M) \
[[kernel, max_total_threads_per_threadgroup((SK) * 32)]] void NAME( \
    const device half* X [[buffer(0)]], const device GlFq2Expert* desc [[buffer(1)]], \
    const device GlFq2NaxPlan* plan [[buffer(2)]], const device uint* bidx [[buffer(3)]], \
    const device uint* bucket_pairs [[buffer(4)]], device float* sums [[buffer(5)]], \
    constant uint4& kn_tk [[buffer(6)]], \
    uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
  alignas(16) threadgroup union { uint smem[(SK) * 256u]; float part[(SK) * ((MAX_M) == 1u ? 1u : 8u) * 32u]; } u; \
  gl_fq2_nax_moe_impl<SPEC_CODE, IS_GU, SK, MAX_M>(X, desc, plan, bidx, bucket_pairs, sums, kn_tk, tg, sg, lane, u.smem, u.part); \
}

GL_FQ2_NAX_MOE(gl_fq2_nax_moe_gu_sk8_m1_fq2, 6u, true, 8u, 1u)
GL_FQ2_NAX_MOE(gl_fq2_nax_moe_gu_sk8_m8_fq2, 6u, true, 8u, 8u)
GL_FQ2_NAX_MOE(gl_fq2_nax_moe_gu_sk8_m16_fq2, 6u, true, 8u, 16u)
GL_FQ2_NAX_MOE(gl_fq2_nax_moe_gu_sk4_m1_fq2, 6u, true, 4u, 1u)
GL_FQ2_NAX_MOE(gl_fq2_nax_moe_gu_sk4_m8_fq2, 6u, true, 4u, 8u)
GL_FQ2_NAX_MOE(gl_fq2_nax_moe_gu_sk4_m16_fq2, 6u, true, 4u, 16u)
GL_FQ2_NAX_MOE(gl_fq2_nax_moe_gu_sk8_m1_any, 99u, true, 8u, 1u)
GL_FQ2_NAX_MOE(gl_fq2_nax_moe_gu_sk8_m8_any, 99u, true, 8u, 8u)
GL_FQ2_NAX_MOE(gl_fq2_nax_moe_gu_sk8_m16_any, 99u, true, 8u, 16u)

GL_FQ2_NAX_MOE(gl_fq2_nax_moe_dn_sk2_m1_fq2, 6u, false, 2u, 1u)
GL_FQ2_NAX_MOE(gl_fq2_nax_moe_dn_sk2_m8_fq2, 6u, false, 2u, 8u)
GL_FQ2_NAX_MOE(gl_fq2_nax_moe_dn_sk2_m16_fq2, 6u, false, 2u, 16u)
GL_FQ2_NAX_MOE(gl_fq2_nax_moe_dn_sk4_m1_fq2, 6u, false, 4u, 1u)
GL_FQ2_NAX_MOE(gl_fq2_nax_moe_dn_sk4_m8_fq2, 6u, false, 4u, 8u)
GL_FQ2_NAX_MOE(gl_fq2_nax_moe_dn_sk4_m16_fq2, 6u, false, 4u, 16u)
GL_FQ2_NAX_MOE(gl_fq2_nax_moe_dn_sk8_m8_fq2, 6u, false, 8u, 8u)
GL_FQ2_NAX_MOE(gl_fq2_nax_moe_dn_sk4_m1_any, 99u, false, 4u, 1u)
GL_FQ2_NAX_MOE(gl_fq2_nax_moe_dn_sk4_m8_any, 99u, false, 4u, 8u)
GL_FQ2_NAX_MOE(gl_fq2_nax_moe_dn_sk4_m16_any, 99u, false, 4u, 16u)

// 14. Grouped Metal 4 NAX p64 MoE prefill (2 SGs = 64 thr/TG -> N=64 cols x M<=64 rows, zero Split-K/TG barriers).
//     Decodes each 32x16 weight strip ONCE directly into NAX right[0..15] across up to 4x16 token rows per bucket.
template <uint SPEC_CODE, bool IS_GU>
inline void gl_fq2_nax_moe_p64_impl(
    const device half* X,
    const device GlFq2Expert* desc,
    const device GlFq2NaxPlan* plan,
    const device uint* bidx,
    const device uint* bucket_pairs,
    device float* sums,
    uint4 kn_tk,
    uint2 tg,
    ushort sg,
    ushort lane,
    threadgroup uint* smem_all) {
  const uint k_dim = kn_tk.x, n_dim = kn_tk.y, top_k = kn_tk.z;
  const uint n32_idx = tg.x * 2u + uint(sg);
  const uint w0 = n32_idx * 32u;
  if (w0 >= n_dim) return;
  const GlFq2NaxBucket b = plan->buckets[bidx[tg.y]];
  const uint b_off = b.offset, count = b.count;
  if (count == 0u) return;
  const device GlFq2Expert* d = desc + b.expert;
  const uint k_tiles = k_dim >> 4;
  const uint code = (SPEC_CODE == 6u) ? 6u : d->code;
  const uint step_words = (SPEC_CODE == 6u) ? 32u : (2u * gl_fq2_words[code]);
  const half hc = (SPEC_CODE == 6u) ? half(22.5h) : half(gl_fq2_centre[code]);

  const short2 home = gl_fq2_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint s = hx >> 2, rsh = (3u - s) << 3;
  const uint k0 = gl_fq2_k0[s], k1 = gl_fq2_k1[s];

  const bool c1 = count > 16u, c2 = count > 32u, c3 = count > 48u;
  bool lv[8];
  const device half* xp[8];
  _Pragma("clang loop unroll(full)") for (uint m = 0u; m < 8u; ++m) {
    const uint rr = m * 8u + hy;
    lv[m] = (rr < count);
    const uint sidx = b_off + (lv[m] ? rr : 0u);
    const uint xr = IS_GU ? (bucket_pairs[sidx] / top_k) : sidx;
    xp[m] = X + ulong(xr) * k_dim + hx;
  }
  const device uint* wp = d->w_k + ulong(n32_idx) * d->n32_stride;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc2 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc3 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  _Pragma("clang loop unroll(full)") for (short e = 0; e < 16; ++e) {
    acc0[e] = 0.0f; acc1[e] = 0.0f; acc2[e] = 0.0f; acc3[e] = 0.0f;
  }

  auto mma_step = [&](uint k_off) {
    {
      const half4 a = lv[0] ? *(const device half4*)(xp[0] + k_off) : half4(half(0.0));
      const half4 b1 = lv[1] ? *(const device half4*)(xp[1] + k_off) : half4(half(0.0));
      left[0] = a[0]; left[1] = a[1]; left[2] = a[2]; left[3] = a[3];
      left[4] = b1[0]; left[5] = b1[1]; left[6] = b1[2]; left[7] = b1[3];
      op.run(left, right, acc0);
    }
    if (c1) {
      const half4 a = lv[2] ? *(const device half4*)(xp[2] + k_off) : half4(half(0.0));
      const half4 b1 = lv[3] ? *(const device half4*)(xp[3] + k_off) : half4(half(0.0));
      left[0] = a[0]; left[1] = a[1]; left[2] = a[2]; left[3] = a[3];
      left[4] = b1[0]; left[5] = b1[1]; left[6] = b1[2]; left[7] = b1[3];
      op.run(left, right, acc1);
    }
    if (c2) {
      const half4 a = lv[4] ? *(const device half4*)(xp[4] + k_off) : half4(half(0.0));
      const half4 b1 = lv[5] ? *(const device half4*)(xp[5] + k_off) : half4(half(0.0));
      left[0] = a[0]; left[1] = a[1]; left[2] = a[2]; left[3] = a[3];
      left[4] = b1[0]; left[5] = b1[1]; left[6] = b1[2]; left[7] = b1[3];
      op.run(left, right, acc2);
    }
    if (c3) {
      const half4 a = lv[6] ? *(const device half4*)(xp[6] + k_off) : half4(half(0.0));
      const half4 b1 = lv[7] ? *(const device half4*)(xp[7] + k_off) : half4(half(0.0));
      left[0] = a[0]; left[1] = a[1]; left[2] = a[2]; left[3] = a[3];
      left[4] = b1[0]; left[5] = b1[1]; left[6] = b1[2]; left[7] = b1[3];
      op.run(left, right, acc3);
    }
  };

  if constexpr (SPEC_CODE == 6u) {
    threadgroup uint* st_base = smem_all + uint(sg) * 256u;
    const uint quads = k_tiles & ~3u;
    if (quads > 0u) {
      const device uint4* rp = reinterpret_cast<const device uint4*>(wp);
      uint4 reg0 = rp[lane];
      rp += 32u;
      for (uint step = 0u; step < quads; step += 4u) {
        threadgroup uint* st = st_base + (((step >> 2) & 1u) << 7);
        reinterpret_cast<threadgroup uint4*>(st)[lane] = reg0;
        if (step + 4u < quads) { reg0 = rp[lane]; rp += 32u; }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        gl_fq2_decode_right_tg<6u>(st + 0u, hy, s, rsh, k0, k1, hc, right);
        mma_step(step * 16u + 0u);
        gl_fq2_decode_right_tg<6u>(st + 32u, hy, s, rsh, k0, k1, hc, right);
        mma_step(step * 16u + 16u);
        gl_fq2_decode_right_tg<6u>(st + 64u, hy, s, rsh, k0, k1, hc, right);
        mma_step(step * 16u + 32u);
        gl_fq2_decode_right_tg<6u>(st + 96u, hy, s, rsh, k0, k1, hc, right);
        mma_step(step * 16u + 48u);
      }
      wp += ulong(quads) * 32u;
    }
    if (quads < k_tiles) simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = quads; step < k_tiles; ++step) {
      threadgroup uint* st = st_base + ((step & 1u) << 7);
      const device uint4* rp = reinterpret_cast<const device uint4*>(wp);
      if (lane < 8u) reinterpret_cast<threadgroup uint4*>(st)[lane] = rp[lane];
      wp += 32u;
      simdgroup_barrier(mem_flags::mem_threadgroup);
      gl_fq2_decode_right_tg<6u>(st, hy, s, rsh, k0, k1, hc, right);
      mma_step(step * 16u);
    }
  } else {
    threadgroup half* sm_w = reinterpret_cast<threadgroup half*>(smem_all) + uint(sg) * 512u;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tw(sm_w, dextents<int32_t, 2>(16, 32));
    for (uint kt = 0u; kt < k_tiles; ++kt) {
      gl_fq2_stage_row16(sm_w + uint(lane) * 16u, gl_fq2_load_strip32_any(wp, code, lane), hc);
      wp += step_words;
      simdgroup_barrier(mem_flags::mem_threadgroup);
      right.load(tw);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      mma_step(kt * 16u);
    }
  }

  using AccT = metal::remove_addrspace_t<decltype(acc0)>;
  auto store_acc = [&](uint r_base, thread AccT& acc) {
    if (r_base + hy < count) {
      device float* dst = sums + ulong(b_off + r_base + hy) * n_dim + w0 + hx;
      *reinterpret_cast<device float4*>(dst) = float4(acc[0], acc[1], acc[2], acc[3]);
      *reinterpret_cast<device float4*>(dst + 16u) = float4(acc[8], acc[9], acc[10], acc[11]);
    }
    if (r_base + hy + 8u < count) {
      device float* dst = sums + ulong(b_off + r_base + hy + 8u) * n_dim + w0 + hx;
      *reinterpret_cast<device float4*>(dst) = float4(acc[4], acc[5], acc[6], acc[7]);
      *reinterpret_cast<device float4*>(dst + 16u) = float4(acc[12], acc[13], acc[14], acc[15]);
    }
  };
  store_acc(0u, acc0);
  if (c1) store_acc(16u, acc1);
  if (c2) store_acc(32u, acc2);
  if (c3) store_acc(48u, acc3);
}

#define GL_FQ2_NAX_MOE_P64(NAME, SPEC_CODE, IS_GU) \
[[kernel, max_total_threads_per_threadgroup(64)]] void NAME( \
    const device half* X [[buffer(0)]], const device GlFq2Expert* desc [[buffer(1)]], \
    const device GlFq2NaxPlan* plan [[buffer(2)]], const device uint* bidx [[buffer(3)]], \
    const device uint* bucket_pairs [[buffer(4)]], device float* sums [[buffer(5)]], \
    constant uint4& kn_tk [[buffer(6)]], \
    uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
  alignas(16) threadgroup uint smem[2u * 256u]; \
  gl_fq2_nax_moe_p64_impl<SPEC_CODE, IS_GU>(X, desc, plan, bidx, bucket_pairs, sums, kn_tk, tg, sg, lane, smem); \
}

GL_FQ2_NAX_MOE_P64(gl_fq2_nax_moe_gu_p64_fq2, 6u, true)
GL_FQ2_NAX_MOE_P64(gl_fq2_nax_moe_gu_p64_any, 99u, true)
GL_FQ2_NAX_MOE_P64(gl_fq2_nax_moe_dn_p64_fq2, 6u, false)
GL_FQ2_NAX_MOE_P64(gl_fq2_nax_moe_dn_p64_any, 99u, false)

// --- Metal 4 NAX INT8 (W*A8) Dense & Grouped MoE Prefill (lossless int8 weights for fq2/fq3/fq4/fq6/plain8) ---

struct GlFq2I8QuantArgs {
  uint rows, k, rot_in, pad0;
};
static_assert(sizeof(GlFq2I8QuantArgs) == 16, "GlFq2I8QuantArgs ABI mismatch");

struct GlFq2I8DecodeArgs {
  uint k, n_start, n_count, code;
};
static_assert(sizeof(GlFq2I8DecodeArgs) == 16, "GlFq2I8DecodeArgs ABI mismatch");

struct GlFq2I8MatmulArgs {
  uint rows, k, n_start, n_count;
  uint n_total, rot_out, out_f32, pad0;
  float w_scale;
  uint pad1, pad2, pad3;
};
static_assert(sizeof(GlFq2I8MatmulArgs) == 48, "GlFq2I8MatmulArgs ABI mismatch");

inline uint gl_fq2_u32_to_i8(uint u, uint code) {
  const uchar4 b = as_type<uchar4>(u);
  if (code == 6u) return as_type<uint>(char4(b << 1) - char4(45));
  if (code == 8u) return as_type<uint>(char4(b) - char4(19));
  if (code == 10u) return as_type<uint>(char4(b << 1) - char4(57));
  if (code == 14u) return as_type<uint>(char4(int4(b) - 120));
  return as_type<uint>(as_type<char4>(b ^ uchar4(0x80u)));
}

// Fused FITQ 2.0 input sign + FWHT-128 + per-row dynamic INT8 quant (tg 256, grid (rows, 1, 1)).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_fq2_i8_rot_quant(
    const device bfloat* X [[buffer(0)]],
    const device uint* signs [[buffer(1)]],
    device int8_t* XQ [[buffer(2)]],
    device float* XS [[buffer(3)]],
    constant GlFq2I8QuantArgs& a [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows || a.k == 0u || (a.k & 127u) != 0u) return;
  const uint nb = a.k >> 7;
  const bool fast = nb <= 64u;
  const device bfloat* xrow = X + ulong(row) * a.k;

  threadgroup float sm_m[8];
  threadgroup int8_t sm_q[8][128];
  float reg[8][4];
  float m = 0.0f;
  uint bi = 0u;
  for (uint b = sg; b < nb; b += 8u, ++bi) {
    const uint base = b * 128u;
    float v[4];
    if (a.rot_in == 128u) {
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        const uint c = base + lane + 32u * j;
        v[j] = gl_fq2_neg(float(xrow[c]), gl_fq2_sign(signs, c));
      }
      gl_fq2_fwht128(v, lane);
    } else {
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        v[j] = float(xrow[base + lane + 32u * j]);
      }
    }
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      if (fast) reg[bi][j] = v[j];
      m = max(m, abs(v[j]));
    }
  }
  m = simd_max(m);
  if (lane == 0u) sm_m[sg] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float rmax = 0.0f;
  _Pragma("clang loop unroll(full)") for (uint s = 0u; s < 8u; ++s) rmax = max(rmax, sm_m[s]);
  const float inv = (rmax > 0.0f && isfinite(rmax)) ? (127.0f / rmax) : 0.0f;
  device int8_t* dst = XQ + ulong(row) * a.k;
  bi = 0u;
  for (uint b = sg; b < nb; b += 8u, ++bi) {
    const uint base = b * 128u;
    float v[4];
    if (fast) {
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) v[j] = reg[bi][j];
    } else if (a.rot_in == 128u) {
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        const uint c = base + lane + 32u * j;
        v[j] = gl_fq2_neg(float(xrow[c]), gl_fq2_sign(signs, c));
      }
      gl_fq2_fwht128(v, lane);
    } else {
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        v[j] = float(xrow[base + lane + 32u * j]);
      }
    }
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      sm_q[sg][lane + 32u * j] = int8_t(clamp(rint(v[j] * inv), -127.0f, 127.0f));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    *reinterpret_cast<device char4*>(dst + base + lane * 4u) =
        *reinterpret_cast<threadgroup char4*>(&sm_q[sg][lane * 4u]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (sg == 0u && lane == 0u) {
    const float hsc = (a.rot_in == 128u) ? gl_fq2_inv_sqrt128() : 1.0f;
    XS[row] = (rmax / 127.0f) * hsc;
  }
}

// Lossless decode of K-contiguous FITQ 2.0 strip [n_start .. n_start + n_count) into W8[n_count, K].
// Grid: (n_count / 32, K / 128, 1), tg: 256 (8 SGs -> 1 SG per kt). Coalesced 128-bit uint4 writes.
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_fq2_i8_decode_w8(
    const device uint* w_k [[buffer(0)]],
    device int8_t* W8 [[buffer(1)]],
    constant GlFq2I8DecodeArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  const uint k_tiles = a.k >> 4;
  const uint kt = tg.y * 8u + uint(sg);
  if (tg.x * 32u >= a.n_count || kt >= k_tiles || a.code > 15u) return;
  const uint n32_src = (a.n_start >> 5) + tg.x;
  const uint step_words = 2u * gl_fq2_words[a.code];
  const device uint* p = w_k + (ulong(n32_src) * k_tiles + kt) * step_words;
  const uint4 q = gl_fq2_load_strip32_any(p, a.code, lane);
  const uint4 out = uint4(
      gl_fq2_u32_to_i8(q.x, a.code), gl_fq2_u32_to_i8(q.y, a.code),
      gl_fq2_u32_to_i8(q.z, a.code), gl_fq2_u32_to_i8(q.w, a.code));
  *reinterpret_cast<device uint4*>(W8 + ulong(tg.x * 32u + uint(lane)) * a.k + kt * 16u) = out;
}

// Metal 4 NAX INT8 dense matmul2d(64, 128, dynamic_length) + fused s_row + FWHT-128 + sign_out -> BF16/FP32.
template <int NSG>
inline void gl_fq2_i8_mm64_impl(
    const device int8_t* XQ, const device float* XS, const device int8_t* W8,
    const device float* s_row, const device uint* sign_out, device uchar* OUT,
    constant GlFq2I8MatmulArgs& a, uint tg_x, ushort sg, ushort lane, threadgroup float* S) {
  using namespace mpp::tensor_ops;
  const uint tm_n = (a.rows + 63u) >> 6, tn_n = a.n_count >> 7;
  if (tg_x >= tm_n * tn_n) return;
  const uint gi = tg_x / (8u * tn_n);
  const uint m_base = gi * 8u;
  const uint grp = min(8u, tm_n - m_base);
  const uint rr = tg_x - gi * (8u * tn_n);
  const uint tm = m_base + (rr % grp), tn = rr / grp;
  const uint m0 = tm * 64u, n_local = tn * 128u, n0 = a.n_start + n_local, K = a.k;
  const uint rows_rem = min(64u, a.rows - m0);

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
      const_cast<device int8_t*>(XQ + ulong(m0) * K), dextents<int32_t, 2>(int(K), int(rows_rem)));
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
      const_cast<device int8_t*>(W8 + ulong(n_local) * K), dextents<int32_t, 2>(int(K), 128));
  constexpr auto desc = matmul2d_descriptor(
      64, 128, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
  op.run(tA, tB, acc);

  const float inv_r = gl_fq2_inv_sqrt128();
  float sr_l[4];
  uint so_l[4];
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
    const uint c = n0 + uint(lane) + 32u * j;
    sr_l[j] = s_row[c] * a.w_scale;
    so_l[j] = (a.rot_out == 128u) ? gl_fq2_sign(sign_out, c) : 0u;
  }

  for (uint rb = 0u; rb < 64u; rb += 32u) {
    if (rb >= rows_rem) break;
    if (rb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      const auto at = acc.get_multidimensional_index(i);
      const uint lr = uint(at[1]);
      if (lr >= rb && lr < rb + 32u) S[(lr - rb) * 128u + uint(at[0])] = float(acc[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint ri = uint(sg); ri < 32u; ri += uint(NSG)) {
      const uint row = m0 + rb + ri;
      if (row >= a.rows) continue;
      const float xs = XS[row];
      float v[4];
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        v[j] = (S[ri * 128u + uint(lane) + 32u * j] * xs) * sr_l[j];
      }
      if (a.rot_out == 128u) {
        gl_fq2_fwht128(v, lane);
        _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
          v[j] = gl_fq2_neg(v[j] * inv_r, so_l[j]);
        }
      }
      const ulong dst_base = ulong(row) * a.n_total + n0 + uint(lane);
      if (a.out_f32 != 0u) {
        device float* dst = reinterpret_cast<device float*>(OUT) + dst_base;
        _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) dst[32u * j] = v[j];
      } else {
        device bfloat* dst = reinterpret_cast<device bfloat*>(OUT) + dst_base;
        _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) dst[32u * j] = bfloat(v[j]);
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void gl_fq2_i8_mm64_4sg(
    const device int8_t* XQ [[buffer(0)]], const device float* XS [[buffer(1)]],
    const device int8_t* W8 [[buffer(2)]], const device float* s_row [[buffer(3)]],
    const device uint* sign_out [[buffer(4)]], device uchar* OUT [[buffer(5)]],
    constant GlFq2I8MatmulArgs& a [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
    ushort ln [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup float S[32u * 128u];
  gl_fq2_i8_mm64_impl<4>(XQ, XS, W8, s_row, sign_out, OUT, a, tg, sg, ln, S);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void gl_fq2_i8_mm64_8sg(
    const device int8_t* XQ [[buffer(0)]], const device float* XS [[buffer(1)]],
    const device int8_t* W8 [[buffer(2)]], const device float* s_row [[buffer(3)]],
    const device uint* sign_out [[buffer(4)]], device uchar* OUT [[buffer(5)]],
    constant GlFq2I8MatmulArgs& a [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
    ushort ln [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup float S[32u * 128u];
  gl_fq2_i8_mm64_impl<8>(XQ, XS, W8, s_row, sign_out, OUT, a, tg, sg, ln, S);
}

// Fused FITQ 2.0 MoE SwiGLU + down FWHT-128 + per-slot dynamic INT8 quant (tg 256, grid (pairs, 1, 1)).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_fq2_nax_swiglu_rot_i8(
    const device float* sums_g [[buffer(0)]],
    const device float* sums_u [[buffer(1)]],
    const device uint* picks [[buffer(2)]],
    const device uint* bucket_pairs [[buffer(3)]],
    const device GlFq2Expert* desc_g [[buffer(4)]],
    const device GlFq2Expert* desc_u [[buffer(5)]],
    const device uint* down_sign_in [[buffer(6)]],
    device int8_t* act_q [[buffer(7)]],
    device float* act_s [[buffer(8)]],
    constant GlFq2NaxMoeArgs& a [[buffer(9)]],
    uint slot [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint pairs = a.rows * a.top_k;
  if (slot >= pairs) return;
  const uint pair = bucket_pairs[slot];
  const uint expert = picks[pair];
  if (expert >= a.num_experts) return;
  const device GlFq2Expert* gd = desc_g + expert;
  const device GlFq2Expert* ud = desc_u + expert;
  const uint nb = a.moe_inter >> 7;
  const bool fast = nb <= 64u;
  const ulong sbase = ulong(slot) * a.moe_inter;
  const float inv_r = gl_fq2_inv_sqrt128();

  threadgroup float sm_m[8];
  threadgroup int8_t sm_q[8][128];
  float reg[8][4];
  float m = 0.0f;
  uint bi = 0u;
  for (uint b = sg; b < nb; b += 8u, ++bi) {
    const uint base = b * 128u;
    float vg[4], vu[4];
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      vg[j] = gl_fq2_scale(sums_g[sbase + col], gd->code, gd->unit, gd->s_row[col]);
      vu[j] = gl_fq2_scale(sums_u[sbase + col], ud->code, ud->unit, ud->s_row[col]);
    }
    if (gd->rot_out == 128u) {
      gl_fq2_fwht128(vg, lane);
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        vg[j] = gl_fq2_neg(vg[j] * inv_r, gl_fq2_sign(gd->sign_out, base + lane + 32u * j));
      }
    }
    if (ud->rot_out == 128u) {
      gl_fq2_fwht128(vu, lane);
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        vu[j] = gl_fq2_neg(vu[j] * inv_r, gl_fq2_sign(ud->sign_out, base + lane + 32u * j));
      }
    }
    float va[4];
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      const float act = float(bfloat(gl_silu(float(bfloat(vg[j]))) * float(bfloat(vu[j]))));
      va[j] = gl_fq2_neg(act, gl_fq2_sign(down_sign_in, col));
    }
    gl_fq2_fwht128(va, lane);
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      if (fast) reg[bi][j] = va[j];
      m = max(m, abs(va[j]));
    }
  }
  m = simd_max(m);
  if (lane == 0u) sm_m[sg] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float rmax = 0.0f;
  _Pragma("clang loop unroll(full)") for (uint s = 0u; s < 8u; ++s) rmax = max(rmax, sm_m[s]);
  const float inv = (rmax > 0.0f && isfinite(rmax)) ? (127.0f / rmax) : 0.0f;
  device int8_t* dst = act_q + sbase;
  bi = 0u;
  for (uint b = sg; b < nb; b += 8u, ++bi) {
    const uint base = b * 128u;
    float va[4];
    if (fast) {
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) va[j] = reg[bi][j];
    } else {
      float vg[4], vu[4];
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        const uint col = base + lane + 32u * j;
        vg[j] = gl_fq2_scale(sums_g[sbase + col], gd->code, gd->unit, gd->s_row[col]);
        vu[j] = gl_fq2_scale(sums_u[sbase + col], ud->code, ud->unit, ud->s_row[col]);
      }
      if (gd->rot_out == 128u) {
        gl_fq2_fwht128(vg, lane);
        _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
          vg[j] = gl_fq2_neg(vg[j] * inv_r, gl_fq2_sign(gd->sign_out, base + lane + 32u * j));
        }
      }
      if (ud->rot_out == 128u) {
        gl_fq2_fwht128(vu, lane);
        _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
          vu[j] = gl_fq2_neg(vu[j] * inv_r, gl_fq2_sign(ud->sign_out, base + lane + 32u * j));
        }
      }
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
        const uint col = base + lane + 32u * j;
        const float act = float(bfloat(gl_silu(float(bfloat(vg[j]))) * float(bfloat(vu[j]))));
        va[j] = gl_fq2_neg(act, gl_fq2_sign(down_sign_in, col));
      }
      gl_fq2_fwht128(va, lane);
    }
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      sm_q[sg][lane + 32u * j] = int8_t(clamp(rint(va[j] * inv), -127.0f, 127.0f));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    *reinterpret_cast<device char4*>(dst + base + lane * 4u) =
        *reinterpret_cast<threadgroup char4*>(&sm_q[sg][lane * 4u]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (sg == 0u && lane == 0u) act_s[slot] = (rmax / 127.0f) * inv_r;
}

// Grouped Metal 4 NAX INT8 (W*A8) FITQ 2.0 fq2 MoE prefill: 8 SGs (256 thr/TG), matmul2d(64,64,64).
// Double-buffered sm_x[2][64*64] + sm_w[2][64*64] (16.5 KB SRAM), lossless fq2 decode (2*v - 45 in [-45..45]);
// outputs exact (v - 22.5) sums via 0.5f * XS. Grid: (N / 64, active_buckets, 1).
template <bool IS_GU>
inline void gl_fq2_nax_moe_p64_i8_fq2_impl(
    const device int8_t* XQ,
    const device float* XS,
    const device GlFq2Expert* desc,
    const device GlFq2NaxPlan* plan,
    const device uint* bidx,
    const device uint* bucket_pairs,
    device float* sums,
    constant uint4& kn_tk,
    uint2 tg,
    uint tid,
    ushort sg,
    ushort lane,
    threadgroup int8_t (*sm_x)[64 * 64],
    threadgroup int8_t (*sm_w)[64 * 64],
    threadgroup float* sm_xs,
    threadgroup uint* sm_row) {
  using namespace mpp::tensor_ops;
  const uint k_dim = kn_tk.x, n_dim = kn_tk.y, top_k = kn_tk.z;
  const uint n0 = tg.x * 64u;
  const uint n_steps = k_dim >> 6;
  if (n0 >= n_dim || n_steps == 0u) return;
  const uint bi = bidx[tg.y];
  const GlFq2NaxBucket bkt = plan->buckets[bi];
  const uint count = bkt.count;
  if (count == 0u) return;
  const uint b_off = bkt.offset;
  const device GlFq2Expert* ex = desc + bkt.expert;

  if (tid < 64u) {
    if (tid < count) {
      if constexpr (IS_GU) {
        const uint r = bucket_pairs[b_off + tid] / top_k;
        sm_row[tid] = r;
        sm_xs[tid] = XS[r] * 0.5f;
      } else {
        sm_row[tid] = b_off + tid;
        sm_xs[tid] = XS[b_off + tid] * 0.5f;
      }
    } else {
      sm_row[tid] = 0u;
      sm_xs[tid] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint s_strip = uint(sg) >> 2;
  const uint s_kt = uint(sg) & 3u;
  const uint n32 = tg.x * 2u + s_strip;
  const device uint* strip_base = ex->w_k + ulong(n32) * ex->n32_stride;
  const uint rn = uint(lane) & 15u, hb = uint(lane) & 16u;
  const uint xr = tid >> 2, xc = (tid & 3u) << 4;

  auto load_x64 = [&](uint buf, uint k0) {
    threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(sm_x[buf] + xr * 64u + xc);
    if (xr < count) {
      *dst = *reinterpret_cast<const device uint4*>(XQ + ulong(sm_row[xr]) * k_dim + k0 + xc);
    } else {
      *dst = uint4(0u);
    }
  };

  auto decode_w64 = [&](uint buf, uint k0) {
    const uint kt = (k0 >> 4) + s_kt;
    const device uint* p = strip_base + ulong(kt) * 32u;
    const uint4 q = gl_fq2_decode_c6_words(p[lane], rn, hb);
    *reinterpret_cast<threadgroup uint4*>(sm_w[buf] + (s_strip * 32u + uint(lane)) * 64u + s_kt * 16u) = uint4(
        as_type<uint>(char4(as_type<uchar4>(q.x) << 1) - char4(45)),
        as_type<uint>(char4(as_type<uchar4>(q.y) << 1) - char4(45)),
        as_type<uint>(char4(as_type<uchar4>(q.z) << 1) - char4(45)),
        as_type<uint>(char4(as_type<uchar4>(q.w) << 1) - char4(45)));
  };

  constexpr auto desc_mm = matmul2d_descriptor(
      64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mm, execution_simdgroups<8>> op;
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tx0(sm_x[0], dextents<int32_t, 2>(64, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tx1(sm_x[1], dextents<int32_t, 2>(64, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tw0(sm_w[0], dextents<int32_t, 2>(64, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tw1(sm_w[1], dextents<int32_t, 2>(64, 64));
  auto acc = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tw0), int32_t>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;

  load_x64(0u, 0u);
  decode_w64(0u, 0u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint st = 0u; st < n_steps; ++st) {
    const uint cur = st & 1u, nxt = cur ^ 1u;
    if (st + 1u < n_steps) {
      load_x64(nxt, (st + 1u) * 64u);
      decode_w64(nxt, (st + 1u) * 64u);
    }
    if (cur == 0u) op.run(tx0, tw0, acc); else op.run(tx1, tw1, acc);
    if (st + 1u < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto at = acc.get_multidimensional_index(i);
      const uint lr = uint(at[1]), lc = uint(at[0]);
      if (lr < count) sums[ulong(b_off + lr) * n_dim + n0 + lc] = float(acc[i]) * sm_xs[lr];
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void gl_fq2_nax_moe_gu_p64_i8_fq2(
    const device int8_t* XQ [[buffer(0)]], const device float* XS [[buffer(1)]],
    const device GlFq2Expert* desc [[buffer(2)]], const device GlFq2NaxPlan* plan [[buffer(3)]],
    const device uint* bidx [[buffer(4)]], const device uint* bucket_pairs [[buffer(5)]],
    device float* sums [[buffer(6)]], constant uint4& kn_tk [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup int8_t sm_x[2][64 * 64];
  alignas(16) threadgroup int8_t sm_w[2][64 * 64];
  alignas(16) threadgroup float sm_xs[64];
  alignas(16) threadgroup uint sm_row[64];
  gl_fq2_nax_moe_p64_i8_fq2_impl<true>(XQ, XS, desc, plan, bidx, bucket_pairs, sums, kn_tk, tg, tid, sg, lane, sm_x, sm_w, sm_xs, sm_row);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void gl_fq2_nax_moe_dn_p64_i8_fq2(
    const device int8_t* XQ [[buffer(0)]], const device float* XS [[buffer(1)]],
    const device GlFq2Expert* desc [[buffer(2)]], const device GlFq2NaxPlan* plan [[buffer(3)]],
    const device uint* bidx [[buffer(4)]], const device uint* bucket_pairs [[buffer(5)]],
    device float* sums [[buffer(6)]], constant uint4& kn_tk [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup int8_t sm_x[2][64 * 64];
  alignas(16) threadgroup int8_t sm_w[2][64 * 64];
  alignas(16) threadgroup float sm_xs[64];
  alignas(16) threadgroup uint sm_row[64];
  gl_fq2_nax_moe_p64_i8_fq2_impl<false>(XQ, XS, desc, plan, bidx, bucket_pairs, sums, kn_tk, tg, tid, sg, lane, sm_x, sm_w, sm_xs, sm_row);
}

// Grouped Metal 4 NAX INT8 (W*A8) FITQ 2.0 fq2 MoE prefill (M<=128, 16.5 KB SRAM ping-pong, 2x decode reuse):
// Reuses each decoded sm_w[2][64*64] tile across up to 128 rows via sm_x[0]=x0, sm_x[1]=x1 in TG SRAM.
// When count<=64, executes the exact 1-barrier double-buffered p64 path with zero extra barriers or x1 loads.
template <bool IS_GU>
inline void gl_fq2_nax_moe_p128_i8_fq2_impl(
    const device int8_t* XQ,
    const device float* XS,
    const device GlFq2Expert* desc,
    const device GlFq2NaxPlan* plan,
    const device uint* bidx,
    const device uint* bucket_pairs,
    device float* sums,
    constant uint4& kn_tk,
    uint2 tg,
    uint tid,
    ushort sg,
    ushort lane,
    threadgroup int8_t (*sm_x)[64 * 64],
    threadgroup int8_t (*sm_w)[64 * 64],
    threadgroup float* sm_xs,
    threadgroup uint* sm_row) {
  using namespace mpp::tensor_ops;

  const uint k_dim = kn_tk.x, n_dim = kn_tk.y, top_k = kn_tk.z;
  const uint n0 = tg.x * 64u;
  const uint n_steps = k_dim >> 6;
  if (n0 >= n_dim || n_steps == 0u) return;
  const GlFq2NaxBucket bkt = plan->buckets[bidx[tg.y]];
  const uint count = bkt.count;
  if (count == 0u) return;
  const uint b_off = bkt.offset;
  const device GlFq2Expert* ex = desc + bkt.expert;

  const uint s_strip = uint(sg) >> 2;
  const uint s_kt = uint(sg) & 3u;
  const uint n32 = tg.x * 2u + s_strip;
  const device uint* strip_base = ex->w_k + ulong(n32) * ex->n32_stride;
  const uint rn = uint(lane) & 15u, hb = uint(lane) & 16u;
  const uint xr = tid >> 2, xc = (tid & 3u) << 4;

  auto decode_w64 = [&](uint buf, uint k0) {
    const uint kt = (k0 >> 4) + s_kt;
    const device uint* p = strip_base + ulong(kt) * 32u;
    const uint4 q = gl_fq2_decode_c6_words(p[lane], rn, hb);
    *reinterpret_cast<threadgroup uint4*>(sm_w[buf] + (s_strip * 32u + uint(lane)) * 64u + s_kt * 16u) = uint4(
        as_type<uint>(char4(as_type<uchar4>(q.x) << 1) - char4(45)),
        as_type<uint>(char4(as_type<uchar4>(q.y) << 1) - char4(45)),
        as_type<uint>(char4(as_type<uchar4>(q.z) << 1) - char4(45)),
        as_type<uint>(char4(as_type<uchar4>(q.w) << 1) - char4(45)));
  };

  constexpr auto desc_mm = matmul2d_descriptor(
      64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mm, execution_simdgroups<8>> op;
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tx0(sm_x[0], dextents<int32_t, 2>(64, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tx1(sm_x[1], dextents<int32_t, 2>(64, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tw0(sm_w[0], dextents<int32_t, 2>(64, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tw1(sm_w[1], dextents<int32_t, 2>(64, 64));

  for (uint m0 = 0u; m0 < count; m0 += 128u) {
    const uint rem = min(128u, count - m0);
    const bool has_m1 = (rem > 64u);
    const uint rem0 = min(64u, rem);
    const uint rem1 = has_m1 ? (rem - 64u) : 0u;
    if (tid < 128u) {
      if (tid < rem) {
        if constexpr (IS_GU) {
          const uint r = bucket_pairs[b_off + m0 + tid] / top_k;
          sm_row[tid] = r;
          sm_xs[tid] = XS[r] * 0.5f;
        } else {
          sm_row[tid] = b_off + m0 + tid;
          sm_xs[tid] = XS[b_off + m0 + tid] * 0.5f;
        }
      } else {
        sm_row[tid] = 0u;
        sm_xs[tid] = 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto load_x_half = [&](uint buf, uint row_base, uint r_lim, uint k0) {
      threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(sm_x[buf] + xr * 64u + xc);
      if (xr < r_lim) {
        const uint src_r = IS_GU ? sm_row[row_base + xr] : (b_off + m0 + row_base + xr);
        *dst = *reinterpret_cast<const device uint4*>(XQ + ulong(src_r) * k_dim + k0 + xc);
      } else {
        *dst = uint4(0u);
      }
    };

    auto acc0 = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tw0), int32_t>();
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc0.get_capacity(); ++i) acc0[i] = 0;

    if (!has_m1) {
      load_x_half(0u, 0u, rem0, 0u);
      decode_w64(0u, 0u);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint st = 0u; st < n_steps; ++st) {
        const uint cur = st & 1u, nxt = cur ^ 1u;
        if (st + 1u < n_steps) {
          load_x_half(nxt, 0u, rem0, (st + 1u) * 64u);
          decode_w64(nxt, (st + 1u) * 64u);
        }
        if (cur == 0u) op.run(tx0, tw0, acc0); else op.run(tx1, tw1, acc0);
        if (st + 1u < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    } else {
      auto acc1 = op.template get_destination_cooperative_tensor<decltype(tx1), decltype(tw0), int32_t>();
      _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc1.get_capacity(); ++i) acc1[i] = 0;
      load_x_half(0u, 0u, rem0, 0u);
      decode_w64(0u, 0u);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint st = 0u; st < n_steps; ++st) {
        const uint cur = st & 1u, nxt = cur ^ 1u;
        load_x_half(1u, 64u, rem1, st * 64u);
        if (cur == 0u) op.run(tx0, tw0, acc0); else op.run(tx0, tw1, acc0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (st + 1u < n_steps) {
          load_x_half(0u, 0u, rem0, (st + 1u) * 64u);
          decode_w64(nxt, (st + 1u) * 64u);
        }
        if (cur == 0u) op.run(tx1, tw0, acc1); else op.run(tx1, tw1, acc1);
        if (st + 1u < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc1.get_capacity(); ++i) {
        if (acc1.is_valid_element(i)) {
          const auto at = acc1.get_multidimensional_index(i);
          const uint lr = uint(at[1]), lc = uint(at[0]);
          if (lr < rem1) sums[ulong(b_off + m0 + 64u + lr) * n_dim + n0 + lc] = float(acc1[i]) * sm_xs[64u + lr];
        }
      }
    }

    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc0.get_capacity(); ++i) {
      if (acc0.is_valid_element(i)) {
        const auto at = acc0.get_multidimensional_index(i);
        const uint lr = uint(at[1]), lc = uint(at[0]);
        if (lr < rem0) sums[ulong(b_off + m0 + lr) * n_dim + n0 + lc] = float(acc0[i]) * sm_xs[lr];
      }
    }
    if (m0 + 128u < count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void gl_fq2_nax_moe_gu_p128_i8_fq2(
    const device int8_t* XQ [[buffer(0)]], const device float* XS [[buffer(1)]],
    const device GlFq2Expert* desc [[buffer(2)]], const device GlFq2NaxPlan* plan [[buffer(3)]],
    const device uint* bidx [[buffer(4)]], const device uint* bucket_pairs [[buffer(5)]],
    device float* sums [[buffer(6)]], constant uint4& kn_tk [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup int8_t sm_x[2][64 * 64];
  alignas(16) threadgroup int8_t sm_w[2][64 * 64];
  alignas(16) threadgroup float sm_xs[128];
  alignas(16) threadgroup uint sm_row[128];
  gl_fq2_nax_moe_p128_i8_fq2_impl<true>(XQ, XS, desc, plan, bidx, bucket_pairs, sums, kn_tk, tg, tid, sg, lane, sm_x, sm_w, sm_xs, sm_row);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void gl_fq2_nax_moe_dn_p128_i8_fq2(
    const device int8_t* XQ [[buffer(0)]], const device float* XS [[buffer(1)]],
    const device GlFq2Expert* desc [[buffer(2)]], const device GlFq2NaxPlan* plan [[buffer(3)]],
    const device uint* bidx [[buffer(4)]], const device uint* bucket_pairs [[buffer(5)]],
    device float* sums [[buffer(6)]], constant uint4& kn_tk [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup int8_t sm_x[2][64 * 64];
  alignas(16) threadgroup int8_t sm_w[2][64 * 64];
  alignas(16) threadgroup float sm_xs[128];
  alignas(16) threadgroup uint sm_row[128];
  gl_fq2_nax_moe_p128_i8_fq2_impl<false>(XQ, XS, desc, plan, bidx, bucket_pairs, sums, kn_tk, tg, tid, sg, lane, sm_x, sm_w, sm_xs, sm_row);
}

#undef GL_FQ2_NAX_MOE_P64
#undef GL_FQ2_NAX_MOE
#undef GL_FQ2_NAX_DENSE_M64
#undef GL_FQ2_NAX_DENSE_SK
#endif
