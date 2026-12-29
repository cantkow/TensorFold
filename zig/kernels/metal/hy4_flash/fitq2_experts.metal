// Hy4-flash FITQ 2.0 Metal 3.2 + Metal 4 NAX grouped MoE kernels (512-expert zero-copy mmap).
// Supports all 16 FITQ 2.0 codes (0..14 trellis input-major [K/16, N/16, W], 15 plain8 [N, K]) with
// coalesced simd_shuffle fast paths for fq3 (code 8, 3.0 bpw) and fq2p5 (code 7, 2.5 bpw), Hy4
// pre-SiLU clamped SwiGLU, row-invariant decode/verify (rows <= 16), and double-buffered NAX prefill.
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct Hy4Fitq2RotArgs {
  uint rows, K, rot_in, x_stride;
};

struct Hy4Fitq2PackArgs {
  uint rows, topk, experts, max_active;
};

struct Hy4Fitq2MoeJob {
  uint pair_offset;
  uint count;
  uint slabs_g_u_d; // byte0=slab_g, byte1=slab_u, byte2=slab_d
  uint codes_g_u_d; // byte0=code_g, byte1=code_u, byte2=code_d
  float unit_g;
  float unit_u;
  float unit_d;
  uint rot_in_out; // low16=rot_in (down), high16=rot_out (gate/up/down)
  ulong gate_w_off;
  ulong gate_s_off;
  ulong gate_os_off;
  ulong up_w_off;
  ulong up_s_off;
  ulong up_os_off;
  ulong down_w_off;
  ulong down_s_off;
  ulong down_os_off;
};
static_assert(sizeof(Hy4Fitq2MoeJob) == 104, "Hy4Fitq2MoeJob ABI size mismatch");

struct Hy4Fitq2MoeArgs {
  uint num_jobs, width, inner, topk;
  float limit;
  uint pad0, pad1, pad2;
};

// Exact FITQ 2.0 code tables for enum indices 0..14 (trellis) and 15 (plain8).
constant uint fq2_words[15] = {4u, 6u, 8u, 10u, 12u, 14u, 16u, 20u, 24u, 28u, 32u, 36u, 40u, 44u, 48u};
constant uint fq2_wc[15] = {4u, 6u, 8u, 10u, 12u, 14u, 16u, 20u, 16u, 12u, 16u, 20u, 16u, 12u, 16u};
constant uint fq2_ks[15] = {8u, 12u, 8u, 10u, 12u, 7u, 8u, 10u, 8u, 6u, 8u, 10u, 8u, 6u, 8u};
constant uint fq2_fbits[15] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 1u, 2u, 2u, 2u, 3u, 4u, 4u};
constant uint fq2_sc[15] = {1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 4u, 3u, 3u};
constant uint fq2_delta[15] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 8u, 4u, 4u, 4u, 7u, 4u, 4u};
constant float fq2_centre[16] = {
    1.5f, 1.0f, 7.5f, 15.0f, 15.0f, 15.0f, 22.5f, 22.5f,
    19.0f, 21.0f, 28.5f, 28.5f, 114.5f, 97.5f, 120.0f, 128.0f
};
constant uint fq2_k0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constant uint fq2_k1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

inline uint fq2_sign(const device uint* signs, uint i) { return (signs[i >> 5] >> (i & 31u)) & 1u; }
inline float fq2_neg(float x, uint s) { return as_type<float>(as_type<uint>(x) ^ (s << 31)); }
inline half fq2_to_half(float v) { return half(clamp(v, -65504.0f, 65504.0f)); }
inline uint fq2_nib(uint u) { return (u & 0x0F0F0F0Fu) + ((u >> 4) & 0x0F0F0F0Fu); }
inline float fq2_scale(float acc, uint code, float unit, float s_row) {
  return (code == 15u) ? (acc * s_row) : ((acc * unit) * s_row);
}
inline float fq2_root(uint b) {
  return (b == 128u) ? as_type<float>(0x413504F3u)
                     : ((b == 256u) ? 16.0f : ((b == 512u) ? as_type<float>(0x41B504F3u) : 1.0f));
}
inline uint4 fq2_load_u32x4(const device uchar* p) {
  return *reinterpret_cast<const device packed_uint4*>(p);
}
inline device const uchar* fq2_slab(
    uint s, device const uchar* s0, device const uchar* s1, device const uchar* s2, device const uchar* s3,
    device const uchar* s4, device const uchar* s5, device const uchar* s6, device const uchar* s7) {
  switch (s) {
    case 0u: return s0; case 1u: return s1; case 2u: return s2; case 3u: return s3;
    case 4u: return s4; case 5u: return s5; case 6u: return s6; default: return s7;
  }
}

// Fast 128-point Sylvester FWHT across 128 threads (5 simd-shuffle stages + 3 TG barriers).
inline float fq2_fwht128(float v, threadgroup float* sm, uint tid) {
  _Pragma("clang loop unroll(full)") for (uint h = 1u; h < 32u; h <<= 1) {
    const float mate = simd_shuffle_xor(v, ushort(h));
    v = ((tid & h) == 0u) ? (v + mate) : (mate - v);
  }
  sm[tid] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float m32 = sm[tid ^ 32u];
  v = ((tid & 32u) == 0u) ? (v + m32) : (m32 - v);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sm[tid] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float m64 = sm[tid ^ 64u];
  return ((tid & 64u) == 0u) ? (v + m64) : (m64 - v);
}

inline void fq2_fwht_gen(threadgroup float* x, uint b, uint tid) {
  for (uint h = 1u; h < b; h <<= 1) {
    for (uint p = tid; p < (b >> 1); p += 128u) {
      const uint j = 2u * h * (p / h) + (p % h);
      const float a = x[j], c = x[j + h];
      x[j] = a + c; x[j + h] = a - c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

inline uint fq2_win_dev(const device uint* tile, uint wc, uint end) {
  const uint nbits = wc << 5;
  const uint b = (end >= 32u) ? (end - 32u) : (end + nbits - 32u);
  const uint j = b >> 5;
  const uint r = b & 31u;
  const uint a = tile[j];
  if (r == 0u) return a;
  const uint j1 = (j + 1u == wc) ? 0u : (j + 1u);
  return (a << r) | (tile[j1] >> (32u - r));
}

inline uint fq2_fine_dev(const device uint* fine, uint t, uint fbits) {
  if (fbits == 1u) return (fine[t >> 3] >> (t & 7u)) & 0x01010101u;
  if (fbits == 2u) return (fine[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
  if (fbits == 4u) return (fine[t >> 1] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
  const uint g = 3u * (t >> 3);
  const uint u0 = fine[g], u1 = fine[g + 1u], u2 = fine[g + 2u];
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

// Generic fallback decoder supporting all 15 trellis codes (0..14).
inline uint4 fq2_decode_rare(const device uint* tile, uint code, uint rn) {
  const uint wc = fq2_wc[code];
  const uint ks = fq2_ks[code];
  if (code >= 5u) {
    const uint fbits = fq2_fbits[code];
    const uint sc = fq2_sc[code];
    const uint delta = fq2_delta[code];
    const bool mask24 = (code == 9u || code == 13u);
    const bool is_q2 = (code == 5u || code == 8u || code == 9u);
    const bool is_q4 = (code == 14u);
    const device uint* fine = tile + wc;
    uint o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u;
    _Pragma("clang loop unroll(full)") for (uint s = 0u; s < 4u; ++s) {
      const uint t = 4u * rn + s;
      uint x = fq2_win_dev(tile, wc, (t + 1u) * ks);
      if (mask24) x &= 0x00FFFFFFu;
      uint c = fq2_nib(x * fq2_k0[t & 3u]);
      if (!is_q2) {
        const uint b = x * fq2_k1[t & 3u];
        c += is_q4 ? fq2_nib(b) : (b & 0x0F0F0F0Fu);
      }
      const uint v = (fbits != 0u) ? (sc * c + delta * fq2_fine_dev(fine, t, fbits)) : c;
      if (s == 0u) o0 = v; else if (s == 1u) o1 = v; else if (s == 2u) o2 = v; else o3 = v;
    }
    return uint4(o0, o1, o2, o3);
  }
  if (code <= 1u) {
    const uint t = rn;
    const uint a = fq2_win_dev(tile, wc, (t + 1u) * ks) * fq2_k0[t & 3u];
    const uint u = (code == 0u) ? a : (a - ((a >> 1) & 0x55555555u));
    return uint4(u & 0x03030303u, (u >> 2) & 0x03030303u, (u >> 4) & 0x03030303u, (u >> 6) & 0x03030303u);
  }
  const uint t0 = 2u * rn, t1 = t0 + 1u;
  const uint x0 = fq2_win_dev(tile, wc, (t0 + 1u) * ks);
  const uint a0 = x0 * fq2_k0[t0 & 3u];
  const uint x1 = fq2_win_dev(tile, wc, (t1 + 1u) * ks);
  const uint a1 = x1 * fq2_k0[t1 & 3u];
  return uint4(
      (code == 2u) ? (a0 & 0x0F0F0F0Fu) : fq2_nib(a0),
      (code == 2u) ? ((a0 >> 4) & 0x0F0F0F0Fu) : fq2_nib(x0 * fq2_k1[t0 & 3u]),
      (code == 2u) ? (a1 & 0x0F0F0F0Fu) : fq2_nib(a1),
      (code == 2u) ? ((a1 >> 4) & 0x0F0F0F0Fu) : fq2_nib(x1 * fq2_k1[t1 & 3u]));
}

// Specialized zero-branch coalesced fq3 (code 8: wc=16, fine=8, ks=8, fam=q2, f_bits=1, delta=8).
inline uint4 fq2_decode_c8_words(uint w_c, uint f_raw, uint rn, uint half_base) {
  const uint w0 = simd_shuffle(w_c, ushort(half_base | ((rn + 15u) & 15u)));
  const uint f = simd_shuffle(f_raw, ushort(half_base | (rn >> 1)));
  const uint fv = ((rn & 1u) != 0u) ? (f >> 4) : f;
  const uint x0 = (w0 << 8) | (w_c >> 24);
  const uint x1 = (w0 << 16) | (w_c >> 16);
  const uint x2 = (w0 << 24) | (w_c >> 8);
  const uint x3 = w_c;
  return uint4(
      fq2_nib(x0 * fq2_k0[0]) + ((fv & 0x01010101u) << 3),
      fq2_nib(x1 * fq2_k0[1]) + ((fv & 0x02020202u) << 2),
      fq2_nib(x2 * fq2_k0[2]) + ((fv & 0x04040404u) << 1),
      fq2_nib(x3 * fq2_k0[3]) + (fv & 0x08080808u));
}

inline uint4 fq2_load_c8(const device uchar* w_base, uint n_dim, uint tk, uint tile_n, uint tid) {
  const uint rn = tid & 15u;
  const uint half_base = tid & 16u;
  const device uint* gt = reinterpret_cast<const device uint*>(w_base) + (ulong(tk) * (n_dim >> 4) + tile_n) * 24u;
  const uint w_c = gt[rn];
  const uint f_raw = (rn < 8u) ? gt[16u + rn] : 0u;
  return fq2_decode_c8_words(w_c, f_raw, rn, half_base);
}

// Specialized zero-branch coalesced fq2p5 (code 7: wc=20, ks=10, L=32, fam=q3, f_bits=0).
inline uint fq2_pick_c7(uint w_lo, uint w_hi, ushort sh_lo, ushort sh_hi, bool is_lo) {
  const uint a = simd_shuffle(w_lo, sh_lo);
  const uint b = simd_shuffle(w_hi, sh_hi);
  return is_lo ? a : b;
}

inline uint4 fq2_decode_c7_words(
    uint w_lo, uint w_hi,
    ushort sh0_lo, ushort sh0_hi, bool lo0,
    ushort sh1_lo, ushort sh1_hi, bool lo1,
    ushort sh2_lo, ushort sh2_hi, bool lo2,
    uint r0, uint r0_inv) {
  const uint w0 = fq2_pick_c7(w_lo, w_hi, sh0_lo, sh0_hi, lo0);
  const uint w1 = fq2_pick_c7(w_lo, w_hi, sh1_lo, sh1_hi, lo1);
  const uint w2 = fq2_pick_c7(w_lo, w_hi, sh2_lo, sh2_hi, lo2);
  const uint v0 = (w0 << r0) | (w1 >> r0_inv);
  const uint v1 = (w1 << r0) | (w2 >> r0_inv);
  const uint x1 = (v0 << 10) | (v1 >> 22);
  const uint x2 = (v0 << 20) | (v1 >> 12);
  const uint x3 = (v0 << 30) | (v1 >> 2);
  return uint4(
      fq2_nib(v0 * fq2_k0[0]) + ((v0 * fq2_k1[0]) & 0x0F0F0F0Fu),
      fq2_nib(x1 * fq2_k0[1]) + ((x1 * fq2_k1[1]) & 0x0F0F0F0Fu),
      fq2_nib(x2 * fq2_k0[2]) + ((x2 * fq2_k1[2]) & 0x0F0F0F0Fu),
      fq2_nib(x3 * fq2_k0[3]) + ((x3 * fq2_k1[3]) & 0x0F0F0F0Fu));
}

inline uint4 fq2_load_c7(const device uchar* w_base, uint n_dim, uint tk, uint tile_n, uint tid) {
  const uint rn = tid & 15u;
  const uint half_base = tid & 16u;
  const device uint* gt = reinterpret_cast<const device uint*>(w_base) + (ulong(tk) * (n_dim >> 4) + tile_n) * 20u;
  const uint w_lo = gt[rn];
  const uint w_hi = (rn < 4u) ? gt[16u + rn] : 0u;
  const uint b0 = (rn == 0u) ? 618u : (40u * rn - 22u);
  const uint j0 = b0 >> 5, r0 = b0 & 31u, r0_inv = 32u - r0;
  const uint j1 = (j0 == 19u) ? 0u : (j0 + 1u);
  const uint j2 = (j1 == 19u) ? 0u : (j1 + 1u);
  return fq2_decode_c7_words(
      w_lo, w_hi,
      ushort(half_base | (j0 & 15u)), ushort(half_base | (j0 & 3u)), j0 < 16u,
      ushort(half_base | (j1 & 15u)), ushort(half_base | (j1 & 3u)), j1 < 16u,
      ushort(half_base | (j2 & 15u)), ushort(half_base | (j2 & 3u)), j2 < 16u,
      r0, r0_inv);
}

inline uint4 fq2_load_row16_any(
    const device uchar* w_base, uint code, uint n_dim, uint k_dim, uint tk, uint tile_n, uint tid) {
  const uint rn = tid & 15u;
  if (code == 15u) return fq2_load_u32x4(w_base + ulong((tile_n << 4) + rn) * k_dim + ulong(tk) * 16u);
  if (code == 8u) return fq2_load_c8(w_base, n_dim, tk, tile_n, tid);
  if (code == 7u) return fq2_load_c7(w_base, n_dim, tk, tile_n, tid);
  const device uint* gt = reinterpret_cast<const device uint*>(w_base) +
                          (ulong(tk) * (n_dim >> 4) + tile_n) * fq2_words[code];
  return fq2_decode_rare(gt, code, rn);
}

inline float fq2_dot16_h(half4 q0, half4 q1, half4 q2, half4 q3, device const half* xp, float acc) {
  const device half4* x4 = reinterpret_cast<const device half4*>(xp);
  const float4 s = fma(float4(q3), float4(x4[3]),
                       fma(float4(q2), float4(x4[2]),
                           fma(float4(q1), float4(x4[1]), float4(q0) * float4(x4[0]))));
  return acc + ((s.x + s.y) + (s.z + s.w));
}

// Hy4 pre-SiLU clamped SwiGLU matching tf_hy4_clipped_swiglu / hy4_bf16_swiglu.
inline float hy4_fq2_swiglu(float vg, float vu, float limit) {
  float gate = float(bfloat(vg));
  float val = float(bfloat(vu));
  if (limit > 0.0f) {
    gate = (gate != gate) ? gate : min(gate, limit);
    val = (val != val) ? val : clamp(val, -limit, limit);
  }
  const float act = float(bfloat(precise::divide(gate, 1.0f + precise::exp(-gate))));
  return float(bfloat(act * val));
}

// 1. Input rotation: BF16 -> FP16 (sign_in + FWHT / sqrt(rot_in)); grid (K / blk, rows, 1), tg 128.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_hy4_fitq2_rot_in_bf16(
    device const bfloat* x [[buffer(0)]], device const uint* sign_in [[buffer(1)]],
    device half* y [[buffer(2)]], constant Hy4Fitq2RotArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  if (tg.y >= a.rows || a.K == 0u || a.rot_in == 0u) return;
  if (a.rot_in == 1u) {
    const uint col = tg.x * 128u + tid;
    if (col < a.K) y[ulong(tg.y) * a.K + col] = fq2_to_half(float(x[ulong(tg.y) * a.x_stride + col]));
    return;
  }
  if ((a.K % a.rot_in) != 0u) return;
  const uint col = tg.x * a.rot_in;
  if (col >= a.K) return;
  const ulong x_off = ulong(tg.y) * a.x_stride + col;
  const ulong y_off = ulong(tg.y) * a.K + col;
  if (a.rot_in == 128u) {
    threadgroup float sm[128];
    const float v = fq2_neg(float(x[x_off + tid]), fq2_sign(sign_in, col + tid));
    const float r = fq2_fwht128(v, sm, tid) * (1.0f / fq2_root(128u));
    y[y_off + tid] = fq2_to_half(r);
    return;
  }
  threadgroup float sm[512];
  const float root = fq2_root(a.rot_in);
  for (uint j = tid; j < a.rot_in; j += 128u) {
    sm[j] = fq2_neg(float(x[x_off + j]), fq2_sign(sign_in, col + j));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  fq2_fwht_gen(sm, a.rot_in, tid);
  for (uint j = tid; j < a.rot_in; j += 128u) y[y_off + j] = fq2_to_half(sm[j] / root);
}

// 2. GPU-side 512-expert FITQ 2.0 MoE job packer with chunked TG staging (1 tg of 256 thr, total <= 65535).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_hy4_fitq2_moe_pack(
    device const uint* pick [[buffer(0)]], device const Hy4Fitq2MoeJob* pinned_jobs [[buffer(1)]],
    device Hy4Fitq2MoeJob* out_jobs [[buffer(2)]], device uint* out_pairs [[buffer(3)]],
    constant Hy4Fitq2PackArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint total = a.rows * a.topk;
  const uint e0 = t;
  const uint e1 = t + 256u;
  const bool h0 = (e0 < a.experts);
  const bool h1 = (e1 < a.experts);
  threadgroup uint sh_pick[1024];
  uint c0 = 0u, c1 = 0u;
  for (uint base = 0u; base < total; base += 1024u) {
    const uint n = min(1024u, total - base);
    for (uint i = t; i < n; i += 256u) sh_pick[i] = pick[base + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (h0 || h1) {
      for (uint i = 0u; i < n; ++i) {
        const uint ep = sh_pick[i];
        if (h0 && ep == e0) c0 += 1u;
        if (h1 && ep == e1) c1 += 1u;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint a0 = (c0 > 0u) ? 1u : 0u;
  const uint a1 = (c1 > 0u) ? 1u : 0u;
  const uint sg_c0 = simd_prefix_exclusive_sum(c0);
  const uint sg_a0 = simd_prefix_exclusive_sum(a0);
  const uint sg_c1 = simd_prefix_exclusive_sum(c1);
  const uint sg_a1 = simd_prefix_exclusive_sum(a1);
  threadgroup uint sg_cnt0[8], sg_act0[8], sg_cnt1[8], sg_act1[8];
  if (lane == 31u) {
    sg_cnt0[sg] = sg_c0 + c0;
    sg_act0[sg] = sg_a0 + a0;
    sg_cnt1[sg] = sg_c1 + c1;
    sg_act1[sg] = sg_a1 + a1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint base_c0 = 0u, base_a0 = 0u, tot_c0 = 0u, tot_a0 = 0u;
  for (uint i = 0u; i < 8u; ++i) {
    if (i < sg) { base_c0 += sg_cnt0[i]; base_a0 += sg_act0[i]; }
    tot_c0 += sg_cnt0[i];
    tot_a0 += sg_act0[i];
  }
  uint base_c1 = tot_c0, base_a1 = tot_a0, tot_a = tot_a0;
  for (uint i = 0u; i < 8u; ++i) {
    if (i < sg) { base_c1 += sg_cnt1[i]; base_a1 += sg_act1[i]; }
    tot_a += sg_act1[i];
  }
  const uint pair_off0 = base_c0 + sg_c0;
  const uint job_idx0 = base_a0 + sg_a0;
  const uint pair_off1 = base_c1 + sg_c1;
  const uint job_idx1 = base_a1 + sg_a1;

  if (c0 > 0u && job_idx0 < a.max_active) {
    Hy4Fitq2MoeJob jb = pinned_jobs[e0];
    jb.pair_offset = pair_off0;
    jb.count = c0;
    out_jobs[job_idx0] = jb;
  }
  if (c1 > 0u && job_idx1 < a.max_active) {
    Hy4Fitq2MoeJob jb = pinned_jobs[e1];
    jb.pair_offset = pair_off1;
    jb.count = c1;
    out_jobs[job_idx1] = jb;
  }
  uint k0 = 0u, k1 = 0u;
  for (uint base = 0u; base < total; base += 1024u) {
    const uint n = min(1024u, total - base);
    for (uint i = t; i < n; i += 256u) sh_pick[i] = pick[base + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c0 > 0u || c1 > 0u) {
      for (uint i = 0u; i < n; ++i) {
        const uint ep = sh_pick[i];
        const uint p = base + i;
        if (c0 > 0u && ep == e0) {
          out_pairs[pair_off0 + k0] = ((p / a.topk) << 16) | (p & 0xFFFFu);
          k0 += 1u;
        } else if (c1 > 0u && ep == e1) {
          out_pairs[pair_off1 + k1] = ((p / a.topk) << 16) | (p & 0xFFFFu);
          k1 += 1u;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint j = tot_a + t; j < a.max_active; j += 256u) out_jobs[j].count = 0u;
}

// 3A. Zero-spill 32-row x 8-K-lane coalesced Stage 1 body (used by both gate/up and down).
template <uint Code, bool Row1, bool IsGu>
inline void hy4_fq2_moe_stage1_code(
    device const uchar* wb, uint code, float centre, device const half* x_in,
    device const uint* pairs, device float* part_out, Hy4Fitq2MoeJob job,
    uint n_dim, uint k_dim, uint tile_n0, uint which, uint tid, threadgroup float (&red)[8][32]) {
  const uint k_lane = tid >> 5;
  const uint lane = tid & 31u;
  const uint n_sub = lane >> 4;
  const uint local_r = lane & 15u;
  const uint tile_n = tile_n0 + n_sub;
  const uint row = (tile_n0 << 4) + lane;
  const uint k_tiles = k_dim >> 4;
  const uint half_base = tid & 16u;
  const half hc = half(centre);
  const ulong n_tiles = n_dim >> 4;

  const uint c7_b0 = (local_r == 0u) ? 618u : (40u * local_r - 22u);
  const uint c7_j0 = c7_b0 >> 5, c7_r0 = c7_b0 & 31u, c7_r0_inv = 32u - c7_r0;
  const uint c7_j1 = (c7_j0 == 19u) ? 0u : (c7_j0 + 1u);
  const uint c7_j2 = (c7_j1 == 19u) ? 0u : (c7_j1 + 1u);
  const ushort sh0_lo = ushort(half_base | (c7_j0 & 15u)), sh0_hi = ushort(half_base | (c7_j0 & 3u));
  const ushort sh1_lo = ushort(half_base | (c7_j1 & 15u)), sh1_hi = ushort(half_base | (c7_j1 & 3u));
  const ushort sh2_lo = ushort(half_base | (c7_j2 & 15u)), sh2_hi = ushort(half_base | (c7_j2 & 3u));
  const bool lo0 = c7_j0 < 16u, lo1 = c7_j1 < 16u, lo2 = c7_j2 < 16u;

  if (Row1 || job.count == 1u) {
    const uint pk = pairs[job.pair_offset];
    const uint x_idx = IsGu ? (pk >> 16) : (pk & 0xFFFFu);
    const uint p0 = pk & 0xFFFFu;
    device const half* xp0 = x_in + ulong(x_idx) * k_dim;
    float a0 = 0.0f;
    if (Code == 8u) {
      const ulong k_step = n_tiles * 24u * 8u;
      const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(k_lane) * n_tiles + tile_n) * 24u;
      uint wc_c = (k_lane < k_tiles) ? gt[local_r] : 0u;
      uint fr_c = (k_lane < k_tiles && local_r < 8u) ? gt[16u + local_r] : 0u;
      for (uint tk = k_lane; tk < k_tiles; tk += 8u) {
        const device uint* gt_n = gt + k_step;
        const bool has_n = (tk + 8u < k_tiles);
        const uint wc_n = has_n ? gt_n[local_r] : 0u;
        const uint fr_n = (has_n && local_r < 8u) ? gt_n[16u + local_r] : 0u;
        const uint4 q = fq2_decode_c8_words(wc_c, fr_c, local_r, half_base);
        const half4 q0 = half4(as_type<uchar4>(q.x)) - hc, q1 = half4(as_type<uchar4>(q.y)) - hc;
        const half4 q2 = half4(as_type<uchar4>(q.z)) - hc, q3 = half4(as_type<uchar4>(q.w)) - hc;
        a0 = fq2_dot16_h(q0, q1, q2, q3, xp0 + ulong(tk) * 16u, a0);
        wc_c = wc_n; fr_c = fr_n; gt = gt_n;
      }
    } else if (Code == 7u) {
      const ulong k_step = n_tiles * 20u * 8u;
      const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(k_lane) * n_tiles + tile_n) * 20u;
      uint wlo_c = (k_lane < k_tiles) ? gt[local_r] : 0u;
      uint whi_c = (k_lane < k_tiles && local_r < 4u) ? gt[16u + local_r] : 0u;
      for (uint tk = k_lane; tk < k_tiles; tk += 8u) {
        const device uint* gt_n = gt + k_step;
        const bool has_n = (tk + 8u < k_tiles);
        const uint wlo_n = has_n ? gt_n[local_r] : 0u;
        const uint whi_n = (has_n && local_r < 4u) ? gt_n[16u + local_r] : 0u;
        const uint4 q = fq2_decode_c7_words(
            wlo_c, whi_c, sh0_lo, sh0_hi, lo0, sh1_lo, sh1_hi, lo1, sh2_lo, sh2_hi, lo2, c7_r0, c7_r0_inv);
        const half4 q0 = half4(as_type<uchar4>(q.x)) - hc, q1 = half4(as_type<uchar4>(q.y)) - hc;
        const half4 q2 = half4(as_type<uchar4>(q.z)) - hc, q3 = half4(as_type<uchar4>(q.w)) - hc;
        a0 = fq2_dot16_h(q0, q1, q2, q3, xp0 + ulong(tk) * 16u, a0);
        wlo_c = wlo_n; whi_c = whi_n; gt = gt_n;
      }
    } else {
      for (uint tk = k_lane; tk < k_tiles; tk += 8u) {
        const uint4 q = fq2_load_row16_any(wb, code, n_dim, k_dim, tk, tile_n, tid);
        const half4 q0 = half4(as_type<uchar4>(q.x)) - hc, q1 = half4(as_type<uchar4>(q.y)) - hc;
        const half4 q2 = half4(as_type<uchar4>(q.z)) - hc, q3 = half4(as_type<uchar4>(q.w)) - hc;
        a0 = fq2_dot16_h(q0, q1, q2, q3, xp0 + ulong(tk) * 16u, a0);
      }
    }
    red[k_lane][lane] = a0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_lane == 0u) {
      const float sum = ((red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane])) +
                        ((red[4][lane] + red[5][lane]) + (red[6][lane] + red[7][lane]));
      const ulong out_row = IsGu ? ulong(p0 * 2u + which) : ulong(p0);
      part_out[out_row * n_dim + row] = sum;
    }
    return;
  }

  for (uint m0 = 0u; m0 < job.count; m0 += 4u) {
    const uint nm = min(4u, job.count - m0);
    const uint pk0 = pairs[job.pair_offset + m0];
    const uint pk1 = (nm > 1u) ? pairs[job.pair_offset + m0 + 1u] : pk0;
    const uint pk2 = (nm > 2u) ? pairs[job.pair_offset + m0 + 2u] : pk0;
    const uint pk3 = (nm > 3u) ? pairs[job.pair_offset + m0 + 3u] : pk0;
    device const half* xp0 = x_in + ulong(IsGu ? (pk0 >> 16) : (pk0 & 0xFFFFu)) * k_dim;
    device const half* xp1 = x_in + ulong(IsGu ? (pk1 >> 16) : (pk1 & 0xFFFFu)) * k_dim;
    device const half* xp2 = x_in + ulong(IsGu ? (pk2 >> 16) : (pk2 & 0xFFFFu)) * k_dim;
    device const half* xp3 = x_in + ulong(IsGu ? (pk3 >> 16) : (pk3 & 0xFFFFu)) * k_dim;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (Code == 8u) {
      const ulong k_step = n_tiles * 24u * 8u;
      const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(k_lane) * n_tiles + tile_n) * 24u;
      uint wc_c = (k_lane < k_tiles) ? gt[local_r] : 0u;
      uint fr_c = (k_lane < k_tiles && local_r < 8u) ? gt[16u + local_r] : 0u;
      for (uint tk = k_lane; tk < k_tiles; tk += 8u) {
        const device uint* gt_n = gt + k_step;
        const bool has_n = (tk + 8u < k_tiles);
        const uint wc_n = has_n ? gt_n[local_r] : 0u;
        const uint fr_n = (has_n && local_r < 8u) ? gt_n[16u + local_r] : 0u;
        const uint4 q = fq2_decode_c8_words(wc_c, fr_c, local_r, half_base);
        const half4 q0 = half4(as_type<uchar4>(q.x)) - hc, q1 = half4(as_type<uchar4>(q.y)) - hc;
        const half4 q2 = half4(as_type<uchar4>(q.z)) - hc, q3 = half4(as_type<uchar4>(q.w)) - hc;
        const ulong ko = ulong(tk) * 16u;
        a0 = fq2_dot16_h(q0, q1, q2, q3, xp0 + ko, a0);
        if (nm > 1u) a1 = fq2_dot16_h(q0, q1, q2, q3, xp1 + ko, a1);
        if (nm > 2u) a2 = fq2_dot16_h(q0, q1, q2, q3, xp2 + ko, a2);
        if (nm > 3u) a3 = fq2_dot16_h(q0, q1, q2, q3, xp3 + ko, a3);
        wc_c = wc_n; fr_c = fr_n; gt = gt_n;
      }
    } else if (Code == 7u) {
      const ulong k_step = n_tiles * 20u * 8u;
      const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(k_lane) * n_tiles + tile_n) * 20u;
      uint wlo_c = (k_lane < k_tiles) ? gt[local_r] : 0u;
      uint whi_c = (k_lane < k_tiles && local_r < 4u) ? gt[16u + local_r] : 0u;
      for (uint tk = k_lane; tk < k_tiles; tk += 8u) {
        const device uint* gt_n = gt + k_step;
        const bool has_n = (tk + 8u < k_tiles);
        const uint wlo_n = has_n ? gt_n[local_r] : 0u;
        const uint whi_n = (has_n && local_r < 4u) ? gt_n[16u + local_r] : 0u;
        const uint4 q = fq2_decode_c7_words(
            wlo_c, whi_c, sh0_lo, sh0_hi, lo0, sh1_lo, sh1_hi, lo1, sh2_lo, sh2_hi, lo2, c7_r0, c7_r0_inv);
        const half4 q0 = half4(as_type<uchar4>(q.x)) - hc, q1 = half4(as_type<uchar4>(q.y)) - hc;
        const half4 q2 = half4(as_type<uchar4>(q.z)) - hc, q3 = half4(as_type<uchar4>(q.w)) - hc;
        const ulong ko = ulong(tk) * 16u;
        a0 = fq2_dot16_h(q0, q1, q2, q3, xp0 + ko, a0);
        if (nm > 1u) a1 = fq2_dot16_h(q0, q1, q2, q3, xp1 + ko, a1);
        if (nm > 2u) a2 = fq2_dot16_h(q0, q1, q2, q3, xp2 + ko, a2);
        if (nm > 3u) a3 = fq2_dot16_h(q0, q1, q2, q3, xp3 + ko, a3);
        wlo_c = wlo_n; whi_c = whi_n; gt = gt_n;
      }
    } else {
      for (uint tk = k_lane; tk < k_tiles; tk += 8u) {
        const uint4 q = fq2_load_row16_any(wb, code, n_dim, k_dim, tk, tile_n, tid);
        const half4 q0 = half4(as_type<uchar4>(q.x)) - hc, q1 = half4(as_type<uchar4>(q.y)) - hc;
        const half4 q2 = half4(as_type<uchar4>(q.z)) - hc, q3 = half4(as_type<uchar4>(q.w)) - hc;
        const ulong ko = ulong(tk) * 16u;
        a0 = fq2_dot16_h(q0, q1, q2, q3, xp0 + ko, a0);
        if (nm > 1u) a1 = fq2_dot16_h(q0, q1, q2, q3, xp1 + ko, a1);
        if (nm > 2u) a2 = fq2_dot16_h(q0, q1, q2, q3, xp2 + ko, a2);
        if (nm > 3u) a3 = fq2_dot16_h(q0, q1, q2, q3, xp3 + ko, a3);
      }
    }
    for (uint m = 0u; m < nm; ++m) {
      const float v = (m == 0u) ? a0 : ((m == 1u) ? a1 : ((m == 2u) ? a2 : a3));
      const uint pm = (m == 0u) ? (pk0 & 0xFFFFu) : ((m == 1u) ? (pk1 & 0xFFFFu) : ((m == 2u) ? (pk2 & 0xFFFFu) : (pk3 & 0xFFFFu)));
      red[k_lane][lane] = v;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (k_lane == 0u) {
        const float sum = ((red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane])) +
                          ((red[4][lane] + red[5][lane]) + (red[6][lane] + red[7][lane]));
        const ulong out_row = IsGu ? ulong(pm * 2u + which) : ulong(pm);
        part_out[out_row * n_dim + row] = sum;
      }
      if (m + 1u < nm || m0 + 4u < job.count) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

#define HY4_FQ2_MOE_GU_KERNEL(NAME, CODE, ROW1) \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME( \
    device const half* x_rot [[buffer(0)]], device const Hy4Fitq2MoeJob* jobs [[buffer(1)]], \
    device const uint* pairs [[buffer(2)]], device float* part_gu [[buffer(3)]], \
    constant Hy4Fitq2MoeArgs& a [[buffer(4)]], \
    device const uchar* slab0 [[buffer(8)]], device const uchar* slab1 [[buffer(9)]], \
    device const uchar* slab2 [[buffer(10)]], device const uchar* slab3 [[buffer(11)]], \
    device const uchar* slab4 [[buffer(12)]], device const uchar* slab5 [[buffer(13)]], \
    device const uchar* slab6 [[buffer(14)]], device const uchar* slab7 [[buffer(15)]], \
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
  const uint tile_n0 = tg.x << 1, j = tg.y, which = tg.z; \
  if ((a.inner & 31u) != 0u || (tile_n0 << 4) >= a.inner || j >= a.num_jobs || which > 1u) return; \
  const Hy4Fitq2MoeJob job = jobs[j]; \
  if (job.count == 0u) return; \
  const uint code = (which == 0u) ? (job.codes_g_u_d & 0xFFu) : ((job.codes_g_u_d >> 8) & 0xFFu); \
  const uint slab = (which == 0u) ? (job.slabs_g_u_d & 0xFFu) : ((job.slabs_g_u_d >> 8) & 0xFFu); \
  const ulong w_off = (which == 0u) ? job.gate_w_off : job.up_w_off; \
  device const uchar* wb = fq2_slab(slab, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + w_off; \
  threadgroup float red[8][32]; \
  const float centre = (CODE == 8u) ? 19.0f : ((CODE == 7u) ? 22.5f : fq2_centre[code]); \
  hy4_fq2_moe_stage1_code<CODE, ROW1, true>(wb, code, centre, x_rot, pairs, part_gu, job, a.inner, a.width, tile_n0, which, tid, red); \
}
HY4_FQ2_MOE_GU_KERNEL(tf_hy4_fitq2_moe_gu_r1_c8, 8u, true)
HY4_FQ2_MOE_GU_KERNEL(tf_hy4_fitq2_moe_gu_m4_c8, 8u, false)
HY4_FQ2_MOE_GU_KERNEL(tf_hy4_fitq2_moe_gu_r1_c7, 7u, true)
HY4_FQ2_MOE_GU_KERNEL(tf_hy4_fitq2_moe_gu_m4_c7, 7u, false)
HY4_FQ2_MOE_GU_KERNEL(tf_hy4_fitq2_moe_gu_r1_any, 99u, true)
HY4_FQ2_MOE_GU_KERNEL(tf_hy4_fitq2_moe_gu_m4_any, 99u, false)
#undef HY4_FQ2_MOE_GU_KERNEL

// 3B. Gate+up Stage 2 epilogue: scale + FWHT-128 + Hy4 pre-SiLU clamped SwiGLU + down rot_in -> half act_rot.
// Grid: (inner / 128, num_jobs, 1), tg 128.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_hy4_fitq2_moe_gu_epilogue(
    device const float* part_gu [[buffer(0)]], device const Hy4Fitq2MoeJob* jobs [[buffer(1)]],
    device const uint* pairs [[buffer(2)]], device half* act_rot [[buffer(3)]],
    device const uint* down_sign_in [[buffer(4)]], constant Hy4Fitq2MoeArgs& a [[buffer(5)]],
    device const uchar* slab0 [[buffer(8)]], device const uchar* slab1 [[buffer(9)]],
    device const uchar* slab2 [[buffer(10)]], device const uchar* slab3 [[buffer(11)]],
    device const uchar* slab4 [[buffer(12)]], device const uchar* slab5 [[buffer(13)]],
    device const uchar* slab6 [[buffer(14)]], device const uchar* slab7 [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint first = tg.x * 128u, j = tg.y;
  if (first >= a.inner || j >= a.num_jobs) return;
  const Hy4Fitq2MoeJob job = jobs[j];
  if (job.count == 0u) return;

  const uint cg = job.codes_g_u_d & 0xFFu;
  const uint cu = (job.codes_g_u_d >> 8) & 0xFFu;
  const uint rot_out = (job.rot_in_out >> 16) & 0xFFFFu;
  const uint rot_dn_in = job.rot_in_out & 0xFFFFu;
  device const uchar* sg_base = fq2_slab(job.slabs_g_u_d & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7);
  device const uchar* su_base = fq2_slab((job.slabs_g_u_d >> 8) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7);
  const uint row = first + tid;
  const float sr_g = reinterpret_cast<device const float*>(sg_base + job.gate_s_off)[row];
  const float sr_u = reinterpret_cast<device const float*>(su_base + job.up_s_off)[row];
  const uint sgn_go = (rot_out == 128u) ? fq2_sign(reinterpret_cast<device const uint*>(sg_base + job.gate_os_off), row) : 0u;
  const uint sgn_uo = (rot_out == 128u) ? fq2_sign(reinterpret_cast<device const uint*>(su_base + job.up_os_off), row) : 0u;
  const uint sgn_di = (rot_dn_in == 128u) ? fq2_sign(down_sign_in, row) : 0u;
  const float inv_r = 1.0f / fq2_root(128u);
  threadgroup float sm[128];

  for (uint m = 0u; m < job.count; ++m) {
    const uint p = pairs[job.pair_offset + m] & 0xFFFFu;
    float vg = fq2_scale(part_gu[ulong(p * 2u) * a.inner + row], cg, job.unit_g, sr_g);
    float vu = fq2_scale(part_gu[ulong(p * 2u + 1u) * a.inner + row], cu, job.unit_u, sr_u);
    if (rot_out == 128u) {
      vg = fq2_neg(fq2_fwht128(vg, sm, tid) * inv_r, sgn_go);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      vu = fq2_neg(fq2_fwht128(vu, sm, tid) * inv_r, sgn_uo);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float act_bf = hy4_fq2_swiglu(vg, vu, a.limit);
    float out_v = act_bf;
    if (rot_dn_in == 128u) {
      out_v = fq2_fwht128(fq2_neg(act_bf, sgn_di), sm, tid) * inv_r;
      if (m + 1u < job.count) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    act_rot[ulong(p) * a.inner + row] = fq2_to_half(out_v);
  }
}

#define HY4_FQ2_MOE_DN_KERNEL(NAME, CODE, ROW1) \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME( \
    device const half* act_rot [[buffer(0)]], device const Hy4Fitq2MoeJob* jobs [[buffer(1)]], \
    device const uint* pairs [[buffer(2)]], device float* part_dn [[buffer(3)]], \
    constant Hy4Fitq2MoeArgs& a [[buffer(4)]], \
    device const uchar* slab0 [[buffer(8)]], device const uchar* slab1 [[buffer(9)]], \
    device const uchar* slab2 [[buffer(10)]], device const uchar* slab3 [[buffer(11)]], \
    device const uchar* slab4 [[buffer(12)]], device const uchar* slab5 [[buffer(13)]], \
    device const uchar* slab6 [[buffer(14)]], device const uchar* slab7 [[buffer(15)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
  const uint tile_n0 = tg.x << 1, j = tg.y; \
  if ((a.width & 31u) != 0u || (tile_n0 << 4) >= a.width || j >= a.num_jobs) return; \
  const Hy4Fitq2MoeJob job = jobs[j]; \
  if (job.count == 0u) return; \
  const uint cd = (job.codes_g_u_d >> 16) & 0xFFu; \
  device const uchar* sd_base = fq2_slab((job.slabs_g_u_d >> 16) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7); \
  device const uchar* dw = sd_base + job.down_w_off; \
  threadgroup float red[8][32]; \
  const float centre = (CODE == 8u) ? 19.0f : ((CODE == 7u) ? 22.5f : fq2_centre[cd]); \
  hy4_fq2_moe_stage1_code<CODE, ROW1, false>(dw, cd, centre, act_rot, pairs, part_dn, job, a.width, a.inner, tile_n0, 0u, tid, red); \
}
HY4_FQ2_MOE_DN_KERNEL(tf_hy4_fitq2_moe_dn_r1_c8, 8u, true)
HY4_FQ2_MOE_DN_KERNEL(tf_hy4_fitq2_moe_dn_m4_c8, 8u, false)
HY4_FQ2_MOE_DN_KERNEL(tf_hy4_fitq2_moe_dn_r1_c7, 7u, true)
HY4_FQ2_MOE_DN_KERNEL(tf_hy4_fitq2_moe_dn_m4_c7, 7u, false)
HY4_FQ2_MOE_DN_KERNEL(tf_hy4_fitq2_moe_dn_r1_any, 99u, true)
HY4_FQ2_MOE_DN_KERNEL(tf_hy4_fitq2_moe_dn_m4_any, 99u, false)
#undef HY4_FQ2_MOE_DN_KERNEL

// 4B. Down Stage 2 epilogue: scale + FWHT-128 + out_signs -> FP32 pair_outputs [pairs, width].
// Grid: (width / 128, num_jobs, 1), tg 128.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_hy4_fitq2_moe_dn_epilogue(
    device const float* part_dn [[buffer(0)]], device const Hy4Fitq2MoeJob* jobs [[buffer(1)]],
    device const uint* pairs [[buffer(2)]], device float* pair_out [[buffer(3)]],
    constant Hy4Fitq2MoeArgs& a [[buffer(4)]],
    device const uchar* slab0 [[buffer(8)]], device const uchar* slab1 [[buffer(9)]],
    device const uchar* slab2 [[buffer(10)]], device const uchar* slab3 [[buffer(11)]],
    device const uchar* slab4 [[buffer(12)]], device const uchar* slab5 [[buffer(13)]],
    device const uchar* slab6 [[buffer(14)]], device const uchar* slab7 [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint first = tg.x * 128u, j = tg.y;
  if (first >= a.width || j >= a.num_jobs) return;
  const Hy4Fitq2MoeJob job = jobs[j];
  if (job.count == 0u) return;

  const uint cd = (job.codes_g_u_d >> 16) & 0xFFu;
  const uint rot_out = (job.rot_in_out >> 16) & 0xFFFFu;
  device const uchar* sd_base = fq2_slab((job.slabs_g_u_d >> 16) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7);
  const uint col = first + tid;
  const float sr_d = reinterpret_cast<device const float*>(sd_base + job.down_s_off)[col];
  const uint sgn_do = (rot_out == 128u) ? fq2_sign(reinterpret_cast<device const uint*>(sd_base + job.down_os_off), col) : 0u;
  const float inv_r = 1.0f / fq2_root(128u);
  threadgroup float sm[128];

  for (uint m = 0u; m < job.count; ++m) {
    const uint p = pairs[job.pair_offset + m] & 0xFFFFu;
    float vd = fq2_scale(part_dn[ulong(p) * a.width + col], cd, job.unit_d, sr_d);
    if (rot_out == 128u) {
      vd = fq2_neg(fq2_fwht128(vd, sm, tid) * inv_r, sgn_do);
      if (m + 1u < job.count) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    pair_out[ulong(p) * a.width + col] = vd;
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
inline void hy4_nax_fq2_stage16_h(threadgroup half* dst, uint4 q4, half hc) {
  threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
  d4[0] = half4(as_type<uchar4>(q4.x)) - hc;
  d4[1] = half4(as_type<uchar4>(q4.y)) - hc;
  d4[2] = half4(as_type<uchar4>(q4.z)) - hc;
  d4[3] = half4(as_type<uchar4>(q4.w)) - hc;
}

// 5. Double-buffered half-SMEM Metal 4 NAX 16x64x32 / 32x64x32 grouped MoE Stage 1 (prefill).
template <uint Code, bool IsGu>
inline void hy4_nax_fq2_moe_part_code(
    device const uchar* wb, uint code, float centre, device const half* x_in,
    device const uint* pairs, device float* part_out, Hy4Fitq2MoeJob job,
    uint n_dim, uint k_dim, uint n0, uint which, uint tid,
    threadgroup half (&sm_x)[2][32 * 32], threadgroup half (&sm_w)[2][64 * 32],
    threadgroup uint (&tg_r)[32], threadgroup uint (&tg_p)[32]) {
  using namespace mpp::tensor_ops;
  const half hc = half(centre);
  const uint groups = k_dim >> 5;
  const uint col_half = tid >> 6;
  const uint tile_n = (n0 >> 4) + ((tid >> 4) & 3u);
  const uint wrow = tid & 63u;
  const uint rn = tid & 15u;
  const uint half_base = tid & 16u;
  const ulong n_tiles = n_dim >> 4;

  const uint c7_b0 = (rn == 0u) ? 618u : (40u * rn - 22u);
  const uint c7_j0 = c7_b0 >> 5, c7_r0 = c7_b0 & 31u, c7_r0_inv = 32u - c7_r0;
  const uint c7_j1 = (c7_j0 == 19u) ? 0u : (c7_j0 + 1u);
  const uint c7_j2 = (c7_j1 == 19u) ? 0u : (c7_j1 + 1u);
  const ushort sh0_lo = ushort(half_base | (c7_j0 & 15u)), sh0_hi = ushort(half_base | (c7_j0 & 3u));
  const ushort sh1_lo = ushort(half_base | (c7_j1 & 15u)), sh1_hi = ushort(half_base | (c7_j1 & 3u));
  const ushort sh2_lo = ushort(half_base | (c7_j2 & 15u)), sh2_hi = ushort(half_base | (c7_j2 & 3u));
  const bool lo0 = c7_j0 < 16u, lo1 = c7_j1 < 16u, lo2 = c7_j2 < 16u;

  if (job.count <= 16u) {
    constexpr auto desc16 = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc16, execution_simdgroups<4>> op16;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tx0(sm_x[0], dextents<int32_t, 2>(32, 16));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tx1(sm_x[1], dextents<int32_t, 2>(32, 16));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tw0(sm_w[0], dextents<int32_t, 2>(32, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tw1(sm_w[1], dextents<int32_t, 2>(32, 64));
    const uint nm = job.count;
    const uint xr = tid >> 3, xc = (tid & 7u) << 2;
    if (tid < nm) {
      const uint pk = pairs[job.pair_offset + tid];
      tg_r[tid] = IsGu ? (pk >> 16) : (pk & 0xFFFFu);
      tg_p[tid] = pk & 0xFFFFu;
    }
    if (xr >= nm) {
      *reinterpret_cast<threadgroup half4*>(sm_x[0] + xr * 32u + xc) = half4(0);
      *reinterpret_cast<threadgroup half4*>(sm_x[1] + xr * 32u + xc) = half4(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto acc = op16.template get_destination_cooperative_tensor<decltype(tx0), decltype(tw0), float>();
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    device const half* x_row = (xr < nm) ? (x_in + ulong(tg_r[xr]) * k_dim + xc) : nullptr;
    if (xr < nm) {
      *reinterpret_cast<threadgroup half4*>(sm_x[0] + xr * 32u + xc) = *reinterpret_cast<const device half4*>(x_row);
    }
    {
      uint4 q0;
      if (Code == 8u) {
        const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(col_half) * n_tiles + tile_n) * 24u;
        q0 = fq2_decode_c8_words(gt[rn], (rn < 8u) ? gt[16u + rn] : 0u, rn, half_base);
      } else if (Code == 7u) {
        const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(col_half) * n_tiles + tile_n) * 20u;
        q0 = fq2_decode_c7_words(
            gt[rn], (rn < 4u) ? gt[16u + rn] : 0u,
            sh0_lo, sh0_hi, lo0, sh1_lo, sh1_hi, lo1, sh2_lo, sh2_hi, lo2, c7_r0, c7_r0_inv);
      } else {
        q0 = fq2_load_row16_any(wb, code, n_dim, k_dim, col_half, tile_n, tid);
      }
      hy4_nax_fq2_stage16_h(sm_w[0] + wrow * 32u + col_half * 16u, q0, hc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = 0u; g < groups; ++g) {
      const uint nxt = (g & 1u) ^ 1u;
      if (g + 1u < groups) {
        const uint gn = g + 1u;
        if (xr < nm) {
          *reinterpret_cast<threadgroup half4*>(sm_x[nxt] + xr * 32u + xc) =
              *reinterpret_cast<const device half4*>(x_row + gn * 32u);
        }
        const uint tkn = 2u * gn + col_half;
        uint4 qn;
        if (Code == 8u) {
          const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(tkn) * n_tiles + tile_n) * 24u;
          qn = fq2_decode_c8_words(gt[rn], (rn < 8u) ? gt[16u + rn] : 0u, rn, half_base);
        } else if (Code == 7u) {
          const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(tkn) * n_tiles + tile_n) * 20u;
          qn = fq2_decode_c7_words(
              gt[rn], (rn < 4u) ? gt[16u + rn] : 0u,
              sh0_lo, sh0_hi, lo0, sh1_lo, sh1_hi, lo1, sh2_lo, sh2_hi, lo2, c7_r0, c7_r0_inv);
        } else {
          qn = fq2_load_row16_any(wb, code, n_dim, k_dim, tkn, tile_n, tid);
        }
        hy4_nax_fq2_stage16_h(sm_w[nxt] + wrow * 32u + col_half * 16u, qn, hc);
      }
      if ((g & 1u) == 0u) op16.run(tx0, tw0, acc); else op16.run(tx1, tw1, acc);
      if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        auto idx = acc.get_multidimensional_index(i);
        const uint r = uint(idx[1]), cc = n0 + uint(idx[0]);
        if (r < nm && cc < n_dim) {
          const ulong row_i = IsGu ? ulong(tg_p[r] * 2u + which) : ulong(tg_p[r]);
          part_out[row_i * n_dim + cc] = acc[i];
        }
      }
    }
    return;
  }

  constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tx0(sm_x[0], dextents<int32_t, 2>(32, 32));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tx1(sm_x[1], dextents<int32_t, 2>(32, 32));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tw0(sm_w[0], dextents<int32_t, 2>(32, 64));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tw1(sm_w[1], dextents<int32_t, 2>(32, 64));
  const uint xr = tid >> 2, xc = (tid & 3u) << 3;

  for (uint m0 = 0u; m0 < job.count; m0 += 32u) {
    const uint nm = min(32u, job.count - m0);
    if (tid < nm) {
      const uint pk = pairs[job.pair_offset + m0 + tid];
      tg_r[tid] = IsGu ? (pk >> 16) : (pk & 0xFFFFu);
      tg_p[tid] = pk & 0xFFFFu;
    }
    if (xr >= nm) {
      *reinterpret_cast<threadgroup uint4*>(sm_x[0] + xr * 32u + xc) = uint4(0u);
      *reinterpret_cast<threadgroup uint4*>(sm_x[1] + xr * 32u + xc) = uint4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tw0), float>();
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    device const half* x_row = (xr < nm) ? (x_in + ulong(tg_r[xr]) * k_dim + xc) : nullptr;
    if (xr < nm) {
      *reinterpret_cast<threadgroup uint4*>(sm_x[0] + xr * 32u + xc) = *reinterpret_cast<const device uint4*>(x_row);
    }
    {
      uint4 q0;
      if (Code == 8u) {
        const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(col_half) * n_tiles + tile_n) * 24u;
        q0 = fq2_decode_c8_words(gt[rn], (rn < 8u) ? gt[16u + rn] : 0u, rn, half_base);
      } else if (Code == 7u) {
        const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(col_half) * n_tiles + tile_n) * 20u;
        q0 = fq2_decode_c7_words(
            gt[rn], (rn < 4u) ? gt[16u + rn] : 0u,
            sh0_lo, sh0_hi, lo0, sh1_lo, sh1_hi, lo1, sh2_lo, sh2_hi, lo2, c7_r0, c7_r0_inv);
      } else {
        q0 = fq2_load_row16_any(wb, code, n_dim, k_dim, col_half, tile_n, tid);
      }
      hy4_nax_fq2_stage16_h(sm_w[0] + wrow * 32u + col_half * 16u, q0, hc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = 0u; g < groups; ++g) {
      const uint nxt = (g & 1u) ^ 1u;
      if (g + 1u < groups) {
        const uint gn = g + 1u;
        if (xr < nm) {
          *reinterpret_cast<threadgroup uint4*>(sm_x[nxt] + xr * 32u + xc) =
              *reinterpret_cast<const device uint4*>(x_row + gn * 32u);
        }
        const uint tkn = 2u * gn + col_half;
        uint4 qn;
        if (Code == 8u) {
          const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(tkn) * n_tiles + tile_n) * 24u;
          qn = fq2_decode_c8_words(gt[rn], (rn < 8u) ? gt[16u + rn] : 0u, rn, half_base);
        } else if (Code == 7u) {
          const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(tkn) * n_tiles + tile_n) * 20u;
          qn = fq2_decode_c7_words(
              gt[rn], (rn < 4u) ? gt[16u + rn] : 0u,
              sh0_lo, sh0_hi, lo0, sh1_lo, sh1_hi, lo1, sh2_lo, sh2_hi, lo2, c7_r0, c7_r0_inv);
        } else {
          qn = fq2_load_row16_any(wb, code, n_dim, k_dim, tkn, tile_n, tid);
        }
        hy4_nax_fq2_stage16_h(sm_w[nxt] + wrow * 32u + col_half * 16u, qn, hc);
      }
      if ((g & 1u) == 0u) op.run(tx0, tw0, acc); else op.run(tx1, tw1, acc);
      if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        auto idx = acc.get_multidimensional_index(i);
        const uint r = uint(idx[1]), cc = n0 + uint(idx[0]);
        if (r < nm && cc < n_dim) {
          const ulong row_i = IsGu ? ulong(tg_p[r] * 2u + which) : ulong(tg_p[r]);
          part_out[row_i * n_dim + cc] = acc[i];
        }
      }
    }
    if (m0 + 32u < job.count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#define HY4_NAX_FQ2_MOE_GU_KERNEL(NAME, CODE) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    device const half* x_rot [[buffer(0)]], device const Hy4Fitq2MoeJob* jobs [[buffer(1)]], \
    device const uint* pairs [[buffer(2)]], device float* part_gu [[buffer(3)]], \
    constant Hy4Fitq2MoeArgs& a [[buffer(4)]], \
    device const uchar* slab0 [[buffer(8)]], device const uchar* slab1 [[buffer(9)]], \
    device const uchar* slab2 [[buffer(10)]], device const uchar* slab3 [[buffer(11)]], \
    device const uchar* slab4 [[buffer(12)]], device const uchar* slab5 [[buffer(13)]], \
    device const uchar* slab6 [[buffer(14)]], device const uchar* slab7 [[buffer(15)]], \
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
  const uint n0 = tg.x * 64u, j = tg.y, which = tg.z; \
  if (n0 >= a.inner || j >= a.num_jobs || which > 1u || (a.width & 31u) != 0u) return; \
  const Hy4Fitq2MoeJob job = jobs[j]; \
  if (job.count == 0u) return; \
  const uint code = (which == 0u) ? (job.codes_g_u_d & 0xFFu) : ((job.codes_g_u_d >> 8) & 0xFFu); \
  const uint slab = (which == 0u) ? (job.slabs_g_u_d & 0xFFu) : ((job.slabs_g_u_d >> 8) & 0xFFu); \
  const ulong w_off = (which == 0u) ? job.gate_w_off : job.up_w_off; \
  device const uchar* wb = fq2_slab(slab, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + w_off; \
  alignas(16) threadgroup half sm_x[2][32 * 32]; \
  alignas(16) threadgroup half sm_w[2][64 * 32]; \
  threadgroup uint tg_r[32], tg_p[32]; \
  const float centre = (CODE == 8u) ? 19.0f : ((CODE == 7u) ? 22.5f : fq2_centre[code]); \
  hy4_nax_fq2_moe_part_code<CODE, true>(wb, code, centre, x_rot, pairs, part_gu, job, a.inner, a.width, n0, which, tid, sm_x, sm_w, tg_r, tg_p); \
}
#define HY4_NAX_FQ2_MOE_DN_KERNEL(NAME, CODE) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    device const half* act_rot [[buffer(0)]], device const Hy4Fitq2MoeJob* jobs [[buffer(1)]], \
    device const uint* pairs [[buffer(2)]], device float* part_dn [[buffer(3)]], \
    constant Hy4Fitq2MoeArgs& a [[buffer(4)]], \
    device const uchar* slab0 [[buffer(8)]], device const uchar* slab1 [[buffer(9)]], \
    device const uchar* slab2 [[buffer(10)]], device const uchar* slab3 [[buffer(11)]], \
    device const uchar* slab4 [[buffer(12)]], device const uchar* slab5 [[buffer(13)]], \
    device const uchar* slab6 [[buffer(14)]], device const uchar* slab7 [[buffer(15)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
  const uint n0 = tg.x * 64u, j = tg.y; \
  if (n0 >= a.width || j >= a.num_jobs || (a.inner & 31u) != 0u) return; \
  const Hy4Fitq2MoeJob job = jobs[j]; \
  if (job.count == 0u) return; \
  const uint cd = (job.codes_g_u_d >> 16) & 0xFFu; \
  device const uchar* sd_base = fq2_slab((job.slabs_g_u_d >> 16) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7); \
  device const uchar* dw = sd_base + job.down_w_off; \
  alignas(16) threadgroup half sm_x[2][32 * 32]; \
  alignas(16) threadgroup half sm_w[2][64 * 32]; \
  threadgroup uint tg_r[32], tg_p[32]; \
  const float centre = (CODE == 8u) ? 19.0f : ((CODE == 7u) ? 22.5f : fq2_centre[cd]); \
  hy4_nax_fq2_moe_part_code<CODE, false>(dw, cd, centre, act_rot, pairs, part_dn, job, a.width, a.inner, n0, 0u, tid, sm_x, sm_w, tg_r, tg_p); \
}
HY4_NAX_FQ2_MOE_GU_KERNEL(tf_hy4_nax_fitq2_moe_gu_part_c8, 8u)
HY4_NAX_FQ2_MOE_GU_KERNEL(tf_hy4_nax_fitq2_moe_gu_part_c7, 7u)
HY4_NAX_FQ2_MOE_GU_KERNEL(tf_hy4_nax_fitq2_moe_gu_part_any, 99u)
HY4_NAX_FQ2_MOE_DN_KERNEL(tf_hy4_nax_fitq2_moe_dn_part_c8, 8u)
HY4_NAX_FQ2_MOE_DN_KERNEL(tf_hy4_nax_fitq2_moe_dn_part_c7, 7u)
HY4_NAX_FQ2_MOE_DN_KERNEL(tf_hy4_nax_fitq2_moe_dn_part_any, 99u)
#undef HY4_NAX_FQ2_MOE_GU_KERNEL
#undef HY4_NAX_FQ2_MOE_DN_KERNEL
#endif
