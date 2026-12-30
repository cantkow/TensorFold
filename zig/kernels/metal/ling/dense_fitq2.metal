// Ling-3.3 FITQ 2.0 dense Metal 3.2/4 NAX kernels (zero-copy mmap, fused fq6 decode, Split-K, NAX prefill).
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct LingFitq2DenseRotArgs { uint rows, K, rot_in, x_stride; };
struct LingFitq2DenseArgs {
    uint rows, K, N, x_stride, y_stride, code, rot_in, rot_out;
    float unit;
    uint k_splits, pad0, pad1;
};
static_assert(sizeof(LingFitq2DenseRotArgs) == 16, "LingFitq2DenseRotArgs ABI size mismatch");
static_assert(sizeof(LingFitq2DenseArgs) == 48, "LingFitq2DenseArgs ABI size mismatch");

// Exact FITQ 2.0 code tables for enum indices 0..14 (trellis) and 15 (plain8).
constant uint lfd_words[15] = {4u, 6u, 8u, 10u, 12u, 14u, 16u, 20u, 24u, 28u, 32u, 36u, 40u, 44u, 48u};
constant uint lfd_wc[15] = {4u, 6u, 8u, 10u, 12u, 14u, 16u, 20u, 16u, 12u, 16u, 20u, 16u, 12u, 16u};
constant uint lfd_ks[15] = {8u, 12u, 8u, 10u, 12u, 7u, 8u, 10u, 8u, 6u, 8u, 10u, 8u, 6u, 8u};
constant uint lfd_fbits[15] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 1u, 2u, 2u, 2u, 3u, 4u, 4u};
constant uint lfd_sc[15] = {1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 4u, 3u, 3u};
constant uint lfd_delta[15] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 8u, 4u, 4u, 4u, 7u, 4u, 4u};
constant float lfd_centre[16] = {
    1.5f, 1.0f, 7.5f, 15.0f, 15.0f, 15.0f, 22.5f, 22.5f,
    19.0f, 21.0f, 28.5f, 28.5f, 114.5f, 97.5f, 120.0f, 128.0f
};
constant uint lfd_k0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constant uint lfd_k1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

inline uint lfd_sign(const device uint* signs, uint i) { return (signs[i >> 5] >> (i & 31u)) & 1u; }
inline float lfd_neg(float x, uint s) { return as_type<float>(as_type<uint>(x) ^ (s << 31)); }
inline half lfd_to_half(float v) { return half(clamp(v, -65504.0f, 65504.0f)); }
inline uint lfd_nib(uint u) { return (u & 0x0F0F0F0Fu) + ((u >> 4) & 0x0F0F0F0Fu); }
inline float lfd_scale(float acc, uint code, float unit, float s_row) {
    return (code == 15u) ? (acc * s_row) : ((acc * unit) * s_row);
}
inline float lfd_root(uint b) {
    return (b == 128u) ? as_type<float>(0x413504F3u)
                       : ((b == 256u) ? 16.0f : ((b == 512u) ? as_type<float>(0x41B504F3u) : 1.0f));
}
inline uint4 lfd_load_u32x4(const device uchar* p) { return *reinterpret_cast<const device packed_uint4*>(p); }

// Fast 128-point Sylvester FWHT across 128 threads (5 simd-shuffle stages + 3 TG barriers).
inline float lfd_fwht128(float v, threadgroup float* sm, uint tid) {
    _Pragma("clang loop unroll(full)") for (uint h = 1u; h < 32u; h <<= 1) {
        const float mate = simd_shuffle_xor(v, ushort(h));
        v = ((tid & h) == 0u) ? (v + mate) : (mate - v);
    }
    sm[tid] = v; threadgroup_barrier(mem_flags::mem_threadgroup);
    const float m32 = sm[tid ^ 32u];
    v = ((tid & 32u) == 0u) ? (v + m32) : (m32 - v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sm[tid] = v; threadgroup_barrier(mem_flags::mem_threadgroup);
    const float m64 = sm[tid ^ 64u];
    return ((tid & 64u) == 0u) ? (v + m64) : (m64 - v);
}

inline void lfd_fwht_gen(threadgroup float* x, uint b, uint tid) {
    for (uint h = 1u; h < b; h <<= 1) {
        for (uint p = tid; p < (b >> 1); p += 128u) {
            const uint j = 2u * h * (p / h) + (p % h);
            const float a = x[j], c = x[j + h];
            x[j] = a + c; x[j + h] = a - c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline uint lfd_win_dev(const device uint* tile, uint wc, uint end) {
    const uint nbits = wc << 5;
    const uint b = (end >= 32u) ? (end - 32u) : (end + nbits - 32u);
    const uint j = b >> 5;
    const uint r = b & 31u;
    const uint a = tile[j];
    if (r == 0u) return a;
    const uint j1 = (j + 1u == wc) ? 0u : (j + 1u);
    return (a << r) | (tile[j1] >> (32u - r));
}

inline uint lfd_fine_dev(const device uint* fine, uint t, uint fbits) {
    if (fbits == 1u) return (fine[t >> 3] >> (t & 7u)) & 0x01010101u;
    if (fbits == 2u) return (fine[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
    if (fbits == 4u) return (fine[t >> 1] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
    const uint g = 3u * (t >> 3), u0 = fine[g], u1 = fine[g + 1u], u2 = fine[g + 2u];
    switch (t & 7u) {
        case 0u: return u0 & 0x07070707u; case 1u: return (u0 >> 3) & 0x07070707u;
        case 2u: return u1 & 0x07070707u; case 3u: return (u1 >> 3) & 0x07070707u;
        case 4u: return u2 & 0x07070707u; case 5u: return (u2 >> 3) & 0x07070707u;
        case 6u: return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
        default: return ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
    }
}

inline uint4 lfd_decode_rare(const device uint* tile, uint code, uint rn) {
    const uint wc = lfd_wc[code], ks = lfd_ks[code];
    if (code >= 5u) {
        const uint fbits = lfd_fbits[code], sc = lfd_sc[code], delta = lfd_delta[code];
        const bool mask24 = (code == 9u || code == 13u);
        const bool is_q2 = (code == 5u || code == 8u || code == 9u);
        const bool is_q4 = (code == 14u);
        const device uint* fine = tile + wc;
        uint o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u;
        _Pragma("clang loop unroll(full)") for (uint s = 0u; s < 4u; ++s) {
            const uint t = 4u * rn + s;
            uint x = lfd_win_dev(tile, wc, (t + 1u) * ks);
            if (mask24) x &= 0x00FFFFFFu;
            uint c = lfd_nib(x * lfd_k0[t & 3u]);
            if (!is_q2) {
                const uint b = x * lfd_k1[t & 3u];
                c += is_q4 ? lfd_nib(b) : (b & 0x0F0F0F0Fu);
            }
            const uint v = (fbits != 0u) ? (sc * c + delta * lfd_fine_dev(fine, t, fbits)) : c;
            if (s == 0u) o0 = v; else if (s == 1u) o1 = v; else if (s == 2u) o2 = v; else o3 = v;
        }
        return uint4(o0, o1, o2, o3);
    }
    if (code <= 1u) {
        const uint t = rn;
        const uint a = lfd_win_dev(tile, wc, (t + 1u) * ks) * lfd_k0[t & 3u];
        const uint u = (code == 0u) ? a : (a - ((a >> 1) & 0x55555555u));
        return uint4(u & 0x03030303u, (u >> 2) & 0x03030303u, (u >> 4) & 0x03030303u, (u >> 6) & 0x03030303u);
    }
    const uint t0 = 2u * rn, t1 = t0 + 1u;
    const uint x0 = lfd_win_dev(tile, wc, (t0 + 1u) * ks), a0 = x0 * lfd_k0[t0 & 3u];
    const uint x1 = lfd_win_dev(tile, wc, (t1 + 1u) * ks), a1 = x1 * lfd_k0[t1 & 3u];
    return uint4(
        (code == 2u) ? (a0 & 0x0F0F0F0Fu) : lfd_nib(a0),
        (code == 2u) ? ((a0 >> 4) & 0x0F0F0F0Fu) : lfd_nib(x0 * lfd_k1[t0 & 3u]),
        (code == 2u) ? (a1 & 0x0F0F0F0Fu) : lfd_nib(a1),
        (code == 2u) ? ((a1 >> 4) & 0x0F0F0F0Fu) : lfd_nib(x1 * lfd_k1[t1 & 3u]));
}

// Specialized zero-branch fq4 (code 10: wc=16, ks=8, fbits=2, sc=1, delta=4, W=32) decoder.
inline uint4 lfd_decode_fq4_words(uint w_cur, uint f0, uint rn, uint half_base) {
    const uint w_prv = simd_shuffle(w_cur, ushort(half_base | ((rn + 15u) & 15u)));
    const uint x0 = (w_prv << 8) | (w_cur >> 24), x1 = (w_prv << 16) | (w_cur >> 16), x2 = (w_prv << 24) | (w_cur >> 8);
    const uint c0 = lfd_nib(x0 * lfd_k0[0]) + ((x0 * lfd_k1[0]) & 0x0F0F0F0Fu);
    const uint c1 = lfd_nib(x1 * lfd_k0[1]) + ((x1 * lfd_k1[1]) & 0x0F0F0F0Fu);
    const uint c2 = lfd_nib(x2 * lfd_k0[2]) + ((x2 * lfd_k1[2]) & 0x0F0F0F0Fu);
    const uint c3 = lfd_nib(w_cur * lfd_k0[3]) + ((w_cur * lfd_k1[3]) & 0x0F0F0F0Fu);
    return uint4(c0 + ((f0 & 0x03030303u) << 2), c1 + (((f0 >> 2) & 0x03030303u) << 2),
                 c2 + (((f0 >> 4) & 0x03030303u) << 2), c3 + (((f0 >> 6) & 0x03030303u) << 2));
}
inline uint4 lfd_load_fq4(const device uchar* w_base, uint n_dim, uint tk, uint tile_n, uint tid) {
    const uint rn = tid & 15u, half_base = tid & 16u;
    const device uint* gt = reinterpret_cast<const device uint*>(w_base) + (ulong(tk) * (n_dim >> 4) + tile_n) * 32u;
    return lfd_decode_fq4_words(gt[rn], gt[16u + rn], rn, half_base);
}

// Specialized zero-branch fq6 (code 14) decoder.
inline uint4 lfd_decode_fq6_words(uint w_cur, uint f0, uint f1, uint rn, uint half_base) {
    const uint w_prv = simd_shuffle(w_cur, ushort(half_base | ((rn + 15u) & 15u)));
    const uint x0 = (w_prv << 8) | (w_cur >> 24), x1 = (w_prv << 16) | (w_cur >> 16), x2 = (w_prv << 24) | (w_cur >> 8);
    const uint c0 = lfd_nib(x0 * lfd_k0[0]) + lfd_nib(x0 * lfd_k1[0]);
    const uint c1 = lfd_nib(x1 * lfd_k0[1]) + lfd_nib(x1 * lfd_k1[1]);
    const uint c2 = lfd_nib(x2 * lfd_k0[2]) + lfd_nib(x2 * lfd_k1[2]);
    const uint c3 = lfd_nib(w_cur * lfd_k0[3]) + lfd_nib(w_cur * lfd_k1[3]);
    return uint4(3u * c0 + ((f0 & 0x0F0F0F0Fu) << 2), 3u * c1 + (((f0 >> 4) & 0x0F0F0F0Fu) << 2),
                 3u * c2 + ((f1 & 0x0F0F0F0Fu) << 2), 3u * c3 + (((f1 >> 4) & 0x0F0F0F0Fu) << 2));
}
inline uint4 lfd_load_fq6(const device uchar* w_base, uint n_dim, uint tk, uint tile_n, uint tid) {
    const uint rn = tid & 15u, half_base = tid & 16u;
    const device uint* gt = reinterpret_cast<const device uint*>(w_base) + (ulong(tk) * (n_dim >> 4) + tile_n) * 48u;
    const uint2 f = *reinterpret_cast<const device uint2*>(gt + 16u + 2u * rn);
    return lfd_decode_fq6_words(gt[rn], f.x, f.y, rn, half_base);
}
inline uint4 lfd_load_row16_fast(
    const device uchar* w_base, uint code, uint n_dim, uint k_dim, uint tk, uint tile_n, uint tid
) {
    const uint rn = tid & 15u;
    if (code == 15u) return lfd_load_u32x4(w_base + ulong((tile_n << 4) + rn) * k_dim + ulong(tk) * 16u);
    if (code == 14u) return lfd_load_fq6(w_base, n_dim, tk, tile_n, tid);
    if (code == 10u) return lfd_load_fq4(w_base, n_dim, tk, tile_n, tid);
    const device uint* gt = reinterpret_cast<const device uint*>(w_base) + (ulong(tk) * (n_dim >> 4) + tile_n) * lfd_words[code];
    return lfd_decode_rare(gt, code, rn);
}

inline float lfd_dot16_h(half4 q0, half4 q1, half4 q2, half4 q3, device const half* xp, float acc) {
    const device half4* x4 = reinterpret_cast<const device half4*>(xp);
    const float4 s = fma(float4(q3), float4(x4[3]), fma(float4(q2), float4(x4[2]), fma(float4(q1), float4(x4[1]), float4(q0) * float4(x4[0]))));
    return acc + ((s.x + s.y) + (s.z + s.w));
}
inline float lfd_dot16_tg_h(half4 q0, half4 q1, half4 q2, half4 q3, const threadgroup half* xp, float acc) {
    const threadgroup half4* x4 = reinterpret_cast<const threadgroup half4*>(xp);
    const float4 s = fma(float4(q3), float4(x4[3]), fma(float4(q2), float4(x4[2]), fma(float4(q1), float4(x4[1]), float4(q0) * float4(x4[0]))));
    return acc + ((s.x + s.y) + (s.z + s.w));
}

// 1. Input rotation: BF16 -> FP16 (sign_in + FWHT / sqrt(rot_in)); grid (K / rot_in, rows, 1), tg 128.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_fitq2_dense_rot_in_bf16(
    device const bfloat* x [[buffer(0)]], device const uint* signs [[buffer(1)]],
    device half* y [[buffer(2)]], constant LingFitq2DenseRotArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    if (tg.y >= a.rows || a.K == 0u || a.rot_in == 0u || (a.K % a.rot_in) != 0u) return;
    const uint col = tg.x * a.rot_in;
    if (col >= a.K) return;
    const ulong x_off = ulong(tg.y) * a.x_stride + col;
    const ulong y_off = ulong(tg.y) * a.K + col;
    if (a.rot_in == 128u) {
        threadgroup float sm[128];
        const float v = lfd_neg(float(x[x_off + tid]), lfd_sign(signs, col + tid));
        y[y_off + tid] = lfd_to_half(lfd_fwht128(v, sm, tid) / lfd_root(128u));
        return;
    }
    if (a.rot_in == 1u) {
        if (tid == 0u) y[y_off] = lfd_to_half(float(x[x_off]));
        return;
    }
    threadgroup float sm[512];
    const float root = lfd_root(a.rot_in);
    for (uint j = tid; j < a.rot_in; j += 128u) {
        sm[j] = lfd_neg(float(x[x_off + j]), lfd_sign(signs, col + j));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    lfd_fwht_gen(sm, a.rot_in, tid);
    for (uint j = tid; j < a.rot_in; j += 128u) y[y_off + j] = lfd_to_half(sm[j] / root);
}

inline void lfd_rot_6rows_smem(
    device const bfloat* x_bf16, device const uint* sign_in, ulong xs, uint r0, uint nm, uint col,
    uint k_lane, uint lt, float inv_r, threadgroup half (&sm_x)[6][128], threadgroup float (&sm_fw)[2][128]
) {
    const uint si = lfd_sign(sign_in, col + lt);
    const uint rr0 = (k_lane == 0u) ? r0 : (r0 + min(1u, nm - 1u));
    const float rv0 = lfd_fwht128(lfd_neg(float(x_bf16[ulong(rr0) * xs + col + lt]), si), sm_fw[k_lane], lt) * inv_r;
    if (k_lane == 0u || nm > 1u) sm_x[k_lane][lt] = lfd_to_half(rv0);
    if (nm > 2u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint rr2 = (k_lane == 0u) ? (r0 + 2u) : (r0 + min(3u, nm - 1u));
        const float rv2 = lfd_fwht128(lfd_neg(float(x_bf16[ulong(rr2) * xs + col + lt]), si), sm_fw[k_lane], lt) * inv_r;
        if (k_lane == 0u || nm > 3u) sm_x[2u + k_lane][lt] = lfd_to_half(rv2);
    }
    if (nm > 4u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint rr4 = (k_lane == 0u) ? (r0 + 4u) : (r0 + min(5u, nm - 1u));
        const float rv4 = lfd_fwht128(lfd_neg(float(x_bf16[ulong(rr4) * xs + col + lt]), si), sm_fw[k_lane], lt) * inv_r;
        if (k_lane == 0u || nm > 5u) sm_x[4u + k_lane][lt] = lfd_to_half(rv4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// 2A-fused. Single-launch zero-scratch fq6 dense decode (rot_in + 128-col walk + rot_out), rows 1..6.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_fitq2_dense_fused_fq6_bf16(
    device const uchar* w_buf [[buffer(0)]], device const float* s_row [[buffer(1)]],
    device const uint* sign_in [[buffer(2)]], device const uint* sign_out [[buffer(3)]],
    device const bfloat* x_bf16 [[buffer(4)]], device bfloat* y_out [[buffer(5)]],
    constant LingFitq2DenseArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    alignas(16) threadgroup half sm_x[6][128];
    threadgroup float sm_fw[2][128];
    const uint first = tg.x * 128u, r0 = tg.y * 6u;
    if (first >= a.N || r0 >= a.rows || a.K == 0u || (a.K & 127u) != 0u || (a.N & 127u) != 0u) return;
    const uint nm = min(6u, a.rows - r0);
    const uint k_lane = tid >> 7;
    const uint lt = tid & 127u;
    const uint tile_n = (tg.x << 3) + (lt >> 4);
    const uint rn = lt & 15u;
    const uint half_base = lt & 16u;
    const ulong n_tiles = a.N >> 4;
    const ulong k_step2 = n_tiles * 48u * 2u;
    const float inv_r = 1.0f / lfd_root(128u);
    const ulong xs = a.x_stride;
    const half hc = half(120.0h);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;

    for (uint col = 0u; col < a.K; col += 128u) {
        lfd_rot_6rows_smem(x_bf16, sign_in, xs, r0, nm, col, k_lane, lt, inv_r, sm_x, sm_fw);

        const uint tk_base = (col >> 4) + k_lane;
        const device uint* gt = reinterpret_cast<const device uint*>(w_buf) + (ulong(tk_base) * n_tiles + tile_n) * 48u;
        uint w_c = gt[rn], f0_c = gt[16u + 2u * rn], f1_c = gt[17u + 2u * rn];
        _Pragma("clang loop unroll(full)") for (uint sub = 0u; sub < 4u; ++sub) {
            const device uint* gt_n = gt + k_step2;
            uint w_n = 0u, f0_n = 0u, f1_n = 0u;
            if (sub + 1u < 4u) { w_n = gt_n[rn]; f0_n = gt_n[16u + 2u * rn]; f1_n = gt_n[17u + 2u * rn]; }
            const uint4 q4 = lfd_decode_fq6_words(w_c, f0_c, f1_c, rn, half_base);
            const half4 q0 = half4(as_type<uchar4>(q4.x)) - hc, q1 = half4(as_type<uchar4>(q4.y)) - hc;
            const half4 q2 = half4(as_type<uchar4>(q4.z)) - hc, q3 = half4(as_type<uchar4>(q4.w)) - hc;
            const uint xo = (2u * sub + k_lane) * 16u;
            a0 = lfd_dot16_tg_h(q0, q1, q2, q3, sm_x[0] + xo, a0);
            if (nm > 1u) a1 = lfd_dot16_tg_h(q0, q1, q2, q3, sm_x[1] + xo, a1);
            if (nm > 2u) a2 = lfd_dot16_tg_h(q0, q1, q2, q3, sm_x[2] + xo, a2);
            if (nm > 3u) a3 = lfd_dot16_tg_h(q0, q1, q2, q3, sm_x[3] + xo, a3);
            if (nm > 4u) a4 = lfd_dot16_tg_h(q0, q1, q2, q3, sm_x[4] + xo, a4);
            if (nm > 5u) a5 = lfd_dot16_tg_h(q0, q1, q2, q3, sm_x[5] + xo, a5);
            w_c = w_n; f0_c = f0_n; f1_c = f1_n; gt = gt_n;
        }
        if (col + 128u < a.K) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint out_col = first + lt;
    const float sr = (k_lane == 0u) ? s_row[out_col] : 0.0f;
    const uint so = (k_lane == 0u) ? lfd_sign(sign_out, out_col) : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = 0u; m < nm; ++m) {
        const float am_v = (m == 0u) ? a0 : ((m == 1u) ? a1 : ((m == 2u) ? a2 : ((m == 3u) ? a3 : ((m == 4u) ? a4 : a5))));
        if (k_lane == 1u) sm_fw[1][lt] = am_v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float v = (k_lane == 0u) ? lfd_scale(am_v + sm_fw[1][lt], 14u, a.unit, sr) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = lfd_fwht128(v, sm_fw[k_lane], lt) * inv_r;
        if (k_lane == 0u) y_out[ulong(r0 + m) * a.y_stride + out_col] = bfloat(lfd_neg(v, so));
        if (m + 1u < nm) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 2A-plain8. Single-launch zero-scratch coalesced plain8 decode (rot_in=128, rot_out=1), rows 1..6.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_fitq2_dense_fused_plain8_bf16(
    device const uchar* w_buf [[buffer(0)]], device const float* s_row [[buffer(1)]],
    device const uint* sign_in [[buffer(2)]], device const bfloat* x_bf16 [[buffer(3)]],
    device bfloat* y_out [[buffer(4)]], constant LingFitq2DenseArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    alignas(16) threadgroup half sm_x[6][128];
    threadgroup float sm_fw[2][128];
    const uint first = tg.x * 32u, r0 = tg.y * 6u;
    if (first >= a.N || r0 >= a.rows || a.K == 0u || (a.K & 127u) != 0u || (a.N & 31u) != 0u) return;
    const uint nm = min(6u, a.rows - r0);
    const uint k_lane = tid >> 7;
    const uint lt = tid & 127u;
    const uint row_local = tid >> 3;
    const uint k_sub = tid & 7u;
    const uint out_row = first + row_local;
    const float inv_r = 1.0f / lfd_root(128u);
    const ulong xs = a.x_stride;
    const half hc = half(128.0h);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
    device const uchar* wr = w_buf + ulong(out_row) * a.K + ulong(k_sub) * 16u;

    for (uint col = 0u; col < a.K; col += 128u) {
        lfd_rot_6rows_smem(x_bf16, sign_in, xs, r0, nm, col, k_lane, lt, inv_r, sm_x, sm_fw);

        const uint4 q4 = lfd_load_u32x4(wr + col);
        const half4 q0 = half4(as_type<uchar4>(q4.x)) - hc, q1 = half4(as_type<uchar4>(q4.y)) - hc;
        const half4 q2 = half4(as_type<uchar4>(q4.z)) - hc, q3 = half4(as_type<uchar4>(q4.w)) - hc;
        const uint xo = k_sub * 16u;
        a0 = lfd_dot16_tg_h(q0, q1, q2, q3, sm_x[0] + xo, a0);
        if (nm > 1u) a1 = lfd_dot16_tg_h(q0, q1, q2, q3, sm_x[1] + xo, a1);
        if (nm > 2u) a2 = lfd_dot16_tg_h(q0, q1, q2, q3, sm_x[2] + xo, a2);
        if (nm > 3u) a3 = lfd_dot16_tg_h(q0, q1, q2, q3, sm_x[3] + xo, a3);
        if (nm > 4u) a4 = lfd_dot16_tg_h(q0, q1, q2, q3, sm_x[4] + xo, a4);
        if (nm > 5u) a5 = lfd_dot16_tg_h(q0, q1, q2, q3, sm_x[5] + xo, a5);
        if (col + 128u < a.K) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float sr = (k_sub == 0u) ? s_row[out_row] : 0.0f;
    for (uint m = 0u; m < nm; ++m) {
        float v = (m == 0u) ? a0 : ((m == 1u) ? a1 : ((m == 2u) ? a2 : ((m == 3u) ? a3 : ((m == 4u) ? a4 : a5))));
        v += simd_shuffle_xor(v, ushort(1));
        v += simd_shuffle_xor(v, ushort(2));
        v += simd_shuffle_xor(v, ushort(4));
        if (k_sub == 0u) y_out[ulong(r0 + m) * a.y_stride + out_row] = bfloat(v * sr);
    }
}

// 2B. Dense FITQ 2.0 Split-K Stage 1 (generic + prefetched fq6): 32x8 coalesced (256 thr), 6-row tiles.
template <bool IsFq6>
inline void lfd_splitk_impl(
    device const uchar* w_buf, device const half* x_rot,
    device float* partials, constant LingFitq2DenseArgs& a, uint3 tg, uint tid, threadgroup float (&red)[8][32]
) {
    const uint s = tg.y, r0 = tg.z * 6u;
    if (a.code > 15u || (a.N & 31u) != 0u || (tg.x << 5) >= a.N || s >= a.k_splits || r0 >= a.rows) return;
    const uint nm = min(6u, a.rows - r0);
    const uint k_tiles = a.K >> 4;
    const uint per_s = (k_tiles + a.k_splits - 1u) / a.k_splits;
    const uint tk0 = s * per_s;
    const uint tk1 = min(k_tiles, tk0 + per_s);
    const uint k_lane = tid >> 5;
    const uint lane = tid & 31u;
    const uint n_sub = lane >> 4;
    const uint local_r = lane & 15u;
    const uint tile_n = (tg.x << 1) + n_sub;
    const uint out_row = (tg.x << 5) + lane;
    const uint half_base = tid & 16u;
    const half hc = IsFq6 ? half(120.0h) : half(lfd_centre[a.code]);
    const ulong n_tiles = a.N >> 4;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
    const ulong xs = a.x_stride;
    device const half* xb = x_rot + ulong(r0) * xs;
    if (IsFq6) {
        const ulong k_step = n_tiles * 48u * 8u;
        const uint tk_start = tk0 + k_lane;
        const device uint* gt = reinterpret_cast<const device uint*>(w_buf) + (ulong(tk_start) * n_tiles + tile_n) * 48u;
        uint w_c = 0u, f0_c = 0u, f1_c = 0u;
        if (tk_start < tk1) { w_c = gt[local_r]; f0_c = gt[16u + 2u * local_r]; f1_c = gt[17u + 2u * local_r]; }
        for (uint tk = tk_start; tk < tk1; tk += 8u) {
            const device uint* gt_n = gt + k_step;
            uint w_n = 0u, f0_n = 0u, f1_n = 0u;
            if (tk + 8u < tk1) { w_n = gt_n[local_r]; f0_n = gt_n[16u + 2u * local_r]; f1_n = gt_n[17u + 2u * local_r]; }
            const uint4 q4 = lfd_decode_fq6_words(w_c, f0_c, f1_c, local_r, half_base);
            const half4 q0 = half4(as_type<uchar4>(q4.x)) - hc, q1 = half4(as_type<uchar4>(q4.y)) - hc;
            const half4 q2 = half4(as_type<uchar4>(q4.z)) - hc, q3 = half4(as_type<uchar4>(q4.w)) - hc;
            const ulong ko = ulong(tk) * 16u;
            a0 = lfd_dot16_h(q0, q1, q2, q3, xb + ko, a0);
            if (nm > 1u) a1 = lfd_dot16_h(q0, q1, q2, q3, xb + xs + ko, a1);
            if (nm > 2u) a2 = lfd_dot16_h(q0, q1, q2, q3, xb + 2u * xs + ko, a2);
            if (nm > 3u) a3 = lfd_dot16_h(q0, q1, q2, q3, xb + 3u * xs + ko, a3);
            if (nm > 4u) a4 = lfd_dot16_h(q0, q1, q2, q3, xb + 4u * xs + ko, a4);
            if (nm > 5u) a5 = lfd_dot16_h(q0, q1, q2, q3, xb + 5u * xs + ko, a5);
            w_c = w_n; f0_c = f0_n; f1_c = f1_n; gt = gt_n;
        }
    } else {
        for (uint tk = tk0 + k_lane; tk < tk1; tk += 8u) {
            const uint4 q4 = lfd_load_row16_fast(w_buf, a.code, a.N, a.K, tk, tile_n, tid);
            const half4 q0 = half4(as_type<uchar4>(q4.x)) - hc, q1 = half4(as_type<uchar4>(q4.y)) - hc;
            const half4 q2 = half4(as_type<uchar4>(q4.z)) - hc, q3 = half4(as_type<uchar4>(q4.w)) - hc;
            const ulong ko = ulong(tk) * 16u;
            a0 = lfd_dot16_h(q0, q1, q2, q3, xb + ko, a0);
            if (nm > 1u) a1 = lfd_dot16_h(q0, q1, q2, q3, xb + xs + ko, a1);
            if (nm > 2u) a2 = lfd_dot16_h(q0, q1, q2, q3, xb + 2u * xs + ko, a2);
            if (nm > 3u) a3 = lfd_dot16_h(q0, q1, q2, q3, xb + 3u * xs + ko, a3);
            if (nm > 4u) a4 = lfd_dot16_h(q0, q1, q2, q3, xb + 4u * xs + ko, a4);
            if (nm > 5u) a5 = lfd_dot16_h(q0, q1, q2, q3, xb + 5u * xs + ko, a5);
        }
    }
    for (uint m = 0u; m < nm; ++m) {
        const float v = (m == 0u) ? a0 : ((m == 1u) ? a1 : ((m == 2u) ? a2 : ((m == 3u) ? a3 : ((m == 4u) ? a4 : a5))));
        red[k_lane][lane] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_lane == 0u) {
            const float sum = ((red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane])) +
                              ((red[4][lane] + red[5][lane]) + (red[6][lane] + red[7][lane]));
            partials[(ulong(r0 + m) * a.k_splits + s) * a.N + out_row] = sum;
        }
        if (m + 1u < nm) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_fitq2_dense_splitk(
    device const uchar* w_buf [[buffer(0)]], device const half* x_rot [[buffer(1)]],
    device float* partials [[buffer(2)]], constant LingFitq2DenseArgs& a [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float red[8][32];
    lfd_splitk_impl<false>(w_buf, x_rot, partials, a, tg, tid, red);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_fitq2_dense_splitk_fq6(
    device const uchar* w_buf [[buffer(0)]], device const half* x_rot [[buffer(1)]],
    device float* partials [[buffer(2)]], constant LingFitq2DenseArgs& a [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float red[8][32];
    lfd_splitk_impl<true>(w_buf, x_rot, partials, a, tg, tid, red);
}

// 2C. Dense FITQ 2.0 Stage 2: sum splits + scale + FWHT-128 + sign_out -> BF16.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_fitq2_dense_reduce_bf16(
    device const float* partials [[buffer(0)]], device const float* s_row [[buffer(1)]],
    device const uint* sign_out [[buffer(2)]], device bfloat* y_out [[buffer(3)]],
    constant LingFitq2DenseArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sm[128];
    const uint first = tg.x * 128u, r = tg.y;
    if (first >= a.N || r >= a.rows) return;
    const uint row = first + tid;
    const bool live = (row < a.N);
    float acc = 0.0f;
    if (live) {
        const ulong base = ulong(r) * a.k_splits * a.N + row;
        for (uint s = 0u; s < a.k_splits; ++s) acc += partials[base + ulong(s) * a.N];
        acc = lfd_scale(acc, a.code, a.unit, s_row[row]);
    }
    if (a.rot_out == 128u) {
        acc = lfd_fwht128(acc, sm, tid) / lfd_root(128u);
        if (live) acc = lfd_neg(acc, lfd_sign(sign_out, row));
    }
    if (live) y_out[ulong(r) * a.y_stride + row] = bfloat(acc);
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
inline void lfd_nax_stage16_h(threadgroup half* dst, uint4 q4, half hc) {
    *reinterpret_cast<threadgroup half4*>(dst) = half4(as_type<uchar4>(q4.x)) - hc;
    *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(as_type<uchar4>(q4.y)) - hc;
    *reinterpret_cast<threadgroup half4*>(dst + 8u) = half4(as_type<uchar4>(q4.z)) - hc;
    *reinterpret_cast<threadgroup half4*>(dst + 12u) = half4(as_type<uchar4>(q4.w)) - hc;
}

// 3. Double-buffered Metal 4 NAX BMx64x32 (BM=16 Split-K decode/verify, BM=128 prefill) Stage 1.
template <uint SpecCode, uint BM>
inline void lfd_nax_part_impl(
    device const uchar* w_buf, device const half* x_rot, device float* partials,
    constant LingFitq2DenseArgs& a, uint3 tg, uint tid,
    threadgroup half (&sm_x)[2][BM * 32], threadgroup half (&sm_w)[2][64 * 32]
) {
    using namespace mpp::tensor_ops;
    const uint n0 = tg.x * 64u, r0 = tg.y * BM, s = tg.z;
    const uint ks = max(1u, a.k_splits);
    if (a.code > 15u || n0 >= a.N || r0 >= a.rows || s >= ks || (a.K & 31u) != 0u) return;
    const uint nm = min(BM, a.rows - r0);
    const half hc = (SpecCode == 14u) ? half(120.0h) : ((SpecCode == 10u) ? half(28.5h) : half(lfd_centre[a.code]));
    const bool w_thr = (BM == 16u) || (tid < 128u);
    const uint col_half = (tid & 127u) >> 6;
    const uint tile_n = (n0 >> 4) + ((tid >> 4) & 3u);
    const uint wrow = tid & 63u;
    const bool wlive = w_thr && ((n0 + wrow) < a.N);

    constexpr auto desc = matmul2d_descriptor(BM, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr uint SG = (BM == 128u) ? 8u : 4u;
    matmul2d<desc, execution_simdgroups<SG>> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tx0(sm_x[0], dextents<int32_t, 2>(32, BM));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tx1(sm_x[1], dextents<int32_t, 2>(32, BM));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tw0(sm_w[0], dextents<int32_t, 2>(32, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tw1(sm_w[1], dextents<int32_t, 2>(32, 64));
    auto acc = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tw0), float>();
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint groups_total = a.K >> 5;
    const uint per_s = (groups_total + ks - 1u) / ks;
    const uint g0 = s * per_s;
    const uint g1 = min(groups_total, g0 + per_s);
    const uint xr0 = (BM == 16u) ? (tid >> 3) : (tid >> 2);
    const uint xr1 = xr0 + 64u;
    const uint xc = (BM == 16u) ? ((tid & 7u) << 2) : ((tid & 3u) << 3);

    if (xr0 >= nm) {
        if constexpr (BM == 16u) {
            *reinterpret_cast<threadgroup half4*>(sm_x[0] + xr0 * 32u + xc) = half4(0);
            *reinterpret_cast<threadgroup half4*>(sm_x[1] + xr0 * 32u + xc) = half4(0);
        } else {
            *reinterpret_cast<threadgroup uint4*>(sm_x[0] + xr0 * 32u + xc) = uint4(0u);
            *reinterpret_cast<threadgroup uint4*>(sm_x[1] + xr0 * 32u + xc) = uint4(0u);
        }
    }
    if constexpr (BM == 128u) if (xr1 >= nm) {
        *reinterpret_cast<threadgroup uint4*>(sm_x[0] + xr1 * 32u + xc) = uint4(0u);
        *reinterpret_cast<threadgroup uint4*>(sm_x[1] + xr1 * 32u + xc) = uint4(0u);
    }
    if (w_thr && !wlive) {
        _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 16u; j += 4u) {
            *reinterpret_cast<threadgroup half4*>(sm_w[0] + wrow * 32u + col_half * 16u + j) = half4(0);
            *reinterpret_cast<threadgroup half4*>(sm_w[1] + wrow * 32u + col_half * 16u + j) = half4(0);
        }
    }
    device const half* x_row0 = (xr0 < nm) ? (x_rot + ulong(r0 + xr0) * a.x_stride + xc) : nullptr;
    device const half* x_row1 = (BM == 128u && xr1 < nm) ? (x_rot + ulong(r0 + xr1) * a.x_stride + xc) : nullptr;
    auto stage_group = [&](uint buf_i, uint grp) {
        if (xr0 < nm) {
            if constexpr (BM == 16u) *reinterpret_cast<threadgroup half4*>(sm_x[buf_i] + xr0 * 32u + xc) = *reinterpret_cast<const device half4*>(x_row0 + grp * 32u);
            else *reinterpret_cast<threadgroup uint4*>(sm_x[buf_i] + xr0 * 32u + xc) = *reinterpret_cast<const device uint4*>(x_row0 + grp * 32u);
        }
        if constexpr (BM == 128u) {
            if (xr1 < nm) *reinterpret_cast<threadgroup uint4*>(sm_x[buf_i] + xr1 * 32u + xc) = *reinterpret_cast<const device uint4*>(x_row1 + grp * 32u);
        }
        if (wlive) {
            uint4 q;
            if constexpr (SpecCode == 14u) q = lfd_load_fq6(w_buf, a.N, 2u * grp + col_half, tile_n, tid);
            else if constexpr (SpecCode == 10u) q = lfd_load_fq4(w_buf, a.N, 2u * grp + col_half, tile_n, tid);
            else q = lfd_load_row16_fast(w_buf, a.code, a.N, a.K, 2u * grp + col_half, tile_n, tid);
            lfd_nax_stage16_h(sm_w[buf_i] + wrow * 32u + col_half * 16u, q, hc);
        }
    };
    if (g0 < g1) {
        stage_group(0u, g0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint g = g0; g < g1; ++g) {
        const uint step = g - g0;
        const uint cur = step & 1u, nxt = cur ^ 1u;
        if (g + 1u < g1) stage_group(nxt, g + 1u);
        if (cur == 0u) op.run(tx0, tw0, acc); else op.run(tx1, tw1, acc);
        if (g + 1u < g1) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const uint rr = r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
            if (rr < a.rows && cc < a.N) partials[(ulong(rr) * ks + s) * a.N + cc] = acc[i];
        }
    }
}

#define LFD_NAX_KERNEL(NAME, SPEC_CODE, BM, THR) \
[[kernel, max_total_threads_per_threadgroup(THR)]] void NAME( \
    device const uchar* w_buf [[buffer(0)]], device const half* x_rot [[buffer(1)]], \
    device float* partials [[buffer(2)]], constant LingFitq2DenseArgs& a [[buffer(3)]], \
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]] \
) { \
    alignas(16) threadgroup half sm_x[2][BM * 32]; \
    alignas(16) threadgroup half sm_w[2][64 * 32]; \
    lfd_nax_part_impl<SPEC_CODE, BM>(w_buf, x_rot, partials, a, tg, tid, sm_x, sm_w); \
}
LFD_NAX_KERNEL(tf_ling_nax_fitq2_dense_part_16, 0u, 16u, 128)
LFD_NAX_KERNEL(tf_ling_nax_fitq2_dense_part_16_fq4, 10u, 16u, 128)
LFD_NAX_KERNEL(tf_ling_nax_fitq2_dense_part_16_fq6, 14u, 16u, 128)
LFD_NAX_KERNEL(tf_ling_nax_fitq2_dense_part_128, 0u, 128u, 256)
LFD_NAX_KERNEL(tf_ling_nax_fitq2_dense_part_128_fq4, 10u, 128u, 256)
LFD_NAX_KERNEL(tf_ling_nax_fitq2_dense_part_128_fq6, 14u, 128u, 256)
#undef LFD_NAX_KERNEL
#endif
