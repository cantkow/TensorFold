#include <metal_stdlib>
using namespace metal;

// Fast vectorized K-split FITQ 2.0 Metal kernels for rot_in=128, rot_out=128 (codes 0..15).
// Supports both offset-based dense buffers and 64-bit GPU pointer descriptors for streaming LRU experts.

struct tf_fitq2_desc {
    ulong payload_off;
    ulong s_row_off;
    ulong sign_in_off;
    ulong sign_out_off;
    uint n;
    uint k;
    uint code;
    uint rot_in;
    uint rot_out;
    float unit;
    uint flags;
    uint pad;
};

struct tf_fitq2_call {
    uint tokens;
    uint topk;
    uint num_experts;
    uint desc_base;
    uint desc_stride;
    uint up_desc_base;
    uint x_stride;
    uint y_stride;
};

struct tf_fitq2_rot_call {
    uint tokens;
    uint k;
    uint rot_in;
    uint x_stride;
};

struct tf_fitq2_ptr_desc {
    ulong payload;
    ulong s_row;
    ulong sign_out;
    uint n;
    uint k;
    uint code;
    uint rot_out;
    float unit;
    uint pad;
};

struct tf_fitq2_fast_moe_call {
    uint tokens;
    uint topk;
    uint num_experts;
    uint k;
    uint n;
    uint x_stride;
    uint y_stride;
    uint flags; // bit 0: fuse down_sign_in + FWHT-128 output rotation into FP32 acts_rot
};

static_assert(sizeof(tf_fitq2_desc) == 64, "tf_fitq2_desc ABI size mismatch");
static_assert(sizeof(tf_fitq2_ptr_desc) == 48, "tf_fitq2_ptr_desc ABI size mismatch");
static_assert(sizeof(tf_fitq2_fast_moe_call) == 32, "tf_fitq2_fast_moe_call ABI size mismatch");

constant uint tf_f2_words[15] = {4u, 6u, 8u, 10u, 12u, 14u, 16u, 20u, 24u, 28u, 32u, 36u, 40u, 44u, 48u};
constant uint tf_f2_wc[15] = {4u, 6u, 8u, 10u, 12u, 14u, 16u, 20u, 16u, 12u, 16u, 20u, 16u, 12u, 16u};
constant uint tf_f2_ks[15] = {8u, 12u, 8u, 10u, 12u, 7u, 8u, 10u, 8u, 6u, 8u, 10u, 8u, 6u, 8u};
constant uint tf_f2_fbits[15] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 1u, 2u, 2u, 2u, 3u, 4u, 4u};
constant uint tf_f2_sc[15] = {1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 4u, 3u, 3u};
constant uint tf_f2_delta[15] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 8u, 4u, 4u, 4u, 7u, 4u, 4u};
constant float tf_f2_centre[16] = {
    1.5f, 1.0f, 7.5f, 15.0f, 15.0f, 15.0f, 22.5f, 22.5f,
    19.0f, 21.0f, 28.5f, 28.5f, 114.5f, 97.5f, 120.0f, 128.0f
};
constant uint tf_f2_k0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constant uint tf_f2_k1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
constant float tf_f2_inv_sqrt128 = 0.08838834764831844f; // 1.0f / sqrt(128.0f)

inline uint tf_f2_sign(const device uint* signs, uint i) { return (signs[i >> 5] >> (i & 31u)) & 1u; }
inline float tf_f2_neg(float x, uint s) { return as_type<float>(as_type<uint>(x) ^ (s << 31)); }
inline uint tf_f2_nib(uint u) { return (u & 0x0F0F0F0Fu) + ((u >> 4) & 0x0F0F0F0Fu); }
inline float tf_f2_bf16_to_f32(ushort h) { return as_type<float>(uint(h) << 16); }

inline ushort tf_f2_f32_to_bf16(float f) {
    const uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16) | 0x40u);
    return ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline uint tf_f2_win(const device uint* tile, uint wc, uint end) {
    const uint nbits = wc << 5;
    const uint b = (end >= 32u) ? (end - 32u) : (end + nbits - 32u);
    const uint j = b >> 5;
    const uint r = b & 31u;
    const uint a = tile[j];
    if (r == 0u) return a;
    const uint j1 = (j + 1u == wc) ? 0u : (j + 1u);
    return (a << r) | (tile[j1] >> (32u - r));
}

inline uint tf_f2_fine3(const device uint* fine, uint t) {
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

inline uint tf_f2_fine_word(const device uint* fine, uint t, uint fbits) {
    if (fbits == 1u) return (fine[t >> 3] >> (t & 7u)) & 0x01010101u;
    if (fbits == 2u) return (fine[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
    if (fbits == 4u) return (fine[t >> 1] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
    return tf_f2_fine3(fine, t);
}

// Stages 1..16 of 128-point FWHT inside a single 32-thread SIMD group (zero barriers).
inline float tf_f2_fwht32(float v, uint lane) {
    for (uint h = 1u; h < 32u; h <<= 1) {
        const float other = simd_shuffle_xor(v, ushort(h));
        v = ((lane & h) == 0u) ? (v + other) : (other - v);
    }
    return v;
}

// Stages 32..64 of 128-point FWHT across 4 SIMD groups (caller ensures barrier after writing sm[0..127]).
inline float tf_f2_fwht_hi4(const threadgroup float* sm, uint r) {
    const uint lane = r & 31u;
    const float a0 = sm[lane];
    const float a1 = sm[32u + lane];
    const float a2 = sm[64u + lane];
    const float a3 = sm[96u + lane];
    const float b0 = a0 + a1;
    const float b1 = a0 - a1;
    const float b2 = a2 + a3;
    const float b3 = a2 - a3;
    const uint sg = r >> 5;
    if (sg == 0u) return b0 + b2;
    if (sg == 1u) return b1 + b3;
    if (sg == 2u) return b0 - b2;
    return b1 - b3;
}

// Register-only 16-weight decode returning uint4 (16 packed u8 codes) for tile (tk, row >> 4), rn = row & 15.
// Caller guarantees all 16 lanes in each half-SIMD-group share the same tile and code.
inline uint4 tf_f2_load_row16_u4(
    const device uchar* payload, uint code, uint n, uint k, uint tk, uint row, uint lane) {
    if (code == 15u) {
        return *reinterpret_cast<const device uint4*>(payload + ulong(row) * k + ulong(tk) * 16u);
    }
    const uint rn = row & 15u;
    const uint w_tile = tf_f2_words[code];
    const device uint* base = reinterpret_cast<const device uint*>(payload);
    const device uint* tile = base + (ulong(tk) * (n >> 4) + (row >> 4)) * w_tile;

    // Coalesced 1-load + simd_shuffle fast path for wc=16, ks=8 codes: fq2(6), fq3(8), fq4(10), fq6(14).
    if (code == 14u) {
        const uint w_cur = tile[rn];
        const uint w_prev = simd_shuffle(w_cur, ushort((lane & 16u) | ((rn + 15u) & 15u)));
        const uint2 f01 = reinterpret_cast<const device uint2*>(tile + 16u)[rn];
        const uint x0 = (w_prev << 8) | (w_cur >> 24);
        const uint x1 = (w_prev << 16) | (w_cur >> 16);
        const uint x2 = (w_prev << 24) | (w_cur >> 8);
        const uint x3 = w_cur;
        const uint c0 = tf_f2_nib(x0 * tf_f2_k0[0]) + tf_f2_nib(x0 * tf_f2_k1[0]);
        const uint c1 = tf_f2_nib(x1 * tf_f2_k0[1]) + tf_f2_nib(x1 * tf_f2_k1[1]);
        const uint c2 = tf_f2_nib(x2 * tf_f2_k0[2]) + tf_f2_nib(x2 * tf_f2_k1[2]);
        const uint c3 = tf_f2_nib(x3 * tf_f2_k0[3]) + tf_f2_nib(x3 * tf_f2_k1[3]);
        return uint4(
            3u * c0 + ((f01.x & 0x0F0F0F0Fu) << 2),
            3u * c1 + (((f01.x >> 4) & 0x0F0F0F0Fu) << 2),
            3u * c2 + ((f01.y & 0x0F0F0F0Fu) << 2),
            3u * c3 + (((f01.y >> 4) & 0x0F0F0F0Fu) << 2));
    }
    if (code == 8u) {
        const uint w_cur = tile[rn];
        const uint w_prev = simd_shuffle(w_cur, ushort((lane & 16u) | ((rn + 15u) & 15u)));
        const uint f0 = (tile + 16u)[rn >> 1];
        const uint sh = (rn & 1u) * 4u;
        const uint x0 = (w_prev << 8) | (w_cur >> 24);
        const uint x1 = (w_prev << 16) | (w_cur >> 16);
        const uint x2 = (w_prev << 24) | (w_cur >> 8);
        const uint x3 = w_cur;
        return uint4(
            tf_f2_nib(x0 * tf_f2_k0[0]) + (((f0 >> (sh + 0u)) & 0x01010101u) << 3),
            tf_f2_nib(x1 * tf_f2_k0[1]) + (((f0 >> (sh + 1u)) & 0x01010101u) << 3),
            tf_f2_nib(x2 * tf_f2_k0[2]) + (((f0 >> (sh + 2u)) & 0x01010101u) << 3),
            tf_f2_nib(x3 * tf_f2_k0[3]) + (((f0 >> (sh + 3u)) & 0x01010101u) << 3));
    }
    if (code == 10u) {
        const uint w_cur = tile[rn];
        const uint w_prev = simd_shuffle(w_cur, ushort((lane & 16u) | ((rn + 15u) & 15u)));
        const uint f0 = (tile + 16u)[rn];
        const uint x0 = (w_prev << 8) | (w_cur >> 24);
        const uint x1 = (w_prev << 16) | (w_cur >> 16);
        const uint x2 = (w_prev << 24) | (w_cur >> 8);
        const uint x3 = w_cur;
        const uint c0 = tf_f2_nib(x0 * tf_f2_k0[0]) + ((x0 * tf_f2_k1[0]) & 0x0F0F0F0Fu);
        const uint c1 = tf_f2_nib(x1 * tf_f2_k0[1]) + ((x1 * tf_f2_k1[1]) & 0x0F0F0F0Fu);
        const uint c2 = tf_f2_nib(x2 * tf_f2_k0[2]) + ((x2 * tf_f2_k1[2]) & 0x0F0F0F0Fu);
        const uint c3 = tf_f2_nib(x3 * tf_f2_k0[3]) + ((x3 * tf_f2_k1[3]) & 0x0F0F0F0Fu);
        return uint4(
            c0 + ((f0 & 0x03030303u) << 2),
            c1 + (((f0 >> 2) & 0x03030303u) << 2),
            c2 + (((f0 >> 4) & 0x03030303u) << 2),
            c3 + (((f0 >> 6) & 0x03030303u) << 2));
    }
    if (code == 6u) {
        const uint w_cur = tile[rn];
        const uint w_prev = simd_shuffle(w_cur, ushort((lane & 16u) | ((rn + 15u) & 15u)));
        const uint x0 = (w_prev << 8) | (w_cur >> 24);
        const uint x1 = (w_prev << 16) | (w_cur >> 16);
        const uint x2 = (w_prev << 24) | (w_cur >> 8);
        const uint x3 = w_cur;
        return uint4(
            tf_f2_nib(x0 * tf_f2_k0[0]) + ((x0 * tf_f2_k1[0]) & 0x0F0F0F0Fu),
            tf_f2_nib(x1 * tf_f2_k0[1]) + ((x1 * tf_f2_k1[1]) & 0x0F0F0F0Fu),
            tf_f2_nib(x2 * tf_f2_k0[2]) + ((x2 * tf_f2_k1[2]) & 0x0F0F0F0Fu),
            tf_f2_nib(x3 * tf_f2_k0[3]) + ((x3 * tf_f2_k1[3]) & 0x0F0F0F0Fu));
    }
    if (code == 9u) {
        // fq3p5: wc=12, ks=6, fbits=2, mask24, is_q2 (no k1 multiply).
        const uint f0 = (tile + 12u)[rn];
        uint out[4];
        for (uint s = 0u; s < 4u; ++s) {
            const uint t = 4u * rn + s;
            const uint x = tf_f2_win(tile, 12u, (t + 1u) * 6u) & 0x00FFFFFFu;
            out[s] = tf_f2_nib(x * tf_f2_k0[s]) + (((f0 >> (2u * s)) & 0x03030303u) << 2);
        }
        return uint4(out[0], out[1], out[2], out[3]);
    }
    if (code == 7u) {
        // fq2p5: wc=20, ks=10, fbits=0.
        uint out[4];
        for (uint s = 0u; s < 4u; ++s) {
            const uint t = 4u * rn + s;
            const uint x = tf_f2_win(tile, 20u, (t + 1u) * 10u);
            out[s] = tf_f2_nib(x * tf_f2_k0[s]) + ((x * tf_f2_k1[s]) & 0x0F0F0F0Fu);
        }
        return uint4(out[0], out[1], out[2], out[3]);
    }
    // General fallback for remaining trellis codes (0..5, 11, 12, 13).
    const uint wc = tf_f2_wc[code];
    const uint ks = tf_f2_ks[code];
    if (code <= 1u) {
        const uint a = tf_f2_win(tile, wc, (rn + 1u) * ks) * tf_f2_k0[rn & 3u];
        const uint u = (code == 0u) ? a : (a - ((a >> 1) & 0x55555555u));
        return uint4(
            u & 0x03030303u,
            (u >> 2) & 0x03030303u,
            (u >> 4) & 0x03030303u,
            (u >> 6) & 0x03030303u);
    }
    if (code <= 4u) {
        uint out[4];
        for (uint s = 0u; s < 2u; ++s) {
            const uint t = 2u * rn + s;
            const uint x = tf_f2_win(tile, wc, (t + 1u) * ks);
            const uint a = x * tf_f2_k0[t & 3u];
            out[2u * s] = (code == 2u) ? (a & 0x0F0F0F0Fu) : tf_f2_nib(a);
            out[2u * s + 1u] = (code == 2u) ? ((a >> 4) & 0x0F0F0F0Fu) : tf_f2_nib(x * tf_f2_k1[t & 3u]);
        }
        return uint4(out[0], out[1], out[2], out[3]);
    }
    const uint fbits = tf_f2_fbits[code];
    const uint sc = tf_f2_sc[code];
    const uint delta = tf_f2_delta[code];
    const bool mask24 = (code == 13u);
    const bool is_q2 = (code == 5u);
    const device uint* fine = tile + wc;
    uint out[4];
    for (uint s = 0u; s < 4u; ++s) {
        const uint t = 4u * rn + s;
        uint x = tf_f2_win(tile, wc, (t + 1u) * ks);
        if (mask24) x &= 0x00FFFFFFu;
        uint c = tf_f2_nib(x * tf_f2_k0[s]);
        if (!is_q2) c += (x * tf_f2_k1[s]) & 0x0F0F0F0Fu;
        out[s] = (fbits != 0u) ? (sc * c + delta * tf_f2_fine_word(fine, t, fbits)) : c;
    }
    return uint4(out[0], out[1], out[2], out[3]);
}

inline float tf_f2_dot16(uint4 w, float centre, float4 x0, float4 x1, float4 x2, float4 x3) {
    float s = dot(float4(as_type<uchar4>(w.x)) - centre, x0);
    s += dot(float4(as_type<uchar4>(w.y)) - centre, x1);
    s += dot(float4(as_type<uchar4>(w.z)) - centre, x2);
    s += dot(float4(as_type<uchar4>(w.w)) - centre, x3);
    return s;
}

// 1. Fast BF16 -> FP32 input rotation for rot_in=128; grid [k/128, tokens, 1], 128 threads/TG.
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_metal_fitq2_rot_in_128_fast(
    const device ushort* x_bf16 [[buffer(0)]],
    const device uint* signs_u32 [[buffer(1)]],
    device float* y_f32 [[buffer(2)]],
    constant tf_fitq2_rot_call& call [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[128];
    const uint col = tg.x * 128u;
    if (tg.y >= call.tokens || col >= call.k) return;
    const float v = tf_f2_bf16_to_f32(x_bf16[ulong(tg.y) * call.x_stride + col + tid]);
    const float sv = tf_f2_neg(v, tf_f2_sign(signs_u32, col + tid));
    sm[tid] = tf_f2_fwht32(sv, tid & 31u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    y_f32[ulong(tg.y) * call.k + col + tid] = tf_f2_fwht_hi4(sm, tid) * tf_f2_inv_sqrt128;
}

// 2. Fast K-split (SK=4, 512 threads/TG) dense decode (M=1) for rot_out=128; grid [n/128, 1, 1].
[[max_total_threads_per_threadgroup(512)]]
kernel void tf_metal_fitq2_dense_128_r1(
    const device uchar* weights [[buffer(0)]],
    const device tf_fitq2_desc* descs [[buffer(1)]],
    const device float* x_rot [[buffer(2)]],
    device ushort* y_bf16 [[buffer(3)]],
    constant tf_fitq2_call& call [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[4][128];
    threadgroup float fwht_sm[128];
    const tf_fitq2_desc desc = descs[call.desc_base];
    const uint first = tg.x * 128u;
    if (first >= desc.n || call.tokens == 0u) return;
    const uint sk = tid >> 7;
    const uint r = tid & 127u;
    const uint lane = tid & 31u;
    const uint row = first + r;
    const uint k_tiles = desc.k >> 4;
    const float centre = tf_f2_centre[desc.code];
    const device uchar* pay = weights + desc.payload_off;
    const device float4* x4 = reinterpret_cast<const device float4*>(x_rot);

    float acc = 0.0f;
    for (uint tk = sk; tk < k_tiles; tk += 4u) {
        const float4 x0 = x4[tk * 4u + 0u];
        const float4 x1 = x4[tk * 4u + 1u];
        const float4 x2 = x4[tk * 4u + 2u];
        const float4 x3 = x4[tk * 4u + 3u];
        const uint4 w = tf_f2_load_row16_u4(pay, desc.code, desc.n, desc.k, tk, row, lane);
        acc += tf_f2_dot16(w, centre, x0, x1, x2, x3);
    }
    part[sk][r] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sk == 0u) {
        const float sum = (part[0][r] + part[1][r]) + (part[2][r] + part[3][r]);
        const device float* s_row = reinterpret_cast<const device float*>(weights + desc.s_row_off);
        const float scaled = (desc.code == 15u) ? (sum * s_row[row]) : ((sum * desc.unit) * s_row[row]);
        fwht_sm[r] = tf_f2_fwht32(scaled, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sk == 0u) {
        const float v = tf_f2_fwht_hi4(fwht_sm, r) * tf_f2_inv_sqrt128;
        const device uint* sign_out = reinterpret_cast<const device uint*>(weights + desc.sign_out_off);
        y_bf16[first + r] = tf_f2_f32_to_bf16(tf_f2_neg(v, tf_f2_sign(sign_out, row)));
    }
}

// 3. Fast K-split (SK=2, 256 threads/TG, M_TILE=8) dense batch/prefill for rot_out=128; grid [n/128, (M+7)/8, 1].
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_metal_fitq2_dense_128_batch(
    const device uchar* weights [[buffer(0)]],
    const device tf_fitq2_desc* descs [[buffer(1)]],
    const device float* x_rot [[buffer(2)]],
    device ushort* y_bf16 [[buffer(3)]],
    constant tf_fitq2_call& call [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[2][128];
    threadgroup float fwht_sm[128];
    const tf_fitq2_desc desc = descs[call.desc_base];
    const uint first = tg.x * 128u;
    const uint tok0 = tg.y * 8u;
    if (first >= desc.n || tok0 >= call.tokens) return;
    const uint m_cnt = min(8u, call.tokens - tok0);
    const uint sk = tid >> 7;
    const uint r = tid & 127u;
    const uint lane = tid & 31u;
    const uint row = first + r;
    const uint k_tiles = desc.k >> 4;
    const ulong x_stride4 = ulong(call.x_stride) >> 2;
    const float centre = tf_f2_centre[desc.code];
    const device uchar* pay = weights + desc.payload_off;
    const device float4* x4 = reinterpret_cast<const device float4*>(x_rot) + ulong(tok0) * x_stride4;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint tk = sk; tk < k_tiles; tk += 2u) {
        const uint4 w = tf_f2_load_row16_u4(pay, desc.code, desc.n, desc.k, tk, row, lane);
        const float4 w0 = float4(as_type<uchar4>(w.x)) - centre;
        const float4 w1 = float4(as_type<uchar4>(w.y)) - centre;
        const float4 w2 = float4(as_type<uchar4>(w.z)) - centre;
        const float4 w3 = float4(as_type<uchar4>(w.w)) - centre;
        const ulong base4 = ulong(tk) * 4u;
        for (uint m = 0u; m < m_cnt; ++m) {
            const device float4* xm = x4 + ulong(m) * x_stride4 + base4;
            acc[m] += dot(w0, xm[0]) + dot(w1, xm[1]) + dot(w2, xm[2]) + dot(w3, xm[3]);
        }
    }

    const device float* s_row = reinterpret_cast<const device float*>(weights + desc.s_row_off);
    const device uint* sign_out = reinterpret_cast<const device uint*>(weights + desc.sign_out_off);
    const float sr = (desc.code == 15u) ? s_row[row] : (desc.unit * s_row[row]);
    const uint so = tf_f2_sign(sign_out, row);
    for (uint m = 0u; m < m_cnt; ++m) {
        part[sk][r] = acc[m];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sk == 0u) {
            fwht_sm[r] = tf_f2_fwht32((part[0][r] + part[1][r]) * sr, lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sk == 0u) {
            const float v = tf_f2_fwht_hi4(fwht_sm, r) * tf_f2_inv_sqrt128;
            y_bf16[ulong(tok0 + m) * call.y_stride + row] = tf_f2_f32_to_bf16(tf_f2_neg(v, so));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 3b. Fused dense gate+up+SwiGLU (SK=4, 512 threads/TG) for M=1 decode, rot_out=128; grid [n/128, 1, 1].
[[max_total_threads_per_threadgroup(512)]]
kernel void tf_metal_fitq2_dense_gu_128_r1(
    const device uchar* weights [[buffer(0)]],
    const device tf_fitq2_desc* descs [[buffer(1)]],
    const device float* x_rot [[buffer(2)]],
    device ushort* y_bf16 [[buffer(3)]],
    constant tf_fitq2_call& call [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part_g[4][128];
    threadgroup float part_u[4][128];
    threadgroup float fwht_g[128];
    threadgroup float fwht_u[128];
    const tf_fitq2_desc gd = descs[call.desc_base];
    const tf_fitq2_desc ud = descs[call.up_desc_base];
    const uint first = tg.x * 128u;
    if (first >= gd.n || call.tokens == 0u) return;
    const uint sk = tid >> 7;
    const uint r = tid & 127u;
    const uint lane = tid & 31u;
    const uint row = first + r;
    const uint k_tiles = gd.k >> 4;
    const float cg = tf_f2_centre[gd.code];
    const float cu = tf_f2_centre[ud.code];
    const device uchar* g_pay = weights + gd.payload_off;
    const device uchar* u_pay = weights + ud.payload_off;
    const device float4* x4 = reinterpret_cast<const device float4*>(x_rot);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint tk = sk; tk < k_tiles; tk += 4u) {
        const float4 x0 = x4[tk * 4u + 0u];
        const float4 x1 = x4[tk * 4u + 1u];
        const float4 x2 = x4[tk * 4u + 2u];
        const float4 x3 = x4[tk * 4u + 3u];
        const uint4 wg = tf_f2_load_row16_u4(g_pay, gd.code, gd.n, gd.k, tk, row, lane);
        const uint4 wu = tf_f2_load_row16_u4(u_pay, ud.code, ud.n, ud.k, tk, row, lane);
        acc_g += tf_f2_dot16(wg, cg, x0, x1, x2, x3);
        acc_u += tf_f2_dot16(wu, cu, x0, x1, x2, x3);
    }
    part_g[sk][r] = acc_g;
    part_u[sk][r] = acc_u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sk == 0u) {
        const float sum_g = (part_g[0][r] + part_g[1][r]) + (part_g[2][r] + part_g[3][r]);
        const float sum_u = (part_u[0][r] + part_u[1][r]) + (part_u[2][r] + part_u[3][r]);
        const device float* gs = reinterpret_cast<const device float*>(weights + gd.s_row_off);
        const device float* us = reinterpret_cast<const device float*>(weights + ud.s_row_off);
        const float sc_g = (gd.code == 15u) ? (sum_g * gs[row]) : ((sum_g * gd.unit) * gs[row]);
        const float sc_u = (ud.code == 15u) ? (sum_u * us[row]) : ((sum_u * ud.unit) * us[row]);
        fwht_g[r] = tf_f2_fwht32(sc_g, lane);
        fwht_u[r] = tf_f2_fwht32(sc_u, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sk == 0u) {
        const float vg = tf_f2_fwht_hi4(fwht_g, r) * tf_f2_inv_sqrt128;
        const float vu = tf_f2_fwht_hi4(fwht_u, r) * tf_f2_inv_sqrt128;
        const device uint* g_so = reinterpret_cast<const device uint*>(weights + gd.sign_out_off);
        const device uint* u_so = reinterpret_cast<const device uint*>(weights + ud.sign_out_off);
        const float g_bf = tf_f2_bf16_to_f32(tf_f2_f32_to_bf16(tf_f2_neg(vg, tf_f2_sign(g_so, row))));
        const float u_bf = tf_f2_bf16_to_f32(tf_f2_f32_to_bf16(tf_f2_neg(vu, tf_f2_sign(u_so, row))));
        const float ex = precise::exp(-metal::abs(g_bf));
        const float silu_f = (g_bf < 0.0f ? (g_bf * ex) : g_bf) / (1.0f + ex);
        const float silu_bf = tf_f2_bf16_to_f32(tf_f2_f32_to_bf16(silu_f));
        y_bf16[row] = tf_f2_f32_to_bf16(silu_bf * u_bf);
    }
}

// 4. Fast K-split (SK=4, 512 threads/TG) routed MoE gate+up+SwiGLU + optional fused down_rot_in=128.
// Uses 64-bit GPU pointer descriptors so resident and streaming LRU experts share one fast kernel.
// Grid: [inter/128, tokens, topk].
[[max_total_threads_per_threadgroup(512)]]
kernel void tf_metal_fitq2_moe_gu_128_fast(
    const device tf_fitq2_ptr_desc* gate_descs [[buffer(0)]],
    const device tf_fitq2_ptr_desc* up_descs [[buffer(1)]],
    const device float* x_rot [[buffer(2)]],
    device uchar* y_out [[buffer(3)]],
    const device uint* routes_u32 [[buffer(4)]],
    const device uint* down_sign_in [[buffer(5)]],
    constant tf_fitq2_fast_moe_call& call [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part_g[4][128];
    threadgroup float part_u[4][128];
    threadgroup float fwht_g[128];
    threadgroup float fwht_u[128];
    const uint first = tg.x * 128u;
    if (tg.y >= call.tokens || tg.z >= call.topk || first >= call.n) return;
    const uint sk = tid >> 7;
    const uint r = tid & 127u;
    const uint lane = tid & 31u;
    const uint row = first + r;
    const ulong out_row = ulong(tg.y) * call.topk + tg.z;
    const bool fuse_rot = (call.flags & 1u) != 0u;

    const uint e = routes_u32[out_row];
    if (e == 0xFFFFFFFFu || e >= call.num_experts) {
        if (sk == 0u) {
            if (fuse_rot) {
                reinterpret_cast<device float*>(y_out)[out_row * call.y_stride + row] = 0.0f;
            } else {
                reinterpret_cast<device ushort*>(y_out)[out_row * call.y_stride + row] = 0u;
            }
        }
        return;
    }

    const tf_fitq2_ptr_desc gd = gate_descs[e];
    const tf_fitq2_ptr_desc ud = up_descs[e];
    const uint k_tiles = call.k >> 4;
    const float cg = tf_f2_centre[gd.code];
    const float cu = tf_f2_centre[ud.code];
    const device uchar* g_pay = reinterpret_cast<const device uchar*>(gd.payload);
    const device uchar* u_pay = reinterpret_cast<const device uchar*>(ud.payload);
    const device float4* x4 = reinterpret_cast<const device float4*>(x_rot + ulong(tg.y) * call.x_stride);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint tk = sk; tk < k_tiles; tk += 4u) {
        const float4 x0 = x4[tk * 4u + 0u];
        const float4 x1 = x4[tk * 4u + 1u];
        const float4 x2 = x4[tk * 4u + 2u];
        const float4 x3 = x4[tk * 4u + 3u];
        const uint4 wg = tf_f2_load_row16_u4(g_pay, gd.code, gd.n, gd.k, tk, row, lane);
        const uint4 wu = tf_f2_load_row16_u4(u_pay, ud.code, ud.n, ud.k, tk, row, lane);
        acc_g += tf_f2_dot16(wg, cg, x0, x1, x2, x3);
        acc_u += tf_f2_dot16(wu, cu, x0, x1, x2, x3);
    }
    part_g[sk][r] = acc_g;
    part_u[sk][r] = acc_u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sk == 0u) {
        const float sum_g = (part_g[0][r] + part_g[1][r]) + (part_g[2][r] + part_g[3][r]);
        const float sum_u = (part_u[0][r] + part_u[1][r]) + (part_u[2][r] + part_u[3][r]);
        const device float* gs = reinterpret_cast<const device float*>(gd.s_row);
        const device float* us = reinterpret_cast<const device float*>(ud.s_row);
        const float sc_g = (gd.code == 15u) ? (sum_g * gs[row]) : ((sum_g * gd.unit) * gs[row]);
        const float sc_u = (ud.code == 15u) ? (sum_u * us[row]) : ((sum_u * ud.unit) * us[row]);
        fwht_g[r] = tf_f2_fwht32(sc_g, lane);
        fwht_u[r] = tf_f2_fwht32(sc_u, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sk == 0u) {
        const float vg = tf_f2_fwht_hi4(fwht_g, r) * tf_f2_inv_sqrt128;
        const float vu = tf_f2_fwht_hi4(fwht_u, r) * tf_f2_inv_sqrt128;
        const device uint* g_so = reinterpret_cast<const device uint*>(gd.sign_out);
        const device uint* u_so = reinterpret_cast<const device uint*>(ud.sign_out);
        const float g_bf = tf_f2_bf16_to_f32(tf_f2_f32_to_bf16(tf_f2_neg(vg, tf_f2_sign(g_so, row))));
        const float u_bf = tf_f2_bf16_to_f32(tf_f2_f32_to_bf16(tf_f2_neg(vu, tf_f2_sign(u_so, row))));
        const float ex = precise::exp(-metal::abs(g_bf));
        const float silu_f = (g_bf < 0.0f ? (g_bf * ex) : g_bf) / (1.0f + ex);
        const float silu_bf = tf_f2_bf16_to_f32(tf_f2_f32_to_bf16(silu_f));
        const ushort act_h = tf_f2_f32_to_bf16(silu_bf * u_bf);
        if (!fuse_rot) {
            reinterpret_cast<device ushort*>(y_out)[out_row * call.y_stride + row] = act_h;
        } else {
            const float act_f = tf_f2_neg(tf_f2_bf16_to_f32(act_h), tf_f2_sign(down_sign_in, row));
            part_g[0][r] = tf_f2_fwht32(act_f, lane);
        }
    }
    if (fuse_rot) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sk == 0u) {
            const float act_rot = tf_f2_fwht_hi4(part_g[0], r) * tf_f2_inv_sqrt128;
            reinterpret_cast<device float*>(y_out)[out_row * call.y_stride + row] = act_rot;
        }
    }
}

// 5. Fast K-split (SK=2, 256 threads/TG) routed MoE down_proj reading pre-rotated FP32 acts_rot.
// Grid: [hidden/128, tokens, topk].
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_metal_fitq2_moe_down_128_fast(
    const device tf_fitq2_ptr_desc* down_descs [[buffer(0)]],
    const device float* acts_rot [[buffer(1)]],
    device ushort* y_bf16 [[buffer(2)]],
    const device uint* routes_u32 [[buffer(3)]],
    constant tf_fitq2_fast_moe_call& call [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[2][128];
    threadgroup float fwht_sm[128];
    const uint first = tg.x * 128u;
    if (tg.y >= call.tokens || tg.z >= call.topk || first >= call.n) return;
    const uint sk = tid >> 7;
    const uint r = tid & 127u;
    const uint lane = tid & 31u;
    const uint row = first + r;
    const ulong out_row = ulong(tg.y) * call.topk + tg.z;

    const uint e = routes_u32[out_row];
    if (e == 0xFFFFFFFFu || e >= call.num_experts) {
        if (sk == 0u) y_bf16[out_row * call.y_stride + row] = 0u;
        return;
    }

    const tf_fitq2_ptr_desc dd = down_descs[e];
    const uint k_tiles = call.k >> 4;
    const float centre = tf_f2_centre[dd.code];
    const device uchar* pay = reinterpret_cast<const device uchar*>(dd.payload);
    const device float4* x4 = reinterpret_cast<const device float4*>(acts_rot + out_row * call.x_stride);

    float acc = 0.0f;
    for (uint tk = sk; tk < k_tiles; tk += 2u) {
        const float4 x0 = x4[tk * 4u + 0u];
        const float4 x1 = x4[tk * 4u + 1u];
        const float4 x2 = x4[tk * 4u + 2u];
        const float4 x3 = x4[tk * 4u + 3u];
        const uint4 w = tf_f2_load_row16_u4(pay, dd.code, dd.n, dd.k, tk, row, lane);
        acc += tf_f2_dot16(w, centre, x0, x1, x2, x3);
    }
    part[sk][r] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sk == 0u) {
        const float sum = part[0][r] + part[1][r];
        const device float* s_row = reinterpret_cast<const device float*>(dd.s_row);
        const float scaled = (dd.code == 15u) ? (sum * s_row[row]) : ((sum * dd.unit) * s_row[row]);
        fwht_sm[r] = tf_f2_fwht32(scaled, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sk == 0u) {
        const float v = tf_f2_fwht_hi4(fwht_sm, r) * tf_f2_inv_sqrt128;
        const device uint* sign_out = reinterpret_cast<const device uint*>(dd.sign_out);
        y_bf16[out_row * call.y_stride + row] = tf_f2_f32_to_bf16(tf_f2_neg(v, tf_f2_sign(sign_out, row)));
    }
}
