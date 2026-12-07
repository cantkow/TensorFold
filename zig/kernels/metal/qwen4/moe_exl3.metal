#include <metal_stdlib>
using namespace metal;

struct Qwen4Exl3Args {
    uint rows;
    uint hidden;
    uint num_experts;
    uint top_k;
    uint moe_inter;
    uint has_shared;
};

// Matches core/exl3_projection.metal::TfExl3Expert (72 bytes).
struct Qwen4Exl3Expert {
    const device uchar* trellis;
    const device ushort* su;
    const device ushort* sv;
    const device half* bias;
    ulong tile_k_stride;
    ulong tile_n_stride;
    uint halves;
    uint codebook;
    uint su_signs;
    uint sv_signs;
    uint has_bias;
    uint reserved;
};

inline float q4_exl3_scale(const device ushort* p, uint i, uint signs) {
    if (signs) return ((p[i >> 4] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
    return float(as_type<half>(p[i]));
}

inline float q4_exl3_mul1(ushort state) {
    const uint x = uint(state) * 0x83DCD12Du;
    const uchar4 b = as_type<uchar4>(x);
    const uint h = 1024u + uint(b.x) + uint(b.y) + uint(b.z) + uint(b.w);
    return float(half(fma(float(h), float(as_type<half>(ushort(0x1EEE))), float(as_type<half>(ushort(0xC931))))));
}

inline half q4_exl3_val(ushort state, uint codebook) {
    uint x = uint(state) * (codebook == 2u ? 0x83DCD12Du : codebook == 1u ? 0xCBAC1FEDu : 89226354u);
    if (codebook == 2u) {
        const uchar4 b = as_type<uchar4>(x);
        const uint h = 1024u + uint(b.x) + uint(b.y) + uint(b.z) + uint(b.w);
        return half(fma(float(h), float(as_type<half>(ushort(0x1EEE))), float(as_type<half>(ushort(0xC931)))));
    }
    if (codebook == 0u) x += 64248484u;
    x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    return half(float(as_type<half>(ushort(x))) + float(as_type<half>(ushort(x >> 16))));
}

inline uint q4_exl3_word_u16(const device ushort* tile, uint i) {
    return uint(tile[2u * i]) | (uint(tile[2u * i + 1u]) << 16);
}

inline ushort q4_exl3_mapped_u16(const device ushort* tile, uint map) {
    const uint wi = map & 63u;
    const uint off = (map >> 6) & 31u;
    const uint lo = q4_exl3_word_u16(tile, wi);
    const uint hi = q4_exl3_word_u16(tile, map >> 11);
    const uint carry = (hi >> ((32u - off) & 31u)) & (0u - uint(off != 0u));
    return ushort(((lo << off) | carry) >> 16);
}

inline void q4_exl3_hadamard(thread float (&v)[4], uint lane) {
    for (uint d = 1u; d < 32u; d <<= 1) {
        for (uint j = 0u; j < 4u; ++j) {
            const float peer = simd_shuffle_xor(v[j], ushort(d));
            v[j] = (lane & d) ? peer - v[j] : v[j] + peer;
        }
    }
    const float a = v[0], b = v[1], c = v[2], d = v[3];
    v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
    const float e = v[0], f = v[1], g = v[2], h = v[3];
    v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}

// Fast 4.0 bpw (halves == 8) mul1 inner tile dot: coalesced TG tile load, pure 32-bit constant shifts.
inline float q4_exl3_tile_4bpw_mul1(
    const threadgroup uint* tile,
    const threadgroup half* xp,
    uint wi0,
    bool hi_half
) {
    const half4 xv0 = *(const threadgroup half4*)(xp + 0u);
    const half4 xv1 = *(const threadgroup half4*)(xp + 4u);
    const half4 xv2 = *(const threadgroup half4*)(xp + 8u);
    const half4 xv3 = *(const threadgroup half4*)(xp + 12u);
    const uint w0 = tile[wi0];
    const uint w1 = tile[(wi0 + 1u) & 31u];
    const uint w2 = tile[(wi0 + 2u) & 31u];
    const uint w3 = tile[(wi0 + 3u) & 31u];
    float acc = 0.0f;
    if (hi_half) {
        acc = fma(float(xv0[0]), q4_exl3_mul1(ushort(w0 >> 12)), acc);
        acc = fma(float(xv0[1]), q4_exl3_mul1(ushort(w0 >> 8)), acc);
        acc = fma(float(xv2[0]), q4_exl3_mul1(ushort(w0 >> 4)), acc);
        acc = fma(float(xv2[1]), q4_exl3_mul1(ushort(w0)), acc);

        acc = fma(float(xv0[2]), q4_exl3_mul1(ushort(w1 >> 12)), acc);
        acc = fma(float(xv0[3]), q4_exl3_mul1(ushort(w1 >> 8)), acc);
        acc = fma(float(xv2[2]), q4_exl3_mul1(ushort(w1 >> 4)), acc);
        acc = fma(float(xv2[3]), q4_exl3_mul1(ushort(w1)), acc);

        acc = fma(float(xv1[0]), q4_exl3_mul1(ushort(w2 >> 12)), acc);
        acc = fma(float(xv1[1]), q4_exl3_mul1(ushort(w2 >> 8)), acc);
        acc = fma(float(xv3[0]), q4_exl3_mul1(ushort(w2 >> 4)), acc);
        acc = fma(float(xv3[1]), q4_exl3_mul1(ushort(w2)), acc);

        acc = fma(float(xv1[2]), q4_exl3_mul1(ushort(w3 >> 12)), acc);
        acc = fma(float(xv1[3]), q4_exl3_mul1(ushort(w3 >> 8)), acc);
        acc = fma(float(xv3[2]), q4_exl3_mul1(ushort(w3 >> 4)), acc);
        acc = fma(float(xv3[3]), q4_exl3_mul1(ushort(w3)), acc);
    } else {
        const uint w4 = tile[(wi0 + 4u) & 31u];
        acc = fma(float(xv0[0]), q4_exl3_mul1(ushort((w0 << 4) | (w1 >> 28))), acc);
        acc = fma(float(xv0[1]), q4_exl3_mul1(ushort((w0 << 8) | (w1 >> 24))), acc);
        acc = fma(float(xv2[0]), q4_exl3_mul1(ushort((w0 << 12) | (w1 >> 20))), acc);
        acc = fma(float(xv2[1]), q4_exl3_mul1(ushort((w0 << 16) | (w1 >> 16))), acc);

        acc = fma(float(xv0[2]), q4_exl3_mul1(ushort((w1 << 4) | (w2 >> 28))), acc);
        acc = fma(float(xv0[3]), q4_exl3_mul1(ushort((w1 << 8) | (w2 >> 24))), acc);
        acc = fma(float(xv2[2]), q4_exl3_mul1(ushort((w1 << 12) | (w2 >> 20))), acc);
        acc = fma(float(xv2[3]), q4_exl3_mul1(ushort((w1 << 16) | (w2 >> 16))), acc);

        acc = fma(float(xv1[0]), q4_exl3_mul1(ushort((w2 << 4) | (w3 >> 28))), acc);
        acc = fma(float(xv1[1]), q4_exl3_mul1(ushort((w2 << 8) | (w3 >> 24))), acc);
        acc = fma(float(xv3[0]), q4_exl3_mul1(ushort((w2 << 12) | (w3 >> 20))), acc);
        acc = fma(float(xv3[1]), q4_exl3_mul1(ushort((w2 << 16) | (w3 >> 16))), acc);

        acc = fma(float(xv1[2]), q4_exl3_mul1(ushort((w3 << 4) | (w4 >> 28))), acc);
        acc = fma(float(xv1[3]), q4_exl3_mul1(ushort((w3 << 8) | (w4 >> 24))), acc);
        acc = fma(float(xv3[2]), q4_exl3_mul1(ushort((w3 << 12) | (w4 >> 20))), acc);
        acc = fma(float(xv3[3]), q4_exl3_mul1(ushort((w3 << 16) | (w4 >> 16))), acc);
    }
    return acc;
}

// Fast 8.0 bpw (halves == 16) mul1 inner tile dot: coalesced uint4 TG tile load, byte-aligned constant shifts.
inline float q4_exl3_tile_8bpw_mul1(
    const threadgroup uint* tile,
    const threadgroup half* xp,
    uint b0
) {
    const half4 xv0 = *(const threadgroup half4*)(xp + 0u);
    const half4 xv1 = *(const threadgroup half4*)(xp + 4u);
    const half4 xv2 = *(const threadgroup half4*)(xp + 8u);
    const half4 xv3 = *(const threadgroup half4*)(xp + 12u);
    float acc = 0.0f;
    {
        const uint prev = tile[(b0 - 1u) & 63u];
        const uint cur = tile[b0];
        acc = fma(float(xv0[0]), q4_exl3_mul1(ushort((prev << 8) | (cur >> 24))), acc);
        acc = fma(float(xv0[1]), q4_exl3_mul1(ushort(cur >> 16)), acc);
        acc = fma(float(xv2[0]), q4_exl3_mul1(ushort(cur >> 8)), acc);
        acc = fma(float(xv2[1]), q4_exl3_mul1(ushort(cur)), acc);
    }
    {
        const uint prev = tile[b0 + 1u];
        const uint cur = tile[b0 + 2u];
        acc = fma(float(xv0[2]), q4_exl3_mul1(ushort((prev << 8) | (cur >> 24))), acc);
        acc = fma(float(xv0[3]), q4_exl3_mul1(ushort(cur >> 16)), acc);
        acc = fma(float(xv2[2]), q4_exl3_mul1(ushort(cur >> 8)), acc);
        acc = fma(float(xv2[3]), q4_exl3_mul1(ushort(cur)), acc);
    }
    {
        const uint prev = tile[b0 + 3u];
        const uint cur = tile[b0 + 4u];
        acc = fma(float(xv1[0]), q4_exl3_mul1(ushort((prev << 8) | (cur >> 24))), acc);
        acc = fma(float(xv1[1]), q4_exl3_mul1(ushort(cur >> 16)), acc);
        acc = fma(float(xv3[0]), q4_exl3_mul1(ushort(cur >> 8)), acc);
        acc = fma(float(xv3[1]), q4_exl3_mul1(ushort(cur)), acc);
    }
    {
        const uint prev = tile[b0 + 5u];
        const uint cur = tile[b0 + 6u];
        acc = fma(float(xv1[2]), q4_exl3_mul1(ushort((prev << 8) | (cur >> 24))), acc);
        acc = fma(float(xv1[3]), q4_exl3_mul1(ushort(cur >> 16)), acc);
        acc = fma(float(xv3[2]), q4_exl3_mul1(ushort(cur >> 8)), acc);
        acc = fma(float(xv3[3]), q4_exl3_mul1(ushort(cur)), acc);
    }
    return acc;
}

// Fast 4.0 bpw (halves == 8) generic codebook tile dot.
inline float q4_exl3_tile_4bpw(
    const device uint* tile,
    const device half* x_ptr,
    uint wi0,
    uint sh,
    uint codebook
) {
    const half4 xv0 = *(const device half4*)(x_ptr + 0u);
    const half4 xv1 = *(const device half4*)(x_ptr + 4u);
    const half4 xv2 = *(const device half4*)(x_ptr + 8u);
    const half4 xv3 = *(const device half4*)(x_ptr + 12u);
    const uint w0 = tile[wi0];
    const uint w1 = tile[(wi0 + 1u) & 31u];
    const uint w2 = tile[(wi0 + 2u) & 31u];
    const uint w3 = tile[(wi0 + 3u) & 31u];
    const uint w4 = tile[(wi0 + 4u) & 31u];
    float acc = 0.0f;
    {
        const ulong u = (ulong(w0) << 32) | ulong(w1);
        acc = fma(float(xv0[0]), float(q4_exl3_val(ushort(u >> sh), codebook)), acc);
        acc = fma(float(xv0[1]), float(q4_exl3_val(ushort(u >> (sh - 4u)), codebook)), acc);
        acc = fma(float(xv2[0]), float(q4_exl3_val(ushort(u >> (sh - 8u)), codebook)), acc);
        acc = fma(float(xv2[1]), float(q4_exl3_val(ushort(u >> (sh - 12u)), codebook)), acc);
    }
    {
        const ulong u = (ulong(w1) << 32) | ulong(w2);
        acc = fma(float(xv0[2]), float(q4_exl3_val(ushort(u >> sh), codebook)), acc);
        acc = fma(float(xv0[3]), float(q4_exl3_val(ushort(u >> (sh - 4u)), codebook)), acc);
        acc = fma(float(xv2[2]), float(q4_exl3_val(ushort(u >> (sh - 8u)), codebook)), acc);
        acc = fma(float(xv2[3]), float(q4_exl3_val(ushort(u >> (sh - 12u)), codebook)), acc);
    }
    {
        const ulong u = (ulong(w2) << 32) | ulong(w3);
        acc = fma(float(xv1[0]), float(q4_exl3_val(ushort(u >> sh), codebook)), acc);
        acc = fma(float(xv1[1]), float(q4_exl3_val(ushort(u >> (sh - 4u)), codebook)), acc);
        acc = fma(float(xv3[0]), float(q4_exl3_val(ushort(u >> (sh - 8u)), codebook)), acc);
        acc = fma(float(xv3[1]), float(q4_exl3_val(ushort(u >> (sh - 12u)), codebook)), acc);
    }
    {
        const ulong u = (ulong(w3) << 32) | ulong(w4);
        acc = fma(float(xv1[2]), float(q4_exl3_val(ushort(u >> sh), codebook)), acc);
        acc = fma(float(xv1[3]), float(q4_exl3_val(ushort(u >> (sh - 4u)), codebook)), acc);
        acc = fma(float(xv3[2]), float(q4_exl3_val(ushort(u >> (sh - 8u)), codebook)), acc);
        acc = fma(float(xv3[3]), float(q4_exl3_val(ushort(u >> (sh - 12u)), codebook)), acc);
    }
    return acc;
}

template <uint SG_COUNT>
inline void q4_exl3_matmul_ksplit(
    const device half* x_rot,
    const device Qwen4Exl3Expert* desc,
    const device uint* picks,
    device float* sums,
    uint k_dim,
    uint n_dim,
    uint num_experts,
    uint pair,
    uint nb,
    uint sg,
    uint lane,
    threadgroup float (&part)[SG_COUNT][32],
    threadgroup uint (&tile_s)[SG_COUNT][2][64],
    threadgroup half (&x_s)[SG_COUNT][16]
) {
    const uint expert = picks[pair];
    if (expert >= num_experts) {
        if (sg == 0u) sums[ulong(pair) * n_dim + nb + lane] = 0.0f;
        return;
    }
    const device Qwen4Exl3Expert* d = desc + expert;
    const device uchar* data = d->trellis;
    const ulong ks = d->tile_k_stride;
    const ulong ns = d->tile_n_stride;
    const uint halves = d->halves;
    const uint codebook = d->codebook;
    const uint cc = lane & 15u;
    const uint half_id = lane >> 4;
    const ulong tile_col = ulong(nb >> 4) + ulong(half_id);
    const uint k_tiles = k_dim >> 4;
    const uint k_per = (k_tiles + SG_COUNT - 1u) / SG_COUNT;
    const uint kt0 = sg * k_per;
    const uint kt1 = min(k_tiles, kt0 + k_per);
    const device half* xr = x_rot + ulong(pair) * k_dim;
    float acc = 0.0f;
    if (halves == 8u && codebook == 2u && ((ks | ns) & 7u) == 0u) {
        const uint wi0 = (4u * (cc & 7u) - (cc < 8u ? 1u : 0u)) & 31u;
        const bool hi_half = (cc >= 8u);
        const device uchar* col_base = data + tile_col * ns;
        for (uint kt = kt0; kt < kt1; ++kt) {
            const device uint2* t2 = reinterpret_cast<const device uint2*>(col_base + ulong(kt) * ks);
            const uint2 v = t2[cc];
            tile_s[sg][half_id][2u * cc] = v.x;
            tile_s[sg][half_id][2u * cc + 1u] = v.y;
            if (lane < 16u) x_s[sg][lane] = xr[(kt << 4) + lane];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            acc += q4_exl3_tile_4bpw_mul1(tile_s[sg][half_id], x_s[sg], wi0, hi_half);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (halves == 16u && codebook == 2u && ((ks | ns) & 15u) == 0u) {
        const uint b0 = 8u * (cc & 7u) + (cc >> 3);
        const device uchar* col_base = data + tile_col * ns;
        for (uint kt = kt0; kt < kt1; ++kt) {
            const device uint4* t4 = reinterpret_cast<const device uint4*>(col_base + ulong(kt) * ks);
            const uint4 v = t4[cc];
            tile_s[sg][half_id][4u * cc + 0u] = v.x;
            tile_s[sg][half_id][4u * cc + 1u] = v.y;
            tile_s[sg][half_id][4u * cc + 2u] = v.z;
            tile_s[sg][half_id][4u * cc + 3u] = v.w;
            if (lane < 16u) x_s[sg][lane] = xr[(kt << 4) + lane];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            acc += q4_exl3_tile_8bpw_mul1(tile_s[sg][half_id], x_s[sg], b0);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (halves == 8u && ((ks | ns) & 3u) == 0u) {
        const uint wi0 = (4u * (cc & 7u) - (cc < 8u ? 1u : 0u)) & 31u;
        const uint sh = (cc >= 8u) ? 44u : 28u;
        const device uchar* col_base = data + tile_col * ns;
        for (uint kt = kt0; kt < kt1; ++kt) {
            const device uint* tile = reinterpret_cast<const device uint*>(col_base + ulong(kt) * ks);
            acc += q4_exl3_tile_4bpw(tile, xr + (kt << 4), wi0, sh, codebook);
        }
    } else {
        const uint ring = 128u * halves;
        uint maps[16];
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            const uint m = (i & 7u) >> 1;
            const uint n = (i & 1u) + 2u * ((i >> 3) & 1u);
            const uint p = (4u * (cc & 7u) + m) * 8u + 4u * (cc >> 3) + n;
            const uint end = ((p + 1u) * halves - ((halves & 1u) ? ((p + 1u) & 1u) : 0u)) >> 1;
            const uint start = (end + ring - 16u) % ring;
            const uint wi = start >> 5;
            const uint off = start & 31u;
            const uint next = wi + 1u == 4u * halves ? 0u : wi + 1u;
            maps[i] = wi | (off << 6) | (next << 11);
        }
        const device uchar* col_base = data + tile_col * ns;
        for (uint kt = kt0; kt < kt1; ++kt) {
            const device ushort* tile = reinterpret_cast<const device ushort*>(col_base + ulong(kt) * ks);
            const device half* xp = xr + (kt << 4);
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                const ushort st = q4_exl3_mapped_u16(tile, maps[i]);
                acc = fma(float(xp[i]), float(q4_exl3_val(st, codebook)), acc);
            }
        }
    }
    part[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float total = part[0][lane];
        #pragma unroll
        for (uint s = 1u; s < SG_COUNT; ++s) total += part[s][lane];
        sums[ulong(pair) * n_dim + nb + lane] = total;
    }
}

// 1. Fused gate + up input rotation: reads x once and emits rotated half inputs for both projections.
[[kernel, max_total_threads_per_threadgroup(64)]] void qwen4_moe_exl3_rot_gu_in(
    const device ushort* x [[buffer(0)]],
    const device Qwen4Exl3Expert* desc_g [[buffer(1)]],
    const device Qwen4Exl3Expert* desc_u [[buffer(2)]],
    const device uint* picks [[buffer(3)]],
    device half* x_rot_g [[buffer(4)]],
    device half* x_rot_u [[buffer(5)]],
    constant Qwen4Exl3Args& a [[buffer(6)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint pair = tg.y;
    const uint pairs = a.rows * a.top_k;
    if (pair >= pairs) return;
    const uint expert = picks[pair];
    if (expert >= a.num_experts) return;
    const uint row = pair / a.top_k;
    const uint base = tg.x * 128u;
    const device Qwen4Exl3Expert* d = (sg == 0u ? desc_g : desc_u) + expert;
    device half* dst = (sg == 0u ? x_rot_g : x_rot_u) + ulong(pair) * a.hidden;
    float v[4];
    for (uint j = 0u; j < 4u; ++j) {
        const uint k = base + lane + 32u * j;
        v[j] = as_type<float>(uint(x[ulong(row) * a.hidden + k]) << 16) * q4_exl3_scale(d->su, k, d->su_signs);
    }
    q4_exl3_hadamard(v, lane);
    for (uint j = 0u; j < 4u; ++j) {
        dst[base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
    }
}

// 2. Unified gate + up EXL3 matmul (tg.z = 0 gate, tg.z = 1 up), 4-simdgroup K-split, zero-LUT decode.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_exl3_gu_matmul(
    const device half* x_rot_g [[buffer(0)]],
    const device half* x_rot_u [[buffer(1)]],
    const device Qwen4Exl3Expert* desc_g [[buffer(2)]],
    const device Qwen4Exl3Expert* desc_u [[buffer(3)]],
    const device uint* picks [[buffer(4)]],
    device float* sums_g [[buffer(5)]],
    device float* sums_u [[buffer(6)]],
    constant Qwen4Exl3Args& a [[buffer(7)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    const uint pairs = a.rows * a.top_k;
    if (tg.y >= pairs) return;
    threadgroup float part[4][32];
    threadgroup uint tile_s[4][2][64];
    threadgroup half x_s[4][16];
    if (tg.z == 0u) {
        q4_exl3_matmul_ksplit<4u>(x_rot_g, desc_g, picks, sums_g, a.hidden, a.moe_inter, a.num_experts, tg.y, tg.x * 32u, sg, lane, part, tile_s, x_s);
    } else {
        q4_exl3_matmul_ksplit<4u>(x_rot_u, desc_u, picks, sums_u, a.hidden, a.moe_inter, a.num_experts, tg.y, tg.x * 32u, sg, lane, part, tile_s, x_s);
    }
}

// 3. Fused gate/up rotate_out + SwiGLU + down rotate_in: replaces 4 kernels with 1 pass.
[[kernel, max_total_threads_per_threadgroup(64)]] void qwen4_moe_exl3_swiglu_rot_in(
    const device float* sums_g [[buffer(0)]],
    const device float* sums_u [[buffer(1)]],
    const device Qwen4Exl3Expert* desc_g [[buffer(2)]],
    const device Qwen4Exl3Expert* desc_u [[buffer(3)]],
    const device Qwen4Exl3Expert* desc_d [[buffer(4)]],
    const device uint* picks [[buffer(5)]],
    device half* act_rot [[buffer(6)]],
    constant Qwen4Exl3Args& a [[buffer(7)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint t [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint pair = tg.y;
    const uint pairs = a.rows * a.top_k;
    if (pair >= pairs) return;
    const uint expert = picks[pair];
    if (expert >= a.num_experts) return;
    const uint base = tg.x * 128u;
    const device Qwen4Exl3Expert* d = (sg == 0u ? desc_g : desc_u) + expert;
    const device float* sums = (sg == 0u ? sums_g : sums_u) + ulong(pair) * a.moe_inter;
    threadgroup float rot[2][128];
    threadgroup ushort act_bf[128];
    float v[4];
    for (uint j = 0u; j < 4u; ++j) v[j] = sums[base + lane + 32u * j];
    q4_exl3_hadamard(v, lane);
    for (uint j = 0u; j < 4u; ++j) {
        const uint n = base + lane + 32u * j;
        float out = (v[j] * 0.08838834764831845f) * q4_exl3_scale(d->sv, n, d->sv_signs);
        if (d->has_bias) out += float(d->bias[n]);
        rot[sg][lane + 32u * j] = out;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = t; c < 128u; c += 64u) {
        const float gv = float(bfloat(rot[0][c]));
        const float uv = float(bfloat(rot[1][c]));
        const float e = exp(-abs(gv));
        const float silu = float(bfloat((gv < 0.0f ? gv * e : gv) / (1.0f + e)));
        act_bf[c] = as_type<ushort>(bfloat(silu * uv));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;
    const device Qwen4Exl3Expert* dd = desc_d + expert;
    for (uint j = 0u; j < 4u; ++j) {
        const uint k = base + lane + 32u * j;
        v[j] = as_type<float>(uint(act_bf[lane + 32u * j]) << 16) * q4_exl3_scale(dd->su, k, dd->su_signs);
    }
    q4_exl3_hadamard(v, lane);
    device half* dst = act_rot + ulong(pair) * a.moe_inter;
    for (uint j = 0u; j < 4u; ++j) {
        dst[base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
    }
}

// 4. Down projection EXL3 matmul, 4-simdgroup K-split, zero-LUT decode.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_exl3_down_matmul(
    const device half* act_rot [[buffer(0)]],
    const device Qwen4Exl3Expert* desc_d [[buffer(1)]],
    const device uint* picks [[buffer(2)]],
    device float* sums_d [[buffer(3)]],
    constant Qwen4Exl3Args& a [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint pairs = a.rows * a.top_k;
    if (tg.y >= pairs) return;
    threadgroup float part[4][32];
    threadgroup uint tile_s[4][2][64];
    threadgroup half x_s[4][16];
    q4_exl3_matmul_ksplit<4u>(act_rot, desc_d, picks, sums_d, a.moe_inter, a.hidden, a.num_experts, tg.y, tg.x * 32u, sg, lane, part, tile_s, x_s);
}

// 0. Fast 32-thread SIMD top-8 router (bit-exact with q4_route: lowest expert id on ties, BF16 weights).
[[kernel, max_total_threads_per_threadgroup(32)]] void qwen4_moe_exl3_route(
    const device bfloat* logits [[buffer(0)]],
    device int* picks [[buffer(1)]],
    device bfloat* weights [[buffer(2)]],
    constant Qwen4Exl3Args& a [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= a.rows || a.num_experts != 256u || a.top_k != 8u) return;
    const device bfloat* lr = logits + ulong(row) * 256u;
    float v[8];
    for (uint j = 0u; j < 8u; ++j) v[j] = float(lr[j * 32u + lane]);
    int ids[8];
    float vals[8];
    for (uint r = 0u; r < 8u; ++r) {
        float best = -INFINITY;
        int bid = 256;
        for (uint j = 0u; j < 8u; ++j) {
            const int e = int(j * 32u + lane);
            const float x = v[j];
            if (bid == 256 || x > best || (isnan(x) && !isnan(best)) || (x == best && e < bid)) {
                best = x;
                bid = e;
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1) {
            const float ob = simd_shuffle_xor(best, ushort(off));
            const int oi = simd_shuffle_xor(bid, ushort(off));
            if (ob > best || (isnan(ob) && !isnan(best)) || ((ob == best || (isnan(ob) && isnan(best))) && oi < bid)) {
                best = ob;
                bid = oi;
            }
        }
        ids[r] = bid;
        vals[r] = best;
        if (int(lane) == (bid & 31)) v[uint(bid) >> 5] = -INFINITY;
    }
    if (lane == 0u) {
        const float hi = vals[0];
        float sum = 0.0f;
        for (uint j = 0u; j < 8u; ++j) {
            vals[j] = precise::exp(vals[j] - hi);
            sum += vals[j];
        }
        const ulong base = ulong(row) * 8u;
        for (uint j = 0u; j < 8u; ++j) {
            picks[base + j] = ids[j];
            weights[base + j] = bfloat(vals[j] / sum);
        }
    }
}

// 5. Fused down rotate_out + weighted top-k combine + gated shared expert add into final BF16 y (matches q4_mix).
[[kernel, max_total_threads_per_threadgroup(32)]] void qwen4_moe_exl3_rot_out_combine(
    const device float* sums_d [[buffer(0)]],
    const device Qwen4Exl3Expert* desc_d [[buffer(1)]],
    const device uint* picks [[buffer(2)]],
    const device bfloat* weights [[buffer(3)]],
    const device bfloat* shared_out [[buffer(4)]],
    const device bfloat* shared_gate [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    constant Qwen4Exl3Args& a [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint row = tg.y;
    if (row >= a.rows) return;
    const uint base = tg.x * 128u;
    const ulong pair_base = ulong(row) * a.top_k;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint s = 0u; s < a.top_k; ++s) {
        const ulong pair = pair_base + s;
        const uint expert = picks[pair];
        if (expert >= a.num_experts) continue;
        const device Qwen4Exl3Expert* dd = desc_d + expert;
        const device float* sr = sums_d + pair * a.hidden;
        float v[4];
        for (uint j = 0u; j < 4u; ++j) v[j] = sr[base + lane + 32u * j];
        q4_exl3_hadamard(v, lane);
        const float w = float(weights[pair]);
        for (uint j = 0u; j < 4u; ++j) {
            const uint col = base + lane + 32u * j;
            float val = (v[j] * 0.08838834764831845f) * q4_exl3_scale(dd->sv, col, dd->sv_signs);
            if (dd->has_bias) val += float(dd->bias[col]);
            acc[j] += float(bfloat(float(bfloat(val)) * w));
        }
    }
    const float g = (a.has_shared != 0u) ? float(bfloat(1.0f / (1.0f + precise::exp(-float(shared_gate[row]))))) : 0.0f;
    const device bfloat* sh = shared_out + ulong(row) * a.hidden;
    device bfloat* yr = out + ulong(row) * a.hidden;
    for (uint j = 0u; j < 4u; ++j) {
        float val = float(bfloat(acc[j]));
        if (a.has_shared != 0u) {
            val += float(bfloat(float(sh[base + lane + 32u * j]) * g));
        }
        yr[base + lane + 32u * j] = bfloat(val);
    }
}
