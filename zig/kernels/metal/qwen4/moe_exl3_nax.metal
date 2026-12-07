// Metal 4 NAX direct-L1 compact-TG bucketed EXL3 MoE matmul (4.0 bpw mcg/mul1, 1KB/512B m1 + bucketed m8).
#include <metal_stdlib>
#pragma METAL fp contract(off)
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct Qwen4Exl3NaxArgs {
    uint rows;
    uint hidden;
    uint num_experts;
    uint top_k;
    uint moe_inter;
    uint use_buckets;
};

struct Qwen4Exl3NaxExpert {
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

struct Qwen4Exl3Bucket {
    uint expert;
    uint offset;
    uint count;
    uint pad;
};

// Groups active (row, slot) pairs by expert id into <=8-row NAX buckets so shared experts decode once per batch.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_moe_exl3_bucket(
    const device int* picks [[buffer(0)]],
    device Qwen4Exl3Bucket* buckets [[buffer(1)]],
    device uint* bucket_pairs [[buffer(2)]],
    device uint* bucket_count [[buffer(3)]],
    constant Qwen4Exl3NaxArgs& a [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];
    const uint ne = min(a.num_experts, 512u);
    const uint pairs = a.rows * a.top_k;
    for (uint e = tid; e < ne; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < pairs; p += 256u) {
        const int e = picks[p];
        if (e >= 0 && uint(e) < ne) {
            atomic_fetch_add_explicit(&counts[uint(e)], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint off = 0u;
        uint nb = 0u;
        for (uint e = 0u; e < ne; ++e) {
            const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            atomic_store_explicit(&cursors[e], off, memory_order_relaxed);
            uint rem = c;
            uint cur = off;
            while (rem > 0u) {
                const uint take = min(rem, 8u);
                buckets[nb++] = { e, cur, take, 0u };
                cur += take;
                rem -= take;
            }
            off += c;
        }
        bucket_count[0] = nb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < pairs; p += 256u) {
        const int e = picks[p];
        if (e >= 0 && uint(e) < ne) {
            const uint slot = atomic_fetch_add_explicit(&cursors[uint(e)], 1u, memory_order_relaxed);
            bucket_pairs[slot] = p;
        }
    }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
inline short2 q4_nax_frag_home(ushort l) {
    return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

inline half q4_nax_mcg_half(uint s) {
    const uint x = ((s * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const half2 p = as_type<half2>(x);
    return p.x + p.y;
}

inline half2 q4_nax_mul1_h2(uint s0, uint s1) {
    const uint x0 = s0 * 0x83DCD12Du, x1 = s1 * 0x83DCD12Du;
    const uint t0 = (x0 & 0x00FF00FFu) + ((x0 >> 8) & 0x00FF00FFu);
    const uint t1 = (x1 & 0x00FF00FFu) + ((x1 >> 8) & 0x00FF00FFu);
    const uint h0 = (t0 + (t0 << 16)) >> 16, h1 = (t1 + (t1 << 16)) & 0xFFFF0000u;
    return fma(as_type<half2>(0x64006400u | h0 | h1),
               half2(as_type<half>(ushort(0x1EEE))), half2(as_type<half>(ushort(0xC931))));
}

// Direct-L1 3-word 4.0 bpw NAX fragment decode (zero TG-SRAM, zero inner barriers).
template <bool IS_MCG, typename R>
inline void q4_nax_decode_4bpw_dev(
    const device uint* t0,
    uint s0, uint s1, uint s2, uint sl,
    thread R& right
) {
    const device uint* t1 = t0 + 32u;
    const uint a0 = t0[s0], a1 = t0[s1], a2 = t0[s2];
    const uint b0 = t1[s0], b1 = t1[s1], b2 = t1[s2];
    auto pair = [&](uint sa, uint sb) -> half2 {
        if constexpr (IS_MCG) return half2(q4_nax_mcg_half(sa), q4_nax_mcg_half(sb));
        else return q4_nax_mul1_h2(sa, sb);
    };
    half2 h;
    {
        const ulong p0 = ((ulong(a0) << 32) | ulong(a1)) << sl;
        h = pair(uint(ushort(p0 >> 28u)), uint(ushort(p0 >> 24u))); right[0] = h.x; right[1] = h.y;
        h = pair(uint(ushort(p0 >> 12u)), uint(ushort(p0 >> 8u)));  right[4] = h.x; right[5] = h.y;
    }
    {
        const ulong p1 = ((ulong(a1) << 32) | ulong(a2)) << sl;
        h = pair(uint(ushort(p1 >> 28u)), uint(ushort(p1 >> 24u))); right[2] = h.x; right[3] = h.y;
        h = pair(uint(ushort(p1 >> 12u)), uint(ushort(p1 >> 8u)));  right[6] = h.x; right[7] = h.y;
    }
    {
        const ulong q0 = ((ulong(b0) << 32) | ulong(b1)) << sl;
        h = pair(uint(ushort(q0 >> 28u)), uint(ushort(q0 >> 24u))); right[8] = h.x; right[9] = h.y;
        h = pair(uint(ushort(q0 >> 12u)), uint(ushort(q0 >> 8u)));  right[12] = h.x; right[13] = h.y;
    }
    {
        const ulong q1 = ((ulong(b1) << 32) | ulong(b2)) << sl;
        h = pair(uint(ushort(q1 >> 28u)), uint(ushort(q1 >> 24u))); right[10] = h.x; right[11] = h.y;
        h = pair(uint(ushort(q1 >> 12u)), uint(ushort(q1 >> 8u)));  right[14] = h.x; right[15] = h.y;
    }
}

// Direct-L1 byte-aligned 8.0 bpw NAX fragment decode (zero TG-SRAM, zero inner barriers).
template <bool IS_MCG, typename R>
inline void q4_nax_decode_8bpw_dev(
    const device uint* t0,
    uint w0,
    bool hi,
    thread R& right
) {
    const device uint* t1 = t0 + 64u;
    auto pair = [&](uint sa, uint sb) -> half2 {
        if constexpr (IS_MCG) return half2(q4_nax_mcg_half(sa), q4_nax_mcg_half(sb));
        else return q4_nax_mul1_h2(sa, sb);
    };
    auto decode_one = [&](const device uint* tile, uint base) {
        const uint4 v = *(const device uint4*)(tile + w0);
        half2 h;
        if (!hi) {
            const uint wm = tile[(w0 - 1u) & 63u];
            h = pair(uint(ushort((wm << 8) | (v.x >> 24))), uint(ushort(v.x >> 16)));   right[base + 0u] = h.x; right[base + 1u] = h.y;
            h = pair(uint(ushort((v.x << 8) | (v.y >> 24))), uint(ushort(v.y >> 16)));  right[base + 4u] = h.x; right[base + 5u] = h.y;
            h = pair(uint(ushort((v.y << 8) | (v.z >> 24))), uint(ushort(v.z >> 16)));  right[base + 2u] = h.x; right[base + 3u] = h.y;
            h = pair(uint(ushort((v.z << 8) | (v.w >> 24))), uint(ushort(v.w >> 16)));  right[base + 6u] = h.x; right[base + 7u] = h.y;
        } else {
            h = pair(uint(ushort(v.x >> 8)), uint(ushort(v.x)));  right[base + 0u] = h.x; right[base + 1u] = h.y;
            h = pair(uint(ushort(v.y >> 8)), uint(ushort(v.y)));  right[base + 4u] = h.x; right[base + 5u] = h.y;
            h = pair(uint(ushort(v.z >> 8)), uint(ushort(v.z)));  right[base + 2u] = h.x; right[base + 3u] = h.y;
            h = pair(uint(ushort(v.w >> 8)), uint(ushort(v.w)));  right[base + 6u] = h.x; right[base + 7u] = h.y;
        }
    };
    decode_one(t0, 0u);
    decode_one(t1, 8u);
}

template <bool IS_MCG, bool IS_8BPW, uint SK, uint MAX_M>
inline void q4_nax_moe_impl(
    const device half* X,
    const device Qwen4Exl3NaxExpert* desc,
    const device int* picks,
    const device Qwen4Exl3Bucket* buckets,
    const device uint* bucket_pairs,
    const device uint* bucket_count,
    device float* sums,
    uint k_dim,
    uint n_dim,
    uint num_experts,
    uint tg_x,
    uint tg_y,
    ushort sg,
    ushort lane,
    threadgroup float* part
) {
    constexpr bool BUCKETED = (MAX_M > 1u);
    uint expert = 0u;
    uint b_off = 0u;
    uint count = 1u;
    if constexpr (BUCKETED) {
        if (tg_y >= bucket_count[0]) return;
        const Qwen4Exl3Bucket b = buckets[tg_y];
        expert = b.expert;
        b_off = b.offset;
        count = b.count;
    } else {
        const int e = picks[tg_y];
        if (e < 0 || uint(e) >= num_experts) {
            if (sg == 0u) sums[ulong(tg_y) * n_dim + 32u * tg_x + lane] = 0.0f;
            return;
        }
        expert = uint(e);
    }
    constexpr uint TILE_B = IS_8BPW ? 512u : 256u;
    const device Qwen4Exl3NaxExpert* d = desc + expert;
    const uint w0 = 32u * tg_x;
    const uint k_tiles = k_dim >> 4;
    const uint kt0 = (k_tiles * uint(sg)) / SK;
    const uint kt1 = (k_tiles * (uint(sg) + 1u)) / SK;
    const uint steps = kt1 - kt0;
    const short2 home = q4_nax_frag_home(lane);
    const uint hx = uint(home.x), hy = uint(home.y);
    const uint s0 = (4u * hy + 2u * (uint(lane) & 1u) + 31u) & 31u;
    const uint s1 = (s0 + 1u) & 31u;
    const uint s2 = (s0 + 2u) & 31u;
    const uint sl = uint(lane) & 8u;
    const uint w0_8 = 8u * hy + 4u * (uint(lane) & 1u);
    const bool hi_8 = (sl != 0u);
    const device uchar* r0 = d->trellis + ulong(tg_x) * d->tile_n_stride + ulong(kt0) * ulong(TILE_B);
    const bool live0 = BUCKETED ? (hy < count) : (hy == 0u);
    const uint pair_id = BUCKETED ? bucket_pairs[b_off + (live0 ? hy : 0u)] : tg_y;
    const device half* x0 = X + ulong(pair_id) * k_dim + hx + 16u * kt0;
    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
    left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0);
    for (uint step = 0u; step < steps; ++step) {
        const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
        x0 += 16u;
        if constexpr (IS_8BPW) q4_nax_decode_8bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), w0_8, hi_8, right);
        else q4_nax_decode_4bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), s0, s1, s2, sl, right);
        r0 += TILE_B;
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        op.run(left, right, acc);
    }
    if (live0) {
        const uint b = (uint(sg) * MAX_M + hy) * 32u + hx;
        for (short e = 0; e < 4; ++e) {
            part[b + uint(e)] = acc[e];
            part[b + 16u + uint(e)] = acc[8 + e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (BUCKETED) {
        for (uint r = uint(sg); r < count; r += SK) {
            float v = part[r * 32u + lane];
            #pragma unroll
            for (uint o = 1u; o < SK; ++o) v += part[(o * MAX_M + r) * 32u + lane];
            sums[ulong(bucket_pairs[b_off + r]) * n_dim + w0 + lane] = v;
        }
    } else if (sg == 0u) {
        float v = part[lane];
        #pragma unroll
        for (uint o = 1u; o < SK; ++o) v += part[o * 32u + lane];
        sums[ulong(tg_y) * n_dim + w0 + lane] = v;
    }
}

#define Q4_NAX_GU_KERNEL(NAME, IS_MCG, IS_8BPW, MAX_M, NP) \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME( \
    const device half* x_rot_g [[buffer(0)]], const device half* x_rot_u [[buffer(1)]], \
    const device Qwen4Exl3NaxExpert* desc_g [[buffer(2)]], const device Qwen4Exl3NaxExpert* desc_u [[buffer(3)]], \
    const device int* picks [[buffer(4)]], const device Qwen4Exl3Bucket* buckets [[buffer(5)]], \
    const device uint* bucket_pairs [[buffer(6)]], const device uint* bucket_count [[buffer(7)]], \
    device float* sums_g [[buffer(8)]], device float* sums_u [[buffer(9)]], \
    constant Qwen4Exl3NaxArgs& a [[buffer(10)]], \
    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
    threadgroup float part[NP]; \
    if (tg.z == 0u) q4_nax_moe_impl<IS_MCG, IS_8BPW, 8u, MAX_M>(x_rot_g, desc_g, picks, buckets, bucket_pairs, bucket_count, sums_g, a.hidden, a.moe_inter, a.num_experts, tg.x, tg.y, sg, lane, part); \
    else q4_nax_moe_impl<IS_MCG, IS_8BPW, 8u, MAX_M>(x_rot_u, desc_u, picks, buckets, bucket_pairs, bucket_count, sums_u, a.hidden, a.moe_inter, a.num_experts, tg.x, tg.y, sg, lane, part); \
}

#define Q4_NAX_DOWN_KERNEL(NAME, IS_MCG, IS_8BPW, MAX_M, NP) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device half* act_rot [[buffer(0)]], const device Qwen4Exl3NaxExpert* desc_d [[buffer(1)]], \
    const device int* picks [[buffer(2)]], const device Qwen4Exl3Bucket* buckets [[buffer(3)]], \
    const device uint* bucket_pairs [[buffer(4)]], const device uint* bucket_count [[buffer(5)]], \
    device float* sums_d [[buffer(6)]], constant Qwen4Exl3NaxArgs& a [[buffer(7)]], \
    uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
    threadgroup float part[NP]; \
    q4_nax_moe_impl<IS_MCG, IS_8BPW, 4u, MAX_M>(act_rot, desc_d, picks, buckets, bucket_pairs, bucket_count, sums_d, a.moe_inter, a.hidden, a.num_experts, tg.x, tg.y, sg, lane, part); \
}

Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m1_mcg, true, false, 1u, 256u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m8_mcg, true, false, 8u, 2048u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m1_mcg, true, false, 1u, 128u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m8_mcg, true, false, 8u, 1024u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m1_mul1, false, false, 1u, 256u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m8_mul1, false, false, 8u, 2048u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m1_mul1, false, false, 1u, 128u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m8_mul1, false, false, 8u, 1024u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m1_mul1_8bpw, false, true, 1u, 256u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m8_mul1_8bpw, false, true, 8u, 2048u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m1_mul1_8bpw, false, true, 1u, 128u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m8_mul1_8bpw, false, true, 8u, 1024u)
#endif
