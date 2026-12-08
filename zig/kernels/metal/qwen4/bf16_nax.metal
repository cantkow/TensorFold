// Prefill-only Metal 4 NAX BF16 GEMM (BK=64), fused shared gate+up+SwiGLU, and fused HC up-mix kernels (rows >= 32).
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct Qwen4Bf16NaxArgs { uint rows, n, k, ldy, col_off, act_mode, streams, pad0; };
struct Qwen4HcUpMixNaxArgs { uint rows, hidden, k, streams; };
struct Qwen4HcDownInjectNaxArgs { uint rows, n_down, n_inj, k, ldy_down, ldy_inj, streams, pad0; };

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

inline short2 q4_bnax_home(ushort l) {
    return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

inline bfloat q4_bnax_post(float x, uint act_mode, uint streams) {
    if (act_mode == 0u) return bfloat(x);
    const float divided = float(bfloat(float(bfloat(x)) / float(streams)));
    const float e = metal::precise::exp(-metal::abs(divided));
    if (act_mode == 2u) {
        const float sig = float(bfloat((divided < 0.0f ? e : 1.0f) / (1.0f + e)));
        return bfloat(2.0f * sig);
    }
    const float silu = (divided < 0.0f ? divided * e : divided) / (1.0f + e);
    return bfloat(silu);
}

inline void q4_bnax_store4(device bfloat* dst, float v0, float v1, float v2, float v3, uint col, uint n, bool vec_ok, uint act_mode, uint streams) {
    if (vec_ok && (col + 4u <= n)) {
        if (act_mode == 0u) {
            *(device bfloat4*)(dst + col) = bfloat4(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
        } else {
            *(device bfloat4*)(dst + col) = bfloat4(
                q4_bnax_post(v0, act_mode, streams),
                q4_bnax_post(v1, act_mode, streams),
                q4_bnax_post(v2, act_mode, streams),
                q4_bnax_post(v3, act_mode, streams)
            );
        }
        return;
    }
    const float vals[4] = { v0, v1, v2, v3 };
    #pragma unroll
    for (uint e = 0u; e < 4u; ++e) {
        if (col + e < n) dst[col + e] = q4_bnax_post(vals[e], act_mode, streams);
    }
}

template <typename CT>
inline void q4_bnax_load_a(thread CT& left, const threadgroup bfloat* base, uint ld, short2 h) {
    const threadgroup bfloat* q = base + uint(h.y) * ld + uint(h.x);
    const bfloat4 v0 = *(const threadgroup bfloat4*)q;
    const bfloat4 v1 = *(const threadgroup bfloat4*)(q + 8u * ld);
    left[0] = v0[0]; left[1] = v0[1]; left[2] = v0[2]; left[3] = v0[3];
    left[4] = v1[0]; left[5] = v1[1]; left[6] = v1[2]; left[7] = v1[3];
}

template <typename CT>
inline void q4_bnax_load_b(thread CT& right, const threadgroup bfloat* base, uint ld, short2 h) {
    const threadgroup bfloat* q0 = base + uint(h.y) * ld + uint(h.x);
    const threadgroup bfloat* q1 = base + (16u + uint(h.y)) * ld + uint(h.x);
    const bfloat4 r0 = *(const threadgroup bfloat4*)q0;
    const bfloat4 r1 = *(const threadgroup bfloat4*)(q0 + 8u * ld);
    const bfloat4 r2 = *(const threadgroup bfloat4*)q1;
    const bfloat4 r3 = *(const threadgroup bfloat4*)(q1 + 8u * ld);
    right[0] = r0[0]; right[1] = r0[1]; right[2] = r0[2]; right[3] = r0[3];
    right[4] = r1[0]; right[5] = r1[1]; right[6] = r1[2]; right[7] = r1[3];
    right[8] = r2[0]; right[9] = r2[1]; right[10] = r2[2]; right[11] = r2[3];
    right[12] = r3[0]; right[13] = r3[1]; right[14] = r3[2]; right[15] = r3[3];
}

inline void q4_bnax_load8(threadgroup bfloat* dst, const device bfloat* src, bool row_ok, uint k0, uint lc, uint k_dim) {
    if (row_ok && (k0 + lc + 8u <= k_dim)) {
        *(threadgroup bfloat4*)(dst + 0u) = *(const device bfloat4*)(src + 0u);
        *(threadgroup bfloat4*)(dst + 4u) = *(const device bfloat4*)(src + 4u);
    } else {
        bfloat4 v0 = bfloat4(bfloat(0.0f)), v1 = bfloat4(bfloat(0.0f));
        if (row_ok && k0 + lc < k_dim) {
            for (uint u = 0u; u < 4u; ++u) {
                if (k0 + lc + u < k_dim) v0[u] = src[u];
                if (k0 + lc + 4u + u < k_dim) v1[u] = src[4u + u];
            }
        }
        *(threadgroup bfloat4*)(dst + 0u) = v0;
        *(threadgroup bfloat4*)(dst + 4u) = v1;
    }
}

// General prefill BF16 GEMM (N > 512): BM=64, BN=128, BK=64, 4 SGs (32x64 per SG), 26.1 KB TG SRAM, half the barriers.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_bf16_nax_gemm(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    constant Qwen4Bf16NaxArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 64u, BN = 128u, BK = 64u, LD = 68u;
    const uint m0 = tg.y * BM;
    const uint n0 = tg.x * BN;
    if (m0 >= a.rows || n0 >= a.n) return;

    threadgroup bfloat As[BM * LD];
    threadgroup bfloat Bs[BN * LD];

    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c00 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto c01 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto c10 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto c11 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { c00[e] = 0.0f; c01[e] = 0.0f; c10[e] = 0.0f; c11[e] = 0.0f; }

    const uint sg_m = (sg >> 1) * 32u;
    const uint sg_n = (sg & 1u) * 64u;
    const short2 h = q4_bnax_home(ushort(lane));
    const uint lr = tid >> 3;          // 0..15 (16 rows/step)
    const uint lc = (tid & 7u) << 3;   // 0, 8, 16, ..., 56 (8 bfloats = 16 bytes/thread)
    const bool full_m = (m0 + BM <= a.rows);
    const bool full_n = (n0 + BN <= a.n);

    for (uint k0 = 0u; k0 < a.k; k0 += BK) {
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint r = lr + i * 16u;
            const uint gr = m0 + r;
            q4_bnax_load8(As + r * LD + lc, X + ulong(gr) * a.k + k0 + lc, full_m || gr < a.rows, k0, lc, a.k);
        }
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint r = lr + i * 16u;
            const uint gn = n0 + r;
            q4_bnax_load8(Bs + r * LD + lc, W + ulong(gn) * a.k + k0 + lc, full_n || gn < a.n, k0, lc, a.k);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint bk = 0u; bk < BK; bk += 16u) {
            q4_bnax_load_a(left, As + sg_m * LD + bk, LD, h);
            q4_bnax_load_b(right, Bs + sg_n * LD + bk, LD, h);
            op.run(left, right, c00);
            q4_bnax_load_b(right, Bs + (sg_n + 32u) * LD + bk, LD, h);
            op.run(left, right, c01);

            q4_bnax_load_a(left, As + (sg_m + 16u) * LD + bk, LD, h);
            op.run(left, right, c11);
            q4_bnax_load_b(right, Bs + sg_n * LD + bk, LD, h);
            op.run(left, right, c10);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool vec_ok = ((a.ldy & 3u) == 0u) && ((a.col_off & 3u) == 0u);
    auto store_tile = [&](const decltype(c00)& cc, uint rm, uint cn) {
        const uint r0 = m0 + sg_m + rm + uint(h.y);
        const uint r1 = r0 + 8u;
        const uint c_lo = n0 + sg_n + cn + uint(h.x);
        const uint c_hi = c_lo + 16u;
        if (r0 < a.rows) {
            device bfloat* y0 = Y + ulong(r0) * a.ldy + a.col_off;
            q4_bnax_store4(y0, cc[0], cc[1], cc[2], cc[3], c_lo, a.n, vec_ok, a.act_mode, a.streams);
            q4_bnax_store4(y0, cc[8], cc[9], cc[10], cc[11], c_hi, a.n, vec_ok, a.act_mode, a.streams);
        }
        if (r1 < a.rows) {
            device bfloat* y1 = Y + ulong(r1) * a.ldy + a.col_off;
            q4_bnax_store4(y1, cc[4], cc[5], cc[6], cc[7], c_lo, a.n, vec_ok, a.act_mode, a.streams);
            q4_bnax_store4(y1, cc[12], cc[13], cc[14], cc[15], c_hi, a.n, vec_ok, a.act_mode, a.streams);
        }
    };
    store_tile(c00, 0u, 0u);
    store_tile(c01, 0u, 32u);
    store_tile(c10, 16u, 0u);
    store_tile(c11, 16u, 32u);
}

// Compact small-N prefill BF16 GEMM (N <= 512): BM=32, BN=64, BK=64, 4 SGs (16x32 each), 13.0 KB TG SRAM.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_bf16_nax_gemm_sn(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    constant Qwen4Bf16NaxArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 32u, BN = 64u, BK = 64u, LD = 68u;
    const uint m0 = tg.y * BM;
    const uint n0 = tg.x * BN;
    if (m0 >= a.rows || n0 >= a.n) return;

    threadgroup bfloat As[BM * LD];
    threadgroup bfloat Bs[BN * LD];

    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) cc[e] = 0.0f;

    const uint sg_m = (sg >> 1) * 16u;
    const uint sg_n = (sg & 1u) * 32u;
    const short2 h = q4_bnax_home(ushort(lane));
    const uint lr = tid >> 3;
    const uint lc = (tid & 7u) << 3;
    const bool full_m = (m0 + BM <= a.rows);
    const bool full_n = (n0 + BN <= a.n);

    for (uint k0 = 0u; k0 < a.k; k0 += BK) {
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            const uint r = lr + i * 16u;
            const uint gr = m0 + r;
            q4_bnax_load8(As + r * LD + lc, X + ulong(gr) * a.k + k0 + lc, full_m || gr < a.rows, k0, lc, a.k);
        }
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint r = lr + i * 16u;
            const uint gn = n0 + r;
            q4_bnax_load8(Bs + r * LD + lc, W + ulong(gn) * a.k + k0 + lc, full_n || gn < a.n, k0, lc, a.k);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint bk = 0u; bk < BK; bk += 16u) {
            q4_bnax_load_a(left, As + sg_m * LD + bk, LD, h);
            q4_bnax_load_b(right, Bs + sg_n * LD + bk, LD, h);
            op.run(left, right, cc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool vec_ok = ((a.ldy & 3u) == 0u) && ((a.col_off & 3u) == 0u);
    const uint r0 = m0 + sg_m + uint(h.y);
    const uint r1 = r0 + 8u;
    const uint c_lo = n0 + sg_n + uint(h.x);
    const uint c_hi = c_lo + 16u;
    if (r0 < a.rows) {
        device bfloat* y0 = Y + ulong(r0) * a.ldy + a.col_off;
        q4_bnax_store4(y0, cc[0], cc[1], cc[2], cc[3], c_lo, a.n, vec_ok, a.act_mode, a.streams);
        q4_bnax_store4(y0, cc[8], cc[9], cc[10], cc[11], c_hi, a.n, vec_ok, a.act_mode, a.streams);
    }
    if (r1 < a.rows) {
        device bfloat* y1 = Y + ulong(r1) * a.ldy + a.col_off;
        q4_bnax_store4(y1, cc[4], cc[5], cc[6], cc[7], c_lo, a.n, vec_ok, a.act_mode, a.streams);
        q4_bnax_store4(y1, cc[12], cc[13], cc[14], cc[15], c_hi, a.n, vec_ok, a.act_mode, a.streams);
    }
}

// Prefill fused HC down + inject on NAX: reads pre_normed once across both projections (eliminates 80 ksplit passes + 2.56 GB reads/chunk).
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_hc_down_inject_nax(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W_down [[buffer(1)]],
    const device bfloat* W_inj [[buffer(2)]],
    device bfloat* Y_down [[buffer(3)]],
    device bfloat* Y_inj [[buffer(4)]],
    constant Qwen4HcDownInjectNaxArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 32u, BN = 64u, BK = 64u, LD = 68u;
    const uint m0 = tg.y * BM;
    const uint n0 = tg.x * BN;
    if (m0 >= a.rows || n0 >= a.n_down) return;

    threadgroup bfloat As[BM * LD];
    threadgroup bfloat Bs[BN * LD];
    threadgroup bfloat Bi[32u * LD];

    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto ci = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { cc[e] = 0.0f; ci[e] = 0.0f; }

    const uint sg_m = (sg >> 1) * 16u;
    const uint sg_n = (sg & 1u) * 32u;
    const short2 h = q4_bnax_home(ushort(lane));
    const uint lr = tid >> 3;
    const uint lc = (tid & 7u) << 3;
    const bool full_m = (m0 + BM <= a.rows);
    const bool full_n = (n0 + BN <= a.n_down);
    const bool tg_inj = (tg.x == 0u);
    const bool sg_inj = tg_inj && ((sg & 1u) == 0u);

    for (uint k0 = 0u; k0 < a.k; k0 += BK) {
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            const uint r = lr + i * 16u;
            const uint gr = m0 + r;
            q4_bnax_load8(As + r * LD + lc, X + ulong(gr) * a.k + k0 + lc, full_m || gr < a.rows, k0, lc, a.k);
        }
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint r = lr + i * 16u;
            const uint gn = n0 + r;
            q4_bnax_load8(Bs + r * LD + lc, W_down + ulong(gn) * a.k + k0 + lc, full_n || gn < a.n_down, k0, lc, a.k);
        }
        if (tg_inj) {
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                const uint r = lr + i * 16u;
                q4_bnax_load8(Bi + r * LD + lc, W_inj + ulong(r) * a.k + k0 + lc, r < a.n_inj, k0, lc, a.k);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint bk = 0u; bk < BK; bk += 16u) {
            q4_bnax_load_a(left, As + sg_m * LD + bk, LD, h);
            q4_bnax_load_b(right, Bs + sg_n * LD + bk, LD, h);
            op.run(left, right, cc);
            if (sg_inj) {
                q4_bnax_load_b(right, Bi + bk, LD, h);
                op.run(left, right, ci);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool vec_down = ((a.ldy_down & 3u) == 0u);
    const uint r0 = m0 + sg_m + uint(h.y);
    const uint r1 = r0 + 8u;
    const uint c_lo = n0 + sg_n + uint(h.x);
    const uint c_hi = c_lo + 16u;
    if (r0 < a.rows) {
        device bfloat* y0 = Y_down + ulong(r0) * a.ldy_down;
        q4_bnax_store4(y0, cc[0], cc[1], cc[2], cc[3], c_lo, a.n_down, vec_down, 1u, a.streams);
        q4_bnax_store4(y0, cc[8], cc[9], cc[10], cc[11], c_hi, a.n_down, vec_down, 1u, a.streams);
    }
    if (r1 < a.rows) {
        device bfloat* y1 = Y_down + ulong(r1) * a.ldy_down;
        q4_bnax_store4(y1, cc[4], cc[5], cc[6], cc[7], c_lo, a.n_down, vec_down, 1u, a.streams);
        q4_bnax_store4(y1, cc[12], cc[13], cc[14], cc[15], c_hi, a.n_down, vec_down, 1u, a.streams);
    }
    if (sg_inj) {
        const bool vec_inj = ((a.ldy_inj & 3u) == 0u);
        const uint ic_lo = uint(h.x);
        const uint ic_hi = ic_lo + 16u;
        if (r0 < a.rows) {
            device bfloat* yi0 = Y_inj + ulong(r0) * a.ldy_inj;
            q4_bnax_store4(yi0, ci[0], ci[1], ci[2], ci[3], ic_lo, a.n_inj, vec_inj, 2u, a.streams);
            q4_bnax_store4(yi0, ci[8], ci[9], ci[10], ci[11], ic_hi, a.n_inj, vec_inj, 2u, a.streams);
        }
        if (r1 < a.rows) {
            device bfloat* yi1 = Y_inj + ulong(r1) * a.ldy_inj;
            q4_bnax_store4(yi1, ci[4], ci[5], ci[6], ci[7], ic_lo, a.n_inj, vec_inj, 2u, a.streams);
            q4_bnax_store4(yi1, ci[12], ci[13], ci[14], ci[15], ic_hi, a.n_inj, vec_inj, 2u, a.streams);
        }
    }
}

// Prefill fused shared gate + up + SwiGLU on NAX: BM=32, BN=64, BK=64, 4 SGs (16x32 each), 21.7 KB TG SRAM, 128 TGs @ M=512.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_bf16_gu_swiglu_nax(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* Wg [[buffer(1)]],
    const device bfloat* Wu [[buffer(2)]],
    device bfloat* ACT [[buffer(3)]],
    constant Qwen4Bf16NaxArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 32u, BN = 64u, BK = 64u, LD = 68u;
    const uint m0 = tg.y * BM;
    const uint n0 = tg.x * BN;
    if (m0 >= a.rows || n0 >= a.n) return;

    threadgroup bfloat As[BM * LD];
    threadgroup bfloat Bg[BN * LD];
    threadgroup bfloat Bu[BN * LD];

    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto gg = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto uu = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { gg[e] = 0.0f; uu[e] = 0.0f; }

    const uint sg_m = (sg >> 1) * 16u;
    const uint sg_n = (sg & 1u) * 32u;
    const short2 h = q4_bnax_home(ushort(lane));
    const uint lr = tid >> 3;
    const uint lc = (tid & 7u) << 3;
    const bool full_m = (m0 + BM <= a.rows);
    const bool full_n = (n0 + BN <= a.n);

    for (uint k0 = 0u; k0 < a.k; k0 += BK) {
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            const uint r = lr + i * 16u;
            const uint gr = m0 + r;
            q4_bnax_load8(As + r * LD + lc, X + ulong(gr) * a.k + k0 + lc, full_m || gr < a.rows, k0, lc, a.k);
        }
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint r = lr + i * 16u;
            const uint gn = n0 + r;
            q4_bnax_load8(Bg + r * LD + lc, Wg + ulong(gn) * a.k + k0 + lc, full_n || gn < a.n, k0, lc, a.k);
            q4_bnax_load8(Bu + r * LD + lc, Wu + ulong(gn) * a.k + k0 + lc, full_n || gn < a.n, k0, lc, a.k);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint bk = 0u; bk < BK; bk += 16u) {
            q4_bnax_load_a(left, As + sg_m * LD + bk, LD, h);
            q4_bnax_load_b(right, Bg + sg_n * LD + bk, LD, h);
            op.run(left, right, gg);
            q4_bnax_load_b(right, Bu + sg_n * LD + bk, LD, h);
            op.run(left, right, uu);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto swiglu_b = [](float gv_in, float uv_in) -> bfloat {
        const float g = float(bfloat(gv_in));
        const float u = float(bfloat(uv_in));
        const float e = metal::exp(-metal::abs(g));
        return bfloat(float(bfloat((g < 0.0f ? g * e : g) / (1.0f + e))) * u);
    };
    const bool vec_ok = ((a.ldy & 3u) == 0u);
    auto store_sw4 = [&](device bfloat* dst, float g0, float u0, float g1, float u1, float g2, float u2, float g3, float u3, uint col) {
        if (vec_ok && (col + 4u <= a.n)) {
            *(device bfloat4*)(dst + col) = bfloat4(swiglu_b(g0, u0), swiglu_b(g1, u1), swiglu_b(g2, u2), swiglu_b(g3, u3));
            return;
        }
        const float gs[4] = { g0, g1, g2, g3 };
        const float us[4] = { u0, u1, u2, u3 };
        #pragma unroll
        for (uint e = 0u; e < 4u; ++e) {
            if (col + e < a.n) dst[col + e] = swiglu_b(gs[e], us[e]);
        }
    };
    const uint r0 = m0 + sg_m + uint(h.y);
    const uint r1 = r0 + 8u;
    const uint c_lo = n0 + sg_n + uint(h.x);
    const uint c_hi = c_lo + 16u;
    if (r0 < a.rows) {
        device bfloat* y0 = ACT + ulong(r0) * a.ldy;
        store_sw4(y0, gg[0], uu[0], gg[1], uu[1], gg[2], uu[2], gg[3], uu[3], c_lo);
        store_sw4(y0, gg[8], uu[8], gg[9], uu[9], gg[10], uu[10], gg[11], uu[11], c_hi);
    }
    if (r1 < a.rows) {
        device bfloat* y1 = ACT + ulong(r1) * a.ldy;
        store_sw4(y1, gg[4], uu[4], gg[5], uu[5], gg[6], uu[6], gg[7], uu[7], c_lo);
        store_sw4(y1, gg[12], uu[12], gg[13], uu[13], gg[14], uu[14], gg[15], uu[15], c_hi);
    }
}

// Prefill fused HC up-projection + stream sigmoid mix on NAX: BM=32, BN=64, BK=64 (4 SGs = 16x32 each), 13.0 KB TG SRAM.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_hc_up_mix_nax(
    const device bfloat* LOW [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    const device bfloat* NORMED [[buffer(2)]],
    device bfloat* MIXED [[buffer(3)]],
    constant Qwen4HcUpMixNaxArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 32u, BN = 64u, BK = 64u, LD = 68u;
    const uint m0 = tg.y * BM;
    const uint n0 = tg.x * BN;
    if (m0 >= a.rows || n0 >= a.hidden) return;

    threadgroup bfloat As[BM * LD];
    threadgroup bfloat Bs[BN * LD];

    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();

    const uint sg_m = (sg >> 1) * 16u;
    const uint sg_n = (sg & 1u) * 32u;
    const short2 h = q4_bnax_home(ushort(lane));
    const uint lr = tid >> 3;
    const uint lc = (tid & 7u) << 3;
    const bool full_m = (m0 + BM <= a.rows);
    const bool full_n = (n0 + BN <= a.hidden);
    const ulong wide = ulong(a.streams) * a.hidden;

    const uint r0 = m0 + sg_m + uint(h.y);
    const uint r1 = r0 + 8u;
    const uint c_lo = n0 + sg_n + uint(h.x);
    const uint c_hi = c_lo + 16u;

    if (a.streams == 4u) {
        auto u0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
        auto u1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
        auto u2 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
        auto u3 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) { u0[e] = 0.0f; u1[e] = 0.0f; u2[e] = 0.0f; u3[e] = 0.0f; }

        for (uint k0 = 0u; k0 < a.k; k0 += BK) {
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                const uint r = lr + i * 16u;
                const uint gr = m0 + r;
                q4_bnax_load8(As + r * LD + lc, LOW + ulong(gr) * a.k + k0 + lc, full_m || gr < a.rows, k0, lc, a.k);
            }
            auto run_stream = [&](uint s, decltype(u0)& uu) {
                const device bfloat* Ws = W + ulong(s * a.hidden) * a.k;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint r = lr + i * 16u;
                    const uint gn = n0 + r;
                    q4_bnax_load8(Bs + r * LD + lc, Ws + ulong(gn) * a.k + k0 + lc, full_n || gn < a.hidden, k0, lc, a.k);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint bk = 0u; bk < BK; bk += 16u) {
                    q4_bnax_load_a(left, As + sg_m * LD + bk, LD, h);
                    q4_bnax_load_b(right, Bs + sg_n * LD + bk, LD, h);
                    op.run(left, right, uu);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            };
            run_stream(0u, u0);
            run_stream(1u, u1);
            run_stream(2u, u2);
            run_stream(3u, u3);
        }

        auto mix_row = [&](uint rr, short lo_off, short hi_off) {
            if (rr >= a.rows) return;
            const device bfloat* nr = NORMED + ulong(rr) * wide;
            auto acc4 = [&](uint col, short off) -> bfloat4 {
                float4 tot = float4(0.0f);
                auto add_s = [&](uint s, const decltype(u0)& uu) {
                    const float4 nv = float4(*(const device bfloat4*)(nr + ulong(s) * a.hidden + col));
                    #pragma unroll
                    for (short e = 0; e < 4; ++e) {
                        const float sig = float(bfloat(1.0f / (1.0f + metal::exp(-float(bfloat(uu[off + e]))))));
                        tot[e] += float(bfloat(sig * nv[e]));
                    }
                };
                add_s(0u, u0); add_s(1u, u1); add_s(2u, u2); add_s(3u, u3);
                return bfloat4(tot * 0.25f);
            };
            device bfloat* y = MIXED + ulong(rr) * a.hidden;
            if (c_lo + 4u <= a.hidden) *(device bfloat4*)(y + c_lo) = acc4(c_lo, lo_off);
            if (c_hi + 4u <= a.hidden) *(device bfloat4*)(y + c_hi) = acc4(c_hi, hi_off);
        };
        mix_row(r0, 0, 8);
        mix_row(r1, 4, 12);
        return;
    }

    float tot[16];
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) tot[e] = 0.0f;
    auto u0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    for (uint s = 0u; s < a.streams; ++s) {
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) u0[e] = 0.0f;
        const device bfloat* Ws = W + ulong(s * a.hidden) * a.k;
        for (uint k0 = 0u; k0 < a.k; k0 += BK) {
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                const uint r = lr + i * 16u;
                const uint gr = m0 + r;
                q4_bnax_load8(As + r * LD + lc, LOW + ulong(gr) * a.k + k0 + lc, full_m || gr < a.rows, k0, lc, a.k);
            }
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint r = lr + i * 16u;
                const uint gn = n0 + r;
                q4_bnax_load8(Bs + r * LD + lc, Ws + ulong(gn) * a.k + k0 + lc, full_n || gn < a.hidden, k0, lc, a.k);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint bk = 0u; bk < BK; bk += 16u) {
                q4_bnax_load_a(left, As + sg_m * LD + bk, LD, h);
                q4_bnax_load_b(right, Bs + sg_n * LD + bk, LD, h);
                op.run(left, right, u0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (r0 < a.rows) {
            const device bfloat* nr0 = NORMED + ulong(r0) * wide + ulong(s) * a.hidden;
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                if (c_lo + uint(e) < a.hidden) tot[e] += float(bfloat(float(bfloat(1.0f / (1.0f + metal::exp(-float(bfloat(u0[e])))))) * float(nr0[c_lo + uint(e)])));
                if (c_hi + uint(e) < a.hidden) tot[8 + e] += float(bfloat(float(bfloat(1.0f / (1.0f + metal::exp(-float(bfloat(u0[8 + e])))))) * float(nr0[c_hi + uint(e)])));
            }
        }
        if (r1 < a.rows) {
            const device bfloat* nr1 = NORMED + ulong(r1) * wide + ulong(s) * a.hidden;
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                if (c_lo + uint(e) < a.hidden) tot[4 + e] += float(bfloat(float(bfloat(1.0f / (1.0f + metal::exp(-float(bfloat(u0[4 + e])))))) * float(nr1[c_lo + uint(e)])));
                if (c_hi + uint(e) < a.hidden) tot[12 + e] += float(bfloat(float(bfloat(1.0f / (1.0f + metal::exp(-float(bfloat(u0[12 + e])))))) * float(nr1[c_hi + uint(e)])));
            }
        }
    }
    const float inv_s = 1.0f / float(a.streams);
    if (r0 < a.rows) {
        device bfloat* y0 = MIXED + ulong(r0) * a.hidden;
        #pragma unroll
        for (short e = 0; e < 4; ++e) {
            if (c_lo + uint(e) < a.hidden) y0[c_lo + uint(e)] = bfloat(tot[e] * inv_s);
            if (c_hi + uint(e) < a.hidden) y0[c_hi + uint(e)] = bfloat(tot[8 + e] * inv_s);
        }
    }
    if (r1 < a.rows) {
        device bfloat* y1 = MIXED + ulong(r1) * a.hidden;
        #pragma unroll
        for (short e = 0; e < 4; ++e) {
            if (c_lo + uint(e) < a.hidden) y1[c_lo + uint(e)] = bfloat(tot[4 + e] * inv_s);
            if (c_hi + uint(e) < a.hidden) y1[c_hi + uint(e)] = bfloat(tot[12 + e] * inv_s);
        }
    }
}

#endif
