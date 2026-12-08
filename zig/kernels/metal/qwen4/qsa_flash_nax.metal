// Tiled Metal 4 NAX causal FlashAttention + fused output gate for Qwen4 QSA dense prefill (rows >= 32, D = 256).
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct Qwen4QsaFlashArgs {
    uint rows;
    uint start;
    uint heads;
    uint kv;
    uint proj_w;
    uint round_mid;
    float scale;
    uint pad0;
};

struct Qwen4QsaSparseArgs {
    uint rows;
    uint heads;
    uint kv;
    uint proj_w;
    uint ids_stride;
    uint round_mid;
    float scale;
    uint pad0;
};

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

inline short2 q4_qsa_nax_home(ushort l) {
    return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

// Tile BQ=32, BK=32, D=256, 4 SGs (2 Q-bands x 2 D-halves): 22.9 KB TG SRAM, zero parts buffer traffic.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_qsa_flash_nax(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* Kc [[buffer(1)]],
    const device bfloat* Vc [[buffer(2)]],
    const device bfloat* GP [[buffer(3)]],
    device bfloat* OUT [[buffer(4)]],
    constant Qwen4QsaFlashArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint BQ = 32u, BK = 32u, D = 256u, LD_KV = 260u, LD_P = 36u;
    const uint h = tg.x;
    const uint q0 = tg.y * BQ;
    if (h >= a.heads || q0 >= a.rows) return;

    const uint kvh = h / (a.heads / a.kv);
    const uint sg_q = sg >> 1;      // 0..1 -> 16 query rows per band
    const uint sg_d = sg & 1u;      // 0..1 -> 128 dims per half
    const uint qr_base = q0 + sg_q * 16u;
    const uint d_base = sg_d * 128u;
    const short2 hm = q4_qsa_nax_home(ushort(lane));
    const uint hy = uint(hm.y), hx = uint(hm.x);

    threadgroup bfloat KV[BK * LD_KV];      // 16,640 B: reused for K tile then V tile
    threadgroup float Spart[2u * 16u * 32u]; // 4,096 B: sg_d=1 partial S handoff to sg_d=0
    threadgroup bfloat Ps[2u * 16u * LD_P];  // 2,304 B: softmax P tiles
    threadgroup float Alpha[2u * 16u];       // 128 B: rescale factors exp(m_old - m_new)
    threadgroup float InvL[2u * 16u];        // 128 B: final 1/l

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

    float m_lo = -INFINITY, m_hi = -INFINITY;
    float l_lo = 0.0f, l_hi = 0.0f;

    const uint max_q_in_tg = min(q0 + BQ, a.rows) - 1u;
    const uint k_limit = a.start + max_q_in_tg + 1u;
    const ulong q_row_stride = ulong(a.heads) * D;
    const ulong kv_row_stride = ulong(a.kv) * D;
    const uint q_r0 = qr_base + hy, q_r1 = q_r0 + 8u;
    const bool q0_ok = q_r0 < a.rows, q1_ok = q_r1 < a.rows;

    // Cooperative load mapping: 128 threads load 32 rows x 256 bf16 = 2048 bfloat4 = 16 bfloat4/thread.
    const uint load_r = tid >> 4;          // 0..7 (4 iterations of +8 rows)
    const uint load_c = (tid & 15u) << 4;  // 0, 16, ..., 240 (4 bfloat4 per row)

    for (uint k0 = 0u; k0 < k_limit; k0 += BK) {
        // 1. Load K tile [32, 256] into KV[32][LD_KV]
        #pragma unroll
        for (uint ri = 0u; ri < 4u; ++ri) {
            const uint kr = load_r + ri * 8u;
            const uint gk = k0 + kr;
            threadgroup bfloat* dst = KV + kr * LD_KV + load_c;
            if (gk < k_limit) {
                const device bfloat* src = Kc + ulong(gk) * kv_row_stride + ulong(kvh) * D + load_c;
                *(threadgroup bfloat4*)(dst + 0u) = *(const device bfloat4*)(src + 0u);
                *(threadgroup bfloat4*)(dst + 4u) = *(const device bfloat4*)(src + 4u);
                *(threadgroup bfloat4*)(dst + 8u) = *(const device bfloat4*)(src + 8u);
                *(threadgroup bfloat4*)(dst + 12u) = *(const device bfloat4*)(src + 12u);
            } else {
                const bfloat4 z = bfloat4(bfloat(0.0f));
                *(threadgroup bfloat4*)(dst + 0u) = z;
                *(threadgroup bfloat4*)(dst + 4u) = z;
                *(threadgroup bfloat4*)(dst + 8u) = z;
                *(threadgroup bfloat4*)(dst + 12u) = z;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Partial S = Q[:, d_base..d_base+127] @ K[:, d_base..d_base+127]^T
        auto s_acc = op_qk.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lq)>, metal::remove_addrspace_t<decltype(rk)>, float>();
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) s_acc[e] = 0.0f;

        const device bfloat* qp0 = Q + ulong(q0_ok ? q_r0 : 0u) * q_row_stride + ulong(h) * D + d_base + hx;
        const device bfloat* qp1 = Q + ulong(q1_ok ? q_r1 : 0u) * q_row_stride + ulong(h) * D + d_base + hx;

        #pragma unroll
        for (uint dk = 0u; dk < 128u; dk += 16u) {
            const bfloat4 qa = q0_ok ? *(const device bfloat4*)(qp0 + dk) : bfloat4(bfloat(0.0f));
            const bfloat4 qb = q1_ok ? *(const device bfloat4*)(qp1 + dk) : bfloat4(bfloat(0.0f));
            lq[0] = qa[0]; lq[1] = qa[1]; lq[2] = qa[2]; lq[3] = qa[3];
            lq[4] = qb[0]; lq[5] = qb[1]; lq[6] = qb[2]; lq[7] = qb[3];

            const threadgroup bfloat* ka = KV + hy * LD_KV + d_base + dk + hx;
            const threadgroup bfloat* kb = KV + (16u + hy) * LD_KV + d_base + dk + hx;
            const bfloat4 r0 = *(const threadgroup bfloat4*)ka;
            const bfloat4 r1 = *(const threadgroup bfloat4*)(ka + 8u * LD_KV);
            const bfloat4 r2 = *(const threadgroup bfloat4*)kb;
            const bfloat4 r3 = *(const threadgroup bfloat4*)(kb + 8u * LD_KV);
            rk[0] = r0[0]; rk[1] = r0[1]; rk[2] = r0[2]; rk[3] = r0[3];
            rk[4] = r1[0]; rk[5] = r1[1]; rk[6] = r1[2]; rk[7] = r1[3];
            rk[8] = r2[0]; rk[9] = r2[1]; rk[10] = r2[2]; rk[11] = r2[3];
            rk[12] = r3[0]; rk[13] = r3[1]; rk[14] = r3[2]; rk[15] = r3[3];
            op_qk.run(lq, rk, s_acc);
        }

        // Combine sg_d=1 partial scores into sg_d=0
        threadgroup float* sp = Spart + sg_q * 512u;
        if (sg_d == 1u) {
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                sp[hy * 32u + hx + uint(e)] = s_acc[e];
                sp[hy * 32u + 16u + hx + uint(e)] = s_acc[8 + e];
                sp[(hy + 8u) * 32u + hx + uint(e)] = s_acc[4 + e];
                sp[(hy + 8u) * 32u + 16u + hx + uint(e)] = s_acc[12 + e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Online softmax on sg_d=0 (only 2 simd_shuffle_xor per row, zero barriers!)
        if (sg_d == 0u) {
            const uint lim0 = q0_ok ? (a.start + q_r0 + 1u) : 0u;
            const uint lim1 = q1_ok ? (a.start + q_r1 + 1u) : 0u;
            float sl0[4], sl1[4], sh0[4], sh1[4];
            float mx0 = -INFINITY, mx1 = -INFINITY;
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                const uint k_a = k0 + hx + uint(e), k_b = k_a + 16u;
                sl0[e] = (k_a < lim0) ? ((s_acc[e] + sp[hy * 32u + hx + uint(e)]) * a.scale) : -INFINITY;
                sl1[e] = (k_b < lim0) ? ((s_acc[8 + e] + sp[hy * 32u + 16u + hx + uint(e)]) * a.scale) : -INFINITY;
                sh0[e] = (k_a < lim1) ? ((s_acc[4 + e] + sp[(hy + 8u) * 32u + hx + uint(e)]) * a.scale) : -INFINITY;
                sh1[e] = (k_b < lim1) ? ((s_acc[12 + e] + sp[(hy + 8u) * 32u + 16u + hx + uint(e)]) * a.scale) : -INFINITY;
                mx0 = metal::max(mx0, metal::max(sl0[e], sl1[e]));
                mx1 = metal::max(mx1, metal::max(sh0[e], sh1[e]));
            }
            mx0 = metal::max(mx0, simd_shuffle_xor(mx0, 1));
            mx0 = metal::max(mx0, simd_shuffle_xor(mx0, 8));
            mx1 = metal::max(mx1, simd_shuffle_xor(mx1, 1));
            mx1 = metal::max(mx1, simd_shuffle_xor(mx1, 8));

            const float mn0 = metal::max(m_lo, mx0);
            const float mn1 = metal::max(m_hi, mx1);
            const float a0 = (m_lo == -INFINITY) ? 0.0f : metal::exp(m_lo - mn0);
            const float a1 = (m_hi == -INFINITY) ? 0.0f : metal::exp(m_hi - mn1);
            float p_sum0 = 0.0f, p_sum1 = 0.0f;
            bfloat4 p0a, p0b, p1a, p1b;
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                const float ea0 = (sl0[e] == -INFINITY) ? 0.0f : metal::exp(sl0[e] - mn0);
                const float eb0 = (sl1[e] == -INFINITY) ? 0.0f : metal::exp(sl1[e] - mn0);
                const float ea1 = (sh0[e] == -INFINITY) ? 0.0f : metal::exp(sh0[e] - mn1);
                const float eb1 = (sh1[e] == -INFINITY) ? 0.0f : metal::exp(sh1[e] - mn1);
                p_sum0 += ea0 + eb0;
                p_sum1 += ea1 + eb1;
                p0a[e] = bfloat(ea0); p0b[e] = bfloat(eb0);
                p1a[e] = bfloat(ea1); p1b[e] = bfloat(eb1);
            }
            p_sum0 += simd_shuffle_xor(p_sum0, 1); p_sum0 += simd_shuffle_xor(p_sum0, 8);
            p_sum1 += simd_shuffle_xor(p_sum1, 1); p_sum1 += simd_shuffle_xor(p_sum1, 8);
            m_lo = mn0; l_lo = fma(l_lo, a0, p_sum0);
            m_hi = mn1; l_hi = fma(l_hi, a1, p_sum1);

            threadgroup bfloat* pb = Ps + sg_q * 16u * LD_P;
            *(threadgroup bfloat4*)(pb + hy * LD_P + hx) = p0a;
            *(threadgroup bfloat4*)(pb + hy * LD_P + 16u + hx) = p0b;
            *(threadgroup bfloat4*)(pb + (hy + 8u) * LD_P + hx) = p1a;
            *(threadgroup bfloat4*)(pb + (hy + 8u) * LD_P + 16u + hx) = p1b;
            if (hx == 0u) {
                Alpha[sg_q * 16u + hy] = a0;
                Alpha[sg_q * 16u + hy + 8u] = a1;
            }
        }

        // 4. Load V tile [32, 256] into KV[32][LD_KV] (reusing KV buffer!)
        #pragma unroll
        for (uint ri = 0u; ri < 4u; ++ri) {
            const uint kr = load_r + ri * 8u;
            const uint gk = k0 + kr;
            threadgroup bfloat* dst = KV + kr * LD_KV + load_c;
            if (gk < k_limit) {
                const device bfloat* src = Vc + ulong(gk) * kv_row_stride + ulong(kvh) * D + load_c;
                *(threadgroup bfloat4*)(dst + 0u) = *(const device bfloat4*)(src + 0u);
                *(threadgroup bfloat4*)(dst + 4u) = *(const device bfloat4*)(src + 4u);
                *(threadgroup bfloat4*)(dst + 8u) = *(const device bfloat4*)(src + 8u);
                *(threadgroup bfloat4*)(dst + 12u) = *(const device bfloat4*)(src + 12u);
            } else {
                const bfloat4 z = bfloat4(bfloat(0.0f));
                *(threadgroup bfloat4*)(dst + 0u) = z;
                *(threadgroup bfloat4*)(dst + 4u) = z;
                *(threadgroup bfloat4*)(dst + 8u) = z;
                *(threadgroup bfloat4*)(dst + 12u) = z;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Rescale O accumulators and accumulate O += P @ V[:, d_base..d_base+127]
        const float sc0 = Alpha[sg_q * 16u + hy];
        const float sc1 = Alpha[sg_q * 16u + hy + 8u];
        auto rescale_o = [&](decltype(o0)& oo) {
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                oo[e] *= sc0; oo[8 + e] *= sc0;
                oo[4 + e] *= sc1; oo[12 + e] *= sc1;
            }
        };
        rescale_o(o0); rescale_o(o1); rescale_o(o2); rescale_o(o3);

        const threadgroup bfloat* pb = Ps + sg_q * 16u * LD_P;
        #pragma unroll
        for (uint pk = 0u; pk < BK; pk += 16u) {
            const threadgroup bfloat* pq = pb + hy * LD_P + pk + hx;
            const bfloat4 pa = *(const threadgroup bfloat4*)pq;
            const bfloat4 pb2 = *(const threadgroup bfloat4*)(pq + 8u * LD_P);
            lp[0] = pa[0]; lp[1] = pa[1]; lp[2] = pa[2]; lp[3] = pa[3];
            lp[4] = pb2[0]; lp[5] = pb2[1]; lp[6] = pb2[2]; lp[7] = pb2[3];

            auto run_v = [&](decltype(o0)& oo, uint dc) {
                const threadgroup bfloat* vq0 = KV + (pk + hy) * LD_KV + d_base + dc + hx;
                const threadgroup bfloat* vq1 = vq0 + 16u;
                const bfloat4 a0 = *(const threadgroup bfloat4*)vq0;
                const bfloat4 a1 = *(const threadgroup bfloat4*)(vq0 + 8u * LD_KV);
                const bfloat4 b0 = *(const threadgroup bfloat4*)vq1;
                const bfloat4 b1 = *(const threadgroup bfloat4*)(vq1 + 8u * LD_KV);
                rv[0] = a0[0]; rv[1] = a0[1]; rv[2] = a0[2]; rv[3] = a0[3];
                rv[4] = a1[0]; rv[5] = a1[1]; rv[6] = a1[2]; rv[7] = a1[3];
                rv[8] = b0[0]; rv[9] = b0[1]; rv[10] = b0[2]; rv[11] = b0[3];
                rv[12] = b1[0]; rv[13] = b1[1]; rv[14] = b1[2]; rv[15] = b1[3];
                op_pv.run(lp, rv, oo);
            };
            run_v(o0, 0u);
            run_v(o1, 32u);
            run_v(o2, 64u);
            run_v(o3, 96u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_d == 0u && hx == 0u) {
        InvL[sg_q * 16u + hy] = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
        InvL[sg_q * 16u + hy + 8u] = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float il0 = InvL[sg_q * 16u + hy];
    const float il1 = InvL[sg_q * 16u + hy + 8u];
    auto gate_out = [&](float val, float g) -> bfloat {
        const float x = float(bfloat(val));
        const float e = metal::precise::exp(a.round_mid != 0u ? -metal::abs(g) : (g < 0.0f ? 0.5f * g : -g));
        const float res = (a.round_mid != 0u) ? (x * float(bfloat((g < 0.0f ? e : 1.0f) / (1.0f + e))))
            : ((g < 0.0f) ? (((x * e) * e) / (1.0f + e * e)) : (x * (1.0f / (1.0f + e))));
        return bfloat(res);
    };
    auto store_o = [&](const decltype(o0)& oo, uint dc) {
        const uint c_lo = d_base + dc + hx, c_hi = c_lo + 16u;
        if (q0_ok) {
            device bfloat* y0 = OUT + (ulong(q_r0) * a.heads + h) * D;
            const device bfloat* g0 = GP + ulong(q_r0) * a.proj_w + h * 512u + 256u;
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                y0[c_lo + uint(e)] = gate_out(oo[e] * il0, float(g0[c_lo + uint(e)]));
                y0[c_hi + uint(e)] = gate_out(oo[8 + e] * il0, float(g0[c_hi + uint(e)]));
            }
        }
        if (q1_ok) {
            device bfloat* y1 = OUT + (ulong(q_r1) * a.heads + h) * D;
            const device bfloat* g1 = GP + ulong(q_r1) * a.proj_w + h * 512u + 256u;
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                y1[c_lo + uint(e)] = gate_out(oo[4 + e] * il1, float(g1[c_lo + uint(e)]));
                y1[c_hi + uint(e)] = gate_out(oo[12 + e] * il1, float(g1[c_hi + uint(e)]));
            }
        }
    };
    store_o(o0, 0u);
    store_o(o1, 32u);
    store_o(o2, 64u);
    store_o(o3, 96u);
}

// GQA-grouped Metal 4 NAX FlashAttention + fused output gate for sparse/mixed QSA prefill (gqa <= 16, D = 256).
// Grid: (kv, rows, 1), TG: 128 threads (4 SGs = 4 D-quarters of 64 dims each). 23.6 KB TG SRAM, 8x less KV reads, 0 parts traffic.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_qsa_sparse_flash_nax(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* Kc [[buffer(1)]],
    const device bfloat* Vc [[buffer(2)]],
    const device bfloat* GP [[buffer(3)]],
    const device int* IDS [[buffer(4)]],
    const device int* KEYS [[buffer(5)]],
    const device int* SPARSE [[buffer(6)]],
    device bfloat* OUT [[buffer(7)]],
    constant Qwen4QsaSparseArgs& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint BK = 32u, D = 256u, LD_KV = 260u, LD_P = 36u;
    const uint kvh = tg.x;
    const uint r = tg.y;
    if (kvh >= a.kv || r >= a.rows) return;

    const uint gqa = a.heads / a.kv;
    const uint h_base = kvh * gqa;
    const uint d_base = sg * 64u;
    const short2 hm = q4_qsa_nax_home(ushort(lane));
    const uint hy = uint(hm.y), hx = uint(hm.x);
    const bool h0_ok = hy < gqa;
    const bool h1_ok = (hy + 8u) < gqa;

    const uint n_keys = uint(KEYS[r]);
    const bool is_sparse = SPARSE[r] != 0;
    const device int* ids_row = IDS + ulong(r) * a.ids_stride;
    const ulong kv_row_stride = ulong(a.kv) * D;

    threadgroup bfloat KV[BK * LD_KV];       // 16,640 B: K tile then V tile
    threadgroup float Spart[3u * 16u * 32u]; // 6,144 B: sg=1,2,3 partial scores to sg=0
    threadgroup bfloat Ps[16u * LD_P];       // 1,152 B: softmax weights P[gqa, 32]
    threadgroup uint TokId[BK];              // 128 B: resolved token ids for current 32-key tile
    threadgroup float Alpha[16u];            // 64 B: online softmax rescale
    threadgroup float InvL[16u];             // 64 B: final 1/l

    // Cache Q[gqa, d_base..d_base+63] in registers once (zero Q DRAM reads inside K loop).
    bfloat4 q_lo[4], q_hi[4];
    const device bfloat* qp0 = Q + (ulong(r) * a.heads + h_base + (h0_ok ? hy : 0u)) * D + d_base + hx;
    const device bfloat* qp1 = Q + (ulong(r) * a.heads + h_base + (h1_ok ? (hy + 8u) : 0u)) * D + d_base + hx;
    #pragma unroll
    for (uint qi = 0u; qi < 4u; ++qi) {
        q_lo[qi] = h0_ok ? *(const device bfloat4*)(qp0 + qi * 16u) : bfloat4(bfloat(0.0f));
        q_hi[qi] = h1_ok ? *(const device bfloat4*)(qp1 + qi * 16u) : bfloat4(bfloat(0.0f));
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

    float m_lo = -INFINITY, m_hi = -INFINITY;
    float l_lo = 0.0f, l_hi = 0.0f;
    const uint load_r = tid >> 4;
    const uint load_c = (tid & 15u) << 4;

    for (uint k0 = 0u; k0 < n_keys; k0 += BK) {
        if (tid < BK) {
            const uint j = k0 + tid;
            TokId[tid] = (j < n_keys) ? (is_sparse ? uint(ids_row[j]) : j) : 0xFFFFFFFFu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1. Gather 32 selected K vectors into KV[32][LD_KV]
        #pragma unroll
        for (uint ri = 0u; ri < 4u; ++ri) {
            const uint kr = load_r + ri * 8u;
            const uint gk = TokId[kr];
            threadgroup bfloat* dst = KV + kr * LD_KV + load_c;
            if (gk != 0xFFFFFFFFu) {
                const device bfloat* src = Kc + ulong(gk) * kv_row_stride + ulong(kvh) * D + load_c;
                *(threadgroup bfloat4*)(dst + 0u) = *(const device bfloat4*)(src + 0u);
                *(threadgroup bfloat4*)(dst + 4u) = *(const device bfloat4*)(src + 4u);
                *(threadgroup bfloat4*)(dst + 8u) = *(const device bfloat4*)(src + 8u);
                *(threadgroup bfloat4*)(dst + 12u) = *(const device bfloat4*)(src + 12u);
            } else {
                const bfloat4 z = bfloat4(bfloat(0.0f));
                *(threadgroup bfloat4*)(dst + 0u) = z;
                *(threadgroup bfloat4*)(dst + 4u) = z;
                *(threadgroup bfloat4*)(dst + 8u) = z;
                *(threadgroup bfloat4*)(dst + 12u) = z;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Partial S = Q[:, d_base..+63] @ K[:, d_base..+63]^T on NAX (4 MMAs)
        auto s_acc = op_qk.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lq)>, metal::remove_addrspace_t<decltype(rk)>, float>();
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) s_acc[e] = 0.0f;

        #pragma unroll
        for (uint qi = 0u; qi < 4u; ++qi) {
            const uint dk = qi * 16u;
            const bfloat4 qa = q_lo[qi], qb = q_hi[qi];
            lq[0] = qa[0]; lq[1] = qa[1]; lq[2] = qa[2]; lq[3] = qa[3];
            lq[4] = qb[0]; lq[5] = qb[1]; lq[6] = qb[2]; lq[7] = qb[3];

            const threadgroup bfloat* ka = KV + hy * LD_KV + d_base + dk + hx;
            const threadgroup bfloat* kb = KV + (16u + hy) * LD_KV + d_base + dk + hx;
            const bfloat4 r0 = *(const threadgroup bfloat4*)ka;
            const bfloat4 r1 = *(const threadgroup bfloat4*)(ka + 8u * LD_KV);
            const bfloat4 r2 = *(const threadgroup bfloat4*)kb;
            const bfloat4 r3 = *(const threadgroup bfloat4*)(kb + 8u * LD_KV);
            rk[0] = r0[0]; rk[1] = r0[1]; rk[2] = r0[2]; rk[3] = r0[3];
            rk[4] = r1[0]; rk[5] = r1[1]; rk[6] = r1[2]; rk[7] = r1[3];
            rk[8] = r2[0]; rk[9] = r2[1]; rk[10] = r2[2]; rk[11] = r2[3];
            rk[12] = r3[0]; rk[13] = r3[1]; rk[14] = r3[2]; rk[15] = r3[3];
            op_qk.run(lq, rk, s_acc);
        }

        if (sg > 0u) {
            threadgroup float* sp = Spart + (sg - 1u) * 512u;
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                sp[hy * 32u + hx + uint(e)] = s_acc[e];
                sp[hy * 32u + 16u + hx + uint(e)] = s_acc[8 + e];
                sp[(hy + 8u) * 32u + hx + uint(e)] = s_acc[4 + e];
                sp[(hy + 8u) * 32u + 16u + hx + uint(e)] = s_acc[12 + e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Online softmax on sg=0 + gather 32 selected V vectors into KV[32][LD_KV]
        if (sg == 0u) {
            float sl0[4], sl1[4], sh0[4], sh1[4];
            float mx0 = -INFINITY, mx1 = -INFINITY;
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                const uint ca = hx + uint(e), cb = ca + 16u;
                const bool va = (k0 + ca) < n_keys, vb = (k0 + cb) < n_keys;
                const uint r0a = hy * 32u + ca, r0b = hy * 32u + cb;
                const uint r1a = (hy + 8u) * 32u + ca, r1b = (hy + 8u) * 32u + cb;
                const float t0a = s_acc[e] + Spart[r0a] + Spart[512u + r0a] + Spart[1024u + r0a];
                const float t0b = s_acc[8 + e] + Spart[r0b] + Spart[512u + r0b] + Spart[1024u + r0b];
                const float t1a = s_acc[4 + e] + Spart[r1a] + Spart[512u + r1a] + Spart[1024u + r1a];
                const float t1b = s_acc[12 + e] + Spart[r1b] + Spart[512u + r1b] + Spart[1024u + r1b];
                sl0[e] = (h0_ok && va) ? (t0a * a.scale) : -INFINITY;
                sl1[e] = (h0_ok && vb) ? (t0b * a.scale) : -INFINITY;
                sh0[e] = (h1_ok && va) ? (t1a * a.scale) : -INFINITY;
                sh1[e] = (h1_ok && vb) ? (t1b * a.scale) : -INFINITY;
                mx0 = metal::max(mx0, metal::max(sl0[e], sl1[e]));
                mx1 = metal::max(mx1, metal::max(sh0[e], sh1[e]));
            }
            mx0 = metal::max(mx0, simd_shuffle_xor(mx0, 1));
            mx0 = metal::max(mx0, simd_shuffle_xor(mx0, 8));
            mx1 = metal::max(mx1, simd_shuffle_xor(mx1, 1));
            mx1 = metal::max(mx1, simd_shuffle_xor(mx1, 8));

            const float mn0 = metal::max(m_lo, mx0);
            const float mn1 = metal::max(m_hi, mx1);
            const float a0 = (m_lo == -INFINITY) ? 0.0f : metal::exp(m_lo - mn0);
            const float a1 = (m_hi == -INFINITY) ? 0.0f : metal::exp(m_hi - mn1);
            float p_sum0 = 0.0f, p_sum1 = 0.0f;
            bfloat4 p0a, p0b, p1a, p1b;
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                const float w0a = (sl0[e] > -INFINITY) ? metal::exp(sl0[e] - mn0) : 0.0f;
                const float w0b = (sl1[e] > -INFINITY) ? metal::exp(sl1[e] - mn0) : 0.0f;
                const float w1a = (sh0[e] > -INFINITY) ? metal::exp(sh0[e] - mn1) : 0.0f;
                const float w1b = (sh1[e] > -INFINITY) ? metal::exp(sh1[e] - mn1) : 0.0f;
                p_sum0 += w0a + w0b;
                p_sum1 += w1a + w1b;
                p0a[e] = bfloat(w0a); p0b[e] = bfloat(w0b);
                p1a[e] = bfloat(w1a); p1b[e] = bfloat(w1b);
            }
            p_sum0 += simd_shuffle_xor(p_sum0, 1);
            p_sum0 += simd_shuffle_xor(p_sum0, 8);
            p_sum1 += simd_shuffle_xor(p_sum1, 1);
            p_sum1 += simd_shuffle_xor(p_sum1, 8);
            l_lo = l_lo * a0 + p_sum0;
            l_hi = l_hi * a1 + p_sum1;
            m_lo = mn0;
            m_hi = mn1;
            if (hx == 0u) { Alpha[hy] = a0; Alpha[hy + 8u] = a1; }
            *(threadgroup bfloat4*)(Ps + hy * LD_P + hx) = p0a;
            *(threadgroup bfloat4*)(Ps + hy * LD_P + 16u + hx) = p0b;
            *(threadgroup bfloat4*)(Ps + (hy + 8u) * LD_P + hx) = p1a;
            *(threadgroup bfloat4*)(Ps + (hy + 8u) * LD_P + 16u + hx) = p1b;
        }

        #pragma unroll
        for (uint ri = 0u; ri < 4u; ++ri) {
            const uint kr = load_r + ri * 8u;
            const uint gk = TokId[kr];
            threadgroup bfloat* dst = KV + kr * LD_KV + load_c;
            if (gk != 0xFFFFFFFFu) {
                const device bfloat* src = Vc + ulong(gk) * kv_row_stride + ulong(kvh) * D + load_c;
                *(threadgroup bfloat4*)(dst + 0u) = *(const device bfloat4*)(src + 0u);
                *(threadgroup bfloat4*)(dst + 4u) = *(const device bfloat4*)(src + 4u);
                *(threadgroup bfloat4*)(dst + 8u) = *(const device bfloat4*)(src + 8u);
                *(threadgroup bfloat4*)(dst + 12u) = *(const device bfloat4*)(src + 12u);
            } else {
                const bfloat4 z = bfloat4(bfloat(0.0f));
                *(threadgroup bfloat4*)(dst + 0u) = z;
                *(threadgroup bfloat4*)(dst + 4u) = z;
                *(threadgroup bfloat4*)(dst + 8u) = z;
                *(threadgroup bfloat4*)(dst + 12u) = z;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Rescale O and accumulate O += P @ V[:, d_base..d_base+63]
        const float sc0 = Alpha[hy], sc1 = Alpha[hy + 8u];
        auto rescale_o = [&](decltype(o0)& oo) {
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                oo[e] *= sc0; oo[8 + e] *= sc0;
                oo[4 + e] *= sc1; oo[12 + e] *= sc1;
            }
        };
        rescale_o(o0); rescale_o(o1);

        #pragma unroll
        for (uint pk = 0u; pk < BK; pk += 16u) {
            const threadgroup bfloat* pq = Ps + hy * LD_P + pk + hx;
            const bfloat4 pa = *(const threadgroup bfloat4*)pq;
            const bfloat4 pb2 = *(const threadgroup bfloat4*)(pq + 8u * LD_P);
            lp[0] = pa[0]; lp[1] = pa[1]; lp[2] = pa[2]; lp[3] = pa[3];
            lp[4] = pb2[0]; lp[5] = pb2[1]; lp[6] = pb2[2]; lp[7] = pb2[3];

            auto run_v = [&](decltype(o0)& oo, uint dc) {
                const threadgroup bfloat* vq0 = KV + (pk + hy) * LD_KV + d_base + dc + hx;
                const threadgroup bfloat* vq1 = vq0 + 16u;
                const bfloat4 a0 = *(const threadgroup bfloat4*)vq0;
                const bfloat4 a1 = *(const threadgroup bfloat4*)(vq0 + 8u * LD_KV);
                const bfloat4 b0 = *(const threadgroup bfloat4*)vq1;
                const bfloat4 b1 = *(const threadgroup bfloat4*)(vq1 + 8u * LD_KV);
                rv[0] = a0[0]; rv[1] = a0[1]; rv[2] = a0[2]; rv[3] = a0[3];
                rv[4] = a1[0]; rv[5] = a1[1]; rv[6] = a1[2]; rv[7] = a1[3];
                rv[8] = b0[0]; rv[9] = b0[1]; rv[10] = b0[2]; rv[11] = b0[3];
                rv[12] = b1[0]; rv[13] = b1[1]; rv[14] = b1[2]; rv[15] = b1[3];
                op_pv.run(lp, rv, oo);
            };
            run_v(o0, 0u);
            run_v(o1, 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg == 0u && hx == 0u) {
        InvL[hy] = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
        InvL[hy + 8u] = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float il0 = InvL[hy], il1 = InvL[hy + 8u];
    auto gate_out = [&](float val, float g) -> bfloat {
        const float x = float(bfloat(val));
        const float e = metal::precise::exp(a.round_mid != 0u ? -metal::abs(g) : (g < 0.0f ? 0.5f * g : -g));
        const float res = (a.round_mid != 0u) ? (x * float(bfloat((g < 0.0f ? e : 1.0f) / (1.0f + e))))
            : ((g < 0.0f) ? (((x * e) * e) / (1.0f + e * e)) : (x * (1.0f / (1.0f + e))));
        return bfloat(res);
    };
    auto store_o = [&](const decltype(o0)& oo, uint dc) {
        const uint c_lo = d_base + dc + hx, c_hi = c_lo + 16u;
        if (h0_ok) {
            const uint hh = h_base + hy;
            device bfloat* y0 = OUT + (ulong(r) * a.heads + hh) * D;
            const device bfloat* g0 = GP + ulong(r) * a.proj_w + hh * 512u + 256u;
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                y0[c_lo + uint(e)] = gate_out(oo[e] * il0, float(g0[c_lo + uint(e)]));
                y0[c_hi + uint(e)] = gate_out(oo[8 + e] * il0, float(g0[c_hi + uint(e)]));
            }
        }
        if (h1_ok) {
            const uint hh = h_base + hy + 8u;
            device bfloat* y1 = OUT + (ulong(r) * a.heads + hh) * D;
            const device bfloat* g1 = GP + ulong(r) * a.proj_w + hh * 512u + 256u;
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                y1[c_lo + uint(e)] = gate_out(oo[4 + e] * il1, float(g1[c_lo + uint(e)]));
                y1[c_hi + uint(e)] = gate_out(oo[12 + e] * il1, float(g1[c_hi + uint(e)]));
            }
        }
    };
    store_o(o0, 0u);
    store_o(o1, 32u);
}

#endif
