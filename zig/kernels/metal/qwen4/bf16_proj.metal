// Fast Metal BF16 projections, fused HC boundary kernels, GPU argmax, and GPU-resident MTP MoE for Qwen4.
#include <metal_stdlib>
using namespace metal;

struct Qwen4Bf16Args { uint rows, n, k, ldy, col_off, act_mode, streams, pad0; };
struct Qwen4HcDownInjectArgs { uint rows, n_down, n_inj, k, ldy_down, ldy_inj, streams, pad0; };
struct Qwen4HcNormArgs { uint rows, hidden, streams; float eps; };
struct Qwen4HcWbNormArgs { uint rows, hidden, streams, round_mid; float eps; uint pad0; };
struct Qwen4HcUpMixArgs { uint rows, hidden, k, streams; };
struct Qwen4MtpExpert { const device bfloat* gate; const device bfloat* up; const device bfloat* down; };
struct Qwen4MtpMoeArgs { uint hidden, inter, num_experts, top_k; };
struct Qwen4QsaCacheArgs { uint rows, start, kv, proj_w, index_dim, v_off, ik_off, write_k; };
struct Qwen4QsaMergeArgs { uint rows, heads, parts, proj_w, round_mid, pad0; };

inline bfloat q4_bf16_post(float x, uint act_mode, uint streams) {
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

// Decode single-row GEMV: 4 simdgroups x 2 cols/sg = 8 cols/TG, 128-bit uint4 loads with 2x K-unroll.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_bf16_gemv_r1(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], device bfloat* Y [[buffer(2)]],
    constant Qwen4Bf16Args& a [[buffer(3)]], uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint j0 = tg * 8u + sg * 2u, j1 = j0 + 1u;
    if (a.rows == 0u || j0 >= a.n) return;
    const bool has1 = j1 < a.n;
    const device bfloat* w0 = W + ulong(j0) * a.k, *w1 = has1 ? (W + ulong(j1) * a.k) : w0;
    float acc0 = 0.0f, acc1 = 0.0f;
    uint i = 8u * lane;
    for (; i + 256u < a.k; i += 512u) {
        const uint4 xa = *(const device uint4*)(X + i), xb = *(const device uint4*)(X + i + 256u);
        const uint4 w0a = *(const device uint4*)(w0 + i), w0b = *(const device uint4*)(w0 + i + 256u);
        const uint4 w1a = has1 ? *(const device uint4*)(w1 + i) : uint4(0u);
        const uint4 w1b = has1 ? *(const device uint4*)(w1 + i + 256u) : uint4(0u);
        const float4 xa0 = float4(as_type<bfloat4>(xa.xy)), xa1 = float4(as_type<bfloat4>(xa.zw));
        const float4 xb0 = float4(as_type<bfloat4>(xb.xy)), xb1 = float4(as_type<bfloat4>(xb.zw));
        acc0 += dot(float4(as_type<bfloat4>(w0a.xy)), xa0) + dot(float4(as_type<bfloat4>(w0a.zw)), xa1);
        acc0 += dot(float4(as_type<bfloat4>(w0b.xy)), xb0) + dot(float4(as_type<bfloat4>(w0b.zw)), xb1);
        if (has1) {
            acc1 += dot(float4(as_type<bfloat4>(w1a.xy)), xa0) + dot(float4(as_type<bfloat4>(w1a.zw)), xa1);
            acc1 += dot(float4(as_type<bfloat4>(w1b.xy)), xb0) + dot(float4(as_type<bfloat4>(w1b.zw)), xb1);
        }
    }
    for (; i < a.k; i += 256u) {
        const uint4 xv = *(const device uint4*)(X + i);
        const uint4 w0v = *(const device uint4*)(w0 + i);
        const float4 x0 = float4(as_type<bfloat4>(xv.xy)), x1 = float4(as_type<bfloat4>(xv.zw));
        acc0 += dot(float4(as_type<bfloat4>(w0v.xy)), x0) + dot(float4(as_type<bfloat4>(w0v.zw)), x1);
        if (has1) {
            const uint4 w1v = *(const device uint4*)(w1 + i);
            acc1 += dot(float4(as_type<bfloat4>(w1v.xy)), x0) + dot(float4(as_type<bfloat4>(w1v.zw)), x1);
        }
    }
    const float s0 = simd_sum(acc0), s1 = simd_sum(acc1);
    if (lane == 0u) { Y[a.col_off + j0] = q4_bf16_post(s0, a.act_mode, a.streams); if (has1) Y[a.col_off + j1] = q4_bf16_post(s1, a.act_mode, a.streams); }
}

template <uint ROWS, bool FULL>
inline void q4_bf16_gemv_chunk(
    const device bfloat* X, const device bfloat* w, constant Qwen4Bf16Args& a, device bfloat* Y,
    uint j, uint lane, uint base, uint active
) {
    float acc[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
    uint i = 8u * lane;
    if constexpr (ROWS <= 8u) {
        for (; i + 256u < a.k; i += 512u) {
            const uint4 wva = *(const device uint4*)(w + i), wvb = *(const device uint4*)(w + i + 256u);
            const float4 wa0 = float4(as_type<bfloat4>(wva.xy)), wb0 = float4(as_type<bfloat4>(wva.zw));
            const float4 wa1 = float4(as_type<bfloat4>(wvb.xy)), wb1 = float4(as_type<bfloat4>(wvb.zw));
            #pragma unroll
            for (uint r = 0u; r < ROWS; ++r) {
                const uint4 xv = *(const device uint4*)(X + ulong(base + (FULL ? r : min(r, active - 1u))) * a.k + i);
                acc[r] += dot(wa0, float4(as_type<bfloat4>(xv.xy))) + dot(wb0, float4(as_type<bfloat4>(xv.zw)));
            }
            #pragma unroll
            for (uint r = 0u; r < ROWS; ++r) {
                const uint4 xv = *(const device uint4*)(X + ulong(base + (FULL ? r : min(r, active - 1u))) * a.k + i + 256u);
                acc[r] += dot(wa1, float4(as_type<bfloat4>(xv.xy))) + dot(wb1, float4(as_type<bfloat4>(xv.zw)));
            }
        }
    }
    for (; i < a.k; i += 256u) {
        const uint4 wv = *(const device uint4*)(w + i);
        const float4 wa = float4(as_type<bfloat4>(wv.xy)), wb = float4(as_type<bfloat4>(wv.zw));
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            const uint4 xv = *(const device uint4*)(X + ulong(base + (FULL ? r : min(r, active - 1u))) * a.k + i);
            acc[r] += dot(wa, float4(as_type<bfloat4>(xv.xy))) + dot(wb, float4(as_type<bfloat4>(xv.zw)));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && r < active) Y[ulong(base + r) * a.ldy + a.col_off + j] = q4_bf16_post(s, a.act_mode, a.streams);
    }
}

template <uint ROWS>
inline void q4_bf16_gemv_multi(
    const device bfloat* X, const device bfloat* W, device bfloat* Y, constant Qwen4Bf16Args& a,
    uint tg, uint sgs, uint sg, uint lane
) {
    const uint j = tg * sgs + sg;
    if (a.rows == 0u || j >= a.n) return;
    const device bfloat* w = W + ulong(j) * a.k;
    for (uint base = 0u; base < a.rows; base += ROWS) {
        const uint active = min(ROWS, a.rows - base);
        if (active == ROWS) q4_bf16_gemv_chunk<ROWS, true>(X, w, a, Y, j, lane, base, ROWS);
        else q4_bf16_gemv_chunk<ROWS, false>(X, w, a, Y, j, lane, base, active);
    }
}

#define Q4_BF16_GEMV_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], device bfloat* Y [[buffer(2)]], \
    constant Qwen4Bf16Args& a [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], \
    uint sgs [[simdgroups_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    q4_bf16_gemv_multi<ROWS>(X, W, Y, a, tg, sgs, sg, lane); \
}
Q4_BF16_GEMV_KERNEL(qwen4_bf16_gemv_r4, 4u)
Q4_BF16_GEMV_KERNEL(qwen4_bf16_gemv_r8, 8u)
Q4_BF16_GEMV_KERNEL(qwen4_bf16_gemv_r16, 16u)

// K-split GEMV for small-N / large-K projections (HC down/inject, router, shared gate/up): 1 col/TG, 4 SGs split K.
template <uint ROWS, bool FULL>
inline void q4_bf16_ksplit_chunk(
    const device bfloat* X, const device bfloat* w, Qwen4Bf16Args a, device bfloat* Y,
    uint j, uint sg, uint lane, uint tid, uint base, uint active, threadgroup float (&part)[4][ROWS]
) {
    float acc[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
    uint i = 8u * tid;
    if constexpr (ROWS == 1u) {
        for (; i + 1024u < a.k; i += 2048u) {
            const uint4 wa = *(const device uint4*)(w + i), wb = *(const device uint4*)(w + i + 1024u);
            const uint4 xa = *(const device uint4*)(X + ulong(base) * a.k + i);
            const uint4 xb = *(const device uint4*)(X + ulong(base) * a.k + i + 1024u);
            acc[0] += dot(float4(as_type<bfloat4>(wa.xy)), float4(as_type<bfloat4>(xa.xy)))
                    + dot(float4(as_type<bfloat4>(wa.zw)), float4(as_type<bfloat4>(xa.zw)));
            acc[0] += dot(float4(as_type<bfloat4>(wb.xy)), float4(as_type<bfloat4>(xb.xy)))
                    + dot(float4(as_type<bfloat4>(wb.zw)), float4(as_type<bfloat4>(xb.zw)));
        }
    }
    for (; i < a.k; i += 1024u) {
        const uint4 wv = *(const device uint4*)(w + i);
        const float4 w0 = float4(as_type<bfloat4>(wv.xy)), w1 = float4(as_type<bfloat4>(wv.zw));
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            const uint rr = FULL ? r : min(r, active - 1u);
            const uint4 xv = *(const device uint4*)(X + ulong(base + rr) * a.k + i);
            acc[r] += dot(w0, float4(as_type<bfloat4>(xv.xy))) + dot(w1, float4(as_type<bfloat4>(xv.zw)));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u) part[sg][r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < active) {
        const float total = part[0][lane] + part[1][lane] + part[2][lane] + part[3][lane];
        Y[ulong(base + lane) * a.ldy + a.col_off + j] = q4_bf16_post(total, a.act_mode, a.streams);
    }
}

template <uint ROWS>
inline void q4_bf16_ksplit_multi(
    const device bfloat* X, const device bfloat* W, device bfloat* Y, constant Qwen4Bf16Args& a,
    uint tg, uint sg, uint lane, uint tid, threadgroup float (&part)[4][ROWS]
) {
    const uint j = tg;
    if (a.rows == 0u || j >= a.n) return;
    const device bfloat* w = W + ulong(j) * a.k;
    for (uint base = 0u; base < a.rows; base += ROWS) {
        if (base != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint active = min(ROWS, a.rows - base);
        if (active == ROWS) q4_bf16_ksplit_chunk<ROWS, true>(X, w, a, Y, j, sg, lane, tid, base, ROWS, part);
        else q4_bf16_ksplit_chunk<ROWS, false>(X, w, a, Y, j, sg, lane, tid, base, active, part);
    }
}

#define Q4_BF16_KSPLIT_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], device bfloat* Y [[buffer(2)]], \
    constant Qwen4Bf16Args& a [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float part[4][ROWS]; \
    q4_bf16_ksplit_multi<ROWS>(X, W, Y, a, tg, sg, lane, tid, part); \
}
Q4_BF16_KSPLIT_KERNEL(qwen4_bf16_ksplit_r1, 1u)
Q4_BF16_KSPLIT_KERNEL(qwen4_bf16_ksplit_r4, 4u)
Q4_BF16_KSPLIT_KERNEL(qwen4_bf16_ksplit_r8, 8u)
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_bf16_ksplit_r16(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], device bfloat* Y [[buffer(2)]],
    constant Qwen4Bf16Args& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float part[4][16];
    const uint j = tg.x;
    const uint base = tg.y * 16u;
    if (base >= a.rows || j >= a.n) return;
    const device bfloat* w = W + ulong(j) * a.k;
    const uint active = min(16u, a.rows - base);
    if (active == 16u) q4_bf16_ksplit_chunk<16u, true>(X, w, a, Y, j, sg, lane, tid, base, 16u, part);
    else q4_bf16_ksplit_chunk<16u, false>(X, w, a, Y, j, sg, lane, tid, base, active, part);
}

// Fused HC down + inject k-split GEMV (decode/DFlash2 rows <= 16): bit-exact single dispatch, eliminates 80 dispatches/step.
template <uint ROWS>
inline void q4_hc_down_inject_ksplit_multi(
    const device bfloat* X, const device bfloat* W_down, const device bfloat* W_inj,
    device bfloat* Y_down, device bfloat* Y_inj, constant Qwen4HcDownInjectArgs& a,
    uint tg, uint sg, uint lane, uint tid, threadgroup float (&part)[4][ROWS]
) {
    const bool is_inj = tg >= a.n_down;
    const uint j = is_inj ? (tg - a.n_down) : tg;
    const uint n = is_inj ? a.n_inj : a.n_down;
    if (a.rows == 0u || j >= n) return;
    const Qwen4Bf16Args b = { a.rows, n, a.k, is_inj ? a.ldy_inj : a.ldy_down, 0u, is_inj ? 2u : 1u, a.streams, 0u };
    const device bfloat* w = (is_inj ? W_inj : W_down) + ulong(j) * a.k;
    device bfloat* Y = is_inj ? Y_inj : Y_down;
    for (uint base = 0u; base < a.rows; base += ROWS) {
        if (base != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint active = min(ROWS, a.rows - base);
        if (active == ROWS) q4_bf16_ksplit_chunk<ROWS, true>(X, w, b, Y, j, sg, lane, tid, base, ROWS, part);
        else q4_bf16_ksplit_chunk<ROWS, false>(X, w, b, Y, j, sg, lane, tid, base, active, part);
    }
}

#define Q4_HC_DOWN_INJECT_KSPLIT_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device bfloat* W_down [[buffer(1)]], const device bfloat* W_inj [[buffer(2)]], \
    device bfloat* Y_down [[buffer(3)]], device bfloat* Y_inj [[buffer(4)]], constant Qwen4HcDownInjectArgs& a [[buffer(5)]], \
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float part[4][ROWS]; \
    q4_hc_down_inject_ksplit_multi<ROWS>(X, W_down, W_inj, Y_down, Y_inj, a, tg, sg, lane, tid, part); \
}
Q4_HC_DOWN_INJECT_KSPLIT_KERNEL(qwen4_hc_down_inject_ksplit_r1, 1u)
Q4_HC_DOWN_INJECT_KSPLIT_KERNEL(qwen4_hc_down_inject_ksplit_r4, 4u)
Q4_HC_DOWN_INJECT_KSPLIT_KERNEL(qwen4_hc_down_inject_ksplit_r8, 8u)
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_hc_down_inject_ksplit_r16(
    const device bfloat* X [[buffer(0)]], const device bfloat* W_down [[buffer(1)]], const device bfloat* W_inj [[buffer(2)]],
    device bfloat* Y_down [[buffer(3)]], device bfloat* Y_inj [[buffer(4)]], constant Qwen4HcDownInjectArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float part[4][16];
    const bool is_inj = tg.x >= a.n_down;
    const uint j = is_inj ? (tg.x - a.n_down) : tg.x;
    const uint n = is_inj ? a.n_inj : a.n_down;
    const uint base = tg.y * 16u;
    if (base >= a.rows || j >= n) return;
    const Qwen4Bf16Args b = { a.rows, n, a.k, is_inj ? a.ldy_inj : a.ldy_down, 0u, is_inj ? 2u : 1u, a.streams, 0u };
    const device bfloat* w = (is_inj ? W_inj : W_down) + ulong(j) * a.k;
    device bfloat* Y = is_inj ? Y_inj : Y_down;
    const uint active = min(16u, a.rows - base);
    if (active == 16u) q4_bf16_ksplit_chunk<16u, true>(X, w, b, Y, j, sg, lane, tid, base, 16u, part);
    else q4_bf16_ksplit_chunk<16u, false>(X, w, b, Y, j, sg, lane, tid, base, active, part);
}

// Single-pass register-cached HC stream RMS norm: reads H once when hidden==2048.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_hc_norm_fused(
    const device bfloat* H [[buffer(0)]], const device float* NW [[buffer(1)]], device bfloat* NORMED [[buffer(2)]],
    constant Qwen4HcNormArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]
) {
    const uint s = tg.x, r = tg.y;
    if (s >= a.streams || r >= a.rows) return;
    const ulong base = ulong(r * a.streams + s) * a.hidden, wbase = ulong(s) * a.hidden;
    threadgroup float tg_sum[8];
    if (a.hidden == 2048u) {
        const uint i0 = tid * 4u, i1 = i0 + 1024u;
        const float4 v0 = float4(*(const device bfloat4*)(H + base + i0)), v1 = float4(*(const device bfloat4*)(H + base + i1));
        const float ssum = simd_sum(dot(v0, v0) + dot(v1, v1));
        if (lane == 0u) tg_sum[sg] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float rv = metal::rsqrt((tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3] + tg_sum[4] + tg_sum[5] + tg_sum[6] + tg_sum[7]) * (1.0f / 2048.0f) + a.eps);
        *(device bfloat4*)(NORMED + base + i0) = bfloat4((v0 * rv) * *(const device float4*)(NW + wbase + i0));
        *(device bfloat4*)(NORMED + base + i1) = bfloat4((v1 * rv) * *(const device float4*)(NW + wbase + i1));
        return;
    }
    float acc = 0.0f;
    for (uint i = tid * 4u; i < a.hidden; i += 1024u) { const float4 v = float4(*(const device bfloat4*)(H + base + i)); acc += dot(v, v); }
    const float ssum = simd_sum(acc); if (lane == 0u) tg_sum[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rv = metal::rsqrt((tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3] + tg_sum[4] + tg_sum[5] + tg_sum[6] + tg_sum[7]) / float(a.hidden) + a.eps);
    for (uint i = tid * 4u; i < a.hidden; i += 1024u)
        *(device bfloat4*)(NORMED + base + i) = bfloat4((float4(*(const device bfloat4*)(H + base + i)) * rv) * *(const device float4*)(NW + wbase + i));
}

// Fused HC up-projection + stream sigmoid mix: eliminates the [rows, S*D] intermediate buffer and 1 barrier.
template <uint ROWS, bool FULL>
inline void q4_hc_up_mix_chunk(
    const device bfloat* LOW, const device bfloat* W, const device bfloat* NORMED, device bfloat* MIXED,
    constant Qwen4HcUpMixArgs& a, uint d, uint lane, uint base, uint active
) {
    float total[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) total[r] = 0.0f;
    const ulong wide = ulong(a.streams) * a.hidden;
    for (uint s = 0u; s < a.streams; ++s) {
        const device bfloat* w = W + ulong(s * a.hidden + d) * a.k;
        float acc[ROWS];
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
        for (uint i = 8u * lane; i < a.k; i += 256u) {
            const float4 w0 = float4(*(const device bfloat4*)(w + i));
            const float4 w1 = float4(*(const device bfloat4*)(w + i + 4u));
            #pragma unroll
            for (uint r = 0u; r < ROWS; ++r) {
                const uint rr = FULL ? r : min(r, active - 1u);
                const device bfloat* xr = LOW + ulong(base + rr) * a.k + i;
                acc[r] += dot(w0, float4(*(const device bfloat4*)xr)) + dot(w1, float4(*(const device bfloat4*)(xr + 4u)));
            }
        }
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            const float u = simd_sum(acc[r]);
            if (lane == 0u && r < active) {
                const float uf = float(bfloat(u));
                const float sig = float(bfloat(1.0f / (1.0f + metal::exp(-uf))));
                const float nv = float(NORMED[ulong(base + r) * wide + ulong(s) * a.hidden + d]);
                total[r] += float(bfloat(sig * nv));
            }
        }
    }
    if (lane == 0u) {
        const float inv_s = 1.0f / float(a.streams);
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            if (r < active) MIXED[ulong(base + r) * a.hidden + d] = bfloat(total[r] * inv_s);
        }
    }
}

inline float4 q4_hc_up_row(const thread bfloat4 (&wa)[4], const thread bfloat4 (&wb)[4], const device bfloat* xr) {
    const uint4 xv = *(const device uint4*)xr;
    const float4 x0 = float4(as_type<bfloat4>(xv.xy)), x1 = float4(as_type<bfloat4>(xv.zw));
    return float4(simd_sum(dot(float4(wa[0]), x0) + dot(float4(wb[0]), x1)), simd_sum(dot(float4(wa[1]), x0) + dot(float4(wb[1]), x1)),
                  simd_sum(dot(float4(wa[2]), x0) + dot(float4(wb[2]), x1)), simd_sum(dot(float4(wa[3]), x0) + dot(float4(wb[3]), x1)));
}

template <uint ROWS>
inline void q4_hc_up_mix_multi(
    const device bfloat* LOW, const device bfloat* W, const device bfloat* NORMED, device bfloat* MIXED,
    constant Qwen4HcUpMixArgs& a, uint tg, uint sg, uint lane
) {
    const uint d = tg * 2u + sg;
    if (a.rows == 0u || d >= a.hidden) return;
    if (a.k == 256u && a.streams == 4u) {
        const uint i = 8u * lane;
        const ulong wide = 4ul * a.hidden;
        bfloat4 wa[4], wb[4];
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) { const uint4 wv = *(const device uint4*)(W + ulong(s * a.hidden + d) * 256u + i); wa[s] = as_type<bfloat4>(wv.xy); wb[s] = as_type<bfloat4>(wv.zw); }
        for (uint base = 0u; base < a.rows; base += ROWS) {
            const uint active = min(ROWS, a.rows - base);
            float4 my_u = float4(0.0f);
            if (active == ROWS) {
                #pragma unroll
                for (uint r = 0u; r < ROWS; ++r) { const float4 u4 = q4_hc_up_row(wa, wb, LOW + ulong(base + r) * 256u + i); if (lane == r) my_u = u4; }
            } else {
                for (uint r = 0u; r < active; ++r) { const float4 u4 = q4_hc_up_row(wa, wb, LOW + ulong(base + r) * 256u + i); if (lane == r) my_u = u4; }
            }
            if (lane < active) {
                float tot = 0.0f;
                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) tot += float(bfloat(float(bfloat(1.0f / (1.0f + metal::exp(-float(bfloat(my_u[s])))))) * float(NORMED[ulong(base + lane) * wide + ulong(s) * a.hidden + d])));
                MIXED[ulong(base + lane) * a.hidden + d] = bfloat(tot * 0.25f);
            }
        }
        return;
    }
    for (uint base = 0u; base < a.rows; base += ROWS) {
        const uint active = min(ROWS, a.rows - base);
        if (active == ROWS) q4_hc_up_mix_chunk<ROWS, true>(LOW, W, NORMED, MIXED, a, d, lane, base, ROWS);
        else q4_hc_up_mix_chunk<ROWS, false>(LOW, W, NORMED, MIXED, a, d, lane, base, active);
    }
}

#define Q4_HC_UP_MIX_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(64)]] void NAME( \
    const device bfloat* LOW [[buffer(0)]], const device bfloat* W [[buffer(1)]], \
    const device bfloat* NORMED [[buffer(2)]], device bfloat* MIXED [[buffer(3)]], \
    constant Qwen4HcUpMixArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    q4_hc_up_mix_multi<ROWS>(LOW, W, NORMED, MIXED, a, tg, sg, lane); \
}
// Fast rows=1 HC up-mix: 4 SGs x 2 cols/SG, keeps LOW[0..255] in registers and pipelines all 4 streams.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_hc_up_mix_r1(
    const device bfloat* LOW [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    const device bfloat* NORMED [[buffer(2)]], device bfloat* MIXED [[buffer(3)]],
    constant Qwen4HcUpMixArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint d0 = tg * 8u + sg * 2u, d1 = d0 + 1u;
    if (a.rows == 0u || d0 >= a.hidden) return;
    const bool has1 = d1 < a.hidden;
    if (a.k == 256u && a.streams == 4u) {
        const uint i = 8u * lane;
        const uint4 xv = *(const device uint4*)(LOW + i);
        const float4 x0 = float4(as_type<bfloat4>(xv.xy)), x1 = float4(as_type<bfloat4>(xv.zw));
        float a0[4], a1[4];
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint4 w0v = *(const device uint4*)(W + ulong(s * a.hidden + d0) * 256u + i);
            const uint4 w1v = has1 ? *(const device uint4*)(W + ulong(s * a.hidden + d1) * 256u + i) : uint4(0u);
            a0[s] = dot(float4(as_type<bfloat4>(w0v.xy)), x0) + dot(float4(as_type<bfloat4>(w0v.zw)), x1);
            a1[s] = has1 ? (dot(float4(as_type<bfloat4>(w1v.xy)), x0) + dot(float4(as_type<bfloat4>(w1v.zw)), x1)) : 0.0f;
        }
        float t0 = 0.0f, t1 = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const float u0 = simd_sum(a0[s]), u1 = simd_sum(a1[s]);
            if (lane == 0u) {
                t0 += float(bfloat(float(bfloat(1.0f / (1.0f + metal::exp(-float(bfloat(u0)))))) * float(NORMED[ulong(s) * a.hidden + d0])));
                if (has1) t1 += float(bfloat(float(bfloat(1.0f / (1.0f + metal::exp(-float(bfloat(u1)))))) * float(NORMED[ulong(s) * a.hidden + d1])));
            }
        }
        if (lane == 0u) { MIXED[d0] = bfloat(t0 * 0.25f); if (has1) MIXED[d1] = bfloat(t1 * 0.25f); }
        return;
    }
    q4_hc_up_mix_chunk<1u, true>(LOW, W, NORMED, MIXED, a, d0, lane, 0u, 1u);
    if (has1) q4_hc_up_mix_chunk<1u, true>(LOW, W, NORMED, MIXED, a, d1, lane, 0u, 1u);
}

Q4_HC_UP_MIX_KERNEL(qwen4_hc_up_mix_r4, 4u)
Q4_HC_UP_MIX_KERNEL(qwen4_hc_up_mix_r8, 8u)
Q4_HC_UP_MIX_KERNEL(qwen4_hc_up_mix_r16, 16u)

inline bool q4_argmax_better(float a, uint ia, float b, uint ib) {
    if (isnan(a)) return !isnan(b) || ia < ib;
    if (isnan(b)) return false;
    return a > b || (a == b && ia < ib);
}

// GPU argmax for MTP greedy draft readout: 1 TG of 1024 threads, returns single u32 token id.
[[kernel, max_total_threads_per_threadgroup(1024)]] void qwen4_bf16_argmax(
    const device bfloat* logits [[buffer(0)]], device uint* out_id [[buffer(1)]], constant uint& vocab [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float vals[32]; threadgroup uint idxs[32];
    float best = -INFINITY; uint at = 0xffffffffu;
    for (uint i = tid; i < vocab; i += 1024u) { const float v = float(logits[i]); if (q4_argmax_better(v, i, best, at)) { best = v; at = i; } }
    #pragma unroll
    for (ushort d = 16u; d > 0u; d >>= 1) { const float ov = simd_shuffle_xor(best, d); const uint oi = simd_shuffle_xor(at, d); if (q4_argmax_better(ov, oi, best, at)) { best = ov; at = oi; } }
    if (lane == 0u) { vals[sg] = best; idxs[sg] = at; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;
    best = vals[lane]; at = idxs[lane];
    #pragma unroll
    for (ushort d = 16u; d > 0u; d >>= 1) { const float ov = simd_shuffle_xor(best, d); const uint oi = simd_shuffle_xor(at, d); if (q4_argmax_better(ov, oi, best, at)) { best = ov; at = oi; } }
    if (lane == 0u) out_id[0] = at;
}

inline bool q4_mtp_route_better(float v, int id, float best_v, int best_id) {
    if (best_id < 0) return id >= 0;
    if (id < 0) return false;
    if (isnan(v)) return !isnan(best_v) || id < best_id;
    if (isnan(best_v)) return false;
    return v > best_v || (v == best_v && id < best_id);
}

// GPU top-k router for single-row MTP experts (matches mtp_host.route tie-breaking and FP32 softmax).
[[kernel, max_total_threads_per_threadgroup(32)]] void qwen4_mtp_route(
    const device bfloat* logits [[buffer(0)]], device int* picks [[buffer(1)]], device float* weights [[buffer(2)]],
    constant Qwen4MtpMoeArgs& a [[buffer(3)]], uint lane [[thread_index_in_simdgroup]]
) {
    if (a.top_k == 0u || a.top_k > 16u || a.num_experts < a.top_k) return;
    float lv[8]; bool alive[8];
    const bool cached = a.num_experts <= 256u;
    if (cached) {
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) { const uint idx = lane + j * 32u; alive[j] = idx < a.num_experts; lv[j] = alive[j] ? float(logits[idx]) : -INFINITY; }
    }
    int out_ids[16]; float out_vals[16];
    for (uint k = 0u; k < a.top_k; ++k) {
        float best_v = -INFINITY; int best_id = -1;
        if (cached) {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) { if (!alive[j]) continue; const int id = int(lane + j * 32u); if (q4_mtp_route_better(lv[j], id, best_v, best_id)) { best_v = lv[j]; best_id = id; } }
        } else {
            for (uint idx = lane; idx < a.num_experts; idx += 32u) {
                bool taken = false; for (uint prev = 0u; prev < k; ++prev) if (out_ids[prev] == int(idx)) { taken = true; break; }
                if (taken) continue;
                const float v = float(logits[idx]); if (q4_mtp_route_better(v, int(idx), best_v, best_id)) { best_v = v; best_id = int(idx); }
            }
        }
        #pragma unroll
        for (ushort off = 16u; off > 0u; off >>= 1) { const float ov = simd_shuffle_xor(best_v, off); const int oid = simd_shuffle_xor(best_id, off); if (q4_mtp_route_better(ov, oid, best_v, best_id)) { best_v = ov; best_id = oid; } }
        out_ids[k] = best_id; out_vals[k] = best_v;
        if (cached && best_id >= 0 && (uint(best_id) & 31u) == lane) alive[uint(best_id) >> 5] = false;
    }
    if (lane == 0u) {
        const float hi = out_vals[0]; float sum = 0.0f;
        for (uint k = 0u; k < a.top_k; ++k) { out_vals[k] = precise::exp(out_vals[k] - hi); sum += out_vals[k]; }
        for (uint k = 0u; k < a.top_k; ++k) { picks[k] = out_ids[k]; weights[k] = out_vals[k] / sum; }
    }
}

// GPU-resident MTP routed gate+up+SwiGLU for all top-k experts in one parallel dispatch.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_mtp_moe_gu_swiglu(
    const device bfloat* X [[buffer(0)]], const device Qwen4MtpExpert* experts [[buffer(1)]],
    const device int* picks [[buffer(2)]], device bfloat* acts [[buffer(3)]], constant Qwen4MtpMoeArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint s = tg.y, j = tg.x * 8u + sg;
    if (s >= a.top_k || j >= a.inter) return;
    const int e = picks[s];
    if (e < 0 || uint(e) >= a.num_experts) { if (lane == 0u) acts[ulong(s) * a.inter + j] = bfloat(0.0f); return; }
    const device bfloat* wg = experts[uint(e)].gate + ulong(j) * a.hidden;
    const device bfloat* wu = experts[uint(e)].up + ulong(j) * a.hidden;
    float ag = 0.0f, au = 0.0f;
    for (uint i = 8u * lane; i < a.hidden; i += 256u) {
        const float4 x0 = float4(*(const device bfloat4*)(X + i)), x1 = float4(*(const device bfloat4*)(X + i + 4u));
        ag += dot(float4(*(const device bfloat4*)(wg + i)), x0) + dot(float4(*(const device bfloat4*)(wg + i + 4u)), x1);
        au += dot(float4(*(const device bfloat4*)(wu + i)), x0) + dot(float4(*(const device bfloat4*)(wu + i + 4u)), x1);
    }
    const float sgv = simd_sum(ag), suv = simd_sum(au);
    if (lane == 0u) {
        const float gv = float(bfloat(sgv)), uv = float(bfloat(suv)), ex = metal::precise::exp(-metal::abs(gv));
        acts[ulong(s) * a.inter + j] = bfloat(float(bfloat((gv < 0.0f ? gv * ex : gv) / (1.0f + ex))) * uv);
    }
}

// Fused K-split shared gate + up + SwiGLU (exact match to ksplit + pf_act, eliminates shared_g/u + swiglu barrier).
template <uint ROWS>
inline void q4_bf16_gu_swiglu_multi(
    const device bfloat* X, const device bfloat* Wg, const device bfloat* Wu, device bfloat* ACT,
    constant Qwen4Bf16Args& a, uint j, uint sg, uint lane, uint tid, threadgroup float (&pg)[4][ROWS], threadgroup float (&pu)[4][ROWS]
) {
    if (a.rows == 0u || j >= a.n) return;
    const device bfloat* wg = Wg + ulong(j) * a.k;
    const device bfloat* wu = Wu + ulong(j) * a.k;
    for (uint base = 0u; base < a.rows; base += ROWS) {
        if (base != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint active = min(ROWS, a.rows - base);
        float ag[ROWS], au[ROWS];
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }
        uint i = 8u * tid;
        if constexpr (ROWS == 1u) {
            for (; i + 1024u < a.k; i += 2048u) {
                const uint4 ga = *(const device uint4*)(wg + i), gb = *(const device uint4*)(wg + i + 1024u);
                const uint4 ua = *(const device uint4*)(wu + i), ub = *(const device uint4*)(wu + i + 1024u);
                const uint4 xa = *(const device uint4*)(X + ulong(base) * a.k + i);
                const uint4 xb = *(const device uint4*)(X + ulong(base) * a.k + i + 1024u);
                const float4 xa0 = float4(as_type<bfloat4>(xa.xy)), xa1 = float4(as_type<bfloat4>(xa.zw));
                const float4 xb0 = float4(as_type<bfloat4>(xb.xy)), xb1 = float4(as_type<bfloat4>(xb.zw));
                ag[0] += dot(float4(as_type<bfloat4>(ga.xy)), xa0) + dot(float4(as_type<bfloat4>(ga.zw)), xa1);
                ag[0] += dot(float4(as_type<bfloat4>(gb.xy)), xb0) + dot(float4(as_type<bfloat4>(gb.zw)), xb1);
                au[0] += dot(float4(as_type<bfloat4>(ua.xy)), xa0) + dot(float4(as_type<bfloat4>(ua.zw)), xa1);
                au[0] += dot(float4(as_type<bfloat4>(ub.xy)), xb0) + dot(float4(as_type<bfloat4>(ub.zw)), xb1);
            }
        }
        for (; i < a.k; i += 1024u) {
            const uint4 gv = *(const device uint4*)(wg + i), uv = *(const device uint4*)(wu + i);
            const float4 g0 = float4(as_type<bfloat4>(gv.xy)), g1 = float4(as_type<bfloat4>(gv.zw));
            const float4 u0 = float4(as_type<bfloat4>(uv.xy)), u1 = float4(as_type<bfloat4>(uv.zw));
            #pragma unroll
            for (uint r = 0u; r < ROWS; ++r) {
                const uint4 xv = *(const device uint4*)(X + ulong(base + min(r, active - 1u)) * a.k + i);
                const float4 x0 = float4(as_type<bfloat4>(xv.xy)), x1 = float4(as_type<bfloat4>(xv.zw));
                ag[r] += dot(g0, x0) + dot(g1, x1);
                au[r] += dot(u0, x0) + dot(u1, x1);
            }
        }
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) { const float sgv = simd_sum(ag[r]), suv = simd_sum(au[r]); if (lane == 0u) { pg[sg][r] = sgv; pu[sg][r] = suv; } }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < active) {
            const float g = float(bfloat(pg[0][lane] + pg[1][lane] + pg[2][lane] + pg[3][lane]));
            const float u = float(bfloat(pu[0][lane] + pu[1][lane] + pu[2][lane] + pu[3][lane]));
            const float e = metal::exp(-metal::abs(g));
            ACT[ulong(base + lane) * a.ldy + j] = bfloat(float(bfloat((g < 0.0f ? g * e : g) / (1.0f + e))) * u);
        }
    }
}
#define Q4_BF16_GU_SWIGLU_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device bfloat* Wg [[buffer(1)]], const device bfloat* Wu [[buffer(2)]], \
    device bfloat* ACT [[buffer(3)]], constant Qwen4Bf16Args& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float pg[4][ROWS], pu[4][ROWS]; \
    q4_bf16_gu_swiglu_multi<ROWS>(X, Wg, Wu, ACT, a, tg, sg, lane, tid, pg, pu); \
}
Q4_BF16_GU_SWIGLU_KERNEL(qwen4_bf16_gu_swiglu_r1, 1u)
Q4_BF16_GU_SWIGLU_KERNEL(qwen4_bf16_gu_swiglu_r4, 4u)
Q4_BF16_GU_SWIGLU_KERNEL(qwen4_bf16_gu_swiglu_r8, 8u)
Q4_BF16_GU_SWIGLU_KERNEL(qwen4_bf16_gu_swiglu_r16, 16u)

// GPU-resident MTP routed down-proj + weighted top-k sum + sigmoid-gated shared expert add.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_mtp_moe_down_combine(
    const device bfloat* acts [[buffer(0)]], const device Qwen4MtpExpert* experts [[buffer(1)]],
    const device int* picks [[buffer(2)]], const device float* weights [[buffer(3)]],
    const device bfloat* shared [[buffer(4)]], const device bfloat* shared_gate [[buffer(5)]],
    device bfloat* out [[buffer(6)]], constant Qwen4MtpMoeArgs& a [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint j = tg * 8u + sg;
    if (j >= a.hidden) return;
    float total = 0.0f;
    for (uint s = 0u; s < a.top_k; ++s) {
        const int e = picks[s];
        if (e < 0 || uint(e) >= a.num_experts) continue;
        const device bfloat* wd = experts[uint(e)].down + ulong(j) * a.inter, *ax = acts + ulong(s) * a.inter;
        float acc = 0.0f;
        for (uint i = 8u * lane; i < a.inter; i += 256u) {
            const float4 a0 = float4(*(const device bfloat4*)(ax + i)), a1 = float4(*(const device bfloat4*)(ax + i + 4u));
            acc += dot(float4(*(const device bfloat4*)(wd + i)), a0) + dot(float4(*(const device bfloat4*)(wd + i + 4u)), a1);
        }
        const float v = simd_sum(acc);
        if (lane == 0u) total += weights[s] * float(bfloat(v));
    }
    if (lane == 0u) out[j] = bfloat(total + (1.0f / (1.0f + metal::precise::exp(-float(shared_gate[0])))) * float(shared[j]));
}

// In-encoder QSA KV and index_k cache scatter: eliminates 3 blit encoder switches per QSA layer.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_qsa_cache_write(
    const device ushort* GP [[buffer(0)]], const device ushort* Kin [[buffer(1)]],
    device ushort* Kc [[buffer(2)]], device ushort* Vc [[buffer(3)]], device ushort* Ic [[buffer(4)]],
    constant Qwen4QsaCacheArgs& a [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    const uint r = tg.y;
    if (r >= a.rows) return;
    if (tg.x < a.kv) {
        const uint h = tg.x;
        const ulong dst = (ulong(a.start + r) * a.kv + h) * 256u + tid;
        if (a.write_k != 0u) Kc[dst] = Kin[(ulong(r) * a.kv + h) * 256u + tid];
        Vc[dst] = GP[ulong(r) * a.proj_w + a.v_off + h * 256u + tid];
    } else {
        const ulong src = ulong(r) * a.proj_w + a.ik_off, dst = ulong(a.start + r) * a.index_dim;
        for (uint d = tid; d < a.index_dim; d += 256u) Ic[dst + d] = GP[src + d];
    }
}

// Fused QSA part-merge + output gate: eliminates the separate hc_pointwise output_gate dispatch and barrier.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_qsa_merge_gated(
    const device float* PO [[buffer(0)]], const device float* PM [[buffer(1)]],
    const device bfloat* GP [[buffer(2)]], device bfloat* OUT [[buffer(3)]],
    constant Qwen4QsaMergeArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    const uint h = tg.x, r = tg.y;
    if (h >= a.heads || r >= a.rows) return;
    const ulong at = (ulong(r) * a.heads + h) * a.parts;
    float top = -INFINITY, total = 0.0f, acc = 0.0f;
    for (uint k = 0u; k < a.parts; ++k) top = metal::max(top, PM[(at + k) * 2u]);
    for (uint k = 0u; k < a.parts; ++k) {
        const float mk = PM[(at + k) * 2u], w = mk == -INFINITY ? 0.0f : metal::exp(mk - top);
        total = fma(PM[(at + k) * 2u + 1u], w, total);
        acc = fma(PO[(at + k) * 256u + tid], w, acc);
    }
    const float x = float(bfloat(acc / total)), g = float(GP[ulong(r) * a.proj_w + h * 512u + 256u + tid]);
    const float e = metal::precise::exp(a.round_mid != 0u ? -metal::abs(g) : (g < 0.0f ? 0.5f * g : -g));
    const float res = (a.round_mid != 0u) ? (x * float(bfloat((g < 0.0f ? e : 1.0f) / (1.0f + e))))
        : ((g < 0.0f) ? (((x * e) * e) / (1.0f + e * e)) : (x * (1.0f / (1.0f + e))));
    OUT[(ulong(r) * a.heads + h) * 256u + tid] = bfloat(res);
}

inline bfloat4 q4_hc_branch4(bfloat4 h, bfloat4 br, float g, uint round_mid) {
    const float4 hf = float4(h), bf = float4(br);
    return (round_mid != 0u) ? bfloat4(hf + float4(bfloat4(bf * g))) : bfloat4(fma(bf, float4(g), hf));
}

// Fused residual branch writeback + next boundary HC RMS norm: eliminates 1 barrier and 1 read of H per boundary.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_hc_writeback_norm(
    device bfloat* H [[buffer(0)]], const device bfloat* BR [[buffer(1)]], const device bfloat* INJ [[buffer(2)]],
    const device float* NW [[buffer(3)]], device bfloat* NORMED [[buffer(4)]], constant Qwen4HcWbNormArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]
) {
    const uint s = tg.x, r = tg.y;
    if (s >= a.streams || r >= a.rows) return;
    const ulong base = ulong(r * a.streams + s) * a.hidden, br_base = ulong(r) * a.hidden, wbase = ulong(s) * a.hidden;
    const float g = float(INJ[ulong(r) * a.streams + s]);
    threadgroup float tg_sum[8];
    if (a.hidden == 2048u) {
        const uint i0 = tid * 4u, i1 = i0 + 1024u;
        const bfloat4 h0 = q4_hc_branch4(*(const device bfloat4*)(H + base + i0), *(const device bfloat4*)(BR + br_base + i0), g, a.round_mid);
        const bfloat4 h1 = q4_hc_branch4(*(const device bfloat4*)(H + base + i1), *(const device bfloat4*)(BR + br_base + i1), g, a.round_mid);
        *(device bfloat4*)(H + base + i0) = h0; *(device bfloat4*)(H + base + i1) = h1;
        const float4 f0 = float4(h0), f1 = float4(h1);
        const float ssum = simd_sum(dot(f0, f0) + dot(f1, f1));
        if (lane == 0u) tg_sum[sg] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float rv = metal::rsqrt((tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3] + tg_sum[4] + tg_sum[5] + tg_sum[6] + tg_sum[7]) * (1.0f / 2048.0f) + a.eps);
        *(device bfloat4*)(NORMED + base + i0) = bfloat4((f0 * rv) * *(const device float4*)(NW + wbase + i0));
        *(device bfloat4*)(NORMED + base + i1) = bfloat4((f1 * rv) * *(const device float4*)(NW + wbase + i1));
        return;
    }
    float acc = 0.0f;
    for (uint i = tid * 4u; i < a.hidden; i += 1024u) {
        const bfloat4 h4 = q4_hc_branch4(*(const device bfloat4*)(H + base + i), *(const device bfloat4*)(BR + br_base + i), g, a.round_mid);
        *(device bfloat4*)(H + base + i) = h4; const float4 f4 = float4(h4); acc += dot(f4, f4);
    }
    const float ssum = simd_sum(acc); if (lane == 0u) tg_sum[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rv = metal::rsqrt((tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3] + tg_sum[4] + tg_sum[5] + tg_sum[6] + tg_sum[7]) / float(a.hidden) + a.eps);
    for (uint i = tid * 4u; i < a.hidden; i += 1024u)
        *(device bfloat4*)(NORMED + base + i) = bfloat4((float4(*(const device bfloat4*)(H + base + i)) * rv) * *(const device float4*)(NW + wbase + i));
}

// Broadcast 1-stream staged token embeddings into S identical HC streams on GPU (4x smaller host stage).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_embed_broadcast(
    const device uint4* SRC [[buffer(0)]], device uint4* DST [[buffer(1)]],
    constant uint4& a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    const uint r = tg.y, h8 = a.x, streams = a.y, rows = a.z;
    if (r >= rows) return;
    const uint c = tg.x * 256u + tid;
    if (c >= h8) return;
    const uint4 v = SRC[ulong(r) * h8 + c];
    const ulong base = ulong(r) * streams * h8 + c;
    for (uint s = 0u; s < streams; ++s) DST[base + ulong(s) * h8] = v;
}
