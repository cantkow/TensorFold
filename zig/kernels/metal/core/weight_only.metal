// The build prefixes the shared weight-only header under these Metal scalar and pointer definitions.
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;
#define TF_INLINE inline
#define TF_DATA device
#define TF_INDEX ulong
#define TF_FROM_BITS as_type<float>
#define TF_TO_BITS as_type<uint>
#define TF_LDEXP ldexp
#define TF_FMA fma
#define TF_HALF(bits) float(as_type<half>(ushort(bits)))
// TF_WEIGHT_ONLY_HEADER

#define TF_WO_METAL(NAME, CONTROL) \
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void NAME( \
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]], \
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]], \
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]], \
    constant int& repetition [[buffer(6)]], uint lid [[thread_index_in_threadgroup]], \
    uint2 group [[threadgroup_position_in_grid]]) { \
    const int lane = lid & 31, col = int(group.x) * 4 + int(lid >> 5), row = int(group.y); \
    if (col >= p.n || row >= p.rows) return; \
    float total = 0.0f; \
    for (int first = 0; first < p.k; first += p.group) { \
        float partial = tf_wo_partial(x, w, s, b, p, row, col, first, lane, CONTROL); \
        for (int offset = 16; offset; offset >>= 1) { \
            partial += simd_shuffle_xor(partial, offset); \
            if (CONTROL == 4) partial = tf_wo_bf(tf_wo_round(partial)); \
        } \
        total += partial; if (CONTROL == 4) total = tf_wo_bf(tf_wo_round(total)); \
    } \
    if (CONTROL == 1 && isnan(total)) total = 0.0f; \
    if (CONTROL == 2) total += float(repetition); \
    if (lane == 0) out[ulong(row) * p.n + col] = tf_wo_round(total); \
}
TF_WO_METAL(tf_weight_only_projection, 0)

// Vectorized BF16 GEMV/GEMM (4 rows/TG reuse, ushort4 loads, row-independent FP32 sum order).
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_weight_only_bf16_fast(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device ushort* out [[buffer(2)]], constant TfWeightOnly& p [[buffer(3)]],
    constant uint2& layout [[buffer(4)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const uint lane = lid & 31u, col = group.x * 4u + (lid >> 5), row0 = group.y * 4u;
    if (col >= uint(p.n) || row0 >= uint(p.rows)) return;
    const uint n_rows = min(4u, uint(p.rows) - row0);
    const uint k4 = uint(p.k) >> 2;
    const device ushort4* w4 = (const device ushort4*)w + ulong(col) * k4;
    const device ushort4* x4 = (const device ushort4*)x + ulong(row0) * k4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        const ushort4 wv = w4[i];
        const float w0 = tf_wo_bf(wv.x), w1 = tf_wo_bf(wv.y), w2 = tf_wo_bf(wv.z), w3 = tf_wo_bf(wv.w);
        const ushort4 x0 = x4[i];
        a0 = fma(tf_wo_bf(x0.x), w0, fma(tf_wo_bf(x0.y), w1, fma(tf_wo_bf(x0.z), w2, fma(tf_wo_bf(x0.w), w3, a0))));
        if (n_rows > 1u) {
            const ushort4 x1 = x4[ulong(k4) + i];
            a1 = fma(tf_wo_bf(x1.x), w0, fma(tf_wo_bf(x1.y), w1, fma(tf_wo_bf(x1.z), w2, fma(tf_wo_bf(x1.w), w3, a1))));
        }
        if (n_rows > 2u) {
            const ushort4 x2 = x4[2ul * k4 + i];
            a2 = fma(tf_wo_bf(x2.x), w0, fma(tf_wo_bf(x2.y), w1, fma(tf_wo_bf(x2.z), w2, fma(tf_wo_bf(x2.w), w3, a2))));
        }
        if (n_rows > 3u) {
            const ushort4 x3 = x4[3ul * k4 + i];
            a3 = fma(tf_wo_bf(x3.x), w0, fma(tf_wo_bf(x3.y), w1, fma(tf_wo_bf(x3.z), w2, fma(tf_wo_bf(x3.w), w3, a3))));
        }
    }
    const ulong stride = layout.x > 0u ? ulong(layout.x) : ulong(p.n);
    const ulong dst = ulong(layout.y) + col;
    const float s0 = simd_sum(a0);
    if (lane == 0u) out[ulong(row0) * stride + dst] = tf_wo_round(s0);
    if (n_rows > 1u) { const float s1 = simd_sum(a1); if (lane == 0u) out[ulong(row0 + 1u) * stride + dst] = tf_wo_round(s1); }
    if (n_rows > 2u) { const float s2 = simd_sum(a2); if (lane == 0u) out[ulong(row0 + 2u) * stride + dst] = tf_wo_round(s2); }
    if (n_rows > 3u) { const float s3 = simd_sum(a3); if (lane == 0u) out[ulong(row0 + 3u) * stride + dst] = tf_wo_round(s3); }
}

// Wide K-split BF16 GEMV/GEMM (8 simdgroups per output col for small-N projections like HC/router).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_weight_only_bf16_wide(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device ushort* out [[buffer(2)]], constant TfWeightOnly& p [[buffer(3)]],
    constant uint2& layout [[buffer(4)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const uint col = group.x, row0 = group.y * 4u;
    if (col >= uint(p.n) || row0 >= uint(p.rows)) return;
    const uint n_rows = min(4u, uint(p.rows) - row0);
    const uint k4 = uint(p.k) >> 2, lane = lid & 31u, sg = lid >> 5;
    const device ushort4* w4 = (const device ushort4*)w + ulong(col) * k4;
    const device ushort4* x4 = (const device ushort4*)x + ulong(row0) * k4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint i = lid; i < k4; i += 256u) {
        const ushort4 wv = w4[i];
        const float w0 = tf_wo_bf(wv.x), w1 = tf_wo_bf(wv.y), w2 = tf_wo_bf(wv.z), w3 = tf_wo_bf(wv.w);
        const ushort4 x0 = x4[i];
        a0 = fma(tf_wo_bf(x0.x), w0, fma(tf_wo_bf(x0.y), w1, fma(tf_wo_bf(x0.z), w2, fma(tf_wo_bf(x0.w), w3, a0))));
        if (n_rows > 1u) {
            const ushort4 x1 = x4[ulong(k4) + i];
            a1 = fma(tf_wo_bf(x1.x), w0, fma(tf_wo_bf(x1.y), w1, fma(tf_wo_bf(x1.z), w2, fma(tf_wo_bf(x1.w), w3, a1))));
        }
        if (n_rows > 2u) {
            const ushort4 x2 = x4[2ul * k4 + i];
            a2 = fma(tf_wo_bf(x2.x), w0, fma(tf_wo_bf(x2.y), w1, fma(tf_wo_bf(x2.z), w2, fma(tf_wo_bf(x2.w), w3, a2))));
        }
        if (n_rows > 3u) {
            const ushort4 x3 = x4[3ul * k4 + i];
            a3 = fma(tf_wo_bf(x3.x), w0, fma(tf_wo_bf(x3.y), w1, fma(tf_wo_bf(x3.z), w2, fma(tf_wo_bf(x3.w), w3, a3))));
        }
    }
    threadgroup float part[8][4];
    const float s0 = simd_sum(a0);
    const float s1 = n_rows > 1u ? simd_sum(a1) : 0.0f;
    const float s2 = n_rows > 2u ? simd_sum(a2) : 0.0f;
    const float s3 = n_rows > 3u ? simd_sum(a3) : 0.0f;
    if (lane == 0u) { part[sg][0] = s0; part[sg][1] = s1; part[sg][2] = s2; part[sg][3] = s3; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < n_rows) {
        float total = 0.0f;
        for (uint g = 0u; g < 8u; ++g) total += part[g][lid];
        const ulong stride = layout.x > 0u ? ulong(layout.x) : ulong(p.n);
        out[ulong(row0 + lid) * stride + ulong(layout.y) + col] = tf_wo_round(total);
    }
}

inline float tf_wo_meta_fast(device const uchar* bytes, ulong idx, int scale_kind) {
    if (scale_kind == 0) return tf_wo_bf(((const device ushort*)bytes)[idx]);
    if (scale_kind == 1) return float(((const device half*)bytes)[idx]);
    return ((const device float*)bytes)[idx];
}

// Fast single-row MLX4 group-64 decode GEMV: 2 output cols/simdgroup (8 cols/TG), coalesced uint32 + ushort4 loads, 1 simd_sum.
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_weight_only_mlx4_g64_r1(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant uint2& layout [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const uint lane = lid & 31u, sg = lid >> 5;
    const uint col0 = group.x * 8u + sg * 2u;
    if (col0 >= uint(p.n)) return;
    const uint col1 = col0 + 1u;
    const bool has1 = col1 < uint(p.n);
    const uint n_groups = uint(p.k) >> 6;
    const uint w_stride = uint(p.k) >> 3;
    const device uint* w0_ptr = (const device uint*)w + ulong(col0) * w_stride;
    const device uint* w1_ptr = has1 ? ((const device uint*)w + ulong(col1) * w_stride) : w0_ptr;
    const device ushort4* x4 = (const device ushort4*)x;
    const ulong sb0 = ulong(col0) * n_groups;
    const ulong sb1 = has1 ? (ulong(col1) * n_groups) : sb0;
    const uint g_lane = lane >> 3, wi_lane = lane & 7u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint g0 = 0u; g0 < n_groups; g0 += 4u) {
        const uint g = g0 + g_lane;
        if (g < n_groups) {
            const uint word_idx = (g << 3) | wi_lane;
            const uint k4 = word_idx << 1;
            const ushort4 xa = x4[k4];
            const ushort4 xb = x4[k4 + 1u];
            const float x0 = tf_wo_bf(xa.x), x1 = tf_wo_bf(xa.y), x2 = tf_wo_bf(xa.z), x3 = tf_wo_bf(xa.w);
            const float x4f = tf_wo_bf(xb.x), x5 = tf_wo_bf(xb.y), x6 = tf_wo_bf(xb.z), x7 = tf_wo_bf(xb.w);
            const float sx = ((x0 + x1) + (x2 + x3)) + ((x4f + x5) + (x6 + x7));
            {
                const uint q = w0_ptr[word_idx];
                const float sc = tf_wo_meta_fast(s, sb0 + g, p.scale_kind);
                const float bi = tf_wo_meta_fast(b, sb0 + g, p.scale_kind);
                const float sq =
                    fma(x0, float(q & 15u), fma(x1, float((q >> 4) & 15u),
                    fma(x2, float((q >> 8) & 15u), fma(x3, float((q >> 12) & 15u),
                    fma(x4f, float((q >> 16) & 15u), fma(x5, float((q >> 20) & 15u),
                    fma(x6, float((q >> 24) & 15u), x7 * float(q >> 28))))))));
                a0 = fma(sq, sc, fma(sx, bi, a0));
            }
            if (has1) {
                const uint q = w1_ptr[word_idx];
                const float sc = tf_wo_meta_fast(s, sb1 + g, p.scale_kind);
                const float bi = tf_wo_meta_fast(b, sb1 + g, p.scale_kind);
                const float sq =
                    fma(x0, float(q & 15u), fma(x1, float((q >> 4) & 15u),
                    fma(x2, float((q >> 8) & 15u), fma(x3, float((q >> 12) & 15u),
                    fma(x4f, float((q >> 16) & 15u), fma(x5, float((q >> 20) & 15u),
                    fma(x6, float((q >> 24) & 15u), x7 * float(q >> 28))))))));
                a1 = fma(sq, sc, fma(sx, bi, a1));
            }
        }
    }
    const ulong dst = ulong(layout.y) + col0;
    const float sum0 = simd_sum(a0);
    if (lane == 0u) out[dst] = tf_wo_round(sum0);
    if (has1) {
        const float sum1 = simd_sum(a1);
        if (lane == 0u) out[dst + 1u] = tf_wo_round(sum1);
    }
}

// Fast multi-row MLX4 group-64 GEMV/GEMM (4 cols/TG, up to 4 rows reused per weight read).
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_weight_only_mlx4_g64_fast(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant uint2& layout [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const uint lane = lid & 31u, col = group.x * 4u + (lid >> 5), row0 = group.y * 4u;
    if (col >= uint(p.n) || row0 >= uint(p.rows)) return;
    const uint n_rows = min(4u, uint(p.rows) - row0);
    const uint n_groups = uint(p.k) >> 6;
    const uint k4 = uint(p.k) >> 2;
    const device uint* w_ptr = (const device uint*)w + ulong(col) * (uint(p.k) >> 3);
    const device ushort4* x4 = (const device ushort4*)x + ulong(row0) * k4;
    const ulong sb_base = ulong(col) * n_groups;
    const uint g_lane = lane >> 3, wi_lane = lane & 7u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint g0 = 0u; g0 < n_groups; g0 += 4u) {
        const uint g = g0 + g_lane;
        if (g < n_groups) {
            const uint word_idx = (g << 3) | wi_lane;
            const uint q = w_ptr[word_idx];
            const float sc = tf_wo_meta_fast(s, sb_base + g, p.scale_kind);
            const float bi = tf_wo_meta_fast(b, sb_base + g, p.scale_kind);
            const float w0 = fma(float(q & 15u), sc, bi);
            const float w1 = fma(float((q >> 4) & 15u), sc, bi);
            const float w2 = fma(float((q >> 8) & 15u), sc, bi);
            const float w3 = fma(float((q >> 12) & 15u), sc, bi);
            const float w4 = fma(float((q >> 16) & 15u), sc, bi);
            const float w5 = fma(float((q >> 20) & 15u), sc, bi);
            const float w6 = fma(float((q >> 24) & 15u), sc, bi);
            const float w7 = fma(float(q >> 28), sc, bi);
            const uint k4i = word_idx << 1;
            {
                const ushort4 xa = x4[k4i], xb = x4[k4i + 1u];
                a0 = fma(tf_wo_bf(xa.x), w0, fma(tf_wo_bf(xa.y), w1, fma(tf_wo_bf(xa.z), w2, fma(tf_wo_bf(xa.w), w3,
                     fma(tf_wo_bf(xb.x), w4, fma(tf_wo_bf(xb.y), w5, fma(tf_wo_bf(xb.z), w6, fma(tf_wo_bf(xb.w), w7, a0))))))));
            }
            if (n_rows > 1u) {
                const ushort4 xa = x4[ulong(k4) + k4i], xb = x4[ulong(k4) + k4i + 1u];
                a1 = fma(tf_wo_bf(xa.x), w0, fma(tf_wo_bf(xa.y), w1, fma(tf_wo_bf(xa.z), w2, fma(tf_wo_bf(xa.w), w3,
                     fma(tf_wo_bf(xb.x), w4, fma(tf_wo_bf(xb.y), w5, fma(tf_wo_bf(xb.z), w6, fma(tf_wo_bf(xb.w), w7, a1))))))));
            }
            if (n_rows > 2u) {
                const ushort4 xa = x4[2ul * k4 + k4i], xb = x4[2ul * k4 + k4i + 1u];
                a2 = fma(tf_wo_bf(xa.x), w0, fma(tf_wo_bf(xa.y), w1, fma(tf_wo_bf(xa.z), w2, fma(tf_wo_bf(xa.w), w3,
                     fma(tf_wo_bf(xb.x), w4, fma(tf_wo_bf(xb.y), w5, fma(tf_wo_bf(xb.z), w6, fma(tf_wo_bf(xb.w), w7, a2))))))));
            }
            if (n_rows > 3u) {
                const ushort4 xa = x4[3ul * k4 + k4i], xb = x4[3ul * k4 + k4i + 1u];
                a3 = fma(tf_wo_bf(xa.x), w0, fma(tf_wo_bf(xa.y), w1, fma(tf_wo_bf(xa.z), w2, fma(tf_wo_bf(xa.w), w3,
                     fma(tf_wo_bf(xb.x), w4, fma(tf_wo_bf(xb.y), w5, fma(tf_wo_bf(xb.z), w6, fma(tf_wo_bf(xb.w), w7, a3))))))));
            }
        }
    }
    const ulong stride = layout.x > 0u ? ulong(layout.x) : ulong(p.n);
    const ulong dst = ulong(layout.y) + col;
    const float s0 = simd_sum(a0);
    if (lane == 0u) out[ulong(row0) * stride + dst] = tf_wo_round(s0);
    if (n_rows > 1u) { const float s1 = simd_sum(a1); if (lane == 0u) out[ulong(row0 + 1u) * stride + dst] = tf_wo_round(s1); }
    if (n_rows > 2u) { const float s2 = simd_sum(a2); if (lane == 0u) out[ulong(row0 + 2u) * stride + dst] = tf_wo_round(s2); }
    if (n_rows > 3u) { const float s3 = simd_sum(a3); if (lane == 0u) out[ulong(row0 + 3u) * stride + dst] = tf_wo_round(s3); }
}

// Wide K-split MLX4 group-64 GEMV/GEMM (4 simdgroups = 128 threads/col = 1024 K-elems/iter, up to 4 rows reused).
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_weight_only_mlx4_g64_wide(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant uint2& layout [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const uint col = group.x, row0 = group.y * 4u;
    if (col >= uint(p.n) || row0 >= uint(p.rows)) return;
    const uint n_rows = min(4u, uint(p.rows) - row0);
    const uint n_groups = uint(p.k) >> 6;
    const uint k4 = uint(p.k) >> 2;
    const uint lane = lid & 31u, sg = lid >> 5;
    const device uint* w_ptr = (const device uint*)w + ulong(col) * (uint(p.k) >> 3);
    const device ushort4* x4 = (const device ushort4*)x + ulong(row0) * k4;
    const ulong sb_base = ulong(col) * n_groups;
    const uint g_off = lid >> 3, wi_off = lid & 7u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint g0 = 0u; g0 < n_groups; g0 += 16u) {
        const uint g = g0 + g_off;
        if (g < n_groups) {
            const uint word_idx = (g << 3) | wi_off;
            const uint q = w_ptr[word_idx];
            const float sc = tf_wo_meta_fast(s, sb_base + g, p.scale_kind);
            const float bi = tf_wo_meta_fast(b, sb_base + g, p.scale_kind);
            const float w0 = fma(float(q & 15u), sc, bi);
            const float w1 = fma(float((q >> 4) & 15u), sc, bi);
            const float w2 = fma(float((q >> 8) & 15u), sc, bi);
            const float w3 = fma(float((q >> 12) & 15u), sc, bi);
            const float w4 = fma(float((q >> 16) & 15u), sc, bi);
            const float w5 = fma(float((q >> 20) & 15u), sc, bi);
            const float w6 = fma(float((q >> 24) & 15u), sc, bi);
            const float w7 = fma(float(q >> 28), sc, bi);
            const uint k4i = word_idx << 1;
            {
                const ushort4 xa = x4[k4i], xb = x4[k4i + 1u];
                a0 = fma(tf_wo_bf(xa.x), w0, fma(tf_wo_bf(xa.y), w1, fma(tf_wo_bf(xa.z), w2, fma(tf_wo_bf(xa.w), w3,
                     fma(tf_wo_bf(xb.x), w4, fma(tf_wo_bf(xb.y), w5, fma(tf_wo_bf(xb.z), w6, fma(tf_wo_bf(xb.w), w7, a0))))))));
            }
            if (n_rows > 1u) {
                const ushort4 xa = x4[ulong(k4) + k4i], xb = x4[ulong(k4) + k4i + 1u];
                a1 = fma(tf_wo_bf(xa.x), w0, fma(tf_wo_bf(xa.y), w1, fma(tf_wo_bf(xa.z), w2, fma(tf_wo_bf(xa.w), w3,
                     fma(tf_wo_bf(xb.x), w4, fma(tf_wo_bf(xb.y), w5, fma(tf_wo_bf(xb.z), w6, fma(tf_wo_bf(xb.w), w7, a1))))))));
            }
            if (n_rows > 2u) {
                const ushort4 xa = x4[2ul * k4 + k4i], xb = x4[2ul * k4 + k4i + 1u];
                a2 = fma(tf_wo_bf(xa.x), w0, fma(tf_wo_bf(xa.y), w1, fma(tf_wo_bf(xa.z), w2, fma(tf_wo_bf(xa.w), w3,
                     fma(tf_wo_bf(xb.x), w4, fma(tf_wo_bf(xb.y), w5, fma(tf_wo_bf(xb.z), w6, fma(tf_wo_bf(xb.w), w7, a2))))))));
            }
            if (n_rows > 3u) {
                const ushort4 xa = x4[3ul * k4 + k4i], xb = x4[3ul * k4 + k4i + 1u];
                a3 = fma(tf_wo_bf(xa.x), w0, fma(tf_wo_bf(xa.y), w1, fma(tf_wo_bf(xa.z), w2, fma(tf_wo_bf(xa.w), w3,
                     fma(tf_wo_bf(xb.x), w4, fma(tf_wo_bf(xb.y), w5, fma(tf_wo_bf(xb.z), w6, fma(tf_wo_bf(xb.w), w7, a3))))))));
            }
        }
    }
    threadgroup float part[4][4];
    const float s0 = simd_sum(a0);
    const float s1 = n_rows > 1u ? simd_sum(a1) : 0.0f;
    const float s2 = n_rows > 2u ? simd_sum(a2) : 0.0f;
    const float s3 = n_rows > 3u ? simd_sum(a3) : 0.0f;
    if (lane == 0u) { part[sg][0] = s0; part[sg][1] = s1; part[sg][2] = s2; part[sg][3] = s3; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < n_rows) {
        const float total = (part[0][lid] + part[1][lid]) + (part[2][lid] + part[3][lid]);
        const ulong stride = layout.x > 0u ? ulong(layout.x) : ulong(p.n);
        out[ulong(row0 + lid) * stride + ulong(layout.y) + col] = tf_wo_round(total);
    }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
inline uint2 tf_wo_swizzle_tg(uint2 tg, uint2 tgs, uint gm_max) {
    const uint lin = tg.y * tgs.x + tg.x;
    const uint band_tiles = gm_max * tgs.x;
    const uint band = lin / band_tiles;
    const uint m_start = band * gm_max;
    const uint gm = min(gm_max, tgs.y - m_start);
    const uint rem = lin - band * band_tiles;
    const uint tn = rem / gm;
    const uint tm = m_start + (rem - tn * gm);
    return uint2(tn, tm);
}

// Metal 4 NAX hardware uint4b_format MLX4 group-64 GEMM for prefill (zero weight repack, zero dequant).
template <int BM, int BN>
inline void tf_wo_mlx4_g64_nax_impl(
    device const ushort* x,
    device const uchar* w,
    device const uchar* s,
    device const uchar* b,
    device ushort* out,
    constant TfWeightOnly& p,
    constant uint2& layout,
    uint lid,
    uint2 tg_in,
    uint2 tgs,
    threadgroup float* xsum
) {
    const uint2 tg = tf_wo_swizzle_tg(tg_in, tgs, 8u);
    const uint m0 = tg.y * uint(BM);
    const uint n0 = tg.x * uint(BN);
    if (m0 >= uint(p.rows) || n0 >= uint(p.n)) return;

    const uint n_groups = uint(p.k) >> 6;
    const uint k4 = uint(p.k) >> 2;
    const device ushort4* x4 = (const device ushort4*)x;

    using namespace mpp::tensor_ops;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device bfloat*>((const device bfloat*)x), dextents<int32_t, 2>(p.k, p.rows));
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tB(
        const_cast<device uchar*>(w), dextents<int32_t, 2>(p.k, p.n));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, 64, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = tA.slice(0, int(m0));
    auto sB0 = tB.slice(0, int(n0));
    auto P = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    for (uint g = 0u; g < n_groups; ++g) {
        threadgroup float* xsum_cur = xsum + (g & 1u) * uint(BM);
        if constexpr (BM == 32) {
            const uint sr = lid >> 2, sub = lid & 3u, gr = m0 + sr;
            float sp = 0.0f;
            if (gr < uint(p.rows)) {
                const device ushort4* xr = x4 + ulong(gr) * k4 + (g << 4) + (sub << 2);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const ushort4 xv = xr[j];
                    sp += (tf_wo_bf(xv.x) + tf_wo_bf(xv.y)) + (tf_wo_bf(xv.z) + tf_wo_bf(xv.w));
                }
            }
            sp += simd_shuffle_xor(sp, 1);
            sp += simd_shuffle_xor(sp, 2);
            if (sub == 0u) xsum_cur[sr] = sp;
        } else {
            const uint sr = lid >> 1, sub = lid & 1u, gr = m0 + sr;
            float sp = 0.0f;
            if (gr < uint(p.rows)) {
                const device ushort4* xr = x4 + ulong(gr) * k4 + (g << 4) + (sub << 3);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const ushort4 xv = xr[j];
                    sp += (tf_wo_bf(xv.x) + tf_wo_bf(xv.y)) + (tf_wo_bf(xv.z) + tf_wo_bf(xv.w));
                }
            }
            sp += simd_shuffle_xor(sp, 1);
            if (sub == 0u) xsum_cur[sr] = sp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA = tA.slice(int(g << 6), int(m0));
        auto sB = tB.slice(int(g << 6), int(n0));
        op.run(sA, sB, P);

        #pragma clang loop unroll(full)
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                const auto idx = acc.get_multidimensional_index(i);
                const uint c = n0 + uint(idx[0]);
                const uint lr = uint(idx[1]);
                if (c < uint(p.n) && (m0 + lr) < uint(p.rows)) {
                    const ulong gidx = ulong(c) * n_groups + g;
                    const float sc = tf_wo_meta_fast(s, gidx, p.scale_kind);
                    const float bi = tf_wo_meta_fast(b, gidx, p.scale_kind);
                    acc[i] = fma(P[i], sc, fma(xsum_cur[lr], bi, acc[i]));
                }
            }
        }
    }

    const ulong stride = layout.x > 0u ? ulong(layout.x) : ulong(p.n);
    const ulong col_off = ulong(layout.y);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto idx = acc.get_multidimensional_index(i);
            const uint r = m0 + uint(idx[1]);
            const uint c = n0 + uint(idx[0]);
            if (r < uint(p.rows) && c < uint(p.n)) {
                out[ulong(r) * stride + col_off + c] = tf_wo_round(acc[i]);
            }
        }
    }
}

[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_weight_only_mlx4_g64_nax32(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant uint2& layout [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 tg_in [[threadgroup_position_in_grid]], uint2 tgs [[threadgroups_per_grid]]) {
    threadgroup float xsum[64];
    tf_wo_mlx4_g64_nax_impl<32, 64>(x, w, s, b, out, p, layout, lid, tg_in, tgs, xsum);
}

[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_weight_only_mlx4_g64_nax64(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uchar* s [[buffer(2)]], device const uchar* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    constant uint2& layout [[buffer(6)]], uint lid [[thread_index_in_threadgroup]],
    uint2 tg_in [[threadgroup_position_in_grid]], uint2 tgs [[threadgroups_per_grid]]) {
    threadgroup float xsum[128];
    tf_wo_mlx4_g64_nax_impl<64, 64>(x, w, s, b, out, p, layout, lid, tg_in, tgs, xsum);
}
#endif
#ifdef TF_KERNEL_CONTRACT
TF_WO_METAL(tf_weight_only_projection_bad_nan, 1)
TF_WO_METAL(tf_weight_only_projection_bad_repeat, 2)
TF_WO_METAL(tf_weight_only_projection_bad_tail, 3)
TF_WO_METAL(tf_weight_only_projection_bad_sums, 4)
#endif
