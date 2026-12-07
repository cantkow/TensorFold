// The build prefixes the shared weight-only header under these Metal scalar and pointer definitions.
#include <metal_stdlib>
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
#ifdef TF_KERNEL_CONTRACT
TF_WO_METAL(tf_weight_only_projection_bad_nan, 1)
TF_WO_METAL(tf_weight_only_projection_bad_repeat, 2)
TF_WO_METAL(tf_weight_only_projection_bad_tail, 3)
TF_WO_METAL(tf_weight_only_projection_bad_sums, 4)
#endif
