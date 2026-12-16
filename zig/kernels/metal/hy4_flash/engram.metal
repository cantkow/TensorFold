// Hy4-flash's file-backed rows enter this pass as BF16. Only the trained Engram branch simulates FP8.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

constant constexpr uint heads = 16, head_width = 96, streams = 4, threads = 128;
constant constexpr float rms_epsilon = 0x1.0p-23f;

inline float bf(float x) { return float(bfloat(x)); }

// E4M3FN rounds ties to even, includes subnormals and saturates at 448.
inline float hy4_e4m3(float x) {
    const float a = fabs(x);
    if (a == 0.0f) return x;
    const float step = exp2(max(floor(log2(a)), -6.0f) - 3.0f);
    return copysign(min(448.0f, rint(a / step) * step), x);
}

kernel void tf_hy4_engram_lookup(
    const device bfloat *raw [[buffer(0)]],
    const device bfloat *gamma [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    constant uint &fp8 [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint head = group.x;
    const ulong start = (ulong(group.y) * heads + head) * head_width;
    float x[3], maximum = 0.0f;
    for (uint i = 0; i < 3; ++i) {
        x[i] = float(raw[start + lane + i * 32]);
        maximum = max(maximum, fabs(x[i]));
    }
    if (fp8 != 0) {
        const float scale = bf(precise::divide(max(simd_max(maximum), bf(1e-12f)), 448.0f));
        for (uint i = 0; i < 3; ++i) {
            const float code = hy4_e4m3(clamp(bf(precise::divide(x[i], scale)), -448.0f, 448.0f));
            const float quantized = bf(code * scale);
            x[i] = bf(x[i] + bf(quantized - x[i]));
        }
    }
    const float sum = simd_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
    const float inv = precise::rsqrt(sum / float(head_width) + rms_epsilon);
    for (uint i = 0; i < 3; ++i) {
        const uint col = lane + 32 * i;
        out[start + col] = bfloat((x[i] * inv) * float(gamma[head * head_width + col]));
    }
}

struct Hy4EngramArgs { uint rows, hidden; };

kernel void tf_hy4_engram_apply(
    const device bfloat *state [[buffer(0)]],
    const device bfloat *keys [[buffer(1)]],
    const device bfloat *key_bias [[buffer(2)]],
    const device bfloat *key_gain [[buffer(3)]],
    const device bfloat *query_gain [[buffer(4)]],
    const device bfloat *delta_gain [[buffer(5)]],
    const device bfloat *value [[buffer(6)]],
    const device bfloat *value_bias [[buffer(7)]],
    const device bfloat *value_gain [[buffer(8)]],
    const device uint *media_mask [[buffer(9)]],
    device bfloat *out [[buffer(10)]],
    constant Hy4EngramArgs &a [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint stream = group.x, row = group.y, h = a.hidden;
    const ulong base = (ulong(row) * streams + stream) * h;
    if (media_mask[row] != 0) {
        for (uint j = t; j < h; j += threads) out[base + j] = state[base + j];
        return;
    }
    const ulong kbase = (ulong(stream) * a.rows + row) * h, vbase = ulong(row) * h;
    const uint gain = stream * h;
    const uint h4 = h >> 2u;
    const device bfloat4 *kb4 = reinterpret_cast<const device bfloat4 *>(keys + kbase);
    const device bfloat4 *kbi4 = reinterpret_cast<const device bfloat4 *>(key_bias + gain);
    const device bfloat4 *st4 = reinterpret_cast<const device bfloat4 *>(state + base);
    const device bfloat4 *vb4 = reinterpret_cast<const device bfloat4 *>(value + vbase);
    const device bfloat4 *vbi4 = reinterpret_cast<const device bfloat4 *>(value_bias);
    float sq_key = 0.0f, sq_query = 0.0f, sq_value = 0.0f;
    for (uint j = t; j < h4; j += threads) {
        const bfloat4 kv = kb4[j], kbi = kbi4[j], qv = st4[j], vv = vb4[j], vbi = vbi4[j];
        const float4 k = float4(bf(float(kv.x) + float(kbi.x)), bf(float(kv.y) + float(kbi.y)), bf(float(kv.z) + float(kbi.z)), bf(float(kv.w) + float(kbi.w)));
        const float4 q = float4(qv);
        const float4 v = float4(bf(float(vv.x) + float(vbi.x)), bf(float(vv.y) + float(vbi.y)), bf(float(vv.z) + float(vbi.z)), bf(float(vv.w) + float(vbi.w)));
        sq_key = fma(k.x, k.x, fma(k.y, k.y, fma(k.z, k.z, fma(k.w, k.w, sq_key))));
        sq_query = fma(q.x, q.x, fma(q.y, q.y, fma(q.z, q.z, fma(q.w, q.w, sq_query))));
        sq_value = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq_value))));
    }
    const float key_sum = simd_sum(sq_key), query_sum = simd_sum(sq_query), value_sum = simd_sum(sq_value);
    threadgroup float partial[3][4];
    if (lane == 0) { partial[0][sg] = key_sum; partial[1][sg] = query_sum; partial[2][sg] = value_sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float norm[3];
    for (uint i = 0; i < 3; ++i) {
        const float sum = (partial[i][0] + partial[i][2]) + (partial[i][1] + partial[i][3]);
        norm[i] = precise::rsqrt(sum / float(h) + rms_epsilon);
    }
    const device bfloat4 *kg4 = reinterpret_cast<const device bfloat4 *>(key_gain + gain);
    const device bfloat4 *qg4 = reinterpret_cast<const device bfloat4 *>(query_gain + gain);
    float dot = 0.0f;
    for (uint j = t; j < h4; j += threads) {
        const bfloat4 kv = kb4[j], kbi = kbi4[j], qv = st4[j], kg = kg4[j], qg = qg4[j];
        dot += bf(bf((bf(float(kv.x) + float(kbi.x)) * norm[0]) * float(kg.x)) * bf((float(qv.x) * norm[1]) * float(qg.x)));
        dot += bf(bf((bf(float(kv.y) + float(kbi.y)) * norm[0]) * float(kg.y)) * bf((float(qv.y) * norm[1]) * float(qg.y)));
        dot += bf(bf((bf(float(kv.z) + float(kbi.z)) * norm[0]) * float(kg.z)) * bf((float(qv.z) * norm[1]) * float(qg.z)));
        dot += bf(bf((bf(float(kv.w) + float(kbi.w)) * norm[0]) * float(kg.w)) * bf((float(qv.w) * norm[1]) * float(qg.w)));
    }
    const float sum = simd_sum(dot);
    threadgroup float parts[4], gate;
    if (lane == 0) parts[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        const float scaled = bf(bf((parts[0] + parts[2]) + (parts[1] + parts[3])) * precise::rsqrt(float(h)));
        const float x = scaled == 0.0f ? 0.0f : copysign(bf(precise::sqrt(max(fabs(scaled), bf(1e-6f)))), scaled);
        gate = bf(precise::divide(1.0f, 1.0f + precise::exp(-x)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device bfloat4 *vg4 = reinterpret_cast<const device bfloat4 *>(value_gain);
    const device bfloat4 *dg4 = reinterpret_cast<const device bfloat4 *>(delta_gain + gain);
    device bfloat4 *out4 = reinterpret_cast<device bfloat4 *>(out + base);
    for (uint j = t; j < h4; j += threads) {
        const bfloat4 vv = vb4[j], vbi = vbi4[j], vg = vg4[j], dg = dg4[j], qv = st4[j];
        const float s0 = bf(bf(bf(float(vv.x) + float(vbi.x)) * norm[2]) * float(vg.x));
        const float s1 = bf(bf(bf(float(vv.y) + float(vbi.y)) * norm[2]) * float(vg.y));
        const float s2 = bf(bf(bf(float(vv.z) + float(vbi.z)) * norm[2]) * float(vg.z));
        const float s3 = bf(bf(bf(float(vv.w) + float(vbi.w)) * norm[2]) * float(vg.w));
        const float d0 = bf(bf(gate * s0) + bf(float(dg.x) * s0));
        const float d1 = bf(bf(gate * s1) + bf(float(dg.y) * s1));
        const float d2 = bf(bf(gate * s2) + bf(float(dg.z) * s2));
        const float d3 = bf(bf(gate * s3) + bf(float(dg.w) * s3));
        out4[j] = bfloat4(bfloat(float(qv.x) + d0), bfloat(float(qv.y) + d1), bfloat(float(qv.z) + d2), bfloat(float(qv.w) + d3));
    }
}

// Engram tables resident in GPU memory: each cell's affine code times its group's scale
inline ushort hy4_engram_round(float v) {
    const uint u = as_type<uint>(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16) | 0x40u);
    return ushort((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

kernel void tf_hy4_engram_gather(
    const device uint *words [[buffer(0)]],
    const device ushort *scales [[buffer(1)]],
    const device ushort *biases [[buffer(2)]],
    const device uint *rows [[buffer(3)]],
    device ushort *out [[buffer(4)]],
    constant uint2 &a [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= a.y) return;
    const uint cell = gid / head_width, i = gid % head_width, bits = a.x;
    const ulong row = rows[cell];
    const uint bit = i * bits;
    const uint word = words[row * (head_width * bits / 32) + bit / 32];
    const float code = float((word >> (bit % 32)) & ((1u << bits) - 1u));
    const ulong g = row * (head_width / 32) + i / 32;
    const float s = as_type<float>(uint(scales[g]) << 16), b = as_type<float>(uint(biases[g]) << 16);
    const float prod = code * s;
    out[gid] = hy4_engram_round(prod + b);
}

struct Hy4EngramExl3Args {
    uint words_per_row;
    uint k_bits;
    uint table_rows_cap;
    uint pad0;
};

// Fused GPU EXL3 n-gram gather + mul1 decode + head_bias + per-head RMSNorm (matches CPU gather + tf_hy4_engram_lookup bit-for-bit).
kernel void tf_hy4_engram_lookup_exl3(
    const device ushort *trellis [[buffer(0)]],
    const device half *head_bias [[buffer(1)]],
    const device uint *table_rows [[buffer(2)]],
    const device bfloat *gamma [[buffer(3)]],
    device bfloat *out [[buffer(4)]],
    constant Hy4EngramExl3Args &a [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint head = group.x;
    const uint token = group.y;
    const uint row_idx = table_rows[ulong(token) * heads + head];
    const uint safe_row = (row_idx < a.table_rows_cap) ? row_idx : 0u;
    const device ushort *ring = trellis + ulong(safe_row) * ulong(a.words_per_row);
    const float scale = float(as_type<half>(ring[0]));
    const float k_inv = float(as_type<half>(ushort(0x1EEEu)));
    const float k_bias = float(as_type<half>(ushort(0xC931u)));
    const uint K = a.k_bits;
    const uint stream_words = a.words_per_row - 1u;
    const uint jcount = (15u + K) / K;
    const uint mask = (1u << K) - 1u;
    const device ushort *stream = ring + 1;
    const device uchar *syms8 = reinterpret_cast<const device uchar *>(ring + 1);

    float x[3];
    for (uint k = 0u; k < 3u; ++k) {
        const uint col = lane + 32u * k;
        uint state = 0u;
        if (K == 8u) {
            const uint prev = uint(syms8[(col == 0u) ? (head_width - 1u) : (col - 1u)]);
            state = (prev << 8u) | uint(syms8[col]);
        } else {
            for (uint j = 0u; j < jcount; ++j) {
                const uint pos = (col + head_width - j) % head_width;
                const uint bit = pos * K;
                const uint wi = bit >> 4u;
                const uint w0 = uint(stream[wi]);
                const uint w1 = uint(stream[(wi + 1u) % stream_words]);
                const uint win = w0 | (w1 << 16u);
                const uint sym = (win >> (bit & 15u)) & mask;
                state |= sym << (j * K);
            }
            state &= 0xFFFFu;
        }
        const uint prod = state * 0x83DCD12Du;
        const uint bsum = (prod & 255u) + ((prod >> 8u) & 255u) + ((prod >> 16u) & 255u) + ((prod >> 24u) & 255u);
        const float h = float(1024u + bsum);
        const float decoded = float(half(h * k_inv + k_bias));
        const float bias = float(head_bias[head * head_width + col]);
        const half hv = half(fma(decoded, scale, bias));
        x[k] = float(as_type<bfloat>(hy4_engram_round(float(hv))));
    }
    const float sum = simd_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
    const float inv = precise::rsqrt(sum / float(head_width) + rms_epsilon);
    const ulong start = (ulong(token) * heads + head) * head_width;
    for (uint k = 0u; k < 3u; ++k) {
        const uint col = lane + 32u * k;
        out[start + col] = bfloat((x[k] * inv) * float(gamma[head * head_width + col]));
    }
}
