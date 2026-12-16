// Auxiliary Metal kernels for Hy4-flash EXL3 checkpoints: trellis token embeddings and padded-row slicing.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

struct Hy4Exl3EmbedArgs {
    uint rows;
    uint hidden;
    uint groups;
    uint k_bits;
    uint words_per_group;
    uint vocab_size;
};

// Decodes 256-wide Hadamard-rotated mul1 trellis token embeddings (model.embed_tokens.trellis + signs).
[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_hy4_embed_exl3(
    const device uint *ids [[buffer(0)]],
    const device ushort *trellis [[buffer(1)]],
    const device half *signs [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant Hy4Exl3EmbedArgs &a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint i [[thread_index_in_threadgroup]]) {
    const uint g = tg.x;
    const uint row = tg.y;
    if (g >= a.groups || row >= a.rows) return;
    const uint tok = ids[row];
    const uint safe_tok = (tok < a.vocab_size) ? tok : 0u;
    const ulong row_words = ulong(a.groups) * ulong(a.words_per_group);
    const device ushort *ring = trellis + ulong(safe_tok) * row_words + ulong(g) * ulong(a.words_per_group);
    const float scale = float(as_type<half>(ring[0]));
    const device ushort *stream = ring + 1;
    const uint stream_words = a.words_per_group - 1u;
    const uint K = a.k_bits;
    const uint jcount = (15u + K) / K;
    const uint mask = (1u << K) - 1u;

    uint state = 0u;
    for (uint j = 0u; j < jcount; ++j) {
        const uint pos = (i + 256u - j) & 255u;
        const uint bit = pos * K;
        const uint wi = bit >> 4u;
        const uint w0 = uint(stream[wi]);
        const uint w1 = uint(stream[(wi + 1u) % stream_words]);
        const uint win = w0 | (w1 << 16u);
        const uint sym = (win >> (bit & 15u)) & mask;
        state |= sym << (j * K);
    }
    state &= 0xFFFFu;

    const uint prod = state * 0x83DCD12Du;
    const uint bsum = (prod & 255u) + ((prod >> 8u) & 255u) + ((prod >> 16u) & 255u) + ((prod >> 24u) & 255u);
    const float h = float(1024u + bsum);
    const float k_inv = float(as_type<half>(ushort(0x1EEEu)));
    const float k_bias = float(as_type<half>(ushort(0xC931u)));
    const float cb = float(half(h * k_inv + k_bias));

    threadgroup float buf[256];
    buf[i] = cb * scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 1u; step < 256u; step <<= 1u) {
        const float va = buf[i];
        const float vb = buf[i ^ step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf[i] = ((i & step) == 0u) ? (va + vb) : (vb - va);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint col = g * 256u + i;
    if (col < a.hidden) {
        const float val = (buf[i] * 0.0625f) * float(signs[col]);
        out[ulong(row) * a.hidden + col] = bfloat(val);
    }
}

struct Hy4SliceRowsArgs {
    uint rows;
    uint src_stride;
    uint dst_stride;
    uint pad0;
};

// Copies [rows, dst_stride] BF16 from a wider [rows, src_stride] buffer (e.g. 640-padded kv_a to 576).
kernel void tf_hy4_slice_rows(
    const device ushort *src [[buffer(0)]],
    device ushort *dst [[buffer(1)]],
    constant Hy4SliceRowsArgs &a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= a.dst_stride || gid.y >= a.rows) return;
    dst[ulong(gid.y) * a.dst_stride + gid.x] = src[ulong(gid.y) * a.src_stride + gid.x];
}
