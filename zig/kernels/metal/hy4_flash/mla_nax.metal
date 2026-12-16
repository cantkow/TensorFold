// Hy4-flash's absorbed-MLA BF16 products on the tensor units (nax.h's 16x32x16 op)
#include "../nax.h"
using namespace tfp;

struct Hy4MlaProjectArgs { uint rows; uint heads; };

inline float hy4n_value(bfloat w) { return float(w); }
inline bfloat hy4n_round(float value) {
    const uint bits = as_type<uint>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return as_type<bfloat>(ushort((bits >> 16) | 0x0040u));
    return as_type<bfloat>(ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16));
}

// absorbed[r][h][0, 512) = q[r][h][0, 192) W_UK[h], W_UK[h] row-major [192][512]; rows 576 apart a head.
[[kernel]] void tf_hy4_absorb_nax(const device bfloat* query [[buffer(0)]], const device bfloat* wk [[buffer(1)]],
                                  device bfloat* absorbed [[buffer(2)]], constant Hy4MlaProjectArgs& args [[buffer(3)]],
                                  uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const short2 home = frag_home(ushort(lane));
    const int heads = int(args.heads), h = int(group.y), r0 = int(group.z) * 16, n0 = int(group.x) * 128 + int(sg) * 32;
    const int live = int(args.rows) - r0;
    const device bfloat* a_rows = query + long(r0) * heads * 256 + h * 256;
    const device bfloat* b = wk + long(h) * 192 * 512;
    frag<float> lo = 0.0f, hi = 0.0f;
    for (int k = 0; k < 192; k += 16) {
        frag<bfloat> a, b0, b1;
        frag_get_in(a, a_rows, heads * 256, 0, k, home, live, 192);
        frag_get(b0, b, 512, k, n0, home);
        frag_get(b1, b, 512, k, n0 + 16, home);
        mma_16x32<false, false>(lo, hi, a, b0, b1);
    }
    device bfloat* c = absorbed + long(r0) * heads * 576 + h * 576;
    TF_UNROLL
    for (short e = 0; e < 8; e++) {
        const int rr = home.y + (e >> 2) * 8, cc = home.x + TF_COL(e);
        if (rr < live) {
            c[long(rr) * heads * 576 + n0 + cc] = hy4n_round(lo[e]);
            c[long(rr) * heads * 576 + n0 + 16 + cc] = hy4n_round(hi[e]);
        }
    }
}

// values[r][h][0, 256) = gate(latent[r][h][0, 512) W_UV[h]^T), W_UV[h] stored [256][512];
[[kernel]] void tf_hy4_expand_gated_nax(const device bfloat* latent [[buffer(0)]], const device bfloat* wv [[buffer(1)]],
                                        device bfloat* values [[buffer(2)]], constant Hy4MlaProjectArgs& args [[buffer(3)]],
                                        const device bfloat* logits [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
                                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const short2 home = frag_home(ushort(lane));
    const int heads = int(args.heads), h = int(group.y), r0 = int(group.z) * 16, n0 = int(group.x) * 128 + int(sg) * 32;
    const int live = int(args.rows) - r0;
    const device bfloat* a_rows = latent + long(r0) * heads * 512 + h * 512;
    const device bfloat* bt = wv + long(h) * 256 * 512;
    frag<float> lo = 0.0f, hi = 0.0f;
    for (int k = 0; k < 512; k += 16) {
        frag<bfloat> a, b0, b1;
        frag_get_in(a, a_rows, heads * 512, 0, k, home, live, 512);
        frag_get_t(b0, bt, 512, n0, k, home);
        frag_get_t(b1, bt, 512, n0 + 16, k, home);
        mma_16x32<false, true>(lo, hi, a, b0, b1);
    }
    TF_UNROLL
    for (short e = 0; e < 8; e++) {
        const int rr = home.y + (e >> 2) * 8, cc = home.x + TF_COL(e);
        if (rr < live) {
            for (int side = 0; side < 2; ++side) {
                const long at = long(r0 + rr) * heads * 256 + h * 256 + n0 + 16 * side + cc;
                const bfloat v = hy4n_round(side ? hi[e] : lo[e]);
                const float gate = 1.0f / (1.0f + precise::exp(-float(logits[at])));
                values[at] = hy4n_round(float(v) * float(hy4n_round(gate)));
            }
        }
    }
}

inline void frag_get_t_i8(thread frag<bfloat>& f, const device char* p, int ld, int r, int c, short2 home) {
#ifndef TF_SIMD_FRAGS
    const device char* q = p + (r + home.y) * ld + (c + home.x);
    const char4 v0 = *(const device char4*)q;
    const char4 v1 = *(const device char4*)(q + 8 * ld);
    f = frag<bfloat>(bfloat(v0[0]), bfloat(v0[1]), bfloat(v0[2]), bfloat(v0[3]),
                     bfloat(v1[0]), bfloat(v1[1]), bfloat(v1[2]), bfloat(v1[3]));
#else
    frag_get_t(f, p, ld, r, c, home);
#endif
}

// Per-channel Q8 absorbed-MLA K projection: W_UK_q8[h] stored transposed [heads][512][192] int8 + [heads][512] float scales.
// Dispatched with grid (8, heads, ceil(rows/16)), threads 64 (2 warps = BN=64, 256-512 TGs on decode).
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_hy4_absorb_nax_q8(
    const device bfloat* query [[buffer(0)]], const device char* wk_q8 [[buffer(1)]],
    device bfloat* absorbed [[buffer(2)]], constant Hy4MlaProjectArgs& args [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const short2 home = frag_home(ushort(lane));
    const int heads = int(args.heads), h = int(group.y), r0 = int(group.z) * 16;
    const int n0 = int(group.x) * 64 + int(sg) * 32;
    const int live = int(args.rows) - r0;
    const device bfloat* a_rows = query + long(r0) * heads * 256 + h * 256;
    const device char* bt = wk_q8 + long(h) * 512 * 192;
    const device float* scales = reinterpret_cast<const device float*>(wk_q8 + long(heads) * 512 * 192) + long(h) * 512;
    frag<float> lo = 0.0f, hi = 0.0f;
    for (int k = 0; k < 192; k += 16) {
        frag<bfloat> a, b0, b1;
        frag_get_in(a, a_rows, heads * 256, 0, k, home, live, 192);
        frag_get_t_i8(b0, bt, 192, n0, k, home);
        frag_get_t_i8(b1, bt, 192, n0 + 16, k, home);
        mma_16x32<false, true>(lo, hi, a, b0, b1);
    }
    device bfloat* c = absorbed + long(r0) * heads * 576 + h * 576;
    TF_UNROLL
    for (short e = 0; e < 8; e++) {
        const int rr = home.y + (e >> 2) * 8, cc = home.x + TF_COL(e);
        if (rr < live) {
            c[long(rr) * heads * 576 + n0 + cc] = hy4n_round(lo[e] * scales[n0 + cc]);
            c[long(rr) * heads * 576 + n0 + 16 + cc] = hy4n_round(hi[e] * scales[n0 + 16 + cc]);
        }
    }
}

// Per-channel Q8 absorbed-MLA V projection + sigmoid gate: W_UV_q8[h] stored [heads][256][512] int8 + [heads][256] float scales.
// Dispatched with grid (8, heads, ceil(rows/16)), threads 64 (BN=32, SK=2, 256-512 TGs on decode, row-invariant across 1..512).
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_hy4_expand_gated_nax_q8(
    const device bfloat* latent [[buffer(0)]], const device char* wv_q8 [[buffer(1)]],
    device bfloat* values [[buffer(2)]], constant Hy4MlaProjectArgs& args [[buffer(3)]],
    const device bfloat* logits [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const short2 home = frag_home(ushort(lane));
    const int heads = int(args.heads), h = int(group.y), r0 = int(group.z) * 16;
    const int n0 = int(group.x) * 32;
    const int live = int(args.rows) - r0;
    const device bfloat* a_rows = latent + long(r0) * heads * 512 + h * 512;
    const device char* bt = wv_q8 + long(h) * 256 * 512;
    const device float* scales = reinterpret_cast<const device float*>(wv_q8 + long(heads) * 256 * 512) + long(h) * 256;
    frag<float> lo = 0.0f, hi = 0.0f;
    const int k_lo = int(sg) * 256, k_hi = k_lo + 256;
    for (int k = k_lo; k < k_hi; k += 16) {
        frag<bfloat> a, b0, b1;
        frag_get_in(a, a_rows, heads * 512, 0, k, home, live, 512);
        frag_get_t_i8(b0, bt, 512, n0, k, home);
        frag_get_t_i8(b1, bt, 512, n0 + 16, k, home);
        mma_16x32<false, true>(lo, hi, a, b0, b1);
    }
    threadgroup float part[16][32];
    if (sg == 1) {
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
            const int rr = home.y + (e >> 2) * 8, cc = home.x + TF_COL(e);
            part[rr][cc] = lo[e];
            part[rr][16 + cc] = hi[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    TF_UNROLL
    for (short e = 0; e < 8; e++) {
        const int rr = home.y + (e >> 2) * 8, cc = home.x + TF_COL(e);
        if (rr < live) {
            for (int side = 0; side < 2; ++side) {
                const int col = n0 + 16 * side + cc;
                const long at = long(r0 + rr) * heads * 256 + h * 256 + col;
                const float sum = (side ? hi[e] : lo[e]) + part[rr][16 * side + cc];
                const bfloat v = hy4n_round(sum * scales[col]);
                const float gate = 1.0f / (1.0f + precise::exp(-float(logits[at])));
                values[at] = hy4n_round(float(v) * float(hy4n_round(gate)));
            }
        }
    }
}

// Absorbed MLA attention on the tensor units, flash style
constant constexpr int hy4_tk = 32, hy4_kw = 576, hy4_lw = 512;
struct Hy4FlashShape { uint rows, heads; float scale; uint pad; };

// SPLIT (decode passes, one row block): threadgroup z of `a.pad` takes the z-th run of the tiles and stores its
template <bool SPLIT>
inline void hy4_attend_nax(const device bfloat* query, const device bfloat* cache, const device uint2* ranges,
                           const device uint* tiles, const device float* sinks, device bfloat* out,
                           constant Hy4FlashShape& a, uint3 group, uint sg, uint lane, device float* o_part,
                           device float* ml_part, threadgroup float (&part)[4][16][hy4_tk]) {
    const short2 home = frag_home(ushort(lane));
    const int heads = int(a.heads), h = int(group.x), r0 = int(group.y) * 16;
    const int live = min(16, int(a.rows) - r0);
    uint lo[2] = {0u, 0u}, hi[2] = {0u, 0u};
    for (int i = 0; i < 2; ++i) {
        const int rr = home.y + 8 * i;
        if (rr < live) { const uint2 g = ranges[r0 + rr]; lo[i] = g.x; hi[i] = g.y; }
    }
    uint blo = 0xffffffffu, bhi = 0u;
    for (int r = 0; r < live; ++r) { const uint2 g = ranges[r0 + r]; blo = min(blo, g.x); bhi = max(bhi, g.y); }
    const device bfloat* q = query + (long(r0) * heads + h) * hy4_kw;
    const int ldq = heads * hy4_kw;
    frag<float> o[4][2];
    TF_UNROLL
    for (int j = 0; j < 4; ++j) { o[j][0] = 0.0f; o[j][1] = 0.0f; }
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    int t0 = int(blo / hy4_tk), t1 = int((bhi + hy4_tk - 1) / hy4_tk);
    if (SPLIT) {
        const int per = (t1 - t0 + int(a.pad) - 1) / int(a.pad);
        t0 = min(t1, t0 + int(group.z) * per);
        t1 = min(t1, t0 + per);
    }
    for (int t = t0; t < t1; ++t) {
        const device bfloat* k = cache + long(tiles[t]) * hy4_kw;
        frag<float> slo = 0.0f, shi = 0.0f;
        for (int d = int(sg) * 144; d < int(sg) * 144 + 144; d += 16) {
            frag<bfloat> qa, k0, k1;
            frag_get_in(qa, q, ldq, 0, d, home, live, hy4_kw);
            frag_get_t(k0, k, hy4_kw, 0, d, home);
            frag_get_t(k1, k, hy4_kw, 16, d, home);
            mma_16x32<false, true>(slo, shi, qa, k0, k1);
        }
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
            const int rr = home.y + (e >> 2) * 8, cc = home.x + TF_COL(e);
            part[sg][rr][cc] = slo[e];
            part[sg][rr][16 + cc] = shi[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float p[2][8];
        float tmax[2] = {-INFINITY, -INFINITY};
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
            const int i = e >> 2, rr = home.y + i * 8, cc = home.x + TF_COL(e);
            for (int side = 0; side < 2; ++side) {
                const int col = side * 16 + cc;
                float s = part[0][rr][col];
                s += part[1][rr][col];
                s += part[2][rr][col];
                s += part[3][rr][col];
                const uint key = uint(t * hy4_tk + col);
                s = (key >= lo[i] && key < hi[i]) ? s * a.scale : -INFINITY;
                p[side][e] = s;
                tmax[i] = max(tmax[i], s);
            }
        }
        float alpha[2];
        for (int i = 0; i < 2; ++i) {
            tmax[i] = max(tmax[i], simd_shuffle_xor(tmax[i], ushort(1)));
            tmax[i] = max(tmax[i], simd_shuffle_xor(tmax[i], ushort(8)));
            const float next = max(m[i], tmax[i]);
            alpha[i] = next == -INFINITY ? 1.0f : precise::exp(m[i] - next);
            m[i] = next;
        }
        float sum[2] = {0.0f, 0.0f};
        frag<bfloat> plo, phi;
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
            const int i = e >> 2;
            for (int side = 0; side < 2; ++side) {
                const float v = m[i] == -INFINITY ? 0.0f : precise::exp(p[side][e] - m[i]);
                p[side][e] = v;
                sum[i] += v;
            }
            plo[e] = bfloat(p[0][e]);
            phi[e] = bfloat(p[1][e]);
        }
        for (int i = 0; i < 2; ++i) {
            sum[i] += simd_shuffle_xor(sum[i], ushort(1));
            sum[i] += simd_shuffle_xor(sum[i], ushort(8));
            l[i] = l[i] * alpha[i] + sum[i];
        }
        TF_UNROLL
        for (int j = 0; j < 4; ++j) {
            TF_UNROLL
            for (short e = 0; e < 8; e++) {
                o[j][0][e] *= alpha[e >> 2];
                o[j][1][e] *= alpha[e >> 2];
            }
            const int n = int(sg) * 128 + j * 32;
            frag<bfloat> v0, v1;
            frag_get(v0, k, hy4_kw, 0, n, home);
            frag_get(v1, k, hy4_kw, 0, n + 16, home);
            mma_16x32<false, false>(o[j][0], o[j][1], plo, v0, v1);
            frag_get(v0, k, hy4_kw, 16, n, home);
            frag_get(v1, k, hy4_kw, 16, n + 16, home);
            mma_16x32<false, false>(o[j][0], o[j][1], phi, v0, v1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (SPLIT) {
        const long z = long(group.z), rows = long(a.rows);
        for (int i = 0; i < 2; ++i) {
            const int rr = home.y + 8 * i;
            if (rr < live && sg == 0) {
                device float* ml = ml_part + ((z * rows + r0 + rr) * heads + h) * 2;
                ml[0] = m[i];
                ml[1] = l[i];
            }
        }
        TF_UNROLL
        for (int j = 0; j < 4; ++j) {
            TF_UNROLL
            for (short e = 0; e < 8; e++) {
                const int i = e >> 2, rr = home.y + i * 8, cc = home.x + TF_COL(e);
                if (rr < live) {
                    device float* row = o_part + ((z * rows + r0 + rr) * heads + h) * hy4_lw + int(sg) * 128 + j * 32 + cc;
                    row[0] = o[j][0][e];
                    row[16] = o[j][1][e];
                }
            }
        }
        return;
    }
    const float sink = sinks[h];
    float keep[2], denom[2];
    for (int i = 0; i < 2; ++i) {
        const float top = max(m[i], sink);
        keep[i] = m[i] == -INFINITY ? 0.0f : precise::exp(m[i] - top);
        denom[i] = l[i] * keep[i] + precise::exp(sink - top);
    }
    TF_UNROLL
    for (int j = 0; j < 4; ++j) {
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
            const int i = e >> 2, rr = home.y + i * 8, cc = home.x + TF_COL(e);
            if (rr < live) {
                device bfloat* row = out + (long(r0 + rr) * heads + h) * hy4_lw + int(sg) * 128 + j * 32 + cc;
                row[0] = bfloat(precise::divide(o[j][0][e] * keep[i], denom[i]));
                row[16] = bfloat(precise::divide(o[j][1][e] * keep[i], denom[i]));
            }
        }
    }
}

[[kernel]] void tf_hy4_attend_nax(const device bfloat* query [[buffer(0)]], const device bfloat* cache [[buffer(1)]],
                                  const device uint2* ranges [[buffer(2)]], const device uint* tiles [[buffer(3)]],
                                  const device float* sinks [[buffer(4)]], device bfloat* out [[buffer(5)]],
                                  constant Hy4FlashShape& a [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4][16][hy4_tk];
    hy4_attend_nax<false>(query, cache, ranges, tiles, sinks, out, a, group, sg, lane, nullptr, nullptr, part);
}

[[kernel]] void tf_hy4_attend_nax_split(const device bfloat* query [[buffer(0)]], const device bfloat* cache [[buffer(1)]],
                                        const device uint2* ranges [[buffer(2)]], const device uint* tiles [[buffer(3)]],
                                        const device float* sinks [[buffer(4)]], device bfloat* out [[buffer(5)]],
                                        constant Hy4FlashShape& a [[buffer(6)]], device float* o_part [[buffer(7)]],
                                        device float* ml_part [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4][16][hy4_tk];
    hy4_attend_nax<true>(query, cache, ranges, tiles, sinks, out, a, group, sg, lane, o_part, ml_part, part);
}

// The split runs of tf_hy4_attend_nax_split joined with the learned sink
[[kernel]] void tf_hy4_attend_combine(const device float* o_part [[buffer(0)]], const device float* ml_part [[buffer(1)]],
                                      const device float* sinks [[buffer(2)]], device bfloat* out [[buffer(3)]],
                                      constant Hy4FlashShape& a [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                                      uint t [[thread_index_in_threadgroup]]) {
    const int h = int(group.x), r = int(group.y), heads = int(a.heads), splits = min(int(a.pad), 16);
    const long rows = long(a.rows);
    const float sink = sinks[h];
    float top = sink;
    for (int z = 0; z < splits; ++z) top = max(top, ml_part[((z * rows + r) * heads + h) * 2]);
    float w[16];
    float denom = precise::exp(sink - top);
    for (int z = 0; z < 16; ++z) {
        w[z] = 0.0f;
        if (z >= splits) continue;
        const device float* ml = ml_part + ((z * rows + r) * heads + h) * 2;
        w[z] = ml[0] == -INFINITY ? 0.0f : precise::exp(ml[0] - top);
        denom += ml[1] * w[z];
    }
    for (int c = int(t) * 4; c < int(t) * 4 + 4; ++c) {
        float v = 0.0f;
        for (int z = 0; z < splits; ++z) v += o_part[((z * rows + r) * heads + h) * hy4_lw + c] * w[z];
        out[(long(r) * heads + h) * hy4_lw + c] = bfloat(precise::divide(v, denom));
    }
}

struct Hy4ListFlashShape { uint rows, heads, key_stride; float scale; };

inline void frag_get_slot_rows(thread frag<bfloat>& f, const device bfloat* cache, uint s0, uint s1, int col, short2 home) {
#ifndef TF_SIMD_FRAGS
    const device bfloat* p0 = cache + ulong(s0) * hy4_kw + col + home.x;
    const device bfloat* p1 = cache + ulong(s1) * hy4_kw + col + home.x;
    f = frag<bfloat>(*(const device bfloat4*)p0, *(const device bfloat4*)p1);
#else
    const device bfloat* p0 = cache + ulong(s0) * hy4_kw;
    const device bfloat* p1 = cache + ulong(s1) * hy4_kw;
    TF_UNROLL
    for (short e = 0; e < 8; e++) {
        f[e] = ((e >> 2) ? p1 : p0)[col + home.x + TF_COL(e)];
    }
#endif
}

inline void frag_get_slot_t(thread frag<bfloat>& f, const device bfloat* cache, const threadgroup uint* tile_slots, int slot_base, int col, short2 home) {
#ifndef TF_SIMD_FRAGS
    frag_get_slot_rows(f, cache, tile_slots[slot_base + home.y], tile_slots[slot_base + home.y + 8], col, home);
#else
    TF_UNROLL
    for (short e = 0; e < 8; e++) {
        const uint s = tile_slots[slot_base + home.x + TF_COL(e)];
        f[e] = cache[ulong(s) * hy4_kw + col + home.y + (e >> 2) * 8];
    }
#endif
}

// Metal 4 NAX gathered-slot flash attention for sparse recalled key lists (batches 16 heads per threadgroup on M-axis).
// Grid: (heads / 16, rows, 1), threads: (128, 1, 1). Requires heads % 16 == 0.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_hy4_attend_nax_lists(
    const device bfloat* query [[buffer(0)]], const device bfloat* cache [[buffer(1)]],
    const device uint* slots [[buffer(2)]], const device uint* counts [[buffer(3)]],
    const device float* sinks [[buffer(4)]], device bfloat* out [[buffer(5)]],
    constant Hy4ListFlashShape& a [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const short2 home = frag_home(ushort(lane));
    const int heads = int(a.heads), h0 = int(group.x) * 16, row = int(group.y);
    if (row >= int(a.rows) || h0 >= heads) return;
    const uint n_keys = counts[row];
    const device uint* row_slots = slots + ulong(row) * a.key_stride;
    const device bfloat* q = query + (ulong(row) * heads + h0) * hy4_kw;

    threadgroup float part[4][16][hy4_tk];
    threadgroup uint tile_slots[hy4_tk];
    frag<float> o[4][2];
    TF_UNROLL
    for (int j = 0; j < 4; ++j) { o[j][0] = 0.0f; o[j][1] = 0.0f; }
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};

    const uint n_tiles = (n_keys + hy4_tk - 1u) / hy4_tk;
    for (uint t = 0u; t < n_tiles; ++t) {
        if (sg == 0u) {
            const uint kidx = t * hy4_tk + lane;
            tile_slots[lane] = (kidx < n_keys) ? row_slots[kidx] : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        frag<float> slo = 0.0f, shi = 0.0f;
        for (int d = int(sg) * 144; d < int(sg) * 144 + 144; d += 16) {
            frag<bfloat> qa, k0, k1;
            frag_get(qa, q, hy4_kw, 0, d, home);
            frag_get_slot_t(k0, cache, tile_slots, 0, d, home);
            frag_get_slot_t(k1, cache, tile_slots, 16, d, home);
            mma_16x32<false, true>(slo, shi, qa, k0, k1);
        }
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
            const int rr = home.y + (e >> 2) * 8, cc = home.x + TF_COL(e);
            part[sg][rr][cc] = slo[e];
            part[sg][rr][16 + cc] = shi[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float p[2][8];
        float tmax[2] = {-INFINITY, -INFINITY};
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
            const int i = e >> 2, rr = home.y + i * 8, cc = home.x + TF_COL(e);
            for (int side = 0; side < 2; ++side) {
                const int col = side * 16 + cc;
                float s = part[0][rr][col];
                s += part[1][rr][col];
                s += part[2][rr][col];
                s += part[3][rr][col];
                const uint key = t * hy4_tk + uint(col);
                s = (key < n_keys) ? s * a.scale : -INFINITY;
                p[side][e] = s;
                tmax[i] = max(tmax[i], s);
            }
        }
        float alpha[2];
        for (int i = 0; i < 2; ++i) {
            tmax[i] = max(tmax[i], simd_shuffle_xor(tmax[i], ushort(1)));
            tmax[i] = max(tmax[i], simd_shuffle_xor(tmax[i], ushort(8)));
            const float next = max(m[i], tmax[i]);
            alpha[i] = next == -INFINITY ? 1.0f : precise::exp(m[i] - next);
            m[i] = next;
        }
        float sum[2] = {0.0f, 0.0f};
        frag<bfloat> plo, phi;
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
            const int i = e >> 2;
            for (int side = 0; side < 2; ++side) {
                const float v = m[i] == -INFINITY ? 0.0f : precise::exp(p[side][e] - m[i]);
                p[side][e] = v;
                sum[i] += v;
            }
            plo[e] = bfloat(p[0][e]);
            phi[e] = bfloat(p[1][e]);
        }
        for (int i = 0; i < 2; ++i) {
            sum[i] += simd_shuffle_xor(sum[i], ushort(1));
            sum[i] += simd_shuffle_xor(sum[i], ushort(8));
            l[i] = l[i] * alpha[i] + sum[i];
        }
        const uint vs0 = tile_slots[home.y], vs1 = tile_slots[home.y + 8];
        const uint vs2 = tile_slots[16 + home.y], vs3 = tile_slots[24 + home.y];
        TF_UNROLL
        for (int j = 0; j < 4; ++j) {
            TF_UNROLL
            for (short e = 0; e < 8; e++) {
                o[j][0][e] *= alpha[e >> 2];
                o[j][1][e] *= alpha[e >> 2];
            }
            const int n = int(sg) * 128 + j * 32;
            frag<bfloat> v0, v1;
            frag_get_slot_rows(v0, cache, vs0, vs1, n, home);
            frag_get_slot_rows(v1, cache, vs0, vs1, n + 16, home);
            mma_16x32<false, false>(o[j][0], o[j][1], plo, v0, v1);
            frag_get_slot_rows(v0, cache, vs2, vs3, n, home);
            frag_get_slot_rows(v1, cache, vs2, vs3, n + 16, home);
            mma_16x32<false, false>(o[j][0], o[j][1], phi, v0, v1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float keep[2], denom[2];
    for (int i = 0; i < 2; ++i) {
        const float sink = sinks[h0 + home.y + 8 * i];
        const float top = max(m[i], sink);
        keep[i] = m[i] == -INFINITY ? 0.0f : precise::exp(m[i] - top);
        denom[i] = l[i] * keep[i] + precise::exp(sink - top);
    }
    TF_UNROLL
    for (int j = 0; j < 4; ++j) {
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
            const int i = e >> 2, rr = home.y + i * 8, cc = home.x + TF_COL(e);
            device bfloat* dst = out + (ulong(row) * heads + h0 + rr) * hy4_lw + int(sg) * 128 + j * 32 + cc;
            dst[0] = bfloat(precise::divide(o[j][0][e] * keep[i], denom[i]));
            dst[16] = bfloat(precise::divide(o[j][1][e] * keep[i], denom[i]));
        }
    }
}

struct Hy4DecodeFlashShape { uint rows, heads, key_stride, splits; float scale; };

// Head-batched (16 heads/TG on M-axis) Split-K Metal 4 NAX decode flash attention.
// Reads each shared MLA KV slot once across 16 heads (16x less KV traffic) and splits sequence across `a.splits` TGs.
// Per-row tile bounds depend ONLY on that row's own range/count (bit-invariant across rows=1..16 for greedy parity).
// Grid: (heads / 16, rows, splits), threads: (128, 1, 1). Followed by tf_hy4_attend_combine.
template <bool USE_LISTS>
inline void hy4_attend_nax_decode_impl(
    const device bfloat* query, const device bfloat* cache,
    const device uint2* ranges, const device uint* tiles,
    const device uint* slots, const device uint* counts,
    device float* o_part, device float* ml_part,
    constant Hy4DecodeFlashShape& a, uint3 group, uint sg, uint lane,
    threadgroup float (&part)[4][16][hy4_tk], threadgroup uint (&tile_slots)[hy4_tk]) {
    const short2 home = frag_home(ushort(lane));
    const int heads = int(a.heads), h0 = int(group.x) * 16, row = int(group.y), z = int(group.z);
    if (row >= int(a.rows) || h0 >= heads) return;
    const uint splits = a.splits;

    uint lo = 0u, hi = 0u, n_keys = 0u;
    int t0 = 0, t1 = 0;
    const device uint* row_slots = nullptr;
    if constexpr (!USE_LISTS) {
        const uint2 rg = ranges[row];
        lo = rg.x;
        hi = rg.y;
        const int tb = int(lo / hy4_tk);
        const int te = (hi > lo) ? int((hi + hy4_tk - 1u) / hy4_tk) : tb;
        const int per = (te - tb + int(splits) - 1) / int(splits);
        t0 = min(te, tb + z * per);
        t1 = min(te, t0 + per);
    } else {
        n_keys = counts[row];
        row_slots = slots + ulong(row) * a.key_stride;
        const int te = int((n_keys + hy4_tk - 1u) / hy4_tk);
        const int per = (te + int(splits) - 1) / int(splits);
        t0 = min(te, z * per);
        t1 = min(te, t0 + per);
    }

    const long rows_l = long(a.rows);
    if (t0 >= t1) {
        if (sg == 0u) {
            for (int i = 0; i < 2; ++i) {
                const int hh = h0 + home.y + 8 * i;
                device float* ml = ml_part + ((long(z) * rows_l + row) * heads + hh) * 2;
                ml[0] = -INFINITY;
                ml[1] = 0.0f;
            }
        }
        TF_UNROLL
        for (int j = 0; j < 4; ++j) {
            TF_UNROLL
            for (short e = 0; e < 8; e++) {
                const int rr = home.y + (e >> 2) * 8, cc = home.x + TF_COL(e);
                device float* dst = o_part + ((long(z) * rows_l + row) * heads + h0 + rr) * hy4_lw + int(sg) * 128 + j * 32 + cc;
                dst[0] = 0.0f;
                dst[16] = 0.0f;
            }
        }
        return;
    }

    const device bfloat* q = query + (ulong(row) * heads + h0) * hy4_kw;
    // Preload this simdgroup's 9 x (16x16) Q slices into registers once across all tiles.
    frag<bfloat> qa[9];
    const int d_base = int(sg) * 144;
    TF_UNROLL
    for (int step = 0; step < 9; ++step) {
        frag_get(qa[step], q, hy4_kw, 0, d_base + step * 16, home);
    }

    frag<float> o[4][2];
    TF_UNROLL
    for (int j = 0; j < 4; ++j) { o[j][0] = 0.0f; o[j][1] = 0.0f; }
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};

    for (int t = t0; t < t1; ++t) {
        const device bfloat* k_tile = nullptr;
        if constexpr (!USE_LISTS) {
            k_tile = cache + ulong(tiles[t]) * hy4_kw;
        } else {
            if (sg == 0u) {
                const uint kidx = uint(t) * hy4_tk + lane;
                tile_slots[lane] = (kidx < n_keys) ? row_slots[kidx] : row_slots[0];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        frag<float> slo = 0.0f, shi = 0.0f;
        TF_UNROLL
        for (int step = 0; step < 9; ++step) {
            const int d = d_base + step * 16;
            frag<bfloat> k0, k1;
            if constexpr (!USE_LISTS) {
                frag_get_t(k0, k_tile, hy4_kw, 0, d, home);
                frag_get_t(k1, k_tile, hy4_kw, 16, d, home);
            } else {
                frag_get_slot_t(k0, cache, tile_slots, 0, d, home);
                frag_get_slot_t(k1, cache, tile_slots, 16, d, home);
            }
            mma_16x32<false, true>(slo, shi, qa[step], k0, k1);
        }
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
            const int rr = home.y + (e >> 2) * 8, cc = home.x + TF_COL(e);
            part[sg][rr][cc] = slo[e];
            part[sg][rr][16 + cc] = shi[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float p[2][8];
        float tmax[2] = {-INFINITY, -INFINITY};
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
            const int i = e >> 2, rr = home.y + i * 8, cc = home.x + TF_COL(e);
            for (int side = 0; side < 2; ++side) {
                const int col = side * 16 + cc;
                float s = part[0][rr][col];
                s += part[1][rr][col];
                s += part[2][rr][col];
                s += part[3][rr][col];
                const uint key = uint(t * hy4_tk + col);
                const bool ok = USE_LISTS ? (key < n_keys) : (key >= lo && key < hi);
                s = ok ? s * a.scale : -INFINITY;
                p[side][e] = s;
                tmax[i] = max(tmax[i], s);
            }
        }
        float alpha[2];
        for (int i = 0; i < 2; ++i) {
            tmax[i] = max(tmax[i], simd_shuffle_xor(tmax[i], ushort(1)));
            tmax[i] = max(tmax[i], simd_shuffle_xor(tmax[i], ushort(8)));
            const float next = max(m[i], tmax[i]);
            alpha[i] = next == -INFINITY ? 1.0f : precise::exp(m[i] - next);
            m[i] = next;
        }
        float sum[2] = {0.0f, 0.0f};
        frag<bfloat> plo, phi;
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
            const int i = e >> 2;
            for (int side = 0; side < 2; ++side) {
                const float v = m[i] == -INFINITY ? 0.0f : precise::exp(p[side][e] - m[i]);
                p[side][e] = v;
                sum[i] += v;
            }
            plo[e] = bfloat(p[0][e]);
            phi[e] = bfloat(p[1][e]);
        }
        for (int i = 0; i < 2; ++i) {
            sum[i] += simd_shuffle_xor(sum[i], ushort(1));
            sum[i] += simd_shuffle_xor(sum[i], ushort(8));
            l[i] = l[i] * alpha[i] + sum[i];
        }
        uint vs0 = 0u, vs1 = 0u, vs2 = 0u, vs3 = 0u;
        if constexpr (USE_LISTS) {
            vs0 = tile_slots[home.y]; vs1 = tile_slots[home.y + 8];
            vs2 = tile_slots[16 + home.y]; vs3 = tile_slots[24 + home.y];
        }
        TF_UNROLL
        for (int j = 0; j < 4; ++j) {
            TF_UNROLL
            for (short e = 0; e < 8; e++) {
                o[j][0][e] *= alpha[e >> 2];
                o[j][1][e] *= alpha[e >> 2];
            }
            const int n = int(sg) * 128 + j * 32;
            frag<bfloat> v0, v1;
            if constexpr (!USE_LISTS) {
                frag_get(v0, k_tile, hy4_kw, 0, n, home);
                frag_get(v1, k_tile, hy4_kw, 0, n + 16, home);
                mma_16x32<false, false>(o[j][0], o[j][1], plo, v0, v1);
                frag_get(v0, k_tile, hy4_kw, 16, n, home);
                frag_get(v1, k_tile, hy4_kw, 16, n + 16, home);
                mma_16x32<false, false>(o[j][0], o[j][1], phi, v0, v1);
            } else {
                frag_get_slot_rows(v0, cache, vs0, vs1, n, home);
                frag_get_slot_rows(v1, cache, vs0, vs1, n + 16, home);
                mma_16x32<false, false>(o[j][0], o[j][1], plo, v0, v1);
                frag_get_slot_rows(v0, cache, vs2, vs3, n, home);
                frag_get_slot_rows(v1, cache, vs2, vs3, n + 16, home);
                mma_16x32<false, false>(o[j][0], o[j][1], phi, v0, v1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg == 0u) {
        for (int i = 0; i < 2; ++i) {
            const int hh = h0 + home.y + 8 * i;
            device float* ml = ml_part + ((long(z) * rows_l + row) * heads + hh) * 2;
            ml[0] = m[i];
            ml[1] = l[i];
        }
    }
    TF_UNROLL
    for (int j = 0; j < 4; ++j) {
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
            const int rr = home.y + (e >> 2) * 8, cc = home.x + TF_COL(e);
            device float* dst = o_part + ((long(z) * rows_l + row) * heads + h0 + rr) * hy4_lw + int(sg) * 128 + j * 32 + cc;
            dst[0] = o[j][0][e];
            dst[16] = o[j][1][e];
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_hy4_attend_nax_decode_ranges(
    const device bfloat* query [[buffer(0)]], const device bfloat* cache [[buffer(1)]],
    const device uint2* ranges [[buffer(2)]], const device uint* tiles [[buffer(3)]],
    device float* o_part [[buffer(4)]], device float* ml_part [[buffer(5)]],
    constant Hy4DecodeFlashShape& a [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4][16][hy4_tk];
    threadgroup uint tile_slots[hy4_tk];
    hy4_attend_nax_decode_impl<false>(query, cache, ranges, tiles, nullptr, nullptr, o_part, ml_part, a, group, sg, lane, part, tile_slots);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_hy4_attend_nax_decode_lists(
    const device bfloat* query [[buffer(0)]], const device bfloat* cache [[buffer(1)]],
    const device uint* slots [[buffer(2)]], const device uint* counts [[buffer(3)]],
    device float* o_part [[buffer(4)]], device float* ml_part [[buffer(5)]],
    constant Hy4DecodeFlashShape& a [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4][16][hy4_tk];
    threadgroup uint tile_slots[hy4_tk];
    hy4_attend_nax_decode_impl<true>(query, cache, nullptr, nullptr, slots, counts, o_part, ml_part, a, group, sg, lane, part, tile_slots);
}

struct Hy4EngramNaxArgs { uint rows, hidden, k, n_total; };

// Stacked Metal 4 NAX exact BF16 projection for Engram value + 4 key projections (1x weight read, 0-ULP row-invariant).
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_hy4_engram_proj_bf16_nax(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    device bfloat* val_out [[buffer(2)]], device bfloat* keys_out [[buffer(3)]],
    constant Hy4EngramNaxArgs& a [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const short2 home = frag_home(ushort(lane));
    const int r0 = int(group.y) * 16;
    const int n0 = int(group.x) * 64 + int(sg) * 32;
    const int live = int(a.rows) - r0;
    const int K = int(a.k);
    const device bfloat* a_rows = X + long(r0) * K;
    frag<float> lo = 0.0f, hi = 0.0f;
    for (int k = 0; k < K; k += 16) {
        frag<bfloat> af, b0, b1;
        frag_get_in(af, a_rows, K, 0, k, home, live, K);
        frag_get_t(b0, W, K, n0, k, home);
        frag_get_t(b1, W, K, n0 + 16, k, home);
        mma_16x32<false, true>(lo, hi, af, b0, b1);
    }
    const int H = int(a.hidden);
    TF_UNROLL
    for (short e = 0; e < 8; e++) {
        const int rr = home.y + (e >> 2) * 8, cc = home.x + TF_COL(e);
        if (rr < live) {
            for (int side = 0; side < 2; ++side) {
                const int col = n0 + 16 * side + cc;
                const bfloat out = hy4n_round(side ? hi[e] : lo[e]);
                if (col < H) {
                    val_out[long(r0 + rr) * H + col] = out;
                } else {
                    const int k_idx = col - H;
                    const int stream = k_idx / H;
                    const int c_out = k_idx - stream * H;
                    keys_out[(long(stream) * a.rows + (r0 + rr)) * H + c_out] = out;
                }
            }
        }
    }
}
