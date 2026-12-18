// Head-batched Split-K NAX decode flash attention and stacked Engram projection for Hy4-flash.

struct Hy4DecodeFlashShape { uint rows, heads, key_stride, splits; float scale; };

// Head-batched (16 heads/TG) Split-K NAX decode flash attention; grid (heads/16, rows, splits), 128 threads.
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
