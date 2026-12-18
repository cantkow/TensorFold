// Fused MLA and DFly2 draft auxiliary Metal kernels for Hy4-flash EXL3 checkpoints.

struct Hy4Exl3QaNormRotInArgs {
    uint rows;
    uint dim;
    uint splits;
    uint qa_sv_signs;
    uint qa_has_bias;
    uint su0_signs;
    uint su1_signs;
    uint has_second;
    uint write_norm;
    float eps;
};

// Fused q_a Split-K reduce, rotate_out, BF16-gain RMSNorm, and q_b (+ optional ix.query) rotate_in.
[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_hy4_exl3_qa_norm_rot_in(
    const device float *qa_sums [[buffer(0)]],
    const device ushort *qa_sv [[buffer(1)]],
    const device half *qa_bias [[buffer(2)]],
    const device ushort *gain [[buffer(3)]],
    device ushort *norm_out [[buffer(4)]],
    const device ushort *su0 [[buffer(5)]],
    device half *rot0 [[buffer(6)]],
    const device ushort *su1 [[buffer(7)]],
    device half *rot1 [[buffer(8)]],
    constant Hy4Exl3QaNormRotInArgs &a [[buffer(9)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (r >= a.rows) return;
    threadgroup float part[8];
    threadgroup ushort qs[4096];
    const uint n_blk = a.dim >> 7u;
    const ulong split_stride = ulong(a.rows) * a.dim;
    for (uint blk = sg; blk < n_blk; blk += 8u) {
        const uint base = blk * 128u;
        float v[4];
        const ulong sbase = ulong(r) * a.dim + base + lane;
        TF_HY4_UNROLL
        for (uint j = 0u; j < 4u; ++j) v[j] = qa_sums[sbase + 32u * j];
        for (uint sp = 1u; sp < a.splits; ++sp) {
            const ulong sp_base = ulong(sp) * split_stride + sbase;
            TF_HY4_UNROLL
            for (uint j = 0u; j < 4u; ++j) v[j] += qa_sums[sp_base + 32u * j];
        }
        tf_hy4_hadamard128(v, lane);
        TF_HY4_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
            const uint col = base + lane + 32u * j;
            float out = (v[j] * 0.08838834764831845f) * tf_hy4_scale(qa_sv, col, a.qa_sv_signs);
            if (a.qa_has_bias != 0u) out += float(qa_bias[col]);
            qs[col] = as_type<ushort>(bfloat(out));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.0f;
    for (uint i = t; i < a.dim; i += 256u) {
        const float v = tf_hy4_bf(qs[i]);
        s += v * v;
    }
    s = simd_sum(s);
    if (lane == 0u) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = part[0];
    for (uint k = 1u; k < 8u; ++k) tot += part[k];
    const float inv = precise::rsqrt(tot / float(a.dim) + a.eps);
    for (uint i = t; i < a.dim; i += 256u) {
        const float normed = float(bfloat(tf_hy4_bf(qs[i]) * inv));
        const bfloat y = bfloat(normed * tf_hy4_bf(gain[i]));
        const ushort yb = as_type<ushort>(y);
        if (a.write_norm != 0u) norm_out[ulong(r) * a.dim + i] = yb;
        qs[i] = yb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint blk = sg; blk < n_blk; blk += 8u) {
        const uint base = blk * 128u;
        float h0[4], v0[4];
        TF_HY4_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
            const uint col = base + lane + 32u * j;
            h0[j] = tf_hy4_bf(qs[col]);
            v0[j] = h0[j] * tf_hy4_scale(su0, col, a.su0_signs);
        }
        tf_hy4_hadamard128(v0, lane);
        device half *d0 = rot0 + ulong(r) * a.dim + base + lane;
        TF_HY4_UNROLL
        for (uint j = 0u; j < 4u; ++j) d0[32u * j] = half(v0[j] * 0.08838834764831845f);
        if (a.has_second != 0u) {
            float v1[4];
            TF_HY4_UNROLL
            for (uint j = 0u; j < 4u; ++j) {
                v1[j] = h0[j] * tf_hy4_scale(su1, base + lane + 32u * j, a.su1_signs);
            }
            tf_hy4_hadamard128(v1, lane);
            device half *d1 = rot1 + ulong(r) * a.dim + base + lane;
            TF_HY4_UNROLL
            for (uint j = 0u; j < 4u; ++j) d1[32u * j] = half(v1[j] * 0.08838834764831845f);
        }
    }
}

struct Hy4Exl3KvaCacheArgs {
    uint rows;
    uint n_padded;
    uint splits;
    uint sv_signs;
    uint has_bias;
    uint capacity;
    float eps;
    uint pad0;
};

// Fused kv_a Split-K reduce, rotate_out_trunc, and tf_hy4_cache_keys directly into the KV cache.
[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_hy4_exl3_kva_cache_keys(
    const device float *kv_sums [[buffer(0)]],
    const device ushort *kv_sv [[buffer(1)]],
    const device half *kv_bias [[buffer(2)]],
    const device ushort *gain [[buffer(3)]],
    const device ushort *table [[buffer(4)]],
    const device int *slots [[buffer(5)]],
    device ushort *cache [[buffer(6)]],
    constant Hy4Exl3KvaCacheArgs &a [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (row >= a.rows) return;
    const int slot = slots[row];
    if (slot < 0 || uint(slot) >= a.capacity) return;
    threadgroup ushort kv_buf[576];
    const uint n_blk = a.n_padded >> 7u;
    const ulong split_stride = ulong(a.rows) * a.n_padded;
    if (sg < n_blk) {
        const uint base = sg * 128u;
        float v[4];
        const ulong sbase = ulong(row) * a.n_padded + base + lane;
        TF_HY4_UNROLL
        for (uint j = 0u; j < 4u; ++j) v[j] = kv_sums[sbase + 32u * j];
        for (uint sp = 1u; sp < a.splits; ++sp) {
            const ulong sp_base = ulong(sp) * split_stride + sbase;
            TF_HY4_UNROLL
            for (uint j = 0u; j < 4u; ++j) v[j] += kv_sums[sp_base + 32u * j];
        }
        tf_hy4_hadamard128(v, lane);
        TF_HY4_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
            const uint col = base + lane + 32u * j;
            if (col < 576u) {
                float out = (v[j] * 0.08838834764831845f) * tf_hy4_scale(kv_sv, col, a.sv_signs);
                if (a.has_bias != 0u) out += float(kv_bias[col]);
                kv_buf[col] = tf_hy4_round_bf16(out);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t >= 128u) return;
    device ushort *y = cache + ulong(slot) * 576u;
    float lv[4], sq = 0.0f;
    TF_HY4_UNROLL
    for (uint i = 0u; i < 4u; ++i) {
        lv[i] = tf_hy4_bf(kv_buf[t + i * 128u]);
        sq = fma(lv[i], lv[i], sq);
    }
    for (ushort d = 16u; d > 0u; d >>= 1u) sq += simd_shuffle_xor(sq, d);
    threadgroup float part[4];
    if (lane == 0u) part[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sum = (part[0] + part[2]) + (part[1] + part[3]);
    const float inverse = precise::rsqrt(sum / 512.0f + a.eps);
    TF_HY4_UNROLL
    for (uint i = 0u; i < 4u; ++i) {
        const uint col = t + i * 128u;
        const float normalized = tf_hy4_bf(tf_hy4_round_bf16(lv[i] * inverse));
        y[col] = tf_hy4_round_bf16(normalized * tf_hy4_bf(gain[col]));
    }
    if (t < 32u) {
        const uint col = 2u * t;
        const float u = tf_hy4_bf(kv_buf[512u + col]), v1 = tf_hy4_bf(kv_buf[513u + col]);
        const float c = tf_hy4_bf(table[ulong(row) * 64u + col]);
        const float s = tf_hy4_bf(table[ulong(row) * 64u + col + 1u]);
        y[512u + col] = tf_hy4_round_bf16(u * c - v1 * s);
        y[513u + col] = tf_hy4_round_bf16(v1 * c + u * s);
    }
}

struct Hy4DraftHeadArgs {
    uint n;
    uint k;
    uint out_col;
    uint pad0;
};

// Hadamard-128 uniform Q3 quantizer for draft lm_head; grid (K/1024, N, 1), threads 256 (8 groups of 128).
[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_hy4_draft_head_quant_q3(
    const device bfloat *W [[buffer(0)]],
    device uint *codes [[buffer(1)]],
    device half *scales [[buffer(2)]],
    constant Hy4DraftHeadArgs &a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uchar q_buf[1024];
    const uint sb = tg.x;
    const uint row = tg.y;
    if (row >= a.n) return;
    const uint g = sb * 8u + sg;
    const ulong wbase = ulong(row) * a.k + ulong(g) * 128u + lane * 4u;
    const bfloat4 wv = *reinterpret_cast<const device bfloat4 *>(W + wbase);
    float v[4] = { float(wv.x), float(wv.y), float(wv.z), float(wv.w) };
    tf_hy4_hadamard128(v, lane);
    constexpr float inv_s128 = 0.08838834764831845f;
    float sq = 0.0f;
    TF_HY4_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
        v[j] *= inv_s128;
        sq = fma(v[j], v[j], sq);
    }
    const float sigma = sqrt(simd_sum(sq) * (1.0f / 128.0f));
    constexpr float bias = 3.5f;
    constexpr float step = 0.5860f;
    uint q[4] = { 0u, 0u, 0u, 0u };
    float num = 0.0f, den = 0.0f;
    if (sigma > 0.0f) {
        const float inv_step = 1.0f / (sigma * step);
        TF_HY4_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
            const float qf = clamp(rint(v[j] * inv_step + bias), 0.0f, 7.0f);
            q[j] = uint(qf);
            const float lv = qf - bias;
            num = fma(v[j], lv, num);
            den = fma(lv, lv, den);
        }
    }
    const float sum_num = simd_sum(num);
    const float sum_den = simd_sum(den);
    if (lane == 0u) {
        scales[ulong(row) * (a.k >> 7u) + g] = half((sum_den > 0.0f) ? (sum_num / sum_den) : 0.0f);
    }
    const uint qbase = sg * 128u + lane * 4u;
    TF_HY4_UNROLL
    for (uint j = 0u; j < 4u; ++j) q_buf[qbase + j] = uchar(q[j]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        device uint *dst = codes + (ulong(row) * (a.k >> 10u) + sb) * 96u;
        const uint base = lane * 32u;
        uint w0 = 0u, w1 = 0u, w2 = 0u;
        TF_HY4_UNROLL
        for (uint i = 0u; i < 10u; ++i) {
            w0 |= uint(q_buf[base + i]) << (i * 3u);
            w1 |= uint(q_buf[base + 10u + i]) << (i * 3u);
            w2 |= uint(q_buf[base + 20u + i]) << (i * 3u);
        }
        const uint c30 = uint(q_buf[base + 30u]);
        const uint c31 = uint(q_buf[base + 31u]);
        w0 |= (c30 & 3u) << 30u;
        w1 |= ((c30 >> 2u) & 1u) << 30u;
        w1 |= (c31 & 1u) << 31u;
        w2 |= ((c31 >> 1u) & 3u) << 30u;
        dst[lane] = w0;
        dst[32u + lane] = w1;
        dst[64u + lane] = w2;
    }
}

struct Hy4DraftCorrectNormRotArgs {
    uint hidden;
    uint su0_signs;
    uint su1_signs;
    float eps;
};

// Fused draft hidden/embed RMSNorm + correction gate/up rotate_in; grid (2, 1, 1), threads 256.
[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_hy4_draft_correct_norm_rot_in(
    const device ushort *draft_row [[buffer(0)]],
    const device ushort *embed_row [[buffer(1)]],
    const device ushort *gain_hidden [[buffer(2)]],
    const device ushort *gain_embed [[buffer(3)]],
    const device ushort *su0 [[buffer(4)]],
    const device ushort *su1 [[buffer(5)]],
    device half *rot0 [[buffer(6)]],
    device half *rot1 [[buffer(7)]],
    constant Hy4DraftCorrectNormRotArgs &a [[buffer(8)]],
    uint half_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint H = a.hidden;
    const device ushort *src = (half_idx == 0u) ? draft_row : embed_row;
    const device ushort *gain = (half_idx == 0u) ? gain_hidden : gain_embed;
    float sq = 0.0f;
    for (uint i = tid; i < H; i += 256u) {
        const float v = tf_hy4_bf(src[i]);
        sq = fma(v, v, sq);
    }
    const float wsum = simd_sum(sq);
    threadgroup float part[8];
    if (lane == 0u) part[sg] = wsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = ((part[0] + part[4]) + (part[1] + part[5])) + ((part[2] + part[6]) + (part[3] + part[7]));
    const float inv = precise::rsqrt(total / float(H) + a.eps);
    const uint k_off = half_idx * H;
    const uint n_blk = H >> 7u;
    constexpr float inv_s128 = 0.08838834764831845f;
    for (uint b = sg; b < n_blk; b += 8u) {
        const uint base = b * 128u;
        float v0[4], v1[4];
        TF_HY4_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
            const uint col = base + lane + 32u * j;
            const float n0 = tf_hy4_bf(tf_hy4_round_bf16(tf_hy4_bf(src[col]) * inv));
            const float nv = tf_hy4_bf(tf_hy4_round_bf16(n0 * tf_hy4_bf(gain[col])));
            v0[j] = nv * tf_hy4_scale(su0, k_off + col, a.su0_signs);
            v1[j] = nv * tf_hy4_scale(su1, k_off + col, a.su1_signs);
        }
        tf_hy4_hadamard128(v0, lane);
        tf_hy4_hadamard128(v1, lane);
        TF_HY4_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
            const uint col = k_off + base + lane + 32u * j;
            rot0[col] = half(v0[j] * inv_s128);
            rot1[col] = half(v1[j] * inv_s128);
        }
    }
}

struct Hy4DraftDownAddRotArgs {
    uint k;
    uint splits;
    uint sv_signs;
    uint has_bias;
};

// Fused correction.down Split-K reduce, rotate_out, residual add, and H128 x_rot (1 row; grid K/128, 32 threads).
[[kernel, max_total_threads_per_threadgroup(32)]]
void tf_hy4_draft_down_add_rot_x(
    const device float *down_sums [[buffer(0)]],
    const device ushort *down_sv [[buffer(1)]],
    const device half *down_bias [[buffer(2)]],
    const device ushort *draft_row [[buffer(3)]],
    device half *x_rot [[buffer(4)]],
    constant Hy4DraftDownAddRotArgs &a [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint base = tg_x * 128u;
    if (base >= a.k) return;
    float v[4];
    const ulong sbase = ulong(base + lane);
    TF_HY4_UNROLL
    for (uint j = 0u; j < 4u; ++j) v[j] = down_sums[sbase + 32u * j];
    for (uint sp = 1u; sp < a.splits; ++sp) {
        const ulong sp_base = ulong(sp) * a.k + sbase;
        TF_HY4_UNROLL
        for (uint j = 0u; j < 4u; ++j) v[j] += down_sums[sp_base + 32u * j];
    }
    tf_hy4_hadamard128(v, lane);
    constexpr float inv_s128 = 0.08838834764831845f;
    threadgroup float added[128];
    TF_HY4_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
        const uint col = base + lane + 32u * j;
        float delta = (v[j] * inv_s128) * tf_hy4_scale(down_sv, col, a.sv_signs);
        if (a.has_bias != 0u) delta += float(down_bias[col]);
        const float delta_bf = tf_hy4_bf(tf_hy4_round_bf16(delta));
        added[lane + 32u * j] = tf_hy4_bf(tf_hy4_round_bf16(tf_hy4_bf(draft_row[col]) + delta_bf));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    TF_HY4_UNROLL
    for (uint j = 0u; j < 4u; ++j) v[j] = added[lane * 4u + j];
    tf_hy4_hadamard128(v, lane);
    *reinterpret_cast<device half4 *>(x_rot + base + lane * 4u) = half4(v[0] * inv_s128, v[1] * inv_s128, v[2] * inv_s128, v[3] * inv_s128);
}

// Fused BF16 residual add (draft + delta) and H128 rotation for draft lm_head (1 row; grid K/128, 32 threads).
[[kernel, max_total_threads_per_threadgroup(32)]]
void tf_hy4_draft_add_rot_x(
    const device bfloat *draft [[buffer(0)]],
    const device bfloat *delta [[buffer(1)]],
    device half *x_rot [[buffer(2)]],
    constant Hy4DraftHeadArgs &a [[buffer(3)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint base = tg_x * 128u + lane * 4u;
    if (base >= a.k) return;
    const bfloat4 dv = *reinterpret_cast<const device bfloat4 *>(draft + base);
    const bfloat4 lv = *reinterpret_cast<const device bfloat4 *>(delta + base);
    float v[4] = {
        float(bfloat(float(dv.x) + float(lv.x))),
        float(bfloat(float(dv.y) + float(lv.y))),
        float(bfloat(float(dv.z) + float(lv.z))),
        float(bfloat(float(dv.w) + float(lv.w))),
    };
    tf_hy4_hadamard128(v, lane);
    constexpr float inv_s128 = 0.08838834764831845f;
    *reinterpret_cast<device half4 *>(x_rot + base) = half4(v[0] * inv_s128, v[1] * inv_s128, v[2] * inv_s128, v[3] * inv_s128);
}

// Fused H128 Q3 draft lm_head GEMV + TG argmax (32 rows/TG, K == 3072; grid (N+31)/32, 256 threads).
[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_hy4_draft_head_argmax_q3(
    const device half *x_rot [[buffer(0)]],
    const device uint *codes [[buffer(1)]],
    const device half *scales [[buffer(2)]],
    device float *part_val [[buffer(3)]],
    device uint *part_idx [[buffer(4)]],
    constant Hy4DraftHeadArgs &a [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half x_s[3072];
    threadgroup float tv[8];
    threadgroup uint ti[8];
    const device half4 *xr4 = reinterpret_cast<const device half4 *>(x_rot);
    threadgroup half4 *xs4 = reinterpret_cast<threadgroup half4 *>(x_s);
    const uint k4 = a.k >> 2u;
    for (uint i = tid; i < k4; i += 256u) xs4[i] = xr4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row0 = tg_x * 32u + sg * 4u;
    const uint n_sb = a.k >> 10u;
    const uint n_grp = a.k >> 7u;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    const uint lane_grp = lane >> 2u;
    for (uint sb = 0u; sb < n_sb; ++sb) {
        const threadgroup half4 *xp = xs4 + sb * 256u + lane * 8u;
        const half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        const float4 st = (float4(x0) + float4(x1)) + (float4(x2) + float4(x3)) + (float4(x4) + float4(x5)) + (float4(x6) + float4(x7));
        const float x_bias = -3.5f * ((st.x + st.y) + (st.z + st.w));
        const uint g = sb * 8u + lane_grp;

        TF_HY4_UNROLL
        for (uint r = 0u; r < 4u; ++r) {
            const uint row = row0 + r;
            if (row >= a.n) continue;
            const device uint *cp = codes + (ulong(row) * n_sb + sb) * 96u;
            const float sc = float(scales[ulong(row) * n_grp + g]);
            const uint w0 = cp[lane], w1 = cp[32u + lane], w2 = cp[64u + lane];
            const ushort c30 = ushort(((w0 >> 30u) & 3u) | ((w1 >> 28u) & 4u));
            const ushort c31 = ushort(((w1 >> 31u) & 1u) | ((w2 >> 29u) & 6u));
            half4 dot4 = half4(0.0h);
            dot4 = fma(half4(ushort4(w0, w0 >> 3u, w0 >> 6u, w0 >> 9u) & 7u), x0, dot4);
            dot4 = fma(half4(ushort4(w0 >> 12u, w0 >> 15u, w0 >> 18u, w0 >> 21u) & 7u), x1, dot4);
            dot4 = fma(half4(ushort4(w0 >> 24u, w0 >> 27u, w1, w1 >> 3u) & 7u), x2, dot4);
            dot4 = fma(half4(ushort4(w1 >> 6u, w1 >> 9u, w1 >> 12u, w1 >> 15u) & 7u), x3, dot4);
            dot4 = fma(half4(ushort4(w1 >> 18u, w1 >> 21u, w1 >> 24u, w1 >> 27u) & 7u), x4, dot4);
            dot4 = fma(half4(ushort4(w2, w2 >> 3u, w2 >> 6u, w2 >> 9u) & 7u), x5, dot4);
            dot4 = fma(half4(ushort4(w2 >> 12u, w2 >> 15u, w2 >> 18u, w2 >> 21u) & 7u), x6, dot4);
            dot4 = fma(half4(ushort4((w2 >> 24u) & 7u, (w2 >> 27u) & 7u, c30, c31)), x7, dot4);
            const float dot = float((dot4.x + dot4.y) + (dot4.z + dot4.w)) + x_bias;
            acc[r] = fma(dot, sc, acc[r]);
        }
    }
    float bv = -INFINITY;
    uint bi = row0;
    TF_HY4_UNROLL
    for (uint r = 0u; r < 4u; ++r) {
        const uint row = row0 + r;
        const float v = (row < a.n) ? simd_sum(acc[r]) : -INFINITY;
        if (v > bv) { bv = v; bi = row; }
    }
    if (lane == 0u) { tv[sg] = bv; ti[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        bv = tv[0]; bi = ti[0];
        TF_HY4_UNROLL
        for (uint s = 1u; s < 8u; ++s) {
            if (tv[s] > bv) { bv = tv[s]; bi = ti[s]; }
        }
        part_val[tg_x] = bv;
        part_idx[tg_x] = bi;
    }
}

// Single-TG final argmax reduction from draft head TG partials directly into d_tokens[out_col].
[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_hy4_draft_argmax_reduce(
    const device float *part_val [[buffer(0)]],
    const device uint *part_idx [[buffer(1)]],
    device uint *out_tokens [[buffer(2)]],
    constant Hy4DraftHeadArgs &a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    float bv = -INFINITY;
    uint bi = 0u;
    for (uint i = tid; i < a.n; i += 256u) {
        const float v = part_val[i];
        const uint idx = part_idx[i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    for (ushort d = 16u; d > 0u; d >>= 1u) {
        const float ov = simd_shuffle_down(bv, d);
        const uint oi = simd_shuffle_down(bi, d);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float tv[8];
    threadgroup uint ti[8];
    if (lane == 0u) { tv[sg] = bv; ti[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        bv = tv[0]; bi = ti[0];
        TF_HY4_UNROLL
        for (uint s = 1u; s < 8u; ++s) {
            if (tv[s] > bv || (tv[s] == bv && ti[s] < bi)) { bv = tv[s]; bi = ti[s]; }
        }
        out_tokens[a.out_col] = bi;
    }
}
