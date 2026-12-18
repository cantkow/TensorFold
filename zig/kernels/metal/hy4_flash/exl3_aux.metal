// Auxiliary and fused Metal kernels for Hy4-flash EXL3 checkpoints.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

#define TF_HY4_UNROLL _Pragma("clang loop unroll(full)")

inline float tf_hy4_bf(ushort x) { return as_type<float>(uint(x) << 16u); }

inline ushort tf_hy4_round_bf16(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16u) | 0x40u);
    return ushort((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
}

inline float tf_hy4_scale(const device ushort *p, uint i, uint signs) {
    if (signs != 0u) return ((p[i >> 4u] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
    return float(as_type<half>(p[i]));
}

inline void tf_hy4_hadamard128(thread float (&v)[4], uint lane) {
    TF_HY4_UNROLL
    for (uint d = 1u; d < 32u; d *= 2u) {
        TF_HY4_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
            const float peer = simd_shuffle_xor(v[j], ushort(d));
            v[j] = (lane & d) ? (peer - v[j]) : (v[j] + peer);
        }
    }
    const float a = v[0], b = v[1], c = v[2], d = v[3];
    v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
    const float e = v[0], f = v[1], g = v[2], h = v[3];
    v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}

// Exact bit-equal BF16 SwiGLU matching tf_draft_swiglu in draft_ops.metal.
inline bfloat tf_hy4_swiglu_bf16(float gate_f, float up_f) {
    const bfloat g = bfloat(gate_f);
    const bfloat u = bfloat(up_f);
    const float gf = float(g);
    const bfloat exponential = bfloat(exp(abs(gf)));
    const bfloat denominator = bfloat(1.0f + float(exponential));
    const bfloat inverse = bfloat(1.0f / float(denominator));
    const bfloat sigmoid = gf < 0.0f ? inverse : bfloat(1.0f - float(inverse));
    const bfloat activation = bfloat(gf * float(sigmoid));
    return bfloat(float(activation) * float(u));
}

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

struct Hy4Exl3RotOutTruncArgs {
    uint rows;
    uint n_padded;
    uint n_logical;
    uint sv_signs;
    uint has_bias;
    uint pad0;
};

// 4-warp Hadamard rotate_out writing only cols < n_logical with stride n_logical (eliminates kv_pad + slice_rows).
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_hy4_exl3_rotate_out_trunc(
    const device float *sums [[buffer(0)]],
    const device ushort *sv [[buffer(1)]],
    const device half *bias [[buffer(2)]],
    device bfloat *y [[buffer(3)]],
    constant Hy4Exl3RotOutTruncArgs &a [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    const uint row = tg.y;
    const uint base = (tg.x * 4u + sg) * 128u;
    if (row >= a.rows || base >= a.n_padded) return;
    float v[4];
    const ulong sbase = ulong(row) * a.n_padded + base + lane;
    TF_HY4_UNROLL
    for (uint j = 0u; j < 4u; ++j) v[j] = sums[sbase + 32u * j];
    tf_hy4_hadamard128(v, lane);
    const ulong ybase = ulong(row) * a.n_logical;
    TF_HY4_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
        const uint col = base + lane + 32u * j;
        if (col < a.n_logical) {
            float out = (v[j] * 0.08838834764831845f) * tf_hy4_scale(sv, col, a.sv_signs);
            if (a.has_bias != 0u) out += float(bias[col]);
            y[ybase + col] = bfloat(out);
        }
    }
}

struct Hy4Exl3NormRotInArgs {
    uint rows;
    uint dim;
    uint su0_signs;
    uint su1_signs;
    uint has_second;
    uint write_norm;
    float eps;
    uint pad0;
};

// Fused BF16-gain RMSNorm (exact tf_draft_rms rounding) + 1 or 2 EXL3 rotate_in passes (dim <= 4096, multiple of 128).
[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_hy4_exl3_norm_rot_in(
    const device ushort *x [[buffer(0)]],
    const device ushort *gain [[buffer(1)]],
    device ushort *norm_out [[buffer(2)]],
    const device ushort *su0 [[buffer(3)]],
    device half *rot0 [[buffer(4)]],
    const device ushort *su1 [[buffer(5)]],
    device half *rot1 [[buffer(6)]],
    constant Hy4Exl3NormRotInArgs &a [[buffer(7)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (r >= a.rows) return;
    threadgroup float part[8];
    threadgroup bfloat hs[4096];
    const device ushort *xr = x + ulong(r) * a.dim;
    float s = 0.0f;
    for (uint i = t; i < a.dim; i += 256u) {
        const float v = tf_hy4_bf(xr[i]);
        s += v * v;
    }
    s = simd_sum(s);
    if (lane == 0u) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = part[0];
    for (uint k = 1u; k < 8u; ++k) tot += part[k];
    const float inv = precise::rsqrt(tot / float(a.dim) + a.eps);
    for (uint i = t; i < a.dim; i += 256u) {
        const float normed = float(bfloat(tf_hy4_bf(xr[i]) * inv));
        const bfloat y = bfloat(normed * tf_hy4_bf(gain[i]));
        const ushort yb = as_type<ushort>(y);
        if (a.write_norm != 0u) norm_out[ulong(r) * a.dim + i] = yb;
        hs[i] = y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_blk = a.dim >> 7u;
    for (uint blk = sg; blk < n_blk; blk += 8u) {
        const uint base = blk * 128u;
        float h0[4], v0[4];
        TF_HY4_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
            const uint col = base + lane + 32u * j;
            h0[j] = float(hs[col]);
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

struct Hy4Exl3SwigluPrerotArgs {
    uint rows;
    uint n;
    uint g_sv_signs;
    uint u_sv_signs;
    uint g_has_bias;
    uint u_has_bias;
    uint d_su_signs;
    uint pad0;
};

// 4-warp fused gate/up rotate_out + exact Hy4 BF16 SwiGLU (unclamped, no act_quant) + down rotate_in.
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_hy4_exl3_swiglu_prerotate(
    const device float *gs [[buffer(0)]],
    const device float *us [[buffer(1)]],
    const device ushort *gsv [[buffer(2)]],
    const device ushort *usv [[buffer(3)]],
    const device half *gb [[buffer(4)]],
    const device half *ub [[buffer(5)]],
    const device ushort *dsu [[buffer(6)]],
    device half *drot [[buffer(7)]],
    constant Hy4Exl3SwigluPrerotArgs &a [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    const uint row = tg.y;
    const uint base = (tg.x * 4u + sg) * 128u;
    if (row >= a.rows || base >= a.n) return;
    float g[4], u[4];
    const ulong idx_base = ulong(row) * a.n + base + lane;
    TF_HY4_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
        g[j] = gs[idx_base + 32u * j];
        u[j] = us[idx_base + 32u * j];
    }
    tf_hy4_hadamard128(g, lane);
    tf_hy4_hadamard128(u, lane);
    float w[4];
    TF_HY4_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
        const uint col = base + lane + 32u * j;
        float go = (g[j] * 0.08838834764831845f) * tf_hy4_scale(gsv, col, a.g_sv_signs);
        if (a.g_has_bias != 0u) go += float(gb[col]);
        float uo = (u[j] * 0.08838834764831845f) * tf_hy4_scale(usv, col, a.u_sv_signs);
        if (a.u_has_bias != 0u) uo += float(ub[col]);
        const bfloat act = tf_hy4_swiglu_bf16(go, uo);
        w[j] = float(act) * tf_hy4_scale(dsu, col, a.d_su_signs);
    }
    tf_hy4_hadamard128(w, lane);
    TF_HY4_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
        drot[idx_base + 32u * j] = half(w[j] * 0.08838834764831845f);
    }
}

struct Hy4Exl3ExpertDesc {
    const device uchar *trellis;
    const device ushort *su;
    const device ushort *sv;
    const device half *bias;
    ulong tile_k_stride;
    ulong tile_n_stride;
    uint halves;
    uint codebook;
    uint su_signs;
    uint sv_signs;
    uint has_bias;
    uint reserved;
};
static_assert(sizeof(Hy4Exl3ExpertDesc) == 72, "Hy4Exl3ExpertDesc ABI mismatch");

struct Hy4Exl3RoutedCombineArgs {
    uint rows;
    uint width;
    uint picks;
    uint experts;
    uint up_su_signs;
    uint write_rot;
    uint pad0;
    uint pad1;
};

// 8-warp fused routed down rotate_out + weighted sum across picks (supports picks=16) + optional w.up rotate_in.
[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_hy4_exl3_routed_combine_prerotate(
    const device float *dn_sums [[buffer(0)]],
    const device uint *picks [[buffer(1)]],
    const device float *wts [[buffer(2)]],
    const device Hy4Exl3ExpertDesc *down_desc [[buffer(3)]],
    const device ushort *up_su [[buffer(4)]],
    device bfloat *weighted_out [[buffer(5)]],
    device half *up_rot_out [[buffer(6)]],
    constant Hy4Exl3RoutedCombineArgs &a [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    const uint row = tg.y;
    const uint base = tg.x * 128u;
    if (row >= a.rows || base >= a.width) return;

    float local_sum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    const ulong id_base = ulong(row) * a.picks;
    for (uint p = sg; p < a.picks; p += 8u) {
        const uint ex = picks[id_base + p];
        if (ex >= a.experts) continue;
        const float wt = wts[id_base + p];
        const device Hy4Exl3ExpertDesc *dd = down_desc + ex;
        const ulong s_base = (id_base + p) * a.width + base + lane;
        float v[4];
        TF_HY4_UNROLL
        for (uint j = 0u; j < 4u; ++j) v[j] = dn_sums[s_base + 32u * j];
        tf_hy4_hadamard128(v, lane);
        TF_HY4_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
            const uint col = base + lane + 32u * j;
            float out = (v[j] * 0.08838834764831845f) * tf_hy4_scale(dd->sv, col, dd->sv_signs);
            if (dd->has_bias != 0u) out += float(dd->bias[col]);
            local_sum[j] = fma(wt, out, local_sum[j]);
        }
    }

    threadgroup float tmp[8][128];
    TF_HY4_UNROLL
    for (uint j = 0u; j < 4u; ++j) tmp[sg][lane + 32u * j] = local_sum[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;

    float w[4];
    const ulong row_base = ulong(row) * a.width + base + lane;
    TF_HY4_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
        const uint c = lane + 32u * j;
        float s = ((tmp[0][c] + tmp[1][c]) + (tmp[2][c] + tmp[3][c])) +
                  ((tmp[4][c] + tmp[5][c]) + (tmp[6][c] + tmp[7][c]));
        const bfloat bv = bfloat(s);
        if (a.write_rot != 0u) {
            w[j] = float(bv) * tf_hy4_scale(up_su, base + c, a.up_su_signs);
        } else {
            weighted_out[row_base + 32u * j] = bv;
        }
    }
    if (a.write_rot != 0u) {
        tf_hy4_hadamard128(w, lane);
        TF_HY4_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
            up_rot_out[row_base + 32u * j] = half(w[j] * 0.08838834764831845f);
        }
    }
}

struct Hy4Exl3MoeSwigluBfArgs {
    uint cap_slots;
    uint expert_width;
    uint num_experts;
    float limit;
};

// Unweighted clamped SwiGLU (no act_quant, exact Hy4 routed math) + down rotate_in from p32_rot BF16 gate/up outputs.
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_hy4_exl3_moe_swiglu_prerot_bf(
    const device bfloat *gate_out [[buffer(0)]],
    const device bfloat *up_out [[buffer(1)]],
    const device uint *slice_picks [[buffer(2)]],
    const device Hy4Exl3ExpertDesc *down_desc [[buffer(3)]],
    device half *x_rot_down [[buffer(4)]],
    constant Hy4Exl3MoeSwigluBfArgs &a [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    const uint li = tg.y;
    const uint base = (tg.x * 4u + sg) * 128u;
    if (li >= a.cap_slots || base >= a.expert_width) return;
    const uint ex = slice_picks[li];
    if (ex >= a.num_experts) return;
    const device Hy4Exl3ExpertDesc *dd = down_desc + ex;
    const float lim = (a.limit > 0.0f) ? a.limit : 10.0f;
    const ulong row_base = ulong(li) * a.expert_width + base + lane;
    float v[4];
    TF_HY4_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
        const uint col = base + lane + 32u * j;
        const float gf = float(gate_out[row_base + 32u * j]);
        const float uf = float(up_out[row_base + 32u * j]);
        const float g = gf != gf ? gf : clamp(gf, -INFINITY, lim);
        const float u = uf != uf ? uf : clamp(uf, -lim, lim);
        const float s = (g / (1.0f + precise::exp(-g))) * u;
        v[j] = float(bfloat(s)) * tf_hy4_scale(dd->su, col, dd->su_signs);
    }
    tf_hy4_hadamard128(v, lane);
    TF_HY4_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
        x_rot_down[row_base + 32u * j] = half(v[j] * 0.08838834764831845f);
    }
}

struct Hy4Exl3EoutCombineArgs {
    uint rows;
    uint width;
    uint picks;
    uint pad0;
};

// Weighted FP32 combine of p32_rot scattered BF16 expert outputs [rows*picks, width] -> BF16 [rows, width].
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_hy4_exl3_eout_combine(
    const device bfloat *eout [[buffer(0)]],
    const device float *wts [[buffer(1)]],
    device bfloat *weighted_out [[buffer(2)]],
    constant Hy4Exl3EoutCombineArgs &a [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x;
    const uint row = gid.y;
    if (col >= a.width || row >= a.rows) return;
    const ulong base = ulong(row) * a.picks;
    float sum = 0.0f;
    for (uint p = 0u; p < a.picks; ++p) {
        sum = fma(wts[base + p], float(eout[(base + p) * a.width + col]), sum);
    }
    weighted_out[ulong(row) * a.width + col] = bfloat(sum);
}

struct Hy4Bf16GemvArgs {
    uint rows;
    uint n;
    uint k;
    uint pad0;
};

// 4-warp bfloat4 GEMV (1 output row per 128-thread TG, splits K across 128 lanes) for narrow-N BF16 linears.
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_hy4_bf16_gemv_vec(
    const device bfloat *X [[buffer(0)]],
    const device bfloat *W [[buffer(1)]],
    device bfloat *Y [[buffer(2)]],
    constant Hy4Bf16GemvArgs &a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint col = tg.x;
    const uint row = tg.y;
    if (col >= a.n || row >= a.rows) return;
    const uint k4 = a.k >> 2u;
    const device bfloat4 *xv = reinterpret_cast<const device bfloat4 *>(X + ulong(row) * a.k);
    const device bfloat4 *wv = reinterpret_cast<const device bfloat4 *>(W + ulong(col) * a.k);
    float acc = 0.0f;
    for (uint i = tid; i < k4; i += 128u) {
        const bfloat4 x4 = xv[i];
        const bfloat4 w4 = wv[i];
        acc = fma(float(x4.x), float(w4.x), acc);
        acc = fma(float(x4.y), float(w4.y), acc);
        acc = fma(float(x4.z), float(w4.z), acc);
        acc = fma(float(x4.w), float(w4.w), acc);
    }
    acc = simd_sum(acc);
    threadgroup float parts[4];
    if (lane == 0u) parts[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        Y[ulong(row) * a.n + col] = bfloat((parts[0] + parts[1]) + (parts[2] + parts[3]));
    }
}
