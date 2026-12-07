// Qwen4 causal DFlash2 block-diffusion drafter Metal kernels (SGLang DFlash2DraftModel).
#include <metal_stdlib>
using namespace metal;

struct Q4DfNormArgs { uint rows, width, add; float eps; };

// Qwen3 RMSNorm: optional in-place residual add R = bf16(R + Y), then X = bf16(W * bf16(R * rsqrt(mean(R^2) + eps))).
[[kernel, max_total_threads_per_threadgroup(256)]] void q4_df_norm(
    device bfloat* resid [[buffer(0)]],
    const device bfloat* y [[buffer(1)]],
    const device bfloat* w [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant Q4DfNormArgs& a [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= a.rows) return;
    device bfloat* rr = resid + ulong(row) * a.width;
    const device bfloat* yr = y + ulong(row) * a.width;
    device bfloat* xr = out + ulong(row) * a.width;
    float sum = 0.0f;
    for (uint i = lid; i < a.width; i += 256u) {
        float v = float(rr[i]);
        if (a.add != 0u) {
            v = float(bfloat(v + float(yr[i])));
            rr[i] = bfloat(v);
        }
        sum = fma(v, v, sum);
    }
    threadgroup float part[8];
    const float s = simd_sum(sum);
    if (lane == 0u) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint k = 0u; k < 8u; ++k) total += part[k];
    const float inv = precise::rsqrt(total / float(a.width) + a.eps);
    for (uint i = lid; i < a.width; i += 256u) {
        const float n = float(bfloat(float(rr[i]) * inv));
        xr[i] = bfloat(float(w[i]) * n);
    }
}

struct Q4DfPrepArgs { uint rows, heads, kv_heads, pos0, ring; float eps, theta; };

// Per-head Q/K RMSNorm (dim=128) + NeoX RoPE (full 128) and ring cache write for K/V.
[[kernel, max_total_threads_per_threadgroup(32)]] void q4_df_prep(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* k_in [[buffer(1)]],
    const device bfloat* v_in [[buffer(2)]],
    const device bfloat* qw [[buffer(3)]],
    const device bfloat* kw [[buffer(4)]],
    device bfloat* q_out [[buffer(5)]],
    device bfloat* k_ring [[buffer(6)]],
    device bfloat* v_ring [[buffer(7)]],
    constant Q4DfPrepArgs& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint unit = tg.x, row = tg.y;
    if (unit >= a.heads + a.kv_heads || row >= a.rows) return;
    const bool is_q = unit < a.heads;
    const uint head = is_q ? unit : unit - a.heads;
    const device bfloat* src = is_q
        ? q_in + (ulong(row) * a.heads + head) * 128u
        : k_in + (ulong(row) * a.kv_heads + head) * 128u;
    const device bfloat* w = is_q ? qw : kw;
    const uint p = a.pos0 + row;
    const ulong slot = ulong(p % a.ring);
    device bfloat* dst = is_q
        ? q_out + (ulong(row) * a.heads + head) * 128u
        : k_ring + (slot * a.kv_heads + head) * 128u;
    float v[4];
    float sum = 0.0f;
    for (uint j = 0u; j < 4u; ++j) {
        v[j] = float(src[lane + 32u * j]);
        sum = fma(v[j], v[j], sum);
    }
    const float inv = precise::rsqrt(simd_sum(sum) / 128.0f + a.eps);
    threadgroup float nrm[128];
    for (uint j = 0u; j < 4u; ++j) {
        nrm[lane + 32u * j] = float(bfloat(float(w[lane + 32u * j]) * float(bfloat(v[j] * inv))));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0u; j < 4u; ++j) {
        const uint d = lane + 32u * j;
        const uint i = d & 63u;
        const float angle = float(p) * (1.0f / precise::pow(a.theta, float(2u * i) / 128.0f));
        const float c = float(bfloat(precise::cos(angle)));
        const float s = float(bfloat(precise::sin(angle)));
        const float rot = d < 64u ? -nrm[d + 64u] : nrm[d - 64u];
        dst[d] = bfloat(float(bfloat(nrm[d] * c)) + float(bfloat(rot * s)));
    }
    if (is_q) return;
    const device bfloat* vs = v_in + (ulong(row) * a.kv_heads + head) * 128u;
    device bfloat* vd = v_ring + (slot * a.kv_heads + head) * 128u;
    for (uint j = 0u; j < 4u; ++j) vd[lane + 32u * j] = vs[lane + 32u * j];
}

struct Q4DfAttnArgs { uint rows, heads, kv_heads, pos0, from_pos, window, ring, causal; float scale; };

// Sliding-window GQA attention (causal or bidirectional) over ring cache (4 simdgroups split keys per head/row).
[[kernel, max_total_threads_per_threadgroup(128)]] void q4_df_attn(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k_ring [[buffer(1)]],
    const device bfloat* v_ring [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant Q4DfAttnArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint head = tg.x, row = tg.y;
    if (head >= a.heads || row >= a.rows) return;
    const uint kv_head = head / (a.heads / a.kv_heads);
    const uint q_pos = a.pos0 + row;
    const uint win_lo = (q_pos + 1u > a.window) ? (q_pos + 1u - a.window) : 0u;
    const uint lo = max(a.from_pos, win_lo);
    const uint hi = (a.causal != 0u) ? (q_pos + 1u) : (a.pos0 + a.rows);
    const device bfloat* qr = q + (ulong(row) * a.heads + head) * 128u;
    float qv[4];
    for (uint j = 0u; j < 4u; ++j) qv[j] = float(qr[lane + 32u * j]);
    float m = -INFINITY;
    float l = 0.0f;
    float o[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint kp = lo + sg; kp < hi; kp += 4u) {
        const ulong slot = ulong(kp % a.ring);
        const device bfloat* kr = k_ring + (slot * a.kv_heads + kv_head) * 128u;
        const device bfloat* vr = v_ring + (slot * a.kv_heads + kv_head) * 128u;
        float dot = 0.0f;
        for (uint j = 0u; j < 4u; ++j) dot = fma(qv[j], float(kr[lane + 32u * j]), dot);
        const float score = simd_sum(dot) * a.scale;
        const float m_new = max(m, score);
        const float alpha = (m == -INFINITY) ? 0.0f : precise::exp(m - m_new);
        const float w = precise::exp(score - m_new);
        l = l * alpha + w;
        for (uint j = 0u; j < 4u; ++j) o[j] = fma(w, float(vr[lane + 32u * j]), o[j] * alpha);
        m = m_new;
    }
    threadgroup float sm[4];
    threadgroup float sl[4];
    threadgroup float so[4][128];
    if (lane == 0u) { sm[sg] = m; sl[sg] = l; }
    for (uint j = 0u; j < 4u; ++j) so[sg][lane + 32u * j] = o[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;
    float gm = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
    float gl = 0.0f;
    float go[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint s = 0u; s < 4u; ++s) {
        if (sl[s] > 0.0f) {
            const float sc = precise::exp(sm[s] - gm);
            gl += sl[s] * sc;
            for (uint j = 0u; j < 4u; ++j) go[j] = fma(so[s][lane + 32u * j], sc, go[j]);
        }
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    device bfloat* dst = out + (ulong(row) * a.heads + head) * 128u;
    for (uint j = 0u; j < 4u; ++j) dst[lane + 32u * j] = bfloat(go[j] * inv_l);
}

struct Q4DfConvArgs { uint rows, width, block, groups, side; };

// Grouped two-tap block convolution: Y = bf16(bf16(c0 * X[r]) + bf16(c1 * X[r - 1])), c_t = base + delta by group.
[[kernel, max_total_threads_per_threadgroup(256)]] void q4_df_conv(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* dyn [[buffer(1)]],
    const device bfloat* base [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant Q4DfConvArgs& a [[buffer(4)]],
    uint2 p [[thread_position_in_grid]]
) {
    if (p.x >= a.width || p.y >= a.rows) return;
    const uint ch = p.x, r = p.y, g = ch / (a.width / a.groups);
    const device bfloat* d = dyn + ulong(r) * 4u * a.groups + ulong(a.side) * 2u * a.groups;
    const float c0 = float(bfloat(float(base[ulong(a.side * 2u) * a.width + ch]) + float(d[g])));
    const float c1 = float(bfloat(float(base[ulong(a.side * 2u + 1u) * a.width + ch]) + float(d[a.groups + g])));
    float acc = float(bfloat(c0 * float(x[ulong(r) * a.width + ch])));
    if ((r % a.block) >= 1u) {
        acc = float(bfloat(acc + float(bfloat(c1 * float(x[ulong(r - 1u) * a.width + ch])))));
    }
    y[ulong(r) * a.width + ch] = bfloat(acc);
}

struct Q4DfSiluArgs { uint rows, width; };

// Separate gate/up SwiGLU: bf16(bf16(silu(g)) * u).
[[kernel, max_total_threads_per_threadgroup(256)]] void q4_df_silu(
    const device bfloat* gate [[buffer(0)]],
    const device bfloat* up [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant Q4DfSiluArgs& a [[buffer(3)]],
    uint2 p [[thread_position_in_grid]]
) {
    if (p.x >= a.width || p.y >= a.rows) return;
    const ulong at = ulong(p.y) * a.width + p.x;
    const float g = float(gate[at]);
    const float e = precise::exp(-fabs(g));
    const float s = (g < 0.0f ? e : 1.0f) / (1.0f + e);
    out[at] = bfloat(float(bfloat(g * s)) * float(up[at]));
}

struct Q4DfTopkArgs { uint n, stride, chunks, top_k, from_ids; };

inline bool q4_df_better(float av, uint ai, float bv, uint bi) {
    return av > bv || (av == bv && ai < bi);
}

// Fast 2-pass top-k (k <= 32) over chunks of 2048 elements (256 threads x 8 elements/thread).
[[kernel, max_total_threads_per_threadgroup(256)]] void q4_df_topk(
    const device bfloat* logits [[buffer(0)]],
    const device float* v_in [[buffer(1)]],
    const device uint* i_in [[buffer(2)]],
    device float* v_out [[buffer(3)]],
    device uint* i_out [[buffer(4)]],
    constant Q4DfTopkArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint chunk = tg.x, row = tg.y;
    float lv[8];
    uint li[8];
    for (uint j = 0u; j < 8u; ++j) {
        const uint at = chunk * 2048u + lid + j * 256u;
        if (at < a.n) {
            const ulong src = ulong(row) * a.stride + at;
            lv[j] = a.from_ids ? v_in[src] : float(logits[src]);
            li[j] = a.from_ids ? i_in[src] : at;
        } else {
            lv[j] = -INFINITY;
            li[j] = 0xffffffffu;
        }
    }
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    threadgroup float win_v;
    threadgroup uint win_i;
    for (uint r = 0u; r < a.top_k; ++r) {
        float bv = lv[0];
        uint bi = li[0];
        uint bj = 0u;
        for (uint j = 1u; j < 8u; ++j) {
            if (q4_df_better(lv[j], li[j], bv, bi)) { bv = lv[j]; bi = li[j]; bj = j; }
        }
        for (uint off = 16u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_xor(bv, ushort(off));
            const uint oi = simd_shuffle_xor(bi, ushort(off));
            if (q4_df_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { sg_v[sg] = bv; sg_i[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid == 0u) {
            float mv = sg_v[0];
            uint mi = sg_i[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (q4_df_better(sg_v[s], sg_i[s], mv, mi)) { mv = sg_v[s]; mi = sg_i[s]; }
            }
            win_v = mv;
            win_i = mi;
            const ulong dst = (ulong(row) * a.chunks + chunk) * a.top_k + r;
            v_out[dst] = mv;
            i_out[dst] = mi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (li[bj] == win_i) { lv[bj] = -INFINITY; li[bj] = 0xffffffffu; }
    }
}

struct Q4DfWalkArgs { uint slots, rank, top_k, vocab; };

// CandidateSelector greedy walk: slot e scores c after prev via unary[e][c] + dot(bf16(A[prev]*H[e]), B[c]).
[[kernel, max_total_threads_per_threadgroup(256)]] void q4_df_walk(
    const device float* uv [[buffer(0)]],
    const device uint* ui [[buffer(1)]],
    const device bfloat* hid [[buffer(2)]],
    const device bfloat* pred [[buffer(3)]],
    const device bfloat* succ [[buffer(4)]],
    device uint* seq [[buffer(5)]],
    constant Q4DfWalkArgs& a [[buffer(6)]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float part[8][32];
    threadgroup uint prev;
    if (lid == 0u) prev = seq[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = 0u; e < a.slots; ++e) {
        const float ah = float(bfloat(float(pred[ulong(prev) * a.rank + lid]) * float(hid[ulong(e) * a.rank + lid])));
        for (uint c = 0u; c < a.top_k; ++c) {
            const uint cand = ui[e * a.top_k + c];
            const float s = simd_sum(ah * float(succ[ulong(min(cand, a.vocab - 1u)) * a.rank + lid]));
            if (lane == 0u) part[sg][c] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid == 0u) {
            float best = -INFINITY;
            uint bi = 0u;
            for (uint c = 0u; c < a.top_k; ++c) {
                float s = uv[e * a.top_k + c];
                for (uint k = 0u; k < (a.rank >> 5); ++k) s += part[k][c];
                if (ui[e * a.top_k + c] < a.vocab && s > best) { best = s; bi = c; }
            }
            prev = ui[e * a.top_k + bi];
            seq[1u + e] = prev;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
