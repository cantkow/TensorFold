// Hy4-flash SigLIP2 vision tower and iHC 4-stream splice kernels for Metal.
// Matches zig/src/families/hy4_flash/fp8/vision.zig per-op BF16 rounding with FP32 GEMM accumulation.
#include <metal_stdlib>
using namespace metal;

inline float hy4_vit_rnd(float v) { return float(bfloat(v)); }

// Abramowitz and Stegun 7.1.26 erf approximation (|err| < 1.5e-7, well inside BF16 precision).
inline float hy4_vit_erf(float x) {
    const float a = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * a);
    const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    const float e = 1.0f - poly * metal::precise::exp(-a * a);
    return x < 0.0f ? -e : e;
}

struct Hy4VitRowArgs {
    uint rows;
    uint d;
    uint extra;
    float eps;
};

struct Hy4VitQkvArgs {
    uint rows;
    uint heads;
    uint hd;
    uint pad;
};

struct Hy4VitAttnArgs {
    uint rows;
    uint heads;
    uint s0;
    uint n;
    float scale;
    uint pad;
};

struct Hy4VitGridArgs {
    uint a;
    uint b;
    uint c;
    uint pad;
};

struct Hy4VitGemmArgs {
    uint m;
    uint n;
    uint k;
    uint pad;
};

// Patch projection plus bias and 4-tap bilinear resampled 128x128 position embedding (CLS row excluded by caller).
[[max_total_threads_per_threadgroup(256)]]
kernel void hy4_vit_embed(
    const device float *acc [[buffer(0)]],
    const device bfloat *bias [[buffer(1)]],
    const device bfloat *pos [[buffer(2)]],
    const device int *idx [[buffer(3)]],
    const device float *wts [[buffer(4)]],
    device bfloat *out [[buffer(5)]],
    constant Hy4VitRowArgs &a [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]) {
    if (row >= a.rows) return;
    const uint d = a.d;
    const device int *ri = idx + ulong(row) * 4u;
    const device float *rw = wts + ulong(row) * 4u;
    const int i0 = ri[0], i1 = ri[1], i2 = ri[2], i3 = ri[3];
    const float w0 = rw[0], w1 = rw[1], w2 = rw[2], w3 = rw[3];
    const ulong base = ulong(row) * d;
    for (uint c = tid; c < d; c += tpg) {
        const float h = hy4_vit_rnd(acc[base + c] + float(bias[c]));
        const float p = float(pos[ulong(i0) * d + c]) * w0 +
                        float(pos[ulong(i1) * d + c]) * w1 +
                        float(pos[ulong(i2) * d + c]) * w2 +
                        float(pos[ulong(i3) * d + c]) * w3;
        out[base + c] = bfloat(h + hy4_vit_rnd(p));
    }
}

// LayerNorm over BF16 rows in FP32 (mean and biased variance), BF16 out.
[[max_total_threads_per_threadgroup(256)]]
kernel void hy4_vit_layernorm(
    const device bfloat *x [[buffer(0)]],
    const device bfloat *w [[buffer(1)]],
    const device bfloat *b [[buffer(2)]],
    device bfloat *y [[buffer(3)]],
    constant Hy4VitRowArgs &a [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (row >= a.rows) return;
    const uint d = a.d;
    const device bfloat *xr = x + ulong(row) * d;
    device bfloat *yr = y + ulong(row) * d;
    float s = 0.0f;
    for (uint i = tid; i < d; i += tpg) s += float(xr[i]);
    s = simd_sum(s);
    threadgroup float part[8];
    threadgroup float stat;
    const uint nsg = (tpg + 31u) >> 5u;
    if (lane == 0u) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint k = 0u; k < nsg; ++k) tot += part[k];
        stat = tot / float(d);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = stat;
    float v = 0.0f;
    for (uint i = tid; i < d; i += tpg) {
        const float diff = float(xr[i]) - mean;
        v += diff * diff;
    }
    v = simd_sum(v);
    if (lane == 0u) part[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint k = 0u; k < nsg; ++k) tot += part[k];
        stat = metal::precise::rsqrt(tot / float(d) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = stat;
    for (uint i = tid; i < d; i += tpg) {
        yr[i] = bfloat((float(xr[i]) - mean) * inv * float(w[i]) + float(b[i]));
    }
}

// QKV bias add and transpose: acc [rows, 3*D] f32 -> q, k, v [heads, rows, hd] bf16 (no 2D RoPE).
[[max_total_threads_per_threadgroup(128)]]
kernel void hy4_vit_qkv(
    const device float *acc [[buffer(0)]],
    const device bfloat *bias [[buffer(1)]],
    device bfloat *q [[buffer(2)]],
    device bfloat *k [[buffer(3)]],
    device bfloat *v [[buffer(4)]],
    constant Hy4VitQkvArgs &a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tpg [[threads_per_threadgroup]]) {
    const uint r = tg.x, h = tg.y;
    if (r >= a.rows || h >= a.heads) return;
    const uint D = a.heads * a.hd;
    const device float *ar = acc + ulong(r) * (3u * D);
    const ulong o = (ulong(h) * a.rows + r) * a.hd;
    for (uint j = tid; j < a.hd; j += tpg.x) {
        const uint c = h * a.hd + j;
        q[o + j] = bfloat(ar[c] + float(bias[c]));
        k[o + j] = bfloat(ar[D + c] + float(bias[D + c]));
        v[o + j] = bfloat(ar[2u * D + c] + float(bias[2u * D + c]));
    }
}

// Bidirectional tiled online-softmax attention for hd=72 over per-image span [s0, s0 + n).
[[max_total_threads_per_threadgroup(64)]]
kernel void hy4_vit_attention72(
    const device bfloat *q [[buffer(0)]],
    const device bfloat *k [[buffer(1)]],
    const device bfloat *v [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant Hy4VitAttnArgs &a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint BQ = 64u;
    constexpr uint BK = 32u;
    constexpr uint HD = 72u;
    constexpr uint HD4 = HD / 4u; // 18

    const uint head = tg.y;
    const uint qi = tg.x * BQ + tid;
    const bool live = (qi < a.n);
    const ulong h_off = ulong(head) * a.rows * HD;

    bfloat4 qr[HD4];
    float acc[HD];
    if (live) {
        const device bfloat4 *qp = reinterpret_cast<const device bfloat4 *>(q + h_off + ulong(a.s0 + qi) * HD);
        for (uint d4 = 0u; d4 < HD4; ++d4) qr[d4] = qp[d4];
    }
    for (uint d = 0u; d < HD; ++d) acc[d] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    threadgroup bfloat4 ks[BK][HD4];
    threadgroup bfloat4 vs[BK][HD4];

    for (uint k0 = 0u; k0 < a.n; k0 += BK) {
        const uint count = min(BK, a.n - k0);
        const uint total4 = count * HD4;
        for (uint i = tid; i < total4; i += BQ) {
            const uint kr = i / HD4;
            const uint d4 = i - kr * HD4;
            const ulong src = h_off + ulong(a.s0 + k0 + kr) * HD + d4 * 4u;
            ks[kr][d4] = *reinterpret_cast<const device bfloat4 *>(k + src);
            vs[kr][d4] = *reinterpret_cast<const device bfloat4 *>(v + src);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live) {
            for (uint kr = 0u; kr < count; ++kr) {
                float4 dot4 = float4(0.0f);
                for (uint d4 = 0u; d4 < HD4; ++d4) {
                    dot4 = fma(float4(qr[d4]), float4(ks[kr][d4]), dot4);
                }
                const float s = ((dot4.x + dot4.y) + (dot4.z + dot4.w)) * a.scale;
                const float mn = fmax(m, s);
                const float corr = metal::precise::exp(m - mn);
                const float p = metal::precise::exp(s - mn);
                l = l * corr + p;
                for (uint d4 = 0u; d4 < HD4; ++d4) {
                    const float4 vv = float4(vs[kr][d4]);
                    const uint d = d4 * 4u;
                    acc[d + 0u] = fma(p, vv.x, acc[d + 0u] * corr);
                    acc[d + 1u] = fma(p, vv.y, acc[d + 1u] * corr);
                    acc[d + 2u] = fma(p, vv.z, acc[d + 2u] * corr);
                    acc[d + 3u] = fma(p, vv.w, acc[d + 3u] * corr);
                }
                m = mn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!live) return;
    const float il = 1.0f / l;
    device bfloat *op = out + ulong(a.s0 + qi) * (a.heads * HD) + head * HD;
    for (uint d = 0u; d < HD; ++d) op[d] = bfloat(acc[d] * il);
}

// Exact GELU (erf form): y = gelu(bf16(acc + bias)), zeroing padded tail [extra, d).
[[max_total_threads_per_threadgroup(256)]]
kernel void hy4_vit_bias_gelu(
    const device float *acc [[buffer(0)]],
    const device bfloat *bias [[buffer(1)]],
    device bfloat *y [[buffer(2)]],
    constant Hy4VitRowArgs &a [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]) {
    if (row >= a.rows) return;
    const ulong base = ulong(row) * a.d;
    for (uint i = tid; i < a.d; i += tpg) {
        if (i >= a.extra) {
            y[base + i] = bfloat(0.0f);
            continue;
        }
        const float x = hy4_vit_rnd(acc[base + i] + float(bias[i]));
        y[base + i] = bfloat(0.5f * x * (1.0f + hy4_vit_erf(x * 0.70710678118654752f)));
    }
}

// Residual add in BF16: x = bf16(x + bf16(acc + bias)).
[[max_total_threads_per_threadgroup(256)]]
kernel void hy4_vit_bias_residual(
    const device float *acc [[buffer(0)]],
    const device bfloat *bias [[buffer(1)]],
    device bfloat *x [[buffer(2)]],
    constant Hy4VitRowArgs &a [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]) {
    if (row >= a.rows) return;
    const ulong base = ulong(row) * a.d;
    for (uint i = tid; i < a.d; i += tpg) {
        const float y = hy4_vit_rnd(acc[base + i] + float(bias[i]));
        x[base + i] = bfloat(float(x[base + i]) + y);
    }
}

// Cast with bias: y = bf16(acc + bias).
[[max_total_threads_per_threadgroup(256)]]
kernel void hy4_vit_bias_cast(
    const device float *acc [[buffer(0)]],
    const device bfloat *bias [[buffer(1)]],
    device bfloat *y [[buffer(2)]],
    constant Hy4VitRowArgs &a [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]) {
    if (row >= a.rows) return;
    const ulong base = ulong(row) * a.d;
    for (uint i = tid; i < a.d; i += tpg) {
        y[base + i] = bfloat(acc[base + i] + float(bias[i]));
    }
}

// PatchMerger RMSNorm with rounded intermediate: y = bf16(w * bf16(x * inv)).
[[max_total_threads_per_threadgroup(256)]]
kernel void hy4_vit_rmsnorm(
    const device bfloat *x [[buffer(0)]],
    const device bfloat *w [[buffer(1)]],
    device bfloat *y [[buffer(2)]],
    constant Hy4VitRowArgs &a [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (row >= a.rows) return;
    const uint d = a.d;
    const device bfloat *xr = x + ulong(row) * d;
    device bfloat *yr = y + ulong(row) * d;
    float sq = 0.0f;
    for (uint i = tid; i < d; i += tpg) {
        const float v = float(xr[i]);
        sq += v * v;
    }
    sq = simd_sum(sq);
    threadgroup float part[8];
    threadgroup float stat;
    const uint nsg = (tpg + 31u) >> 5u;
    if (lane == 0u) part[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint k = 0u; k < nsg; ++k) tot += part[k];
        stat = metal::precise::rsqrt(tot / float(d) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = stat;
    for (uint i = tid; i < d; i += tpg) {
        yr[i] = bfloat(float(w[i]) * hy4_vit_rnd(float(xr[i]) * inv));
    }
}

// Gathers raster [gh, gw, d_u4] into 2x2 merged blocks [gh/2 * gw/2, 2, 2, d_u4].
[[max_total_threads_per_threadgroup(256)]]
kernel void hy4_vit_merge_gather(
    const device uint4 *src [[buffer(0)]],
    device uint4 *dst [[buffer(1)]],
    constant Hy4VitGridArgs &g [[buffer(2)]],
    uint idx [[thread_position_in_grid]]) {
    const uint gh = g.a, gw = g.b, d_u4 = g.c;
    const uint mh = gh >> 1u, mw = gw >> 1u;
    const uint total = mh * mw * 4u * d_u4;
    if (idx >= total) return;
    const uint c = idx % d_u4;
    const uint sub = (idx / d_u4) & 3u;
    const uint blk = idx / (4u * d_u4);
    const uint oh = blk / mw, ow = blk - oh * mw;
    const uint r = (oh * 2u + (sub >> 1u)) * gw + (ow * 2u + (sub & 1u));
    dst[idx] = src[ulong(r) * d_u4 + c];
}

// Appends image_newline [out_u4] after each merged row [mh, mw, out_u4] -> [mh, mw + 1, out_u4].
[[max_total_threads_per_threadgroup(256)]]
kernel void hy4_vit_append_newline(
    const device uint4 *merged [[buffer(0)]],
    const device uint4 *newline [[buffer(1)]],
    device uint4 *out [[buffer(2)]],
    constant Hy4VitGridArgs &g [[buffer(3)]],
    uint idx [[thread_position_in_grid]]) {
    const uint mh = g.a, mw = g.b, out_u4 = g.c;
    const uint out_w = mw + 1u;
    const uint total = mh * out_w * out_u4;
    if (idx >= total) return;
    const uint c = idx % out_u4;
    const uint tok = idx / out_u4;
    const uint oh = tok / out_w, ow = tok - oh * out_w;
    out[idx] = (ow < mw) ? merged[ulong(oh * mw + ow) * out_u4 + c] : newline[c];
}

// Splices encoded ViT features feat[src_idx[first + r]] across all 4 iHC streams of streams[r, 0..3].
[[max_total_threads_per_threadgroup(256)]]
kernel void hy4_vit_splice_streams(
    const device uint4 *feat [[buffer(0)]],
    const device int *src_idx [[buffer(1)]],
    device uint4 *streams [[buffer(2)]],
    constant Hy4VitGridArgs &g [[buffer(3)]],
    uint2 tid [[thread_position_in_grid]]) {
    const uint first = g.a, rows = g.b, hidden_u4 = g.c;
    const uint c = tid.x, r = tid.y;
    if (r >= rows || c >= hidden_u4) return;
    const int s = src_idx[first + r];
    if (s < 0) return;
    const uint4 v = feat[ulong(uint(s)) * hidden_u4 + c];
    const ulong base = ulong(r) * 4u * hidden_u4 + c;
    streams[base] = v;
    streams[base + hidden_u4] = v;
    streams[base + 2u * hidden_u4] = v;
    streams[base + 3u * hidden_u4] = v;
}

// Fallback tiled BF16 x BF16^T -> FP32 GEMM when Metal 4 NAX bf_gemm is unavailable.
[[max_total_threads_per_threadgroup(256)]]
kernel void hy4_vit_gemm_f32(
    const device bfloat *X [[buffer(0)]],
    const device bfloat *W [[buffer(1)]],
    device float *Y [[buffer(2)]],
    constant Hy4VitGemmArgs &a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 lt [[thread_position_in_threadgroup]]) {
    constexpr uint T = 16u;
    const uint r = tg.y * T + lt.y;
    const uint c = tg.x * T + lt.x;
    threadgroup bfloat xs[T][T];
    threadgroup bfloat ws[T][T];
    float acc = 0.0f;
    for (uint k0 = 0u; k0 < a.k; k0 += T) {
        xs[lt.y][lt.x] = (r < a.m && k0 + lt.x < a.k) ? X[ulong(r) * a.k + k0 + lt.x] : bfloat(0.0f);
        ws[lt.y][lt.x] = (c < a.n && k0 + lt.y < a.k) ? W[ulong(c) * a.k + k0 + lt.y] : bfloat(0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < T; ++i) acc = fma(float(xs[lt.y][i]), float(ws[i][lt.x]), acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (r < a.m && c < a.n) Y[ulong(r) * a.n + c] = acc;
}
