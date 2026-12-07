#include <metal_stdlib>
using namespace metal;

struct Qwen4MtpNormArgs {
    uint rows;
    uint width;
    float eps;
};

struct Qwen4MtpAddArgs {
    uint rows;
    uint hidden;
    uint streams;
};

struct Qwen4MtpArgmaxArgs {
    uint vocab;
};

// RMSNorm over one row of width W using pre-centered F32 gamma weights, writing BF16.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_mtp_rmsnorm(
    const device bfloat* x [[buffer(0)]],
    const device float* gamma [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant Qwen4MtpNormArgs& a [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= a.rows) return;
    const device bfloat* xr = x + ulong(row) * a.width;
    device bfloat* yr = out + ulong(row) * a.width;
    float ss = 0.0f;
    for (uint i = tid; i < a.width; i += 256u) {
        const float v = float(xr[i]);
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    threadgroup float parts[8];
    if (lane == 0u) parts[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    if (sg == 0u) {
        const float p = (lane < 8u) ? parts[lane] : 0.0f;
        total = simd_sum(p);
        if (lane == 0u) parts[0] = rsqrt(total / float(a.width) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rinv = parts[0];
    for (uint i = tid; i < a.width; i += 256u) {
        yr[i] = bfloat(float(xr[i]) * rinv * gamma[i]);
    }
}

// Broadcasts emb_branch [rows, hidden] into all streams of hid_branch [rows, streams * hidden].
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_mtp_add_streams(
    const device bfloat* emb [[buffer(0)]],
    const device bfloat* hid [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant Qwen4MtpAddArgs& a [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint wide = a.hidden * a.streams;
    const uint col = gid.x;
    const uint row = gid.y;
    if (row >= a.rows || col >= wide) return;
    const uint d = col % a.hidden;
    const float e = float(emb[ulong(row) * a.hidden + d]);
    const float h = float(hid[ulong(row) * wide + col]);
    out[ulong(row) * wide + col] = bfloat(h + e);
}

// Two-stage greedy argmax + exact softmax confidence over one BF16 logit row [vocab].
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_mtp_argmax_part(
    const device bfloat* logits [[buffer(0)]],
    device float* part_max [[buffer(1)]],
    device uint* part_idx [[buffer(2)]],
    device float* part_sum [[buffer(3)]],
    constant Qwen4MtpArgmaxArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint stride = 256u * 256u;
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = tg * 256u + tid; i < a.vocab; i += stride) {
        const float v = float(logits[i]);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    for (ushort d = 16u; d > 0u; d >>= 1u) {
        const float ov = simd_shuffle_down(best_v, d);
        const uint oi = simd_shuffle_down(best_i, d);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    threadgroup float sm[8];
    threadgroup uint si[8];
    if (lane == 0u) {
        sm[sg] = best_v;
        si[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sm[lane] : -INFINITY;
        uint idx = (lane < 8u) ? si[lane] : 0xFFFFFFFFu;
        for (ushort d = 4u; d > 0u; d >>= 1u) {
            const float ov = simd_shuffle_down(v, d);
            const uint oi = simd_shuffle_down(idx, d);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0u) {
            sm[0] = v;
            si[0] = idx;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mx = sm[0];
    float sum_e = 0.0f;
    for (uint i = tg * 256u + tid; i < a.vocab; i += stride) {
        sum_e += exp(float(logits[i]) - mx);
    }
    sum_e = simd_sum(sum_e);
    if (lane == 0u) sm[sg] = sum_e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float p = (lane < 8u) ? sm[lane] : 0.0f;
        const float tot = simd_sum(p);
        if (lane == 0u) {
            part_max[tg] = mx;
            part_idx[tg] = si[0];
            part_sum[tg] = tot;
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_mtp_argmax_final(
    const device float* part_max [[buffer(0)]],
    const device uint* part_idx [[buffer(1)]],
    const device float* part_sum [[buffer(2)]],
    device uint* out_tok [[buffer(3)]],
    device float* out_prob [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    float best_v = part_max[tid];
    uint best_i = part_idx[tid];
    const float my_max = best_v;
    const float my_sum = part_sum[tid];
    for (ushort d = 16u; d > 0u; d >>= 1u) {
        const float ov = simd_shuffle_down(best_v, d);
        const uint oi = simd_shuffle_down(best_i, d);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    threadgroup float sm[8];
    threadgroup uint si[8];
    if (lane == 0u) {
        sm[sg] = best_v;
        si[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sm[lane] : -INFINITY;
        uint idx = (lane < 8u) ? si[lane] : 0xFFFFFFFFu;
        for (ushort d = 4u; d > 0u; d >>= 1u) {
            const float ov = simd_shuffle_down(v, d);
            const uint oi = simd_shuffle_down(idx, d);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0u) {
            sm[0] = v;
            si[0] = idx;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gmax = sm[0];
    float s = my_sum * exp(my_max - gmax);
    s = simd_sum(s);
    if (lane == 0u) sm[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float p = (lane < 8u) ? sm[lane] : 0.0f;
        const float tot = simd_sum(p);
        if (lane == 0u) {
            out_tok[0] = si[0];
            out_prob[0] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
        }
    }
}
