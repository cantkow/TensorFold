// Native Metal FITQ 2.0 2-pass tail-biting beam Viterbi tile encoder (codes 0..14, Metal 3.2/4.0).

#include <metal_stdlib>
using namespace metal;

struct Fitq2EncodeArgs {
    uint n_tiles, code_id, keep, pred_stride, write_q, tile_offset, pad0, pad1;
};

struct Fitq2CodeSpec {
    uint V, nsteps, L, kS, f_bits, fam, cmax, sc, delta, W_C, W;
    float centre;
    uint unit_bits;
};

constant uint kFitq2K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
constant uint kFitq2K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

// fam: 0=v16_lin, 1=v16_tern, 2=u4_v8, 3=q2_v8, 4=q2, 5=q3, 6=q4.
constant Fitq2CodeSpec kFitq2Codes[15] = {
    { 16u, 16u, 32u,  8u, 0u, 0u,  3u, 1u, 0u,  4u,  4u,   1.5f, 0x3F40BFF2u }, // 0: fq0p5
    { 16u, 16u, 32u, 12u, 0u, 1u,  2u, 1u, 0u,  6u,  6u,   1.0f, 0x3FA43882u }, // 1: fq0p75
    {  8u, 32u, 32u,  8u, 0u, 2u, 15u, 1u, 0u,  8u,  8u,   7.5f, 0x3E56958Au }, // 2: fq1
    {  8u, 32u, 32u, 10u, 0u, 3u, 30u, 1u, 0u, 10u, 10u,  15.0f, 0x3E18AD25u }, // 3: fq1p25
    {  8u, 32u, 32u, 12u, 0u, 3u, 30u, 1u, 0u, 12u, 12u,  15.0f, 0x3E19EED5u }, // 4: fq1p5
    {  4u, 64u, 32u,  7u, 0u, 4u, 30u, 1u, 0u, 14u, 14u,  15.0f, 0x3E24ED9Bu }, // 5: fq1p75
    {  4u, 64u, 32u,  8u, 0u, 5u, 45u, 1u, 0u, 16u, 16u,  22.5f, 0x3E004030u }, // 6: fq2
    {  4u, 64u, 32u, 10u, 0u, 5u, 45u, 1u, 0u, 20u, 20u,  22.5f, 0x3E05617Au }, // 7: fq2p5
    {  4u, 64u, 32u,  8u, 1u, 4u, 30u, 1u, 8u, 16u, 24u,  19.0f, 0x3E18A01Cu }, // 8: fq3
    {  4u, 64u, 24u,  6u, 2u, 4u, 30u, 1u, 4u, 12u, 28u,  21.0f, 0x3E14F4B8u }, // 9: fq3p5
    {  4u, 64u, 32u,  8u, 2u, 5u, 45u, 1u, 4u, 16u, 32u,  28.5f, 0x3DF62ACFu }, // 10: fq4
    {  4u, 64u, 32u, 10u, 2u, 5u, 45u, 1u, 4u, 20u, 36u,  28.5f, 0x3DFCE181u }, // 11: fq4p5
    {  4u, 64u, 32u,  8u, 3u, 5u, 45u, 4u, 7u, 16u, 40u, 114.5f, 0x3D073D59u }, // 12: fq5
    {  4u, 64u, 24u,  6u, 4u, 5u, 45u, 3u, 4u, 12u, 44u,  97.5f, 0x3D1DDC2Bu }, // 13: fq5p5
    {  4u, 64u, 32u,  8u, 4u, 6u, 60u, 3u, 4u, 16u, 48u, 120.0f, 0x3D116618u }, // 14: fq6
};

inline float fitq2_best_fine_err(
    float target, uint c, uint sc, uint delta, uint f_bits, float centre, float unit, thread uint& best_f
) {
    uint n_f = 1u << f_bits;
    float best = INFINITY;
    best_f = 0u;
    for (uint f = 0u; f < n_f; ++f) {
        float d = target - (float(sc * c + delta * f) - centre) * unit;
        float e = d * d;
        if (e < best) { best = e; best_f = f; }
    }
    return best;
}

inline float fitq2_eval_step_err(
    uint fam, uint pa_val, uint pb_val, uint sa, uint sb, const threadgroup float* err_buf
) {
    uint A = pa_val + sa;
    if (fam <= 2u || fam == 4u) {
        return err_buf[A & 0xFFu] + err_buf[256u + ((A >> 8) & 0xFFu)]
             + err_buf[512u + ((A >> 16) & 0xFFu)] + err_buf[768u + (A >> 24)];
    }
    uint B = pb_val + sb;
    if (fam == 3u) {
        uint c0 = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
        uint c1 = (B & 0x0F0F0F0Fu) + ((B >> 4) & 0x0F0F0F0Fu);
        return err_buf[c0 & 0xFFu] + err_buf[64u + ((c0 >> 8) & 0xFFu)]
             + err_buf[128u + ((c0 >> 16) & 0xFFu)] + err_buf[192u + (c0 >> 24)]
             + err_buf[256u + (c1 & 0xFFu)] + err_buf[320u + ((c1 >> 8) & 0xFFu)]
             + err_buf[384u + ((c1 >> 16) & 0xFFu)] + err_buf[448u + (c1 >> 24)];
    }
    uint c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
    if (fam == 6u) c += (B >> 4) & 0x0F0F0F0Fu;
    return err_buf[c & 0xFFu] + err_buf[64u + ((c >> 8) & 0xFFu)]
         + err_buf[128u + ((c >> 16) & 0xFFu)] + err_buf[192u + (c >> 24)];
}

inline uint fitq2_tg_prefix_sum_256(
    uint val, uint tid, threadgroup uint* sg_sums, thread uint& total_out
) {
    uint sg_id = tid >> 5, lane_id = tid & 31u;
    uint lane_excl = simd_prefix_exclusive_sum(val);
    if (lane_id == 31u) sg_sums[sg_id] = lane_excl + val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint s = (lane_id < 8u) ? sg_sums[lane_id] : 0u;
    uint ex = simd_prefix_exclusive_sum(s);
    total_out = simd_shuffle(ex + s, 7u);
    return simd_shuffle(ex, ushort(sg_id)) + lane_excl;
}

inline uint fitq2_tg_argmin_256(
    float val, uint idx, uint tid, threadgroup float* tg_c, threadgroup uint* tg_i, thread float& best_c
) {
    uint sg_id = tid >> 5, lane_id = tid & 31u;
    float sg_min = simd_min(val);
    uint sg_best = simd_min((val == sg_min) ? idx : 0xFFFFFFFFu);
    if (lane_id == 0u) { tg_c[sg_id] = sg_min; tg_i[sg_id] = sg_best; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float cv = (lane_id < 8u) ? tg_c[lane_id] : INFINITY;
    uint ci = (lane_id < 8u) ? tg_i[lane_id] : 0xFFFFFFFFu;
    best_c = simd_min(cv);
    return simd_min((cv == best_c) ? ci : 0xFFFFFFFFu);
}

template <uint R_LOCAL>
inline void fitq2_try_push(
    float cost, uint prev_state, uint p, uint sym, uint kS, uint mask_tail,
    thread float* loc_cost, thread uint* loc_state, thread uint* loc_meta,
    thread float& loc_worst, thread uint& loc_worst_idx
) {
    if (!(cost < loc_worst)) return;
    uint nt = ((prev_state << kS) | sym) & mask_tail;
    uint meta = (p << 16) | sym;
    uint dup = R_LOCAL;
    #pragma unroll
    for (uint j = 0u; j < R_LOCAL; ++j) if (loc_state[j] == nt) dup = j;
    uint target = (dup < R_LOCAL) ? dup : loc_worst_idx;
    bool do_write = (dup == R_LOCAL);
    if (dup < R_LOCAL) {
        #pragma unroll
        for (uint j = 0u; j < R_LOCAL; ++j) if (j == dup && cost < loc_cost[j]) do_write = true;
    }
    if (!do_write) return;
    float wv = -1.0f;
    uint wi = 0u;
    #pragma unroll
    for (uint j = 0u; j < R_LOCAL; ++j) {
        if (j == target) { loc_cost[j] = cost; loc_state[j] = nt; loc_meta[j] = meta; }
        if (loc_cost[j] > wv) { wv = loc_cost[j]; wi = j; }
    }
    loc_worst = wv;
    loc_worst_idx = wi;
}

template <uint K_MAX>
struct Fitq2TgMem {
    uint cur_state[K_MAX], pa[K_MAX], pb[K_MAX];
    float cur_cost[K_MAX], err_buf[1024], base_err[128], tg_best_cost[8];
    atomic_uint hist[512];
    uint sg_sums[8], sg_min[8], sg_max[8], sg_excl[8], tg_best_idx[8];
};

template <uint K_MAX>
inline void fitq2_write_cand(
    threadgroup Fitq2TgMem<K_MAX>& tg, device uint* pred_tile, uint pass, uint ti, uint t,
    uint nsteps, uint pred_stride, uint slot, uint st, float cost, uint meta
) {
    tg.cur_state[slot] = st;
    tg.cur_cost[slot] = cost;
    if (pass == 1u) pred_tile[t * pred_stride + slot] = meta;
    else if (ti >= nsteps) pred_tile[(ti - nsteps + 1u) * pred_stride + slot] = meta;
}

template <uint K_MAX, uint R_LOCAL>
inline void fitq2_encode_tiles_impl(
    device const float* x_in, device uint* streams_out, device float* q_out,
    device uint* pred_buf, device atomic_uint* status_out, constant Fitq2EncodeArgs& args,
    threadgroup Fitq2TgMem<K_MAX>& tg, uint tid, uint gid
) {
    if (gid >= args.n_tiles || args.code_id >= 15u) return;
    const Fitq2CodeSpec spec = kFitq2Codes[args.code_id];
    const uint nsteps = spec.nsteps, L = spec.L, kS = spec.kS, f_bits = spec.f_bits;
    const uint fam = spec.fam, cmax = spec.cmax, sc = spec.sc, delta = spec.delta;
    const uint W_C = spec.W_C, W = spec.W;
    const float centre = spec.centre, unit = as_type<float>(spec.unit_bits);
    const uint keep = min(args.keep, K_MAX);
    const uint tail_bits = L - kS, mask_tail = (1u << tail_bits) - 1u;
    const uint mask_overlap = (1u << (tail_bits - kS)) - 1u;
    const uint ring_bits = nsteps * kS, fix_start = ring_bits - tail_bits;
    const uint pred_stride = args.pred_stride;
    const bool uses_B = (fam == 3u || fam == 5u || fam == 6u);
    const uint sg_id = tid >> 5, lane_id = tid & 31u;

    const uint global_tile = args.tile_offset + gid;
    device const float* x_tile = x_in + size_t(global_tile) * 256u;
    device uint* tile_streams = streams_out + size_t(global_tile) * size_t(W);
    device float* tile_q = q_out + size_t(global_tile) * 256u;
    device uint* pred_tile = pred_buf + size_t(gid) * size_t(nsteps) * size_t(pred_stride);
    uint s_end = 0u;

    for (uint pass = 0u; pass < 2u; ++pass) {
        // Pass 0 uses a 64-wide warmup beam + 4 wrap-around steps to find a boundary-aware s_end.
        const uint step_keep = (pass == 0u) ? min(keep, 64u) : keep;
        const uint wrap_steps = (pass == 0u) ? min(nsteps, 4u) : 0u;
        if (tid == 0u) { tg.cur_state[0] = (pass == 0u) ? 0u : s_end; tg.cur_cost[0] = 0.0f; }
        uint active = 1u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ti = 0u; ti < nsteps + wrap_steps; ++ti) {
            const uint t = (ti < nsteps) ? ti : (ti - nsteps);
            const uint k0 = kFitq2K0[t & 3u], k1 = kFitq2K1[t & 3u];

            // 1. Precompute error lookup table in threadgroup SRAM for step t.
            if (fam <= 1u) {
                for (uint e = 0u; e < 4u; ++e) {
                    float sum_e = 0.0f;
                    for (uint qd = 0u; qd < 4u; ++qd) {
                        uint two = (tid >> (2u * qd)) & 3u;
                        uint c = (fam == 0u) ? two : ((two & 1u) + (two >> 1));
                        float d = x_tile[t * 16u + qd * 4u + e] - (float(c) - centre) * unit;
                        sum_e += d * d;
                    }
                    tg.err_buf[e * 256u + tid] = sum_e;
                }
            } else if (fam == 2u) {
                float v0 = (float(tid & 15u) - centre) * unit;
                float v1 = (float((tid >> 4) & 15u) - centre) * unit;
                for (uint e = 0u; e < 4u; ++e) {
                    float d0 = x_tile[t * 8u + e] - v0, d1 = x_tile[t * 8u + 4u + e] - v1;
                    tg.err_buf[e * 256u + tid] = d0 * d0 + d1 * d1;
                }
            } else if (fam == 4u) {
                uint v = tid >> 5, c = tid & 31u, df = 0u;
                if (v < 4u && c <= cmax) {
                    tg.base_err[v * 32u + c] = fitq2_best_fine_err(
                        x_tile[t * 4u + v], c, sc, delta, f_bits, centre, unit, df
                    );
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint cs = (tid & 15u) + (tid >> 4);
                for (uint e = 0u; e < 4u; ++e) tg.err_buf[e * 256u + tid] = tg.base_err[e * 32u + cs];
            } else if (fam == 3u) {
                uint v = tid >> 5, c = tid & 31u, df = 0u;
                if (v < 8u && c <= cmax) {
                    tg.err_buf[v * 64u + c] = fitq2_best_fine_err(
                        x_tile[t * 8u + v], c, sc, delta, f_bits, centre, unit, df
                    );
                }
            } else {
                uint v = tid >> 6, c = tid & 63u, df = 0u;
                if (v < 4u && c <= cmax) {
                    tg.err_buf[v * 64u + c] = fitq2_best_fine_err(
                        x_tile[t * 4u + v], c, sc, delta, f_bits, centre, unit, df
                    );
                }
            }

            // 2. Precompute parent shifted products pa[p] = (cur_state[p] << kS) * k0 (and pb).
            for (uint p = tid; p < active; p += 256u) {
                uint ps = tg.cur_state[p] << kS;
                tg.pa[p] = ps * k0;
                if (uses_B) tg.pb[p] = ps * k1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 3. Determine symbol constraint for Pass 1 tail-biting closure.
            uint free_bits = kS, fixed_bits = 0u, fixed_val = 0u;
            if (pass == 1u) {
                uint step_start = t * kS, step_end = step_start + kS;
                if (step_end > fix_start) {
                    free_bits = (step_start < fix_start) ? (fix_start - step_start) : 0u;
                    fixed_bits = kS - free_bits;
                    fixed_val = (s_end >> (ring_bits - step_end)) & ((1u << fixed_bits) - 1u);
                }
            }

            // 4. Pass 1 final closing step: collapse all parents to s_end and pick min parent.
            if (pass == 1u && t == nsteps - 1u) {
                uint sym = fixed_val, sa = sym * k0, sb = uses_B ? (sym * k1) : 0u;
                float best_c = INFINITY;
                uint best_p = 0xFFFFFFFFu;
                for (uint p = tid; p < active; p += 256u) {
                    float c = tg.cur_cost[p] + fitq2_eval_step_err(fam, tg.pa[p], tg.pb[p], sa, sb, tg.err_buf);
                    if (isfinite(c) && c < best_c) { best_c = c; best_p = p; }
                }
                float g_cost = INFINITY;
                uint g_idx = fitq2_tg_argmin_256(best_c, best_p, tid, tg.tg_best_cost, tg.tg_best_idx, g_cost);
                if (!isfinite(g_cost) || g_idx == 0xFFFFFFFFu) {
                    if (tid == 0u) atomic_fetch_add_explicit(status_out, 1u, memory_order_relaxed);
                    return;
                }
                if (tid == 0u) pred_tile[t * pred_stride] = (g_idx << 16) | sym;
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                break;
            }

            // 5. Evaluate transitions into per-thread register top-R_LOCAL buffer (disjoint next_tail).
            float loc_cost[R_LOCAL];
            uint loc_state[R_LOCAL], loc_meta[R_LOCAL];
            #pragma unroll
            for (uint j = 0u; j < R_LOCAL; ++j) {
                loc_cost[j] = INFINITY; loc_state[j] = 0xFFFFFFFFu; loc_meta[j] = 0u;
            }
            float loc_worst = INFINITY;
            uint loc_worst_idx = 0u;
            const uint n_sym = 1u << free_bits;

            if (n_sym >= 256u) {
                for (uint sym_idx = tid; sym_idx < n_sym; sym_idx += 256u) {
                    uint sym = (sym_idx << fixed_bits) | fixed_val;
                    uint sa = sym * k0, sb = uses_B ? (sym * k1) : 0u;
                    if (fam <= 2u || fam == 4u) {
                        for (uint p = 0u; p < active; ++p) {
                            uint A = tg.pa[p] + sa;
                            float e = tg.err_buf[A & 0xFFu] + tg.err_buf[256u + ((A >> 8) & 0xFFu)]
                                    + tg.err_buf[512u + ((A >> 16) & 0xFFu)] + tg.err_buf[768u + (A >> 24)];
                            fitq2_try_push<R_LOCAL>(tg.cur_cost[p] + e, tg.cur_state[p], p, sym, kS,
                                mask_tail, loc_cost, loc_state, loc_meta, loc_worst, loc_worst_idx);
                        }
                    } else if (fam == 5u) {
                        for (uint p = 0u; p < active; ++p) {
                            uint A = tg.pa[p] + sa, B = tg.pb[p] + sb;
                            uint c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
                            float e = tg.err_buf[c & 0xFFu] + tg.err_buf[64u + ((c >> 8) & 0xFFu)]
                                    + tg.err_buf[128u + ((c >> 16) & 0xFFu)] + tg.err_buf[192u + (c >> 24)];
                            fitq2_try_push<R_LOCAL>(tg.cur_cost[p] + e, tg.cur_state[p], p, sym, kS,
                                mask_tail, loc_cost, loc_state, loc_meta, loc_worst, loc_worst_idx);
                        }
                    } else if (fam == 6u) {
                        for (uint p = 0u; p < active; ++p) {
                            uint A = tg.pa[p] + sa, B = tg.pb[p] + sb;
                            uint c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu)
                                   + (B & 0x0F0F0F0Fu) + ((B >> 4) & 0x0F0F0F0Fu);
                            float e = tg.err_buf[c & 0xFFu] + tg.err_buf[64u + ((c >> 8) & 0xFFu)]
                                    + tg.err_buf[128u + ((c >> 16) & 0xFFu)] + tg.err_buf[192u + (c >> 24)];
                            fitq2_try_push<R_LOCAL>(tg.cur_cost[p] + e, tg.cur_state[p], p, sym, kS,
                                mask_tail, loc_cost, loc_state, loc_meta, loc_worst, loc_worst_idx);
                        }
                    } else {
                        for (uint p = 0u; p < active; ++p) {
                            float e = fitq2_eval_step_err(fam, tg.pa[p], tg.pb[p], sa, sb, tg.err_buf);
                            fitq2_try_push<R_LOCAL>(tg.cur_cost[p] + e, tg.cur_state[p], p, sym, kS,
                                mask_tail, loc_cost, loc_state, loc_meta, loc_worst, loc_worst_idx);
                        }
                    }
                }
            } else {
                // Partition parents by overlap hash so equal next_tail values map to the same thread.
                const uint stride_t = 256u / n_sym, sub = tid / n_sym;
                const uint sym = ((tid & (n_sym - 1u)) << fixed_bits) | fixed_val;
                const uint sa = sym * k0, sb = uses_B ? (sym * k1) : 0u;
                for (uint p = 0u; p < active; ++p) {
                    uint ov = tg.cur_state[p] & mask_overlap;
                    if ((((ov * 0x9E3779B1u) >> 24) & (stride_t - 1u)) != sub) continue;
                    float e = fitq2_eval_step_err(fam, tg.pa[p], tg.pb[p], sa, sb, tg.err_buf);
                    fitq2_try_push<R_LOCAL>(tg.cur_cost[p] + e, tg.cur_state[p], p, sym, kS,
                        mask_tail, loc_cost, loc_state, loc_meta, loc_worst, loc_worst_idx);
                }
            }

            // 6. Count candidates, find (u_min, u_max), and select exact top-step_keep via adaptive radix.
            uint loc_cnt = 0u, t_min = 0xFFFFFFFFu, t_max = 0u;
            #pragma unroll
            for (uint j = 0u; j < R_LOCAL; ++j) {
                if (loc_state[j] != 0xFFFFFFFFu) {
                    uint u = as_type<uint>(loc_cost[j]);
                    loc_cnt += 1u; t_min = min(t_min, u); t_max = max(t_max, u);
                }
            }
            uint lane_excl = simd_prefix_exclusive_sum(loc_cnt);
            uint s_min = simd_min(t_min), s_max = simd_max(t_max);
            if (lane_id == 31u) tg.sg_sums[sg_id] = lane_excl + loc_cnt;
            if (lane_id == 0u) { tg.sg_min[sg_id] = s_min; tg.sg_max[sg_id] = s_max; }
            atomic_store_explicit(&tg.hist[tid], 0u, memory_order_relaxed);
            atomic_store_explicit(&tg.hist[256u + tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint sg_s = (lane_id < 8u) ? tg.sg_sums[lane_id] : 0u;
            uint sg_ex = simd_prefix_exclusive_sum(sg_s);
            uint total_cand = simd_shuffle(sg_ex + sg_s, 7u);
            uint base_all = simd_shuffle(sg_ex, ushort(sg_id)) + lane_excl;
            uint u_min = simd_min((lane_id < 8u) ? tg.sg_min[lane_id] : 0xFFFFFFFFu);
            uint u_max = simd_max((lane_id < 8u) ? tg.sg_max[lane_id] : 0u);

            if (total_cand == 0u) {
                if (tid == 0u) atomic_fetch_add_explicit(status_out, 1u, memory_order_relaxed);
                return;
            }
            if (total_cand <= step_keep) {
                uint out_i = 0u;
                #pragma unroll
                for (uint r = 0u; r < R_LOCAL; ++r) {
                    if (loc_state[r] != 0xFFFFFFFFu) {
                        fitq2_write_cand(tg, pred_tile, pass, ti, t, nsteps, pred_stride,
                            base_all + out_i++, loc_state[r], loc_cost[r], loc_meta[r]);
                    }
                }
                active = total_cand;
            } else {
                uint diff = u_min ^ u_max;
                uint bit_pos = (diff == 0u) ? 0u : (32u - clz(diff));
                uint prefix_val = (bit_pos == 0u) ? u_min
                    : ((bit_pos >= 32u) ? 0u : (u_min & (~0u << bit_pos)));
                uint rem = step_keep;

                for (uint rnd = 0u; rnd < 4u && bit_pos > 0u; ++rnd) {
                    uint width = min(bit_pos, 8u), sh = bit_pos - width;
                    uint bm = (1u << width) - 1u, hbase = (rnd & 1u) << 8;
                    #pragma unroll
                    for (uint r = 0u; r < R_LOCAL; ++r) {
                        if (loc_state[r] != 0xFFFFFFFFu) {
                            uint u = as_type<uint>(loc_cost[r]);
                            if (rnd == 0u || (u >> bit_pos) == (prefix_val >> bit_pos)) {
                                atomic_fetch_add_explicit(
                                    &tg.hist[hbase + ((u >> sh) & bm)], 1u, memory_order_relaxed
                                );
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    uint h_val = atomic_load_explicit(&tg.hist[hbase + tid], memory_order_relaxed);
                    if (rnd > 0u && rnd < 3u) {
                        atomic_store_explicit(&tg.hist[(hbase ^ 256u) + tid], 0u, memory_order_relaxed);
                    }
                    uint sg_sum = simd_sum(h_val);
                    if (lane_id == 0u) tg.sg_sums[sg_id] = sg_sum;
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    uint s = (lane_id < 8u) ? tg.sg_sums[lane_id] : 0u;
                    uint ex = simd_prefix_exclusive_sum(s);
                    uint win_sg = simd_min((lane_id < 8u && ex < rem && ex + s >= rem) ? lane_id : 8u);
                    uint sg_base = simd_shuffle(ex, ushort(win_sg));
                    uint w_val = atomic_load_explicit(
                        &tg.hist[hbase + win_sg * 32u + lane_id], memory_order_relaxed
                    );
                    uint w_excl = sg_base + simd_prefix_exclusive_sum(w_val);
                    uint win_lane = simd_min((w_excl < rem && w_excl + w_val >= rem) ? lane_id : 32u);
                    uint win_bucket = win_sg * 32u + win_lane;
                    uint win_excl = simd_shuffle(w_excl, ushort(win_lane));
                    uint win_cnt = simd_shuffle(w_val, ushort(win_lane));
                    prefix_val |= (win_bucket << sh);
                    rem -= win_excl;
                    bit_pos = sh;
                    if (rem == win_cnt) break;
                }

                uint cutoff_u = prefix_val | ((bit_pos == 0u) ? 0u : ((1u << bit_pos) - 1u));
                uint tie_quota = rem, n_strict = 0u, n_tie = 0u;
                #pragma unroll
                for (uint r = 0u; r < R_LOCAL; ++r) {
                    if (loc_state[r] != 0xFFFFFFFFu) {
                        uint u = as_type<uint>(loc_cost[r]);
                        n_strict += uint(u < cutoff_u);
                        n_tie += uint(u == cutoff_u);
                    }
                }
                uint packed_tot = 0u;
                uint packed_base = fitq2_tg_prefix_sum_256((n_tie << 16) | n_strict, tid, tg.sg_excl, packed_tot);
                uint strict_base = packed_base & 0xFFFFu, tie_base = packed_base >> 16;
                uint total_strict = packed_tot & 0xFFFFu, s_i = 0u, t_i = 0u;
                #pragma unroll
                for (uint r = 0u; r < R_LOCAL; ++r) {
                    if (loc_state[r] != 0xFFFFFFFFu) {
                        uint u = as_type<uint>(loc_cost[r]);
                        if (u < cutoff_u) {
                            fitq2_write_cand(tg, pred_tile, pass, ti, t, nsteps, pred_stride,
                                strict_base + s_i++, loc_state[r], loc_cost[r], loc_meta[r]);
                        } else if (u == cutoff_u) {
                            uint tpos = tie_base + t_i++;
                            if (tpos < tie_quota) {
                                fitq2_write_cand(tg, pred_tile, pass, ti, t, nsteps, pred_stride,
                                    total_strict + tpos, loc_state[r], loc_cost[r], loc_meta[r]);
                            }
                        }
                    }
                }
                active = step_keep;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (pass == 0u && ti == nsteps - 1u) {
                for (uint i = tid; i < active; i += 256u) pred_tile[i] = tg.cur_state[i] & mask_tail;
            }
        }

        if (pass == 0u) {
            float best_c = INFINITY;
            uint best_i = 0xFFFFFFFFu;
            for (uint i = tid; i < active; i += 256u) {
                float c = tg.cur_cost[i];
                if (isfinite(c) && c < best_c) { best_c = c; best_i = i; }
            }
            float g_cost = INFINITY;
            uint g_idx = fitq2_tg_argmin_256(best_c, best_i, tid, tg.tg_best_cost, tg.tg_best_idx, g_cost);
            if (!isfinite(g_cost) || g_idx == 0xFFFFFFFFu) {
                if (tid == 0u) atomic_fetch_add_explicit(status_out, 1u, memory_order_relaxed);
                return;
            }
            threadgroup_barrier(mem_flags::mem_device);
            if (tid == 0u) {
                uint slot = g_idx;
                for (uint w = wrap_steps; w > 0u; --w) slot = pred_tile[w * pred_stride + slot] >> 16;
                tg.sg_min[0] = pred_tile[slot];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            s_end = tg.sg_min[0];
        }
    }

    // 7. Backtrack Pass 1 winning symbol sequence into cur_state[0..nsteps-1].
    if (tid == 0u) {
        uint slot = 0u;
        for (int t = int(nsteps) - 1; t >= 0; --t) {
            uint meta = pred_tile[uint(t) * pred_stride + slot];
            tg.cur_state[uint(t)] = meta & 0xFFFFu;
            slot = meta >> 16;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8. Pack coarse stream MSB-first into pa[0..W_C-1] and write tile_streams[0..W_C-1].
    if (tid < W_C) {
        uint word = 0u, bit_base = tid * 32u;
        for (uint b = 0u; b < 32u; ++b) {
            uint pos = bit_base + b, st = pos / kS;
            word |= (((tg.cur_state[st] >> (kS - 1u - (pos - st * kS))) & 1u) << (31u - b));
        }
        tg.pa[tid] = word;
        tile_streams[tid] = word;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 9. Decode exact circular states from packed C words, solve optimal fine bits, write Q_out.
    if (tid < nsteps) {
        uint e = kS * (tid + 1u), w = (e - 1u) >> 5;
        uint prev_w = (w == 0u) ? (W_C - 1u) : (w - 1u);
        uint64_t comb = (uint64_t(tg.pa[prev_w]) << 32) | uint64_t(tg.pa[w]);
        uint64_t mask_L64 = (L == 32u) ? 0xFFFFFFFFull : ((1ull << L) - 1ull);
        uint x = uint((comb >> (32u * (w + 1u) - e)) & mask_L64);
        uint A = x * kFitq2K0[tid & 3u], B = x * kFitq2K1[tid & 3u];

        if (fam <= 1u) {
            for (uint v = 0u; v < 16u; ++v) {
                uint two = (A >> (8u * (v & 3u) + 2u * (v >> 2))) & 3u;
                uint qv = (fam == 0u) ? two : ((two & 1u) + (two >> 1));
                if (args.write_q != 0u) tile_q[tid * 16u + v] = (float(qv) - centre) * unit;
            }
        } else if (fam <= 3u) {
            for (uint v = 0u; v < 8u; ++v) {
                uint qd = v >> 2, lane = v & 3u, X = (qd == 0u) ? A : B;
                uint qv = (fam == 2u) ? ((A >> (8u * lane + 4u * qd)) & 15u)
                    : (((X >> (8u * lane)) & 15u) + ((X >> (8u * lane + 4u)) & 15u));
                if (args.write_q != 0u) tile_q[tid * 8u + v] = (float(qv) - centre) * unit;
            }
        } else {
            uint cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
            if (fam >= 5u) cw += (B & 0x0F0F0F0Fu);
            if (fam == 6u) cw += ((B >> 4) & 0x0F0F0F0Fu);
            uint fine_word = 0u;
            for (uint v = 0u; v < 4u; ++v) {
                uint cv = (cw >> (8u * v)) & 0xFFu, fv = 0u;
                if (f_bits > 0u) {
                    fitq2_best_fine_err(x_tile[tid * 4u + v], cv, sc, delta, f_bits, centre, unit, fv);
                    fine_word |= (fv << (8u * v));
                }
                if (args.write_q != 0u) tile_q[tid * 4u + v] = (float(sc * cv + delta * fv) - centre) * unit;
            }
            if (f_bits > 0u) tg.pb[tid] = fine_word;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 10. Pack planar fine words F[0..W_F-1] into tile_streams[W_C .. W-1].
    if (f_bits == 1u && tid < 8u) {
        uint fw = 0u;
        for (uint r = 0u; r < 8u; ++r) fw |= (tg.pb[tid * 8u + r] << r);
        tile_streams[W_C + tid] = fw;
    } else if (f_bits == 2u && tid < 16u) {
        tile_streams[W_C + tid] = tg.pb[tid * 4u] | (tg.pb[tid * 4u + 1u] << 2)
                                | (tg.pb[tid * 4u + 2u] << 4) | (tg.pb[tid * 4u + 3u] << 6);
    } else if (f_bits == 3u && tid < 8u) {
        uint f0 = tg.pb[8u * tid], f1 = tg.pb[8u * tid + 1u], f2 = tg.pb[8u * tid + 2u];
        uint f3 = tg.pb[8u * tid + 3u], f4 = tg.pb[8u * tid + 4u], f5 = tg.pb[8u * tid + 5u];
        uint f6 = tg.pb[8u * tid + 6u], f7 = tg.pb[8u * tid + 7u];
        tile_streams[W_C + 3u * tid] = f0 | (f1 << 3) | ((f6 & 0x03030303u) << 6);
        tile_streams[W_C + 3u * tid + 1u] = f2 | (f3 << 3)
            | ((f6 & 0x04040404u) << 4) | ((f7 & 0x01010101u) << 7);
        tile_streams[W_C + 3u * tid + 2u] = f4 | (f5 << 3) | ((f7 & 0x06060606u) << 5);
    } else if (f_bits == 4u && tid < 32u) {
        tile_streams[W_C + tid] = tg.pb[tid * 2u] | (tg.pb[tid * 2u + 1u] << 4);
    }
}

#define FITQ2_DEFINE_KERNEL(NAME, K_MAX, R_LOCAL)                                                \
[[max_total_threads_per_threadgroup(256)]]                                                       \
kernel void NAME(                                                                                \
    device const float* x_in [[buffer(0)]], device uint* streams_out [[buffer(1)]],              \
    device float* q_out [[buffer(2)]], device uint* pred_buf [[buffer(3)]],                      \
    device atomic_uint* status_out [[buffer(4)]], constant Fitq2EncodeArgs& args [[buffer(5)]],  \
    uint tid [[thread_position_in_threadgroup]], uint gid [[threadgroup_position_in_grid]]       \
) {                                                                                              \
    threadgroup Fitq2TgMem<K_MAX> tg;                                                            \
    fitq2_encode_tiles_impl<K_MAX, R_LOCAL>(                                                     \
        x_in, streams_out, q_out, pred_buf, status_out, args, tg, tid, gid                       \
    );                                                                                           \
}

FITQ2_DEFINE_KERNEL(fitq2_encode_tiles_k128, 128u, 4u)
FITQ2_DEFINE_KERNEL(fitq2_encode_tiles_k256, 256u, 5u)
FITQ2_DEFINE_KERNEL(fitq2_encode_tiles_k512, 512u, 6u)
FITQ2_DEFINE_KERNEL(fitq2_encode_tiles_k1024, 1024u, 8u)
