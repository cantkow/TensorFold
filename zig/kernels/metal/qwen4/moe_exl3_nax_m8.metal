// Fused 2..8-row EXL3 NAX MoE decode (appended to moe_exl3_nax_fused.metal).

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

// Bucketed 2..8-row EXL3 NAX matmul into coherent(device) sums (4-bit coalesced uint4->TG staging, 0-ULP exact).
template <bool IS_MCG, bool IS_8BPW, uint SK>
inline void q4_nax_moe_m8_body(
    const device half* X, const device Qwen4Exl3NaxExpert* desc, const Qwen4Exl3Bucket b,
    const device uint* bucket_pairs, coherent(device) device float* sums, uint k_dim, uint n_dim,
    uint tg_x, ushort sg, ushort lane, threadgroup float* part, threadgroup uint* tbuf
) {
    constexpr uint TILE_B = IS_8BPW ? 512u : 256u;
    const device Qwen4Exl3NaxExpert* d = desc + b.expert;
    const uint w0 = 32u * tg_x, k_tiles = k_dim >> 4;
    const uint kt0 = (k_tiles * uint(sg)) / SK, kt1 = (k_tiles * (uint(sg) + 1u)) / SK, steps = kt1 - kt0;
    const short2 home = q4_nax_frag_home(lane);
    const uint hx = uint(home.x), hy = uint(home.y);
    const uint s0 = (4u * hy + 2u * (uint(lane) & 1u) + 31u) & 31u, s1 = (s0 + 1u) & 31u, s2 = (s0 + 2u) & 31u;
    const uint sl = uint(lane) & 8u, w0_8 = 8u * hy + 4u * (uint(lane) & 1u);
    const bool hi_8 = (sl != 0u);
    const uint idx8_p = ((w0_8 >> 2) + 15u) & 15u;
    const ushort wm8_src = ushort(((idx8_p & 8u) << 1) | (idx8_p & 7u));
    const device uchar* r0 = d->trellis + ulong(tg_x) * d->tile_n_stride + ulong(kt0) * ulong(TILE_B);
    const bool live0 = (hy < b.count);
    const uint pair_id = bucket_pairs[b.offset + (live0 ? hy : 0u)];
    const device half* x0 = X + ulong(pair_id) * k_dim + hx + 16u * kt0;
    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
    left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0);
    if constexpr (!IS_8BPW) {
        threadgroup uint* st = tbuf + uint(sg) * 128u;
        const uint pairs = steps & ~1u;
        if (pairs > 0u) {
            uint4 reg = reinterpret_cast<const device uint4*>(r0)[lane];
            r0 += 2u * TILE_B;
            for (uint step = 0u; step < pairs; step += 2u) {
                reinterpret_cast<threadgroup uint4*>(st)[lane] = reg;
                if (step + 2u < pairs) {
                    reg = reinterpret_cast<const device uint4*>(r0)[lane];
                    r0 += 2u * TILE_B;
                }
                const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
                const half4 lx1 = live0 ? *(const device half4*)(x0 + 16u) : half4(half(0.0));
                x0 += 32u;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                q4_nax_decode_4bpw_tg<IS_MCG>(st, s0, s1, s2, sl, right);
                left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
                op.run(left, right, acc);
                q4_nax_decode_4bpw_tg<IS_MCG>(st + 64u, s0, s1, s2, sl, right);
                left[0] = lx1[0]; left[1] = lx1[1]; left[2] = lx1[2]; left[3] = lx1[3];
                op.run(left, right, acc);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if ((steps & 1u) != 0u) {
            if (lane < 16u) reinterpret_cast<threadgroup uint4*>(st)[lane] = reinterpret_cast<const device uint4*>(r0)[lane];
            const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
            simdgroup_barrier(mem_flags::mem_threadgroup);
            q4_nax_decode_4bpw_tg<IS_MCG>(st, s0, s1, s2, sl, right);
            left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
            op.run(left, right, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        for (uint step = 0u; step < steps; ++step) {
            const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
            x0 += 16u;
            q4_nax_decode_8bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), w0_8, hi_8, wm8_src, right);
            r0 += TILE_B;
            left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
            op.run(left, right, acc);
        }
    }
    if (live0) {
        const uint p = (uint(sg) * 8u + hy) * 32u + hx;
        for (short e = 0; e < 4; ++e) {
            part[p + uint(e)] = acc[e];
            part[p + 16u + uint(e)] = acc[8 + e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = uint(sg); r < b.count; r += SK) {
        float v = part[r * 32u + lane];
        #pragma unroll
        for (uint o = 1u; o < SK; ++o) v += part[(o * 8u + r) * 32u + lane];
        sums[ulong(bucket_pairs[b.offset + r]) * n_dim + w0 + lane] = v;
    }
}

// Fused 2..8-row gate/up NAX matmul + H128 + SwiGLU + down input rotation (0-ULP bit-exact to gu_m8 + swiglu_rot_in).
template <bool IS_MCG, bool IS_8BPW>
inline void q4_nax_gu_swiglu_m8_impl(
    const device half* x_rot_g, const device half* x_rot_u,
    const device Qwen4Exl3NaxExpert* desc_g, const device Qwen4Exl3NaxExpert* desc_u,
    const device Qwen4Exl3NaxExpert* desc_d, const device Qwen4Exl3Bucket* buckets,
    const device uint* bucket_pairs, const device uint* bucket_count,
    coherent(device) device float* sums_g, coherent(device) device float* sums_u,
    device half* act_rot, device atomic_uint* cnt, constant Qwen4Exl3NaxArgs& a,
    uint3 tg, ushort sg, ushort lane, uint tid,
    threadgroup uint* tbuf, threadgroup float* part, threadgroup float* tmp, threadgroup uint* flag
) {
    if (tg.y >= bucket_count[0]) return;
    const Qwen4Exl3Bucket b = buckets[tg.y];
    const uint block = tg.x >> 2u, blocks = a.moe_inter >> 7u;
    if (tg.z == 0u) q4_nax_moe_m8_body<IS_MCG, IS_8BPW, 8u>(x_rot_g, desc_g, b, bucket_pairs, sums_g, a.hidden, a.moe_inter, tg.x, sg, lane, part, tbuf);
    else q4_nax_moe_m8_body<IS_MCG, IS_8BPW, 8u>(x_rot_u, desc_u, b, bucket_pairs, sums_u, a.hidden, a.moe_inter, tg.x, sg, lane, part, tbuf);
    if (!q4_nax_last_tg(cnt + tg.y * blocks + block, 8u, tid, flag)) return;
    const uint expert = b.expert, base = block * 128u;
    const device Qwen4Exl3NaxExpert* dg = desc_g + expert, *du = desc_u + expert, *dd = desc_d + expert;
    for (uint r0 = 0u; r0 < b.count; r0 += 4u) {
        const uint u = uint(sg) >> 1u, r = r0 + u;
        if (r < b.count) {
            const uint pair = bucket_pairs[b.offset + r];
            if ((uint(sg) & 1u) == 0u) {
                const coherent(device) device float* pg = sums_g + ulong(pair) * a.moe_inter;
                float vg[4];
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) vg[j] = pg[base + uint(lane) + 32u * j];
                q4_nax_hadamard128(vg, lane);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint c = uint(lane) + 32u * j, n = base + c;
                    float og = (vg[j] * 0.08838834764831845f) * q4_nax_su_scale(dg->sv, n, dg->sv_signs);
                    if (dg->has_bias) og += float(dg->bias[n]);
                    const float gv = float(bfloat(og)), ex = exp(-abs(gv));
                    tmp[u * 256u + c] = float(bfloat((gv < 0.0f ? gv * ex : gv) / (1.0f + ex)));
                }
            } else {
                const coherent(device) device float* pu = sums_u + ulong(pair) * a.moe_inter;
                float vu[4];
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) vu[j] = pu[base + uint(lane) + 32u * j];
                q4_nax_hadamard128(vu, lane);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint c = uint(lane) + 32u * j, n = base + c;
                    float ou = (vu[j] * 0.08838834764831845f) * q4_nax_su_scale(du->sv, n, du->sv_signs);
                    if (du->has_bias) ou += float(du->bias[n]);
                    tmp[u * 256u + 128u + c] = float(bfloat(ou));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (uint(sg) < 4u && (r0 + uint(sg)) < b.count) {
            const uint pair = bucket_pairs[b.offset + r0 + uint(sg)];
            float dv[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint c = uint(lane) + 32u * j, n = base + c;
                dv[j] = float(bfloat(tmp[uint(sg) * 256u + c] * tmp[uint(sg) * 256u + 128u + c])) * q4_nax_su_scale(dd->su, n, dd->su_signs);
            }
            q4_nax_hadamard128(dv, lane);
            device half* dst = act_rot + ulong(pair) * a.moe_inter;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) dst[base + uint(lane) + 32u * j] = half(dv[j] * 0.08838834764831845f);
        }
        if (r0 + 4u < b.count) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fused 2..8-row down NAX matmul + H128 + weighted combine + optional shared gate (0-ULP exact to down_m8 + combine).
template <bool IS_MCG, bool IS_8BPW>
inline void q4_nax_down_comb_m8_impl(
    const device half* act_rot, const device Qwen4Exl3NaxExpert* desc_d, const device int* picks,
    const device bfloat* weights, const device bfloat* shared_out, const device bfloat* shared_gate,
    const device Qwen4Exl3Bucket* buckets, const device uint* bucket_pairs, const device uint* bucket_count,
    coherent(device) device float* sums_d, device bfloat* out, device atomic_uint* cnt,
    constant Qwen4Exl3NaxArgs& a, uint2 tg, ushort sg, ushort lane, uint tid,
    threadgroup uint* tbuf, threadgroup float* part, threadgroup float* slot_vals, threadgroup uint* flag
) {
    if (tg.y >= bucket_count[0]) return;
    const Qwen4Exl3Bucket b = buckets[tg.y];
    q4_nax_moe_m8_body<IS_MCG, IS_8BPW, 4u>(act_rot, desc_d, b, bucket_pairs, sums_d, a.moe_inter, a.hidden, tg.x, sg, lane, part, tbuf);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    const uint block = tg.x >> 2u, blocks = a.hidden >> 7u;
    if (tid == 0u) {
        uint row_cnt[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
        for (uint r = 0u; r < b.count; ++r) {
            const uint row = bucket_pairs[b.offset + r] / a.top_k;
            if (row < 8u) row_cnt[row] += 1u;
        }
        const uint expect = 4u * a.top_k;
        uint mask = 0u;
        for (uint row = 0u; row < a.rows; ++row) {
            const uint c = row_cnt[row];
            if (c == 0u) continue;
            device atomic_uint* cp = cnt + row * blocks + block;
            const uint seen = atomic_fetch_add_explicit(cp, c, memory_order_relaxed);
            if (seen + c == expect) {
                atomic_store_explicit(cp, 0u, memory_order_relaxed);
                mask |= (1u << row);
            }
        }
        *flag = mask;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint ready = *flag;
    if (ready == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    const uint base = block * 128u, chunks = (a.top_k + 7u) >> 3u;
    for (uint row = 0u; row < a.rows; ++row) {
        if (((ready >> row) & 1u) == 0u) continue;
        const ulong pair_base = ulong(row) * a.top_k;
        float acc_hi = 0.0f;
        for (uint ch = 0u; ch < chunks; ++ch) {
            for (uint sub = 0u; sub < 2u; ++sub) {
                const uint sc = sub * 4u + uint(sg), s = ch * 8u + sc;
                if (s < a.top_k) {
                    const ulong pair = pair_base + s;
                    const int expert_i = picks[pair];
                    if (expert_i >= 0 && uint(expert_i) < a.num_experts) {
                        const device Qwen4Exl3NaxExpert* dd = desc_d + uint(expert_i);
                        const coherent(device) device float* sr = sums_d + pair * a.hidden;
                        float v[4];
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) v[j] = sr[base + uint(lane) + 32u * j];
                        q4_nax_hadamard128(v, lane);
                        const float w = float(weights[pair]);
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) {
                            const uint c = uint(lane) + 32u * j, col = base + c;
                            float val = (v[j] * 0.08838834764831845f) * q4_nax_su_scale(dd->sv, col, dd->sv_signs);
                            if (dd->has_bias) val += float(dd->bias[col]);
                            slot_vals[sc * 128u + c] = float(bfloat(float(bfloat(val)) * w));
                        }
                    } else {
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) slot_vals[sc * 128u + uint(lane) + 32u * j] = 0.0f;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint take = min(8u, a.top_k - ch * 8u);
            float acc = (ch == 0u) ? 0.0f : acc_hi;
            for (uint i = 0u; i < take; ++i) acc += slot_vals[i * 128u + tid];
            acc_hi = acc;
            if (ch + 1u < chunks) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        device bfloat* yr = out + ulong(row) * a.hidden;
        if ((a.use_buckets & 1u) != 0u) {
            const bfloat g = bfloat(1.0f / (1.0f + precise::exp(-float(shared_gate[row]))));
            const device bfloat* sh = shared_out + ulong(row) * a.hidden;
            const bfloat gated = bfloat(float(sh[base + tid]) * float(g));
            yr[base + tid] = bfloat(float(bfloat(acc_hi)) + float(gated));
        } else {
            yr[base + tid] = bfloat(acc_hi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define Q4_NAX_M8_GU_KERNEL(NAME, IS_MCG, IS_8BPW) \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME( \
    const device half* x_rot_g [[buffer(0)]], const device half* x_rot_u [[buffer(1)]], \
    const device Qwen4Exl3NaxExpert* desc_g [[buffer(2)]], const device Qwen4Exl3NaxExpert* desc_u [[buffer(3)]], \
    const device Qwen4Exl3NaxExpert* desc_d [[buffer(4)]], const device Qwen4Exl3Bucket* buckets [[buffer(5)]], \
    const device uint* bucket_pairs [[buffer(6)]], const device uint* bucket_count [[buffer(7)]], \
    coherent(device) device float* sums_g [[buffer(8)]], coherent(device) device float* sums_u [[buffer(9)]], \
    device half* act_rot [[buffer(10)]], device atomic_uint* cnt [[buffer(11)]], constant Qwen4Exl3NaxArgs& a [[buffer(12)]], \
    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup union { uint tbuf[8u * 128u]; float part[2048u]; float tmp[1024u]; } sm; \
    threadgroup uint flag; \
    q4_nax_gu_swiglu_m8_impl<IS_MCG, IS_8BPW>(x_rot_g, x_rot_u, desc_g, desc_u, desc_d, buckets, bucket_pairs, bucket_count, sums_g, sums_u, act_rot, cnt, a, tg, sg, lane, tid, sm.tbuf, sm.part, sm.tmp, &flag); \
}

#define Q4_NAX_M8_DOWN_KERNEL(NAME, IS_MCG, IS_8BPW) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device half* act_rot [[buffer(0)]], const device Qwen4Exl3NaxExpert* desc_d [[buffer(1)]], \
    const device int* picks [[buffer(2)]], const device bfloat* weights [[buffer(3)]], \
    const device bfloat* shared_out [[buffer(4)]], const device bfloat* shared_gate [[buffer(5)]], \
    const device Qwen4Exl3Bucket* buckets [[buffer(6)]], const device uint* bucket_pairs [[buffer(7)]], \
    const device uint* bucket_count [[buffer(8)]], coherent(device) device float* sums_d [[buffer(9)]], \
    device bfloat* out [[buffer(10)]], device atomic_uint* cnt [[buffer(11)]], constant Qwen4Exl3NaxArgs& a [[buffer(12)]], \
    uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup union { uint tbuf[4u * 128u]; float part[1024u]; float slot_vals[8u * 128u]; } sm; \
    threadgroup uint flag; \
    q4_nax_down_comb_m8_impl<IS_MCG, IS_8BPW>(act_rot, desc_d, picks, weights, shared_out, shared_gate, buckets, bucket_pairs, bucket_count, sums_d, out, cnt, a, tg, sg, lane, tid, sm.tbuf, sm.part, sm.slot_vals, &flag); \
}

Q4_NAX_M8_GU_KERNEL(qwen4_moe_exl3_nax_gu_swiglu_m8_mcg, true, false)
Q4_NAX_M8_GU_KERNEL(qwen4_moe_exl3_nax_gu_swiglu_m8_mul1, false, false)
Q4_NAX_M8_GU_KERNEL(qwen4_moe_exl3_nax_gu_swiglu_m8_mul1_8bpw, false, true)
Q4_NAX_M8_DOWN_KERNEL(qwen4_moe_exl3_nax_down_comb_m8_mcg, true, false)
Q4_NAX_M8_DOWN_KERNEL(qwen4_moe_exl3_nax_down_comb_m8_mul1, false, false)
Q4_NAX_M8_DOWN_KERNEL(qwen4_moe_exl3_nax_down_comb_m8_mul1_8bpw, false, true)
#undef Q4_NAX_M8_GU_KERNEL
#undef Q4_NAX_M8_DOWN_KERNEL

#endif
