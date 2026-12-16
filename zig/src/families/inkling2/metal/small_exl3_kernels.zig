//! Metal kernel sources for Inkling 2 Small M5+ NAX grouped EXL3 experts, NAX router, and logits.

pub const exl3_prefix =
    \\#define TF_INK_UNITS_CODEBOOK 2u
    \\#define TF_INK_K2_FAST 1
    \\#define TF_INK_K6_FAST 1
    \\#define TF_INK_K4_FAST 1
    \\#define TF_INK_PAR_REDUCE 1
    \\#define TF_INK_EXL3_FUSE_SWIGLU_ROT 1
    \\
;

pub const exl3_small_suffix =
    \\
    \\struct Ink2SmallGroupArgs { uint pairs, experts, cap, w13_tiles, w2_tiles, band_rows; };
    \\
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_small_exl3_group_compact(
    \\    const device uint* ids [[buffer(0)]], device uint* counts [[buffer(1)]],
    \\    device uint* members [[buffer(2)]], device uint* meta [[buffer(3)]],
    \\    constant Ink2SmallGroupArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]]) {
    \\  threadgroup atomic_uint tg_counts[384];
    \\  for (uint e = t; e < a.experts; e += 256u) {
    \\    atomic_store_explicit(&tg_counts[e], 0u, memory_order_relaxed);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint p = t; p < a.pairs; p += 256u) {
    \\    const uint e = ids[p];
    \\    if (e < a.experts) {
    \\      const uint slot = atomic_fetch_add_explicit(&tg_counts[e], 1u, memory_order_relaxed);
    \\      if (slot < a.cap) members[ulong(e) * a.cap + slot] = p;
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint e = t; e < a.experts; e += 256u) {
    \\    counts[e] = atomic_load_explicit(&tg_counts[e], memory_order_relaxed);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (t < 32u) {
    \\    const uint chunk = (a.experts + 31u) / 32u;
    \\    const uint e0 = t * chunk;
    \\    const uint e1 = min(e0 + chunk, a.experts);
    \\    uint nh = 0u;
    \\    for (uint e = e0; e < e1; ++e) {
    \\      const uint cnt = atomic_load_explicit(&tg_counts[e], memory_order_relaxed);
    \\      if (cnt != 0u) nh += (a.band_rows == 0u) ? 1u : ((cnt + a.band_rows - 1u) / a.band_rows);
    \\    }
    \\    const uint base = simd_prefix_exclusive_sum(nh);
    \\    const uint nwork = simd_sum(nh);
    \\    if (t == 0u) {
    \\      meta[0] = a.w13_tiles; meta[1] = nwork; meta[2] = 1u; meta[3] = 0u;
    \\      meta[4] = a.w2_tiles;  meta[5] = nwork; meta[6] = 1u; meta[7] = 0u;
    \\    }
    \\    uint pos = base;
    \\    for (uint e = e0; e < e1; ++e) {
    \\      const uint cnt = atomic_load_explicit(&tg_counts[e], memory_order_relaxed);
    \\      if (cnt != 0u) {
    \\        const uint nb = (a.band_rows == 0u) ? 1u : ((cnt + a.band_rows - 1u) / a.band_rows);
    \\        for (uint b = 0u; b < nb; ++b) {
    \\          meta[8u + pos] = (b << 16u) | e;
    \\          ++pos;
    \\        }
    \\      }
    \\    }
    \\  }
    \\}
    \\
    \\// SWAR mul1 hash (0/65536 diffs vs reference exl3_lutv, 40% fewer integer ops).
    \\inline half small_mul1(uint s) {
    \\  const uint x = s * 0x83DCD12Du;
    \\  const uint h16 = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu);
    \\  const uint h = (h16 & 0xFFFFu) + (h16 >> 16);
    \\  return half(fma(float(h), 0.00676727294921875f, -3.453125f));
    \\}
    \\
    \\#define SMALL_DEC4(T0, T1) \
    \\  const ulong p = ((ulong((T0)[s]) << 32) | ulong((T0)[s1])) << sl; \
    \\  const ulong q = ((ulong((T1)[s]) << 32) | ulong((T1)[s1])) << sl; \
    \\  right[0] = small_mul1(uint(ushort(p >> 30u))); right[8]  = small_mul1(uint(ushort(q >> 30u))); \
    \\  right[1] = small_mul1(uint(ushort(p >> 28u))); right[9]  = small_mul1(uint(ushort(q >> 28u))); \
    \\  right[2] = small_mul1(uint(ushort(p >> 14u))); right[10] = small_mul1(uint(ushort(q >> 14u))); \
    \\  right[3] = small_mul1(uint(ushort(p >> 12u))); right[11] = small_mul1(uint(ushort(q >> 12u))); \
    \\  right[4] = small_mul1(uint(ushort(p >> 22u))); right[12] = small_mul1(uint(ushort(q >> 22u))); \
    \\  right[5] = small_mul1(uint(ushort(p >> 20u))); right[13] = small_mul1(uint(ushort(q >> 20u))); \
    \\  right[6] = small_mul1(uint(ushort(p >> 6u)));  right[14] = small_mul1(uint(ushort(q >> 6u))); \
    \\  right[7] = small_mul1(uint(ushort(p >> 4u)));  right[15] = small_mul1(uint(ushort(q >> 4u)))
    \\
    \\#define SMALL_DEC6(T0, T1) \
    \\  const ulong p6 = (((ulong((T0)[s]) << 32) | ulong((T0)[s1])) << sl) | ((ulong((T0)[s2]) << sl) >> 32); \
    \\  const ulong q6 = (((ulong((T1)[s]) << 32) | ulong((T1)[s1])) << sl) | ((ulong((T1)[s2]) << sl) >> 32); \
    \\  right[0] = small_mul1(uint(ushort(p6 >> 45u))); right[8]  = small_mul1(uint(ushort(q6 >> 45u))); \
    \\  right[1] = small_mul1(uint(ushort(p6 >> 42u))); right[9]  = small_mul1(uint(ushort(q6 >> 42u))); \
    \\  right[2] = small_mul1(uint(ushort(p6 >> 21u))); right[10] = small_mul1(uint(ushort(q6 >> 21u))); \
    \\  right[3] = small_mul1(uint(ushort(p6 >> 18u))); right[11] = small_mul1(uint(ushort(q6 >> 18u))); \
    \\  right[4] = small_mul1(uint(ushort(p6 >> 33u))); right[12] = small_mul1(uint(ushort(q6 >> 33u))); \
    \\  right[5] = small_mul1(uint(ushort(p6 >> 30u))); right[13] = small_mul1(uint(ushort(q6 >> 30u))); \
    \\  right[6] = small_mul1(uint(ushort(p6 >> 9u)));  right[14] = small_mul1(uint(ushort(q6 >> 9u))); \
    \\  right[7] = small_mul1(uint(ushort(p6 >> 6u)));  right[15] = small_mul1(uint(ushort(q6 >> 6u)))
    \\
    \\#define SMALL_DEC8(T0, T1) \
    \\  const uint a0 = (T0)[s], a1 = (T0)[s1], a2 = (T0)[s2]; \
    \\  const uint c0 = (T1)[s], c1 = (T1)[s1], c2 = (T1)[s2]; \
    \\  const ulong p_0 = ((ulong(a0) << 32) | ulong(a1)) << sl; \
    \\  const ulong p_1 = ((ulong(a1) << 32) | ulong(a2)) << sl; \
    \\  const ulong q_0 = ((ulong(c0) << 32) | ulong(c1)) << sl; \
    \\  const ulong q_1 = ((ulong(c1) << 32) | ulong(c2)) << sl; \
    \\  right[0] = small_mul1(uint(ushort(p_0 >> 28u))); right[8]  = small_mul1(uint(ushort(q_0 >> 28u))); \
    \\  right[1] = small_mul1(uint(ushort(p_0 >> 24u))); right[9]  = small_mul1(uint(ushort(q_0 >> 24u))); \
    \\  right[2] = small_mul1(uint(ushort(p_1 >> 28u))); right[10] = small_mul1(uint(ushort(q_1 >> 28u))); \
    \\  right[3] = small_mul1(uint(ushort(p_1 >> 24u))); right[11] = small_mul1(uint(ushort(q_1 >> 24u))); \
    \\  right[4] = small_mul1(uint(ushort(p_0 >> 12u))); right[12] = small_mul1(uint(ushort(q_0 >> 12u))); \
    \\  right[5] = small_mul1(uint(ushort(p_0 >> 8u)));  right[13] = small_mul1(uint(ushort(q_0 >> 8u))); \
    \\  right[6] = small_mul1(uint(ushort(p_1 >> 12u))); right[14] = small_mul1(uint(ushort(q_1 >> 12u))); \
    \\  right[7] = small_mul1(uint(ushort(p_1 >> 8u)));  right[15] = small_mul1(uint(ushort(q_1 >> 8u)))
    \\
    \\// Branchless per-halves compact-TG NAX EXL3 decode/batch matmul (MAX_M <= 16, mul1 in-register hash).
    \\template <uint MAX_M>
    \\inline void small_exl3_sm_body(
    \\    device const half* X, device const half* lut,
    \\    const device TfExl3Expert* descriptors,
    \\    device const uint* counts, device const uint* members,
    \\    device const uint* active, device float* sums,
    \\    constant Exl3UnitsArgs& a, uint2 tg, uint sg, uint lane, threadgroup float* part) {
    \\  const uint experts_n = a.experts & 0xffffu;
    \\  const uint item = active[tg.y];
    \\  const uint expert = (MAX_M == 16u) ? (item & 0xffffu) : item;
    \\  const uint band = (MAX_M == 16u) ? ((item >> 16u) * 16u) : 0u;
    \\  if (expert >= experts_n) return;
    \\  const uint w0 = 32u * tg.x;
    \\  const uint count = counts[expert];
    \\  if (band >= count || w0 >= a.n) return;
    \\  const uint K = a.k;
    \\  device const TfExl3Expert* d = descriptors + expert;
    \\  const uint steps = K / 128u;
    \\  const ulong ks = d->tile_k_stride, ns = d->tile_n_stride;
    \\  const uint tn0 = w0 / 16u;
    \\  const uint halves = d->halves;
    \\  const short2 home = tfp::frag_home(ushort(lane));
    \\  const uint hx = uint(home.x), hy = uint(home.y);
    \\  const ulong mbase = ulong(expert) * a.cap;
    \\  const uint k_sg = sg * steps;
    \\  device const uchar* r0 = d->trellis + ulong(k_sg) * ks + ulong(tn0) * ns;
    \\  device const uchar* r1 = r0 + ns;
    \\  using namespace mpp::tensor_ops;
    \\  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
    \\                                             matmul2d_descriptor::mode::multiply_accumulate);
    \\  matmul2d<shape, execution_simdgroup> op;
    \\  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
    \\  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
    \\  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
    \\                                                            metal::remove_addrspace_t<decltype(right)>, float>();
    \\  TF_UNROLL
    \\  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
    \\  const bool live0 = (band + hy) < count;
    \\  const bool live1 = (MAX_M == 16u) && ((band + hy + 8u) < count);
    \\  const uint p0 = live0 ? members[mbase + band + hy] : 0u;
    \\  const uint p1 = live1 ? members[mbase + band + hy + 8u] : 0u;
    \\  device const half* x0 = X + ulong(p0) * K + hx + 16u * k_sg;
    \\  device const half* x1 = X + ulong(p1) * K + hx + 16u * k_sg;
    \\  if (MAX_M < 16u) { left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0); }
    \\#define SMALL_SM_RUN \
    \\  const half4 lx0 = live0 ? *(device const half4*)x0 : half4(half(0.0)); \
    \\  x0 += 16u; \
    \\  left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3]; \
    \\  if (MAX_M == 16u) { \
    \\    const half4 lx1 = live1 ? *(device const half4*)x1 : half4(half(0.0)); \
    \\    x1 += 16u; \
    \\    left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3]; \
    \\  } \
    \\  op.run(left, right, acc)
    \\  if (halves == 4u) {
    \\    const uint s = (2u * hy + (lane & 1u) + 15u) & 15u, s1 = (s + 1u) & 15u, sl = (lane & 8u) >> 1;
    \\    for (uint step = 0u; step < steps; ++step) {
    \\      device const uint* t0 = reinterpret_cast<const device uint*>(r0);
    \\      device const uint* t1 = reinterpret_cast<const device uint*>(r1);
    \\      r0 += ks; r1 += ks;
    \\      SMALL_DEC4(t0, t1);
    \\      SMALL_SM_RUN;
    \\    }
    \\  } else if (halves == 6u) {
    \\    const uint s = (lane & 1u) ? (3u * hy + 1u) : (hy == 0u ? 23u : 3u * hy - 1u);
    \\    const uint s1 = s == 23u ? 0u : s + 1u, s2 = s1 == 23u ? 0u : s1 + 1u;
    \\    const uint sl = ((lane & 1u) ? 0u : 16u) + ((lane & 8u) ? 6u : 0u);
    \\    for (uint step = 0u; step < steps; ++step) {
    \\      device const uint* t0 = reinterpret_cast<const device uint*>(r0);
    \\      device const uint* t1 = reinterpret_cast<const device uint*>(r1);
    \\      r0 += ks; r1 += ks;
    \\      SMALL_DEC6(t0, t1);
    \\      SMALL_SM_RUN;
    \\    }
    \\  } else if (halves == 8u) {
    \\    const uint s = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
    \\    const uint s1 = (s + 1u) & 31u, s2 = (s + 2u) & 31u, sl = lane & 8u;
    \\    for (uint step = 0u; step < steps; ++step) {
    \\      device const uint* t0 = reinterpret_cast<const device uint*>(r0);
    \\      device const uint* t1 = reinterpret_cast<const device uint*>(r1);
    \\      r0 += ks; r1 += ks;
    \\      SMALL_DEC8(t0, t1);
    \\      SMALL_SM_RUN;
    \\    }
    \\  } else {
    \\    uint maps[8];
    \\    exl3_units_maps(halves, ushort(lane), &maps[0]);
    \\    for (uint step = 0u; step < steps; ++step) {
    \\      device const uint* t0 = reinterpret_cast<const device uint*>(r0);
    \\      device const uint* t1 = reinterpret_cast<const device uint*>(r1);
    \\      r0 += ks; r1 += ks;
    \\      tfp::frag<half> b0, b1;
    \\      exl3_units_decode(0u, lut, t0, t1, &maps[0], b0, b1);
    \\      TF_UNROLL for (short e = 0; e < 8; ++e) { right[e] = b0[e]; right[8 + e] = b1[e]; }
    \\      SMALL_SM_RUN;
    \\    }
    \\  }
    \\#undef SMALL_SM_RUN
    \\  if (live0) {
    \\    const uint base = (sg * MAX_M + hy) * 32u + hx;
    \\    TF_UNROLL
    \\    for (short e = 0; e < 4; ++e) {
    \\      part[base + uint(e)] = acc[e];
    \\      part[base + 16u + uint(e)] = acc[8 + e];
    \\    }
    \\  }
    \\  if (live1) {
    \\    const uint base = (sg * MAX_M + hy + 8u) * 32u + hx;
    \\    TF_UNROLL
    \\    for (short e = 0; e < 4; ++e) {
    \\      part[base + uint(e)] = acc[4 + e];
    \\      part[base + 16u + uint(e)] = acc[12 + e];
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (band + sg < count) {
    \\    const uint pair = members[mbase + band + sg];
    \\    float v = part[sg * 32u + lane];
    \\    TF_UNROLL
    \\    for (uint o = 1u; o < 8u; ++o) v += part[(o * MAX_M + sg) * 32u + lane];
    \\    sums[ulong(pair) * a.n + w0 + lane] = v;
    \\  }
    \\  if (MAX_M == 16u && (band + sg + 8u < count)) {
    \\    const uint pair = members[mbase + band + sg + 8u];
    \\    float v = part[(sg + 8u) * 32u + lane];
    \\    TF_UNROLL
    \\    for (uint o = 1u; o < 8u; ++o) v += part[(o * MAX_M + sg + 8u) * 32u + lane];
    \\    sums[ulong(pair) * a.n + w0 + lane] = v;
    \\  }
    \\}
    \\
    \\#define SMALL_SM_K(NAME, MAX_M, NP) \
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void NAME( \
    \\    device const half* X [[buffer(0)]], device const half* lut [[buffer(1)]], \
    \\    const device TfExl3Expert* descriptors [[buffer(2)]], \
    \\    device const uint* counts [[buffer(3)]], device const uint* members [[buffer(4)]], \
    \\    device const uint* active [[buffer(5)]], device float* sums [[buffer(6)]], \
    \\    constant Exl3UnitsArgs& a [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]], \
    \\    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    \\  threadgroup float part[NP]; \
    \\  small_exl3_sm_body<MAX_M>(X, lut, descriptors, counts, members, active, sums, a, tg, sg, lane, part); \
    \\}
    \\SMALL_SM_K(tf_ink2_small_exl3_sm_m1, 1u, 256)
    \\SMALL_SM_K(tf_ink2_small_exl3_sm_m2, 2u, 512)
    \\SMALL_SM_K(tf_ink2_small_exl3_sm_m4, 4u, 1024)
    \\SMALL_SM_K(tf_ink2_small_exl3_sm_m8, 8u, 2048)
    \\SMALL_SM_K(tf_ink2_small_exl3_sm_m16, 16u, 4096)
    \\#undef SMALL_SM_K
    \\
    \\// SK=1 0B-TG-memory X-prefetched 64-row dynamic work-split direct-NAX prefill (4 SGs x 32 cols = 128 cols/TG).
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ink2_small_exl3_prefill(
    \\    device const half* X [[buffer(0)]], device const half* lut [[buffer(1)]],
    \\    const device TfExl3Expert* descriptors [[buffer(2)]],
    \\    device const uint* counts [[buffer(3)]], device const uint* members [[buffer(4)]],
    \\    device const uint* active [[buffer(5)]], device float* sums [[buffer(6)]],
    \\    constant Exl3UnitsArgs& a [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
    \\    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    \\  const uint experts_n = a.experts & 0xffffu;
    \\  const uint item = active[tg.y];
    \\  const uint expert = item & 0xffffu;
    \\  const uint band = (item >> 16u) * 64u;
    \\  if (expert >= experts_n) return;
    \\  const uint w0 = 128u * tg.x + 32u * sg;
    \\  const uint count = counts[expert];
    \\  if (band >= count || w0 >= a.n) return;
    \\  const uint K = a.k;
    \\  device const TfExl3Expert* d = descriptors + expert;
    \\  const uint steps = K / 16u;
    \\  const ulong ks = d->tile_k_stride, ns = d->tile_n_stride;
    \\  const uint tn0 = w0 / 16u;
    \\  const uint halves = d->halves;
    \\  const short2 home = tfp::frag_home(ushort(lane));
    \\  const uint hx = uint(home.x), hy = uint(home.y);
    \\  const ulong mbase = ulong(expert) * a.cap;
    \\  device const uchar* r0 = d->trellis + ulong(tn0) * ns;
    \\  device const uchar* r1 = r0 + ns;
    \\  using namespace mpp::tensor_ops;
    \\  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
    \\                                             matmul2d_descriptor::mode::multiply_accumulate);
    \\  matmul2d<shape, execution_simdgroup> op;
    \\  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
    \\  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
    \\  auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
    \\                                                             metal::remove_addrspace_t<decltype(right)>, float>();
    \\  auto acc1 = acc0; auto acc2 = acc0; auto acc3 = acc0;
    \\  const bool has1 = band + 16u < count, has2 = band + 32u < count, has3 = band + 48u < count;
    \\  const uint m0 = band + hy, m1 = m0 + 8u, m2 = m0 + 16u, m3 = m0 + 24u;
    \\  const uint m4 = m0 + 32u, m5 = m0 + 40u, m6 = m0 + 48u, m7 = m0 + 56u;
    \\  const bool live0 = m0 < count, live1 = m1 < count, live2 = m2 < count, live3 = m3 < count;
    \\  const bool live4 = m4 < count, live5 = m5 < count, live6 = m6 < count, live7 = m7 < count;
    \\  const uint p0 = live0 ? members[mbase + m0] : 0u, p1 = live1 ? members[mbase + m1] : 0u;
    \\  const uint p2 = live2 ? members[mbase + m2] : 0u, p3 = live3 ? members[mbase + m3] : 0u;
    \\  const uint p4 = live4 ? members[mbase + m4] : 0u, p5 = live5 ? members[mbase + m5] : 0u;
    \\  const uint p6 = live6 ? members[mbase + m6] : 0u, p7 = live7 ? members[mbase + m7] : 0u;
    \\  uint xo0 = p0 * K + hx, xo1 = p1 * K + hx, xo2 = p2 * K + hx, xo3 = p3 * K + hx;
    \\  uint xo4 = p4 * K + hx, xo5 = p5 * K + hx, xo6 = p6 * K + hx, xo7 = p7 * K + hx;
    \\  TF_UNROLL for (short e = 0; e < 16; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; acc2[e] = 0.0f; acc3[e] = 0.0f; }
    \\#define SMALL_PF_PREFETCH0 \
    \\  const half4 pf0 = live0 ? *(device const half4*)(X + xo0) : half4(half(0.0)); \
    \\  const half4 pf1 = live1 ? *(device const half4*)(X + xo1) : half4(half(0.0)); \
    \\  xo0 += 16u; xo1 += 16u
    \\#define SMALL_PF_MMA(L0, L1, O0, O1, ACC) \
    \\  { \
    \\    const half4 v0 = (L0) ? *(device const half4*)(X + (O0)) : half4(half(0.0)); \
    \\    const half4 v1 = (L1) ? *(device const half4*)(X + (O1)) : half4(half(0.0)); \
    \\    (O0) += 16u; (O1) += 16u; \
    \\    left[0] = v0[0]; left[1] = v0[1]; left[2] = v0[2]; left[3] = v0[3]; \
    \\    left[4] = v1[0]; left[5] = v1[1]; left[6] = v1[2]; left[7] = v1[3]; \
    \\    op.run(left, right, ACC); \
    \\  }
    \\#define SMALL_PF_STEP \
    \\  left[0] = pf0[0]; left[1] = pf0[1]; left[2] = pf0[2]; left[3] = pf0[3]; \
    \\  left[4] = pf1[0]; left[5] = pf1[1]; left[6] = pf1[2]; left[7] = pf1[3]; \
    \\  op.run(left, right, acc0); \
    \\  if (has1) SMALL_PF_MMA(live2, live3, xo2, xo3, acc1); \
    \\  if (has2) SMALL_PF_MMA(live4, live5, xo4, xo5, acc2); \
    \\  if (has3) SMALL_PF_MMA(live6, live7, xo6, xo7, acc3)
    \\#define SMALL_PF_STORE(ACC, LA, PA, LB, PB) \
    \\  if (LA) { \
    \\    device float* dst = sums + ulong(PA) * a.n + w0 + hx; \
    \\    *(device float4*)dst = float4(ACC[0], ACC[1], ACC[2], ACC[3]); \
    \\    *(device float4*)(dst + 16u) = float4(ACC[8], ACC[9], ACC[10], ACC[11]); \
    \\  } \
    \\  if (LB) { \
    \\    device float* dst = sums + ulong(PB) * a.n + w0 + hx; \
    \\    *(device float4*)dst = float4(ACC[4], ACC[5], ACC[6], ACC[7]); \
    \\    *(device float4*)(dst + 16u) = float4(ACC[12], ACC[13], ACC[14], ACC[15]); \
    \\  }
    \\  if (halves == 4u) {
    \\    const uint s = (2u * hy + (lane & 1u) + 15u) & 15u, s1 = (s + 1u) & 15u, sl = (lane & 8u) >> 1;
    \\    for (uint step = 0u; step < steps; ++step) {
    \\      SMALL_PF_PREFETCH0;
    \\      device const uint* t0 = reinterpret_cast<const device uint*>(r0);
    \\      device const uint* t1 = reinterpret_cast<const device uint*>(r1);
    \\      r0 += ks; r1 += ks;
    \\      SMALL_DEC4(t0, t1);
    \\      SMALL_PF_STEP;
    \\    }
    \\  } else if (halves == 6u) {
    \\    const uint s = (lane & 1u) ? (3u * hy + 1u) : (hy == 0u ? 23u : 3u * hy - 1u);
    \\    const uint s1 = s == 23u ? 0u : s + 1u, s2 = s1 == 23u ? 0u : s1 + 1u;
    \\    const uint sl = ((lane & 1u) ? 0u : 16u) + ((lane & 8u) ? 6u : 0u);
    \\    for (uint step = 0u; step < steps; ++step) {
    \\      SMALL_PF_PREFETCH0;
    \\      device const uint* t0 = reinterpret_cast<const device uint*>(r0);
    \\      device const uint* t1 = reinterpret_cast<const device uint*>(r1);
    \\      r0 += ks; r1 += ks;
    \\      SMALL_DEC6(t0, t1);
    \\      SMALL_PF_STEP;
    \\    }
    \\  } else if (halves == 8u) {
    \\    const uint s = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
    \\    const uint s1 = (s + 1u) & 31u, s2 = (s + 2u) & 31u, sl = lane & 8u;
    \\    for (uint step = 0u; step < steps; ++step) {
    \\      SMALL_PF_PREFETCH0;
    \\      device const uint* t0 = reinterpret_cast<const device uint*>(r0);
    \\      device const uint* t1 = reinterpret_cast<const device uint*>(r1);
    \\      r0 += ks; r1 += ks;
    \\      SMALL_DEC8(t0, t1);
    \\      SMALL_PF_STEP;
    \\    }
    \\  } else {
    \\    uint maps[8];
    \\    exl3_units_maps(halves, ushort(lane), &maps[0]);
    \\    for (uint step = 0u; step < steps; ++step) {
    \\      SMALL_PF_PREFETCH0;
    \\      device const uint* t0 = reinterpret_cast<const device uint*>(r0);
    \\      device const uint* t1 = reinterpret_cast<const device uint*>(r1);
    \\      r0 += ks; r1 += ks;
    \\      tfp::frag<half> b0, b1;
    \\      exl3_units_decode(0u, lut, t0, t1, &maps[0], b0, b1);
    \\      TF_UNROLL for (short e = 0; e < 8; ++e) { right[e] = b0[e]; right[8 + e] = b1[e]; }
    \\      SMALL_PF_STEP;
    \\    }
    \\  }
    \\  SMALL_PF_STORE(acc0, live0, p0, live1, p1);
    \\  if (has1) SMALL_PF_STORE(acc1, live2, p2, live3, p3);
    \\  if (has2) SMALL_PF_STORE(acc2, live4, p4, live5, p5);
    \\  if (has3) SMALL_PF_STORE(acc3, live6, p6, live7, p7);
    \\#undef SMALL_PF_STORE
    \\#undef SMALL_PF_STEP
    \\#undef SMALL_PF_MMA
    \\#undef SMALL_PF_PREFETCH0
    \\}
    \\#undef SMALL_DEC8
    \\#undef SMALL_DEC6
    \\#undef SMALL_DEC4
    \\
    \\// Interleaved w13 rotate_out (2x128) + clamped SwiGLU (128) + w2 rotate_in (128).
    \\[[kernel, max_total_threads_per_threadgroup(64)]] void tf_ink2_small_exl3_swiglu_rot(
    \\    device const float* sums_w13 [[buffer(0)]], const device TfExl3Expert* desc_w13 [[buffer(1)]],
    \\    const device TfExl3Expert* desc_w2 [[buffer(2)]], const device uint* ids [[buffer(3)]],
    \\    device half* down_x [[buffer(4)]], constant Exl3EpiSwigluArgs& a [[buffer(5)]],
    \\    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    \\    uint t [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
    \\  const uint pair = tg.y;
    \\  const uint inter_base = tg.x * 128u;
    \\  const uint w13_base = (2u * tg.x + sg) * 128u;
    \\  const uint expert = ids[pair];
    \\  const device TfExl3Expert* d13 = desc_w13 + expert;
    \\  threadgroup float rot[256];
    \\  threadgroup ushort act_bf[128];
    \\  float v[4];
    \\  const ulong row_w13 = ulong(pair) * (2u * a.inter);
    \\  for (uint j = 0; j < 4; ++j) v[j] = sums_w13[row_w13 + w13_base + lane + 32u * j];
    \\  tf_exl3_hadamard(v, lane);
    \\  for (uint j = 0; j < 4; ++j) {
    \\    const uint n = w13_base + lane + 32u * j;
    \\    rot[sg * 128u + lane + 32u * j] = exl3_epi_term(v[j], d13->sv, n, d13->sv_signs, d13->bias, d13->has_bias);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint c = t; c < 128u; c += 64u) {
    \\    const float g = float(bfloat(rot[2u * c]));
    \\    const float u = float(bfloat(rot[2u * c + 1u]));
    \\    const bfloat bf = bfloat(exl3_epi_swiglu(g, u, a.gate_cap, a.up_cap));
    \\    act_bf[c] = as_type<ushort>(bf);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (sg != 0u) return;
    \\  const device TfExl3Expert* d2 = desc_w2 + expert;
    \\  exl3_epi_rotate_in(act_bf, d2->su, d2->su_signs, down_x, ulong(pair) * a.inter, inter_base, lane);
    \\}
    \\
;
