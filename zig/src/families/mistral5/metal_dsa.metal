// --- DSA sparse MQA (NoPE, n_kv_heads=1, head_dim=256, index_n_heads=4, index_head_dim=128) ---

struct KvStoreArgs {
  uint rows, pos, qkv_stride, q_dim;
};

kernel void m5_kv_store(device const bfloat* qkv [[buffer(0)]],
                        device const bfloat* ik [[buffer(1)]],
                        device bfloat* k_cache [[buffer(2)]],
                        device bfloat* v_cache [[buffer(3)]],
                        device bfloat* ik_cache [[buffer(4)]],
                        constant KvStoreArgs& a [[buffer(5)]],
                        uint2 gid [[thread_position_in_grid]]) {
  const uint d = gid.x, r = gid.y;
  if (d >= 256u || r >= a.rows) return;
  const uint64_t src = uint64_t(r) * a.qkv_stride + a.q_dim;
  const uint64_t dst = uint64_t(a.pos + r) * 256u + d;
  k_cache[dst] = qkv[src + d];
  v_cache[dst] = qkv[src + 256u + d];
  if (d < 128u) ik_cache[uint64_t(a.pos + r) * 128u + d] = ik[uint64_t(r) * 128u + d];
}

struct DsaScoreArgs {
  uint rows, pos, row_off, stride, n_heads;
  float scale;
};

// Grid: (ceil(max_kv / 4), batch_rows, 1), threads: (128, 1, 1) -> 1 simdgroup (32 lanes) per key j.
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_dsa_scores(
    device const bfloat4* iq [[buffer(0)]],
    device const float* iw [[buffer(1)]],
    device const bfloat4* ik_cache [[buffer(2)]],
    device uint* scores_u [[buffer(3)]],
    constant DsaScoreArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint j = tg.x * 4u + sg;
  const uint br = tg.y;
  const uint r = a.row_off + br;
  if (br >= a.rows) return;
  const uint kv_len = a.pos + r + 1u;
  if (j >= kv_len) return;

  const float4 kv = float4(ik_cache[uint64_t(j) * 32u + lane]);
  device const float* wr = iw + uint64_t(r) * a.n_heads;
  device const bfloat4* qp = iq + uint64_t(r) * a.n_heads * 32u + lane;
  float total = 0.0f;
  for (uint hd = 0u; hd < a.n_heads; ++hd) {
    total = fma(wr[hd] * a.scale, max(0.0f, simd_sum(dot(float4(qp[hd * 32u]), kv))), total);
  }
  if (lane == 0u) {
    uint u = as_type<uint>(isnan(total) ? -INFINITY : total);
    u = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    scores_u[uint64_t(br) * a.stride + j] = u;
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Metal 4 NAX DSA indexer scores: BM=16 query rows, BN=128 keys (4 SGs x 32 keys), 0 B TG SRAM. Grid: (ceil(max_kv.
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_dsa_scores_nax(
    device const bfloat* iq [[buffer(0)]],
    device const float* iw [[buffer(1)]],
    device const bfloat* ik_cache [[buffer(2)]],
    device uint* scores_u [[buffer(3)]],
    constant DsaScoreArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint j_base = tg.x * 128u + sg * 32u;
  const uint br_base = tg.y * 16u;
  if (br_base >= a.rows) return;
  const short2 h = m5_nax_home(ushort(lane));
  const uint hy = uint(h.y), hx = uint(h.x);
  const uint br0 = br_base + hy, br1 = br0 + 8u;
  const uint r0 = a.row_off + br0, r1 = a.row_off + br1;
  const bool rok0 = br0 < a.rows, rok1 = br1 < a.rows;
  const uint max_kv = a.pos + a.row_off + min(br_base + 16u, a.rows);
  if (j_base >= max_kv) return;
  const uint j0 = j_base + hy, j1 = j0 + 8u, j2 = j0 + 16u, j3 = j0 + 24u;
  const bool jok0 = j0 < max_kv, jok1 = j1 < max_kv, jok2 = j2 < max_kv, jok3 = j3 < max_kv;

  device const float* w0p = rok0 ? (iw + uint64_t(r0) * a.n_heads) : nullptr;
  device const float* w1p = rok1 ? (iw + uint64_t(r1) * a.n_heads) : nullptr;

  float tot[16];
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) tot[e] = 0.0f;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto lq = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto rk = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  const bfloat4 zbf = bfloat4(bfloat(0.0f));
  device const bfloat* kp0 = ik_cache + uint64_t(jok0 ? j0 : 0u) * 128u + hx;
  device const bfloat* kp1 = ik_cache + uint64_t(jok1 ? j1 : 0u) * 128u + hx;
  device const bfloat* kp2 = ik_cache + uint64_t(jok2 ? j2 : 0u) * 128u + hx;
  device const bfloat* kp3 = ik_cache + uint64_t(jok3 ? j3 : 0u) * 128u + hx;

  if (a.n_heads == 4u) {
    auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lq)>, metal::remove_addrspace_t<decltype(rk)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lq)>, metal::remove_addrspace_t<decltype(rk)>, float>();
    auto acc2 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lq)>, metal::remove_addrspace_t<decltype(rk)>, float>();
    auto acc3 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lq)>, metal::remove_addrspace_t<decltype(rk)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; acc2[e] = 0.0f; acc3[e] = 0.0f; }
    device const bfloat* qb0 = iq + uint64_t(rok0 ? r0 : 0u) * 512u + hx;
    device const bfloat* qb1 = iq + uint64_t(rok1 ? r1 : 0u) * 512u + hx;
    #define M5_DSA_RUN_HD(OFF, ACC) do { \
      const bfloat4 qa = rok0 ? *(device const bfloat4*)(qb0 + (OFF) + k0) : zbf; \
      const bfloat4 qb = rok1 ? *(device const bfloat4*)(qb1 + (OFF) + k0) : zbf; \
      lq[0] = qa[0]; lq[1] = qa[1]; lq[2] = qa[2]; lq[3] = qa[3]; \
      lq[4] = qb[0]; lq[5] = qb[1]; lq[6] = qb[2]; lq[7] = qb[3]; \
      op.run(lq, rk, (ACC)); \
    } while (0)
    for (uint k0 = 0u; k0 < 128u; k0 += 16u) {
      const bfloat4 k_0 = jok0 ? *(device const bfloat4*)(kp0 + k0) : zbf;
      const bfloat4 k_1 = jok1 ? *(device const bfloat4*)(kp1 + k0) : zbf;
      const bfloat4 k_2 = jok2 ? *(device const bfloat4*)(kp2 + k0) : zbf;
      const bfloat4 k_3 = jok3 ? *(device const bfloat4*)(kp3 + k0) : zbf;
      rk[0] = k_0[0]; rk[1] = k_0[1]; rk[2] = k_0[2]; rk[3] = k_0[3];
      rk[4] = k_1[0]; rk[5] = k_1[1]; rk[6] = k_1[2]; rk[7] = k_1[3];
      rk[8] = k_2[0]; rk[9] = k_2[1]; rk[10] = k_2[2]; rk[11] = k_2[3];
      rk[12] = k_3[0]; rk[13] = k_3[1]; rk[14] = k_3[2]; rk[15] = k_3[3];
      M5_DSA_RUN_HD(0u, acc0);
      M5_DSA_RUN_HD(128u, acc1);
      M5_DSA_RUN_HD(256u, acc2);
      M5_DSA_RUN_HD(384u, acc3);
    }
    #undef M5_DSA_RUN_HD
    const float4 w0 = rok0 ? (*(device const float4*)w0p * a.scale) : float4(0.0f);
    const float4 w1 = rok1 ? (*(device const float4*)w1p * a.scale) : float4(0.0f);
    auto comb = [](float4 w, float a0, float a1, float a2, float a3) -> float {
      float t = fma(w.x, max(0.0f, a0), 0.0f);
      t = fma(w.y, max(0.0f, a1), t);
      t = fma(w.z, max(0.0f, a2), t);
      return fma(w.w, max(0.0f, a3), t);
    };
    #pragma clang loop unroll(full)
    for (short e = 0; e < 4; ++e) {
      tot[e] = comb(w0, acc0[e], acc1[e], acc2[e], acc3[e]);
      tot[8 + e] = comb(w0, acc0[8 + e], acc1[8 + e], acc2[8 + e], acc3[8 + e]);
      tot[4 + e] = comb(w1, acc0[4 + e], acc1[4 + e], acc2[4 + e], acc3[4 + e]);
      tot[12 + e] = comb(w1, acc0[12 + e], acc1[12 + e], acc2[12 + e], acc3[12 + e]);
    }
  } else {
    for (uint hd = 0u; hd < a.n_heads; ++hd) {
      auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lq)>, metal::remove_addrspace_t<decltype(rk)>, float>();
      #pragma clang loop unroll(full)
      for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
      device const bfloat* qp0 = iq + (uint64_t(rok0 ? r0 : 0u) * a.n_heads + hd) * 128u + hx;
      device const bfloat* qp1 = iq + (uint64_t(rok1 ? r1 : 0u) * a.n_heads + hd) * 128u + hx;
      for (uint k0 = 0u; k0 < 128u; k0 += 16u) {
        const bfloat4 qa = rok0 ? *(device const bfloat4*)(qp0 + k0) : zbf;
        const bfloat4 qb = rok1 ? *(device const bfloat4*)(qp1 + k0) : zbf;
        lq[0] = qa[0]; lq[1] = qa[1]; lq[2] = qa[2]; lq[3] = qa[3];
        lq[4] = qb[0]; lq[5] = qb[1]; lq[6] = qb[2]; lq[7] = qb[3];
        const bfloat4 k_0 = jok0 ? *(device const bfloat4*)(kp0 + k0) : zbf;
        const bfloat4 k_1 = jok1 ? *(device const bfloat4*)(kp1 + k0) : zbf;
        const bfloat4 k_2 = jok2 ? *(device const bfloat4*)(kp2 + k0) : zbf;
        const bfloat4 k_3 = jok3 ? *(device const bfloat4*)(kp3 + k0) : zbf;
        rk[0] = k_0[0]; rk[1] = k_0[1]; rk[2] = k_0[2]; rk[3] = k_0[3];
        rk[4] = k_1[0]; rk[5] = k_1[1]; rk[6] = k_1[2]; rk[7] = k_1[3];
        rk[8] = k_2[0]; rk[9] = k_2[1]; rk[10] = k_2[2]; rk[11] = k_2[3];
        rk[12] = k_3[0]; rk[13] = k_3[1]; rk[14] = k_3[2]; rk[15] = k_3[3];
        op.run(lq, rk, acc);
      }
      const float f0 = rok0 ? (w0p[hd] * a.scale) : 0.0f;
      const float f1 = rok1 ? (w1p[hd] * a.scale) : 0.0f;
      #pragma clang loop unroll(full)
      for (short e = 0; e < 4; ++e) {
        tot[e] = fma(f0, max(0.0f, acc[e]), tot[e]);
        tot[8 + e] = fma(f0, max(0.0f, acc[8 + e]), tot[8 + e]);
        tot[4 + e] = fma(f1, max(0.0f, acc[4 + e]), tot[4 + e]);
        tot[12 + e] = fma(f1, max(0.0f, acc[12 + e]), tot[12 + e]);
      }
    }
  }

  auto enc = [](float v) -> uint {
    uint u = as_type<uint>(isnan(v) ? -INFINITY : v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
  };
  auto store_r = [&](uint br, uint r, bool rok, short o_lo, short o_hi) {
    if (!rok) return;
    const uint kv_len = a.pos + r + 1u;
    device uint* dst = scores_u + uint64_t(br) * a.stride;
    const uint c_lo = j_base + hx, c_hi = c_lo + 16u;
    if (c_lo + 4u <= kv_len) {
      *(device uint4*)(dst + c_lo) = uint4(enc(tot[o_lo]), enc(tot[o_lo + 1]), enc(tot[o_lo + 2]), enc(tot[o_lo + 3]));
    } else {
      for (uint e = 0u; e < 4u; ++e) if (c_lo + e < kv_len) dst[c_lo + e] = enc(tot[o_lo + short(e)]);
    }
    if (c_hi + 4u <= kv_len) {
      *(device uint4*)(dst + c_hi) = uint4(enc(tot[o_hi]), enc(tot[o_hi + 1]), enc(tot[o_hi + 2]), enc(tot[o_hi + 3]));
    } else {
      for (uint e = 0u; e < 4u; ++e) if (c_hi + e < kv_len) dst[c_hi + e] = enc(tot[o_hi + short(e)]);
    }
  };
  store_r(br0, r0, rok0, 0, 8);
  store_r(br1, r1, rok1, 4, 12);
}
#endif

struct DsaTopkArgs {
  uint rows, pos, row_off, stride, topk;
};

// Exact 4-pass 256-bin radix select per row. Grid: (batch_rows, 1, 1), threads: (256, 1, 1).
kernel void m5_dsa_topk(device const uint* scores_u [[buffer(0)]],
                        device uint* out_idx [[buffer(1)]],
                        constant DsaTopkArgs& a [[buffer(2)]],
                        uint br [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  if (br >= a.rows) return;
  const uint r = a.row_off + br;
  const uint kv_len = a.pos + r + 1u;
  if (kv_len <= a.topk) return;
  device const uint* su = scores_u + uint64_t(br) * a.stride;
  device uint* dst = out_idx + uint64_t(r) * a.topk;

  threadgroup atomic_uint hist[256];
  threadgroup uint sg_tot[8];
  threadgroup uint chosen_prefix;
  threadgroup uint chosen_rem;

  if (tid == 0u) {
    chosen_prefix = 0u;
    chosen_rem = a.topk;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int pass = 0; pass < 4; ++pass) {
    const uint shift = uint(24 - pass * 8);
    const uint mask = pass == 0 ? 0u : (~0u << (shift + 8u));
    const uint pref = chosen_prefix;
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < kv_len; j += 256u) {
      const uint u = su[j];
      if ((u & mask) == pref) {
        atomic_fetch_add_explicit(&hist[(u >> shift) & 255u], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Parallel descending prefix sum over 256 bins (bin = 255 - tid).
    const uint rev_b = 255u - tid;
    const uint cnt = atomic_load_explicit(&hist[rev_b], memory_order_relaxed);
    const uint incl = simd_prefix_inclusive_sum(cnt);
    if (lane == 31u) sg_tot[sg] = incl;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0u;
    for (uint g = 0u; g < sg; ++g) base += sg_tot[g];
    const uint hi = base + incl;
    const uint lo = hi - cnt;
    const uint rem = chosen_rem;
    if (lo < rem && rem <= hi) {
      chosen_prefix = pref | (rev_b << shift);
      chosen_rem = rem - lo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Deterministic ascending compaction via chunked prefix sums (no atomic races on order or ties).
  const uint thresh = chosen_prefix;
  const uint rem_eq = chosen_rem;
  uint eq_seen = 0u;
  uint out_pos = 0u;
  for (uint base = 0u; base < kv_len && out_pos < a.topk; base += 256u) {
    const uint j = base + tid;
    const uint u = (j < kv_len) ? su[j] : 0u;
    const bool gt = (j < kv_len) && (u > thresh);
    const bool eq = (j < kv_len) && (u == thresh);
    const uint eq_ex = simd_prefix_exclusive_sum(uint(eq));
    if (lane == 31u) sg_tot[sg] = eq_ex + uint(eq);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint eq_base = 0u, eq_total = 0u;
    for (uint g = 0u; g < 8u; ++g) {
      if (g < sg) eq_base += sg_tot[g];
      eq_total += sg_tot[g];
    }
    const bool take = gt || (eq && (eq_seen + eq_base + eq_ex) < rem_eq);
    eq_seen += eq_total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tk_ex = simd_prefix_exclusive_sum(uint(take));
    if (lane == 31u) sg_tot[sg] = tk_ex + uint(take);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tk_base = 0u, tk_total = 0u;
    for (uint g = 0u; g < 8u; ++g) {
      if (g < sg) tk_base += sg_tot[g];
      tk_total += sg_tot[g];
    }
    if (take && (out_pos + tk_base + tk_ex) < a.topk) {
      dst[out_pos + tk_base + tk_ex] = j;
    }
    out_pos += tk_total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

