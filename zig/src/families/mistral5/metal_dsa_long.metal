// --- Long-context DSA kernels: multi-row shared-ik scores, opt-in INT8 ik_cache, and multi-TG parallel radix topk ---

// Store exact BF16 K/V and per-token INT8+FP32-scale indexer keys (TF_M5_IK_Q8=1). Grid: (1, rows, 1), TG: (256,1,1).
[[kernel, max_total_threads_per_threadgroup(256)]] void m5_kv_store_ik8(
    device const bfloat* qkv [[buffer(0)]],
    device const bfloat4* ik [[buffer(1)]],
    device bfloat* k_cache [[buffer(2)]],
    device bfloat* v_cache [[buffer(3)]],
    device char4* ik_cache_q8 [[buffer(4)]],
    device float* ik_scale [[buffer(5)]],
    constant KvStoreArgs& a [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint d = gid.x, r = gid.y;
  if (d >= 256u || r >= a.rows) return;
  const uint64_t src = uint64_t(r) * a.qkv_stride + a.q_dim;
  const uint64_t dst = uint64_t(a.pos + r) * 256u + d;
  k_cache[dst] = qkv[src + d];
  v_cache[dst] = qkv[src + 256u + d];
  if (sg == 0u) {
    const float4 v = float4(ik[uint64_t(r) * 32u + lane]);
    const float am = simd_max(max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w))));
    const float sc = am > 0.0f ? (am / 127.0f) : 0.0f;
    const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
    const float4 qf = clamp(rint(v * inv), -127.0f, 127.0f);
    ik_cache_q8[uint64_t(a.pos + r) * 32u + lane] = char4(char(int(qf.x)), char(int(qf.y)), char(int(qf.z)), char(int(qf.w)));
    if (lane == 0u) ik_scale[a.pos + r] = sc;
  }
}

// Multi-row DSA indexer scores sharing one ik_cache load across RB rows (bit-identical to m5_dsa_scores).
template <int RB>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_dsa_scores_mr_impl(
    device const bfloat4* iq [[buffer(0)]],
    device const float* iw [[buffer(1)]],
    device const bfloat4* ik_cache [[buffer(2)]],
    device uint* scores_u [[buffer(3)]],
    constant DsaScoreArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint j = tg.x * 4u + sg;
  const uint br0 = tg.y * uint(RB);
  if (br0 >= a.rows) return;
  const uint max_br = min(br0 + uint(RB), a.rows);
  const uint max_kv = a.pos + a.row_off + max_br;
  if (j >= max_kv) return;

  const float4 kv = float4(ik_cache[uint64_t(j) * 32u + lane]);
  #pragma clang loop unroll(full)
  for (int ri = 0; ri < RB; ++ri) {
    const uint br = br0 + uint(ri);
    if (br >= a.rows) break;
    const uint r = a.row_off + br;
    const uint kv_len = a.pos + r + 1u;
    if (j >= kv_len) continue;
    device const bfloat4* qp = iq + uint64_t(r) * a.n_heads * 32u + lane;
    float total = 0.0f;
    if (a.n_heads == 4u) {
      const float4 w = ((device const float4*)iw)[r] * a.scale;
      total = fma(w.x, max(0.0f, simd_sum(dot(float4(qp[0]), kv))), total);
      total = fma(w.y, max(0.0f, simd_sum(dot(float4(qp[32]), kv))), total);
      total = fma(w.z, max(0.0f, simd_sum(dot(float4(qp[64]), kv))), total);
      total = fma(w.w, max(0.0f, simd_sum(dot(float4(qp[96]), kv))), total);
    } else {
      device const float* wr = iw + uint64_t(r) * a.n_heads;
      for (uint hd = 0u; hd < a.n_heads; ++hd) {
        total = fma(wr[hd] * a.scale, max(0.0f, simd_sum(dot(float4(qp[hd * 32u]), kv))), total);
      }
    }
    if (lane == 0u) {
      uint u = as_type<uint>(isnan(total) ? -INFINITY : total);
      u = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
      scores_u[uint64_t(br) * a.stride + j] = u;
    }
  }
}

template [[host_name("m5_dsa_scores_r4")]] kernel void m5_dsa_scores_mr_impl<4>(
    device const bfloat4*, device const float*, device const bfloat4*, device uint*, constant DsaScoreArgs&, uint2, uint, uint);
template [[host_name("m5_dsa_scores_r8")]] kernel void m5_dsa_scores_mr_impl<8>(
    device const bfloat4*, device const float*, device const bfloat4*, device uint*, constant DsaScoreArgs&, uint2, uint, uint);

// INT8 ik_cache DSA indexer scores (single-row RB=1 and multi-row RB=4/8, bit-identical across RB).
template <int RB>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_dsa_scores_ik8_impl(
    device const bfloat4* iq [[buffer(0)]],
    device const float* iw [[buffer(1)]],
    device const char4* ik_cache_q8 [[buffer(2)]],
    device const float* ik_scale [[buffer(3)]],
    device uint* scores_u [[buffer(4)]],
    constant DsaScoreArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint j = tg.x * 4u + sg;
  const uint br0 = tg.y * uint(RB);
  if (br0 >= a.rows) return;
  const uint max_br = min(br0 + uint(RB), a.rows);
  const uint max_kv = a.pos + a.row_off + max_br;
  if (j >= max_kv) return;

  const float4 kv = float4(ik_cache_q8[uint64_t(j) * 32u + lane]) * ik_scale[j];
  #pragma clang loop unroll(full)
  for (int ri = 0; ri < RB; ++ri) {
    const uint br = br0 + uint(ri);
    if (br >= a.rows) break;
    const uint r = a.row_off + br;
    const uint kv_len = a.pos + r + 1u;
    if (j >= kv_len) continue;
    device const bfloat4* qp = iq + uint64_t(r) * a.n_heads * 32u + lane;
    float total = 0.0f;
    if (a.n_heads == 4u) {
      const float4 w = ((device const float4*)iw)[r] * a.scale;
      total = fma(w.x, max(0.0f, simd_sum(dot(float4(qp[0]), kv))), total);
      total = fma(w.y, max(0.0f, simd_sum(dot(float4(qp[32]), kv))), total);
      total = fma(w.z, max(0.0f, simd_sum(dot(float4(qp[64]), kv))), total);
      total = fma(w.w, max(0.0f, simd_sum(dot(float4(qp[96]), kv))), total);
    } else {
      device const float* wr = iw + uint64_t(r) * a.n_heads;
      for (uint hd = 0u; hd < a.n_heads; ++hd) {
        total = fma(wr[hd] * a.scale, max(0.0f, simd_sum(dot(float4(qp[hd * 32u]), kv))), total);
      }
    }
    if (lane == 0u) {
      uint u = as_type<uint>(isnan(total) ? -INFINITY : total);
      u = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
      scores_u[uint64_t(br) * a.stride + j] = u;
    }
  }
}

template [[host_name("m5_dsa_scores_ik8")]] kernel void m5_dsa_scores_ik8_impl<1>(
    device const bfloat4*, device const float*, device const char4*, device const float*, device uint*, constant DsaScoreArgs&, uint2, uint, uint);
template [[host_name("m5_dsa_scores_ik8_r4")]] kernel void m5_dsa_scores_ik8_impl<4>(
    device const bfloat4*, device const float*, device const char4*, device const float*, device uint*, constant DsaScoreArgs&, uint2, uint, uint);
template [[host_name("m5_dsa_scores_ik8_r8")]] kernel void m5_dsa_scores_ik8_impl<8>(
    device const bfloat4*, device const float*, device const char4*, device const float*, device uint*, constant DsaScoreArgs&, uint2, uint, uint);

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Metal 4 NAX DSA indexer scores reading INT8 ik_cache + FP32 scale (TF_M5_IK_Q8=1).
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_dsa_scores_nax_ik8(
    device const bfloat* iq [[buffer(0)]],
    device const float* iw [[buffer(1)]],
    device const char* ik_cache_q8 [[buffer(2)]],
    device const float* ik_scale [[buffer(3)]],
    device uint* scores_u [[buffer(4)]],
    constant DsaScoreArgs& a [[buffer(5)]],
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
  const float ks0 = jok0 ? ik_scale[j0] : 0.0f;
  const float ks1 = jok1 ? ik_scale[j1] : 0.0f;
  const float ks2 = jok2 ? ik_scale[j2] : 0.0f;
  const float ks3 = jok3 ? ik_scale[j3] : 0.0f;

  float tot[16];
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) tot[e] = 0.0f;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto lq = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto rk = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  const bfloat4 zbf = bfloat4(bfloat(0.0f));
  device const char* kp0 = ik_cache_q8 + uint64_t(jok0 ? j0 : 0u) * 128u + hx;
  device const char* kp1 = ik_cache_q8 + uint64_t(jok1 ? j1 : 0u) * 128u + hx;
  device const char* kp2 = ik_cache_q8 + uint64_t(jok2 ? j2 : 0u) * 128u + hx;
  device const char* kp3 = ik_cache_q8 + uint64_t(jok3 ? j3 : 0u) * 128u + hx;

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
      const bfloat4 k_0 = jok0 ? bfloat4(float4(*(device const char4*)(kp0 + k0)) * ks0) : zbf;
      const bfloat4 k_1 = jok1 ? bfloat4(float4(*(device const char4*)(kp1 + k0)) * ks1) : zbf;
      const bfloat4 k_2 = jok2 ? bfloat4(float4(*(device const char4*)(kp2 + k0)) * ks2) : zbf;
      const bfloat4 k_3 = jok3 ? bfloat4(float4(*(device const char4*)(kp3 + k0)) * ks3) : zbf;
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
        const bfloat4 k_0 = jok0 ? bfloat4(float4(*(device const char4*)(kp0 + k0)) * ks0) : zbf;
        const bfloat4 k_1 = jok1 ? bfloat4(float4(*(device const char4*)(kp1 + k0)) * ks1) : zbf;
        const bfloat4 k_2 = jok2 ? bfloat4(float4(*(device const char4*)(kp2 + k0)) * ks2) : zbf;
        const bfloat4 k_3 = jok3 ? bfloat4(float4(*(device const char4*)(kp3 + k0)) * ks3) : zbf;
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

struct DsaTopkPartArgs {
  uint rows, pos, row_off, stride, topk, parts, pass, _pad;
};

// Multi-TG parallel radix topk (kv_len > 8192), step 1: zero global_hist[br][0..255] and init state[br]={0, topk}.
kernel void m5_dsa_topk_init(device uint* global_hist [[buffer(0)]],
                             device uint* state [[buffer(1)]],
                             constant DsaTopkPartArgs& a [[buffer(2)]],
                             uint br [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
  if (br >= a.rows) return;
  global_hist[br * 256u + tid] = 0u;
  if (tid == 0u) {
    state[br * 2u + 0u] = 0u;
    state[br * 2u + 1u] = a.topk;
  }
}

// 2) Histogram pass (pass = 0..3): Grid (parts, br, 1), TG (256, 1, 1).
kernel void m5_dsa_topk_hist(device const uint* scores_u [[buffer(0)]],
                             device const uint* state [[buffer(1)]],
                             device atomic_uint* global_hist [[buffer(2)]],
                             constant DsaTopkPartArgs& a [[buffer(3)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
  const uint p = tg.x, br = tg.y;
  if (br >= a.rows || p >= a.parts) return;
  const uint r = a.row_off + br;
  const uint kv_len = a.pos + r + 1u;
  if (kv_len <= a.topk) return;
  const uint chunk = (kv_len + a.parts - 1u) / a.parts;
  const uint start = p * chunk;
  const uint end = min(kv_len, start + chunk);
  if (start >= end) return;

  const uint shift = 24u - a.pass * 8u;
  const uint mask = a.pass == 0u ? 0u : (~0u << (shift + 8u));
  const uint pref = state[br * 2u + 0u];
  device const uint* su = scores_u + uint64_t(br) * a.stride;

  threadgroup atomic_uint lhist[256];
  atomic_store_explicit(&lhist[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = start + tid; j < end; j += 256u) {
    const uint u = su[j];
    if ((u & mask) == pref) {
      atomic_fetch_add_explicit(&lhist[(u >> shift) & 255u], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint c = atomic_load_explicit(&lhist[tid], memory_order_relaxed);
  if (c != 0u) {
    atomic_fetch_add_explicit(&global_hist[br * 256u + tid], c, memory_order_relaxed);
  }
}

// 3) Pick winning radix bin for pass = 0..3 and reset global_hist for next pass: Grid (br, 1, 1), TG (256, 1, 1).
kernel void m5_dsa_topk_pick(device uint* global_hist [[buffer(0)]],
                             device uint* state [[buffer(1)]],
                             constant DsaTopkPartArgs& a [[buffer(2)]],
                             uint br [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  if (br >= a.rows) return;
  const uint rev_b = 255u - tid;
  const uint cnt = global_hist[br * 256u + rev_b];
  global_hist[br * 256u + rev_b] = 0u;
  const uint r = a.row_off + br;
  const uint kv_len = a.pos + r + 1u;
  if (kv_len <= a.topk) return;

  threadgroup uint sg_tot[8];
  const uint incl = simd_prefix_inclusive_sum(cnt);
  if (lane == 31u) sg_tot[sg] = incl;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint base = 0u;
  for (uint g = 0u; g < sg; ++g) base += sg_tot[g];
  const uint hi = base + incl;
  const uint lo = hi - cnt;
  const uint pref = state[br * 2u + 0u];
  const uint rem = state[br * 2u + 1u];
  const uint shift = 24u - a.pass * 8u;
  if (lo < rem && rem <= hi) {
    state[br * 2u + 0u] = pref | (rev_b << shift);
    state[br * 2u + 1u] = rem - lo;
  }
}

// 4) Count (gt, eq) per block without atomics: Grid (parts, br, 1), TG (256, 1, 1).
kernel void m5_dsa_topk_count(device const uint* scores_u [[buffer(0)]],
                              device const uint* state [[buffer(1)]],
                              device uint2* blk_cnt [[buffer(2)]],
                              constant DsaTopkPartArgs& a [[buffer(3)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  const uint p = tg.x, br = tg.y;
  if (br >= a.rows || p >= a.parts) return;
  const uint r = a.row_off + br;
  const uint kv_len = a.pos + r + 1u;
  if (kv_len <= a.topk) return;
  const uint chunk = (kv_len + a.parts - 1u) / a.parts;
  const uint start = p * chunk;
  const uint end = min(kv_len, start + chunk);
  const uint thresh = state[br * 2u + 0u];
  device const uint* su = scores_u + uint64_t(br) * a.stride;

  uint my_gt = 0u, my_eq = 0u;
  for (uint j = start + tid; j < end; j += 256u) {
    const uint u = su[j];
    my_gt += uint(u > thresh);
    my_eq += uint(u == thresh);
  }
  const uint s_gt = simd_sum(my_gt);
  const uint s_eq = simd_sum(my_eq);
  threadgroup uint tg_gt[8];
  threadgroup uint tg_eq[8];
  if (lane == 0u) {
    tg_gt[sg] = s_gt;
    tg_eq[sg] = s_eq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint tot_gt = 0u, tot_eq = 0u;
    for (uint g = 0u; g < 8u; ++g) {
      tot_gt += tg_gt[g];
      tot_eq += tg_eq[g];
    }
    blk_cnt[br * a.parts + p] = uint2(tot_gt, tot_eq);
  }
}

// 5) Deterministic ascending emission per block (skips empty blocks): Grid (parts, br, 1), TG (256, 1, 1).
kernel void m5_dsa_topk_emit(device const uint* scores_u [[buffer(0)]],
                             device const uint* state [[buffer(1)]],
                             device const uint2* blk_cnt [[buffer(2)]],
                             device uint* out_idx [[buffer(3)]],
                             constant DsaTopkPartArgs& a [[buffer(4)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  const uint p = tg.x, br = tg.y;
  if (br >= a.rows || p >= a.parts) return;
  const uint r = a.row_off + br;
  const uint kv_len = a.pos + r + 1u;
  if (kv_len <= a.topk) return;
  const uint chunk = (kv_len + a.parts - 1u) / a.parts;
  const uint start = p * chunk;
  const uint end = min(kv_len, start + chunk);
  if (start >= end) return;

  const uint thresh = state[br * 2u + 0u];
  const uint rem_eq = state[br * 2u + 1u];
  threadgroup uint sh_eq_before;
  threadgroup uint sh_out_before;
  threadgroup uint sh_active;
  if (tid == 0u) {
    uint gt_b = 0u, eq_b = 0u;
    device const uint2* bc = blk_cnt + br * a.parts;
    for (uint q = 0u; q < p; ++q) {
      gt_b += bc[q].x;
      eq_b += bc[q].y;
    }
    const uint2 mine = bc[p];
    sh_eq_before = eq_b;
    sh_out_before = gt_b + min(eq_b, rem_eq);
    sh_active = uint(mine.x > 0u || (mine.y > 0u && eq_b < rem_eq));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sh_active == 0u) return;

  device const uint* su = scores_u + uint64_t(br) * a.stride;
  device uint* dst = out_idx + uint64_t(r) * a.topk;
  threadgroup uint sg_tot[8];
  uint eq_seen = sh_eq_before;
  uint out_pos = sh_out_before;
  for (uint base = start; base < end && out_pos < a.topk; base += 256u) {
    const uint j = base + tid;
    const bool ok = j < end;
    const uint u = ok ? su[j] : 0u;
    const bool gt = ok && (u > thresh);
    const bool eq = ok && (u == thresh);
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
