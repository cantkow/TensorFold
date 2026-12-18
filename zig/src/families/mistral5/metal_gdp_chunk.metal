#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// --- Chunkwise WY Parallel Gated DeltaProduct (nh=3 flattened to 3*T, C=64, DK=128, DV=64) on Metal 4 NAX ---

struct GdpChunkArgs {
  uint rows, n_heads, q_dim, k_dim, qkv_c, qkv_stride, db_stride, nc;
  float decay_lower_bound;
  uint _pad;
  uint64_t off_q, off_k, off_v, off_w, off_u, off_kdt, off_m, off_lg, off_bt, off_gend;
};

// Stage 1: Fused row-parallel Conv1d+SiLU + L2-norm + scatter into flattened 3*rows GDN layout (padded to nc*64)..
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_gdp_chunk_prep(
    device const bfloat* qkv_in [[buffer(0)]],
    device const bfloat4* conv_w [[buffer(1)]],
    device const bfloat* conv_state [[buffer(2)]],
    device const float* db [[buffer(3)]],
    device const float* a_log [[buffer(4)]],
    device const float* dt_bias [[buffer(5)]],
    device uchar* scr [[buffer(6)]],
    constant GdpChunkArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint DK = 128u, DV = 64u;
  const uint h = tg.x, t = tg.y;
  const uint s_pad = a.nc * 64u;
  const uint s0 = t * 3u;
  if (h >= a.n_heads || s0 >= s_pad) return;

  device bfloat* Q_buf = reinterpret_cast<device bfloat*>(scr + a.off_q) + uint64_t(h) * s_pad * DK;
  device bfloat* K_buf = reinterpret_cast<device bfloat*>(scr + a.off_k) + uint64_t(h) * s_pad * DK;
  device bfloat* V_buf = reinterpret_cast<device bfloat*>(scr + a.off_v) + uint64_t(h) * s_pad * DV;
  device float* LG_buf = reinterpret_cast<device float*>(scr + a.off_lg) + uint64_t(h) * s_pad;
  device float* BT_buf = reinterpret_cast<device float*>(scr + a.off_bt) + uint64_t(h) * s_pad;

  if (t >= a.rows) {
    #pragma clang loop unroll(full)
    for (uint hh = 0u; hh < 3u; ++hh) {
      const uint s = s0 + hh;
      if (s < s_pad) {
        Q_buf[uint64_t(s) * DK + tid] = bfloat(0.0f);
        K_buf[uint64_t(s) * DK + tid] = bfloat(0.0f);
        if (tid < DV) V_buf[uint64_t(s) * DV + tid] = bfloat(0.0f);
        if (tid == 0u) { LG_buf[s] = 0.0f; BT_buf[s] = 0.0f; }
      }
    }
    return;
  }

  auto conv_silu = [&](uint c) -> float {
    const float4 w = float4(conv_w[c]);
    const float x0 = (t >= 3u) ? float(qkv_in[uint64_t(t - 3u) * a.qkv_stride + c]) : float(conv_state[c * 3u + t]);
    const float x1 = (t >= 2u) ? float(qkv_in[uint64_t(t - 2u) * a.qkv_stride + c]) : float(conv_state[c * 3u + t + 1u]);
    const float x2 = (t >= 1u) ? float(qkv_in[uint64_t(t - 1u) * a.qkv_stride + c]) : float(conv_state[c * 3u + 2u]);
    const float x3 = float(qkv_in[uint64_t(t) * a.qkv_stride + c]);
    const float y = fma(x3, w.w, fma(x2, w.z, fma(x1, w.y, x0 * w.x)));
    return float(bfloat(y * m5_sigmoid(y)));
  };

  const float qv = conv_silu(h * DK + tid);
  const uint kb = a.q_dim + h * 3u * DK + tid;
  const float k0 = conv_silu(kb);
  const float k1 = conv_silu(kb + DK);
  const float k2 = conv_silu(kb + 2u * DK);

  threadgroup float4 sg_sq[4];
  const float4 my_sq = float4(simd_sum(qv * qv), simd_sum(k0 * k0), simd_sum(k1 * k1), simd_sum(k2 * k2));
  if (lane == 0u) sg_sq[sg] = my_sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float4 tot = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3] + 1e-6f;
  const float iq = metal::rsqrt(tot.x) * 0.08838834764831845f; // 1 / sqrt(128)
  const float ik0 = metal::rsqrt(tot.y), ik1 = metal::rsqrt(tot.z), ik2 = metal::rsqrt(tot.w);

  Q_buf[uint64_t(s0 + 0u) * DK + tid] = bfloat(0.0f);
  Q_buf[uint64_t(s0 + 1u) * DK + tid] = bfloat(0.0f);
  Q_buf[uint64_t(s0 + 2u) * DK + tid] = bfloat(qv * iq);
  K_buf[uint64_t(s0 + 0u) * DK + tid] = bfloat(k0 * ik0);
  K_buf[uint64_t(s0 + 1u) * DK + tid] = bfloat(k1 * ik1);
  K_buf[uint64_t(s0 + 2u) * DK + tid] = bfloat(k2 * ik2);

  if (tid < DV) {
    const uint vb = a.q_dim + a.k_dim + h * 3u * DV + tid;
    V_buf[uint64_t(s0 + 0u) * DV + tid] = bfloat(conv_silu(vb));
    V_buf[uint64_t(s0 + 1u) * DV + tid] = bfloat(conv_silu(vb + DV));
    V_buf[uint64_t(s0 + 2u) * DV + tid] = bfloat(conv_silu(vb + 2u * DV));
  }
  if (tid == 0u) {
    device const float* dbt = db + uint64_t(t) * a.db_stride;
    const float lg = max(-metal::exp(a_log[h]) * m5_softplus(dbt[h] + dt_bias[h]), a.decay_lower_bound);
    LG_buf[s0 + 0u] = lg;
    LG_buf[s0 + 1u] = 0.0f;
    LG_buf[s0 + 2u] = 0.0f;
    device const float* bh = dbt + a.n_heads + h * 3u;
    BT_buf[s0 + 0u] = m5_sigmoid(bh[0]);
    BT_buf[s0 + 1u] = m5_sigmoid(bh[1]);
    BT_buf[s0 + 2u] = m5_sigmoid(bh[2]);
  }
}

// Stage 2: Parallel WY prep per (h, chunk) on Metal 4 NAX: T=(I+A)^-1, M, W, U, Qd, KdT. Grid: (n_heads, nc, 1), t.
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_gdp_chunk_wy(
    device uchar* scr [[buffer(0)]],
    constant GdpChunkArgs& a [[buffer(1)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint C = 64u, DK = 128u, DV = 64u;
  const uint hv = tg.x, ch = tg.y;
  if (hv >= a.n_heads || ch >= a.nc) return;
  const uint s_pad = a.nc * C;
  const uint64_t row_base = uint64_t(hv) * s_pad + uint64_t(ch) * C;

  device bfloat* Q_c = reinterpret_cast<device bfloat*>(scr + a.off_q) + row_base * DK;
  device const bfloat* K_c = reinterpret_cast<device const bfloat*>(scr + a.off_k) + row_base * DK;
  device const bfloat* V_c = reinterpret_cast<device const bfloat*>(scr + a.off_v) + row_base * DV;
  device bfloat* W_c = reinterpret_cast<device bfloat*>(scr + a.off_w) + row_base * DK;
  device bfloat* U_c = reinterpret_cast<device bfloat*>(scr + a.off_u) + row_base * DV;
  device bfloat* KdT_c = reinterpret_cast<device bfloat*>(scr + a.off_kdt) + (uint64_t(hv) * a.nc + ch) * DK * C;
  device bfloat* M_c = reinterpret_cast<device bfloat*>(scr + a.off_m) + (uint64_t(hv) * a.nc + ch) * C * C;
  device const float* LG_c = reinterpret_cast<device const float*>(scr + a.off_lg) + row_base;
  device const float* BT_c = reinterpret_cast<device const float*>(scr + a.off_bt) + row_base;
  device float* Gend_buf = reinterpret_cast<device float*>(scr + a.off_gend);

  threadgroup float Tm[C * C];
  threadgroup float Tmp[32u * 32u];
  threadgroup float Gp[C];
  threadgroup float Bt[C];
  threadgroup float ExpG[C];

  if (tid < C) { Gp[tid] = LG_c[tid]; Bt[tid] = BT_c[tid]; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float acc = 0.0f;
    for (uint i = 0u; i < C; ++i) { acc += Gp[i]; Gp[i] = acc; }
    Gend_buf[uint64_t(hv) * a.nc + ch] = metal::exp(acc);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < C) ExpG[tid] = metal::exp(Gp[tid]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const short2 h = m5_nax_home(ushort(lane));
  const uint r0 = sg * 16u;
  using namespace mpp::tensor_ops;
  {
    constexpr auto shape_nt = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape_nt, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto kk0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto kk1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto qk0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto qk1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { kk0[e] = 0.0f; kk1[e] = 0.0f; qk0[e] = 0.0f; qk1[e] = 0.0f; }

    auto load_l = [&](thread decltype(left)& dst_l, device const bfloat* mat, uint mr, uint mc) {
      device const bfloat* p0 = mat + uint64_t(mr + uint(h.y)) * DK + mc + uint(h.x);
      const bfloat4 v0 = *(device const bfloat4*)p0;
      const bfloat4 v1 = *(device const bfloat4*)(p0 + 8u * DK);
      dst_l[0] = v0[0]; dst_l[1] = v0[1]; dst_l[2] = v0[2]; dst_l[3] = v0[3];
      dst_l[4] = v1[0]; dst_l[5] = v1[1]; dst_l[6] = v1[2]; dst_l[7] = v1[3];
    };
    auto load_r = [&](thread decltype(right)& dst_r, device const bfloat* mat, uint nr, uint mc) {
      device const bfloat* p0 = mat + uint64_t(nr + uint(h.y)) * DK + mc + uint(h.x);
      device const bfloat* p1 = p0 + 16u * DK;
      const bfloat4 v0 = *(device const bfloat4*)p0, v1 = *(device const bfloat4*)(p0 + 8u * DK);
      const bfloat4 v2 = *(device const bfloat4*)p1, v3 = *(device const bfloat4*)(p1 + 8u * DK);
      dst_r[0] = v0[0]; dst_r[1] = v0[1]; dst_r[2] = v0[2]; dst_r[3] = v0[3];
      dst_r[4] = v1[0]; dst_r[5] = v1[1]; dst_r[6] = v1[2]; dst_r[7] = v1[3];
      dst_r[8] = v2[0]; dst_r[9] = v2[1]; dst_r[10] = v2[2]; dst_r[11] = v2[3];
      dst_r[12] = v3[0]; dst_r[13] = v3[1]; dst_r[14] = v3[2]; dst_r[15] = v3[3];
    };
    for (uint k0 = 0u; k0 < DK; k0 += 16u) {
      load_r(right, K_c, 0u, k0);
      load_l(left, K_c, r0, k0); op.run(left, right, kk0);
      load_l(left, Q_c, r0, k0); op.run(left, right, qk0);
      load_r(right, K_c, 32u, k0);
      op.run(left, right, qk1);
      load_l(left, K_c, r0, k0); op.run(left, right, kk1);
    }
    auto write_am = [&](thread const decltype(kk0)& kk, thread const decltype(qk0)& qk, uint c0) {
      const uint ra = r0 + uint(h.y), rb = ra + 8u;
      const uint ca = c0 + uint(h.x), cb = ca + 16u;
      const float ga = Gp[ra], gb = Gp[rb], ba = Bt[ra], bb = Bt[rb];
      bfloat4 maa, mab, mba, mbb;
      #pragma clang loop unroll(full)
      for (short e = 0; e < 4; ++e) {
        const uint ja = ca + uint(e), jb = cb + uint(e);
        const float d_aa = (ja <= ra) ? metal::exp(ga - Gp[ja]) : 0.0f;
        const float d_ab = (jb <= ra) ? metal::exp(ga - Gp[jb]) : 0.0f;
        const float d_ba = (ja <= rb) ? metal::exp(gb - Gp[ja]) : 0.0f;
        const float d_bb = (jb <= rb) ? metal::exp(gb - Gp[jb]) : 0.0f;
        Tm[ra * C + ja] = (ja < ra) ? (ba * d_aa * kk[e]) : ((ja == ra) ? 1.0f : 0.0f);
        Tm[ra * C + jb] = (jb < ra) ? (ba * d_ab * kk[8 + e]) : ((jb == ra) ? 1.0f : 0.0f);
        Tm[rb * C + ja] = (ja < rb) ? (bb * d_ba * kk[4 + e]) : ((ja == rb) ? 1.0f : 0.0f);
        Tm[rb * C + jb] = (jb < rb) ? (bb * d_bb * kk[12 + e]) : ((jb == rb) ? 1.0f : 0.0f);
        maa[e] = bfloat((ja <= ra) ? (d_aa * qk[e]) : 0.0f);
        mab[e] = bfloat((jb <= ra) ? (d_ab * qk[8 + e]) : 0.0f);
        mba[e] = bfloat((ja <= rb) ? (d_ba * qk[4 + e]) : 0.0f);
        mbb[e] = bfloat((jb <= rb) ? (d_bb * qk[12 + e]) : 0.0f);
      }
      *(device bfloat4*)(M_c + ra * C + ca) = maa;
      *(device bfloat4*)(M_c + ra * C + cb) = mab;
      *(device bfloat4*)(M_c + rb * C + ca) = mba;
      *(device bfloat4*)(M_c + rb * C + cb) = mbb;
    };
    write_am(kk0, qk0, 0u);
    write_am(kk1, qk1, 32u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Block-16 inversion T = (I + A)^{-1} in Tm[64][64].
  {
    const uint b0 = sg * 16u;
    for (uint i = 1u; i < 16u; ++i) {
      float val = 0.0f;
      if (lane < i) {
        float acc = 0.0f;
        for (uint m = lane; m < i; ++m) acc = fma(Tm[(b0 + i) * C + (b0 + m)], Tm[(b0 + m) * C + (b0 + lane)], acc);
        val = -acc;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (lane < i) Tm[(b0 + i) * C + (b0 + lane)] = val;
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {
    const uint pair_id = sg >> 1u;
    const uint r_hi = (pair_id * 2u + 1u) * 16u, c_lo = (pair_id * 2u) * 16u;
    const uint ltid = (sg & 1u) * 32u + lane;
    threadgroup float* Bsub = Tmp + pair_id * 256u;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
      const uint idx = ltid + k * 64u, ri = idx >> 4u, ci = idx & 15u;
      float acc = 0.0f;
      for (uint m = ci; m < 16u; ++m) acc = fma(Tm[(r_hi + ri) * C + (c_lo + m)], Tm[(c_lo + m) * C + (c_lo + ci)], acc);
      Bsub[idx] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
      const uint idx = ltid + k * 64u, ri = idx >> 4u, ci = idx & 15u;
      float acc = 0.0f;
      for (uint m = 0u; m <= ri; ++m) acc = fma(Tm[(r_hi + ri) * C + (r_hi + m)], Bsub[m * 16u + ci], acc);
      Tm[(r_hi + ri) * C + (c_lo + ci)] = -acc;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
      const uint idx = tid + k * 128u, ri = idx >> 5u, ci = idx & 31u;
      float acc = 0.0f;
      for (uint m = ci; m < 32u; ++m) acc = fma(Tm[(32u + ri) * C + m], Tm[m * C + ci], acc);
      Tmp[idx] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
      const uint idx = tid + k * 128u, ri = idx >> 5u, ci = idx & 31u;
      float acc = 0.0f;
      for (uint m = 0u; m <= ri; ++m) acc = fma(Tm[(32u + ri) * C + (32u + m)], Tmp[m * 32u + ci], acc);
      Tm[(32u + ri) * C + ci] = -acc;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // W = T @ (beta * exp(G) * K) [64, 128], U = T @ (beta * V) [64, 64] via NAX.
  {
    constexpr auto shape_nn = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape_nn, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    for (uint n0 = 0u; n0 < DK; n0 += 32u) {
      const bool do_u = (n0 < DV);
      auto acc_w = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
      auto acc_u = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
      #pragma clang loop unroll(full)
      for (short e = 0; e < 16; ++e) { acc_w[e] = 0.0f; acc_u[e] = 0.0f; }
      for (uint k0 = 0u; k0 <= r0; k0 += 16u) {
        const threadgroup float* t0 = Tm + (r0 + uint(h.y)) * C + k0 + uint(h.x);
        #pragma clang loop unroll(full)
        for (short e = 0; e < 4; ++e) { left[e] = bfloat(t0[e]); left[4 + e] = bfloat(t0[8u * C + e]); }
        const uint kr0 = k0 + uint(h.y), kr1 = kr0 + 8u;
        const float bw0 = Bt[kr0] * ExpG[kr0], bw1 = Bt[kr1] * ExpG[kr1];
        {
          device const bfloat* p0 = K_c + uint64_t(kr0) * DK + n0 + uint(h.x);
          device const bfloat* p1 = K_c + uint64_t(kr1) * DK + n0 + uint(h.x);
          const bfloat4 a0 = *(device const bfloat4*)p0, a1 = *(device const bfloat4*)p1;
          const bfloat4 b0 = *(device const bfloat4*)(p0 + 16u), b1 = *(device const bfloat4*)(p1 + 16u);
          #pragma clang loop unroll(full)
          for (short e = 0; e < 4; ++e) {
            right[e] = bfloat(float(a0[e]) * bw0); right[4 + e] = bfloat(float(a1[e]) * bw1);
            right[8 + e] = bfloat(float(b0[e]) * bw0); right[12 + e] = bfloat(float(b1[e]) * bw1);
          }
          op.run(left, right, acc_w);
        }
        if (do_u) {
          const float bu0 = Bt[kr0], bu1 = Bt[kr1];
          device const bfloat* p0 = V_c + uint64_t(kr0) * DV + n0 + uint(h.x);
          device const bfloat* p1 = V_c + uint64_t(kr1) * DV + n0 + uint(h.x);
          const bfloat4 a0 = *(device const bfloat4*)p0, a1 = *(device const bfloat4*)p1;
          const bfloat4 b0 = *(device const bfloat4*)(p0 + 16u), b1 = *(device const bfloat4*)(p1 + 16u);
          #pragma clang loop unroll(full)
          for (short e = 0; e < 4; ++e) {
            right[e] = bfloat(float(a0[e]) * bu0); right[4 + e] = bfloat(float(a1[e]) * bu1);
            right[8 + e] = bfloat(float(b0[e]) * bu0); right[12 + e] = bfloat(float(b1[e]) * bu1);
          }
          op.run(left, right, acc_u);
        }
      }
      const uint ra = r0 + uint(h.y), rb = ra + 8u, ca = n0 + uint(h.x), cb = ca + 16u;
      device bfloat* wa = W_c + uint64_t(ra) * DK, *wb = W_c + uint64_t(rb) * DK;
      *(device bfloat4*)(wa + ca) = bfloat4(bfloat(acc_w[0]), bfloat(acc_w[1]), bfloat(acc_w[2]), bfloat(acc_w[3]));
      *(device bfloat4*)(wa + cb) = bfloat4(bfloat(acc_w[8]), bfloat(acc_w[9]), bfloat(acc_w[10]), bfloat(acc_w[11]));
      *(device bfloat4*)(wb + ca) = bfloat4(bfloat(acc_w[4]), bfloat(acc_w[5]), bfloat(acc_w[6]), bfloat(acc_w[7]));
      *(device bfloat4*)(wb + cb) = bfloat4(bfloat(acc_w[12]), bfloat(acc_w[13]), bfloat(acc_w[14]), bfloat(acc_w[15]));
      if (do_u) {
        device bfloat* ua = U_c + uint64_t(ra) * DV, *ub = U_c + uint64_t(rb) * DV;
        *(device bfloat4*)(ua + ca) = bfloat4(bfloat(acc_u[0]), bfloat(acc_u[1]), bfloat(acc_u[2]), bfloat(acc_u[3]));
        *(device bfloat4*)(ua + cb) = bfloat4(bfloat(acc_u[8]), bfloat(acc_u[9]), bfloat(acc_u[10]), bfloat(acc_u[11]));
        *(device bfloat4*)(ub + ca) = bfloat4(bfloat(acc_u[4]), bfloat(acc_u[5]), bfloat(acc_u[6]), bfloat(acc_u[7]));
        *(device bfloat4*)(ub + cb) = bfloat4(bfloat(acc_u[12]), bfloat(acc_u[13]), bfloat(acc_u[14]), bfloat(acc_u[15]));
      }
    }
  }

  // Scale Q -> Qd = exp(G) * Q in-place, and write KdT[dk, t] = exp(G_end - G[t]) * K[t, dk].
  const float g_end = Gp[C - 1u];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup bfloat* Ktg = reinterpret_cast<threadgroup bfloat*>(Tm);
  const uint q_r = tid >> 5u, q_c = (tid & 31u) << 2u;
  #pragma clang loop unroll(full)
  for (uint ti = 0u; ti < 16u; ++ti) {
    const uint t = q_r + ti * 4u;
    device bfloat4* qp = reinterpret_cast<device bfloat4*>(Q_c + uint64_t(t) * DK + q_c);
    *qp = bfloat4(float4(*qp) * ExpG[t]);
  }
  #pragma clang loop unroll(full)
  for (uint half_d = 0u; half_d < 2u; ++half_d) {
    const uint d0 = half_d * 64u, r_ld = tid >> 4u, c_ld = (tid & 15u) << 2u;
    #pragma clang loop unroll(full)
    for (uint ti = 0u; ti < 8u; ++ti) {
      const uint t = r_ld + ti * 8u;
      const bfloat4 kv = *(device const bfloat4*)(K_c + uint64_t(t) * DK + d0 + c_ld);
      *(threadgroup bfloat4*)(Ktg + t * 68u + c_ld) = bfloat4(float4(kv) * metal::exp(g_end - Gp[t]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint d_st = tid >> 4u, t_st = (tid & 15u) << 2u;
    #pragma clang loop unroll(full)
    for (uint di = 0u; di < 8u; ++di) {
      const uint d = d_st + di * 8u;
      *(device bfloat4*)(KdT_c + uint64_t(d0 + d) * C + t_st) =
          bfloat4(Ktg[(t_st + 0u) * 68u + d], Ktg[(t_st + 1u) * 68u + d],
                  Ktg[(t_st + 2u) * 68u + d], Ktg[(t_st + 3u) * 68u + d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Stage 3: Inter-chunk state recurrence + output emit (only s % 3 == 2) on Metal 4 NAX. Grid: (2, n_heads, 1), thr.
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_gdp_chunk_recur(
    device float* ssm [[buffer(0)]],
    device const uchar* scr [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant GdpChunkArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint C = 64u, DK = 128u, DV = 64u, LD = 36u;
  const uint sub = tg.x, hv = tg.y;
  if (hv >= a.n_heads || sub >= 2u) return;
  const uint v0 = sub * 32u, s_pad = a.nc * C;
  const short2 h = m5_nax_home(ushort(lane));

  device const bfloat* Qd_h = reinterpret_cast<device const bfloat*>(scr + a.off_q) + uint64_t(hv) * s_pad * DK;
  device const bfloat* W_h = reinterpret_cast<device const bfloat*>(scr + a.off_w) + uint64_t(hv) * s_pad * DK;
  device const bfloat* U_h = reinterpret_cast<device const bfloat*>(scr + a.off_u) + uint64_t(hv) * s_pad * DV;
  device const bfloat* KdT_h = reinterpret_cast<device const bfloat*>(scr + a.off_kdt) + uint64_t(hv) * a.nc * DK * C;
  device const bfloat* M_h = reinterpret_cast<device const bfloat*>(scr + a.off_m) + uint64_t(hv) * a.nc * C * C;
  device const float* Gend_h = reinterpret_cast<device const float*>(scr + a.off_gend) + uint64_t(hv) * a.nc;

  threadgroup bfloat Hb[DK * LD];
  threadgroup bfloat Unet[C * LD];

  using namespace mpp::tensor_ops;
  constexpr auto shape_nn = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_nn, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto h0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto h1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

  const uint dk0 = sg * 32u;
  device float* Sh = ssm + uint64_t(hv) * DV * DK;
  auto load_h = [&](thread decltype(h0)& hh, uint dkb) {
    const uint k_a = dkb + uint(h.y), k_b = k_a + 8u, v_a = v0 + uint(h.x), v_b = v_a + 16u;
    #pragma clang loop unroll(full)
    for (short e = 0; e < 4; ++e) {
      hh[e] = Sh[uint64_t(v_a + uint(e)) * DK + k_a];
      hh[4 + e] = Sh[uint64_t(v_a + uint(e)) * DK + k_b];
      hh[8 + e] = Sh[uint64_t(v_b + uint(e)) * DK + k_a];
      hh[12 + e] = Sh[uint64_t(v_b + uint(e)) * DK + k_b];
    }
  };
  load_h(h0, dk0); load_h(h1, dk0 + 16u);

  auto load_tg_r = [&](thread decltype(right)& dst_r, const threadgroup bfloat* base, uint k0) {
    const threadgroup bfloat* q0 = base + (k0 + uint(h.y)) * LD + uint(h.x);
    const bfloat4 a0 = *(const threadgroup bfloat4*)q0, a1 = *(const threadgroup bfloat4*)(q0 + 8u * LD);
    const bfloat4 b0 = *(const threadgroup bfloat4*)(q0 + 16u), b1 = *(const threadgroup bfloat4*)(q0 + 16u + 8u * LD);
    dst_r[0] = a0[0]; dst_r[1] = a0[1]; dst_r[2] = a0[2]; dst_r[3] = a0[3];
    dst_r[4] = a1[0]; dst_r[5] = a1[1]; dst_r[6] = a1[2]; dst_r[7] = a1[3];
    dst_r[8] = b0[0]; dst_r[9] = b0[1]; dst_r[10] = b0[2]; dst_r[11] = b0[3];
    dst_r[12] = b1[0]; dst_r[13] = b1[1]; dst_r[14] = b1[2]; dst_r[15] = b1[3];
  };
  auto load_dev_l = [&](thread decltype(left)& dst_l, device const bfloat* mat, uint ld, uint r0, uint k0) {
    device const bfloat* p0 = mat + uint64_t(r0 + uint(h.y)) * ld + k0 + uint(h.x);
    const bfloat4 v0b = *(device const bfloat4*)p0, v1b = *(device const bfloat4*)(p0 + 8u * ld);
    dst_l[0] = v0b[0]; dst_l[1] = v0b[1]; dst_l[2] = v0b[2]; dst_l[3] = v0b[3];
    dst_l[4] = v1b[0]; dst_l[5] = v1b[1]; dst_l[6] = v1b[2]; dst_l[7] = v1b[3];
  };

  const uint r_sg = sg * 16u;
  for (uint ch = 0u; ch < a.nc; ++ch) {
    auto stage_h = [&](thread const decltype(h0)& hh, uint dkb) {
      threadgroup bfloat* qa = Hb + (dkb + uint(h.y)) * LD + uint(h.x);
      threadgroup bfloat* qb = qa + 8u * LD;
      *(threadgroup bfloat4*)qa = bfloat4(bfloat(hh[0]), bfloat(hh[1]), bfloat(hh[2]), bfloat(hh[3]));
      *(threadgroup bfloat4*)(qa + 16u) = bfloat4(bfloat(hh[8]), bfloat(hh[9]), bfloat(hh[10]), bfloat(hh[11]));
      *(threadgroup bfloat4*)qb = bfloat4(bfloat(hh[4]), bfloat(hh[5]), bfloat(hh[6]), bfloat(hh[7]));
      *(threadgroup bfloat4*)(qb + 16u) = bfloat4(bfloat(hh[12]), bfloat(hh[13]), bfloat(hh[14]), bfloat(hh[15]));
    };
    stage_h(h0, dk0); stage_h(h1, dk0 + 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint64_t c_off = uint64_t(ch) * C;
    device const bfloat* W_c = W_h + c_off * DK;
    device const bfloat* U_c = U_h + c_off * DV;
    device const bfloat* Qd_c = Qd_h + c_off * DK;
    device const bfloat* KdT_c = KdT_h + uint64_t(ch) * DK * C;
    device const bfloat* M_c = M_h + uint64_t(ch) * C * C;

    auto u_acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto o_acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { u_acc[e] = 0.0f; o_acc[e] = 0.0f; }
    for (uint k0 = 0u; k0 < DK; k0 += 16u) {
      load_tg_r(right, Hb, k0);
      load_dev_l(left, W_c, DK, r_sg, k0); op.run(left, right, u_acc);
      load_dev_l(left, Qd_c, DK, r_sg, k0); op.run(left, right, o_acc);
    }
    {
      const uint ra = r_sg + uint(h.y), rb = ra + 8u, ca = uint(h.x), cb = ca + 16u;
      device const bfloat* ua = U_c + uint64_t(ra) * DV + v0;
      device const bfloat* ub = U_c + uint64_t(rb) * DV + v0;
      threadgroup bfloat* da = Unet + ra * LD, *db_t = Unet + rb * LD;
      *(threadgroup bfloat4*)(da + ca) = bfloat4(float4(*(device const bfloat4*)(ua + ca)) - float4(u_acc[0], u_acc[1], u_acc[2], u_acc[3]));
      *(threadgroup bfloat4*)(da + cb) = bfloat4(float4(*(device const bfloat4*)(ua + cb)) - float4(u_acc[8], u_acc[9], u_acc[10], u_acc[11]));
      *(threadgroup bfloat4*)(db_t + ca) = bfloat4(float4(*(device const bfloat4*)(ub + ca)) - float4(u_acc[4], u_acc[5], u_acc[6], u_acc[7]));
      *(threadgroup bfloat4*)(db_t + cb) = bfloat4(float4(*(device const bfloat4*)(ub + cb)) - float4(u_acc[12], u_acc[13], u_acc[14], u_acc[15]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t0 = 0u; t0 <= r_sg; t0 += 16u) {
      load_dev_l(left, M_c, C, r_sg, t0);
      load_tg_r(right, Unet, t0);
      op.run(left, right, o_acc);
    }
    {
      const uint ra = uint(c_off) + r_sg + uint(h.y), rb = ra + 8u;
      const uint ca = v0 + uint(h.x), cb = ca + 16u;
      if ((ra % 3u) == 2u) {
        const uint tr = ra / 3u;
        if (tr < a.rows) {
          device bfloat* oa = out + (uint64_t(tr) * a.n_heads + hv) * DV;
          *(device bfloat4*)(oa + ca) = bfloat4(bfloat(o_acc[0]), bfloat(o_acc[1]), bfloat(o_acc[2]), bfloat(o_acc[3]));
          *(device bfloat4*)(oa + cb) = bfloat4(bfloat(o_acc[8]), bfloat(o_acc[9]), bfloat(o_acc[10]), bfloat(o_acc[11]));
        }
      }
      if ((rb % 3u) == 2u) {
        const uint tr = rb / 3u;
        if (tr < a.rows) {
          device bfloat* ob = out + (uint64_t(tr) * a.n_heads + hv) * DV;
          *(device bfloat4*)(ob + ca) = bfloat4(bfloat(o_acc[4]), bfloat(o_acc[5]), bfloat(o_acc[6]), bfloat(o_acc[7]));
          *(device bfloat4*)(ob + cb) = bfloat4(bfloat(o_acc[12]), bfloat(o_acc[13]), bfloat(o_acc[14]), bfloat(o_acc[15]));
        }
      }
    }

    const float g_end = Gend_h[ch];
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { h0[e] *= g_end; h1[e] *= g_end; }
    for (uint t0 = 0u; t0 < C; t0 += 16u) {
      load_tg_r(right, Unet, t0);
      load_dev_l(left, KdT_c, C, dk0, t0); op.run(left, right, h0);
      load_dev_l(left, KdT_c, C, dk0 + 16u, t0); op.run(left, right, h1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  auto store_h = [&](thread const decltype(h0)& hh, uint dkb) {
    const uint k_a = dkb + uint(h.y), k_b = k_a + 8u, v_a = v0 + uint(h.x), v_b = v_a + 16u;
    #pragma clang loop unroll(full)
    for (short e = 0; e < 4; ++e) {
      Sh[uint64_t(v_a + uint(e)) * DK + k_a] = hh[e];
      Sh[uint64_t(v_a + uint(e)) * DK + k_b] = hh[4 + e];
      Sh[uint64_t(v_b + uint(e)) * DK + k_a] = hh[8 + e];
      Sh[uint64_t(v_b + uint(e)) * DK + k_b] = hh[12 + e];
    }
  };
  store_h(h0, dk0); store_h(h1, dk0 + 16u);
}
#endif
