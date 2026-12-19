struct MqaArgs {
  uint rows, pos, n_heads, qkv_stride, topk, splits;
  float scale;
};

inline uint m5_mqa_row_splits(uint kv_len, uint topk, uint max_splits) {
  const uint eff = min(kv_len, topk);
  const uint want = (eff <= 128u) ? 1u : (eff <= 512u ? 8u : (eff <= 1024u ? 16u : max_splits));
  return min(want, max_splits);
}

// Barrier-free split-K MQA for decode (rows==1..4): bit-for-bit identical per row via per-row split count. 1 SG (3.
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_mqa_split(
    device const uint4* qkv [[buffer(0)]],
    device const uint4* k_cache [[buffer(1)]],
    device const uint4* v_cache [[buffer(2)]],
    device const uint* topk_idx [[buffer(3)]],
    device float4* part_o [[buffer(4)]],
    device float* part_ml [[buffer(5)]],
    constant MqaArgs& a [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x * 4u + sg;
  const uint sp = tg.y;
  const uint r = tg.z;
  if (h >= a.n_heads || r >= a.rows) return;
  const uint kv_len = a.pos + r + 1u;
  const uint r_splits = m5_mqa_row_splits(kv_len, a.topk, a.splits);
  if (sp >= r_splits) return;
  const bool sparse = kv_len > a.topk;
  const uint n_keys = sparse ? a.topk : kv_len;
  const uint chunk = (n_keys + r_splits - 1u) / r_splits;
  const uint start = sp * chunk;
  const uint end = min(n_keys, start + chunk);

  const uint4 qq = qkv[uint64_t(r) * (a.qkv_stride >> 3u) + h * 32u + lane];
  const float4 q0 = float4(as_type<bfloat4>(qq.xy)) * a.scale;
  const float4 q1 = float4(as_type<bfloat4>(qq.zw)) * a.scale;
  device const uint* idx = sparse ? (topk_idx + uint64_t(r) * a.topk) : nullptr;

  float m = -INFINITY;
  float l = 0.0f;
  float4 acc0 = float4(0.0f);
  float4 acc1 = float4(0.0f);

  for (uint i = start; i < end; ++i) {
    const uint j = sparse ? idx[i] : i;
    const uint64_t off = uint64_t(j) * 32u + lane;
    const uint4 kk = k_cache[off];
    const float score = simd_sum(dot(q0, float4(as_type<bfloat4>(kk.xy))) + dot(q1, float4(as_type<bfloat4>(kk.zw))));
    const float nm = max(m, score);
    const float alpha = (m == -INFINITY) ? 0.0f : metal::exp(m - nm);
    const float p = metal::exp(score - nm);
    l = fma(l, alpha, p);
    const uint4 vv = v_cache[off];
    acc0 = fma(p, float4(as_type<bfloat4>(vv.xy)), acc0 * alpha);
    acc1 = fma(p, float4(as_type<bfloat4>(vv.zw)), acc1 * alpha);
    m = nm;
  }
  const uint slot = (r * a.n_heads + h) * a.splits + sp;
  part_o[uint64_t(slot) * 64u + lane * 2u + 0u] = acc0;
  part_o[uint64_t(slot) * 64u + lane * 2u + 1u] = acc1;
  if (lane == 0u) {
    part_ml[slot * 2u] = m;
    part_ml[slot * 2u + 1u] = l;
  }
}

kernel void m5_mqa_merge(device const float* part_o [[buffer(0)]],
                         device const float* part_ml [[buffer(1)]],
                         device bfloat* out [[buffer(2)]],
                         device float* out_xsum [[buffer(3)]],
                         constant MqaArgs& a [[buffer(4)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x;
  const uint r = tg.y;
  if (h >= a.n_heads || r >= a.rows) return;
  const uint kv_len = a.pos + r + 1u;
  const uint r_splits = m5_mqa_row_splits(kv_len, a.topk, a.splits);
  const uint base_slot = (r * a.n_heads + h) * a.splits;
  float gm = -INFINITY;
  for (uint sp = 0u; sp < r_splits; ++sp) {
    gm = max(gm, part_ml[(base_slot + sp) * 2u]);
  }
  float gl = 0.0f;
  float go = 0.0f;
  if (gm > -INFINITY) {
    for (uint sp = 0u; sp < r_splits; ++sp) {
      const uint slot = base_slot + sp;
      const float m = part_ml[slot * 2u];
      const float l = part_ml[slot * 2u + 1u];
      if (l > 0.0f) {
        const float s = metal::exp(m - gm);
        gl = fma(l, s, gl);
        go = fma(part_o[uint64_t(slot) * 256u + tid], s, go);
      }
    }
  }
  const bfloat ov = bfloat(gl > 0.0f ? go / gl : 0.0f);
  out[(uint64_t(r) * a.n_heads + h) * 256u + tid] = ov;
  const float s32 = simd_sum(float(ov));
  if (r < 16u && lane == 0u) out_xsum[(h * 8u + sg) * 16u + r] = s32;
}

// Barrier-free general MQA fallback (M1-M4): 1 SG per (head, row), 8 dims/lane. Grid: (ceil(n_heads/4), rows, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_mqa_attn(
    device const uint4* qkv [[buffer(0)]],
    device const uint4* k_cache [[buffer(1)]],
    device const uint4* v_cache [[buffer(2)]],
    device const uint* topk_idx [[buffer(3)]],
    device uint4* out [[buffer(4)]],
    constant MqaArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x * 4u + sg;
  const uint r = tg.y;
  if (h >= a.n_heads || r >= a.rows) return;
  const uint kv_len = a.pos + r + 1u;
  const bool sparse = kv_len > a.topk;
  const uint n_keys = sparse ? a.topk : kv_len;
  const uint4 qq = qkv[uint64_t(r) * (a.qkv_stride >> 3u) + h * 32u + lane];
  const float4 q0 = float4(as_type<bfloat4>(qq.xy)) * a.scale;
  const float4 q1 = float4(as_type<bfloat4>(qq.zw)) * a.scale;
  device const uint* idx = sparse ? (topk_idx + uint64_t(r) * a.topk) : nullptr;

  float m = -INFINITY;
  float l = 0.0f;
  float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
  for (uint i = 0u; i < n_keys; ++i) {
    const uint j = sparse ? idx[i] : i;
    const uint64_t off = uint64_t(j) * 32u + lane;
    const uint4 kk = k_cache[off];
    const float score = simd_sum(dot(q0, float4(as_type<bfloat4>(kk.xy))) + dot(q1, float4(as_type<bfloat4>(kk.zw))));
    const float nm = max(m, score);
    const float alpha = (m == -INFINITY) ? 0.0f : metal::exp(m - nm);
    const float p = metal::exp(score - nm);
    l = fma(l, alpha, p);
    const uint4 vv = v_cache[off];
    acc0 = fma(p, float4(as_type<bfloat4>(vv.xy)), acc0 * alpha);
    acc1 = fma(p, float4(as_type<bfloat4>(vv.zw)), acc1 * alpha);
    m = nm;
  }
  const float inv = l > 0.0f ? (1.0f / l) : 0.0f;
  out[uint64_t(r) * (a.n_heads * 32u) + h * 32u + lane] =
      uint4(as_type<uint2>(bfloat4(acc0 * inv)), as_type<uint2>(bfloat4(acc1 * inv)));
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Metal 4 NAX FlashAttention for MQA (n_heads % 16 == 0, n_kv_heads=1, head_dim=256), dense & sparse. 1 TG per (16.
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_mqa_nax(
    device const bfloat* qkv [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device const uint* topk_idx [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant MqaArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BK = 32u, D = 256u, LD_P = 40u;
  const uint h0 = tg.x * 16u, r = tg.y;
  if (r >= a.rows || h0 >= a.n_heads) return;
  const uint kv_len = a.pos + r + 1u;
  const bool sparse = kv_len > a.topk;
  const uint n_keys = sparse ? a.topk : kv_len;
  const uint d_base = sg * 64u;
  const short2 hm = m5_nax_home(ushort(lane));
  const uint hy = uint(hm.y), hx = uint(hm.x);
  device const uint* ids_row = sparse ? (topk_idx + uint64_t(r) * a.topk) : nullptr;

  threadgroup float Spart[4u * 16u * 32u]; // 8,192 B
  threadgroup bfloat Ps[16u * LD_P];       // 1,280 B
  threadgroup float Alpha[16u];
  threadgroup float InvL[16u];

  device const bfloat* qr = qkv + uint64_t(r) * a.qkv_stride + uint64_t(h0) * D;
  device const bfloat* qp0 = qr + hy * D + d_base + hx;
  device const bfloat* qp1 = qr + (hy + 8u) * D + d_base + hx;
  bfloat4 q_lo[4], q_hi[4];
  #pragma clang loop unroll(full)
  for (uint qi = 0u; qi < 4u; ++qi) {
    q_lo[qi] = *(device const bfloat4*)(qp0 + qi * 16u);
    q_hi[qi] = *(device const bfloat4*)(qp1 + qi * 16u);
  }

  using namespace mpp::tensor_ops;
  constexpr auto shape_qk = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto shape_pv = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_qk, execution_simdgroup> op_qk;
  matmul2d<shape_pv, execution_simdgroup> op_pv;
  auto lq = op_qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto rk = op_qk.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto lp = op_pv.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto rv = op_pv.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto o0 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  auto o1 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; }

  float m_s[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
  float l_s[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  const bfloat4 zbf = bfloat4(bfloat(0.0f));
  const uint64_t kv_off_base = uint64_t(d_base + hx);

  for (uint k0 = 0u; k0 < n_keys; k0 += BK) {
    const uint j0 = k0 + hy, j1 = j0 + 8u, j2 = j0 + 16u, j3 = j0 + 24u;
    const bool ok0 = j0 < n_keys, ok1 = j1 < n_keys, ok2 = j2 < n_keys, ok3 = j3 < n_keys;
    const uint64_t off0 = ok0 ? (uint64_t(sparse ? ids_row[j0] : j0) * D + kv_off_base) : 0ull;
    const uint64_t off1 = ok1 ? (uint64_t(sparse ? ids_row[j1] : j1) * D + kv_off_base) : 0ull;
    const uint64_t off2 = ok2 ? (uint64_t(sparse ? ids_row[j2] : j2) * D + kv_off_base) : 0ull;
    const uint64_t off3 = ok3 ? (uint64_t(sparse ? ids_row[j3] : j3) * D + kv_off_base) : 0ull;

    auto s_acc = op_qk.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lq)>, metal::remove_addrspace_t<decltype(rk)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) s_acc[e] = 0.0f;

    device const bfloat* kp0 = k_cache + off0;
    device const bfloat* kp1 = k_cache + off1;
    device const bfloat* kp2 = k_cache + off2;
    device const bfloat* kp3 = k_cache + off3;
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < 4u; ++qi) {
      const uint dk = qi * 16u;
      const bfloat4 qa = q_lo[qi], qb = q_hi[qi];
      lq[0] = qa[0]; lq[1] = qa[1]; lq[2] = qa[2]; lq[3] = qa[3];
      lq[4] = qb[0]; lq[5] = qb[1]; lq[6] = qb[2]; lq[7] = qb[3];
      const bfloat4 r0 = ok0 ? *(device const bfloat4*)(kp0 + dk) : zbf;
      const bfloat4 r1 = ok1 ? *(device const bfloat4*)(kp1 + dk) : zbf;
      const bfloat4 r2 = ok2 ? *(device const bfloat4*)(kp2 + dk) : zbf;
      const bfloat4 r3 = ok3 ? *(device const bfloat4*)(kp3 + dk) : zbf;
      rk[0] = r0[0]; rk[1] = r0[1]; rk[2] = r0[2]; rk[3] = r0[3];
      rk[4] = r1[0]; rk[5] = r1[1]; rk[6] = r1[2]; rk[7] = r1[3];
      rk[8] = r2[0]; rk[9] = r2[1]; rk[10] = r2[2]; rk[11] = r2[3];
      rk[12] = r3[0]; rk[13] = r3[1]; rk[14] = r3[2]; rk[15] = r3[3];
      op_qk.run(lq, rk, s_acc);
    }

    threadgroup float* sp = Spart + sg * 512u;
    #pragma clang loop unroll(full)
    for (short e = 0; e < 4; ++e) {
      sp[hy * 32u + hx + uint(e)] = s_acc[e];
      sp[(hy + 8u) * 32u + hx + uint(e)] = s_acc[4 + e];
      sp[hy * 32u + 16u + hx + uint(e)] = s_acc[8 + e];
      sp[(hy + 8u) * 32u + 16u + hx + uint(e)] = s_acc[12 + e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4-SG parallel online softmax: each SG owns 4 Q heads, 1 lane per key (0..31).
    const bool col_ok = (k0 + lane) < n_keys;
    #pragma clang loop unroll(full)
    for (uint hi = 0u; hi < 4u; ++hi) {
      const uint hh = sg * 4u + hi;
      const uint soff = hh * 32u + lane;
      const float tot = Spart[soff] + Spart[512u + soff] + Spart[1024u + soff] + Spart[1536u + soff];
      const float sc = col_ok ? (tot * a.scale) : -INFINITY;
      const float mx = simd_max(sc);
      const float mn = max(m_s[hi], mx);
      const float al = (m_s[hi] == -INFINITY) ? 0.0f : metal::exp(m_s[hi] - mn);
      const float pv = col_ok ? metal::exp(sc - mn) : 0.0f;
      l_s[hi] = fma(l_s[hi], al, simd_sum(pv));
      m_s[hi] = mn;
      Ps[hh * LD_P + lane] = bfloat(pv);
      if (lane == 0u) Alpha[hh] = al;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sc0 = Alpha[hy], sc1 = Alpha[hy + 8u];
    #pragma clang loop unroll(full)
    for (short e = 0; e < 4; ++e) {
      o0[e] *= sc0; o0[8 + e] *= sc0; o0[4 + e] *= sc1; o0[12 + e] *= sc1;
      o1[e] *= sc0; o1[8 + e] *= sc0; o1[4 + e] *= sc1; o1[12 + e] *= sc1;
    }

    device const bfloat* vp0 = v_cache + off0;
    device const bfloat* vp1 = v_cache + off1;
    device const bfloat* vp2 = v_cache + off2;
    device const bfloat* vp3 = v_cache + off3;
    // pk = 0 (keys j0, j1)
    {
      const bfloat4 pa = *(threadgroup const bfloat4*)(Ps + hy * LD_P + hx);
      const bfloat4 pb = *(threadgroup const bfloat4*)(Ps + (hy + 8u) * LD_P + hx);
      lp[0] = pa[0]; lp[1] = pa[1]; lp[2] = pa[2]; lp[3] = pa[3];
      lp[4] = pb[0]; lp[5] = pb[1]; lp[6] = pb[2]; lp[7] = pb[3];
      const bfloat4 a0 = ok0 ? *(device const bfloat4*)(vp0) : zbf;
      const bfloat4 a1 = ok1 ? *(device const bfloat4*)(vp1) : zbf;
      const bfloat4 b0 = ok0 ? *(device const bfloat4*)(vp0 + 16u) : zbf;
      const bfloat4 b1 = ok1 ? *(device const bfloat4*)(vp1 + 16u) : zbf;
      rv[0] = a0[0]; rv[1] = a0[1]; rv[2] = a0[2]; rv[3] = a0[3];
      rv[4] = a1[0]; rv[5] = a1[1]; rv[6] = a1[2]; rv[7] = a1[3];
      rv[8] = b0[0]; rv[9] = b0[1]; rv[10] = b0[2]; rv[11] = b0[3];
      rv[12] = b1[0]; rv[13] = b1[1]; rv[14] = b1[2]; rv[15] = b1[3];
      op_pv.run(lp, rv, o0);
      const bfloat4 c0 = ok0 ? *(device const bfloat4*)(vp0 + 32u) : zbf;
      const bfloat4 c1 = ok1 ? *(device const bfloat4*)(vp1 + 32u) : zbf;
      const bfloat4 d0 = ok0 ? *(device const bfloat4*)(vp0 + 48u) : zbf;
      const bfloat4 d1 = ok1 ? *(device const bfloat4*)(vp1 + 48u) : zbf;
      rv[0] = c0[0]; rv[1] = c0[1]; rv[2] = c0[2]; rv[3] = c0[3];
      rv[4] = c1[0]; rv[5] = c1[1]; rv[6] = c1[2]; rv[7] = c1[3];
      rv[8] = d0[0]; rv[9] = d0[1]; rv[10] = d0[2]; rv[11] = d0[3];
      rv[12] = d1[0]; rv[13] = d1[1]; rv[14] = d1[2]; rv[15] = d1[3];
      op_pv.run(lp, rv, o1);
    }
    // pk = 16 (keys j2, j3)
    {
      const bfloat4 pa = *(threadgroup const bfloat4*)(Ps + hy * LD_P + 16u + hx);
      const bfloat4 pb = *(threadgroup const bfloat4*)(Ps + (hy + 8u) * LD_P + 16u + hx);
      lp[0] = pa[0]; lp[1] = pa[1]; lp[2] = pa[2]; lp[3] = pa[3];
      lp[4] = pb[0]; lp[5] = pb[1]; lp[6] = pb[2]; lp[7] = pb[3];
      const bfloat4 a0 = ok2 ? *(device const bfloat4*)(vp2) : zbf;
      const bfloat4 a1 = ok3 ? *(device const bfloat4*)(vp3) : zbf;
      const bfloat4 b0 = ok2 ? *(device const bfloat4*)(vp2 + 16u) : zbf;
      const bfloat4 b1 = ok3 ? *(device const bfloat4*)(vp3 + 16u) : zbf;
      rv[0] = a0[0]; rv[1] = a0[1]; rv[2] = a0[2]; rv[3] = a0[3];
      rv[4] = a1[0]; rv[5] = a1[1]; rv[6] = a1[2]; rv[7] = a1[3];
      rv[8] = b0[0]; rv[9] = b0[1]; rv[10] = b0[2]; rv[11] = b0[3];
      rv[12] = b1[0]; rv[13] = b1[1]; rv[14] = b1[2]; rv[15] = b1[3];
      op_pv.run(lp, rv, o0);
      const bfloat4 c0 = ok2 ? *(device const bfloat4*)(vp2 + 32u) : zbf;
      const bfloat4 c1 = ok3 ? *(device const bfloat4*)(vp3 + 32u) : zbf;
      const bfloat4 d0 = ok2 ? *(device const bfloat4*)(vp2 + 48u) : zbf;
      const bfloat4 d1 = ok3 ? *(device const bfloat4*)(vp3 + 48u) : zbf;
      rv[0] = c0[0]; rv[1] = c0[1]; rv[2] = c0[2]; rv[3] = c0[3];
      rv[4] = c1[0]; rv[5] = c1[1]; rv[6] = c1[2]; rv[7] = c1[3];
      rv[8] = d0[0]; rv[9] = d0[1]; rv[10] = d0[2]; rv[11] = d0[3];
      rv[12] = d1[0]; rv[13] = d1[1]; rv[14] = d1[2]; rv[15] = d1[3];
      op_pv.run(lp, rv, o1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (lane == 0u) {
    #pragma clang loop unroll(full)
    for (uint hi = 0u; hi < 4u; ++hi) InvL[sg * 4u + hi] = l_s[hi] > 0.0f ? (1.0f / l_s[hi]) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float il0 = InvL[hy], il1 = InvL[hy + 8u];
  device bfloat* y0 = out + (uint64_t(r) * a.n_heads + h0 + hy) * D + d_base + hx;
  device bfloat* y1 = out + (uint64_t(r) * a.n_heads + h0 + hy + 8u) * D + d_base + hx;
  *(device bfloat4*)(y0 + 0u) = bfloat4(float4(o0[0], o0[1], o0[2], o0[3]) * il0);
  *(device bfloat4*)(y0 + 16u) = bfloat4(float4(o0[8], o0[9], o0[10], o0[11]) * il0);
  *(device bfloat4*)(y0 + 32u) = bfloat4(float4(o1[0], o1[1], o1[2], o1[3]) * il0);
  *(device bfloat4*)(y0 + 48u) = bfloat4(float4(o1[8], o1[9], o1[10], o1[11]) * il0);
  *(device bfloat4*)(y1 + 0u) = bfloat4(float4(o0[4], o0[5], o0[6], o0[7]) * il1);
  *(device bfloat4*)(y1 + 16u) = bfloat4(float4(o0[12], o0[13], o0[14], o0[15]) * il1);
  *(device bfloat4*)(y1 + 32u) = bfloat4(float4(o1[4], o1[5], o1[6], o1[7]) * il1);
  *(device bfloat4*)(y1 + 48u) = bfloat4(float4(o1[12], o1[13], o1[14], o1[15]) * il1);
}
#endif

