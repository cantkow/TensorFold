// Ideogram 4.6 dev Attention kernels: D=128 causal GQA (TE) and D=256 bidirectional FA2 (DiT), NAX + M3.
#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

struct Id46AttnArgs {
  uint L;
  uint h_q;
  uint h_kv;
  float scale;
};

// Metal 3.2 causal GQA (D=128, Q[h_q,L,128], K/V[h_kv,L,128] -> O[L,h_q,128], 4 SGs/TG).
[[kernel, max_total_threads_per_threadgroup(128)]] void id46_attn_gqa_d128_m3(
    device const bfloat4* qh [[buffer(0)]],
    device const bfloat4* kh [[buffer(1)]],
    device const bfloat4* vh [[buffer(2)]],
    device bfloat4* out [[buffer(3)]],
    constant Id46AttnArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x * 4u + sg;
  const uint r = tg.y;
  if (h >= a.h_q || r >= a.L) return;
  const uint kv_h = h / (a.h_q / a.h_kv);
  const ulong q_base = ulong(h) * a.L * 32u;
  const ulong kv_base = ulong(kv_h) * a.L * 32u;
  const float4 q = float4(qh[q_base + ulong(r) * 32u + lane]) * a.scale;

  float m = -INFINITY;
  float l = 0.0f;
  float4 acc = float4(0.0f);
  for (uint j = 0u; j <= r; ++j) {
    const ulong off = kv_base + ulong(j) * 32u + lane;
    const float sc = simd_sum(dot(q, float4(kh[off])));
    const float nm = max(m, sc);
    const float al = (m == -INFINITY) ? 0.0f : metal::exp(m - nm);
    const float pv = metal::exp(sc - nm);
    l = fma(l, al, pv);
    acc = fma(pv, float4(vh[off]), acc * al);
    m = nm;
  }
  out[(ulong(r) * a.h_q + h) * 32u + lane] = bfloat4(acc * (l > 0.0f ? (1.0f / l) : 0.0f));
}

// Metal 3.2 bidirectional attention (D=256, Q/K/V[H,L,256] -> O[L,H,256], 4 SGs/TG, 8 elems/lane).
[[kernel, max_total_threads_per_threadgroup(128)]] void id46_attn_d256_m3(
    device const bfloat4* qh [[buffer(0)]],
    device const bfloat4* kh [[buffer(1)]],
    device const bfloat4* vh [[buffer(2)]],
    device bfloat4* out [[buffer(3)]],
    constant Id46AttnArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x * 4u + sg;
  const uint r = tg.y;
  if (h >= a.h_q || r >= a.L) return;
  const ulong hbase = ulong(h) * a.L * 64u;
  const ulong qoff = hbase + ulong(r) * 64u + lane * 2u;
  const float4 q0 = float4(qh[qoff]) * a.scale;
  const float4 q1 = float4(qh[qoff + 1u]) * a.scale;

  float m = -INFINITY;
  float l = 0.0f;
  float4 acc0 = float4(0.0f);
  float4 acc1 = float4(0.0f);
  for (uint j = 0u; j < a.L; ++j) {
    const ulong off = hbase + ulong(j) * 64u + lane * 2u;
    const float d0 = dot(q0, float4(kh[off])) + dot(q1, float4(kh[off + 1u]));
    const float sc = simd_sum(d0);
    const float nm = max(m, sc);
    const float al = (m == -INFINITY) ? 0.0f : metal::exp(m - nm);
    const float pv = metal::exp(sc - nm);
    l = fma(l, al, pv);
    acc0 = fma(pv, float4(vh[off]), acc0 * al);
    acc1 = fma(pv, float4(vh[off + 1u]), acc1 * al);
    m = nm;
  }
  const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
  const ulong ooff = (ulong(r) * a.h_q + h) * 64u + lane * 2u;
  out[ooff] = bfloat4(acc0 * inv);
  out[ooff + 1u] = bfloat4(acc1 * inv);
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
inline short2 id46_nax_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

// Metal 4 NAX FlashAttention for Qwen3-VL TE (D=128, causal GQA, BQ=64, BK=32, 4 SGs/TG).
[[kernel, max_total_threads_per_threadgroup(128)]] void id46_attn_gqa_d128_nax(
    device const bfloat* qh [[buffer(0)]],
    device const bfloat* kh [[buffer(1)]],
    device const bfloat* vh [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant Id46AttnArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u, BK = 32u, KVS = 136u, KVS4 = 17u;
  const uint h = tg.y;
  if (tg.x * 64u >= a.L || h >= a.h_q) return;
  const uint kv_h = h / (a.h_q / a.h_kv);
  const uint q0 = tg.x * 64u + sg * 16u;
  const bool q_active = q0 < a.L;
  const uint tid = sg * 32u + lane, c_u4 = tid & 15u, r_base = tid >> 4u;
  const short2 hm = id46_nax_home(ushort(lane));
  const uint hy = uint(hm.y), hx = uint(hm.x);
  const uint qr0 = q0 + hy, qr1 = q0 + hy + 8u;
  const bool qok0 = qr0 < a.L, qok1 = qr1 < a.L;
  const ulong q_hbase = ulong(h) * a.L * D;
  const ulong kv_hbase = ulong(kv_h) * a.L * D;
  const bfloat4 zbf = bfloat4(bfloat(0.0f));
  device const uint4* kh_u4 = (device const uint4*)(kh + kv_hbase);
  device const uint4* vh_u4 = (device const uint4*)(vh + kv_hbase);
  device const bfloat* qp0 = qh + q_hbase + ulong(qok0 ? qr0 : 0u) * D + hx;
  device const bfloat* qp1 = qh + q_hbase + ulong(qok1 ? qr1 : 0u) * D + hx;

  bfloat4 q_lo[8], q_hi[8];
  if (q_active) {
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < 8u; ++qi) {
      q_lo[qi] = qok0 ? *(device const bfloat4*)(qp0 + qi * 16u) : zbf;
      q_hi[qi] = qok1 ? *(device const bfloat4*)(qp1 + qi * 16u) : zbf;
    }
  }

  using namespace mpp::tensor_ops;
  constexpr auto shape_qk = matmul2d_descriptor(
      16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto shape_pv = matmul2d_descriptor(
      16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_qk, execution_simdgroup> op_qk;
  matmul2d<shape_pv, execution_simdgroup> op_pv;
  auto lq = op_qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto rk = op_qk.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto lp = op_pv.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto rv = op_pv.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto o0 = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  auto o1 = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  auto o2 = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  auto o3 = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }

  threadgroup float Sf_all[4u * 16u * 32u];
  threadgroup bfloat Ps_all[4u * 16u * 32u];
  threadgroup float Al_all[4u * 16u];
  threadgroup uint4 kv_u4[BK * KVS4];
  threadgroup float* sf = Sf_all + sg * 512u;
  threadgroup bfloat* ps = Ps_all + sg * 512u;
  threadgroup float* al_tg = Al_all + sg * 16u;
  threadgroup bfloat* kv_tg = (threadgroup bfloat*)kv_u4;
  threadgroup const bfloat* kp0 = kv_tg + hy * KVS + hx;
  threadgroup const bfloat* kp1 = kp0 + 8u * KVS;
  threadgroup const bfloat* kp2 = kp0 + 16u * KVS;
  threadgroup const bfloat* kp3 = kp0 + 24u * KVS;
  float m_r[16], l_r[16];
  #pragma clang loop unroll(full)
  for (uint ri = 0u; ri < 16u; ++ri) { m_r[ri] = -INFINITY; l_r[ri] = 0.0f; }

  const uint k_end = min(a.L, tg.x * 64u + 64u);
  #define ID46_LD128(SRC, S) { const uint r = r_base + (S), j = k0 + r; \
    kv_u4[r * KVS4 + c_u4] = (j < a.L) ? (SRC)[ulong(j) * 16u + c_u4] : uint4(0u); }
  #define ID46_LOAD_KV128(SRC) do { ID46_LD128(SRC, 0u); ID46_LD128(SRC, 8u); ID46_LD128(SRC, 16u); ID46_LD128(SRC, 24u); } while (0)
  for (uint k0 = 0u; k0 < k_end; k0 += BK) {
    ID46_LOAD_KV128(kh_u4);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (q_active && k0 <= q0 + 15u) {
      auto s_acc = op_qk.template get_destination_cooperative_tensor<
          metal::remove_addrspace_t<decltype(lq)>, metal::remove_addrspace_t<decltype(rk)>, float>();
      #pragma clang loop unroll(full)
      for (short e = 0; e < 16; ++e) s_acc[e] = 0.0f;
      #pragma clang loop unroll(full)
      for (uint qi = 0u; qi < 8u; ++qi) {
        const uint dk = qi * 16u;
        const bfloat4 qa = q_lo[qi], qb = q_hi[qi];
        lq[0] = qa[0]; lq[1] = qa[1]; lq[2] = qa[2]; lq[3] = qa[3];
        lq[4] = qb[0]; lq[5] = qb[1]; lq[6] = qb[2]; lq[7] = qb[3];
        const bfloat4 r0 = *(threadgroup const bfloat4*)(kp0 + dk);
        const bfloat4 r1 = *(threadgroup const bfloat4*)(kp1 + dk);
        const bfloat4 r2 = *(threadgroup const bfloat4*)(kp2 + dk);
        const bfloat4 r3 = *(threadgroup const bfloat4*)(kp3 + dk);
        rk[0] = r0[0]; rk[1] = r0[1]; rk[2] = r0[2]; rk[3] = r0[3];
        rk[4] = r1[0]; rk[5] = r1[1]; rk[6] = r1[2]; rk[7] = r1[3];
        rk[8] = r2[0]; rk[9] = r2[1]; rk[10] = r2[2]; rk[11] = r2[3];
        rk[12] = r3[0]; rk[13] = r3[1]; rk[14] = r3[2]; rk[15] = r3[3];
        op_qk.run(lq, rk, s_acc);
      }
      #pragma clang loop unroll(full)
      for (short e = 0; e < 4; ++e) {
        sf[hy * 32u + hx + uint(e)] = s_acc[e];
        sf[(hy + 8u) * 32u + hx + uint(e)] = s_acc[4 + e];
        sf[hy * 32u + 16u + hx + uint(e)] = s_acc[8 + e];
        sf[(hy + 8u) * 32u + 16u + hx + uint(e)] = s_acc[12 + e];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint k_col = k0 + lane;
      #pragma clang loop unroll(full)
      for (uint ri = 0u; ri < 16u; ++ri) {
        const uint q_row = q0 + ri;
        const bool col_ok = (k_col < a.L) && (k_col <= q_row);
        const float sc = col_ok ? (sf[ri * 32u + lane] * a.scale) : -INFINITY;
        const float mx = simd_max(sc);
        const float mn = max(m_r[ri], mx);
        const float al = (m_r[ri] == -INFINITY || mn == -INFINITY) ? 0.0f : metal::exp(m_r[ri] - mn);
        const float pv = (col_ok && mn != -INFINITY) ? metal::exp(sc - mn) : 0.0f;
        l_r[ri] = fma(l_r[ri], al, simd_sum(pv));
        m_r[ri] = mn;
        ps[ri * 32u + lane] = bfloat(pv);
        if (lane == 0u) al_tg[ri] = al;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ID46_LOAD_KV128(vh_u4);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (q_active && k0 <= q0 + 15u) {
      const float sc0 = al_tg[hy], sc1 = al_tg[hy + 8u];
      #pragma clang loop unroll(full)
      for (short e = 0; e < 4; ++e) {
        o0[e] *= sc0; o0[8 + e] *= sc0; o0[4 + e] *= sc1; o0[12 + e] *= sc1;
        o1[e] *= sc0; o1[8 + e] *= sc0; o1[4 + e] *= sc1; o1[12 + e] *= sc1;
        o2[e] *= sc0; o2[8 + e] *= sc0; o2[4 + e] *= sc1; o2[12 + e] *= sc1;
        o3[e] *= sc0; o3[8 + e] *= sc0; o3[4 + e] *= sc1; o3[12 + e] *= sc1;
      }
      #define ID46_PV128_ONE(DOFF, OD, VA, VB) do { \
        const bfloat4 a0 = *(threadgroup const bfloat4*)((VA) + (DOFF)); \
        const bfloat4 a1 = *(threadgroup const bfloat4*)((VB) + (DOFF)); \
        const bfloat4 b0 = *(threadgroup const bfloat4*)((VA) + (DOFF) + 16u); \
        const bfloat4 b1 = *(threadgroup const bfloat4*)((VB) + (DOFF) + 16u); \
        rv[0] = a0[0]; rv[1] = a0[1]; rv[2] = a0[2]; rv[3] = a0[3]; \
        rv[4] = a1[0]; rv[5] = a1[1]; rv[6] = a1[2]; rv[7] = a1[3]; \
        rv[8] = b0[0]; rv[9] = b0[1]; rv[10] = b0[2]; rv[11] = b0[3]; \
        rv[12] = b1[0]; rv[13] = b1[1]; rv[14] = b1[2]; rv[15] = b1[3]; \
        op_pv.run(lp, rv, (OD)); \
      } while (0)
      #define ID46_PV128(PK, VA, VB) do { \
        const bfloat4 pa = *(threadgroup const bfloat4*)(ps + hy * 32u + (PK) + hx); \
        const bfloat4 pb = *(threadgroup const bfloat4*)(ps + (hy + 8u) * 32u + (PK) + hx); \
        lp[0] = pa[0]; lp[1] = pa[1]; lp[2] = pa[2]; lp[3] = pa[3]; \
        lp[4] = pb[0]; lp[5] = pb[1]; lp[6] = pb[2]; lp[7] = pb[3]; \
        ID46_PV128_ONE(0u, o0, VA, VB); \
        ID46_PV128_ONE(32u, o1, VA, VB); \
        ID46_PV128_ONE(64u, o2, VA, VB); \
        ID46_PV128_ONE(96u, o3, VA, VB); \
      } while (0)
      ID46_PV128(0u, kp0, kp1);
      ID46_PV128(16u, kp2, kp3);
      #undef ID46_PV128
      #undef ID46_PV128_ONE
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  #undef ID46_LOAD_KV128
  #undef ID46_LD128

  if (!q_active) return;
  if (lane == 0u) {
    #pragma clang loop unroll(full)
    for (uint ri = 0u; ri < 16u; ++ri) al_tg[ri] = (l_r[ri] > 0.0f) ? (1.0f / l_r[ri]) : 0.0f;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const float il0 = al_tg[hy], il1 = al_tg[hy + 8u];
  if (qok0) {
    device bfloat* y0 = out + (ulong(qr0) * a.h_q + h) * D + hx;
    *(device bfloat4*)(y0 + 0u) = bfloat4(float4(o0[0], o0[1], o0[2], o0[3]) * il0);
    *(device bfloat4*)(y0 + 16u) = bfloat4(float4(o0[8], o0[9], o0[10], o0[11]) * il0);
    *(device bfloat4*)(y0 + 32u) = bfloat4(float4(o1[0], o1[1], o1[2], o1[3]) * il0);
    *(device bfloat4*)(y0 + 48u) = bfloat4(float4(o1[8], o1[9], o1[10], o1[11]) * il0);
    *(device bfloat4*)(y0 + 64u) = bfloat4(float4(o2[0], o2[1], o2[2], o2[3]) * il0);
    *(device bfloat4*)(y0 + 80u) = bfloat4(float4(o2[8], o2[9], o2[10], o2[11]) * il0);
    *(device bfloat4*)(y0 + 96u) = bfloat4(float4(o3[0], o3[1], o3[2], o3[3]) * il0);
    *(device bfloat4*)(y0 + 112u) = bfloat4(float4(o3[8], o3[9], o3[10], o3[11]) * il0);
  }
  if (qok1) {
    device bfloat* y1 = out + (ulong(qr1) * a.h_q + h) * D + hx;
    *(device bfloat4*)(y1 + 0u) = bfloat4(float4(o0[4], o0[5], o0[6], o0[7]) * il1);
    *(device bfloat4*)(y1 + 16u) = bfloat4(float4(o0[12], o0[13], o0[14], o0[15]) * il1);
    *(device bfloat4*)(y1 + 32u) = bfloat4(float4(o1[4], o1[5], o1[6], o1[7]) * il1);
    *(device bfloat4*)(y1 + 48u) = bfloat4(float4(o1[12], o1[13], o1[14], o1[15]) * il1);
    *(device bfloat4*)(y1 + 64u) = bfloat4(float4(o2[4], o2[5], o2[6], o2[7]) * il1);
    *(device bfloat4*)(y1 + 80u) = bfloat4(float4(o2[12], o2[13], o2[14], o2[15]) * il1);
    *(device bfloat4*)(y1 + 96u) = bfloat4(float4(o3[4], o3[5], o3[6], o3[7]) * il1);
    *(device bfloat4*)(y1 + 112u) = bfloat4(float4(o3[12], o3[13], o3[14], o3[15]) * il1);
  }
}

// Metal 4 NAX FlashAttention for Ideogram 4.6 DiT (D=256, bidirectional, BQ=64, BK=32, 4 SGs/TG, 29.4 KiB SRAM).
[[kernel, max_total_threads_per_threadgroup(128)]] void id46_attn_d256_nax(
    device const bfloat* qh [[buffer(0)]],
    device const bfloat* kh [[buffer(1)]],
    device const bfloat* vh [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant Id46AttnArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 256u, BK = 32u, KVS = 264u, KVS4 = 33u;
  const uint h = tg.y;
  if (tg.x * 64u >= a.L || h >= a.h_q) return;
  const uint q0 = tg.x * 64u + sg * 16u;
  const bool q_active = q0 < a.L;
  const uint tid = sg * 32u + lane;
  const uint c_u4 = tid & 31u;    // 0..31 -> 32 uint4 = 256 bfloats
  const uint r_base = tid >> 5u;  // 0..3 -> 4 rows per pass, 8 passes = 32 rows
  const short2 hm = id46_nax_home(ushort(lane));
  const uint hy = uint(hm.y), hx = uint(hm.x);
  const uint qr0 = q0 + hy, qr1 = q0 + hy + 8u;
  const bool qok0 = qr0 < a.L, qok1 = qr1 < a.L;
  const ulong hbase = ulong(h) * a.L * D;
  const bfloat4 zbf = bfloat4(bfloat(0.0f));
  device const uint4* kh_u4 = (device const uint4*)(kh + hbase);
  device const uint4* vh_u4 = (device const uint4*)(vh + hbase);
  device const bfloat* qp0 = qh + hbase + ulong(qok0 ? qr0 : 0u) * D + hx;
  device const bfloat* qp1 = qh + hbase + ulong(qok1 ? qr1 : 0u) * D + hx;

  bfloat4 q_lo[16], q_hi[16];
  if (q_active) {
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < 16u; ++qi) {
      q_lo[qi] = qok0 ? *(device const bfloat4*)(qp0 + qi * 16u) : zbf;
      q_hi[qi] = qok1 ? *(device const bfloat4*)(qp1 + qi * 16u) : zbf;
    }
  }

  using namespace mpp::tensor_ops;
  constexpr auto shape_qk = matmul2d_descriptor(
      16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto shape_pv = matmul2d_descriptor(
      16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_qk, execution_simdgroup> op_qk;
  matmul2d<shape_pv, execution_simdgroup> op_pv;
  auto lq = op_qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto rk = op_qk.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto lp = op_pv.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto rv = op_pv.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto o0 = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  auto o1 = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  auto o2 = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  auto o3 = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  auto o4 = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  auto o5 = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  auto o6 = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  auto o7 = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) {
    o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f;
    o4[e] = 0.0f; o5[e] = 0.0f; o6[e] = 0.0f; o7[e] = 0.0f;
  }

  threadgroup float Sf_all[4u * 16u * 32u];
  threadgroup bfloat Ps_all[4u * 16u * 32u];
  threadgroup float Al_all[4u * 16u];
  threadgroup uint4 kv_u4[BK * KVS4];
  threadgroup float* sf = Sf_all + sg * 512u;
  threadgroup bfloat* ps = Ps_all + sg * 512u;
  threadgroup float* al_tg = Al_all + sg * 16u;
  threadgroup bfloat* kv_tg = (threadgroup bfloat*)kv_u4;
  threadgroup const bfloat* kp0 = kv_tg + hy * KVS + hx;
  threadgroup const bfloat* kp1 = kp0 + 8u * KVS;
  threadgroup const bfloat* kp2 = kp0 + 16u * KVS;
  threadgroup const bfloat* kp3 = kp0 + 24u * KVS;
  float m_r[16], l_r[16];
  #pragma clang loop unroll(full)
  for (uint ri = 0u; ri < 16u; ++ri) { m_r[ri] = -INFINITY; l_r[ri] = 0.0f; }

  #define ID46_LD256(SRC, S) { const uint r = r_base + (S), j = k0 + r; \
    kv_u4[r * KVS4 + c_u4] = (j < a.L) ? (SRC)[ulong(j) * 32u + c_u4] : uint4(0u); }
  #define ID46_LOAD_KV256(SRC) do { \
    ID46_LD256(SRC, 0u);  ID46_LD256(SRC, 4u);  ID46_LD256(SRC, 8u);  ID46_LD256(SRC, 12u); \
    ID46_LD256(SRC, 16u); ID46_LD256(SRC, 20u); ID46_LD256(SRC, 24u); ID46_LD256(SRC, 28u); \
  } while (0)

  for (uint k0 = 0u; k0 < a.L; k0 += BK) {
    ID46_LOAD_KV256(kh_u4);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (q_active) {
      auto s_acc = op_qk.template get_destination_cooperative_tensor<
          metal::remove_addrspace_t<decltype(lq)>, metal::remove_addrspace_t<decltype(rk)>, float>();
      #pragma clang loop unroll(full)
      for (short e = 0; e < 16; ++e) s_acc[e] = 0.0f;
      #pragma clang loop unroll(full)
      for (uint qi = 0u; qi < 16u; ++qi) {
        const uint dk = qi * 16u;
        const bfloat4 qa = q_lo[qi], qb = q_hi[qi];
        lq[0] = qa[0]; lq[1] = qa[1]; lq[2] = qa[2]; lq[3] = qa[3];
        lq[4] = qb[0]; lq[5] = qb[1]; lq[6] = qb[2]; lq[7] = qb[3];
        const bfloat4 r0 = *(threadgroup const bfloat4*)(kp0 + dk);
        const bfloat4 r1 = *(threadgroup const bfloat4*)(kp1 + dk);
        const bfloat4 r2 = *(threadgroup const bfloat4*)(kp2 + dk);
        const bfloat4 r3 = *(threadgroup const bfloat4*)(kp3 + dk);
        rk[0] = r0[0]; rk[1] = r0[1]; rk[2] = r0[2]; rk[3] = r0[3];
        rk[4] = r1[0]; rk[5] = r1[1]; rk[6] = r1[2]; rk[7] = r1[3];
        rk[8] = r2[0]; rk[9] = r2[1]; rk[10] = r2[2]; rk[11] = r2[3];
        rk[12] = r3[0]; rk[13] = r3[1]; rk[14] = r3[2]; rk[15] = r3[3];
        op_qk.run(lq, rk, s_acc);
      }
      #pragma clang loop unroll(full)
      for (short e = 0; e < 4; ++e) {
        sf[hy * 32u + hx + uint(e)] = s_acc[e];
        sf[(hy + 8u) * 32u + hx + uint(e)] = s_acc[4 + e];
        sf[hy * 32u + 16u + hx + uint(e)] = s_acc[8 + e];
        sf[(hy + 8u) * 32u + 16u + hx + uint(e)] = s_acc[12 + e];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const bool col_ok = (k0 + lane) < a.L;
      #pragma clang loop unroll(full)
      for (uint ri = 0u; ri < 16u; ++ri) {
        const float sc = col_ok ? (sf[ri * 32u + lane] * a.scale) : -INFINITY;
        const float mx = simd_max(sc);
        const float mn = max(m_r[ri], mx);
        const float al = (m_r[ri] == -INFINITY) ? 0.0f : metal::exp(m_r[ri] - mn);
        const float pv = col_ok ? metal::exp(sc - mn) : 0.0f;
        l_r[ri] = fma(l_r[ri], al, simd_sum(pv));
        m_r[ri] = mn;
        ps[ri * 32u + lane] = bfloat(pv);
        if (lane == 0u) al_tg[ri] = al;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ID46_LOAD_KV256(vh_u4);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (q_active) {
      const float sc0 = al_tg[hy], sc1 = al_tg[hy + 8u];
      #pragma clang loop unroll(full)
      for (short e = 0; e < 4; ++e) {
        o0[e] *= sc0; o0[8 + e] *= sc0; o0[4 + e] *= sc1; o0[12 + e] *= sc1;
        o1[e] *= sc0; o1[8 + e] *= sc0; o1[4 + e] *= sc1; o1[12 + e] *= sc1;
        o2[e] *= sc0; o2[8 + e] *= sc0; o2[4 + e] *= sc1; o2[12 + e] *= sc1;
        o3[e] *= sc0; o3[8 + e] *= sc0; o3[4 + e] *= sc1; o3[12 + e] *= sc1;
        o4[e] *= sc0; o4[8 + e] *= sc0; o4[4 + e] *= sc1; o4[12 + e] *= sc1;
        o5[e] *= sc0; o5[8 + e] *= sc0; o5[4 + e] *= sc1; o5[12 + e] *= sc1;
        o6[e] *= sc0; o6[8 + e] *= sc0; o6[4 + e] *= sc1; o6[12 + e] *= sc1;
        o7[e] *= sc0; o7[8 + e] *= sc0; o7[4 + e] *= sc1; o7[12 + e] *= sc1;
      }
      #define ID46_PV256_ONE(DOFF, OD, VA, VB) do { \
        const bfloat4 a0 = *(threadgroup const bfloat4*)((VA) + (DOFF)); \
        const bfloat4 a1 = *(threadgroup const bfloat4*)((VB) + (DOFF)); \
        const bfloat4 b0 = *(threadgroup const bfloat4*)((VA) + (DOFF) + 16u); \
        const bfloat4 b1 = *(threadgroup const bfloat4*)((VB) + (DOFF) + 16u); \
        rv[0] = a0[0]; rv[1] = a0[1]; rv[2] = a0[2]; rv[3] = a0[3]; \
        rv[4] = a1[0]; rv[5] = a1[1]; rv[6] = a1[2]; rv[7] = a1[3]; \
        rv[8] = b0[0]; rv[9] = b0[1]; rv[10] = b0[2]; rv[11] = b0[3]; \
        rv[12] = b1[0]; rv[13] = b1[1]; rv[14] = b1[2]; rv[15] = b1[3]; \
        op_pv.run(lp, rv, (OD)); \
      } while (0)
      #define ID46_PV256(PK, VA, VB) do { \
        const bfloat4 pa = *(threadgroup const bfloat4*)(ps + hy * 32u + (PK) + hx); \
        const bfloat4 pb = *(threadgroup const bfloat4*)(ps + (hy + 8u) * 32u + (PK) + hx); \
        lp[0] = pa[0]; lp[1] = pa[1]; lp[2] = pa[2]; lp[3] = pa[3]; \
        lp[4] = pb[0]; lp[5] = pb[1]; lp[6] = pb[2]; lp[7] = pb[3]; \
        ID46_PV256_ONE(0u,   o0, VA, VB); \
        ID46_PV256_ONE(32u,  o1, VA, VB); \
        ID46_PV256_ONE(64u,  o2, VA, VB); \
        ID46_PV256_ONE(96u,  o3, VA, VB); \
        ID46_PV256_ONE(128u, o4, VA, VB); \
        ID46_PV256_ONE(160u, o5, VA, VB); \
        ID46_PV256_ONE(192u, o6, VA, VB); \
        ID46_PV256_ONE(224u, o7, VA, VB); \
      } while (0)
      ID46_PV256(0u, kp0, kp1);
      ID46_PV256(16u, kp2, kp3);
      #undef ID46_PV256
      #undef ID46_PV256_ONE
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  #undef ID46_LOAD_KV256
  #undef ID46_LD256

  if (!q_active) return;
  if (lane == 0u) {
    #pragma clang loop unroll(full)
    for (uint ri = 0u; ri < 16u; ++ri) al_tg[ri] = (l_r[ri] > 0.0f) ? (1.0f / l_r[ri]) : 0.0f;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const float il0 = al_tg[hy], il1 = al_tg[hy + 8u];
  if (qok0) {
    device bfloat* y0 = out + (ulong(qr0) * a.h_q + h) * D + hx;
    *(device bfloat4*)(y0 + 0u)   = bfloat4(float4(o0[0], o0[1], o0[2], o0[3]) * il0);
    *(device bfloat4*)(y0 + 16u)  = bfloat4(float4(o0[8], o0[9], o0[10], o0[11]) * il0);
    *(device bfloat4*)(y0 + 32u)  = bfloat4(float4(o1[0], o1[1], o1[2], o1[3]) * il0);
    *(device bfloat4*)(y0 + 48u)  = bfloat4(float4(o1[8], o1[9], o1[10], o1[11]) * il0);
    *(device bfloat4*)(y0 + 64u)  = bfloat4(float4(o2[0], o2[1], o2[2], o2[3]) * il0);
    *(device bfloat4*)(y0 + 80u)  = bfloat4(float4(o2[8], o2[9], o2[10], o2[11]) * il0);
    *(device bfloat4*)(y0 + 96u)  = bfloat4(float4(o3[0], o3[1], o3[2], o3[3]) * il0);
    *(device bfloat4*)(y0 + 112u) = bfloat4(float4(o3[8], o3[9], o3[10], o3[11]) * il0);
    *(device bfloat4*)(y0 + 128u) = bfloat4(float4(o4[0], o4[1], o4[2], o4[3]) * il0);
    *(device bfloat4*)(y0 + 144u) = bfloat4(float4(o4[8], o4[9], o4[10], o4[11]) * il0);
    *(device bfloat4*)(y0 + 160u) = bfloat4(float4(o5[0], o5[1], o5[2], o5[3]) * il0);
    *(device bfloat4*)(y0 + 176u) = bfloat4(float4(o5[8], o5[9], o5[10], o5[11]) * il0);
    *(device bfloat4*)(y0 + 192u) = bfloat4(float4(o6[0], o6[1], o6[2], o6[3]) * il0);
    *(device bfloat4*)(y0 + 208u) = bfloat4(float4(o6[8], o6[9], o6[10], o6[11]) * il0);
    *(device bfloat4*)(y0 + 224u) = bfloat4(float4(o7[0], o7[1], o7[2], o7[3]) * il0);
    *(device bfloat4*)(y0 + 240u) = bfloat4(float4(o7[8], o7[9], o7[10], o7[11]) * il0);
  }
  if (qok1) {
    device bfloat* y1 = out + (ulong(qr1) * a.h_q + h) * D + hx;
    *(device bfloat4*)(y1 + 0u)   = bfloat4(float4(o0[4], o0[5], o0[6], o0[7]) * il1);
    *(device bfloat4*)(y1 + 16u)  = bfloat4(float4(o0[12], o0[13], o0[14], o0[15]) * il1);
    *(device bfloat4*)(y1 + 32u)  = bfloat4(float4(o1[4], o1[5], o1[6], o1[7]) * il1);
    *(device bfloat4*)(y1 + 48u)  = bfloat4(float4(o1[12], o1[13], o1[14], o1[15]) * il1);
    *(device bfloat4*)(y1 + 64u)  = bfloat4(float4(o2[4], o2[5], o2[6], o2[7]) * il1);
    *(device bfloat4*)(y1 + 80u)  = bfloat4(float4(o2[12], o2[13], o2[14], o2[15]) * il1);
    *(device bfloat4*)(y1 + 96u)  = bfloat4(float4(o3[4], o3[5], o3[6], o3[7]) * il1);
    *(device bfloat4*)(y1 + 112u) = bfloat4(float4(o3[12], o3[13], o3[14], o3[15]) * il1);
    *(device bfloat4*)(y1 + 128u) = bfloat4(float4(o4[4], o4[5], o4[6], o4[7]) * il1);
    *(device bfloat4*)(y1 + 144u) = bfloat4(float4(o4[12], o4[13], o4[14], o4[15]) * il1);
    *(device bfloat4*)(y1 + 160u) = bfloat4(float4(o5[4], o5[5], o5[6], o5[7]) * il1);
    *(device bfloat4*)(y1 + 176u) = bfloat4(float4(o5[12], o5[13], o5[14], o5[15]) * il1);
    *(device bfloat4*)(y1 + 192u) = bfloat4(float4(o6[4], o6[5], o6[6], o6[7]) * il1);
    *(device bfloat4*)(y1 + 208u) = bfloat4(float4(o6[12], o6[13], o6[14], o6[15]) * il1);
    *(device bfloat4*)(y1 + 224u) = bfloat4(float4(o7[4], o7[5], o7[6], o7[7]) * il1);
    *(device bfloat4*)(y1 + 240u) = bfloat4(float4(o7[12], o7[13], o7[14], o7[15]) * il1);
  }
}
#endif
