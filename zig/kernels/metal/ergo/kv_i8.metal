// Symmetric per-token-head INT8 global KV cache kernels (NoPE global layers) for Amazon-FMR/Ergo.
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct ErgoQkI8Args {
  uint rows, num_heads, num_kv_heads, head_dim;
  uint qkv_stride, use_rope, ring_size, kv_slot_stride;
  float eps, qk_scale;
};

struct ErgoAttnI8Args {
  uint rows, num_heads, num_kv_heads, ring_size;
  uint sliding_window, kv_slot_stride;
  float scale, pad;
};

struct ErgoKvCompactI8Args {
  uint slot, base, kept, ring_size, kv_slot_stride, row_c4, sc_row, pad0;
  uint layer_stride_c4, sc_layer_stride;
  uint path[16];
};

// QK RMSNorm (NoPE global) writing BF16 Q and Group-32 symmetric INT8 K/V + half4 scales (32 th/head).
kernel void ergo_qk_norm_global_i8(const device bfloat* qkv [[buffer(0)]], const device float* q_norm [[buffer(1)]],
                                   const device float* k_norm [[buffer(2)]], const device uint* positions [[buffer(3)]],
                                   const device uint* slots [[buffer(4)]], device bfloat* q_out [[buffer(5)]],
                                   device char* k_i8 [[buffer(6)]], device char* v_i8 [[buffer(7)]],
                                   device half4* k_sc [[buffer(8)]], device half4* v_sc [[buffer(9)]],
                                   constant ErgoQkI8Args& a [[buffer(10)]],
                                   uint2 gid [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint h = gid.x, row = gid.y;
  if (row >= a.rows || h >= a.num_heads + a.num_kv_heads) return;
  const uint D = a.head_dim;
  const ulong row_base = ulong(row) * a.qkv_stride;
  const bool is_q = h < a.num_heads;
  const uint kvh = is_q ? 0u : (h - a.num_heads);
  const device bfloat* src = qkv + row_base + ulong(h) * D;
  const device float* nw = is_q ? q_norm : k_norm;
  float v0 = float(src[lane]), v1 = float(src[32 + lane]), v2 = float(src[64 + lane]), v3 = float(src[96 + lane]);
  const float sq = simd_sum(fma(v0, v0, fma(v1, v1, fma(v2, v2, v3 * v3))));
  const float inv = rsqrt(sq / float(D) + a.eps);
  v0 *= inv * nw[lane];
  v1 *= inv * nw[32 + lane];
  v2 *= inv * nw[64 + lane];
  v3 *= inv * nw[96 + lane];
  if (a.qk_scale != 0.0f) {
    v0 = float(bfloat(v0)) * a.qk_scale;
    v1 = float(bfloat(v1)) * a.qk_scale;
    v2 = float(bfloat(v2)) * a.qk_scale;
    v3 = float(bfloat(v3)) * a.qk_scale;
  }
  if (is_q) {
    device bfloat* dst = q_out + (ulong(row) * a.num_heads + h) * D;
    dst[lane] = bfloat(v0);
    dst[32 + lane] = bfloat(v1);
    dst[64 + lane] = bfloat(v2);
    dst[96 + lane] = bfloat(v3);
    return;
  }
  const ulong tok_idx = ulong(slots[row]) * a.kv_slot_stride + ulong(positions[row]);
  const ulong sc_idx = tok_idx * ulong(a.num_kv_heads) + ulong(kvh);
  const ulong kv_base = sc_idx * D;
  const float km0 = simd_max(fabs(v0)), km1 = simd_max(fabs(v1)), km2 = simd_max(fabs(v2)), km3 = simd_max(fabs(v3));
  device char* kdst = k_i8 + kv_base;
  kdst[lane] = char(rint(clamp(v0 * ((km0 > 0.0f) ? (127.0f / km0) : 0.0f), -127.0f, 127.0f)));
  kdst[32 + lane] = char(rint(clamp(v1 * ((km1 > 0.0f) ? (127.0f / km1) : 0.0f), -127.0f, 127.0f)));
  kdst[64 + lane] = char(rint(clamp(v2 * ((km2 > 0.0f) ? (127.0f / km2) : 0.0f), -127.0f, 127.0f)));
  kdst[96 + lane] = char(rint(clamp(v3 * ((km3 > 0.0f) ? (127.0f / km3) : 0.0f), -127.0f, 127.0f)));
  if (lane == 0u) k_sc[sc_idx] = half4(float4(km0, km1, km2, km3) * (1.0f / 127.0f));

  const device bfloat* vsrc = qkv + row_base + ulong(a.num_heads + a.num_kv_heads + kvh) * D;
  const float u0 = float(vsrc[lane]), u1 = float(vsrc[32 + lane]), u2 = float(vsrc[64 + lane]), u3 = float(vsrc[96 + lane]);
  const float vm0 = simd_max(fabs(u0)), vm1 = simd_max(fabs(u1)), vm2 = simd_max(fabs(u2)), vm3 = simd_max(fabs(u3));
  device char* vdst = v_i8 + kv_base;
  vdst[lane] = char(rint(clamp(u0 * ((vm0 > 0.0f) ? (127.0f / vm0) : 0.0f), -127.0f, 127.0f)));
  vdst[32 + lane] = char(rint(clamp(u1 * ((vm1 > 0.0f) ? (127.0f / vm1) : 0.0f), -127.0f, 127.0f)));
  vdst[64 + lane] = char(rint(clamp(u2 * ((vm2 > 0.0f) ? (127.0f / vm2) : 0.0f), -127.0f, 127.0f)));
  vdst[96 + lane] = char(rint(clamp(u3 * ((vm3 > 0.0f) ? (127.0f / vm3) : 0.0f), -127.0f, 127.0f)));
  if (lane == 0u) v_sc[sc_idx] = half4(float4(vm0, vm1, vm2, vm3) * (1.0f / 127.0f));
}

// GQA-8 FlashDecoding split-K over Group-32 INT8 global KV (SPLITS=64, reuses ergo_flash_attn_reduce).
[[kernel, max_total_threads_per_threadgroup(256)]]
void ergo_flash_attn_split_i8(const device bfloat* q_in [[buffer(0)]], const device char* k_i8 [[buffer(1)]],
                              const device char* v_i8 [[buffer(2)]], const device uint* seq_lens [[buffer(3)]],
                              const device uint* slots [[buffer(4)]], device float* partials [[buffer(5)]],
                              constant ErgoAttnI8Args& a [[buffer(6)]], const device uint4* tree_info [[buffer(7)]],
                              const device half4* k_sc [[buffer(8)]], const device half4* v_sc [[buffer(9)]],
                              uint3 gid [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u, SPLITS = 64u, STRIDE = 132u, BLK = 64u;
  const uint kvh = gid.x, r0 = gid.y * 4u, sp = gid.z, gqa = a.num_heads / a.num_kv_heads;
  if (kvh >= a.num_kv_heads || r0 >= a.rows || sp >= SPLITS || uint(sg) >= gqa) return;
  const uint head = kvh * gqa + uint(sg), nr = min(4u, a.rows - r0);
  const ulong n_kvh = ulong(a.num_kv_heads);
  float4 qv[4], av[4];
  float mv[4], lv[4];
  uint p_end[4], slot_id[4];
  uint4 ti[4];
  bool same_slot = true;
  uint max_pend = 0u;
  for (uint j = 0u; j < 4u; ++j) {
    mv[j] = -INFINITY; lv[j] = 0.0f; av[j] = float4(0.0f);
    if (j < nr) {
      const uint row = r0 + j;
      qv[j] = float4(((const device bfloat4*)(q_in + (ulong(row) * a.num_heads + head) * D))[lane]) * a.scale;
      slot_id[j] = slots[row];
      if (j > 0u && slot_id[j] != slot_id[0]) same_slot = false;
      ti[j] = tree_info[row];
      p_end[j] = (ti[j].z != 0u) ? ti[j].y : seq_lens[row];
      max_pend = max(max_pend, p_end[j]);
    } else {
      qv[j] = float4(0.0f); slot_id[j] = slot_id[0]; ti[j] = uint4(0u); p_end[j] = 0u;
    }
  }
  auto upd = [&](uint j, float4 kv, float4 vv) {
    const float s = simd_sum(fma(qv[j].x, kv.x, fma(qv[j].y, kv.y, fma(qv[j].z, kv.z, qv[j].w * kv.w))));
    const float nm = max(mv[j], s);
    const float al = (mv[j] == -INFINITY) ? 0.0f : exp(mv[j] - nm);
    const float pr = exp(s - nm);
    lv[j] = fma(lv[j], al, pr);
    mv[j] = nm;
    av[j] = fma(av[j], float4(al), float4(pr) * vv);
  };
  if (same_slot) {
    const ulong slot_base = ulong(slot_id[0]) * a.kv_slot_stride;
    for (uint t0 = sp * BLK; t0 < max_pend; t0 += SPLITS * BLK) {
      const uint t_lim = min(t0 + BLK, max_pend);
      for (uint t = t0; t < t_lim; ++t) {
        const ulong sc_i = (slot_base + t) * n_kvh + ulong(kvh);
        const ulong kv_i = sc_i * D;
        const float4 kv = float4(((const device char4*)(k_i8 + kv_i))[lane]) * float(k_sc[sc_i][lane >> 3]);
        const float4 vv = float4(((const device char4*)(v_i8 + kv_i))[lane]) * float(v_sc[sc_i][lane >> 3]);
        if (t < p_end[0]) upd(0u, kv, vv);
        if (nr > 1u && t < p_end[1]) upd(1u, kv, vv);
        if (nr > 2u && t < p_end[2]) upd(2u, kv, vv);
        if (nr > 3u && t < p_end[3]) upd(3u, kv, vv);
      }
    }
    for (uint j = 0u; j < nr; ++j) {
      for (uint m = ti[j].z, lp = ti[j].y; m != 0u; m &= m - 1u, ++lp) {
        if (((lp >> 6u) & (SPLITS - 1u)) == sp) {
          const ulong sc_i = (slot_base + ti[j].y + ctz(m)) * n_kvh + ulong(kvh);
          const ulong kv_i = sc_i * D;
          upd(j, float4(((const device char4*)(k_i8 + kv_i))[lane]) * float(k_sc[sc_i][lane >> 3]),
                 float4(((const device char4*)(v_i8 + kv_i))[lane]) * float(v_sc[sc_i][lane >> 3]));
        }
      }
    }
  } else {
    for (uint j = 0u; j < nr; ++j) {
      const ulong slot_base = ulong(slot_id[j]) * a.kv_slot_stride;
      for (uint t0 = sp * BLK; t0 < p_end[j]; t0 += SPLITS * BLK) {
        const uint t_lim = min(t0 + BLK, p_end[j]);
        for (uint t = t0; t < t_lim; ++t) {
          const ulong sc_i = (slot_base + t) * n_kvh + ulong(kvh);
          const ulong kv_i = sc_i * D;
          upd(j, float4(((const device char4*)(k_i8 + kv_i))[lane]) * float(k_sc[sc_i][lane >> 3]),
                 float4(((const device char4*)(v_i8 + kv_i))[lane]) * float(v_sc[sc_i][lane >> 3]));
        }
      }
      for (uint m = ti[j].z, lp = ti[j].y; m != 0u; m &= m - 1u, ++lp) {
        if (((lp >> 6u) & (SPLITS - 1u)) == sp) {
          const ulong sc_i = (slot_base + ti[j].y + ctz(m)) * n_kvh + ulong(kvh);
          const ulong kv_i = sc_i * D;
          upd(j, float4(((const device char4*)(k_i8 + kv_i))[lane]) * float(k_sc[sc_i][lane >> 3]),
                 float4(((const device char4*)(v_i8 + kv_i))[lane]) * float(v_sc[sc_i][lane >> 3]));
        }
      }
    }
  }
  for (uint j = 0u; j < nr; ++j) {
    device float* dst = partials + (ulong((r0 + j) * a.num_heads + head) * SPLITS + sp) * STRIDE;
    if (lane == 0u) { dst[0] = mv[j]; dst[1] = lv[j]; }
    ((device float4*)(dst + 4u))[lane] = av[j];
  }
}

// Fallback causal Flash Attention over Group-32 INT8 global KV (4 simdgroups per (head, row)).
kernel void ergo_flash_attn_i8(const device bfloat* q_in [[buffer(0)]], const device char* k_i8 [[buffer(1)]],
                               const device char* v_i8 [[buffer(2)]], const device uint* seq_lens [[buffer(3)]],
                               const device uint* slots [[buffer(4)]], device bfloat* out [[buffer(5)]],
                               constant ErgoAttnI8Args& a [[buffer(6)]], const device uint4* tree_info [[buffer(7)]],
                               const device half4* k_sc [[buffer(8)]], const device half4* v_sc [[buffer(9)]],
                               uint2 gid [[threadgroup_position_in_grid]],
                               ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u;
  const uint head = gid.x, row = gid.y;
  if (head >= a.num_heads || row >= a.rows) return;
  const uint kvh = head / (a.num_heads / a.num_kv_heads);
  const float4 qv = float4(((const device bfloat4*)(q_in + (ulong(row) * a.num_heads + head) * D))[lane]) * a.scale;
  const ulong slot_base = ulong(slots[row]) * a.kv_slot_stride, n_kvh = ulong(a.num_kv_heads);
  const uint4 ti = tree_info[row];
  const uint p_end = (ti.z != 0u) ? ti.y : seq_lens[row];
  float m_val = -INFINITY, l_val = 0.0f;
  float4 av = float4(0.0f);
  auto step = [&](uint phys_t) {
    const ulong sc_i = (slot_base + phys_t) * n_kvh + ulong(kvh);
    const ulong kv_i = sc_i * D;
    const float4 kv = float4(((const device char4*)(k_i8 + kv_i))[lane]) * float(k_sc[sc_i][lane >> 3]);
    const float s = simd_sum(fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, qv.w * kv.w))));
    const float nm = max(m_val, s);
    const float al = (m_val == -INFINITY) ? 0.0f : exp(m_val - nm);
    const float pr = exp(s - nm);
    l_val = fma(l_val, al, pr);
    m_val = nm;
    const float4 vv = float4(((const device char4*)(v_i8 + kv_i))[lane]) * float(v_sc[sc_i][lane >> 3]);
    av = fma(av, float4(al), float4(pr) * vv);
  };
  for (uint t = uint(sg); t < p_end; t += 4u) step(t);
  for (uint m = ti.z, lp = ti.y; m != 0u; m &= m - 1u, ++lp)
    if ((lp & 3u) == uint(sg)) step(ti.y + ctz(m));
  threadgroup float tg_m[4], tg_l[4];
  threadgroup float4 tg_a[4][32];
  if (lane == 0u) { tg_m[sg] = m_val; tg_l[sg] = l_val; }
  tg_a[sg][lane] = av;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  const float gm = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
  float gl = 0.0f;
  float4 ov = float4(0.0f);
  for (uint s = 0u; s < 4u; ++s) {
    const float w = (tg_l[s] > 0.0f) ? exp(tg_m[s] - gm) : 0.0f;
    gl += tg_l[s] * w;
    ov = fma(tg_a[s][lane], float4(w), ov);
  }
  const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  ((device bfloat4*)(out + (ulong(row) * a.num_heads + head) * D))[lane] = bfloat4(ov * inv_l);
}

// Compact accepted speculative tree positions in Group-32 INT8 global KV + half4 scales (1 TG per global layer).
kernel void ergo_kv_compact_i8(device char4* k_i8 [[buffer(0)]], device char4* v_i8 [[buffer(1)]],
                               device half4* k_sc [[buffer(2)]], device half4* v_sc [[buffer(3)]],
                               constant ErgoKvCompactI8Args& a [[buffer(4)]],
                               uint layer [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
  const ulong lbase = ulong(layer) * ulong(a.layer_stride_c4) + ulong(a.slot) * ulong(a.kv_slot_stride) * ulong(a.row_c4);
  const ulong sbase = ulong(layer) * ulong(a.sc_layer_stride) + ulong(a.slot) * ulong(a.kv_slot_stride) * ulong(a.sc_row);
  for (uint k = 1u; k < a.kept; ++k) {
    const uint src_r = a.path[k];
    if (src_r == k) continue;
    const uint sp = a.base + src_r, dp = a.base + k;
    const ulong so = lbase + ulong(sp) * a.row_c4, doff = lbase + ulong(dp) * a.row_c4;
    for (uint i = tid; i < a.row_c4; i += 256u) {
      k_i8[doff + i] = k_i8[so + i];
      v_i8[doff + i] = v_i8[so + i];
    }
    if (tid < a.sc_row) {
      k_sc[sbase + ulong(dp) * a.sc_row + tid] = k_sc[sbase + ulong(sp) * a.sc_row + tid];
      v_sc[sbase + ulong(dp) * a.sc_row + tid] = v_sc[sbase + ulong(sp) * a.sc_row + tid];
    }
    threadgroup_barrier(mem_flags::mem_device);
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Metal 4 NAX 32x32 FlashAttention-2 prefill over Group-32 INT8 global KV + half4 scales (20 KB TG-SRAM).
[[kernel, max_total_threads_per_threadgroup(128)]]
void ergo_flash_attn_prefill_i8_m4(const device bfloat* q_in [[buffer(0)]], const device char* k_i8 [[buffer(1)]],
                                   const device char* v_i8 [[buffer(2)]], const device uint* seq_lens [[buffer(3)]],
                                   const device uint* slots [[buffer(4)]], device bfloat* out [[buffer(5)]],
                                   constant ErgoAttnI8Args& a [[buffer(6)]], const device half4* k_sc [[buffer(7)]],
                                   const device half4* v_sc [[buffer(8)]], uint2 gid [[threadgroup_position_in_grid]],
                                   ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  constexpr uint D = 128u, Br = 32u, Bc = 32u;
  const uint head = gid.x, r0 = gid.y * Br;
  if (head >= a.num_heads || r0 >= a.rows) return;
  const uint nr = min(Br, a.rows - r0);
  const uint kvh = head / (a.num_heads / a.num_kv_heads);
  const uint seq0 = seq_lens[r0], seq_max = seq0 + nr - 1u;
  const ulong slot_base = ulong(slots[r0]) * a.kv_slot_stride, n_kvh = ulong(a.num_kv_heads);
  const uint tid = uint(sg) * 32u + uint(lane), sg_r = uint(sg) * 8u;

  threadgroup bfloat q_smem[Br][D];
  threadgroup bfloat kv_smem[Bc][D];
  threadgroup float sp_smem[Br][Bc];
  threadgroup bfloat* p_smem = reinterpret_cast<threadgroup bfloat*>(&sp_smem[0][0]);

  for (uint i = tid; i < Br * 32u; i += 128u) {
    const uint r = i >> 5, c4 = i & 31u;
    const bfloat4 qv = (r < nr)
        ? bfloat4(float4(((const device bfloat4*)(q_in + (ulong(r0 + r) * a.num_heads + head) * D))[c4]) * a.scale)
        : bfloat4(bfloat(0.0f));
    *(threadgroup bfloat4*)(&q_smem[r][c4 * 4u]) = qv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto qk_desc = matmul2d_descriptor(32, 32, 128, false, true, false);
  matmul2d<qk_desc, execution_simdgroups<4>> qk_op;
  constexpr auto pv_desc = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<pv_desc, execution_simdgroups<4>> pv_op;

  auto tQ = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(&q_smem[0][0], dextents<int, 2>(128, 32));
  auto tK = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(&kv_smem[0][0], dextents<int, 2>(128, 32));
  auto tS = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(&sp_smem[0][0], dextents<int, 2>(32, 32));
  auto tP = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(p_smem, dextents<int, 2>(32, 32));
  auto tV = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(&kv_smem[0][0], dextents<int, 2>(128, 32));

  auto o_acc = pv_op.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
  constexpr ushort C_OUT = (Br * D) / 128u;
  short orow[C_OUT], ocol[C_OUT];
  #pragma clang loop unroll(full)
  for (ushort e = 0; e < C_OUT; ++e) {
    auto idx = o_acc.get_multidimensional_index(e);
    ocol[e] = short(idx[0]);
    orow[e] = short(idx[1]);
    o_acc[e] = 0.0f;
  }

  threadgroup float al_tg[Br], inv_tg[Br];
  float m_val[8], l_val[8];
  for (uint r = 0u; r < 8u; ++r) { m_val[r] = -INFINITY; l_val[r] = 0.0f; }

  for (uint t0 = 0u; t0 < seq_max; t0 += Bc) {
    const uint bc_n = min(Bc, seq_max - t0);
    for (uint i = tid; i < Bc * 32u; i += 128u) {
      const uint c = i >> 5, d4 = i & 31u;
      bfloat4 kv = bfloat4(bfloat(0.0f));
      if (c < bc_n) {
        const ulong sc_i = (slot_base + t0 + c) * n_kvh + ulong(kvh);
        kv = bfloat4(float4(((const device char4*)(k_i8 + sc_i * D))[d4]) * float(k_sc[sc_i][d4 >> 3]));
      }
      *(threadgroup bfloat4*)(&kv_smem[c][d4 * 4u]) = kv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qk_op.run(tQ, tK, tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bfloat p_lo[8];
    const uint kv0 = t0 + uint(lane);
    for (uint r = 0u; r < 8u; ++r) {
      const uint gr = sg_r + r;
      float al = 1.0f;
      if (gr < nr) {
        const bool v0 = (uint(lane) < bc_n) && (kv0 < seq0 + gr);
        const float s0 = v0 ? sp_smem[gr][lane] : -INFINITY;
        const float rm = simd_max(s0);
        if (rm != -INFINITY) {
          const float nm = max(m_val[r], rm);
          al = (m_val[r] == -INFINITY) ? 0.0f : exp(m_val[r] - nm);
          const float e0 = v0 ? exp(s0 - nm) : 0.0f;
          l_val[r] = fma(l_val[r], al, simd_sum(e0));
          m_val[r] = nm;
          p_lo[r] = bfloat(e0);
        } else { p_lo[r] = bfloat(0.0f); }
      } else { p_lo[r] = bfloat(0.0f); }
      if (lane == 0u) al_tg[gr] = al;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < 8u; ++r) p_smem[(sg_r + r) * Bc + lane] = p_lo[r];
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < C_OUT; ++e) o_acc[e] *= al_tg[orow[e]];
    for (uint i = tid; i < Bc * 32u; i += 128u) {
      const uint c = i >> 5, d4 = i & 31u;
      bfloat4 vv = bfloat4(bfloat(0.0f));
      if (c < bc_n) {
        const ulong sc_i = (slot_base + t0 + c) * n_kvh + ulong(kvh);
        vv = bfloat4(float4(((const device char4*)(v_i8 + sc_i * D))[d4]) * float(v_sc[sc_i][d4 >> 3]));
      }
      *(threadgroup bfloat4*)(&kv_smem[c][d4 * 4u]) = vv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pv_op.run(tP, tV, o_acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint r = 0u; r < 8u; ++r) {
    if (lane == 0u) inv_tg[sg_r + r] = (l_val[r] > 0.0f) ? (1.0f / l_val[r]) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (ushort e = 0; e < C_OUT; ++e) {
    const uint gr = uint(orow[e]);
    if (gr < nr) out[(ulong(r0 + gr) * a.num_heads + head) * D + uint(ocol[e])] = bfloat(o_acc[e] * inv_tg[gr]);
  }
}
#endif
