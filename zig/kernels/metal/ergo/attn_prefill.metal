// Metal 4 NA tiled FlashAttention-2 prefill + 0-ULP GQA-8 FlashDecoding split-K for global decode.
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct ErgoPrefillAttnArgs {
  uint rows, num_heads, num_kv_heads, ring_size;
  uint sliding_window, kv_slot_stride;
  float scale, pad;
};
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

// Exact 32 KiB union for BQ=64 x BKV=128 NAX FlashAttention-2 (8 SGs/TG on M5).
union ErgoAttnSmSP128 {
  float s[64 * 128];
  bfloat p[64 * 256];
};

// Direct-device Q/K/V Metal 4 NAX FlashAttention-2 (BQ=64, BKV=128, 32 KiB TG, 8 SGs, ring-wrap safe).
[[kernel, max_total_threads_per_threadgroup(256)]]
void ergo_flash_attn_prefill_m4(const device bfloat* q_in [[buffer(0)]], const device bfloat* k_cache [[buffer(1)]],
                                const device bfloat* v_cache [[buffer(2)]], const device uint* seq_lens [[buffer(3)]],
                                const device uint* slots [[buffer(4)]], device bfloat* out [[buffer(5)]],
                                constant ErgoPrefillAttnArgs& a [[buffer(6)]], uint2 gid [[threadgroup_position_in_grid]],
                                ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  constexpr uint BQ = 64u, BKV = 128u, HD = 128u;
  const uint q0 = gid.x * BQ, head = gid.y;
  if (head >= a.num_heads || q0 >= a.rows) return;
  const uint m_rem = min(BQ, a.rows - q0);
  const uint kv_head = head / (a.num_heads / a.num_kv_heads);
  const uint slot = slots[q0];
  const ulong slot_base = ulong(slot) * a.kv_slot_stride;
  const ulong kv_stride = ulong(a.num_kv_heads) * HD, q_stride = ulong(a.num_heads) * HD, kh_off = ulong(kv_head) * HD;

  threadgroup ErgoAttnSmSP128 sm;
  uint seq_r[8], sw_r[8];
  float m_r[8], l_r[8];
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 8u; ++j) {
    const uint r = uint(sg) + j * 8u;
    const uint sq = (r < m_rem) ? seq_lens[q0 + r] : 0u;
    seq_r[j] = sq;
    sw_r[j] = (a.sliding_window != 0u && sq > a.sliding_window) ? (sq - a.sliding_window) : 0u;
    m_r[j] = -INFINITY; l_r[j] = 0.0f;
  }
  uint min_kv = 0xFFFFFFFFu, max_kv = 0u;
  for (uint r = 0u; r < m_rem; ++r) {
    const uint sq = seq_lens[q0 + r];
    const uint sw = (a.sliding_window != 0u && sq > a.sliding_window) ? (sq - a.sliding_window) : 0u;
    min_kv = min(min_kv, sw); max_kv = max(max_kv, sq);
  }
  if (min_kv >= max_kv) {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
      const uint r = uint(sg) + j * 8u;
      if (r < m_rem) *(device bfloat4*)(out + (ulong(q0 + r) * a.num_heads + head) * HD + uint(lane) * 4u) = bfloat4(bfloat(0.0f));
    }
    return;
  }

  const device bfloat* q_base = q_in + ulong(q0) * q_stride + ulong(head) * HD;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ((device bfloat*)q_base, dextents<int32_t, 2>(int(q_stride), int(m_rem)));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sm.s, dextents<int32_t, 2>(BKV, BQ));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP(sm.p, dextents<int32_t, 2>(256, BQ));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tKV_d((device bfloat*)k_cache, dextents<int32_t, 2>(int(kv_stride), 1));
  constexpr auto descQK = matmul2d_descriptor(64, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto descPV = matmul2d_descriptor(64, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descQK, execution_simdgroups<8>> opQK;
  matmul2d<descPV, execution_simdgroups<8>> opPV;
  auto oT = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV_d), float>();
  constexpr ushort C_OUT = (BQ * HD) / 256u;
  short orow[C_OUT], ocol[C_OUT];
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < C_OUT; ++i) {
    auto idx = oT.get_multidimensional_index(i);
    ocol[i] = short(idx[0]); orow[i] = short(idx[1]); oT[i] = 0.0f;
  }
  auto sQ = tQ.slice(0, 0);
  const float scale_log2e = a.scale * 1.4426950408889634f;

  for (uint kv0 = min_kv; kv0 < max_kv; ) {
    uint k_rem = min(BKV, max_kv - kv0);
    const uint pos0 = (a.ring_size != 0u) ? (kv0 % a.ring_size) : kv0;
    if (a.ring_size != 0u && pos0 + k_rem > a.ring_size) k_rem = a.ring_size - pos0;
    const device bfloat* k_ptr = k_cache + (slot_base + ulong(pos0)) * kv_stride + kh_off;
    const device bfloat* v_ptr = v_cache + (slot_base + ulong(pos0)) * kv_stride + kh_off;
    if (k_rem == BKV && m_rem == BQ) {
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQf((device bfloat*)q_base, dextents<int32_t, 2>(int(q_stride), BQ));
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tKf((device bfloat*)k_ptr, dextents<int32_t, 2>(int(kv_stride), BKV));
      auto sQf = tQf.slice<128, 64>(0, 0);
      auto sKf = tKf.slice<128, 128>(0, 0);
      opQK.run(sQf, sKf, tS);
    } else {
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK((device bfloat*)k_ptr, dextents<int32_t, 2>(int(kv_stride), int(k_rem)));
      auto sK = tK.slice(0, 0);
      opQK.run(sQ, sK, tS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool sg_rescale = false;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
      const uint r = uint(sg) + j * 8u;
      if (r < m_rem) {
        const uint c0 = uint(lane), c1 = c0 + 32u, c2 = c0 + 64u, c3 = c0 + 96u;
        const float r0 = sm.s[r * BKV + c0], r1 = sm.s[r * BKV + c1], r2 = sm.s[r * BKV + c2], r3 = sm.s[r * BKV + c3];
        const uint kp0 = kv0 + c0, kp1 = kv0 + c1, kp2 = kv0 + c2, kp3 = kv0 + c3;
        const bool v0 = (c0 < k_rem) && (kp0 >= sw_r[j]) && (kp0 < seq_r[j]);
        const bool v1 = (c1 < k_rem) && (kp1 >= sw_r[j]) && (kp1 < seq_r[j]);
        const bool v2 = (c2 < k_rem) && (kp2 >= sw_r[j]) && (kp2 < seq_r[j]);
        const bool v3 = (c3 < k_rem) && (kp3 >= sw_r[j]) && (kp3 < seq_r[j]);
        const float s0 = v0 ? (r0 * scale_log2e) : -INFINITY, s1 = v1 ? (r1 * scale_log2e) : -INFINITY;
        const float s2 = v2 ? (r2 * scale_log2e) : -INFINITY, s3 = v3 ? (r3 * scale_log2e) : -INFINITY;
        const float rm = simd_max(max(max(s0, s1), max(s2, s3)));
        const float old_m = m_r[j];
        float nm = old_m, al = 1.0f;
        if (rm > -INFINITY) {
          if (old_m == -INFINITY) { nm = rm; al = 0.0f; }
          else if (rm > old_m + 16.0f) { nm = rm; al = exp2(old_m - nm); sg_rescale = true; }
        }
        const float p0 = v0 ? exp2(s0 - nm) : 0.0f, p1 = v1 ? exp2(s1 - nm) : 0.0f;
        const float p2 = v2 ? exp2(s2 - nm) : 0.0f, p3 = v3 ? exp2(s3 - nm) : 0.0f;
        m_r[j] = nm;
        l_r[j] = fma(l_r[j], al, simd_sum((p0 + p1) + (p2 + p3)));
        sm.p[r * 256u + c0] = bfloat(p0); sm.p[r * 256u + c1] = bfloat(p1);
        sm.p[r * 256u + c2] = bfloat(p2); sm.p[r * 256u + c3] = bfloat(p3);
        if (lane == 0u) sm.s[r * BKV + 64u] = al;
      } else {
        const uint c0 = uint(lane);
        sm.p[r * 256u + c0] = bfloat(0.0f); sm.p[r * 256u + c0 + 32u] = bfloat(0.0f);
        sm.p[r * 256u + c0 + 64u] = bfloat(0.0f); sm.p[r * 256u + c0 + 96u] = bfloat(0.0f);
        if (lane == 0u) sm.s[r * BKV + 64u] = 1.0f;
      }
    }
    if (lane == 0u) sm.s[uint(sg) * BKV + 65u] = sg_rescale ? 1.0f : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((sm.s[65u] + sm.s[193u] + sm.s[321u] + sm.s[449u] + sm.s[577u] + sm.s[705u] + sm.s[833u] + sm.s[961u]) > 0.0f) {
      #pragma clang loop unroll(full)
      for (ushort i = 0; i < C_OUT; ++i) oT[i] *= sm.s[uint(orow[i]) * BKV + 64u];
    }
    auto sP = tP.slice<128, 64>(0, 0);
    if (k_rem == BKV) {
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tVf((device bfloat*)v_ptr, dextents<int32_t, 2>(int(kv_stride), BKV));
      auto sVf = tVf.slice<128, 128>(0, 0);
      opPV.run(sP, sVf, oT);
    } else {
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV((device bfloat*)v_ptr, dextents<int32_t, 2>(int(kv_stride), int(k_rem)));
      auto sV = tV.slice(0, 0);
      opPV.run(sP, sV, oT);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    kv0 += k_rem;
  }

  if (lane == 0u) {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) sm.s[(uint(sg) + j * 8u) * BKV + 64u] = l_r[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < C_OUT; ++i) {
    const uint qr = uint(orow[i]);
    if (qr < m_rem) {
      const float gl = sm.s[qr * BKV + 64u];
      out[(ulong(q0 + qr) * a.num_heads + head) * HD + uint(ocol[i])] = bfloat(oT[i] * ((gl > 0.0f) ? (1.0f / gl) : 0.0f));
    }
  }
}

struct ErgoPrefillLinearArgs { uint rows, k, n, out_f32; };

// Metal 4 NA 128x128 BF16 GEMM for prefill (rows > 8); supports both BF16 and FP32 outputs.
[[kernel, max_total_threads_per_threadgroup(256)]]
void ergo_bf16_gemm_m4(device bfloat* x [[buffer(0)]], device bfloat* w [[buffer(1)]],
                       device uchar* y [[buffer(2)]], constant ErgoPrefillLinearArgs& a [[buffer(3)]],
                       uint2 gid [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  const int r0 = int(gid.y) * 128, c0 = int(gid.x) * 128;
  if (uint(r0) >= a.rows || uint(c0) >= a.n) return;
  auto A = tensor<device bfloat, dextents<int, 2>, tensor_inline>(x, dextents<int, 2>(int(a.k), int(a.rows)));
  auto B = tensor<device bfloat, dextents<int, 2>, tensor_inline>(w, dextents<int, 2>(int(a.k), int(a.n)));
  constexpr auto desc = matmul2d_descriptor(128, 128, dynamic_length_v<int>, false, true, false);
  matmul2d<desc, execution_simdgroups<8>> op;
  auto sA = A.slice(0, r0), sB = B.slice(0, c0);
  if (a.out_f32 != 0u) {
    auto C = tensor<device float, dextents<int, 2>, tensor_inline>(reinterpret_cast<device float*>(y), dextents<int, 2>(int(a.n), int(a.rows)));
    auto sC = C.slice(c0, r0); op.run(sA, sB, sC);
  } else {
    auto C = tensor<device bfloat, dextents<int, 2>, tensor_inline>(reinterpret_cast<device bfloat*>(y), dextents<int, 2>(int(a.n), int(a.rows)));
    auto sC = C.slice(c0, r0); op.run(sA, sB, sC);
  }
}

// Metal 4 NA 16x64 BF16 linear for 2-stream decode (rows 13..16): single weight pass at ~800 GB/s.
[[kernel, max_total_threads_per_threadgroup(128)]]
void ergo_bf16_small_m4(device bfloat* x [[buffer(0)]], device bfloat* w [[buffer(1)]],
                        device uchar* y [[buffer(2)]], constant ErgoPrefillLinearArgs& a [[buffer(3)]],
                        uint2 gid [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  const int r0 = int(gid.y) * 16, c0 = int(gid.x) * 64;
  if (uint(r0) >= a.rows || uint(c0) >= a.n) return;
  auto A = tensor<device bfloat, dextents<int, 2>, tensor_inline>(x, dextents<int, 2>(int(a.k), int(a.rows)));
  auto B = tensor<device bfloat, dextents<int, 2>, tensor_inline>(w, dextents<int, 2>(int(a.k), int(a.n)));
  constexpr auto desc = matmul2d_descriptor(16, 64, dynamic_length_v<int>, false, true, false);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto sA = A.slice(0, r0), sB = B.slice(0, c0);
  if (a.out_f32 != 0u) {
    auto C = tensor<device float, dextents<int, 2>, tensor_inline>(reinterpret_cast<device float*>(y), dextents<int, 2>(int(a.n), int(a.rows)));
    auto sC = C.slice(c0, r0); op.run(sA, sB, sC);
  } else {
    auto C = tensor<device bfloat, dextents<int, 2>, tensor_inline>(reinterpret_cast<device bfloat*>(y), dextents<int, 2>(int(a.n), int(a.rows)));
    auto sC = C.slice(c0, r0); op.run(sA, sB, sC);
  }
}

inline float ergo_m4_fma4(float4 a, float4 b, float c) { return fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, fma(a.w, b.w, c)))); }

// 0-ULP exact 2-col/SG BF16 linear for rows=2..8 (K%8==0), branchless inner loops.
kernel void ergo_bf16_linear_2c(const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]],
                                device uchar* y [[buffer(2)]], constant ErgoPrefillLinearArgs& a [[buffer(3)]],
                                uint2 gid [[threadgroup_position_in_grid]], uint2 tpg [[threads_per_threadgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint col0 = (gid.x * (tpg.x >> 5) + uint(sg)) * 2u, rows = a.rows;
  if (col0 >= a.n || rows == 0u) return;
  const bool has1 = (col0 + 1u) < a.n;
  const device bfloat4 *w0p = (const device bfloat4*)(w + ulong(col0) * a.k);
  const device bfloat4 *w1p = has1 ? (const device bfloat4*)(w + ulong(col0 + 1u) * a.k) : w0p;
  const device bfloat4 *x4 = (const device bfloat4*)x;
  const uint k4 = a.k >> 2, k8 = a.k >> 3;
  float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0, c0=0,c1=0,c2=0,c3=0,c4=0,c5=0,c6=0,c7=0;
  const ulong s1=(rows>1u)?k4:0ul, s2=(rows>2u)?2ul*k4:0ul, s3=(rows>3u)?3ul*k4:0ul;
  const ulong s4=(rows>4u)?4ul*k4:0ul, s5=(rows>5u)?5ul*k4:0ul, s6=(rows>6u)?6ul*k4:0ul, s7=(rows>7u)?7ul*k4:0ul;
  if (rows == 2u) {
    for (uint j = lane; j < k8; j += 32u) {
      uint i = j << 1; float4 u0=float4(w0p[i]), u1=float4(w0p[i+1u]), v0=float4(w1p[i]), v1=float4(w1p[i+1u]);
      float4 xa=float4(x4[i]), xb=float4(x4[i+1u]); a0=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a0)); c0=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c0));
      xa=float4(x4[s1+i]); xb=float4(x4[s1+i+1u]); a1=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a1)); c1=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c1));
    }
  } else if (rows <= 4u) {
    for (uint j = lane; j < k8; j += 32u) {
      uint i = j << 1; float4 u0=float4(w0p[i]), u1=float4(w0p[i+1u]), v0=float4(w1p[i]), v1=float4(w1p[i+1u]);
      float4 xa=float4(x4[i]), xb=float4(x4[i+1u]); a0=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a0)); c0=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c0));
      xa=float4(x4[s1+i]); xb=float4(x4[s1+i+1u]); a1=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a1)); c1=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c1));
      xa=float4(x4[s2+i]); xb=float4(x4[s2+i+1u]); a2=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a2)); c2=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c2));
      xa=float4(x4[s3+i]); xb=float4(x4[s3+i+1u]); a3=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a3)); c3=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c3));
    }
  } else if (rows <= 6u) {
    for (uint j = lane; j < k8; j += 32u) {
      uint i = j << 1; float4 u0=float4(w0p[i]), u1=float4(w0p[i+1u]), v0=float4(w1p[i]), v1=float4(w1p[i+1u]);
      float4 xa=float4(x4[i]), xb=float4(x4[i+1u]); a0=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a0)); c0=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c0));
      xa=float4(x4[s1+i]); xb=float4(x4[s1+i+1u]); a1=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a1)); c1=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c1));
      xa=float4(x4[s2+i]); xb=float4(x4[s2+i+1u]); a2=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a2)); c2=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c2));
      xa=float4(x4[s3+i]); xb=float4(x4[s3+i+1u]); a3=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a3)); c3=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c3));
      xa=float4(x4[s4+i]); xb=float4(x4[s4+i+1u]); a4=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a4)); c4=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c4));
      xa=float4(x4[s5+i]); xb=float4(x4[s5+i+1u]); a5=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a5)); c5=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c5));
    }
  } else {
    for (uint j = lane; j < k8; j += 32u) {
      uint i = j << 1; float4 u0=float4(w0p[i]), u1=float4(w0p[i+1u]), v0=float4(w1p[i]), v1=float4(w1p[i+1u]);
      float4 xa=float4(x4[i]), xb=float4(x4[i+1u]); a0=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a0)); c0=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c0));
      xa=float4(x4[s1+i]); xb=float4(x4[s1+i+1u]); a1=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a1)); c1=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c1));
      xa=float4(x4[s2+i]); xb=float4(x4[s2+i+1u]); a2=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a2)); c2=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c2));
      xa=float4(x4[s3+i]); xb=float4(x4[s3+i+1u]); a3=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a3)); c3=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c3));
      xa=float4(x4[s4+i]); xb=float4(x4[s4+i+1u]); a4=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a4)); c4=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c4));
      xa=float4(x4[s5+i]); xb=float4(x4[s5+i+1u]); a5=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a5)); c5=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c5));
      xa=float4(x4[s6+i]); xb=float4(x4[s6+i+1u]); a6=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a6)); c6=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c6));
      xa=float4(x4[s7+i]); xb=float4(x4[s7+i+1u]); a7=ergo_m4_fma4(xa,u0,ergo_m4_fma4(xb,u1,a7)); c7=ergo_m4_fma4(xa,v0,ergo_m4_fma4(xb,v1,c7));
    }
  }
  auto store = [&](uint r, float t0, float t1) {
    float s0 = simd_sum(t0), s1v = simd_sum(t1);
    if (lane == 0u) {
      ulong idx = ulong(r) * a.n + col0;
      if (a.out_f32 != 0u) { ((device float*)y)[idx] = s0; if (has1) ((device float*)y)[idx + 1u] = s1v; }
      else { ((device bfloat*)y)[idx] = bfloat(s0); if (has1) ((device bfloat*)y)[idx + 1u] = bfloat(s1v); }
    }
  };
  store(0u,a0,c0); if (rows>1u) store(1u,a1,c1); if (rows>2u) store(2u,a2,c2); if (rows>3u) store(3u,a3,c3);
  if (rows>4u) store(4u,a4,c4); if (rows>5u) store(5u,a5,c5); if (rows>6u) store(6u,a6,c6); if (rows>7u) store(7u,a7,c7);
}

// 0-ULP exact 1-col/SG BF16 linear for rows=9..12 (K%8==0), single weight pass, zero inner branches.
kernel void ergo_bf16_linear_hi(const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]],
                                device uchar* y [[buffer(2)]], constant ErgoPrefillLinearArgs& a [[buffer(3)]],
                                uint2 gid [[threadgroup_position_in_grid]], uint2 tpg [[threads_per_threadgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint col = gid.x * (tpg.x >> 5) + uint(sg), rows = a.rows;
  if (col >= a.n || rows == 0u) return;
  const device bfloat4 *wp = (const device bfloat4*)(w + ulong(col) * a.k), *x4 = (const device bfloat4*)x;
  const uint k4 = a.k >> 2, k8 = a.k >> 3;
  float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,a8=0,a9=0,a10=0,a11=0;
  const ulong s1=k4, s2=2ul*k4, s3=3ul*k4, s4=4ul*k4, s5=5ul*k4, s6=6ul*k4, s7=7ul*k4, s8=8ul*k4;
  const ulong s9=(rows>9u)?9ul*k4:0ul, s10=(rows>10u)?10ul*k4:0ul, s11=(rows>11u)?11ul*k4:0ul;
  for (uint j = lane; j < k8; j += 32u) {
    uint i = j << 1; float4 w0 = float4(wp[i]), w1 = float4(wp[i+1u]);
    a0 = ergo_m4_fma4(float4(x4[i]), w0, ergo_m4_fma4(float4(x4[i+1u]), w1, a0));
    a1 = ergo_m4_fma4(float4(x4[s1+i]), w0, ergo_m4_fma4(float4(x4[s1+i+1u]), w1, a1));
    a2 = ergo_m4_fma4(float4(x4[s2+i]), w0, ergo_m4_fma4(float4(x4[s2+i+1u]), w1, a2));
    a3 = ergo_m4_fma4(float4(x4[s3+i]), w0, ergo_m4_fma4(float4(x4[s3+i+1u]), w1, a3));
    a4 = ergo_m4_fma4(float4(x4[s4+i]), w0, ergo_m4_fma4(float4(x4[s4+i+1u]), w1, a4));
    a5 = ergo_m4_fma4(float4(x4[s5+i]), w0, ergo_m4_fma4(float4(x4[s5+i+1u]), w1, a5));
    a6 = ergo_m4_fma4(float4(x4[s6+i]), w0, ergo_m4_fma4(float4(x4[s6+i+1u]), w1, a6));
    a7 = ergo_m4_fma4(float4(x4[s7+i]), w0, ergo_m4_fma4(float4(x4[s7+i+1u]), w1, a7));
    a8 = ergo_m4_fma4(float4(x4[s8+i]), w0, ergo_m4_fma4(float4(x4[s8+i+1u]), w1, a8));
    a9 = ergo_m4_fma4(float4(x4[s9+i]), w0, ergo_m4_fma4(float4(x4[s9+i+1u]), w1, a9));
    a10 = ergo_m4_fma4(float4(x4[s10+i]), w0, ergo_m4_fma4(float4(x4[s10+i+1u]), w1, a10));
    a11 = ergo_m4_fma4(float4(x4[s11+i]), w0, ergo_m4_fma4(float4(x4[s11+i+1u]), w1, a11));
  }
  auto store = [&](uint r, float v) {
    float s = simd_sum(v);
    if (lane == 0u) { ulong idx = ulong(r) * a.n + col; if (a.out_f32 != 0u) ((device float*)y)[idx] = s; else ((device bfloat*)y)[idx] = bfloat(s); }
  };
  store(0,a0); store(1,a1); store(2,a2); store(3,a3); store(4,a4); store(5,a5); store(6,a6); store(7,a7); store(8,a8);
  if (rows>9u) store(9,a9); if (rows>10u) store(10,a10); if (rows>11u) store(11,a11);
}

// 0-ULP exact 1-col/TG (256 th/TG) BF16 linear for small out_n (e.g. N=256 router), rows=1..8 (saturates all 80 cores).
[[kernel, max_total_threads_per_threadgroup(256)]]
void ergo_bf16_linear_1c_tg(const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]],
                            device uchar* y [[buffer(2)]], constant ErgoPrefillLinearArgs& a [[buffer(3)]],
                            uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint col = gid.x, rows = a.rows;
  if (col >= a.n || rows == 0u) return;
  const uint k4 = a.k >> 2;
  const device bfloat4 *w4 = (const device bfloat4*)(w + ulong(col) * a.k), *x4 = (const device bfloat4*)x;
  float acc[8] = {0,0,0,0,0,0,0,0};
  const ulong s1=(rows>1u)?ulong(k4):0ul, s2=(rows>2u)?2ul*k4:0ul, s3=(rows>3u)?3ul*k4:0ul;
  const ulong s4=(rows>4u)?4ul*k4:0ul, s5=(rows>5u)?5ul*k4:0ul, s6=(rows>6u)?6ul*k4:0ul, s7=(rows>7u)?7ul*k4:0ul;
  if (rows == 1u) {
    for (uint i = tid; i < k4; i += 256u) acc[0] = ergo_m4_fma4(float4(x4[i]), float4(w4[i]), acc[0]);
  } else if (rows == 2u) {
    for (uint i = tid; i < k4; i += 256u) {
      float4 wv = float4(w4[i]);
      acc[0] = ergo_m4_fma4(float4(x4[i]), wv, acc[0]); acc[1] = ergo_m4_fma4(float4(x4[s1+i]), wv, acc[1]);
    }
  } else if (rows <= 4u) {
    for (uint i = tid; i < k4; i += 256u) {
      float4 wv = float4(w4[i]);
      acc[0] = ergo_m4_fma4(float4(x4[i]), wv, acc[0]);    acc[1] = ergo_m4_fma4(float4(x4[s1+i]), wv, acc[1]);
      acc[2] = ergo_m4_fma4(float4(x4[s2+i]), wv, acc[2]); acc[3] = ergo_m4_fma4(float4(x4[s3+i]), wv, acc[3]);
    }
  } else {
    for (uint i = tid; i < k4; i += 256u) {
      float4 wv = float4(w4[i]);
      acc[0] = ergo_m4_fma4(float4(x4[i]), wv, acc[0]);    acc[1] = ergo_m4_fma4(float4(x4[s1+i]), wv, acc[1]);
      acc[2] = ergo_m4_fma4(float4(x4[s2+i]), wv, acc[2]); acc[3] = ergo_m4_fma4(float4(x4[s3+i]), wv, acc[3]);
      acc[4] = ergo_m4_fma4(float4(x4[s4+i]), wv, acc[4]); acc[5] = ergo_m4_fma4(float4(x4[s5+i]), wv, acc[5]);
      acc[6] = ergo_m4_fma4(float4(x4[s6+i]), wv, acc[6]); acc[7] = ergo_m4_fma4(float4(x4[s7+i]), wv, acc[7]);
    }
  }
  threadgroup float sh[64];
  for (uint r = 0u; r < rows; ++r) { float v = simd_sum(acc[r]); if (lane == 0u) sh[r * 8u + sg] = v; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < rows) {
    float tot = sh[lane*8u]+sh[lane*8u+1u]+sh[lane*8u+2u]+sh[lane*8u+3u]+sh[lane*8u+4u]+sh[lane*8u+5u]+sh[lane*8u+6u]+sh[lane*8u+7u];
    ulong idx = ulong(lane) * a.n + col;
    if (a.out_f32 != 0u) ((device float*)y)[idx] = tot; else ((device bfloat*)y)[idx] = bfloat(tot);
  }
}
#endif

// 0-ULP GQA-8 FlashDecoding split-K (SPLITS=64, 64-tok contiguous blocks, up to 4 rows/TG, 1 SG per Q head).
[[kernel, max_total_threads_per_threadgroup(256)]]
void ergo_flash_attn_split(const device bfloat* q_in [[buffer(0)]], const device bfloat* k_cache [[buffer(1)]],
                           const device bfloat* v_cache [[buffer(2)]], const device uint* seq_lens [[buffer(3)]],
                           const device uint* slots [[buffer(4)]], device float* partials [[buffer(5)]],
                           constant ErgoPrefillAttnArgs& a [[buffer(6)]], const device uint4* tree_info [[buffer(7)]],
                           uint3 gid [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u, SPLITS = 64u, STRIDE = 132u, BLK = 64u;
  const uint kvh = gid.x, r0 = gid.y * 4u, sp = gid.z, gqa = a.num_heads / a.num_kv_heads;
  if (kvh >= a.num_kv_heads || r0 >= a.rows || sp >= SPLITS || uint(sg) >= gqa) return;
  const uint head = kvh * gqa + uint(sg), nr = min(4u, a.rows - r0);
  const ulong kv_stride = ulong(a.num_kv_heads) * D, kh_off = ulong(kvh) * D;
  float4 qv[4], av[4];
  float mv[4], lv[4];
  uint p_end[4], sw_start[4], slot_id[4];
  uint4 ti[4];
  bool same_slot = true;
  uint max_pend = 0u, min_sw = 0xFFFFFFFFu;
  for (uint j = 0u; j < 4u; ++j) {
    mv[j] = -INFINITY; lv[j] = 0.0f; av[j] = float4(0.0f);
    if (j < nr) {
      const uint row = r0 + j;
      qv[j] = float4(((const device bfloat4*)(q_in + (ulong(row) * a.num_heads + head) * D))[lane]) * a.scale;
      slot_id[j] = slots[row];
      if (j > 0u && slot_id[j] != slot_id[0]) same_slot = false;
      const uint total_seq = seq_lens[row];
      ti[j] = tree_info[row];
      const uint log_seq = (ti[j].z != 0u) ? ti[j].x : total_seq;
      sw_start[j] = (a.sliding_window != 0u && log_seq > a.sliding_window) ? (log_seq - a.sliding_window) : 0u;
      p_end[j] = (ti[j].z != 0u) ? ti[j].y : total_seq;
      max_pend = max(max_pend, p_end[j]);
      min_sw = min(min_sw, sw_start[j]);
    } else {
      qv[j] = float4(0.0f); slot_id[j] = slot_id[0]; ti[j] = uint4(0u); sw_start[j] = 0u; p_end[j] = 0u;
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
    uint blk0 = min_sw / BLK, rem = blk0 & (SPLITS - 1u);
    blk0 += (sp >= rem) ? (sp - rem) : (SPLITS - rem + sp);
    for (uint t0 = blk0 * BLK; t0 < max_pend; t0 += SPLITS * BLK) {
      const uint t_lim = min(t0 + BLK, max_pend);
      for (uint t = t0; t < t_lim; ++t) {
        const uint pos = (a.ring_size != 0u) ? (t % a.ring_size) : t;
        const ulong kv_i = (slot_base + pos) * kv_stride + kh_off;
        const float4 kv = float4(((const device bfloat4*)(k_cache + kv_i))[lane]);
        const float4 vv = float4(((const device bfloat4*)(v_cache + kv_i))[lane]);
        if (t >= sw_start[0] && t < p_end[0]) upd(0u, kv, vv);
        if (nr > 1u && t >= sw_start[1] && t < p_end[1]) upd(1u, kv, vv);
        if (nr > 2u && t >= sw_start[2] && t < p_end[2]) upd(2u, kv, vv);
        if (nr > 3u && t >= sw_start[3] && t < p_end[3]) upd(3u, kv, vv);
      }
    }
    for (uint j = 0u; j < nr; ++j) {
      for (uint m = ti[j].z, lp = ti[j].y; m != 0u; m &= m - 1u, ++lp) {
        if (lp >= sw_start[j] && (((lp >> 6u) & (SPLITS - 1u)) == sp)) {
          const uint phys_t = ti[j].y + ctz(m), pos = (a.ring_size != 0u) ? (phys_t % a.ring_size) : phys_t;
          const ulong kv_i = (slot_base + pos) * kv_stride + kh_off;
          upd(j, float4(((const device bfloat4*)(k_cache + kv_i))[lane]),
                 float4(((const device bfloat4*)(v_cache + kv_i))[lane]));
        }
      }
    }
  } else {
    for (uint j = 0u; j < nr; ++j) {
      const ulong slot_base = ulong(slot_id[j]) * a.kv_slot_stride;
      uint blk0 = sw_start[j] / BLK, rem = blk0 & (SPLITS - 1u);
      blk0 += (sp >= rem) ? (sp - rem) : (SPLITS - rem + sp);
      for (uint t0 = blk0 * BLK; t0 < p_end[j]; t0 += SPLITS * BLK) {
        const uint t_lim = min(t0 + BLK, p_end[j]);
        for (uint t = t0; t < t_lim; ++t) {
          if (t < sw_start[j]) continue;
          const uint pos = (a.ring_size != 0u) ? (t % a.ring_size) : t;
          const ulong kv_i = (slot_base + pos) * kv_stride + kh_off;
          upd(j, float4(((const device bfloat4*)(k_cache + kv_i))[lane]),
                 float4(((const device bfloat4*)(v_cache + kv_i))[lane]));
        }
      }
      for (uint m = ti[j].z, lp = ti[j].y; m != 0u; m &= m - 1u, ++lp) {
        if (lp >= sw_start[j] && (((lp >> 6u) & (SPLITS - 1u)) == sp)) {
          const uint phys_t = ti[j].y + ctz(m), pos = (a.ring_size != 0u) ? (phys_t % a.ring_size) : phys_t;
          const ulong kv_i = (slot_base + pos) * kv_stride + kh_off;
          upd(j, float4(((const device bfloat4*)(k_cache + kv_i))[lane]),
                 float4(((const device bfloat4*)(v_cache + kv_i))[lane]));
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

// 0-ULP FlashDecoding split-K reduction across 64 splits (1 simdgroup per (head, row)).
[[kernel, max_total_threads_per_threadgroup(32)]]
void ergo_flash_attn_reduce(const device float* partials [[buffer(0)]], device bfloat* out [[buffer(1)]],
                            constant ErgoPrefillAttnArgs& a [[buffer(2)]],
                            uint2 gid [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u, SPLITS = 64u, STRIDE = 132u;
  const uint head = gid.x, row = gid.y;
  if (head >= a.num_heads || row >= a.rows) return;
  const device float* base = partials + ulong(row * a.num_heads + head) * SPLITS * STRIDE;
  float gm = -INFINITY;
  for (uint sp = 0u; sp < SPLITS; ++sp) gm = max(gm, base[sp * STRIDE]);
  float gl = 0.0f;
  float4 ov = float4(0.0f);
  for (uint sp = 0u; sp < SPLITS; ++sp) {
    const device float* p = base + sp * STRIDE;
    const float ls = p[1];
    if (ls > 0.0f) {
      const float w = exp(p[0] - gm);
      gl += ls * w;
      ov = fma(((const device float4*)(p + 4u))[lane], float4(w), ov);
    }
  }
  const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  ((device bfloat4*)(out + (ulong(row) * a.num_heads + head) * D))[lane] = bfloat4(ov * inv_l);
}

inline float ergo_attn_wo_scale(const device ushort* p, uint i, uint signs) {
  if (signs != 0u) return ((p[i >> 4] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}
inline void ergo_attn_wo_rot_store(float4 ov, float inv_l, const device ushort* su, uint base, uint su_signs,
                                   ushort lane, device half* dst_head) {
  const bfloat4 bf = bfloat4(ov * inv_l);
  const uint idx0 = base + uint(lane) * 4u;
  float v0 = float(bf.x) * ergo_attn_wo_scale(su, idx0, su_signs);
  float v1 = float(bf.y) * ergo_attn_wo_scale(su, idx0 + 1u, su_signs);
  float v2 = float(bf.z) * ergo_attn_wo_scale(su, idx0 + 2u, su_signs);
  float v3 = float(bf.w) * ergo_attn_wo_scale(su, idx0 + 3u, su_signs);
  const float a = v0 + v1, b = v0 - v1, c = v2 + v3, d = v2 - v3;
  v0 = a + c; v1 = b + d; v2 = a - c; v3 = b - d;
  for (ushort o = 1u; o < 32u; o <<= 1) {
    const float p0 = simd_shuffle_xor(v0, o), p1 = simd_shuffle_xor(v1, o);
    const float p2 = simd_shuffle_xor(v2, o), p3 = simd_shuffle_xor(v3, o);
    const bool neg = (lane & o) != 0u;
    v0 = neg ? (p0 - v0) : (v0 + p0); v1 = neg ? (p1 - v1) : (v1 + p1);
    v2 = neg ? (p2 - v2) : (v2 + p2); v3 = neg ? (p3 - v3) : (v3 + p3);
  }
  constexpr float inv_s = 0.08838834764831845f;
  ((device half4*)dst_head)[lane] = half4(half(v0 * inv_s), half(v1 * inv_s), half(v2 * inv_s), half(v3 * inv_s));
}

// Fused decode FlashGQA + EXL3 wo rotate_in (eliminates attn_out_bf16 round-trip and barrier on local layers).
[[kernel, max_total_threads_per_threadgroup(128)]]
void ergo_flash_attn_wo_rot(const device bfloat* q_in [[buffer(0)]], const device bfloat* k_cache [[buffer(1)]],
                            const device bfloat* v_cache [[buffer(2)]], const device uint* seq_lens [[buffer(3)]],
                            const device uint* slots [[buffer(4)]], device half* rot_out [[buffer(5)]],
                            constant ErgoPrefillAttnArgs& a [[buffer(6)]], const device uint4* tree_info [[buffer(7)]],
                            const device ushort* wo_su [[buffer(8)]], constant uint& su_signs [[buffer(9)]],
                            uint2 gid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u;
  const uint head = gid.x, row = gid.y;
  if (head >= a.num_heads || row >= a.rows) return;
  const uint kv_head = head / (a.num_heads / a.num_kv_heads);
  const float4 qv = float4(((const device bfloat4*)(q_in + (ulong(row) * a.num_heads + head) * D))[lane]) * a.scale;
  const uint slot = slots[row], total_seq = seq_lens[row];
  const uint4 ti = tree_info[row];
  const uint log_seq = (ti.z != 0u) ? ti.x : total_seq;
  const uint sw_start = (a.sliding_window != 0u && log_seq > a.sliding_window) ? (log_seq - a.sliding_window) : 0u;
  const ulong slot_base = ulong(slot) * a.kv_slot_stride, kv_stride = ulong(a.num_kv_heads) * D, kh_off = ulong(kv_head) * D;
  float m_val = -INFINITY, l_val = 0.0f;
  float4 av = float4(0.0f);
  auto step_pos = [&](uint pos) {
    const ulong kv_i = (slot_base + pos) * kv_stride + kh_off;
    const float s = simd_sum(ergo_m4_fma4(qv, float4(((const device bfloat4*)(k_cache + kv_i))[lane]), 0.0f));
    const float nm = max(m_val, s), al = (m_val == -INFINITY) ? 0.0f : exp(m_val - nm), pr = exp(s - nm);
    l_val = fma(l_val, al, pr); m_val = nm;
    av = fma(av, float4(al), float4(pr) * float4(((const device bfloat4*)(v_cache + kv_i))[lane]));
  };
  const uint p_end = (ti.z != 0u) ? ti.y : total_seq;
  uint t = uint(sg);
  if (t < sw_start) t += ((sw_start - t + 3u) & ~3u);
  uint pos = (a.ring_size != 0u && t < p_end) ? (t % a.ring_size) : t;
  for (; t < p_end; t += 4u) {
    step_pos(pos);
    pos += 4u;
    if (a.ring_size != 0u && pos >= a.ring_size) pos -= a.ring_size;
  }
  for (uint m = ti.z, lp = ti.y; m != 0u; m &= m - 1u, ++lp)
    if (lp >= sw_start && (lp & 3u) == uint(sg)) {
      const uint phys_t = ti.y + ctz(m);
      step_pos((a.ring_size != 0u) ? (phys_t % a.ring_size) : phys_t);
    }
  threadgroup float tg_m[4], tg_l[4];
  threadgroup float4 tg_a[4][32];
  if (lane == 0u) { tg_m[sg] = m_val; tg_l[sg] = l_val; }
  tg_a[sg][lane] = av;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  const float gm = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
  float gl = 0.0f; float4 ov = float4(0.0f);
  for (uint s = 0u; s < 4u; ++s) {
    const float w = (tg_l[s] > 0.0f) ? exp(tg_m[s] - gm) : 0.0f;
    gl += tg_l[s] * w; ov = fma(tg_a[s][lane], float4(w), ov);
  }
  const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  ergo_attn_wo_rot_store(ov, inv_l, wo_su, head * D, su_signs, lane, rot_out + (ulong(row) * a.num_heads + head) * D);
}

// Fused FlashDecoding split-K reduce + EXL3 wo rotate_in (eliminates attn_out_bf16 round-trip on global layers).
[[kernel, max_total_threads_per_threadgroup(32)]]
void ergo_flash_attn_reduce_wo_rot(const device float* partials [[buffer(0)]], device half* rot_out [[buffer(1)]],
                                   constant ErgoPrefillAttnArgs& a [[buffer(2)]], const device ushort* wo_su [[buffer(3)]],
                                   constant uint& su_signs [[buffer(4)]], uint2 gid [[threadgroup_position_in_grid]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u, SPLITS = 64u, STRIDE = 132u;
  const uint head = gid.x, row = gid.y;
  if (head >= a.num_heads || row >= a.rows) return;
  const device float* base = partials + ulong(row * a.num_heads + head) * SPLITS * STRIDE;
  float gm = -INFINITY;
  for (uint sp = 0u; sp < SPLITS; ++sp) gm = max(gm, base[sp * STRIDE]);
  float gl = 0.0f; float4 ov = float4(0.0f);
  for (uint sp = 0u; sp < SPLITS; ++sp) {
    const device float* p = base + sp * STRIDE;
    const float ls = p[1];
    if (ls > 0.0f) { const float w = exp(p[0] - gm); gl += ls * w; ov = fma(((const device float4*)(p + 4u))[lane], float4(w), ov); }
  }
  const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  ergo_attn_wo_rot_store(ov, inv_l, wo_su, head * D, su_signs, lane, rot_out + (ulong(row) * a.num_heads + head) * D);
}
