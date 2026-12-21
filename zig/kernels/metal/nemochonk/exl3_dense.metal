// NemoChonk Metal 4 NAX 4.0 bpw EXL3 (mcg) dense projection kernels:
// 1..16 decode/verify rows (1-split & split-K4), fused rot_out+clamped_relu2+rot_in,
// and dequant+FP16 64x128x256 swizzled NAX GEMM prefill.
#pragma METAL fp contract(off)
#include "nc_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include "../nax.h"
#endif

using namespace metal;

struct NcExl3RotInArgs {
  uint rows, k, x_stride, pad;
};

struct NcExl3RotOutArgs {
  uint rows, n, y_stride, splits;
};

struct NcExl3Relu2RotArgs {
  uint rows, n, splits, pad;
  float clamp_scale;
};

struct NcExl3DenseArgs {
  uint rows, n, k, pad;
  ulong ks, ns;
};

struct NcExl3Fp16GemmArgs {
  uint rows, n, k, swz;
  uint tn, tm, pad0, pad1;
};

inline half nc_exl3_mcg(uint state) {
  uint x = state * 0xCBAC1FEDu;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const half2 p = as_type<half2>(x);
  return p.x + p.y;
}

// 128-point normalized Sylvester FWHT butterfly (bit-exact with core/exl3_projection.metal).
inline void nc_exl3_fwht128(thread float (&v)[4], uint lane) {
  for (uint d = 1u; d < 32u; d <<= 1u) {
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? (peer - v[j]) : (v[j] + peer);
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b;
  v[1] = a - b;
  v[2] = c + d;
  v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g;
  v[1] = f + h;
  v[2] = e - g;
  v[3] = f - h;
}

// Rotate BF16 input [rows, k] with FP16 suh into FP16 rotated [rows, k].
[[kernel, max_total_threads_per_threadgroup(32)]] void nc_exl3_rot_in(
    const device ushort* x [[buffer(0)]],
    const device half* suh [[buffer(1)]],
    device half* rotated [[buffer(2)]],
    constant NcExl3RotInArgs& a [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = tg.x * 128u;
  if (row >= a.rows || base >= a.k) return;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint k = base + lane + 32u * j;
    v[j] = as_type<float>(uint(x[ulong(row) * a.x_stride + k]) << 16) * float(suh[k]);
  }
  nc_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    rotated[ulong(row) * a.k + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
  }
}

// Output FWHT128 + svh scaling -> BF16 with arbitrary y_stride (supports 1-split or 4-split).
[[kernel, max_total_threads_per_threadgroup(32)]] void nc_exl3_rot_out(
    const device float* sums [[buffer(0)]],
    const device half* svh [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant NcExl3RotOutArgs& a [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = tg.x * 128u;
  if (row >= a.rows || base >= a.n) return;
  const ulong stride = ulong(a.rows) * a.n;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const ulong off = ulong(row) * a.n + base + lane + 32u * j;
    float s = sums[off];
    if (a.splits == 4u) {
      s = s + sums[off + stride] + sums[off + 2u * stride] + sums[off + 3u * stride];
    }
    v[j] = s;
  }
  nc_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    y[ulong(row) * a.y_stride + col] = bfloat((v[j] * 0.08838834764831845f) * float(svh[col]));
  }
}

// Fused W1 rot_out -> nc_clamped_relu2 -> W2 rot_in for Dense FFN & Shared Experts.
[[kernel, max_total_threads_per_threadgroup(32)]] void nc_exl3_rot_out_relu2_rot_in(
    const device float* sums [[buffer(0)]],
    const device half* svh_w1 [[buffer(1)]],
    const device half* suh_w2 [[buffer(2)]],
    device half* act_rot [[buffer(3)]],
    constant NcExl3Relu2RotArgs& a [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = tg.x * 128u;
  if (row >= a.rows || base >= a.n) return;
  const ulong stride = ulong(a.rows) * a.n;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const ulong off = ulong(row) * a.n + base + lane + 32u * j;
    float s = sums[off];
    if (a.splits == 4u) {
      s = s + sums[off + stride] + sums[off + 2u * stride] + sums[off + 3u * stride];
    }
    v[j] = s;
  }
  nc_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    const float x = float(bfloat((v[j] * 0.08838834764831845f) * float(svh_w1[col])));
    const float act = float(bfloat(nc_clamped_relu2(x, a.clamp_scale)));
    v[j] = act * float(suh_w2[col]);
  }
  nc_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    act_rot[ulong(row) * a.n + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

struct NcExl3Dec4 {
  uint s, s1, s2, sl;

  inline void init(uint hy, uint lane) {
    s = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
    s1 = (s + 1u) & 31u;
    s2 = (s + 2u) & 31u;
    sl = lane & 8u;
  }

  inline void decode(const device uint* t0, const device uint* t1, thread half (&w)[16]) const {
    const uint a0 = t0[s], a1 = t0[s1], a2 = t0[s2];
    const uint c0 = t1[s], c1 = t1[s1], c2 = t1[s2];
    const uint hi0 = sl ? ((a0 << 16u) | (a1 >> 16u)) : ((a0 << 8u) | (a1 >> 24u));
    const uint lo0 = sl ? a1 : ((a0 << 24u) | (a1 >> 8u));
    const uint hi1 = sl ? ((a1 << 16u) | (a2 >> 16u)) : ((a1 << 8u) | (a2 >> 24u));
    const uint lo1 = sl ? a2 : ((a1 << 24u) | (a2 >> 8u));
    const uint qh0 = sl ? ((c0 << 16u) | (c1 >> 16u)) : ((c0 << 8u) | (c1 >> 24u));
    const uint ql0 = sl ? c1 : ((c0 << 24u) | (c1 >> 8u));
    const uint qh1 = sl ? ((c1 << 16u) | (c2 >> 16u)) : ((c1 << 8u) | (c2 >> 24u));
    const uint ql1 = sl ? c2 : ((c1 << 24u) | (c2 >> 8u));
    w[0]  = nc_exl3_mcg(uint(ushort(hi0 >> 4u)));
    w[8]  = nc_exl3_mcg(uint(ushort(qh0 >> 4u)));
    w[1]  = nc_exl3_mcg(uint(ushort(hi0)));
    w[9]  = nc_exl3_mcg(uint(ushort(qh0)));
    w[2]  = nc_exl3_mcg(uint(ushort(hi1 >> 4u)));
    w[10] = nc_exl3_mcg(uint(ushort(qh1 >> 4u)));
    w[3]  = nc_exl3_mcg(uint(ushort(hi1)));
    w[11] = nc_exl3_mcg(uint(ushort(qh1)));
    w[4]  = nc_exl3_mcg(uint(ushort(lo0 >> 4u)));
    w[12] = nc_exl3_mcg(uint(ushort(ql0 >> 4u)));
    w[5]  = nc_exl3_mcg(uint(ushort(lo0)));
    w[13] = nc_exl3_mcg(uint(ushort(ql0)));
    w[6]  = nc_exl3_mcg(uint(ushort(lo1 >> 4u)));
    w[14] = nc_exl3_mcg(uint(ushort(ql1 >> 4u)));
    w[7]  = nc_exl3_mcg(uint(ushort(lo1)));
    w[15] = nc_exl3_mcg(uint(ushort(ql1)));
  }
};

template <uint MAX_M, bool SK4>
inline void nc_exl3_k4_small_impl(
    const device half* X,
    const device uchar* trellis,
    device float* sums,
    uint rows,
    uint n,
    uint K,
    ulong ks,
    ulong ns,
    uint w0,
    uint split_id,
    uint sg,
    uint lane,
    threadgroup float* part) {
  if (w0 >= n) return;
  const uint k_tiles = K >> 4;
  const uint n_parts = SK4 ? 32u : 8u;
  const uint my_p = SK4 ? (split_id * 8u + sg) : sg;
  const uint kt0 = (k_tiles * my_p) / n_parts;
  const uint kt1 = (k_tiles * (my_p + 1u)) / n_parts;
  const uint steps = kt1 - kt0;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const device uchar* r0 = trellis + ulong(kt0) * ks + ulong(w0 / 16u) * ns;
  NcExl3Dec4 dec;
  dec.init(hy, lane);

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

  constexpr bool HAS_HI = (MAX_M > 8u);
  const bool live0 = hy < rows;
  const bool live1 = HAS_HI && ((hy + 8u) < rows);
  const ulong k8 = ulong(8u) * K;
  const device half* x0 = X + ulong(hy) * K + hx + 16u * kt0;
  if constexpr (!HAS_HI) {
    left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0);
  }

  for (uint step = 0u; step < steps; ++step) {
    const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
    if constexpr (HAS_HI) {
      const half4 lx1 = live1 ? *(const device half4*)(x0 + k8) : half4(half(0.0));
      left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
    }
    x0 += 16u;
    const device uint* t0 = reinterpret_cast<const device uint*>(r0);
    const device uint* t1 = reinterpret_cast<const device uint*>(r0 + ns);
    r0 += ks;
    half w[16];
    dec.decode(t0, t1, w);
    TF_UNROLL
    for (short e = 0; e < 16; ++e) right[e] = w[e];
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    op.run(left, right, acc);
  }

  constexpr uint PM = HAS_HI ? 8u : MAX_M;
  if (live0) {
    const uint base = (sg * PM + hy) * 32u + hx;
    TF_UNROLL
    for (short e = 0; e < 4; ++e) {
      part[base + uint(e)] = acc[e];
      part[base + 16u + uint(e)] = acc[8 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < rows) {
    float v = part[sg * 32u + lane];
    TF_UNROLL
    for (uint o = 1u; o < 8u; ++o) v += part[(o * PM + sg) * 32u + lane];
    const ulong dst_row = SK4 ? (ulong(split_id) * rows + sg) : ulong(sg);
    sums[dst_row * n + w0 + lane] = v;
  }
  if constexpr (HAS_HI) {
    if (rows > 8u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (live1) {
        const uint base1 = (sg * 8u + hy) * 32u + hx;
        TF_UNROLL
        for (short e = 0; e < 4; ++e) {
          part[base1 + uint(e)] = acc[4 + e];
          part[base1 + 16u + uint(e)] = acc[12 + e];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg + 8u < rows) {
        float v = part[sg * 32u + lane];
        TF_UNROLL
        for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
        const ulong dst_row = SK4 ? (ulong(split_id) * rows + sg + 8u) : ulong(sg + 8u);
        sums[dst_row * n + w0 + lane] = v;
      }
    }
  }
}

#define NC_EXL3_K4_KERNEL(NAME, MAX_M, NP)                                                \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                           \
      const device half* X [[buffer(0)]],                                                 \
      const device uchar* trellis [[buffer(1)]],                                          \
      device float* sums [[buffer(2)]],                                                   \
      constant NcExl3DenseArgs& a [[buffer(3)]],                                          \
      uint2 tg [[threadgroup_position_in_grid]],                                          \
      uint sg [[simdgroup_index_in_threadgroup]],                                         \
      uint lane [[thread_index_in_simdgroup]]) {                                          \
    threadgroup float part[NP];                                                           \
    nc_exl3_k4_small_impl<MAX_M, false>(X, trellis, sums, a.rows, a.n, a.k, a.ks, a.ns,   \
                                        32u * tg.x, 0u, sg, lane, part);                  \
  }

#define NC_EXL3_K4_SK4_KERNEL(NAME, MAX_M, NP)                                            \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                           \
      const device half* X [[buffer(0)]],                                                 \
      const device uchar* trellis [[buffer(1)]],                                          \
      device float* sums [[buffer(2)]],                                                   \
      constant NcExl3DenseArgs& a [[buffer(3)]],                                          \
      uint3 tg [[threadgroup_position_in_grid]],                                          \
      uint sg [[simdgroup_index_in_threadgroup]],                                         \
      uint lane [[thread_index_in_simdgroup]]) {                                          \
    threadgroup float part[NP];                                                           \
    nc_exl3_k4_small_impl<MAX_M, true>(X, trellis, sums, a.rows, a.n, a.k, a.ks, a.ns,    \
                                       32u * tg.x, tg.z, sg, lane, part);                 \
  }

NC_EXL3_K4_KERNEL(nc_exl3_k4_m1, 1u, 256)
NC_EXL3_K4_KERNEL(nc_exl3_k4_m2, 2u, 512)
NC_EXL3_K4_KERNEL(nc_exl3_k4_m4, 4u, 1024)
NC_EXL3_K4_KERNEL(nc_exl3_k4_m8, 8u, 2048)
NC_EXL3_K4_KERNEL(nc_exl3_k4_m16, 16u, 2048)

NC_EXL3_K4_SK4_KERNEL(nc_exl3_k4_sk4_m1, 1u, 256)
NC_EXL3_K4_SK4_KERNEL(nc_exl3_k4_sk4_m2, 2u, 512)
NC_EXL3_K4_SK4_KERNEL(nc_exl3_k4_sk4_m4, 4u, 1024)
NC_EXL3_K4_SK4_KERNEL(nc_exl3_k4_sk4_m8, 8u, 2048)
NC_EXL3_K4_SK4_KERNEL(nc_exl3_k4_sk4_m16, 16u, 2048)

// Dequantize 4.0 bpw mcg trellis [K/16, N/16, 128B] -> FP16 W [N, K] for NAX GEMM prefill.
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_exl3_k4_deq_f16(
    const device uchar* trellis [[buffer(0)]],
    device half* W [[buffer(1)]],
    constant NcExl3DenseArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint w0 = 32u * tg.x;
  const uint kt = 4u * tg.y + sg;
  if (w0 >= a.n || kt * 16u >= a.k) return;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const device uchar* r0 = trellis + ulong(kt) * a.ks + ulong(w0 / 16u) * a.ns;
  const device uchar* r1 = r0 + a.ns;
  NcExl3Dec4 dec;
  dec.init(hy, lane);
  half w[16];
  dec.decode(reinterpret_cast<const device uint*>(r0), reinterpret_cast<const device uint*>(r1), w);
  const uint k0 = kt * 16u + hx;
  *reinterpret_cast<device half4*>(W + ulong(w0 + hy) * a.k + k0) = half4(w[0], w[1], w[2], w[3]);
  *reinterpret_cast<device half4*>(W + ulong(w0 + 8u + hy) * a.k + k0) = half4(w[4], w[5], w[6], w[7]);
  *reinterpret_cast<device half4*>(W + ulong(w0 + 16u + hy) * a.k + k0) = half4(w[8], w[9], w[10], w[11]);
  *reinterpret_cast<device half4*>(W + ulong(w0 + 24u + hy) * a.k + k0) = half4(w[12], w[13], w[14], w[15]);
}

// Pure FP16xFP16->FP32 64x128x128 swizzled NAX GEMM (handles any K % 128 == 0!).
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_exl3_fp16_gemm_f32(
    const device half* X [[buffer(0)]],
    const device half* W [[buffer(1)]],
    device float* sums [[buffer(2)]],
    constant NcExl3Fp16GemmArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint ty = (tg.y << a.swz) + (tg.x & ((1u << a.swz) - 1u));
  const uint tx = tg.x >> a.swz;
  if (tx >= a.tn || ty >= a.tm) return;

  const uint row0 = ty * 64u + (sg >> 2u) * 32u;
  const uint col0 = tx * 128u + (sg & 3u) * 32u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const bool full_m = (row0 + 32u <= a.rows);
  const bool live_sg = (row0 < a.rows);

  tfp::frag<float> acc[2][2];
  TF_UNROLL
  for (short i = 0; i < 2; ++i) {
    TF_UNROLL
    for (short j = 0; j < 2; ++j) acc[i][j] = tfp::frag<float>(0.0f);
  }

  const uint rem = (row0 + hy < a.rows) ? (a.rows - (row0 + hy)) : 0u;
  const ulong s8 = ulong(8u) * a.k;
  const device half* xb = live_sg ? (X + ulong(row0 + hy) * a.k + hx) : X;
  const device half* wb = W + ulong(col0 + hy) * a.k + hx;

#pragma clang loop unroll(disable)
  for (uint kb = 0u; kb < a.k; kb += 128u) {
    threadgroup_barrier(mem_flags::mem_none);
    if (full_m) {
#pragma clang loop unroll(disable)
      for (uint kk = 0u; kk < 128u; kk += 32u) {
        tfp::frag<half> fa[2][2], fb[2][2];
        TF_UNROLL
        for (short k = 0; k < 2; ++k) {
          const uint ko = kb + kk + uint(k) * 16u;
          const device half* xp = xb + ko;
          fa[0][k] = tfp::frag<half>(*reinterpret_cast<const device half4*>(xp),
                                     *reinterpret_cast<const device half4*>(xp + s8));
          fa[1][k] = tfp::frag<half>(*reinterpret_cast<const device half4*>(xp + 2u * s8),
                                     *reinterpret_cast<const device half4*>(xp + 3u * s8));
          const device half* wp = wb + ko;
          fb[k][0] = tfp::frag<half>(*reinterpret_cast<const device half4*>(wp),
                                     *reinterpret_cast<const device half4*>(wp + s8));
          fb[k][1] = tfp::frag<half>(*reinterpret_cast<const device half4*>(wp + 2u * s8),
                                     *reinterpret_cast<const device half4*>(wp + 3u * s8));
        }
        TF_UNROLL
        for (short m = 0; m < 2; ++m) {
          TF_UNROLL
          for (short k = 0; k < 2; ++k) {
            tfp::mma_16x32<false, true>(acc[m][0], acc[m][1], fa[m][k], fb[k][0], fb[k][1]);
          }
        }
      }
    } else if (live_sg) {
#pragma clang loop unroll(disable)
      for (uint kk = 0u; kk < 128u; kk += 32u) {
        tfp::frag<half> fa[2][2], fb[2][2];
        TF_UNROLL
        for (short k = 0; k < 2; ++k) {
          const uint ko = kb + kk + uint(k) * 16u;
          const device half* xp = xb + ko;
          fa[0][k] = tfp::frag<half>(
              (rem > 0u) ? *reinterpret_cast<const device half4*>(xp) : half4(half(0.0)),
              (rem > 8u) ? *reinterpret_cast<const device half4*>(xp + s8) : half4(half(0.0)));
          fa[1][k] = tfp::frag<half>(
              (rem > 16u) ? *reinterpret_cast<const device half4*>(xp + 2u * s8) : half4(half(0.0)),
              (rem > 24u) ? *reinterpret_cast<const device half4*>(xp + 3u * s8) : half4(half(0.0)));
          const device half* wp = wb + ko;
          fb[k][0] = tfp::frag<half>(*reinterpret_cast<const device half4*>(wp),
                                     *reinterpret_cast<const device half4*>(wp + s8));
          fb[k][1] = tfp::frag<half>(*reinterpret_cast<const device half4*>(wp + 2u * s8),
                                     *reinterpret_cast<const device half4*>(wp + 3u * s8));
        }
        TF_UNROLL
        for (short m = 0; m < 2; ++m) {
          TF_UNROLL
          for (short k = 0; k < 2; ++k) {
            tfp::mma_16x32<false, true>(acc[m][0], acc[m][1], fa[m][k], fb[k][0], fb[k][1]);
          }
        }
      }
    }
  }

  if (!live_sg) return;
  if (full_m) {
    TF_UNROLL
    for (short i = 0; i < 2; ++i) {
      TF_UNROLL
      for (short j = 0; j < 2; ++j) {
        tfp::frag_put(acc[i][j], sums + ulong(row0) * a.n + col0, int(a.n), 16 * i, 16 * j, home);
      }
    }
  } else {
    const int rows_rem = int(a.rows - row0);
    TF_UNROLL
    for (short i = 0; i < 2; ++i) {
      TF_UNROLL
      for (short j = 0; j < 2; ++j) {
        tfp::frag_put_in(acc[i][j], sums + ulong(row0) * a.n + col0, int(a.n), 16 * i, 16 * j, home, rows_rem, 32);
      }
    }
  }
}

#endif
