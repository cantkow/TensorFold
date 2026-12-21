// NemoChonk Metal 4 NAX 4.0 bpw EXL3 (mcg) dense projection kernels (pair-repacked [N/32, K/16, 256B]):
// 1..16 decode/verify rows (1-split & split-K4 with 1-step software prefetch), fused rot_out+clamped_relu2+rot_in,
// and 8-SG double-buffered M=128xN=128 (2x4 SG) cooperative-X + cooperative-W fused NAX prefill (zero deq_w DRAM).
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
  uint tn, tm, y_stride, pad1;
  float clamp_scale;
  uint pad2;
};

inline half nc_exl3_mcg(uint state) {
  const uint x = ((state * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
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

// 4-SG (128 thr) Rotate BF16 input [rows, k] with FP16 suh into FP16 rotated [rows, k].
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_exl3_rot_in(
    const device ushort* x [[buffer(0)]],
    const device half* suh [[buffer(1)]],
    device half* rotated [[buffer(2)]],
    constant NcExl3RotInArgs& a [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = (tg.x * 4u + sg) * 128u;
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

// 4-SG (128 thr) Output FWHT128 + svh scaling -> BF16 with arbitrary y_stride (supports 1-split or 4-split).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_exl3_rot_out(
    const device float* sums [[buffer(0)]],
    const device half* svh [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant NcExl3RotOutArgs& a [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = (tg.x * 4u + sg) * 128u;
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

// 4-SG (128 thr) Fused W1 rot_out -> nc_clamped_relu2 -> W2 rot_in for Dense FFN & Shared Experts.
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_exl3_rot_out_relu2_rot_in(
    const device float* sums [[buffer(0)]],
    const device half* svh_w1 [[buffer(1)]],
    const device half* suh_w2 [[buffer(2)]],
    device half* act_rot [[buffer(3)]],
    constant NcExl3Relu2RotArgs& a [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = (tg.x * 4u + sg) * 128u;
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

struct NcExl3Raw2 {
  uint a0, b0;
  uint2 a12, b12;
};

struct NcExl3Raw1 {
  uint a0;
  uint2 a12;
};

inline void nc_exl3_pref2(const device uint* t0, uint s0, uint s1, thread NcExl3Raw2& r) {
  const device uint* t1 = t0 + 32u;
  r.a0 = t0[s0];
  r.a12 = *(const device uint2*)(t0 + s1);
  r.b0 = t1[s0];
  r.b12 = *(const device uint2*)(t1 + s1);
}

inline void nc_exl3_pref1(const device uint* t0, uint s0, uint s1, thread NcExl3Raw1& r) {
  r.a0 = t0[s0];
  r.a12 = *(const device uint2*)(t0 + s1);
}

template <typename R>
inline void nc_exl3_unpack2(NcExl3Raw2 r, uint sl, thread R& right) {
  const uint a0 = r.a0, a1 = r.a12.x, a2 = r.a12.y;
  const uint b0 = r.b0, b1 = r.b12.x, b2 = r.b12.y;
  const uint sh_d = 24u - sl, sh_dl = 8u + sl, sh_e = 12u - sl, sh_f = 8u - sl;
  const uint u0 = (a0 << sh_dl) | (a1 >> sh_d);
  const uint u1 = (a1 << sh_dl) | (a2 >> sh_d);
  const uint v0 = (b0 << sh_dl) | (b1 >> sh_d);
  const uint v1 = (b1 << sh_dl) | (b2 >> sh_d);
  right[0]  = nc_exl3_mcg(ushort(u0 >> 4u)); right[1]  = nc_exl3_mcg(ushort(u0));
  right[4]  = nc_exl3_mcg(ushort(a1 >> sh_e)); right[5]  = nc_exl3_mcg(ushort(a1 >> sh_f));
  right[2]  = nc_exl3_mcg(ushort(u1 >> 4u)); right[3]  = nc_exl3_mcg(ushort(u1));
  right[6]  = nc_exl3_mcg(ushort(a2 >> sh_e)); right[7]  = nc_exl3_mcg(ushort(a2 >> sh_f));
  right[8]  = nc_exl3_mcg(ushort(v0 >> 4u)); right[9]  = nc_exl3_mcg(ushort(v0));
  right[12] = nc_exl3_mcg(ushort(b1 >> sh_e)); right[13] = nc_exl3_mcg(ushort(b1 >> sh_f));
  right[10] = nc_exl3_mcg(ushort(v1 >> 4u)); right[11] = nc_exl3_mcg(ushort(v1));
  right[14] = nc_exl3_mcg(ushort(b2 >> sh_e)); right[15] = nc_exl3_mcg(ushort(b2 >> sh_f));
}

inline void nc_exl3_unpack1(NcExl3Raw1 r, uint sl, thread half (&w)[8]) {
  const uint a0 = r.a0, a1 = r.a12.x, a2 = r.a12.y;
  const uint sh_d = 24u - sl, sh_dl = 8u + sl, sh_e = 12u - sl, sh_f = 8u - sl;
  const uint u0 = (a0 << sh_dl) | (a1 >> sh_d);
  const uint u1 = (a1 << sh_dl) | (a2 >> sh_d);
  w[0] = nc_exl3_mcg(ushort(u0 >> 4u)); w[1] = nc_exl3_mcg(ushort(u0));
  w[4] = nc_exl3_mcg(ushort(a1 >> sh_e)); w[5] = nc_exl3_mcg(ushort(a1 >> sh_f));
  w[2] = nc_exl3_mcg(ushort(u1 >> 4u)); w[3] = nc_exl3_mcg(ushort(u1));
  w[6] = nc_exl3_mcg(ushort(a2 >> sh_e)); w[7] = nc_exl3_mcg(ushort(a2 >> sh_f));
}

// Decode / verify EXL3 dense matmul on pair-repacked [N/32, K/16, 256B] trellises with 1-step software prefetch.
template <uint MAX_M, bool SK4>
inline void nc_exl3_k4_small_impl(
    const device half* X,
    const device uchar* trellis,
    device float* sums,
    uint rows,
    uint n,
    uint K,
    ulong ns,
    uint tg_x,
    uint split_id,
    uint sg,
    uint lane,
    threadgroup float* part) {
  const uint w0 = 32u * tg_x;
  if (w0 >= n) return;
  const uint k_tiles = K >> 4;
  const uint n_parts = SK4 ? 32u : 8u;
  const uint my_p = SK4 ? (split_id * 8u + sg) : sg;
  const uint kt0 = (k_tiles * my_p) / n_parts;
  const uint kt1 = (k_tiles * (my_p + 1u)) / n_parts;
  const uint steps = kt1 - kt0;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint s0 = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
  const uint s1 = (s0 + 1u) & 31u;
  const uint sl = lane & 8u;
  const device uchar* r0 = trellis + ulong(tg_x) * ns + ulong(kt0) * 256ul;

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

  NcExl3Raw2 cur_raw;
  if (steps > 0u) {
    nc_exl3_pref2(reinterpret_cast<const device uint*>(r0), s0, s1, cur_raw);
    r0 += 256u;
  }
  for (uint step = 0u; step < steps; ++step) {
    NcExl3Raw2 nxt_raw;
    if (step + 1u < steps) {
      nc_exl3_pref2(reinterpret_cast<const device uint*>(r0), s0, s1, nxt_raw);
      r0 += 256u;
    }
    const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
    if constexpr (HAS_HI) {
      const half4 lx1 = live1 ? *(const device half4*)(x0 + k8) : half4(half(0.0));
      left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
    }
    x0 += 16u;
    nc_exl3_unpack2(cur_raw, sl, right);
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    op.run(left, right, acc);
    cur_raw = nxt_raw;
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
    nc_exl3_k4_small_impl<MAX_M, false>(X, trellis, sums, a.rows, a.n, a.k, a.ns,         \
                                        tg.x, 0u, sg, lane, part);                        \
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
    nc_exl3_k4_small_impl<MAX_M, true>(X, trellis, sums, a.rows, a.n, a.k, a.ns,          \
                                       tg.x, tg.z, sg, lane, part);                       \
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

// 4-SG (128 thr = 1x4 SG) double-buffered M=64xN=128 fused EXL3 NAX prefill (5KB TG, zero wt, zero sums DRAM!)
// with 2D L2/SLC-blocked dispatch (a.swz = mb_log, a.pad1 = nb_log: 16x8 = 1024 rows x 1024 cols -> 11.5MB X + 2.9MB W!).
// Reuses Xs (5KB) in epilogue as float stage[8][128] (4KB) for bit-exact fused FWHT128 + svh (or relu2 + w2_rot_in).
template <bool RELU2_ROT>
inline void nc_exl3_k4_p64x128_impl(
    const device half* X,
    const device uchar* trellis,
    const device half* svh,
    const device half* suh_w2,
    device bfloat* y_bf16,
    device half* act_rot,
    constant NcExl3Fp16GemmArgs& a,
    uint2 tg,
    uint sg,
    uint lane,
    uint tid,
    threadgroup half* Xs) {
  constexpr uint XLD = 20u;
  const uint mb_log = a.swz;
  const uint nb_log = a.pad1;
  const uint blk_log = mb_log + nb_log;
  const uint b_n = tg.x >> blk_log;
  const uint in_b = tg.x & ((1u << blk_log) - 1u);
  const uint ty = (tg.y << mb_log) + (in_b >> nb_log);
  const uint tx = (b_n << nb_log) + (in_b & ((1u << nb_log) - 1u));
  if (tx >= a.tn || ty >= a.tm) return;

  const uint g0 = ty * 64u;
  const uint base128 = tx * 128u;
  if (base128 >= a.n) return;
  const uint pair_n = tx * 4u + sg;
  const uint w0 = pair_n * 32u;
  const bool active_n = (w0 < a.n);

  const uint K = a.k;
  const uint nblk = K >> 4;
  const ulong n_stride = ulong(nblk) * 256ul;

  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint s0 = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
  const uint s1 = (s0 + 1u) & 31u;
  const uint sl = lane & 8u;

  const uint load_r = tid >> 1;
  const uint load_c = (tid & 1u) << 3;
  const bool load_ok = (g0 + load_r) < a.rows;
  const device half* x_src = X + ulong(load_ok ? (g0 + load_r) : 0u) * K + load_c;

  const device uchar* r0 = active_n ? (trellis + ulong(pair_n) * n_stride) : trellis;

  const uint rem_rows = (g0 < a.rows) ? (a.rows - g0) : 0u;
  const bool has_m1 = rem_rows > 16u;
  const bool has_m2 = rem_rows > 32u;
  const bool has_m3 = rem_rows > 48u;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                             metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                             metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc2 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                             metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc3 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                             metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; acc2[e] = 0.0f; acc3[e] = 0.0f; }
  const half4 z = half4(half(0.0));

  auto load_x = [&](threadgroup half* Xb, uint step) {
    const uint k0 = step << 4;
    *(threadgroup half4*)(Xb + load_r * XLD + load_c) = load_ok ? *(const device half4*)(x_src + k0) : z;
    *(threadgroup half4*)(Xb + load_r * XLD + load_c + 4u) = load_ok ? *(const device half4*)(x_src + k0 + 4u) : z;
  };
  auto run_m = [&](threadgroup const half* Xb, uint mb, decltype(acc0)& cc) {
    const half4 lx0 = *(const threadgroup half4*)(Xb + (mb + hy) * XLD + hx);
    const half4 lx1 = *(const threadgroup half4*)(Xb + (mb + hy + 8u) * XLD + hx);
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
    op.run(left, right, cc);
  };

  NcExl3Raw2 cur_raw;
  if (nblk > 0u) {
    load_x(Xs, 0u);
    if (active_n) {
      nc_exl3_pref2(reinterpret_cast<const device uint*>(r0), s0, s1, cur_raw);
      r0 += 256u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint step = 0u; step < nblk; ++step) {
    const uint cur = step & 1u, nxt = cur ^ 1u;
    const bool has_next = (step + 1u) < nblk;
    NcExl3Raw2 nxt_raw;
    if (has_next) {
      load_x(Xs + nxt * (64u * XLD), step + 1u);
      if (active_n) {
        nc_exl3_pref2(reinterpret_cast<const device uint*>(r0), s0, s1, nxt_raw);
        r0 += 256u;
      }
    }
    threadgroup const half* Xcur = Xs + cur * (64u * XLD);
    if (active_n) {
      nc_exl3_unpack2(cur_raw, sl, right);
      run_m(Xcur, 0u, acc0);
      if (has_m1) run_m(Xcur, 16u, acc1);
      if (has_m2) run_m(Xcur, 32u, acc2);
      if (has_m3) run_m(Xcur, 48u, acc3);
    }
    cur_raw = nxt_raw;
    if (has_next) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Fused FWHT128 epilogue reusing Xs (5120B >= 4096B = 8 rows x 128 floats).
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* stage = reinterpret_cast<threadgroup float*>(Xs);
  auto epilogue_8 = [&](uint r_base, const decltype(acc0)& cc, short lo_base, short hi_base) {
    if (active_n) {
      threadgroup float* sp = stage + hy * 128u + sg * 32u + hx;
      *(threadgroup float4*)sp = float4(cc[lo_base], cc[lo_base + 1], cc[lo_base + 2], cc[lo_base + 3]);
      *(threadgroup float4*)(sp + 16u) = float4(cc[hi_base], cc[hi_base + 1], cc[hi_base + 2], cc[hi_base + 3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint rr = 0u; rr < 2u; ++rr) {
      const uint r_loc = sg * 2u + rr;
      const uint row = g0 + r_base + r_loc;
      if (row < a.rows) {
        float v[4];
        threadgroup const float* rp = stage + r_loc * 128u + lane;
        v[0] = rp[0]; v[1] = rp[32]; v[2] = rp[64]; v[3] = rp[96];
        nc_exl3_fwht128(v, lane);
        if constexpr (!RELU2_ROT) {
          device bfloat* yp = y_bf16 + ulong(row) * a.y_stride + base128 + lane;
          for (uint j = 0u; j < 4u; ++j) {
            const uint col = base128 + lane + 32u * j;
            yp[32u * j] = bfloat((v[j] * 0.08838834764831845f) * float(svh[col]));
          }
        } else {
          for (uint j = 0u; j < 4u; ++j) {
            const uint col = base128 + lane + 32u * j;
            const float xv = float(bfloat((v[j] * 0.08838834764831845f) * float(svh[col])));
            const float act = float(bfloat(nc_clamped_relu2(xv, a.clamp_scale)));
            v[j] = act * float(suh_w2[col]);
          }
          nc_exl3_fwht128(v, lane);
          device half* ap = act_rot + ulong(row) * a.n + base128 + lane;
          for (uint j = 0u; j < 4u; ++j) {
            ap[32u * j] = half(v[j] * 0.08838834764831845f);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  };

  epilogue_8(0u, acc0, 0, 8);
  if (rem_rows > 8u) epilogue_8(8u, acc0, 4, 12);
  if (has_m1) {
    epilogue_8(16u, acc1, 0, 8);
    if (rem_rows > 24u) epilogue_8(24u, acc1, 4, 12);
  }
  if (has_m2) {
    epilogue_8(32u, acc2, 0, 8);
    if (rem_rows > 40u) epilogue_8(40u, acc2, 4, 12);
  }
  if (has_m3) {
    epilogue_8(48u, acc3, 0, 8);
    if (rem_rows > 56u) epilogue_8(56u, acc3, 4, 12);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_exl3_k4_p64x128_out(
    const device half* X [[buffer(0)]],
    const device uchar* trellis [[buffer(1)]],
    const device half* svh [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant NcExl3Fp16GemmArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half Xs[2u * 64u * 20u];
  nc_exl3_k4_p64x128_impl<false>(X, trellis, svh, nullptr, y, nullptr, a, tg, sg, lane, tid, Xs);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_exl3_k4_p64x128_relu2_rot(
    const device half* X [[buffer(0)]],
    const device uchar* trellis [[buffer(1)]],
    const device half* svh_w1 [[buffer(2)]],
    const device half* suh_w2 [[buffer(3)]],
    device half* act_rot [[buffer(4)]],
    constant NcExl3Fp16GemmArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half Xs[2u * 64u * 20u];
  nc_exl3_k4_p64x128_impl<true>(X, trellis, svh_w1, suh_w2, nullptr, act_rot, a, tg, sg, lane, tid, Xs);
}

#endif
