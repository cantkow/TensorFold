// GLM-5.4 (glm_loop) Apple M5 Metal 4 Neural Accelerator (mpp::tensor_ops::matmul2d) prefill kernels.
#include "gl_common.h"

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

struct NaxLinearArgs { uint rows, K, N, x_stride, y_stride, scale_cols, pad0, pad1; };
struct NaxMoeJob {
  uint pair_offset, count, slab_gw_uw, slab_dw;
  ulong gate_w_off, gate_s_off, up_w_off, up_s_off, down_w_off, down_s_off;
};
struct NaxMoeArgs { uint num_jobs, hidden, inter, topk; };
struct NaxMlaArgs {
  uint rows, heads, nope, rope, v_dim, kv_lora, kv_width, kvb_scale_cols;
  uint max_ctx, swa_window, topk, is_dual, is_swa_store;
  float eps, scale;
  uint swa_cap;
};

inline device const uchar* gl_nax_slab(
    uint s, device const uchar* s0, device const uchar* s1, device const uchar* s2, device const uchar* s3,
    device const uchar* s4, device const uchar* s5, device const uchar* s6, device const uchar* s7) {
  switch (s) {
    case 0u: return s0; case 1u: return s1; case 2u: return s2; case 3u: return s3;
    case 4u: return s4; case 5u: return s5; case 6u: return s6; default: return s7;
  }
}

inline uint2 gl_nax_swizzle(uint2 tg, uint2 grid) {
  const uint sw = 8u, id = tg.y * grid.x + tg.x;
  const uint band = id / (grid.x * sw), rem = id % (grid.x * sw);
  const uint rb = min(sw, grid.y - band * sw);
  return uint2(rem / rb, band * sw + rem % rb);
}

inline void gl_nax_zero16(threadgroup bfloat* dst) {
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 16u; j += 4u)
    *reinterpret_cast<threadgroup bfloat4*>(dst + j) = bfloat4(0);
}

inline void gl_nax_stage_x64(threadgroup bfloat* dst, device const bfloat* X, uint r0, uint g, uint xs, uint R, uint tid) {
  const uint xr = tid >> 1, xc = (tid & 1u) << 4;
  threadgroup bfloat* out = dst + xr * 32u + xc;
  if (r0 + xr >= R) { gl_nax_zero16(out); return; }
  device const uchar* src = reinterpret_cast<device const uchar*>(X + ulong(r0 + xr) * xs + g * 32u + xc);
  *reinterpret_cast<threadgroup uint4*>(out) = gl_load_u32x4(src);
  *reinterpret_cast<threadgroup uint4*>(out + 8u) = gl_load_u32x4(src + 16u);
}

// 64x64x32 Metal 4 NAX MXFP8 linear -> BF16 (grid (ceil(N/64), ceil(rows/64)), tg 128).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_linear_mxfp8_bf16(
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device const uchar* S [[buffer(2)]],
    device bfloat* Y [[buffer(3)]], constant NaxLinearArgs& a [[buffer(4)]],
    uint2 tg_raw [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  alignas(16) threadgroup bfloat wt[2][64 * 32];
  const uint2 tg = gl_nax_swizzle(tg_raw, grid);
  const uint n0 = tg.x * 64u, r0 = tg.y * 64u, groups = a.K >> 5;
  const uint e0 = tid * 16u, wrow = e0 >> 5, wcol = e0 & 31u;
  const bool wlive = (n0 + wrow) < a.N;
  device const uchar* Wt = W + ulong(min(n0 + wrow, a.N - 1u)) * a.K + wcol;
  device const uchar* Sn = S + ulong(min(n0 + wrow, a.N - 1u)) * a.scale_cols;

  constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tb0(wt[0], dextents<int32_t, 2>(32, 64));
  auto tot = op.template get_destination_cooperative_tensor<
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>,
      metal::remove_addrspace_t<decltype(tb0)>, float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  if (r0 + 64u <= a.rows) {
    uint4 wnx = wlive ? gl_load_u32x4(Wt) : uint4(0u);
    uchar snx = wlive ? Sn[0] : 127u;
    if (wlive) gl_stage16_mxfp8(wt[0] + e0, wnx, snx); else gl_nax_zero16(wt[0] + e0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xt(const_cast<device bfloat*>(X + ulong(r0) * a.x_stride),
                                                                  dextents<int32_t, 2>(int(a.x_stride), 64));
    for (uint g = 0u; g < groups; ++g) {
      const bool more = (g + 1u) < groups;
      if (more && wlive) { wnx = gl_load_u32x4(Wt + (g + 1u) * 32u); snx = Sn[g + 1u]; }
      auto xg = xt.slice<32, 64>(int(g * 32u), 0);
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tb(wt[g & 1u], dextents<int32_t, 2>(32, 64));
      op.run(xg, tb, tot);
      if (more) {
        if (wlive) gl_stage16_mxfp8(wt[(g + 1u) & 1u] + e0, wnx, snx); else gl_nax_zero16(wt[(g + 1u) & 1u] + e0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  } else {
    for (uint g = 0u; g < groups; ++g) {
      if (wlive) gl_stage16_mxfp8(wt[0] + e0, gl_load_u32x4(Wt + g * 32u), Sn[g]); else gl_nax_zero16(wt[0] + e0);
      gl_nax_stage_x64(wt[1], X, r0, g, a.x_stride, a.rows, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> xs(wt[1], dextents<int32_t, 2>(32, 64));
      op.run(xs, tb0, tot);
      if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      const uint rr = r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr < a.rows && cc < a.N) Y[ulong(rr) * a.y_stride + cc] = bfloat(tot[i]);
    }
  }
}

// 64x64x32 Metal 4 NAX BF16 linear -> BF16 / FP32 (grid (ceil(N/64), ceil(rows/64)), tg 128).
template <typename OutT>
inline void gl_nax_linear_bf16_impl(
    device const bfloat* X, device const bfloat* W, device OutT* Y, constant NaxLinearArgs& a,
    uint2 tg_raw, uint2 grid, uint tid, threadgroup bfloat (*wt)[64 * 32]) {
  using namespace mpp::tensor_ops;
  const uint2 tg = gl_nax_swizzle(tg_raw, grid);
  const uint n0 = tg.x * 64u, r0 = tg.y * 64u, groups = a.K >> 5;
  const uint e0 = tid * 16u, wrow = e0 >> 5, wcol = e0 & 31u;
  const bool wlive = (n0 + wrow) < a.N;
  device const uchar* Wt = reinterpret_cast<device const uchar*>(W + ulong(min(n0 + wrow, a.N - 1u)) * a.K + wcol);

  constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tb0(wt[0], dextents<int32_t, 2>(32, 64));
  auto tot = op.template get_destination_cooperative_tensor<
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>,
      metal::remove_addrspace_t<decltype(tb0)>, float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  for (uint g = 0u; g < groups; ++g) {
    if (wlive) {
      device const uchar* src = Wt + ulong(g) * 64u;
      *reinterpret_cast<threadgroup uint4*>(wt[0] + e0) = gl_load_u32x4(src);
      *reinterpret_cast<threadgroup uint4*>(wt[0] + e0 + 8u) = gl_load_u32x4(src + 16u);
    } else gl_nax_zero16(wt[0] + e0);
    gl_nax_stage_x64(wt[1], X, r0, g, a.x_stride, a.rows, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> xs(wt[1], dextents<int32_t, 2>(32, 64));
    op.run(xs, tb0, tot);
    if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      const uint rr = r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr < a.rows && cc < a.N) Y[ulong(rr) * a.y_stride + cc] = OutT(tot[i]);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_linear_bf16_bf16(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], device bfloat* Y [[buffer(2)]],
    constant NaxLinearArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint2 grid [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat wt[2][64 * 32];
  gl_nax_linear_bf16_impl<bfloat>(X, W, Y, a, tg, grid, tid, wt);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_linear_bf16_f32(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], device float* Y [[buffer(2)]],
    constant NaxLinearArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint2 grid [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat wt[2][64 * 32];
  gl_nax_linear_bf16_impl<float>(X, W, Y, a, tg, grid, tid, wt);
}

// 16x64x32 Metal 4 NAX grouped MXFP8 MoE gate+up+SwiGLU (grid (ceil(inter/64), num_jobs), tg 128).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_moe_mxfp8_gu_silu(
    device const bfloat* x [[buffer(0)]], device const NaxMoeJob* jobs [[buffer(1)]],
    device const uint* pairs [[buffer(2)]], device bfloat* act [[buffer(3)]], constant NaxMoeArgs& a [[buffer(4)]],
    device const uchar* slab0 [[buffer(8)]], device const uchar* slab1 [[buffer(9)]],
    device const uchar* slab2 [[buffer(10)]], device const uchar* slab3 [[buffer(11)]],
    device const uchar* slab4 [[buffer(12)]], device const uchar* slab5 [[buffer(13)]],
    device const uchar* slab6 [[buffer(14)]], device const uchar* slab7 [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 64u, j = tg.y;
  if (n0 >= a.inter || j >= a.num_jobs) return;
  const NaxMoeJob job = jobs[j];
  if (job.count == 0u) return;
  const uint groups = a.hidden >> 5;
  const uint e0 = tid * 16u, wrow = e0 >> 5, wcol = e0 & 31u;
  const bool wlive = (n0 + wrow) < a.inter;
  const uint wn = min(n0 + wrow, a.inter - 1u);
  device const uchar* gw = gl_nax_slab(job.slab_gw_uw & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.gate_w_off + ulong(wn) * a.hidden + wcol;
  device const uchar* gs = gl_nax_slab((job.slab_gw_uw >> 8) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.gate_s_off + ulong(wn) * groups;
  device const uchar* uw = gl_nax_slab((job.slab_gw_uw >> 16) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.up_w_off + ulong(wn) * a.hidden + wcol;
  device const uchar* us = gl_nax_slab((job.slab_gw_uw >> 24) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.up_s_off + ulong(wn) * groups;

  alignas(16) threadgroup bfloat sm_x[32 * 32];
  alignas(16) threadgroup bfloat sm_g[64 * 32];
  alignas(16) threadgroup bfloat sm_u[64 * 32];
  threadgroup uint tg_r[32], tg_p[32];

  constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx(sm_x, dextents<int32_t, 2>(32, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tg_t(sm_g, dextents<int32_t, 2>(32, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tu_t(sm_u, dextents<int32_t, 2>(32, 64));

  for (uint m = 0u; m < job.count; m += 32u) {
    const uint nm = min(32u, job.count - m);
    if (tid < nm) {
      const uint pk = pairs[job.pair_offset + m + tid];
      tg_r[tid] = pk >> 16;
      tg_p[tid] = pk & 0xFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tg_t), float>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tu_t), float>();
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc_g.get_capacity(); ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }

    for (uint g = 0u; g < groups; ++g) {
      // Load 32x32 X: 128 threads * 8 bfloats = 1024 bfloats = 32*32 exact!
      const uint xr = tid >> 2, xc = (tid & 3u) << 3;
      if (xr < nm) {
        *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 32u + xc) =
            *reinterpret_cast<device const uint4*>(x + ulong(tg_r[xr]) * a.hidden + g * 32u + xc);
      } else {
        *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 32u + xc) = uint4(0u);
      }
      if (wlive) {
        gl_stage16_mxfp8(sm_g + e0, gl_load_u32x4(gw + g * 32u), gs[g]);
        gl_stage16_mxfp8(sm_u + e0, gl_load_u32x4(uw + g * 32u), us[g]);
      } else { gl_nax_zero16(sm_g + e0); gl_nax_zero16(sm_u + e0); }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(tx, tg_t, acc_g);
      op.run(tx, tu_t, acc_u);
      if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
      if (acc_g.is_valid_element(i)) {
        auto idx = acc_g.get_multidimensional_index(i);
        const uint r = uint(idx[1]), cc = n0 + uint(idx[0]);
        if (r < nm && cc < a.inter) {
          act[ulong(tg_p[r]) * a.inter + cc] = bfloat(gl_silu(float(bfloat(acc_g[i]))) * float(bfloat(acc_u[i])));
        }
      }
    }
    if (m + 32u < job.count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// 16x64x32 Metal 4 NAX grouped MXFP8 MoE down_proj (grid (ceil(hidden/64), num_jobs), tg 128).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_moe_mxfp8_down(
    device const bfloat* act [[buffer(0)]], device const NaxMoeJob* jobs [[buffer(1)]],
    device const uint* pairs [[buffer(2)]], device bfloat* routed [[buffer(3)]], constant NaxMoeArgs& a [[buffer(4)]],
    device const uchar* slab0 [[buffer(8)]], device const uchar* slab1 [[buffer(9)]],
    device const uchar* slab2 [[buffer(10)]], device const uchar* slab3 [[buffer(11)]],
    device const uchar* slab4 [[buffer(12)]], device const uchar* slab5 [[buffer(13)]],
    device const uchar* slab6 [[buffer(14)]], device const uchar* slab7 [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 64u, j = tg.y;
  if (n0 >= a.hidden || j >= a.num_jobs) return;
  const NaxMoeJob job = jobs[j];
  if (job.count == 0u) return;
  const uint groups = a.inter >> 5;
  const uint e0 = tid * 16u, wrow = e0 >> 5, wcol = e0 & 31u;
  const bool wlive = (n0 + wrow) < a.hidden;
  const uint wn = min(n0 + wrow, a.hidden - 1u);
  device const uchar* dw = gl_nax_slab(job.slab_dw & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.down_w_off + ulong(wn) * a.inter + wcol;
  device const uchar* ds = gl_nax_slab((job.slab_dw >> 8) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.down_s_off + ulong(wn) * groups;

  alignas(16) threadgroup bfloat sm_x[32 * 32];
  alignas(16) threadgroup bfloat sm_w[64 * 32];
  threadgroup uint tg_p[32];

  constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx(sm_x, dextents<int32_t, 2>(32, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw(sm_w, dextents<int32_t, 2>(32, 64));

  for (uint m = 0u; m < job.count; m += 32u) {
    const uint nm = min(32u, job.count - m);
    if (tid < nm) tg_p[tid] = pairs[job.pair_offset + m + tid] & 0xFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    for (uint g = 0u; g < groups; ++g) {
      const uint xr = tid >> 2, xc = (tid & 3u) << 3;
      if (xr < nm) {
        *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 32u + xc) =
            *reinterpret_cast<device const uint4*>(act + ulong(tg_p[xr]) * a.inter + g * 32u + xc);
      } else {
        *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 32u + xc) = uint4(0u);
      }
      if (wlive) gl_stage16_mxfp8(sm_w + e0, gl_load_u32x4(dw + g * 32u), ds[g]); else gl_nax_zero16(sm_w + e0);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(tx, tw, acc);
      if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        auto idx = acc.get_multidimensional_index(i);
        const uint r = uint(idx[1]), cc = n0 + uint(idx[0]);
        if (r < nm && cc < a.hidden) routed[ulong(tg_p[r]) * a.hidden + cc] = bfloat(acc[i]);
      }
    }
    if (m + 32u < job.count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// 64x64x32 Metal 4 NAX MLA V up-projection (MXFP8 kv_b_proj): grid (ceil(v_dim/64), heads, ceil(rows/64)),
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_mla_v_up_mxfp8(
    device const bfloat* o_lat [[buffer(0)]], device const uchar* kvb_w [[buffer(1)]],
    device const uchar* kvb_s [[buffer(2)]], device bfloat* o_v [[buffer(3)]], constant NaxMlaArgs& a [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 64u, h = tg.y, r0 = tg.z * 64u;
  if (n0 >= a.v_dim || h >= a.heads || r0 >= a.rows) return;
  const uint groups = a.kv_lora >> 5;
  const uint e0 = tid * 16u, wrow = e0 >> 5, wcol = e0 & 31u;
  const bool wlive = (n0 + wrow) < a.v_dim;
  const ulong row_idx = ulong(h * (a.nope + a.v_dim) + a.nope + min(n0 + wrow, a.v_dim - 1u));
  device const uchar* Wt = kvb_w + row_idx * a.kv_lora + wcol;
  device const uchar* Sn = kvb_s + row_idx * a.kvb_scale_cols;

  alignas(16) threadgroup bfloat sm_x[64 * 32];
  alignas(16) threadgroup bfloat sm_w[64 * 32];
  constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx(sm_x, dextents<int32_t, 2>(32, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw(sm_w, dextents<int32_t, 2>(32, 64));
  auto tot = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  const uint xr = tid >> 1, xc = (tid & 1u) << 4;
  for (uint g = 0u; g < groups; ++g) {
    if (r0 + xr < a.rows) {
      device const uchar* src = reinterpret_cast<device const uchar*>(o_lat + (ulong(r0 + xr) * a.heads + h) * a.kv_lora + g * 32u + xc);
      *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 32u + xc) = gl_load_u32x4(src);
      *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 32u + xc + 8u) = gl_load_u32x4(src + 16u);
    } else gl_nax_zero16(sm_x + xr * 32u + xc);
    if (wlive) gl_stage16_mxfp8(sm_w + e0, gl_load_u32x4(Wt + g * 32u), Sn[g]); else gl_nax_zero16(sm_w + e0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tx, tw, tot);
    if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      const uint rr = r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr < a.rows && cc < a.v_dim) o_v[(ulong(rr) * a.heads + h) * a.v_dim + cc] = bfloat(tot[i]);
    }
  }
}


struct NaxRowMeta { uint slot, seq_pos, pos_t, pos_h, pos_w, pad0, pad1, pad2; };

inline float2 gl_nax_mrope(float even, float odd, NaxRowMeta rm, device const float* inv_freq,
                           device const uint* axis_map, uint pair_idx) {
  const uint axis = axis_map[pair_idx];
  const uint pos = (axis == 0u) ? rm.pos_t : ((axis == 1u) ? rm.pos_h : rm.pos_w);
  const float a = float(pos) * inv_freq[pair_idx];
  const float c = precise::cos(a), s = precise::sin(a);
  return float2(fma(even, c, -(odd * s)), fma(odd, c, even * s));
}

// 64x64x32 Metal 4 NAX MLA Q absorb (MXFP8 kv_b_proj [nope, kv_lora]) + MRoPE: grid (ceil(kv_lora/64), head
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_mla_q_absorb_mxfp8(
    device const bfloat* q_b_out [[buffer(0)]], device const uchar* kvb_w [[buffer(1)]],
    device const uchar* kvb_s [[buffer(2)]], device const float* inv_freq [[buffer(3)]],
    device const uint* axis_map [[buffer(4)]], device const NaxRowMeta* rows [[buffer(5)]],
    device bfloat* q_lat [[buffer(6)]], device bfloat* q_rope [[buffer(7)]], constant NaxMlaArgs& a [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 64u, h = tg.y, r0 = tg.z * 64u;
  if (n0 >= a.kv_lora || h >= a.heads || r0 >= a.rows) return;
  const uint qk_dim = a.nope + a.rope;
  const uint head_row0 = h * (a.nope + a.v_dim);
  const uint groups = a.nope >> 5;

  // MRoPE for q_rope (only on tg.x == 0): 128 threads cover up to 64 rows x 32 rope pairs
  if (tg.x == 0u) {
    const uint half_r = a.rope >> 1;
    const uint nr = min(64u, a.rows - r0);
    for (uint idx = tid; idx < nr * half_r; idx += 128u) {
      const uint i = idx / half_r, p = idx % half_r;
      device const bfloat* qh = q_b_out + (ulong(r0 + i) * a.heads + h) * qk_dim;
      const float2 rot = gl_nax_mrope(float(qh[a.nope + 2u * p]), float(qh[a.nope + 2u * p + 1u]),
                                      rows[r0 + i], inv_freq, axis_map, p);
      q_rope[(ulong(r0 + i) * a.heads + h) * a.rope + 2u * p] = bfloat(rot.x);
      q_rope[(ulong(r0 + i) * a.heads + h) * a.rope + 2u * p + 1u] = bfloat(rot.y);
    }
  }

  alignas(16) threadgroup bfloat sm_x[64 * 32];
  alignas(16) threadgroup bfloat sm_w[32 * 64];
  constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx(sm_x, dextents<int32_t, 2>(32, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw(sm_w, dextents<int32_t, 2>(64, 32));
  auto tot = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  // sm_w is [32, 64] row-major (K=32 rows, N=64 cols): 128 threads * 16 elems = 2048 exact!
  const uint e0 = tid * 16u, wrow = e0 >> 6, wcol = e0 & 63u;
  const bool wlive = (n0 + wcol) < a.kv_lora;
  const uint xr = tid >> 1, xc = (tid & 1u) << 4;
  for (uint g = 0u; g < groups; ++g) {
    if (r0 + xr < a.rows) {
      device const uchar* src = reinterpret_cast<device const uchar*>(q_b_out + (ulong(r0 + xr) * a.heads + h) * qk_dim + g * 32u + xc);
      *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 32u + xc) = gl_load_u32x4(src);
      *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 32u + xc + 8u) = gl_load_u32x4(src + 16u);
    } else gl_nax_zero16(sm_x + xr * 32u + xc);
    if (wlive) {
      const ulong ri = ulong(head_row0 + g * 32u + wrow);
      const uint sblk = (n0 + wcol) >> 5;
      gl_stage16_mxfp8(sm_w + e0, gl_load_u32x4(kvb_w + ri * a.kv_lora + n0 + wcol), kvb_s[ri * a.kvb_scale_cols + sblk]);
    } else gl_nax_zero16(sm_w + e0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tx, tw, tot);
    if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      const uint rr = r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr < a.rows && cc < a.kv_lora) q_lat[(ulong(rr) * a.heads + h) * a.kv_lora + cc] = bfloat(tot[i]);
    }
  }
}

// 64x64x32 Metal 4 NAX MLA V up-projection (BF16 kv_b_proj): grid (ceil(v_dim/64), heads, ceil(rows/64)).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_mla_v_up_bf16(
    device const bfloat* o_lat [[buffer(0)]], device const bfloat* kvb_w [[buffer(1)]],
    device bfloat* o_v [[buffer(2)]], constant NaxMlaArgs& a [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 64u, h = tg.y, r0 = tg.z * 64u;
  if (n0 >= a.v_dim || h >= a.heads || r0 >= a.rows) return;
  const uint groups = a.kv_lora >> 5;
  const uint e0 = tid * 16u, wrow = e0 >> 5, wcol = e0 & 31u;
  const bool wlive = (n0 + wrow) < a.v_dim;
  const ulong row_idx = ulong(h * (a.nope + a.v_dim) + a.nope + min(n0 + wrow, a.v_dim - 1u));
  device const bfloat* Wt = kvb_w + row_idx * a.kv_lora + wcol;

  alignas(16) threadgroup bfloat sm_x[64 * 32];
  alignas(16) threadgroup bfloat sm_w[64 * 32];
  constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx(sm_x, dextents<int32_t, 2>(32, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw(sm_w, dextents<int32_t, 2>(32, 64));
  auto tot = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  const uint xr = tid >> 1, xc = (tid & 1u) << 4;
  for (uint g = 0u; g < groups; ++g) {
    if (r0 + xr < a.rows) {
      device const uchar* src = reinterpret_cast<device const uchar*>(o_lat + (ulong(r0 + xr) * a.heads + h) * a.kv_lora + g * 32u + xc);
      *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 32u + xc) = gl_load_u32x4(src);
      *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 32u + xc + 8u) = gl_load_u32x4(src + 16u);
    } else gl_nax_zero16(sm_x + xr * 32u + xc);
    if (wlive) {
      device const uchar* wp = reinterpret_cast<device const uchar*>(Wt + g * 32u);
      *reinterpret_cast<threadgroup uint4*>(sm_w + e0) = gl_load_u32x4(wp);
      *reinterpret_cast<threadgroup uint4*>(sm_w + e0 + 8u) = gl_load_u32x4(wp + 16u);
    } else gl_nax_zero16(sm_w + e0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tx, tw, tot);
    if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      const uint rr = r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr < a.rows && cc < a.v_dim) o_v[(ulong(rr) * a.heads + h) * a.v_dim + cc] = bfloat(tot[i]);
    }
  }
}

// 64x64x32 Metal 4 NAX MLA Q absorb (BF16 kv_b_proj [nope, kv_lora]) + MRoPE: grid (ceil(kv_lora/64), heads, ceil(rows/64)).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_mla_q_absorb_bf16(
    device const bfloat* q_b_out [[buffer(0)]], device const bfloat* kvb_w [[buffer(1)]],
    device const float* inv_freq [[buffer(2)]], device const uint* axis_map [[buffer(3)]],
    device const NaxRowMeta* rows [[buffer(4)]], device bfloat* q_lat [[buffer(5)]],
    device bfloat* q_rope [[buffer(6)]], constant NaxMlaArgs& a [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 64u, h = tg.y, r0 = tg.z * 64u;
  if (n0 >= a.kv_lora || h >= a.heads || r0 >= a.rows) return;
  const uint qk_dim = a.nope + a.rope;
  const uint head_row0 = h * (a.nope + a.v_dim);
  const uint groups = a.nope >> 5;

  if (tg.x == 0u) {
    const uint half_r = a.rope >> 1;
    const uint nr = min(64u, a.rows - r0);
    for (uint idx = tid; idx < nr * half_r; idx += 128u) {
      const uint i = idx / half_r, p = idx % half_r;
      device const bfloat* qh = q_b_out + (ulong(r0 + i) * a.heads + h) * qk_dim;
      const float2 rot = gl_nax_mrope(float(qh[a.nope + 2u * p]), float(qh[a.nope + 2u * p + 1u]),
                                      rows[r0 + i], inv_freq, axis_map, p);
      q_rope[(ulong(r0 + i) * a.heads + h) * a.rope + 2u * p] = bfloat(rot.x);
      q_rope[(ulong(r0 + i) * a.heads + h) * a.rope + 2u * p + 1u] = bfloat(rot.y);
    }
  }

  alignas(16) threadgroup bfloat sm_x[64 * 32];
  alignas(16) threadgroup bfloat sm_w[32 * 64];
  constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx(sm_x, dextents<int32_t, 2>(32, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw(sm_w, dextents<int32_t, 2>(64, 32));
  auto tot = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  const uint e0 = tid * 16u, wrow = e0 >> 6, wcol = e0 & 63u;
  const bool wlive = (n0 + wcol) < a.kv_lora;
  const uint xr = tid >> 1, xc = (tid & 1u) << 4;
  for (uint g = 0u; g < groups; ++g) {
    if (r0 + xr < a.rows) {
      device const uchar* src = reinterpret_cast<device const uchar*>(q_b_out + (ulong(r0 + xr) * a.heads + h) * qk_dim + g * 32u + xc);
      *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 32u + xc) = gl_load_u32x4(src);
      *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 32u + xc + 8u) = gl_load_u32x4(src + 16u);
    } else gl_nax_zero16(sm_x + xr * 32u + xc);
    if (wlive) {
      const ulong ri = ulong(head_row0 + g * 32u + wrow);
      device const uchar* wp = reinterpret_cast<device const uchar*>(kvb_w + ri * a.kv_lora + n0 + wcol);
      *reinterpret_cast<threadgroup uint4*>(sm_w + e0) = gl_load_u32x4(wp);
      *reinterpret_cast<threadgroup uint4*>(sm_w + e0 + 8u) = gl_load_u32x4(wp + 16u);
    } else gl_nax_zero16(sm_w + e0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tx, tw, tot);
    if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      const uint rr = r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr < a.rows && cc < a.kv_lora) q_lat[(ulong(rr) * a.heads + h) * a.kv_lora + cc] = bfloat(tot[i]);
    }
  }
}

// 8x64x32 double-buffered Metal 4 NAX MLA V up-projection (BF16 kv_b_proj, 0-ULP row-invariant for rows=1..16).
// Grid: (ceil(v_dim/64), heads, ceil(rows/8)), tg: 128.
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_mla_v_up_bf16_m8(
    device const bfloat* o_lat [[buffer(0)]], device const bfloat* kvb_w [[buffer(1)]],
    device bfloat* o_v [[buffer(2)]], constant NaxMlaArgs& a [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 64u, h = tg.y, r0 = tg.z * 8u;
  if (n0 >= a.v_dim || h >= a.heads || r0 >= a.rows) return;
  const uint groups = a.kv_lora >> 5;
  const uint e0 = tid * 16u, wrow = e0 >> 5, wcol = e0 & 31u;
  const bool wlive = (n0 + wrow) < a.v_dim;
  const ulong row_idx = ulong(h * (a.nope + a.v_dim) + a.nope + min(n0 + wrow, a.v_dim - 1u));
  device const bfloat* Wt = kvb_w + row_idx * a.kv_lora + wcol;

  alignas(16) threadgroup bfloat sm_x[2][8 * 32];
  alignas(16) threadgroup bfloat sm_w[2][64 * 32];
  constexpr auto desc = matmul2d_descriptor(8, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx0(sm_x[0], dextents<int32_t, 2>(32, 8));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx1(sm_x[1], dextents<int32_t, 2>(32, 8));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw0(sm_w[0], dextents<int32_t, 2>(32, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw1(sm_w[1], dextents<int32_t, 2>(32, 64));
  auto tot = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tw0), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  const uint xr = tid >> 4, xc = (tid & 15u) << 1;
  const bool xlive = (r0 + xr) < a.rows;
  device const bfloat* xbase = o_lat + (ulong(r0 + (xlive ? xr : 0u)) * a.heads + h) * a.kv_lora + xc;

  if (groups > 0u) {
    if (xlive) {
      sm_x[0][xr * 32u + xc] = xbase[0];
      sm_x[0][xr * 32u + xc + 1u] = xbase[1];
    } else {
      sm_x[0][xr * 32u + xc] = bfloat(0);
      sm_x[0][xr * 32u + xc + 1u] = bfloat(0);
    }
    if (wlive) {
      device const uchar* wp = reinterpret_cast<device const uchar*>(Wt);
      *reinterpret_cast<threadgroup uint4*>(sm_w[0] + e0) = gl_load_u32x4(wp);
      *reinterpret_cast<threadgroup uint4*>(sm_w[0] + e0 + 8u) = gl_load_u32x4(wp + 16u);
    } else gl_nax_zero16(sm_w[0] + e0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cur = 0u;
    for (uint g = 0u; g < groups; ++g) {
      const bool more = (g + 1u) < groups;
      uint4 nw0 = uint4(0u), nw1 = uint4(0u);
      bfloat nx0 = bfloat(0), nx1 = bfloat(0);
      if (more) {
        if (wlive) {
          device const uchar* wp = reinterpret_cast<device const uchar*>(Wt + (g + 1u) * 32u);
          nw0 = gl_load_u32x4(wp);
          nw1 = gl_load_u32x4(wp + 16u);
        }
        if (xlive) {
          nx0 = xbase[(g + 1u) * 32u];
          nx1 = xbase[(g + 1u) * 32u + 1u];
        }
      }
      if (cur == 0u) op.run(tx0, tw0, tot); else op.run(tx1, tw1, tot);
      if (more) {
        const uint nxt = cur ^ 1u;
        sm_x[nxt][xr * 32u + xc] = nx0;
        sm_x[nxt][xr * 32u + xc + 1u] = nx1;
        *reinterpret_cast<threadgroup uint4*>(sm_w[nxt] + e0) = nw0;
        *reinterpret_cast<threadgroup uint4*>(sm_w[nxt] + e0 + 8u) = nw1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cur = nxt;
      }
    }
  }
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      const uint rr = r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr < a.rows && cc < a.v_dim) o_v[(ulong(rr) * a.heads + h) * a.v_dim + cc] = bfloat(tot[i]);
    }
  }
}

// 8x64x32 double-buffered Metal 4 NAX MLA Q absorb (BF16 kv_b_proj, 0-ULP row-invariant for rows=1..16) + MRoPE.
// Grid: (ceil(kv_lora/64), heads, ceil(rows/8)), tg: 128.
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_mla_q_absorb_bf16_m8(
    device const bfloat* q_b_out [[buffer(0)]], device const bfloat* kvb_w [[buffer(1)]],
    device const float* inv_freq [[buffer(2)]], device const uint* axis_map [[buffer(3)]],
    device const NaxRowMeta* rows [[buffer(4)]], device bfloat* q_lat [[buffer(5)]],
    device bfloat* q_rope [[buffer(6)]], constant NaxMlaArgs& a [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 64u, h = tg.y, r0 = tg.z * 8u;
  if (n0 >= a.kv_lora || h >= a.heads || r0 >= a.rows) return;
  const uint qk_dim = a.nope + a.rope;
  const uint head_row0 = h * (a.nope + a.v_dim);
  const uint groups = a.nope >> 5;

  if (tg.x == 0u) {
    const uint half_r = a.rope >> 1;
    const uint nr = min(8u, a.rows - r0);
    for (uint idx = tid; idx < nr * half_r; idx += 128u) {
      const uint i = idx / half_r, p = idx % half_r;
      device const bfloat* qh = q_b_out + (ulong(r0 + i) * a.heads + h) * qk_dim;
      const float2 rot = gl_nax_mrope(float(qh[a.nope + 2u * p]), float(qh[a.nope + 2u * p + 1u]),
                                      rows[r0 + i], inv_freq, axis_map, p);
      q_rope[(ulong(r0 + i) * a.heads + h) * a.rope + 2u * p] = bfloat(rot.x);
      q_rope[(ulong(r0 + i) * a.heads + h) * a.rope + 2u * p + 1u] = bfloat(rot.y);
    }
  }

  alignas(16) threadgroup bfloat sm_x[2][8 * 32];
  alignas(16) threadgroup bfloat sm_w[2][32 * 64];
  constexpr auto desc = matmul2d_descriptor(8, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx0(sm_x[0], dextents<int32_t, 2>(32, 8));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx1(sm_x[1], dextents<int32_t, 2>(32, 8));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw0(sm_w[0], dextents<int32_t, 2>(64, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw1(sm_w[1], dextents<int32_t, 2>(64, 32));
  auto tot = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tw0), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  const uint e0 = tid * 16u, wrow = e0 >> 6, wcol = e0 & 63u;
  const bool wlive = (n0 + wcol) < a.kv_lora;
  const uint xr = tid >> 4, xc = (tid & 15u) << 1;
  const bool xlive = (r0 + xr) < a.rows;
  device const bfloat* xbase = q_b_out + (ulong(r0 + (xlive ? xr : 0u)) * a.heads + h) * qk_dim + xc;

  if (groups > 0u) {
    if (xlive) {
      sm_x[0][xr * 32u + xc] = xbase[0];
      sm_x[0][xr * 32u + xc + 1u] = xbase[1];
    } else {
      sm_x[0][xr * 32u + xc] = bfloat(0);
      sm_x[0][xr * 32u + xc + 1u] = bfloat(0);
    }
    if (wlive) {
      const ulong ri = ulong(head_row0 + wrow);
      device const uchar* wp = reinterpret_cast<device const uchar*>(kvb_w + ri * a.kv_lora + n0 + wcol);
      *reinterpret_cast<threadgroup uint4*>(sm_w[0] + e0) = gl_load_u32x4(wp);
      *reinterpret_cast<threadgroup uint4*>(sm_w[0] + e0 + 8u) = gl_load_u32x4(wp + 16u);
    } else gl_nax_zero16(sm_w[0] + e0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cur = 0u;
    for (uint g = 0u; g < groups; ++g) {
      const bool more = (g + 1u) < groups;
      uint4 nw0 = uint4(0u), nw1 = uint4(0u);
      bfloat nx0 = bfloat(0), nx1 = bfloat(0);
      if (more) {
        if (wlive) {
          const ulong ri = ulong(head_row0 + (g + 1u) * 32u + wrow);
          device const uchar* wp = reinterpret_cast<device const uchar*>(kvb_w + ri * a.kv_lora + n0 + wcol);
          nw0 = gl_load_u32x4(wp);
          nw1 = gl_load_u32x4(wp + 16u);
        }
        if (xlive) {
          nx0 = xbase[(g + 1u) * 32u];
          nx1 = xbase[(g + 1u) * 32u + 1u];
        }
      }
      if (cur == 0u) op.run(tx0, tw0, tot); else op.run(tx1, tw1, tot);
      if (more) {
        const uint nxt = cur ^ 1u;
        sm_x[nxt][xr * 32u + xc] = nx0;
        sm_x[nxt][xr * 32u + xc + 1u] = nx1;
        *reinterpret_cast<threadgroup uint4*>(sm_w[nxt] + e0) = nw0;
        *reinterpret_cast<threadgroup uint4*>(sm_w[nxt] + e0 + 8u) = nw1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cur = nxt;
      }
    }
  }
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      const uint rr = r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr < a.rows && cc < a.kv_lora) q_lat[(ulong(rr) * a.heads + h) * a.kv_lora + cc] = bfloat(tot[i]);
    }
  }
}

// Metal 4 NAX Flash-MLA BF16 attention (16 heads/TG via 16x64x32 QK + 16x64x32 PV tensor ops, 14.5 KB TG SRAM -> 2 TGs/core).
// SPLIT_K=false: single-pass prefill -> o_lat (grid=(ceil(heads/16), rows, 1)).
// SPLIT_K=true : 16-split decode -> partial[r, h, s, 514] for gl_mla_merge (grid=(ceil(heads/16), 16, rows)).
struct GlNaxMlaSmem {
  alignas(16) bfloat q[2][16 * 32];
  alignas(16) bfloat kv[2][64 * 32];
  alignas(16) union {
    float s[16 * 64];
    bfloat p[2][16 * 32];
  } sp;
  float m[16], l[16], corr[16];
  uint koff[64];
  uchar kbank[64];
};

template <bool SPLIT_K, bool DIRECT_BF_ROUND = false>
inline void gl_nax_mla_attend_bf16_impl(
    device const bfloat* q_lat, device const bfloat* q_rope,
    device const NaxRowMeta* rows, device const uint* keys_a,
    device const uint* nkeys_a, device const bfloat* cache_a,
    device const bfloat* cache_b, device void* out_raw,
    constant NaxMlaArgs& a, uint3 tg, uint tid, threadgroup GlNaxMlaSmem& sm) {
  using namespace mpp::tensor_ops;
  device float* out_f = reinterpret_cast<device float*>(out_raw);
  device bfloat* out_bf = reinterpret_cast<device bfloat*>(out_raw);
  const uint h0 = tg.x * 16u;
  const uint s = SPLIT_K ? tg.y : 0u;
  const uint r = SPLIT_K ? tg.z : tg.y;
  if (h0 >= a.heads || r >= a.rows) return;
  const NaxRowMeta rm = rows[r];
  const uint n_a = nkeys_a[r];
  const uint n_b = a.is_dual ? min(rm.seq_pos + 1u, a.swa_window) : 0u;
  const uint n_tot = n_a + n_b;
  const uint pstride = 514u;
  const uint tot_splits = 17u; // matches GL_TOT_SPLITS in gl_mla.metal
  uint k_begin = 0u, k_end = n_tot;
  if constexpr (SPLIT_K) {
    const uint blocks = (n_tot + 63u) >> 6;
    const uint n_act = min(16u, blocks);
    if (s >= n_act) {
      if (tid < 16u && h0 + tid < a.heads) {
        device float* po = out_f + ((ulong(r) * a.heads + h0 + tid) * tot_splits + s) * pstride;
        po[0] = -INFINITY;
        po[1] = 0.0f;
      }
      return;
    }
    const uint b0 = (blocks * s) / n_act;
    const uint b1 = (blocks * (s + 1u)) / n_act;
    k_begin = b0 << 6;
    k_end = min(b1 << 6, n_tot);
  } else if (n_tot == 0u) {
    for (uint idx = tid; idx < 16u * 512u; idx += 128u) {
      const uint hi = idx >> 9, c = idx & 511u;
      if (h0 + hi < a.heads) out_bf[(ulong(r) * a.heads + h0 + hi) * 512u + c] = bfloat(0);
    }
    return;
  }
  const uint start_b = (rm.seq_pos + 1u > a.swa_window) ? (rm.seq_pos + 1u - a.swa_window) : 0u;
  device const bfloat* base_a = cache_a + ulong(rm.slot) * a.max_ctx * 576u;
  device const bfloat* base_b = cache_b + ulong(rm.slot) * a.swa_cap * 576u;
  device const uint* ka_row = keys_a + ulong(r) * a.topk;

  // 2 KB double-buffered Q + 8 KB K/V + 4 KB scores/P union + 0.5 KB meta = 14.5 KB (2x TG occupancy).
  if (tid < 16u) { sm.m[tid] = -INFINITY; sm.l[tid] = 0.0f; sm.corr[tid] = 1.0f; }
  const uint qr = tid >> 3, qc = (tid & 7u) << 2;
  const bool hlive = (h0 + qr) < a.heads;
  device const bfloat* ql_src = q_lat + (ulong(r) * a.heads + (hlive ? (h0 + qr) : 0u)) * 512u;
  device const bfloat* qr_src = q_rope + (ulong(r) * a.heads + (hlive ? (h0 + qr) : 0u)) * 64u;

  constexpr auto qk_desc = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroups<4>> op_qk;
  constexpr auto pv_desc = matmul2d_descriptor(16, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<pv_desc, execution_simdgroups<4>> op_pv;

  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tq0(sm.q[0], dextents<int32_t, 2>(32, 16));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tq1(sm.q[1], dextents<int32_t, 2>(32, 16));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tk0(sm.kv[0], dextents<int32_t, 2>(32, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tk1(sm.kv[1], dextents<int32_t, 2>(32, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tp0(sm.sp.p[0], dextents<int32_t, 2>(32, 16));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tp1(sm.sp.p[1], dextents<int32_t, 2>(32, 16));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tv0(sm.kv[0], dextents<int32_t, 2>(64, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tv1(sm.kv[1], dextents<int32_t, 2>(64, 32));

  auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(tp0), decltype(tv0), float>();
  auto o1 = op_pv.template get_destination_cooperative_tensor<decltype(tp0), decltype(tv0), float>();
  auto o2 = op_pv.template get_destination_cooperative_tensor<decltype(tp0), decltype(tv0), float>();
  auto o3 = op_pv.template get_destination_cooperative_tensor<decltype(tp0), decltype(tv0), float>();
  auto o4 = op_pv.template get_destination_cooperative_tensor<decltype(tp0), decltype(tv0), float>();
  auto o5 = op_pv.template get_destination_cooperative_tensor<decltype(tp0), decltype(tv0), float>();
  auto o6 = op_pv.template get_destination_cooperative_tensor<decltype(tp0), decltype(tv0), float>();
  auto o7 = op_pv.template get_destination_cooperative_tensor<decltype(tp0), decltype(tv0), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < o0.get_capacity(); ++i) {
    o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f;
    o4[i] = 0.0f; o5[i] = 0.0f; o6[i] = 0.0f; o7[i] = 0.0f;
  }

  const uint kr_qk = tid >> 1, kc_qk = (tid & 1u) << 4;
  const uint kr_pv = tid >> 2, kc_pv = (tid & 3u) << 4;

  auto load_q32 = [&](uint slot, uint b) {
    threadgroup bfloat* dst = sm.q[slot] + qr * 32u + qc;
    if (hlive) {
      device const bfloat* src = (b < 16u ? (ql_src + b * 32u) : (qr_src + (b - 16u) * 32u)) + qc;
      *reinterpret_cast<threadgroup uint2*>(dst) = *reinterpret_cast<device const uint2*>(src);
    } else {
      *reinterpret_cast<threadgroup uint2*>(dst) = uint2(0u);
    }
  };

  for (uint k0 = k_begin; k0 < k_end; k0 += 64u) {
    const uint nk = min(64u, k_end - k0);
    const uint ki_qk = k0 + kr_qk;
    uint koff_qk = 0u;
    uchar kb_qk = 0u;
    if (ki_qk < n_a) { koff_qk = ka_row[ki_qk]; kb_qk = 1u; }
    else if (ki_qk < k_end) { koff_qk = (start_b + (ki_qk - n_a)) % a.swa_cap; kb_qk = 2u; }
    if ((tid & 1u) == 0u) { sm.koff[kr_qk] = koff_qk; sm.kbank[kr_qk] = kb_qk; }

    auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(tq0), decltype(tk0), float>();
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < s_acc.get_capacity(); ++i) s_acc[i] = 0.0f;
    device const bfloat* krow_qk = (kb_qk == 1u) ? (base_a + ulong(koff_qk) * 576u)
                                                 : (base_b + ulong(koff_qk) * 576u);
    auto load_k32 = [&](uint slot, uint dim_off) {
      threadgroup bfloat* dst = sm.kv[slot] + kr_qk * 32u + kc_qk;
      if (kb_qk != 0u) {
        device const uchar* src = reinterpret_cast<device const uchar*>(krow_qk + dim_off + kc_qk);
        *reinterpret_cast<threadgroup uint4*>(dst) = gl_load_u32x4(src);
        *reinterpret_cast<threadgroup uint4*>(dst + 8u) = gl_load_u32x4(src + 16u);
      } else gl_nax_zero16(dst);
    };
    load_q32(0u, 0u);
    load_k32(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = 0u; b < 18u; ++b) {
      const uint cur = b & 1u, nxt = cur ^ 1u;
      if (b + 1u < 18u) { load_q32(nxt, b + 1u); load_k32(nxt, (b + 1u) * 32u); }
      if (cur == 0u) op_qk.run(tq0, tk0, s_acc); else op_qk.run(tq1, tk1, s_acc);
      if (b + 1u < 18u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < s_acc.get_capacity(); ++i) {
      if (s_acc.is_valid_element(i)) {
        auto idx = s_acc.get_multidimensional_index(i);
        sm.sp.s[uint(idx[1]) * 64u + uint(idx[0])] = s_acc[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      const uint sr = tid >> 3, sc0 = (tid & 7u) << 3;
      float sv[8], lmax = -INFINITY;
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 8u; ++j) {
        const float v = ((sc0 + j) < nk) ? (sm.sp.s[sr * 64u + sc0 + j] * a.scale) : -INFINITY;
        sv[j] = v; lmax = max(lmax, v);
      }
      lmax = max(lmax, simd_shuffle_xor(lmax, ushort(1u)));
      lmax = max(lmax, simd_shuffle_xor(lmax, ushort(2u)));
      lmax = max(lmax, simd_shuffle_xor(lmax, ushort(4u)));
      const float m_old = sm.m[sr], m_new = max(m_old, lmax);
      const float corr = (m_old == -INFINITY) ? 0.0f : precise::exp(m_old - m_new);
      float lsum = 0.0f; bfloat pv[8];
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 8u; ++j) {
        const float e = ((sc0 + j) < nk) ? precise::exp(sv[j] - m_new) : 0.0f;
        lsum += e; pv[j] = bfloat(e);
      }
      lsum += simd_shuffle_xor(lsum, ushort(1u));
      lsum += simd_shuffle_xor(lsum, ushort(2u));
      lsum += simd_shuffle_xor(lsum, ushort(4u));
      if ((tid & 7u) == 0u) { sm.m[sr] = m_new; sm.l[sr] = fma(sm.l[sr], corr, lsum); sm.corr[sr] = corr; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint half_k = sc0 >> 5, col32 = sc0 & 31u;
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 8u; ++j) sm.sp.p[half_k][sr * 32u + col32 + j] = pv[j];
    }

    const uchar kb0 = sm.kbank[kr_pv], kb1 = sm.kbank[kr_pv + 32u];
    device const bfloat* vr0 = (kb0 == 1u) ? (base_a + ulong(sm.koff[kr_pv]) * 576u) : (base_b + ulong(sm.koff[kr_pv]) * 576u);
    device const bfloat* vr1 = (kb1 == 1u) ? (base_a + ulong(sm.koff[kr_pv + 32u]) * 576u) : (base_b + ulong(sm.koff[kr_pv + 32u]) * 576u);
    auto load_v64 = [&](uint slot, device const bfloat* vr, uchar kb, uint col_off) {
      threadgroup bfloat* dst = sm.kv[slot] + kr_pv * 64u + kc_pv;
      if (kb != 0u) {
        device const uchar* src = reinterpret_cast<device const uchar*>(vr + col_off + kc_pv);
        *reinterpret_cast<threadgroup uint4*>(dst) = gl_load_u32x4(src);
        *reinterpret_cast<threadgroup uint4*>(dst + 8u) = gl_load_u32x4(src + 16u);
      } else gl_nax_zero16(dst);
    };
    load_v64(0u, vr0, kb0, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k0 > k_begin) {
      _Pragma("clang loop unroll(full)") for (ushort i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) {
          const float cf = sm.corr[uint(o0.get_multidimensional_index(i)[1])];
          o0[i] *= cf; o1[i] *= cf; o2[i] *= cf; o3[i] *= cf;
          o4[i] *= cf; o5[i] *= cf; o6[i] *= cf; o7[i] *= cf;
        }
      }
    }

    using PvAccT = metal::remove_addrspace_t<decltype(o0)>;
    const bool has_h1 = (nk > 32u);
    if (has_h1) {
      auto run_pv_both = [&](uint c_idx, thread PvAccT& acc) {
        load_v64(1u, vr1, kb1, c_idx * 64u);
        op_pv.run(tp0, tv0, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (c_idx < 7u) load_v64(0u, vr0, kb0, (c_idx + 1u) * 64u);
        op_pv.run(tp1, tv1, acc);
        if (c_idx < 7u) threadgroup_barrier(mem_flags::mem_threadgroup);
      };
      run_pv_both(0u, o0); run_pv_both(1u, o1); run_pv_both(2u, o2); run_pv_both(3u, o3);
      run_pv_both(4u, o4); run_pv_both(5u, o5); run_pv_both(6u, o6); run_pv_both(7u, o7);
    } else {
      auto run_pv_one = [&](uint c_idx, thread PvAccT& acc) {
        const uint cur = c_idx & 1u, nxt = cur ^ 1u;
        if (c_idx < 7u) load_v64(nxt, vr0, kb0, (c_idx + 1u) * 64u);
        if (cur == 0u) op_pv.run(tp0, tv0, acc); else op_pv.run(tp0, tv1, acc);
        if (c_idx < 7u) threadgroup_barrier(mem_flags::mem_threadgroup);
      };
      run_pv_one(0u, o0); run_pv_one(1u, o1); run_pv_one(2u, o2); run_pv_one(3u, o3);
      run_pv_one(4u, o4); run_pv_one(5u, o5); run_pv_one(6u, o6); run_pv_one(7u, o7);
    }
    if (k0 + 64u < k_end) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if constexpr (SPLIT_K) {
    if (tid < 16u && h0 + tid < a.heads) {
      device float* po = out_f + ((ulong(r) * a.heads + h0 + tid) * tot_splits + s) * pstride;
      po[0] = sm.m[tid];
      po[1] = sm.l[tid];
    }
  }
  using OutAccT = metal::remove_addrspace_t<decltype(o0)>;
  auto store_o = [&](uint c_idx, const thread OutAccT& acc) {
    const uint c_off = c_idx * 64u;
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        auto idx = acc.get_multidimensional_index(i);
        const uint hi = uint(idx[1]), cc = c_off + uint(idx[0]);
        if (h0 + hi < a.heads) {
          if constexpr (SPLIT_K) {
            out_f[((ulong(r) * a.heads + h0 + hi) * tot_splits + s) * pstride + 2u + cc] = acc[i];
          } else if constexpr (DIRECT_BF_ROUND) {
            out_bf[(ulong(r) * a.heads + h0 + hi) * 512u + cc] =
                (sm.l[hi] > 0.0f) ? bfloat(precise::divide(acc[i], sm.l[hi])) : bfloat(0);
          } else {
            const float inv_l = (sm.l[hi] > 0.0f) ? (1.0f / sm.l[hi]) : 0.0f;
            out_bf[(ulong(r) * a.heads + h0 + hi) * 512u + cc] = bfloat(acc[i] * inv_l);
          }
        }
      }
    }
  };
  store_o(0u, o0); store_o(1u, o1); store_o(2u, o2); store_o(3u, o3);
  store_o(4u, o4); store_o(5u, o5); store_o(6u, o6); store_o(7u, o7);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_mla_attend_prefill_bf16(
    device const bfloat* q_lat [[buffer(0)]], device const bfloat* q_rope [[buffer(1)]],
    device const NaxRowMeta* rows [[buffer(2)]], device const uint* keys_a [[buffer(3)]],
    device const uint* nkeys_a [[buffer(4)]], device const bfloat* cache_a [[buffer(5)]],
    device const bfloat* cache_b [[buffer(6)]], device bfloat* o_lat [[buffer(7)]],
    constant NaxMlaArgs& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup GlNaxMlaSmem sm;
  gl_nax_mla_attend_bf16_impl<false>(q_lat, q_rope, rows, keys_a, nkeys_a, cache_a, cache_b, o_lat, a, uint3(tg.x, tg.y, 0u), tid, sm);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_mla_attend_sk_bf16(
    device const bfloat* q_lat [[buffer(0)]], device const bfloat* q_rope [[buffer(1)]],
    device const NaxRowMeta* rows [[buffer(2)]], device const uint* keys_a [[buffer(3)]],
    device const uint* nkeys_a [[buffer(4)]], device const bfloat* cache_a [[buffer(5)]],
    device const bfloat* cache_b [[buffer(6)]], device float* partial [[buffer(7)]],
    constant NaxMlaArgs& a [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup GlNaxMlaSmem sm;
  gl_nax_mla_attend_bf16_impl<true, false>(q_lat, q_rope, rows, keys_a, nkeys_a, cache_a, cache_b, partial, a, tg, tid, sm);
}

// 32-head/TG K=64 (256 thr, 8 SGs, 24.7 KB SRAM, 32x64x64 QK & PV) Metal 4 NAX Flash-MLA BF16:
// Halves K/V loads vs M=16 AND halves QK/PV barriers (9 QK + 8 PV steps, zero has_h1 branch)!
struct GlNaxMlaSmemM32K64 {
  alignas(16) bfloat kv[2][64 * 64];
  alignas(16) union {
    bfloat q[2][32 * 64];
    float s[32 * 64];
    bfloat p[32 * 64];
  } qsp;
  float m[32], l[32], corr[32];
  uint koff[64];
  uchar kbank[64];
};

template <bool SPLIT_K, bool DIRECT_BF_ROUND = false, uint MAX_SPLITS = 16u>
inline void gl_nax_mla_attend_m32_bf16_impl(
    device const bfloat* q_lat, device const bfloat* q_rope,
    device const NaxRowMeta* rows, device const uint* keys_a,
    device const uint* nkeys_a, device const bfloat* cache_a,
    device const bfloat* cache_b, device void* out_raw,
    constant NaxMlaArgs& a, uint3 tg, uint tid, threadgroup GlNaxMlaSmemM32K64& sm) {
  using namespace mpp::tensor_ops;
  device float* out_f = reinterpret_cast<device float*>(out_raw);
  device bfloat* out_bf = reinterpret_cast<device bfloat*>(out_raw);
  const uint h0 = tg.x * 32u;
  const uint s = SPLIT_K ? tg.y : 0u;
  const uint r = SPLIT_K ? tg.z : tg.y;
  if (h0 >= a.heads || r >= a.rows) return;
  const NaxRowMeta rm = rows[r];
  const uint n_a = nkeys_a[r];
  const uint n_b = a.is_dual ? min(rm.seq_pos + 1u, a.swa_window) : 0u;
  const uint n_tot = n_a + n_b;
  const uint pstride = 514u;
  const uint tot_splits = 17u;
  uint k_begin = 0u, k_end = n_tot;
  if constexpr (SPLIT_K) {
    const uint blocks = (n_tot + 63u) >> 6;
    const uint n_act = min(MAX_SPLITS, blocks);
    if (s >= n_act) {
      if (tid < 32u && h0 + tid < a.heads) {
        device float* po = out_f + ((ulong(r) * a.heads + h0 + tid) * tot_splits + s) * pstride;
        po[0] = -INFINITY;
        po[1] = 0.0f;
      }
      return;
    }
    const uint b0 = (blocks * s) / n_act;
    const uint b1 = (blocks * (s + 1u)) / n_act;
    k_begin = b0 << 6;
    k_end = min(b1 << 6, n_tot);
  } else if (n_tot == 0u) {
    for (uint idx = tid; idx < 32u * 512u; idx += 256u) {
      const uint hi = idx >> 9, c = idx & 511u;
      if (h0 + hi < a.heads) out_bf[(ulong(r) * a.heads + h0 + hi) * 512u + c] = bfloat(0);
    }
    return;
  }
  const uint start_b = (rm.seq_pos + 1u > a.swa_window) ? (rm.seq_pos + 1u - a.swa_window) : 0u;
  device const bfloat* base_a = cache_a + ulong(rm.slot) * a.max_ctx * 576u;
  device const bfloat* base_b = cache_b + ulong(rm.slot) * a.swa_cap * 576u;
  device const uint* ka_row = keys_a + ulong(r) * a.topk;

  if (tid < 32u) { sm.m[tid] = -INFINITY; sm.l[tid] = 0.0f; sm.corr[tid] = 1.0f; }
  // Q[32, 64] = 2048 bf16 / 256 thr = 8 bf16 (1 uint4) per thread!
  const uint qr = tid >> 3, qc = (tid & 7u) << 3;
  const bool hlive = (h0 + qr) < a.heads;
  device const bfloat* ql_src = q_lat + (ulong(r) * a.heads + (hlive ? (h0 + qr) : 0u)) * 512u;
  device const bfloat* qr_src = q_rope + (ulong(r) * a.heads + (hlive ? (h0 + qr) : 0u)) * 64u;

  constexpr auto qk_desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroups<8>> op_qk;
  constexpr auto qk32_desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk32_desc, execution_simdgroups<8>> op_qk32;
  constexpr auto pv_desc = matmul2d_descriptor(32, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<pv_desc, execution_simdgroups<8>> op_pv;
  constexpr auto pv32_desc = matmul2d_descriptor(32, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<pv32_desc, execution_simdgroups<8>> op_pv32;

  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tq0(sm.qsp.q[0], dextents<int32_t, 2>(64, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tq1(sm.qsp.q[1], dextents<int32_t, 2>(64, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tk0(sm.kv[0], dextents<int32_t, 2>(64, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tk1(sm.kv[1], dextents<int32_t, 2>(64, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tk32_0(sm.kv[0], dextents<int32_t, 2>(64, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tk32_1(sm.kv[1], dextents<int32_t, 2>(64, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tp(sm.qsp.p, dextents<int32_t, 2>(64, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tp32(sm.qsp.p, dextents<int32_t, 2>(32, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tv0(sm.kv[0], dextents<int32_t, 2>(64, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tv1(sm.kv[1], dextents<int32_t, 2>(64, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tv32_0(sm.kv[0], dextents<int32_t, 2>(64, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tv32_1(sm.kv[1], dextents<int32_t, 2>(64, 32));

  auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
  auto o1 = op_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
  auto o2 = op_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
  auto o3 = op_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
  auto o4 = op_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
  auto o5 = op_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
  auto o6 = op_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
  auto o7 = op_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < o0.get_capacity(); ++i) {
    o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f;
    o4[i] = 0.0f; o5[i] = 0.0f; o6[i] = 0.0f; o7[i] = 0.0f;
  }

  // K[64, 64] and V[64, 64] = 4096 bf16 / 256 thr = 16 bf16 (2 uint4) per thread!
  const uint kr = tid >> 2, kc = (tid & 3u) << 4;
  const uint kr32 = tid >> 3, kc32 = (tid & 7u) << 3;

  auto load_q64 = [&](uint slot, uint b) {
    threadgroup bfloat* dst = sm.qsp.q[slot] + qr * 64u + qc;
    if (hlive) {
      device const bfloat* qp = (b < 8u ? (ql_src + b * 64u) : qr_src) + qc;
      *reinterpret_cast<threadgroup uint4*>(dst) = gl_load_u32x4(reinterpret_cast<device const uchar*>(qp));
    } else {
      *reinterpret_cast<threadgroup uint4*>(dst) = uint4(0u);
    }
  };

  for (uint k0 = k_begin; k0 < k_end; k0 += 64u) {
    const uint nk = min(64u, k_end - k0);
    if (nk <= 32u) {
      const uint ki = k0 + kr32;
      uint koff = 0u;
      uchar kb = 0u;
      if (ki < n_a) { koff = ka_row[ki]; kb = 1u; }
      else if (ki < k_end) { koff = (start_b + (ki - n_a)) % a.swa_cap; kb = 2u; }
      device const bfloat* krow = (kb == 1u) ? (base_a + ulong(koff) * 576u) : (base_b + ulong(koff) * 576u);
      auto load_kv32 = [&](uint slot, uint dim_off) {
        threadgroup bfloat* dst = sm.kv[slot] + kr32 * 64u + kc32;
        if (kb != 0u) {
          *reinterpret_cast<threadgroup uint4*>(dst) = gl_load_u32x4(reinterpret_cast<device const uchar*>(krow + dim_off + kc32));
        } else {
          *reinterpret_cast<threadgroup uint4*>(dst) = uint4(0u);
        }
      };
      auto s32 = op_qk32.template get_destination_cooperative_tensor<decltype(tq0), decltype(tk32_0), float>();
      _Pragma("clang loop unroll(full)") for (ushort i = 0; i < s32.get_capacity(); ++i) s32[i] = 0.0f;
      load_q64(0u, 0u);
      load_kv32(0u, 0u);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint b = 0u; b < 9u; ++b) {
        const uint cur = b & 1u, nxt = cur ^ 1u;
        if (b + 1u < 9u) { load_q64(nxt, b + 1u); load_kv32(nxt, (b + 1u) * 64u); }
        if (cur == 0u) op_qk32.run(tq0, tk32_0, s32); else op_qk32.run(tq1, tk32_1, s32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      _Pragma("clang loop unroll(full)") for (ushort i = 0; i < s32.get_capacity(); ++i) {
        if (s32.is_valid_element(i)) {
          auto idx = s32.get_multidimensional_index(i);
          sm.qsp.s[uint(idx[1]) * 32u + uint(idx[0])] = s32[i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      {
        const uint sr = tid >> 3, sc0 = (tid & 7u) << 2;
        float sv[4], lmax = -INFINITY;
        _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
          const float v = ((sc0 + j) < nk) ? (sm.qsp.s[sr * 32u + sc0 + j] * a.scale) : -INFINITY;
          sv[j] = v; lmax = max(lmax, v);
        }
        lmax = max(lmax, simd_shuffle_xor(lmax, ushort(1u)));
        lmax = max(lmax, simd_shuffle_xor(lmax, ushort(2u)));
        lmax = max(lmax, simd_shuffle_xor(lmax, ushort(4u)));
        const float m_old = sm.m[sr], m_new = max(m_old, lmax);
        const float corr = (m_old == -INFINITY) ? 0.0f : precise::exp(m_old - m_new);
        float lsum = 0.0f; bfloat pv[4];
        _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
          const float e = ((sc0 + j) < nk) ? precise::exp(sv[j] - m_new) : 0.0f;
          lsum += e; pv[j] = bfloat(e);
        }
        lsum += simd_shuffle_xor(lsum, ushort(1u));
        lsum += simd_shuffle_xor(lsum, ushort(2u));
        lsum += simd_shuffle_xor(lsum, ushort(4u));
        if ((tid & 7u) == 0u) { sm.m[sr] = m_new; sm.l[sr] = fma(sm.l[sr], corr, lsum); sm.corr[sr] = corr; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) sm.qsp.p[sr * 32u + sc0 + j] = pv[j];
      }
      load_kv32(0u, 0u);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (k0 > k_begin) {
        _Pragma("clang loop unroll(full)") for (ushort i = 0; i < o0.get_capacity(); ++i) {
          if (o0.is_valid_element(i)) {
            const float cf = sm.corr[uint(o0.get_multidimensional_index(i)[1])];
            o0[i] *= cf; o1[i] *= cf; o2[i] *= cf; o3[i] *= cf;
            o4[i] *= cf; o5[i] *= cf; o6[i] *= cf; o7[i] *= cf;
          }
        }
      }
      using PvAccT = metal::remove_addrspace_t<decltype(o0)>;
      auto run_pv32 = [&](uint c_idx, thread PvAccT& acc) {
        const uint cur = c_idx & 1u, nxt = cur ^ 1u;
        if (c_idx < 7u) load_kv32(nxt, (c_idx + 1u) * 64u);
        if (cur == 0u) op_pv32.run(tp32, tv32_0, acc); else op_pv32.run(tp32, tv32_1, acc);
        if (c_idx < 7u) threadgroup_barrier(mem_flags::mem_threadgroup);
      };
      run_pv32(0u, o0); run_pv32(1u, o1); run_pv32(2u, o2); run_pv32(3u, o3);
      run_pv32(4u, o4); run_pv32(5u, o5); run_pv32(6u, o6); run_pv32(7u, o7);
      if (k0 + 64u < k_end) threadgroup_barrier(mem_flags::mem_threadgroup);
      continue;
    }
    const uint ki = k0 + kr;
    uint koff = 0u;
    uchar kb = 0u;
    if (ki < n_a) { koff = ka_row[ki]; kb = 1u; }
    else if (ki < k_end) { koff = (start_b + (ki - n_a)) % a.swa_cap; kb = 2u; }
    device const bfloat* krow = (kb == 1u) ? (base_a + ulong(koff) * 576u)
                                           : (base_b + ulong(koff) * 576u);

    auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(tq0), decltype(tk0), float>();
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < s_acc.get_capacity(); ++i) s_acc[i] = 0.0f;

    auto load_kv64 = [&](uint slot, uint dim_off) {
      threadgroup bfloat* dst = sm.kv[slot] + kr * 64u + kc;
      if (kb != 0u) {
        device const uchar* src = reinterpret_cast<device const uchar*>(krow + dim_off + kc);
        *reinterpret_cast<threadgroup uint4*>(dst) = gl_load_u32x4(src);
        *reinterpret_cast<threadgroup uint4*>(dst + 8u) = gl_load_u32x4(src + 16u);
      } else {
        gl_nax_zero16(dst);
      }
    };
    load_q64(0u, 0u);
    load_kv64(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = 0u; b < 9u; ++b) {
      const uint cur = b & 1u, nxt = cur ^ 1u;
      if (b + 1u < 9u) { load_q64(nxt, b + 1u); load_kv64(nxt, (b + 1u) * 64u); }
      if (cur == 0u) op_qk.run(tq0, tk0, s_acc); else op_qk.run(tq1, tk1, s_acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < s_acc.get_capacity(); ++i) {
      if (s_acc.is_valid_element(i)) {
        auto idx = s_acc.get_multidimensional_index(i);
        sm.qsp.s[uint(idx[1]) * 64u + uint(idx[0])] = s_acc[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      const uint sr = tid >> 3, sc0 = (tid & 7u) << 3;
      float sv[8], lmax = -INFINITY;
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 8u; ++j) {
        const float v = ((sc0 + j) < nk) ? (sm.qsp.s[sr * 64u + sc0 + j] * a.scale) : -INFINITY;
        sv[j] = v; lmax = max(lmax, v);
      }
      lmax = max(lmax, simd_shuffle_xor(lmax, ushort(1u)));
      lmax = max(lmax, simd_shuffle_xor(lmax, ushort(2u)));
      lmax = max(lmax, simd_shuffle_xor(lmax, ushort(4u)));
      const float m_old = sm.m[sr], m_new = max(m_old, lmax);
      const float corr = (m_old == -INFINITY) ? 0.0f : precise::exp(m_old - m_new);
      float lsum = 0.0f; bfloat pv[8];
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 8u; ++j) {
        const float e = ((sc0 + j) < nk) ? precise::exp(sv[j] - m_new) : 0.0f;
        lsum += e; pv[j] = bfloat(e);
      }
      lsum += simd_shuffle_xor(lsum, ushort(1u));
      lsum += simd_shuffle_xor(lsum, ushort(2u));
      lsum += simd_shuffle_xor(lsum, ushort(4u));
      if ((tid & 7u) == 0u) { sm.m[sr] = m_new; sm.l[sr] = fma(sm.l[sr], corr, lsum); sm.corr[sr] = corr; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 8u; ++j) sm.qsp.p[sr * 64u + sc0 + j] = pv[j];
    }

    load_kv64(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k0 > k_begin) {
      _Pragma("clang loop unroll(full)") for (ushort i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) {
          const float cf = sm.corr[uint(o0.get_multidimensional_index(i)[1])];
          o0[i] *= cf; o1[i] *= cf; o2[i] *= cf; o3[i] *= cf;
          o4[i] *= cf; o5[i] *= cf; o6[i] *= cf; o7[i] *= cf;
        }
      }
    }

    using PvAccT = metal::remove_addrspace_t<decltype(o0)>;
    auto run_pv64 = [&](uint c_idx, thread PvAccT& acc) {
      const uint cur = c_idx & 1u, nxt = cur ^ 1u;
      if (c_idx < 7u) load_kv64(nxt, (c_idx + 1u) * 64u);
      if (cur == 0u) op_pv.run(tp, tv0, acc); else op_pv.run(tp, tv1, acc);
      if (c_idx < 7u) threadgroup_barrier(mem_flags::mem_threadgroup);
    };
    run_pv64(0u, o0); run_pv64(1u, o1); run_pv64(2u, o2); run_pv64(3u, o3);
    run_pv64(4u, o4); run_pv64(5u, o5); run_pv64(6u, o6); run_pv64(7u, o7);
    if (k0 + 64u < k_end) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if constexpr (SPLIT_K) {
    if (tid < 32u && h0 + tid < a.heads) {
      device float* po = out_f + ((ulong(r) * a.heads + h0 + tid) * tot_splits + s) * pstride;
      po[0] = sm.m[tid];
      po[1] = sm.l[tid];
    }
  }
  using OutAccT = metal::remove_addrspace_t<decltype(o0)>;
  auto store_o = [&](uint c_idx, const thread OutAccT& acc) {
    const uint c_off = c_idx * 64u;
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        auto idx = acc.get_multidimensional_index(i);
        const uint hi = uint(idx[1]), cc = c_off + uint(idx[0]);
        if (h0 + hi < a.heads) {
          if constexpr (SPLIT_K) {
            out_f[((ulong(r) * a.heads + h0 + hi) * tot_splits + s) * pstride + 2u + cc] = acc[i];
          } else if constexpr (DIRECT_BF_ROUND) {
            out_bf[(ulong(r) * a.heads + h0 + hi) * 512u + cc] =
                (sm.l[hi] > 0.0f) ? bfloat(precise::divide(acc[i], sm.l[hi])) : bfloat(0);
          } else {
            const float inv_l = (sm.l[hi] > 0.0f) ? (1.0f / sm.l[hi]) : 0.0f;
            out_bf[(ulong(r) * a.heads + h0 + hi) * 512u + cc] = bfloat(acc[i] * inv_l);
          }
        }
      }
    }
  };
  store_o(0u, o0); store_o(1u, o1); store_o(2u, o2); store_o(3u, o3);
  store_o(4u, o4); store_o(5u, o5); store_o(6u, o6); store_o(7u, o7);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void gl_nax_mla_attend_prefill_m32_bf16(
    device const bfloat* q_lat [[buffer(0)]], device const bfloat* q_rope [[buffer(1)]],
    device const NaxRowMeta* rows [[buffer(2)]], device const uint* keys_a [[buffer(3)]],
    device const uint* nkeys_a [[buffer(4)]], device const bfloat* cache_a [[buffer(5)]],
    device const bfloat* cache_b [[buffer(6)]], device bfloat* o_lat [[buffer(7)]],
    constant NaxMlaArgs& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup GlNaxMlaSmemM32K64 sm;
  gl_nax_mla_attend_m32_bf16_impl<false, false>(q_lat, q_rope, rows, keys_a, nkeys_a, cache_a, cache_b, o_lat, a, uint3(tg.x, tg.y, 0u), tid, sm);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void gl_nax_mla_attend_direct_m32_bf16(
    device const bfloat* q_lat [[buffer(0)]], device const bfloat* q_rope [[buffer(1)]],
    device const NaxRowMeta* rows [[buffer(2)]], device const uint* keys_a [[buffer(3)]],
    device const uint* nkeys_a [[buffer(4)]], device const bfloat* cache_a [[buffer(5)]],
    device const bfloat* cache_b [[buffer(6)]], device bfloat* o_lat [[buffer(7)]],
    constant NaxMlaArgs& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup GlNaxMlaSmemM32K64 sm;
  gl_nax_mla_attend_m32_bf16_impl<false, true>(q_lat, q_rope, rows, keys_a, nkeys_a, cache_a, cache_b, o_lat, a, uint3(tg.x, tg.y, 0u), tid, sm);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void gl_nax_mla_attend_sk_m32_bf16(
    device const bfloat* q_lat [[buffer(0)]], device const bfloat* q_rope [[buffer(1)]],
    device const NaxRowMeta* rows [[buffer(2)]], device const uint* keys_a [[buffer(3)]],
    device const uint* nkeys_a [[buffer(4)]], device const bfloat* cache_a [[buffer(5)]],
    device const bfloat* cache_b [[buffer(6)]], device float* partial [[buffer(7)]],
    constant NaxMlaArgs& a [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup GlNaxMlaSmemM32K64 sm;
  gl_nax_mla_attend_m32_bf16_impl<true, false, 16u>(q_lat, q_rope, rows, keys_a, nkeys_a, cache_a, cache_b, partial, a, tg, tid, sm);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void gl_nax_mla_attend_sk8_m32_bf16(
    device const bfloat* q_lat [[buffer(0)]], device const bfloat* q_rope [[buffer(1)]],
    device const NaxRowMeta* rows [[buffer(2)]], device const uint* keys_a [[buffer(3)]],
    device const uint* nkeys_a [[buffer(4)]], device const bfloat* cache_a [[buffer(5)]],
    device const bfloat* cache_b [[buffer(6)]], device float* partial [[buffer(7)]],
    constant NaxMlaArgs& a [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup GlNaxMlaSmemM32K64 sm;
  gl_nax_mla_attend_m32_bf16_impl<true, false, 8u>(q_lat, q_rope, rows, keys_a, nkeys_a, cache_a, cache_b, partial, a, tg, tid, sm);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void gl_nax_mla_attend_sk4_m32_bf16(
    device const bfloat* q_lat [[buffer(0)]], device const bfloat* q_rope [[buffer(1)]],
    device const NaxRowMeta* rows [[buffer(2)]], device const uint* keys_a [[buffer(3)]],
    device const uint* nkeys_a [[buffer(4)]], device const bfloat* cache_a [[buffer(5)]],
    device const bfloat* cache_b [[buffer(6)]], device float* partial [[buffer(7)]],
    constant NaxMlaArgs& a [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup GlNaxMlaSmemM32K64 sm;
  gl_nax_mla_attend_m32_bf16_impl<true, false, 4u>(q_lat, q_rope, rows, keys_a, nkeys_a, cache_a, cache_b, partial, a, tg, tid, sm);
}

// Single-TG 64-head K=64 (256 thr, 8 SGs, 24.75 KB SRAM) Metal 4 NAX Flash-MLA BF16 prefill:
// Halves KV DRAM gathers vs m32 and reads Q from device tensor (zero Q SRAM reloads, 1.33x faster on M5 Ultra).
struct GlNaxMlaSmemM64K64 {
  alignas(16) union {
    struct {
      alignas(16) bfloat kv[2][64 * 64];
      alignas(16) bfloat p[64 * 64];
    } mm;
    alignas(16) float s[64 * 64];
  } u;
  float m[64], l[64], corr[64];
};

[[kernel, max_total_threads_per_threadgroup(256)]] void gl_nax_mla_attend_prefill_m64_bf16(
    device const bfloat* q_lat [[buffer(0)]], device const bfloat* q_rope [[buffer(1)]],
    device const NaxRowMeta* rows [[buffer(2)]], device const uint* keys_a [[buffer(3)]],
    device const uint* nkeys_a [[buffer(4)]], device const bfloat* cache_a [[buffer(5)]],
    device const bfloat* cache_b [[buffer(6)]], device bfloat* out_bf [[buffer(7)]],
    constant NaxMlaArgs& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  threadgroup GlNaxMlaSmemM64K64 sm;
  const uint h0 = tg.x * 64u, r = tg.y;
  if (h0 + 64u > a.heads || r >= a.rows) return;
  const NaxRowMeta rm = rows[r];
  const uint n_a = nkeys_a[r];
  const uint n_b = a.is_dual ? min(rm.seq_pos + 1u, a.swa_window) : 0u;
  const uint n_tot = n_a + n_b;
  if (n_tot == 0u) {
    for (uint idx = tid; idx < 64u * 512u; idx += 256u) {
      const uint hi = idx >> 9, c = idx & 511u;
      out_bf[(ulong(r) * a.heads + h0 + hi) * 512u + c] = bfloat(0);
    }
    return;
  }
  const uint start_b = (rm.seq_pos + 1u > a.swa_window) ? (rm.seq_pos + 1u - a.swa_window) : 0u;
  device const bfloat* base_a = cache_a + ulong(rm.slot) * a.max_ctx * 576u;
  device const bfloat* base_b = cache_b + ulong(rm.slot) * a.swa_cap * 576u;
  device const uint* ka_row = keys_a + ulong(r) * a.topk;
  if (tid < 64u) { sm.m[tid] = -INFINITY; sm.l[tid] = 0.0f; sm.corr[tid] = 1.0f; }

  device bfloat* ql_base = const_cast<device bfloat*>(q_lat + (ulong(r) * a.heads + h0) * 512u);
  device bfloat* qr_base = const_cast<device bfloat*>(q_rope + (ulong(r) * a.heads + h0) * 64u);
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tql(ql_base, dextents<int32_t, 2>(512, 64));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tqr(qr_base, dextents<int32_t, 2>(64, 64));
  auto q0_s = tql.slice(0, 0);
  auto qr_s = tqr.slice(0, 0);

  constexpr auto qk_desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroups<8>> op_qk;
  constexpr auto pv_desc = matmul2d_descriptor(64, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<pv_desc, execution_simdgroups<8>> op_pv;

  tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline> tk0(sm.u.mm.kv[0], extents<int32_t, 64, 64>());
  tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline> tk1(sm.u.mm.kv[1], extents<int32_t, 64, 64>());
  tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline> tp(sm.u.mm.p, extents<int32_t, 64, 64>());
  tensor<threadgroup float, extents<int32_t, 64, 64>, tensor_inline> ts(sm.u.s, extents<int32_t, 64, 64>());

  auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tk0), float>();
  auto o1 = op_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tk0), float>();
  auto o2 = op_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tk0), float>();
  auto o3 = op_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tk0), float>();
  auto o4 = op_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tk0), float>();
  auto o5 = op_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tk0), float>();
  auto o6 = op_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tk0), float>();
  auto o7 = op_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tk0), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < o0.get_capacity(); ++i) {
    o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f;
    o4[i] = 0.0f; o5[i] = 0.0f; o6[i] = 0.0f; o7[i] = 0.0f;
  }

  const uint kr = tid >> 2, kc = (tid & 3u) << 4;

  for (uint k0 = 0u; k0 < n_tot; k0 += 64u) {
    const uint nk = min(64u, n_tot - k0);
    const uint ki = k0 + kr;
    uint koff = 0u;
    uchar kb = 0u;
    if (ki < n_a) { koff = ka_row[ki]; kb = 1u; }
    else if (ki < n_tot) { koff = (start_b + (ki - n_a)) % a.swa_cap; kb = 2u; }
    device const bfloat* krow = (kb == 1u) ? (base_a + ulong(koff) * 576u) : (base_b + ulong(koff) * 576u);

    auto load_kv64 = [&](uint slot, uint dim_off) {
      threadgroup bfloat* dst = sm.u.mm.kv[slot] + kr * 64u + kc;
      if (kb != 0u) {
        device const uchar* src = reinterpret_cast<device const uchar*>(krow + dim_off + kc);
        *reinterpret_cast<threadgroup uint4*>(dst) = gl_load_u32x4(src);
        *reinterpret_cast<threadgroup uint4*>(dst + 8u) = gl_load_u32x4(src + 16u);
      } else {
        *reinterpret_cast<threadgroup uint4*>(dst) = uint4(0u);
        *reinterpret_cast<threadgroup uint4*>(dst + 8u) = uint4(0u);
      }
    };

    auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(q0_s), decltype(tk0), float>();
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < s_acc.get_capacity(); ++i) s_acc[i] = 0.0f;

    load_kv64(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = 0u; b < 9u; ++b) {
      const uint cur = b & 1u, nxt = cur ^ 1u;
      if (b + 1u < 9u) load_kv64(nxt, (b + 1u) * 64u);
      if (b < 8u) {
        auto qb = tql.slice(int(b * 64u), 0);
        if (cur == 0u) op_qk.run(qb, tk0, s_acc); else op_qk.run(qb, tk1, s_acc);
      } else {
        if (cur == 0u) op_qk.run(qr_s, tk0, s_acc); else op_qk.run(qr_s, tk1, s_acc);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    s_acc.store(ts);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      const uint sr0 = tid >> 3, sc0 = (tid & 7u) << 3;
      bfloat pv0[8], pv1[8];
      _Pragma("clang loop unroll(full)") for (uint pass = 0u; pass < 2u; ++pass) {
        const uint sr = sr0 + pass * 32u;
        float sv[8], lmax = -INFINITY;
        _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 8u; ++j) {
          const float v = ((sc0 + j) < nk) ? (sm.u.s[sr * 64u + sc0 + j] * a.scale) : -INFINITY;
          sv[j] = v; lmax = max(lmax, v);
        }
        lmax = max(lmax, simd_shuffle_xor(lmax, ushort(1u)));
        lmax = max(lmax, simd_shuffle_xor(lmax, ushort(2u)));
        lmax = max(lmax, simd_shuffle_xor(lmax, ushort(4u)));
        const float m_old = sm.m[sr], m_new = max(m_old, lmax);
        const float corr = (m_old == -INFINITY) ? 0.0f : precise::exp(m_old - m_new);
        float lsum = 0.0f;
        _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 8u; ++j) {
          const float e = ((sc0 + j) < nk) ? precise::exp(sv[j] - m_new) : 0.0f;
          lsum += e;
          if (pass == 0u) pv0[j] = bfloat(e); else pv1[j] = bfloat(e);
        }
        lsum += simd_shuffle_xor(lsum, ushort(1u));
        lsum += simd_shuffle_xor(lsum, ushort(2u));
        lsum += simd_shuffle_xor(lsum, ushort(4u));
        if ((tid & 7u) == 0u) { sm.m[sr] = m_new; sm.l[sr] = fma(sm.l[sr], corr, lsum); sm.corr[sr] = corr; }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 8u; ++j) {
        sm.u.mm.p[sr0 * 64u + sc0 + j] = pv0[j];
        sm.u.mm.p[(sr0 + 32u) * 64u + sc0 + j] = pv1[j];
      }
    }

    load_kv64(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k0 > 0u) {
      _Pragma("clang loop unroll(full)") for (ushort i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) {
          const float cf = sm.corr[uint(o0.get_multidimensional_index(i)[1])];
          o0[i] *= cf; o1[i] *= cf; o2[i] *= cf; o3[i] *= cf;
          o4[i] *= cf; o5[i] *= cf; o6[i] *= cf; o7[i] *= cf;
        }
      }
    }

    using PvAccT = metal::remove_addrspace_t<decltype(o0)>;
    auto run_pv64 = [&](uint c_idx, thread PvAccT& acc) {
      const uint cur = c_idx & 1u, nxt = cur ^ 1u;
      if (c_idx < 7u) load_kv64(nxt, (c_idx + 1u) * 64u);
      if (cur == 0u) op_pv.run(tp, tk0, acc); else op_pv.run(tp, tk1, acc);
      if (c_idx < 7u) threadgroup_barrier(mem_flags::mem_threadgroup);
    };
    run_pv64(0u, o0); run_pv64(1u, o1); run_pv64(2u, o2); run_pv64(3u, o3);
    run_pv64(4u, o4); run_pv64(5u, o5); run_pv64(6u, o6); run_pv64(7u, o7);
    if (k0 + 64u < n_tot) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid < 64u) sm.corr[tid] = (sm.l[tid] > 0.0f) ? (1.0f / sm.l[tid]) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto obf = op_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tk0), bfloat>();
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ty(
      out_bf + (ulong(r) * a.heads + h0) * 512u, dextents<int32_t, 2>(512, 64));
  using OutAccT = metal::remove_addrspace_t<decltype(o0)>;
  auto store_o = [&](uint c_idx, const thread OutAccT& acc) {
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
      obf[i] = acc.is_valid_element(i) ? bfloat(acc[i] * sm.corr[uint(acc.get_multidimensional_index(i)[1])]) : bfloat(0);
    }
    auto y_slice = ty.slice(int(c_idx * 64u), 0);
    obf.store(y_slice);
  };
  store_o(0u, o0); store_o(1u, o1); store_o(2u, o2); store_o(3u, o3);
  store_o(4u, o4); store_o(5u, o5); store_o(6u, o6); store_o(7u, o7);
}

// 32-head/TG K=64 D-split-2 (256 cols/TG -> 4 accumulators o0..o3 = 32 fp32/thr, ZERO register spills, 8 TGs/row,
// n_act=min(8, blocks) -> 2x smaller mla_partial L2-resident + 32-key fast half-tile when nk<=32)!
template <bool SPLIT_K, bool DIRECT_BF_ROUND = false, uint MAX_SPLITS = 8u>
inline void gl_nax_mla_attend_m32_d2_bf16_impl(
    device const bfloat* q_lat, device const bfloat* q_rope,
    device const NaxRowMeta* rows, device const uint* keys_a,
    device const uint* nkeys_a, device const bfloat* cache_a,
    device const bfloat* cache_b, device void* out_raw,
    constant NaxMlaArgs& a, uint3 tg, uint tid, threadgroup GlNaxMlaSmemM32K64& sm) {
  using namespace mpp::tensor_ops;
  device float* out_f = reinterpret_cast<device float*>(out_raw);
  device bfloat* out_bf = reinterpret_cast<device bfloat*>(out_raw);
  const uint h0 = (tg.x >> 1) * 32u;
  const uint d_half = tg.x & 1u;
  const uint d_base = d_half * 256u;
  const uint s = SPLIT_K ? tg.y : 0u;
  const uint r = SPLIT_K ? tg.z : tg.y;
  if (h0 >= a.heads || r >= a.rows) return;
  const NaxRowMeta rm = rows[r];
  const uint n_a = nkeys_a[r];
  const uint n_b = a.is_dual ? min(rm.seq_pos + 1u, a.swa_window) : 0u;
  const uint n_tot = n_a + n_b;
  const uint pstride = 514u;
  const uint tot_splits = 17u;
  uint k_begin = 0u, k_end = n_tot;
  if (SPLIT_K) {
    const uint blocks = (n_tot + 63u) >> 6;
    const uint n_act = min(MAX_SPLITS, blocks);
    if (s >= n_act) {
      if (d_half == 0u && tid < 32u && h0 + tid < a.heads) {
        device float* po = out_f + ((ulong(r) * a.heads + h0 + tid) * tot_splits + s) * pstride;
        po[0] = -INFINITY;
        po[1] = 0.0f;
      }
      return;
    }
    const uint b0 = (blocks * s) / n_act;
    const uint b1 = (blocks * (s + 1u)) / n_act;
    k_begin = b0 << 6;
    k_end = min(b1 << 6, n_tot);
  } else if (n_tot == 0u) {
    for (uint idx = tid; idx < 32u * 256u; idx += 256u) {
      const uint hi = idx >> 8, c = d_base + (idx & 255u);
      if (h0 + hi < a.heads) out_bf[(ulong(r) * a.heads + h0 + hi) * 512u + c] = bfloat(0);
    }
    return;
  }
  const uint start_b = (rm.seq_pos + 1u > a.swa_window) ? (rm.seq_pos + 1u - a.swa_window) : 0u;
  device const bfloat* base_a = cache_a + ulong(rm.slot) * a.max_ctx * 576u;
  device const bfloat* base_b = cache_b + ulong(rm.slot) * a.swa_cap * 576u;
  device const uint* ka_row = keys_a + ulong(r) * a.topk;

  if (tid < 32u) { sm.m[tid] = -INFINITY; sm.l[tid] = 0.0f; sm.corr[tid] = 1.0f; }
  const uint qr = tid >> 3, qc = (tid & 7u) << 3;
  const bool hlive = (h0 + qr) < a.heads;
  device const bfloat* ql_src = q_lat + (ulong(r) * a.heads + (hlive ? (h0 + qr) : 0u)) * 512u;
  device const bfloat* qr_src = q_rope + (ulong(r) * a.heads + (hlive ? (h0 + qr) : 0u)) * 64u;

  constexpr auto qk_desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroups<8>> op_qk;
  constexpr auto qk32_desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk32_desc, execution_simdgroups<8>> op_qk32;
  constexpr auto pv_desc = matmul2d_descriptor(32, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<pv_desc, execution_simdgroups<8>> op_pv;
  constexpr auto pv32_desc = matmul2d_descriptor(32, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<pv32_desc, execution_simdgroups<8>> op_pv32;

  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tq0(sm.qsp.q[0], dextents<int32_t, 2>(64, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tq1(sm.qsp.q[1], dextents<int32_t, 2>(64, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tk0(sm.kv[0], dextents<int32_t, 2>(64, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tk1(sm.kv[1], dextents<int32_t, 2>(64, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tk32_0(sm.kv[0], dextents<int32_t, 2>(64, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tk32_1(sm.kv[1], dextents<int32_t, 2>(64, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tp(sm.qsp.p, dextents<int32_t, 2>(64, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tp32(sm.qsp.p, dextents<int32_t, 2>(32, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tv0(sm.kv[0], dextents<int32_t, 2>(64, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tv1(sm.kv[1], dextents<int32_t, 2>(64, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tv32_0(sm.kv[0], dextents<int32_t, 2>(64, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tv32_1(sm.kv[1], dextents<int32_t, 2>(64, 32));

  auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
  auto o1 = op_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
  auto o2 = op_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
  auto o3 = op_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < o0.get_capacity(); ++i) {
    o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f;
  }

  auto load_q64 = [&](uint slot, uint blk) {
    threadgroup bfloat* dst = sm.qsp.q[slot] + qr * 64u + qc;
    if (hlive) {
      device const bfloat* src = (blk < 8u) ? (ql_src + blk * 64u + qc) : (qr_src + qc);
      *reinterpret_cast<threadgroup uint4*>(dst) = gl_load_u32x4(reinterpret_cast<device const uchar*>(src));
    } else {
      *reinterpret_cast<threadgroup uint4*>(dst) = uint4(0u);
    }
  };

  const uint kr = tid >> 2, kc = (tid & 3u) << 4;
  const uint kr32 = tid >> 3, kc32 = (tid & 7u) << 3;
  for (uint k0 = k_begin; k0 < k_end; k0 += 64u) {
    const uint nk = min(64u, k_end - k0);
    if (nk <= 32u) {
      const uint ki = k0 + kr32;
      uint koff = 0u; uchar kb = 0u;
      if (ki < n_a) { koff = ka_row[ki]; kb = 1u; }
      else if (ki < k_end) { koff = (start_b + (ki - n_a)) % a.swa_cap; kb = 2u; }
      if ((tid & 7u) == 0u) { sm.koff[kr32] = koff; sm.kbank[kr32] = kb; }
      device const bfloat* krow = (kb == 1u) ? (base_a + ulong(koff) * 576u) : (base_b + ulong(koff) * 576u);
      auto load_kv32 = [&](uint slot, uint dim_off) {
        threadgroup bfloat* dst = sm.kv[slot] + kr32 * 64u + kc32;
        if (kb != 0u) {
          *reinterpret_cast<threadgroup uint4*>(dst) = gl_load_u32x4(reinterpret_cast<device const uchar*>(krow + dim_off + kc32));
        } else {
          *reinterpret_cast<threadgroup uint4*>(dst) = uint4(0u);
        }
      };
      auto s32 = op_qk32.template get_destination_cooperative_tensor<decltype(tq0), decltype(tk32_0), float>();
      _Pragma("clang loop unroll(full)") for (ushort i = 0; i < s32.get_capacity(); ++i) s32[i] = 0.0f;
      load_q64(0u, 0u);
      load_kv32(0u, 0u);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint b = 0u; b < 9u; ++b) {
        const uint cur = b & 1u, nxt = cur ^ 1u;
        if (b + 1u < 9u) { load_q64(nxt, b + 1u); load_kv32(nxt, (b + 1u) * 64u); }
        if (cur == 0u) op_qk32.run(tq0, tk32_0, s32); else op_qk32.run(tq1, tk32_1, s32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      _Pragma("clang loop unroll(full)") for (ushort i = 0; i < s32.get_capacity(); ++i) {
        if (s32.is_valid_element(i)) {
          auto idx = s32.get_multidimensional_index(i);
          sm.qsp.s[uint(idx[1]) * 32u + uint(idx[0])] = s32[i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      {
        const uint sr = tid >> 3, sc0 = (tid & 7u) << 2;
        float sv[4], lmax = -INFINITY;
        _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
          const float v = ((sc0 + j) < nk) ? (sm.qsp.s[sr * 32u + sc0 + j] * a.scale) : -INFINITY;
          sv[j] = v; lmax = max(lmax, v);
        }
        lmax = max(lmax, simd_shuffle_xor(lmax, ushort(1u)));
        lmax = max(lmax, simd_shuffle_xor(lmax, ushort(2u)));
        lmax = max(lmax, simd_shuffle_xor(lmax, ushort(4u)));
        const float m_old = sm.m[sr], m_new = max(m_old, lmax);
        const float corr = (m_old == -INFINITY) ? 0.0f : precise::exp(m_old - m_new);
        float lsum = 0.0f; bfloat pv[4];
        _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
          const float e = ((sc0 + j) < nk) ? precise::exp(sv[j] - m_new) : 0.0f;
          lsum += e; pv[j] = bfloat(e);
        }
        lsum += simd_shuffle_xor(lsum, ushort(1u));
        lsum += simd_shuffle_xor(lsum, ushort(2u));
        lsum += simd_shuffle_xor(lsum, ushort(4u));
        if ((tid & 7u) == 0u) { sm.m[sr] = m_new; sm.l[sr] = fma(sm.l[sr], corr, lsum); sm.corr[sr] = corr; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) sm.qsp.p[sr * 32u + sc0 + j] = pv[j];
      }
      load_kv32(0u, d_base);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (k0 > k_begin) {
        _Pragma("clang loop unroll(full)") for (ushort i = 0; i < o0.get_capacity(); ++i) {
          if (o0.is_valid_element(i)) {
            const float cf = sm.corr[uint(o0.get_multidimensional_index(i)[1])];
            o0[i] *= cf; o1[i] *= cf; o2[i] *= cf; o3[i] *= cf;
          }
        }
      }
      using PvAccT = metal::remove_addrspace_t<decltype(o0)>;
      auto run_pv32 = [&](uint c_idx, thread PvAccT& acc) {
        const uint cur = c_idx & 1u, nxt = cur ^ 1u;
        if (c_idx < 3u) load_kv32(nxt, d_base + (c_idx + 1u) * 64u);
        if (cur == 0u) op_pv32.run(tp32, tv32_0, acc); else op_pv32.run(tp32, tv32_1, acc);
        if (c_idx < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
      };
      run_pv32(0u, o0); run_pv32(1u, o1); run_pv32(2u, o2); run_pv32(3u, o3);
      if (k0 + 64u < k_end) threadgroup_barrier(mem_flags::mem_threadgroup);
      continue;
    }

    const uint ki = k0 + kr;
    uint koff = 0u; uchar kb = 0u;
    if (ki < n_a) { koff = ka_row[ki]; kb = 1u; }
    else if (ki < k_end) { koff = (start_b + (ki - n_a)) % a.swa_cap; kb = 2u; }
    if ((tid & 3u) == 0u) { sm.koff[kr] = koff; sm.kbank[kr] = kb; }
    device const bfloat* krow = (kb == 1u) ? (base_a + ulong(koff) * 576u) : (base_b + ulong(koff) * 576u);
    auto load_kv64 = [&](uint slot, uint dim_off) {
      threadgroup bfloat* dst = sm.kv[slot] + kr * 64u + kc;
      if (kb != 0u) {
        device const uchar* src = reinterpret_cast<device const uchar*>(krow + dim_off + kc);
        *reinterpret_cast<threadgroup uint4*>(dst) = gl_load_u32x4(src);
        *reinterpret_cast<threadgroup uint4*>(dst + 8u) = gl_load_u32x4(src + 16u);
      } else gl_nax_zero16(dst);
    };

    auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(tq0), decltype(tk0), float>();
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < s_acc.get_capacity(); ++i) s_acc[i] = 0.0f;
    load_q64(0u, 0u);
    load_kv64(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = 0u; b < 9u; ++b) {
      const uint cur = b & 1u, nxt = cur ^ 1u;
      if (b + 1u < 9u) { load_q64(nxt, b + 1u); load_kv64(nxt, (b + 1u) * 64u); }
      if (cur == 0u) op_qk.run(tq0, tk0, s_acc); else op_qk.run(tq1, tk1, s_acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < s_acc.get_capacity(); ++i) {
      if (s_acc.is_valid_element(i)) {
        auto idx = s_acc.get_multidimensional_index(i);
        sm.qsp.s[uint(idx[1]) * 64u + uint(idx[0])] = s_acc[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      const uint sr = tid >> 3, sc0 = (tid & 7u) << 3;
      float sv[8], lmax = -INFINITY;
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 8u; ++j) {
        const float v = ((sc0 + j) < nk) ? (sm.qsp.s[sr * 64u + sc0 + j] * a.scale) : -INFINITY;
        sv[j] = v; lmax = max(lmax, v);
      }
      lmax = max(lmax, simd_shuffle_xor(lmax, ushort(1u)));
      lmax = max(lmax, simd_shuffle_xor(lmax, ushort(2u)));
      lmax = max(lmax, simd_shuffle_xor(lmax, ushort(4u)));
      const float m_old = sm.m[sr], m_new = max(m_old, lmax);
      const float corr = (m_old == -INFINITY) ? 0.0f : precise::exp(m_old - m_new);
      float lsum = 0.0f; bfloat pv[8];
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 8u; ++j) {
        const float e = ((sc0 + j) < nk) ? precise::exp(sv[j] - m_new) : 0.0f;
        lsum += e; pv[j] = bfloat(e);
      }
      lsum += simd_shuffle_xor(lsum, ushort(1u));
      lsum += simd_shuffle_xor(lsum, ushort(2u));
      lsum += simd_shuffle_xor(lsum, ushort(4u));
      if ((tid & 7u) == 0u) { sm.m[sr] = m_new; sm.l[sr] = fma(sm.l[sr], corr, lsum); sm.corr[sr] = corr; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 8u; ++j) sm.qsp.p[sr * 64u + sc0 + j] = pv[j];
    }

    load_kv64(0u, d_base);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 > k_begin) {
      _Pragma("clang loop unroll(full)") for (ushort i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) {
          const float cf = sm.corr[uint(o0.get_multidimensional_index(i)[1])];
          o0[i] *= cf; o1[i] *= cf; o2[i] *= cf; o3[i] *= cf;
        }
      }
    }
    using PvAccT = metal::remove_addrspace_t<decltype(o0)>;
    auto run_pv64 = [&](uint c_idx, thread PvAccT& acc) {
      const uint cur = c_idx & 1u, nxt = cur ^ 1u;
      if (c_idx < 3u) load_kv64(nxt, d_base + (c_idx + 1u) * 64u);
      if (cur == 0u) op_pv.run(tp, tv0, acc); else op_pv.run(tp, tv1, acc);
      if (c_idx < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
    };
    run_pv64(0u, o0); run_pv64(1u, o1); run_pv64(2u, o2); run_pv64(3u, o3);
    if (k0 + 64u < k_end) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (SPLIT_K && d_half == 0u) {
    if (tid < 32u && h0 + tid < a.heads) {
      device float* po = out_f + ((ulong(r) * a.heads + h0 + tid) * tot_splits + s) * pstride;
      po[0] = sm.m[tid];
      po[1] = sm.l[tid];
    }
  }
  using OutAccT = metal::remove_addrspace_t<decltype(o0)>;
  auto store_o = [&](uint c_idx, const thread OutAccT& acc) {
    const uint c_off = d_base + c_idx * 64u;
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        auto idx = acc.get_multidimensional_index(i);
        const uint hi = uint(idx[1]), cc = c_off + uint(idx[0]);
        if (h0 + hi < a.heads) {
          if (SPLIT_K) {
            out_f[((ulong(r) * a.heads + h0 + hi) * tot_splits + s) * pstride + 2u + cc] = acc[i];
          } else if (DIRECT_BF_ROUND) {
            out_bf[(ulong(r) * a.heads + h0 + hi) * 512u + cc] =
                (sm.l[hi] > 0.0f) ? bfloat(precise::divide(acc[i], sm.l[hi])) : bfloat(0);
          } else {
            const float inv_l = (sm.l[hi] > 0.0f) ? (1.0f / sm.l[hi]) : 0.0f;
            out_bf[(ulong(r) * a.heads + h0 + hi) * 512u + cc] = bfloat(acc[i] * inv_l);
          }
        }
      }
    }
  };
  store_o(0u, o0); store_o(1u, o1); store_o(2u, o2); store_o(3u, o3);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void gl_nax_mla_attend_direct_m32_d2_bf16(
    device const bfloat* q_lat [[buffer(0)]], device const bfloat* q_rope [[buffer(1)]],
    device const NaxRowMeta* rows [[buffer(2)]], device const uint* keys_a [[buffer(3)]],
    device const uint* nkeys_a [[buffer(4)]], device const bfloat* cache_a [[buffer(5)]],
    device const bfloat* cache_b [[buffer(6)]], device bfloat* o_lat [[buffer(7)]],
    constant NaxMlaArgs& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup GlNaxMlaSmemM32K64 sm;
  gl_nax_mla_attend_m32_d2_bf16_impl<false, true, 16u>(q_lat, q_rope, rows, keys_a, nkeys_a, cache_a, cache_b, o_lat, a, uint3(tg.x, tg.y, 0u), tid, sm);
}

// 8x32x32 double-buffered Metal 4 NAX BF16 linear (0-ULP row-invariant across rows=1..16 via tg.y = ceil(rows/8)).
// When k_splits > 1 (`gl_nax_linear_bf16_sk_m8`), writes FP32 partials [k_splits, rows, N] across grid.z = k_splits
// to saturate all 80 M5 Ultra GPU cores on narrow-N projections (router N=256, kv_a N=576, indexer wk N=128).
template <bool WRITE_PARTIAL>
inline void gl_nax_linear_bf16_m8_impl(
    device const bfloat* X, device const bfloat* W, device void* Y_raw, constant NaxLinearArgs& a,
    uint3 tg, uint tid, threadgroup bfloat (*sm_x)[8 * 32], threadgroup bfloat (*sm_w)[32 * 32]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 32u, r0 = tg.y * 8u;
  if (n0 >= a.N || r0 >= a.rows) return;
  const uint k_splits = WRITE_PARTIAL ? max(a.pad0, 1u) : 1u;
  const uint ks = WRITE_PARTIAL ? tg.z : 0u;
  if (ks >= k_splits) return;
  const uint groups = a.K >> 5;
  const uint g0 = (groups * ks) / k_splits;
  const uint g1 = (groups * (ks + 1u)) / k_splits;

  constexpr auto desc = matmul2d_descriptor(8, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx0(sm_x[0], dextents<int32_t, 2>(32, 8));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx1(sm_x[1], dextents<int32_t, 2>(32, 8));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw0(sm_w[0], dextents<int32_t, 2>(32, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw1(sm_w[1], dextents<int32_t, 2>(32, 32));
  auto tot = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tw0), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  const uint wrow = tid >> 2, wcol = (tid & 3u) << 3;
  const bool wlive = (n0 + wrow) < a.N;
  device const uchar* Wt = reinterpret_cast<device const uchar*>(
      W + ulong(min(n0 + wrow, a.N - 1u)) * a.K + wcol);
  const bool xlane = (tid < 32u);
  const uint xr = tid >> 2, xc = (tid & 3u) << 3;
  const bool xlive = xlane && ((r0 + xr) < a.rows);
  device const uchar* Xt = xlive
      ? reinterpret_cast<device const uchar*>(X + ulong(r0 + xr) * a.x_stride + xc)
      : nullptr;

  if (g0 < g1) {
    *reinterpret_cast<threadgroup uint4*>(sm_w[0] + wrow * 32u + wcol) =
        wlive ? gl_load_u32x4(Wt + ulong(g0) * 64u) : uint4(0u);
    if (xlane) {
      *reinterpret_cast<threadgroup uint4*>(sm_x[0] + xr * 32u + xc) =
          xlive ? gl_load_u32x4(Xt + ulong(g0) * 64u) : uint4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cur = 0u;
    for (uint g = g0; g < g1; ++g) {
      const bool more = (g + 1u) < g1;
      uint4 nw = uint4(0u), nx = uint4(0u);
      if (more) {
        if (wlive) nw = gl_load_u32x4(Wt + ulong(g + 1u) * 64u);
        if (xlive) nx = gl_load_u32x4(Xt + ulong(g + 1u) * 64u);
      }
      if (cur == 0u) op.run(tx0, tw0, tot); else op.run(tx1, tw1, tot);
      if (more) {
        const uint nxt = cur ^ 1u;
        *reinterpret_cast<threadgroup uint4*>(sm_w[nxt] + wrow * 32u + wcol) = nw;
        if (xlane) *reinterpret_cast<threadgroup uint4*>(sm_x[nxt] + xr * 32u + xc) = nx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cur = nxt;
      }
    }
  }

  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      const uint rr = r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr < a.rows && cc < a.N) {
        if constexpr (WRITE_PARTIAL) {
          reinterpret_cast<device float*>(Y_raw)[(ulong(ks) * a.rows + rr) * a.N + cc] = tot[i];
        } else {
          reinterpret_cast<device bfloat*>(Y_raw)[ulong(rr) * a.y_stride + cc] = bfloat(tot[i]);
        }
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_linear_bf16_m8(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]], constant NaxLinearArgs& a [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat sm_x[2][8 * 32];
  alignas(16) threadgroup bfloat sm_w[2][32 * 32];
  gl_nax_linear_bf16_m8_impl<false>(X, W, Y, a, tg, tid, sm_x, sm_w);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_linear_bf16_sk_m8(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* P [[buffer(2)]], constant NaxLinearArgs& a [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat sm_x[2][8 * 32];
  alignas(16) threadgroup bfloat sm_w[2][32 * 32];
  gl_nax_linear_bf16_m8_impl<true>(X, W, P, a, tg, tid, sm_x, sm_w);
}

// 4-SG in-TG split-K 8x16x32 ping-ponged Metal 4 NAX BF16 linear -> transposed FP32 [rows, N, k_splits].
// 0 TG barriers in K-loop, 12 KB TG SRAM (2x occupancy); enables single float4 load in route_bucket_sk4!
// Grid: (ceil(N/16), ceil(rows/8), k_splits), tg: 128.
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_linear_bf16_sk4_m8(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* P [[buffer(2)]], constant NaxLinearArgs& a [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 16u, r0 = tg.y * 8u, ks = tg.z;
  const uint k_splits = max(a.pad0, 1u);
  if (n0 >= a.N || r0 >= a.rows || ks >= k_splits) return;
  const uint groups = a.K >> 5;
  const uint outer0 = (groups * ks) / k_splits;
  const uint outer1 = (groups * (ks + 1u)) / k_splits;
  const uint outer_n = outer1 - outer0;
  const uint g0 = outer0 + (outer_n * sg) / 4u;
  const uint g1 = outer0 + (outer_n * (sg + 1u)) / 4u;

  alignas(16) threadgroup union {
    struct {
      alignas(16) bfloat w[4][2][16 * 32];
      alignas(16) bfloat x[4][2][8 * 32];
    } s;
    float part[4][128];
  } u;

  constexpr auto desc = matmul2d_descriptor(8, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx0(u.s.x[sg][0], dextents<int32_t, 2>(32, 8));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx1(u.s.x[sg][1], dextents<int32_t, 2>(32, 8));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw0(u.s.w[sg][0], dextents<int32_t, 2>(32, 16));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw1(u.s.w[sg][1], dextents<int32_t, 2>(32, 16));
  auto tot = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tw0), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  // 32 lanes: W [16, 32] = 512 bf16 = 16 bf16/lane = 2 uint4/lane; X [8, 32] = 256 bf16 = 8 bf16/lane = 1 uint4/lane.
  const uint wrow = lane >> 1, wcol = (lane & 1u) << 4;
  const bool wlive = (n0 + wrow) < a.N;
  device const uchar* Wt = reinterpret_cast<device const uchar*>(
      W + ulong(min(n0 + wrow, a.N - 1u)) * a.K + wcol);
  const uint xr = lane >> 2, xc = (lane & 3u) << 3;
  const bool xlive = (r0 + xr) < a.rows;
  device const uchar* Xt = xlive
      ? reinterpret_cast<device const uchar*>(X + ulong(r0 + xr) * a.x_stride + xc)
      : nullptr;

  if (g0 < g1) {
    if (wlive) {
      device const uchar* wp = Wt + ulong(g0) * 64u;
      *reinterpret_cast<threadgroup uint4*>(u.s.w[sg][0] + wrow * 32u + wcol) = gl_load_u32x4(wp);
      *reinterpret_cast<threadgroup uint4*>(u.s.w[sg][0] + wrow * 32u + wcol + 8u) = gl_load_u32x4(wp + 16u);
    } else gl_nax_zero16(u.s.w[sg][0] + wrow * 32u + wcol);
    *reinterpret_cast<threadgroup uint4*>(u.s.x[sg][0] + xr * 32u + xc) =
        xlive ? gl_load_u32x4(Xt + ulong(g0) * 64u) : uint4(0u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint cur = 0u;
    for (uint g = g0; g < g1; ++g) {
      const bool more = (g + 1u) < g1;
      uint4 nw0 = uint4(0u), nw1 = uint4(0u), nx = uint4(0u);
      if (more) {
        if (wlive) {
          device const uchar* wp = Wt + ulong(g + 1u) * 64u;
          nw0 = gl_load_u32x4(wp);
          nw1 = gl_load_u32x4(wp + 16u);
        }
        if (xlive) nx = gl_load_u32x4(Xt + ulong(g + 1u) * 64u);
      }
      if (cur == 0u) op.run(tx0, tw0, tot); else op.run(tx1, tw1, tot);
      if (more) {
        const uint nxt = cur ^ 1u;
        *reinterpret_cast<threadgroup uint4*>(u.s.w[sg][nxt] + wrow * 32u + wcol) = nw0;
        *reinterpret_cast<threadgroup uint4*>(u.s.w[sg][nxt] + wrow * 32u + wcol + 8u) = nw1;
        *reinterpret_cast<threadgroup uint4*>(u.s.x[sg][nxt] + xr * 32u + xc) = nx;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        cur = nxt;
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      const auto idx = tot.get_multidimensional_index(i);
      u.part[sg][uint(idx[1]) * 16u + uint(idx[0])] = tot[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint idx = sg * 32u + lane;
  const uint rr = r0 + (idx >> 4), cc = n0 + (idx & 15u);
  if (rr < a.rows && cc < a.N) {
    const float sum = (u.part[0][idx] + u.part[1][idx]) + (u.part[2][idx] + u.part[3][idx]);
    P[(ulong(rr) * a.N + cc) * k_splits + ks] = sum;
  }
}

union GlNaxSk4Smem {
  struct {
    alignas(16) bfloat w[4][2][16 * 32];
    alignas(16) bfloat x[4][2][8 * 32];
  } s;
  float part[4][128];
};

// 4-SG in-TG split-K 8x16x32 ping-ponged Metal 4 NAX OCP MXFP8 linear (0-ULP row-invariant across rows=1..16).
// WRITE_PARTIAL=true -> transposed FP32 [rows, N, k_splits] (kv_a, indexer.wk); false -> direct BF16 (indexer.wq_b).
template <bool WRITE_PARTIAL>
inline void gl_nax_linear_mxfp8_sk4_m8_impl(
    device const bfloat* X, device const uchar* W, device const uchar* S, device void* Y_raw,
    constant NaxLinearArgs& a, uint3 tg, uint sg, uint lane, threadgroup GlNaxSk4Smem& u) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 16u, r0 = tg.y * 8u;
  const uint k_splits = WRITE_PARTIAL ? max(a.pad0, 1u) : 1u;
  const uint ks = WRITE_PARTIAL ? tg.z : 0u;
  if (n0 >= a.N || r0 >= a.rows || ks >= k_splits) return;
  const uint groups = a.K >> 5;
  const uint outer0 = (groups * ks) / k_splits;
  const uint outer1 = (groups * (ks + 1u)) / k_splits;
  const uint outer_n = outer1 - outer0;
  const uint g0 = outer0 + (outer_n * sg) / 4u;
  const uint g1 = outer0 + (outer_n * (sg + 1u)) / 4u;

  constexpr auto desc = matmul2d_descriptor(8, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx0(u.s.x[sg][0], dextents<int32_t, 2>(32, 8));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx1(u.s.x[sg][1], dextents<int32_t, 2>(32, 8));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw0(u.s.w[sg][0], dextents<int32_t, 2>(32, 16));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw1(u.s.w[sg][1], dextents<int32_t, 2>(32, 16));
  auto tot = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tw0), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  // 32 lanes: W [16, 32] MXFP8 = 512 B = 16 B (1 uint4) per lane!
  const uint wrow = lane >> 1, wcol = (lane & 1u) << 4;
  const bool wlive = (n0 + wrow) < a.N;
  const ulong wr = ulong(min(n0 + wrow, a.N - 1u));
  device const uchar* Wt = W + wr * a.K + wcol;
  device const uchar* St = S + wr * a.scale_cols;
  const uint xr = lane >> 2, xc = (lane & 3u) << 3;
  const bool xlive = (r0 + xr) < a.rows;
  device const uchar* Xt = xlive ? reinterpret_cast<device const uchar*>(X + ulong(r0 + xr) * a.x_stride + xc) : nullptr;

  if (g0 < g1) {
    if (wlive) {
      gl_stage16_mxfp8(u.s.w[sg][0] + wrow * 32u + wcol, gl_load_u32x4(Wt + ulong(g0) * 32u), St[g0]);
    } else gl_nax_zero16(u.s.w[sg][0] + wrow * 32u + wcol);
    *reinterpret_cast<threadgroup uint4*>(u.s.x[sg][0] + xr * 32u + xc) =
        xlive ? gl_load_u32x4(Xt + ulong(g0) * 64u) : uint4(0u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint cur = 0u;
    for (uint g = g0; g < g1; ++g) {
      const bool more = (g + 1u) < g1;
      uint4 nw = uint4(0u), nx = uint4(0u);
      uchar ns = 127u;
      if (more) {
        if (wlive) { nw = gl_load_u32x4(Wt + ulong(g + 1u) * 32u); ns = St[g + 1u]; }
        if (xlive) nx = gl_load_u32x4(Xt + ulong(g + 1u) * 64u);
      }
      if (cur == 0u) op.run(tx0, tw0, tot); else op.run(tx1, tw1, tot);
      if (more) {
        const uint nxt = cur ^ 1u;
        if (wlive) gl_stage16_mxfp8(u.s.w[sg][nxt] + wrow * 32u + wcol, nw, ns);
        else gl_nax_zero16(u.s.w[sg][nxt] + wrow * 32u + wcol);
        *reinterpret_cast<threadgroup uint4*>(u.s.x[sg][nxt] + xr * 32u + xc) = nx;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        cur = nxt;
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      const auto idx = tot.get_multidimensional_index(i);
      u.part[sg][uint(idx[1]) * 16u + uint(idx[0])] = tot[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint idx = sg * 32u + lane;
  const uint rr = r0 + (idx >> 4), cc = n0 + (idx & 15u);
  if (rr < a.rows && cc < a.N) {
    const float sum = (u.part[0][idx] + u.part[1][idx]) + (u.part[2][idx] + u.part[3][idx]);
    if (WRITE_PARTIAL) {
      reinterpret_cast<device float*>(Y_raw)[(ulong(rr) * a.N + cc) * k_splits + ks] = sum;
    } else {
      reinterpret_cast<device bfloat*>(Y_raw)[ulong(rr) * a.y_stride + cc] = bfloat(sum);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_linear_mxfp8_sk4_m8(
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device float* P [[buffer(3)]],
    constant NaxLinearArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup GlNaxSk4Smem u;
  gl_nax_linear_mxfp8_sk4_m8_impl<true>(X, W, S, P, a, tg, sg, lane, u);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_linear_mxfp8_m8(
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant NaxLinearArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup GlNaxSk4Smem u;
  gl_nax_linear_mxfp8_sk4_m8_impl<false>(X, W, S, Y, a, tg, sg, lane, u);
}

// 8x32x32 double-buffered Metal 4 NAX MLA V up-projection (MXFP8 kv_b_proj, 64 thr/TG -> 512 TGs eliminates 3.2-wave tail!).
[[kernel, max_total_threads_per_threadgroup(64)]] void gl_nax_mla_v_up_mxfp8_m8_n32(
    device const bfloat* o_lat [[buffer(0)]], device const uchar* kvb_w [[buffer(1)]],
    device const uchar* kvb_s [[buffer(2)]], device bfloat* o_v [[buffer(3)]],
    constant NaxMlaArgs& a [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 32u, h = tg.y, r0 = tg.z * 8u;
  if (n0 >= a.v_dim || h >= a.heads || r0 >= a.rows) return;
  const uint groups = a.kv_lora >> 5;
  const uint e0 = tid * 16u, wrow = e0 >> 5, wcol = e0 & 31u;
  const bool wlive = (n0 + wrow) < a.v_dim;
  const ulong row_idx = ulong(h * (a.nope + a.v_dim) + a.nope + min(n0 + wrow, a.v_dim - 1u));
  device const uchar* Wt = kvb_w + row_idx * a.kv_lora + wcol;
  device const uchar* Sn = kvb_s + row_idx * a.kvb_scale_cols;

  alignas(16) threadgroup bfloat sm_x[2][8 * 32];
  alignas(16) threadgroup bfloat sm_w[2][32 * 32];
  constexpr auto desc = matmul2d_descriptor(8, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<2>> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx0(sm_x[0], dextents<int32_t, 2>(32, 8));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx1(sm_x[1], dextents<int32_t, 2>(32, 8));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw0(sm_w[0], dextents<int32_t, 2>(32, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw1(sm_w[1], dextents<int32_t, 2>(32, 32));
  auto tot = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tw0), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  // 64 thr: X [8, 32] = 256 bf16 = 4 bf16/thr (1 uint2 load, zero conversion!)
  const uint xr = tid >> 3, xc = (tid & 7u) << 2;
  const bool xlive = (r0 + xr) < a.rows;
  device const bfloat* xbase = o_lat + (ulong(r0 + (xlive ? xr : 0u)) * a.heads + h) * a.kv_lora + xc;

  if (groups > 0u) {
    *reinterpret_cast<threadgroup uint2*>(sm_x[0] + xr * 32u + xc) =
        xlive ? *reinterpret_cast<device const uint2*>(xbase) : uint2(0u);
    if (wlive) gl_stage16_mxfp8(sm_w[0] + e0, gl_load_u32x4(Wt), Sn[0]); else gl_nax_zero16(sm_w[0] + e0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cur = 0u;
    for (uint g = 0u; g < groups; ++g) {
      const bool more = (g + 1u) < groups;
      uint4 nw = uint4(0u);
      uchar ns = 127u;
      uint2 nx = uint2(0u);
      if (more) {
        if (wlive) { nw = gl_load_u32x4(Wt + (g + 1u) * 32u); ns = Sn[g + 1u]; }
        if (xlive) nx = *reinterpret_cast<device const uint2*>(xbase + (g + 1u) * 32u);
      }
      if (cur == 0u) op.run(tx0, tw0, tot); else op.run(tx1, tw1, tot);
      if (more) {
        const uint nxt = cur ^ 1u;
        *reinterpret_cast<threadgroup uint2*>(sm_x[nxt] + xr * 32u + xc) = nx;
        if (wlive) gl_stage16_mxfp8(sm_w[nxt] + e0, nw, ns); else gl_nax_zero16(sm_w[nxt] + e0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cur = nxt;
      }
    }
  }
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      const uint rr = r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr < a.rows && cc < a.v_dim) o_v[(ulong(rr) * a.heads + h) * a.v_dim + cc] = bfloat(tot[i]);
    }
  }
}

// 8x64x32 double-buffered Metal 4 NAX MLA V up-projection (MXFP8 kv_b_proj, 0-ULP row-invariant across rows=1..16).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_mla_v_up_mxfp8_m8(
    device const bfloat* o_lat [[buffer(0)]], device const uchar* kvb_w [[buffer(1)]],
    device const uchar* kvb_s [[buffer(2)]], device bfloat* o_v [[buffer(3)]],
    constant NaxMlaArgs& a [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 64u, h = tg.y, r0 = tg.z * 8u;
  if (n0 >= a.v_dim || h >= a.heads || r0 >= a.rows) return;
  const uint groups = a.kv_lora >> 5;
  const uint e0 = tid * 16u, wrow = e0 >> 5, wcol = e0 & 31u;
  const bool wlive = (n0 + wrow) < a.v_dim;
  const ulong row_idx = ulong(h * (a.nope + a.v_dim) + a.nope + min(n0 + wrow, a.v_dim - 1u));
  device const uchar* Wt = kvb_w + row_idx * a.kv_lora + wcol;
  device const uchar* Sn = kvb_s + row_idx * a.kvb_scale_cols;

  alignas(16) threadgroup bfloat sm_x[2][8 * 32];
  alignas(16) threadgroup bfloat sm_w[2][64 * 32];
  constexpr auto desc = matmul2d_descriptor(8, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx0(sm_x[0], dextents<int32_t, 2>(32, 8));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx1(sm_x[1], dextents<int32_t, 2>(32, 8));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw0(sm_w[0], dextents<int32_t, 2>(32, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw1(sm_w[1], dextents<int32_t, 2>(32, 64));
  auto tot = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tw0), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  const uint xr = tid >> 4, xc = (tid & 15u) << 1;
  const bool xlive = (r0 + xr) < a.rows;
  device const bfloat* xbase = o_lat + (ulong(r0 + (xlive ? xr : 0u)) * a.heads + h) * a.kv_lora + xc;

  if (groups > 0u) {
    if (xlive) {
      sm_x[0][xr * 32u + xc] = xbase[0];
      sm_x[0][xr * 32u + xc + 1u] = xbase[1];
    } else {
      sm_x[0][xr * 32u + xc] = bfloat(0);
      sm_x[0][xr * 32u + xc + 1u] = bfloat(0);
    }
    if (wlive) gl_stage16_mxfp8(sm_w[0] + e0, gl_load_u32x4(Wt), Sn[0]); else gl_nax_zero16(sm_w[0] + e0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cur = 0u;
    for (uint g = 0u; g < groups; ++g) {
      const bool more = (g + 1u) < groups;
      uint4 nw = uint4(0u);
      uchar ns = 127u;
      bfloat nx0 = bfloat(0), nx1 = bfloat(0);
      if (more) {
        if (wlive) { nw = gl_load_u32x4(Wt + (g + 1u) * 32u); ns = Sn[g + 1u]; }
        if (xlive) { nx0 = xbase[(g + 1u) * 32u]; nx1 = xbase[(g + 1u) * 32u + 1u]; }
      }
      if (cur == 0u) op.run(tx0, tw0, tot); else op.run(tx1, tw1, tot);
      if (more) {
        const uint nxt = cur ^ 1u;
        sm_x[nxt][xr * 32u + xc] = nx0;
        sm_x[nxt][xr * 32u + xc + 1u] = nx1;
        if (wlive) gl_stage16_mxfp8(sm_w[nxt] + e0, nw, ns); else gl_nax_zero16(sm_w[nxt] + e0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cur = nxt;
      }
    }
  }
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      const uint rr = r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr < a.rows && cc < a.v_dim) o_v[(ulong(rr) * a.heads + h) * a.v_dim + cc] = bfloat(tot[i]);
    }
  }
}

// 8x64x32 double-buffered Metal 4 NAX MLA Q absorb (MXFP8 kv_b_proj, 0-ULP row-invariant across rows=1..16) + MRoPE.
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_mla_q_absorb_mxfp8_m8(
    device const bfloat* q_b_out [[buffer(0)]], device const uchar* kvb_w [[buffer(1)]],
    device const uchar* kvb_s [[buffer(2)]], device const float* inv_freq [[buffer(3)]],
    device const uint* axis_map [[buffer(4)]], device const NaxRowMeta* rows [[buffer(5)]],
    device bfloat* q_lat [[buffer(6)]], device bfloat* q_rope [[buffer(7)]], constant NaxMlaArgs& a [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 64u, h = tg.y, r0 = tg.z * 8u;
  if (n0 >= a.kv_lora || h >= a.heads || r0 >= a.rows) return;
  const uint qk_dim = a.nope + a.rope;
  const uint head_row0 = h * (a.nope + a.v_dim);
  const uint groups = a.nope >> 5;

  if (tg.x == 0u) {
    const uint half_r = a.rope >> 1;
    const uint nr = min(8u, a.rows - r0);
    for (uint idx = tid; idx < nr * half_r; idx += 128u) {
      const uint i = idx / half_r, p = idx % half_r;
      device const bfloat* qh = q_b_out + (ulong(r0 + i) * a.heads + h) * qk_dim;
      const float2 rot = gl_nax_mrope(float(qh[a.nope + 2u * p]), float(qh[a.nope + 2u * p + 1u]),
                                      rows[r0 + i], inv_freq, axis_map, p);
      q_rope[(ulong(r0 + i) * a.heads + h) * a.rope + 2u * p] = bfloat(rot.x);
      q_rope[(ulong(r0 + i) * a.heads + h) * a.rope + 2u * p + 1u] = bfloat(rot.y);
    }
  }

  alignas(16) threadgroup bfloat sm_x[2][8 * 32];
  alignas(16) threadgroup bfloat sm_w[2][32 * 64];
  constexpr auto desc = matmul2d_descriptor(8, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx0(sm_x[0], dextents<int32_t, 2>(32, 8));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx1(sm_x[1], dextents<int32_t, 2>(32, 8));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw0(sm_w[0], dextents<int32_t, 2>(64, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw1(sm_w[1], dextents<int32_t, 2>(64, 32));
  auto tot = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tw0), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  const uint e0 = tid * 16u, wrow = e0 >> 6, wcol = e0 & 63u;
  const bool wlive = (n0 + wcol) < a.kv_lora;
  const uint sblk = (n0 + wcol) >> 5;
  const uint xr = tid >> 4, xc = (tid & 15u) << 1;
  const bool xlive = (r0 + xr) < a.rows;
  device const bfloat* xbase = q_b_out + (ulong(r0 + (xlive ? xr : 0u)) * a.heads + h) * qk_dim + xc;

  if (groups > 0u) {
    if (xlive) {
      sm_x[0][xr * 32u + xc] = xbase[0];
      sm_x[0][xr * 32u + xc + 1u] = xbase[1];
    } else {
      sm_x[0][xr * 32u + xc] = bfloat(0);
      sm_x[0][xr * 32u + xc + 1u] = bfloat(0);
    }
    if (wlive) {
      const ulong ri = ulong(head_row0 + wrow);
      gl_stage16_mxfp8(sm_w[0] + e0, gl_load_u32x4(kvb_w + ri * a.kv_lora + n0 + wcol), kvb_s[ri * a.kvb_scale_cols + sblk]);
    } else gl_nax_zero16(sm_w[0] + e0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cur = 0u;
    for (uint g = 0u; g < groups; ++g) {
      const bool more = (g + 1u) < groups;
      uint4 nw = uint4(0u);
      uchar ns = 127u;
      bfloat nx0 = bfloat(0), nx1 = bfloat(0);
      if (more) {
        if (wlive) {
          const ulong ri = ulong(head_row0 + (g + 1u) * 32u + wrow);
          nw = gl_load_u32x4(kvb_w + ri * a.kv_lora + n0 + wcol);
          ns = kvb_s[ri * a.kvb_scale_cols + sblk];
        }
        if (xlive) { nx0 = xbase[(g + 1u) * 32u]; nx1 = xbase[(g + 1u) * 32u + 1u]; }
      }
      if (cur == 0u) op.run(tx0, tw0, tot); else op.run(tx1, tw1, tot);
      if (more) {
        const uint nxt = cur ^ 1u;
        sm_x[nxt][xr * 32u + xc] = nx0;
        sm_x[nxt][xr * 32u + xc + 1u] = nx1;
        if (wlive) gl_stage16_mxfp8(sm_w[nxt] + e0, nw, ns); else gl_nax_zero16(sm_w[nxt] + e0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cur = nxt;
      }
    }
  }
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      const uint rr = r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr < a.rows && cc < a.kv_lora) q_lat[(ulong(rr) * a.heads + h) * a.kv_lora + cc] = bfloat(tot[i]);
    }
  }
}

// Inline FWHT-128 for fused v_up + o_proj rot_in (identical bit-exact butterfly to gl_exl3_nax_moe / gl_fitq2_nax).
inline void gl_nax_vup_fwht128(thread float v[4], uint lane) {
  float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
  _Pragma("clang loop unroll(full)") for (ushort mask = 1u; mask < 32u; mask <<= 1u) {
    const bool hi = (lane & mask) != 0u;
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const float other = simd_shuffle_xor(v[j], mask);
      v[j] = hi ? (other - v[j]) : (v[j] + other);
    }
  }
}

// Fused MXFP8 V up-projection + o_proj FWHT-128 input rotation -> FP16 o_rot (256 thr = 8 SGs, 128 TGs = 1/head).
// su_mode: 0=exl3 fp16 suh, 1=exl3 packed u16 signs, 2=fitq2 packed u32 signs. ZERO TG barriers in K-loop!
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_nax_mla_v_up_mxfp8_m8_rot_sk2(
    device const bfloat* o_lat [[buffer(0)]], device const uchar* kvb_w [[buffer(1)]],
    device const uchar* kvb_s [[buffer(2)]], device const ushort* su [[buffer(3)]],
    device half* o_rot [[buffer(4)]], constant NaxMlaArgs& a [[buffer(5)]],
    constant uint& su_mode [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  const uint h = tg.x, r0 = tg.y * 8u;
  if (h >= a.heads || r0 >= a.rows || a.v_dim != 128u) return;
  const uint sg_k = sg >> 2; // 0..1 (256+256 K-split)
  const uint sg_n = sg & 3u; // 0..3 (32 cols each -> 128 cols = 1 FWHT block!)
  const uint n0 = sg_n * 32u;
  const uint half_g = a.kv_lora >> 6; // 8 groups
  const uint g0 = sg_k * half_g;
  const uint r_loc = lane; // 0..31: each lane loads 32 bytes (1 full MXFP8 group of 32 weights!)
  const ulong row_idx = ulong(h * (a.nope + 128u) + a.nope + n0 + r_loc);
  device const uchar* Wt = kvb_w + row_idx * a.kv_lora;
  device const uchar* Sn = kvb_s + row_idx * a.kvb_scale_cols;

  alignas(16) threadgroup union {
    struct {
      bfloat x[8][8 * 32];   // 4 KB
      bfloat w[8][32 * 32];  // 16 KB -> 20 KB total, ZERO inter-SG barriers in K-loop!
    } k;
    float out[2][8 * 128];   // 8 KB
  } sm;
  constexpr auto desc = matmul2d_descriptor(8, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx(sm.k.x[sg], dextents<int32_t, 2>(32, 8));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw(sm.k.w[sg], dextents<int32_t, 2>(32, 32));
  auto tot = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  const uint xr = lane >> 2, xc = (lane & 3u) << 3;
  const bool xlive = (r0 + xr) < a.rows;
  device const bfloat* xbase = o_lat + (ulong(r0 + (xlive ? xr : 0u)) * a.heads + h) * a.kv_lora + xc;

  uint4 nx = xlive ? gl_load_u32x4(reinterpret_cast<device const uchar*>(xbase + g0 * 32u)) : uint4(0u);
  uchar nsc = Sn[g0];
  uint4 nw0 = gl_load_u32x4(Wt + g0 * 32u);
  uint4 nw1 = gl_load_u32x4(Wt + g0 * 32u + 16u);
  for (uint gi = 0u; gi < half_g; ++gi) {
    *reinterpret_cast<threadgroup uint4*>(sm.k.x[sg] + xr * 32u + xc) = nx;
    gl_stage16_mxfp8(sm.k.w[sg] + r_loc * 32u, nw0, nsc);
    gl_stage16_mxfp8(sm.k.w[sg] + r_loc * 32u + 16u, nw1, nsc);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (gi + 1u < half_g) {
      const uint ng = g0 + gi + 1u;
      nx = xlive ? gl_load_u32x4(reinterpret_cast<device const uchar*>(xbase + ng * 32u)) : uint4(0u);
      nsc = Sn[ng];
      nw0 = gl_load_u32x4(Wt + ng * 32u);
      nw1 = gl_load_u32x4(Wt + ng * 32u + 16u);
    }
    op.run(tx, tw, tot);
    if (gi + 1u < half_g) simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      sm.out[sg_k][uint(idx[1]) * 128u + n0 + uint(idx[0])] = tot[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // 8 SGs -> 1 SG per row! Reads 128 elements, rounds to bfloat, applies su, runs FWHT-128, stores FP16 o_rot.
  if (r0 + uint(sg) < a.rows) {
    const uint base = h * 128u;
    float v[4];
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      const uint c = lane + 32u * j;
      const uint col = base + c;
      const float ov = float(bfloat(sm.out[0][uint(sg) * 128u + c] + sm.out[1][uint(sg) * 128u + c]));
      float sc = 1.0f;
      if (su_mode == 0u) sc = float(as_type<half>(su[col]));
      else if (su_mode == 1u) sc = ((su[col >> 4] >> (col & 15u)) & 1u) ? -1.0f : 1.0f;
      else sc = ((reinterpret_cast<device const uint*>(su)[col >> 5] >> (col & 31u)) & 1u) ? -1.0f : 1.0f;
      v[j] = ov * sc;
    }
    gl_nax_vup_fwht128(v, lane);
    const ulong dst_off = ulong(r0 + uint(sg)) * (ulong(a.heads) * 128u) + base + lane;
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 4u; ++j) {
      o_rot[dst_off + 32u * j] = half(v[j] * 0.08838834764831845f);
    }
  }
}

struct NaxIndexArgs {
  uint rows, ih, id, rope, topk, max_ctx, score_stride, row_offset;
  float eps, key_scale, head_scale;
  uint pad1;
};

// Metal 4 NAX Tensor-Core DSA indexer scores (IHx64x128 matmul2d, 4 query rows x 1024 keys/TG, ~25 KB SRAM).
// Grid: (ceilDiv(total_keys, 1024), ceilDiv(chunk_rows, 4), 1), tg: 256 (8 SGs). Multi-slot and causal safe.
template <uint IH>
inline void gl_nax_index_scores_bf16_impl(
    device const bfloat* q_idx, device const float* weights_proj,
    device const bfloat* cache, device const NaxRowMeta* rows,
    device float* scores, constant NaxIndexArgs& a,
    uint2 tg, uint tid,
    threadgroup bfloat* sm_k, threadgroup float* sm_s, threadgroup float (*sm_ws)[IH]) {
  using namespace mpp::tensor_ops;
  if (a.ih != IH || a.id != 128u) return;
  const uint r_loc0 = tg.y * 4u;
  if (r_loc0 >= a.rows) return;
  const uint nr = min(4u, a.rows - r_loc0);
  const uint j_tg0 = tg.x * 1024u;

  NaxRowMeta rms[4];
  uint max_seq = 0u;
  for (uint ri = 0u; ri < nr; ++ri) {
    rms[ri] = rows[a.row_offset + r_loc0 + ri];
    max_seq = max(max_seq, rms[ri].seq_pos);
  }
  if (j_tg0 > max_seq) return;
  const uint j_tg_end = min(j_tg0 + 1024u, max_seq + 1u);

  if constexpr (IH == 32u) {
    if (tid < 128u) {
      const uint wi = tid >> 5, wh = tid & 31u;
      if (wi < nr) {
        sm_ws[wi][wh] = weights_proj[ulong(a.row_offset + r_loc0 + wi) * 32u + wh] * a.head_scale;
      }
    }
  } else {
    const uint wi = tid >> 6, wh = tid & 63u;
    if (wi < nr) {
      sm_ws[wi][wh] = weights_proj[ulong(a.row_offset + r_loc0 + wi) * 64u + wh] * a.head_scale;
    }
  }

  constexpr auto desc = matmul2d_descriptor(
      int(IH), 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<8>> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tk(sm_k, dextents<int32_t, 2>(128, 64));

  const uint kr0 = tid >> 4, kc = (tid & 15u) << 3;

  for (uint j0 = j_tg0; j0 < j_tg_end; j0 += 64u) {
    const uint nk = min(64u, j_tg_end - j0);
    auto load_k64 = [&](uint slot) {
      device const bfloat* kbase = cache + ulong(slot) * a.max_ctx * 128u;
      _Pragma("clang loop unroll(full)") for (uint st = 0u; st < 4u; ++st) {
        const uint kr = kr0 + st * 16u;
        const uint j = j0 + kr;
        threadgroup bfloat* dst = sm_k + kr * 128u + kc;
        if (kr < nk && j < a.max_ctx) {
          *reinterpret_cast<threadgroup uint4*>(dst) =
              gl_load_u32x4(reinterpret_cast<device const uchar*>(kbase + ulong(j) * 128u + kc));
        } else {
          *reinterpret_cast<threadgroup uint4*>(dst) = uint4(0u);
        }
      }
    };

    uint loaded_slot = 0xFFFFFFFFu;
    for (uint ri = 0u; ri < nr; ++ri) {
      const NaxRowMeta rm = rms[ri];
      if (j0 > rm.seq_pos) continue;
      if (rm.slot != loaded_slot) {
        if (loaded_slot != 0xFFFFFFFFu) threadgroup_barrier(mem_flags::mem_threadgroup);
        load_k64(rm.slot);
        loaded_slot = rm.slot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      const uint r = a.row_offset + r_loc0 + ri;
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tq(
          const_cast<device bfloat*>(q_idx + ulong(r) * IH * 128u), dextents<int32_t, 2>(128, int(IH)));
      auto acc = op.template get_destination_cooperative_tensor<decltype(tq), decltype(tk), float>();
      op.run(tq, tk, acc);

      if constexpr (IH == 32u) {
        _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
          if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const uint k_loc = uint(idx[0]), h = uint(idx[1]);
            const float sc = acc[i] * a.key_scale;
            sm_s[k_loc * 32u + h] = (sc > 0.0f) ? (sc * sm_ws[ri][h]) : 0.0f;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k_sub = tid >> 2, h0 = (tid & 3u) << 3;
        const uint j_out = j0 + k_sub;
        if (j_out <= rm.seq_pos) {
          const threadgroup float* sp = sm_s + k_sub * 32u + h0;
          float sum = (sp[0] + sp[1]) + (sp[2] + sp[3]) + (sp[4] + sp[5]) + (sp[6] + sp[7]);
          sum += simd_shuffle_xor(sum, ushort(1u));
          sum += simd_shuffle_xor(sum, ushort(2u));
          if ((tid & 3u) == 0u) scores[ulong(r_loc0 + ri) * a.score_stride + j_out] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      } else {
        const uint k_sub = tid >> 3, h0 = (tid & 7u) << 3;
        for (uint kh = 0u; kh < 64u; kh += 32u) {
          if (j0 + kh > rm.seq_pos) break;
          _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
              auto idx = acc.get_multidimensional_index(i);
              const uint k_loc = uint(idx[0]);
              if (k_loc >= kh && k_loc < kh + 32u) {
                const uint h = uint(idx[1]);
                const float sc = acc[i] * a.key_scale;
                sm_s[(k_loc - kh) * 64u + h] = (sc > 0.0f) ? (sc * sm_ws[ri][h]) : 0.0f;
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          const uint j_out = j0 + kh + k_sub;
          if (j_out <= rm.seq_pos) {
            const threadgroup float* sp = sm_s + k_sub * 64u + h0;
            float sum = (sp[0] + sp[1]) + (sp[2] + sp[3]) + (sp[4] + sp[5]) + (sp[6] + sp[7]);
            sum += simd_shuffle_xor(sum, ushort(1u));
            sum += simd_shuffle_xor(sum, ushort(2u));
            sum += simd_shuffle_xor(sum, ushort(4u));
            if ((tid & 7u) == 0u) scores[ulong(r_loc0 + ri) * a.score_stride + j_out] = sum;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void gl_nax_index_scores_h32_bf16(
    device const bfloat* q_idx [[buffer(0)]], device const float* weights_proj [[buffer(1)]],
    device const bfloat* cache [[buffer(2)]], device const NaxRowMeta* rows [[buffer(3)]],
    device float* scores [[buffer(4)]], constant NaxIndexArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat sm_k[64 * 128];
  alignas(16) threadgroup float sm_s[64 * 32];
  alignas(16) threadgroup float sm_ws[4][32];
  gl_nax_index_scores_bf16_impl<32u>(q_idx, weights_proj, cache, rows, scores, a, tg, tid, sm_k, sm_s, sm_ws);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void gl_nax_index_scores_h64_bf16(
    device const bfloat* q_idx [[buffer(0)]], device const float* weights_proj [[buffer(1)]],
    device const bfloat* cache [[buffer(2)]], device const NaxRowMeta* rows [[buffer(3)]],
    device float* scores [[buffer(4)]], constant NaxIndexArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat sm_k[64 * 128];
  alignas(16) threadgroup float sm_s[32 * 64];
  alignas(16) threadgroup float sm_ws[4][64];
  gl_nax_index_scores_bf16_impl<64u>(q_idx, weights_proj, cache, rows, scores, a, tg, tid, sm_k, sm_s, sm_ws);
}

// Metal 4 NAX 64-query x 64-key x 128-dim DSA indexer scoring (IH=32, 4 SGs = 128 thr, 24.5 KB SRAM).
// 16x fewer index_kv DRAM reads vs 4-row h32, zero sm_s transpose, direct register ReLU+weight accumulation.
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_index_scores_q64_h32_bf16(
    device const bfloat* q_idx [[buffer(0)]], device const float* weights_proj [[buffer(1)]],
    device const bfloat* cache [[buffer(2)]], device const NaxRowMeta* rows [[buffer(3)]],
    device float* scores [[buffer(4)]], constant NaxIndexArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  if (a.ih != 32u || a.id != 128u) return;
  const uint r0 = tg.y * 64u;
  if (r0 >= a.rows) return;
  const uint j0 = tg.x * 64u;
  const uint q_rem = min(64u, a.rows - r0);

  alignas(16) threadgroup bfloat sm_k[64 * 128];
  alignas(16) threadgroup float sm_w[64][32];
  threadgroup uint sm_cend[64];
  threadgroup uint sm_slot[64];
  threadgroup uint sm_mm[16];

  const float wk_scale = a.head_scale * a.key_scale;
  if (tid < q_rem) {
    const NaxRowMeta rm = rows[a.row_offset + r0 + tid];
    sm_cend[tid] = rm.seq_pos + 1u;
    sm_slot[tid] = rm.slot;
  }
  for (uint idx = tid; idx < q_rem * 32u; idx += 128u) {
    const uint rl = idx >> 5, h = idx & 31u;
    sm_w[rl][h] = weights_proj[ulong(a.row_offset + r0 + rl) * 32u + h] * wk_scale;
  }
  const uint c_v = (tid < q_rem) ? (rows[a.row_offset + r0 + tid].seq_pos + 1u) : 0u;
  const uint c_min_v = (tid < q_rem) ? c_v : 0xFFFFFFFFu;
  const uint sl_v = (tid < q_rem) ? rows[a.row_offset + r0 + tid].slot : 0u;
  const uint sl_min_v = (tid < q_rem) ? sl_v : 0xFFFFFFFFu;
  const uint sg_cmax = simd_max(c_v), sg_cmin = simd_min(c_min_v);
  const uint sg_smax = simd_max(sl_v), sg_smin = simd_min(sl_min_v);
  if (lane == 0u) {
    sm_mm[sg] = sg_cmax;
    sm_mm[4u + sg] = sg_cmin;
    sm_mm[8u + sg] = sg_smax;
    sm_mm[12u + sg] = sg_smin;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint max_cend = max(max(sm_mm[0], sm_mm[1]), max(sm_mm[2], sm_mm[3]));
  const uint min_cend = min(min(sm_mm[4], sm_mm[5]), min(sm_mm[6], sm_mm[7]));
  const uint max_slot = max(max(sm_mm[8], sm_mm[9]), max(sm_mm[10], sm_mm[11]));
  const uint min_slot = min(min(sm_mm[12], sm_mm[13]), min(sm_mm[14], sm_mm[15]));
  if (j0 >= max_cend) return;

  const uint k_rem = min(64u, max_cend - j0);
  constexpr auto desc = matmul2d_descriptor(
      64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;

  device bfloat* q_base = const_cast<device bfloat*>(q_idx + ulong(a.row_offset + r0) * (32u * 128u));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tq(q_base, dextents<int32_t, 2>(32 * 128, int(q_rem)));
  tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline> tk(sm_k, extents<int32_t, 128, 64>());

  auto q0s = tq.slice(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(q0s)>, decltype(tk), float>();
  auto dh = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(q0s)>, decltype(tk), float>();

  const uint kr0 = tid >> 4, kc = (tid & 15u) << 3;
  auto load_k64 = [&](uint slot) {
    device const bfloat* kbase = cache + ulong(slot) * a.max_ctx * 128u;
    _Pragma("clang loop unroll(full)") for (uint st = 0u; st < 8u; ++st) {
      const uint kr = kr0 + st * 8u;
      const uint j = j0 + kr;
      threadgroup bfloat* dst = sm_k + kr * 128u + kc;
      if (kr < k_rem && j < a.max_ctx) {
        *reinterpret_cast<threadgroup uint4*>(dst) =
            gl_load_u32x4(reinterpret_cast<device const uchar*>(kbase + ulong(j) * 128u + kc));
      } else {
        *reinterpret_cast<threadgroup uint4*>(dst) = uint4(0u);
      }
    }
  };

  if (min_slot == max_slot) {
    load_k64(min_slot);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    for (uint h = 0u; h < 32u; ++h) {
      auto qh = tq.slice(int(h * 128u), 0);
      op.run(qh, tk, dh);
      _Pragma("clang loop unroll(full)") for (ushort i = 0; i < dh.get_capacity(); ++i) {
        if (dh.is_valid_element(i)) {
          const float v = dh[i];
          if (v > 0.0f) {
            const uint rl = uint(dh.get_multidimensional_index(i)[1]);
            if (rl < q_rem) acc[i] = fma(sm_w[rl][h], v, acc[i]);
          }
        }
      }
    }
    if (q_rem == 64u && k_rem == 64u && (j0 + 64u) <= min_cend) {
      tensor<device float, dextents<int32_t, 2>, tensor_inline> ts(
          scores + ulong(r0) * a.score_stride + j0, dextents<int32_t, 2>(int(a.score_stride), 64));
      acc.store(ts);
    } else {
      device float* dst = scores + ulong(r0) * a.score_stride + j0;
      _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
          auto idx = acc.get_multidimensional_index(i);
          const uint rl = uint(idx[1]), cl = uint(idx[0]);
          if (rl < q_rem && (j0 + cl) < sm_cend[rl]) dst[ulong(rl) * a.score_stride + cl] = acc[i];
        }
      }
    }
    return;
  }

  // Multi-slot safe path: loop over distinct slots present in this 64-row tile.
  for (uint cur_slot = min_slot; cur_slot <= max_slot; ++cur_slot) {
    bool any_match = false;
    for (uint rl = 0u; rl < q_rem; ++rl) {
      if (sm_slot[rl] == cur_slot && j0 < sm_cend[rl]) { any_match = true; break; }
    }
    if (!any_match) continue;
    load_k64(cur_slot);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    for (uint h = 0u; h < 32u; ++h) {
      auto qh = tq.slice(int(h * 128u), 0);
      op.run(qh, tk, dh);
      _Pragma("clang loop unroll(full)") for (ushort i = 0; i < dh.get_capacity(); ++i) {
        if (dh.is_valid_element(i)) {
          const float v = dh[i];
          if (v > 0.0f) {
            const uint rl = uint(dh.get_multidimensional_index(i)[1]);
            if (rl < q_rem && sm_slot[rl] == cur_slot) acc[i] = fma(sm_w[rl][h], v, acc[i]);
          }
        }
      }
    }
    device float* dst = scores + ulong(r0) * a.score_stride + j0;
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        auto idx = acc.get_multidimensional_index(i);
        const uint rl = uint(idx[1]), cl = uint(idx[0]);
        if (rl < q_rem && sm_slot[rl] == cur_slot && (j0 + cl) < sm_cend[rl]) {
          dst[ulong(rl) * a.score_stride + cl] = acc[i];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#endif
