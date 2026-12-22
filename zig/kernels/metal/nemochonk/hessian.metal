// GPU calibration Hessian accumulators for NemoChonk EXL3 quantization (single-CB zero-blit).
#include "nc_common.h"

struct HessGramArgs {
  uint rows;
  uint dim;
};

struct HessRoutedArgs {
  uint experts;
  uint moe_inter;
};

// Upper-triangle symmetric Gram accumulation: H[i, j] += sum_r float(X[r, i]) * float(X[r, j]) for i <= j.
// 16x16 threads/TG computing a 32x32 tile (2x2 per thread), tiled over rows in 32-row slabs.
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_gram_add_bf16(
    device const bfloat* X [[buffer(0)]],
    device float* H [[buffer(1)]],
    constant HessGramArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]]) {
  if (tg.y > tg.x) return;
  const uint i0 = tg.y * 32u;
  const uint j0 = tg.x * 32u;
  const uint ty = tid2.y, tx = tid2.x;
  const uint lin = ty * 16u + tx;
  const uint lr = lin >> 3;         // 0..31 (row in 32-row slab)
  const uint lc = (lin & 7u) << 2;  // 0..28 (4 cols per load)

  threadgroup float As[32][33];
  threadgroup float Bs[32][33];

  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

  for (uint r0 = 0u; r0 < a.rows; r0 += 32u) {
    const uint r = r0 + lr;
    if (r < a.rows) {
      const ulong base = ulong(r) * a.dim;
      for (uint c = 0u; c < 4u; ++c) {
        const uint ci = i0 + lc + c;
        const uint cj = j0 + lc + c;
        As[lr][lc + c] = (ci < a.dim) ? float(X[base + ci]) : 0.0f;
        Bs[lr][lc + c] = (cj < a.dim) ? float(X[base + cj]) : 0.0f;
      }
    } else {
      for (uint c = 0u; c < 4u; ++c) {
        As[lr][lc + c] = 0.0f;
        Bs[lr][lc + c] = 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint my_i = ty * 2u;
    const uint my_j = tx * 2u;
    #pragma unroll
    for (uint k = 0u; k < 32u; ++k) {
      const float a0 = As[k][my_i];
      const float a1 = As[k][my_i + 1u];
      const float b0 = Bs[k][my_j];
      const float b1 = Bs[k][my_j + 1u];
      acc00 = fma(a0, b0, acc00);
      acc01 = fma(a0, b1, acc01);
      acc10 = fma(a1, b0, acc10);
      acc11 = fma(a1, b1, acc11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint r_out0 = i0 + ty * 2u;
  const uint c_out0 = j0 + tx * 2u;
  if (r_out0 < a.dim) {
    if (c_out0 < a.dim) H[ulong(r_out0) * a.dim + c_out0] += acc00;
    if (c_out0 + 1u < a.dim) H[ulong(r_out0) * a.dim + c_out0 + 1u] += acc01;
  }
  if (r_out0 + 1u < a.dim) {
    if (c_out0 < a.dim) H[ulong(r_out0 + 1u) * a.dim + c_out0] += acc10;
    if (c_out0 + 1u < a.dim) H[ulong(r_out0 + 1u) * a.dim + c_out0 + 1u] += acc11;
  }
}

// Diagonal second-moment accumulation: diag[j] += sum_r float(X[r, j])^2.
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_diag_add_bf16(
    device const bfloat* X [[buffer(0)]],
    device float* diag [[buffer(1)]],
    constant HessGramArgs& a [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= a.dim) return;
  float acc = 0.0f;
  for (uint r = 0u; r < a.rows; ++r) {
    const float v = float(X[ulong(r) * a.dim + gid]);
    acc = fma(v, v, acc);
  }
  diag[gid] += acc;
}

// Per-expert diagonal second-moment accumulation using nc_route_plan's contiguous slots[s*3] = (e, first, count).
// Grid: ((moe_inter + 255) / 256, experts, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_routed_diag_add_bf16(
    device const bfloat* xp_act [[buffer(0)]],
    device const uint* slots [[buffer(1)]],
    device const uint* nslots [[buffer(2)]],
    device float* diag [[buffer(3)]],
    device uint* counts [[buffer(4)]],
    constant HessRoutedArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint sidx = tg.y;
  if (sidx >= nslots[0]) return;
  const uint j = tg.x * 256u + tid;
  if (j >= a.moe_inter) return;
  const uint e = slots[sidx * 3u + 0u];
  const uint first = slots[sidx * 3u + 1u];
  const uint cnt = slots[sidx * 3u + 2u];
  if (e >= a.experts) return;
  if (j == 0u) counts[e] += cnt;
  float acc = 0.0f;
  for (uint p = 0u; p < cnt; ++p) {
    const float v = float(xp_act[ulong(first + p) * a.moe_inter + j]);
    acc = fma(v, v, acc);
  }
  diag[ulong(e) * a.moe_inter + j] += acc;
}
