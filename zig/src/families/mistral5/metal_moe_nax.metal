#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Unpack 16 MXFP4 nibbles (uint2) scaled by E8M0 float into 4 bfloat4 vectors in threadgroup memory.
inline void m5_store_fp4_16(threadgroup bfloat4* dst, uint2 q, float sc) {
  const uint w0 = q.x, w1 = q.y;
  dst[0] = bfloat4(float4(m5_fp4_pair(w0), m5_fp4_pair(w0 >> 8u)) * sc);
  dst[1] = bfloat4(float4(m5_fp4_pair(w0 >> 16u), m5_fp4_pair(w0 >> 24u)) * sc);
  dst[2] = bfloat4(float4(m5_fp4_pair(w1), m5_fp4_pair(w1 >> 8u)) * sc);
  dst[3] = bfloat4(float4(m5_fp4_pair(w1 >> 16u), m5_fp4_pair(w1 >> 24u)) * sc);
}

// Metal 4 NAX double-buffered grouped MXFP4 GEMM: BM=32, BN=64, BK=32, 128 threads, 15,360 B TG SRAM, ng barriers.
template <bool ACT, bool BY_PAIR_IN>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_mxfp4_nax_impl(
    device const uint4* X [[buffer(0)]],
    device const uint2* Wq [[buffer(1)]],
    device const uchar* Ws [[buffer(2)]],
    device const uint* tiles [[buffer(3)]],
    device const uint* ntiles [[buffer(4)]],
    device const uint* pairs [[buffer(5)]],
    device bfloat* Y [[buffer(6)]],
    constant Mxfp4Args& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint LD = 40u; // 40 bf16 = 80 B (16-byte aligned for uint4, bank-conflict-free)
  const uint ti = tg.y;
  if (ti >= ntiles[0]) return;
  const uint n0 = tg.x * 64u;
  if (n0 >= a.N) return;

  const uint e = tiles[ti * 3u + 0u];
  const uint first = tiles[ti * 3u + 1u];
  const uint rn = tiles[ti * 3u + 2u];
  const uint ng = a.K >> 5u; // K / 32
  const uint k8 = a.K >> 3u; // K / 8

  alignas(16) threadgroup bfloat Xs[2][32u * LD];
  alignas(16) threadgroup bfloat Ws_tg[2][64u * LD];

  // Cooperative X row index for this thread (xr in 0..31, xc in 0..3 -> 1 uint4 = 8 bf16).
  const uint xr = tid >> 2u;
  const uint xc = tid & 3u;
  const bool x_ok = xr < rn;
  const uint x_src_row = x_ok ? (BY_PAIR_IN ? (first + xr) : (pairs[first + xr] / a.topk)) : 0u;
  device const uint4* x_row_ptr = X + uint64_t(x_src_row) * k8 + xc;
  const uint xs_off = xr * LD + xc * 8u;

  // Cooperative W row for this thread (wr in 0..63, wh in 0..1 -> 1 uint2 = 16 FP4 nibbles).
  const uint wr = tid >> 1u;
  const uint wh = tid & 1u;
  const uint gn = n0 + wr;
  const bool w_ok = gn < a.N;
  device const uint2* wq_row = Wq + (uint64_t(e) * a.N + (w_ok ? gn : 0u)) * (ng * 2u) + wh;
  device const uchar* ws_row = Ws + (uint64_t(e) * a.N + (w_ok ? gn : 0u)) * ng;
  const uint ws_off = wr * LD + wh * 16u;

  const uint sg_m = (sg >> 1u) * 16u;
  const uint sg_n = (sg & 1u) * 32u;
  const short2 hm = m5_nax_home(ushort(lane));
  const uint hy = uint(hm.y), hx = uint(hm.x);

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto la = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto rb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(la)>, metal::remove_addrspace_t<decltype(rb)>, float>();
  #pragma clang loop unroll(full)
  for (short i = 0; i < 16; ++i) acc[i] = 0.0f;

  const bfloat4 zbf = bfloat4(bfloat(0.0f));
  const uint x_sg_off = (sg_m + hy) * LD + hx;
  const uint w_sg_off = (sg_n + hy) * LD + hx;

  if (ng > 0u) {
    *(threadgroup uint4*)(Xs[0] + xs_off) = x_ok ? x_row_ptr[0] : uint4(0u);
    threadgroup bfloat4* ws0 = (threadgroup bfloat4*)(Ws_tg[0] + ws_off);
    if (w_ok) {
      m5_store_fp4_16(ws0, wq_row[0], m5_e8m0(ws_row[0]));
    } else {
      ws0[0] = zbf; ws0[1] = zbf; ws0[2] = zbf; ws0[3] = zbf;
    }
  }

  for (uint g = 0u; g < ng; ++g) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint cur = g & 1u;
    const uint g1 = g + 1u;
    const bool has_next = g1 < ng;
    uint4 nx = uint4(0u);
    uint2 nq = uint2(0u);
    uchar ns = 0u;
    if (has_next) {
      if (x_ok) nx = x_row_ptr[g1 * 4u];
      if (w_ok) {
        nq = wq_row[g1 * 2u];
        ns = ws_row[g1];
      }
    }

    const threadgroup bfloat* xp_a = Xs[cur] + x_sg_off;
    const threadgroup bfloat* xp_b = xp_a + 8u * LD;
    const threadgroup bfloat* wp_0 = Ws_tg[cur] + w_sg_off;
    const threadgroup bfloat* wp_1 = wp_0 + 8u * LD;
    const threadgroup bfloat* wp_2 = wp_0 + 16u * LD;
    const threadgroup bfloat* wp_3 = wp_0 + 24u * LD;
    #pragma clang loop unroll(full)
    for (uint kk = 0u; kk < 32u; kk += 16u) {
      const bfloat4 a0 = *(const threadgroup bfloat4*)(xp_a + kk);
      const bfloat4 a1 = *(const threadgroup bfloat4*)(xp_b + kk);
      la[0] = a0[0]; la[1] = a0[1]; la[2] = a0[2]; la[3] = a0[3];
      la[4] = a1[0]; la[5] = a1[1]; la[6] = a1[2]; la[7] = a1[3];
      const bfloat4 b0 = *(const threadgroup bfloat4*)(wp_0 + kk);
      const bfloat4 b1 = *(const threadgroup bfloat4*)(wp_1 + kk);
      const bfloat4 b2 = *(const threadgroup bfloat4*)(wp_2 + kk);
      const bfloat4 b3 = *(const threadgroup bfloat4*)(wp_3 + kk);
      rb[0] = b0[0]; rb[1] = b0[1]; rb[2] = b0[2]; rb[3] = b0[3];
      rb[4] = b1[0]; rb[5] = b1[1]; rb[6] = b1[2]; rb[7] = b1[3];
      rb[8] = b2[0]; rb[9] = b2[1]; rb[10] = b2[2]; rb[11] = b2[3];
      rb[12] = b3[0]; rb[13] = b3[1]; rb[14] = b3[2]; rb[15] = b3[3];
      op.run(la, rb, acc);
    }

    if (has_next) {
      const uint next = cur ^ 1u;
      *(threadgroup uint4*)(Xs[next] + xs_off) = nx;
      threadgroup bfloat4* ws_dst = (threadgroup bfloat4*)(Ws_tg[next] + ws_off);
      if (w_ok) {
        m5_store_fp4_16(ws_dst, nq, m5_e8m0(ns));
      } else {
        ws_dst[0] = zbf; ws_dst[1] = zbf; ws_dst[2] = zbf; ws_dst[3] = zbf;
      }
    }
  }

  const uint r_lo = sg_m + hy, r_hi = r_lo + 8u;
  const uint c_lo = n0 + sg_n + hx, c_hi = c_lo + 16u;
  auto store_row = [&](uint rr, float4 v0, float4 v1) {
    if (rr >= rn) return;
    if (ACT) {
      v0.x = m5_clamped_relu2(v0.x, a.clamp_scale);
      v0.y = m5_clamped_relu2(v0.y, a.clamp_scale);
      v0.z = m5_clamped_relu2(v0.z, a.clamp_scale);
      v0.w = m5_clamped_relu2(v0.w, a.clamp_scale);
      v1.x = m5_clamped_relu2(v1.x, a.clamp_scale);
      v1.y = m5_clamped_relu2(v1.y, a.clamp_scale);
      v1.z = m5_clamped_relu2(v1.z, a.clamp_scale);
      v1.w = m5_clamped_relu2(v1.w, a.clamp_scale);
    }
    device bfloat* yr = Y + uint64_t(first + rr) * a.N;
    if (c_lo + 4u <= a.N) *(device bfloat4*)(yr + c_lo) = bfloat4(v0);
    if (c_hi + 4u <= a.N) *(device bfloat4*)(yr + c_hi) = bfloat4(v1);
  };
  store_row(r_lo, float4(acc[0], acc[1], acc[2], acc[3]), float4(acc[8], acc[9], acc[10], acc[11]));
  store_row(r_hi, float4(acc[4], acc[5], acc[6], acc[7]), float4(acc[12], acc[13], acc[14], acc[15]));
}

template [[host_name("m5_mxfp4_nax_w1")]] kernel void m5_mxfp4_nax_impl<true, false>(
    device const uint4*, device const uint2*, device const uchar*, device const uint*,
    device const uint*, device const uint*, device bfloat*, constant Mxfp4Args&, uint2, uint, uint, uint);
template [[host_name("m5_mxfp4_nax_w2")]] kernel void m5_mxfp4_nax_impl<false, true>(
    device const uint4*, device const uint2*, device const uchar*, device const uint*,
    device const uint*, device const uint*, device bfloat*, constant Mxfp4Args&, uint2, uint, uint, uint);

// BM=64, BN=64, BK=32 double-buffered NAX GEMM: 20,480 B TG SRAM (Xs[2]+Ws_tg[2]), 1x cooperative FP4 dequant.
template <bool ACT, bool BY_PAIR_IN>
[[kernel, max_total_threads_per_threadgroup(128)]] void m5_mxfp4_nax64_impl(
    device const uint4* X [[buffer(0)]],
    device const uint2* Wq [[buffer(1)]],
    device const uchar* Ws [[buffer(2)]],
    device const uint* tiles [[buffer(3)]],
    device const uint* ntiles [[buffer(4)]],
    device const uint* pairs [[buffer(5)]],
    device bfloat* Y [[buffer(6)]],
    constant Mxfp4Args& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint LD = 40u;
  const uint ti = tg.y;
  if (ti >= ntiles[0]) return;
  const uint n0 = tg.x * 64u;
  if (n0 >= a.N) return;

  const uint e = tiles[ti * 3u + 0u];
  const uint first = tiles[ti * 3u + 1u];
  const uint rn = tiles[ti * 3u + 2u];
  const uint ng = a.K >> 5u;
  const uint k8 = a.K >> 3u;

  alignas(16) threadgroup bfloat Xs[2][64u * LD];
  alignas(16) threadgroup bfloat Ws_tg[2][64u * LD];

  const uint xr0 = tid >> 2u, xr1 = xr0 + 32u, xc = tid & 3u;
  const bool x_ok0 = xr0 < rn, x_ok1 = xr1 < rn;
  const uint x_src0 = x_ok0 ? (BY_PAIR_IN ? (first + xr0) : (pairs[first + xr0] / a.topk)) : 0u;
  const uint x_src1 = x_ok1 ? (BY_PAIR_IN ? (first + xr1) : (pairs[first + xr1] / a.topk)) : 0u;
  device const uint4* x_ptr0 = X + uint64_t(x_src0) * k8 + xc;
  device const uint4* x_ptr1 = X + uint64_t(x_src1) * k8 + xc;
  const uint xs_off0 = xr0 * LD + xc * 8u;
  const uint xs_off1 = xr1 * LD + xc * 8u;

  const uint wr = tid >> 1u, wh = tid & 1u, gn = n0 + wr;
  const bool w_ok = gn < a.N;
  device const uint2* wq_row = Wq + (uint64_t(e) * a.N + (w_ok ? gn : 0u)) * (ng * 2u) + wh;
  device const uchar* ws_row = Ws + (uint64_t(e) * a.N + (w_ok ? gn : 0u)) * ng;
  const uint ws_off = wr * LD + wh * 16u;

  const uint sg_m = (sg >> 1u) * 32u, sg_n = (sg & 1u) * 32u;
  const short2 hm = m5_nax_home(ushort(lane));
  const uint hy = uint(hm.y), hx = uint(hm.x);

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto la = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto rb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(la)>, metal::remove_addrspace_t<decltype(rb)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(la)>, metal::remove_addrspace_t<decltype(rb)>, float>();
  #pragma clang loop unroll(full)
  for (short i = 0; i < 16; ++i) { acc0[i] = 0.0f; acc1[i] = 0.0f; }

  const bfloat4 zbf = bfloat4(bfloat(0.0f));
  const uint x_sg_off = (sg_m + hy) * LD + hx;
  const uint w_sg_off = (sg_n + hy) * LD + hx;

  if (ng > 0u) {
    *(threadgroup uint4*)(Xs[0] + xs_off0) = x_ok0 ? x_ptr0[0] : uint4(0u);
    *(threadgroup uint4*)(Xs[0] + xs_off1) = x_ok1 ? x_ptr1[0] : uint4(0u);
    threadgroup bfloat4* ws0 = (threadgroup bfloat4*)(Ws_tg[0] + ws_off);
    if (w_ok) {
      m5_store_fp4_16(ws0, wq_row[0], m5_e8m0(ws_row[0]));
    } else {
      ws0[0] = zbf; ws0[1] = zbf; ws0[2] = zbf; ws0[3] = zbf;
    }
  }

  for (uint g = 0u; g < ng; ++g) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint cur = g & 1u;
    const uint g1 = g + 1u;
    const bool has_next = g1 < ng;
    uint4 nx0 = uint4(0u), nx1 = uint4(0u);
    uint2 nq = uint2(0u);
    uchar ns = 0u;
    if (has_next) {
      if (x_ok0) nx0 = x_ptr0[g1 * 4u];
      if (x_ok1) nx1 = x_ptr1[g1 * 4u];
      if (w_ok) {
        nq = wq_row[g1 * 2u];
        ns = ws_row[g1];
      }
    }

    if (sg_m < rn) {
      const threadgroup bfloat* wp_0 = Ws_tg[cur] + w_sg_off;
      const threadgroup bfloat* xp_c = Xs[cur] + x_sg_off;
      #pragma clang loop unroll(full)
      for (uint kk = 0u; kk < 32u; kk += 16u) {
        const bfloat4 b0 = *(const threadgroup bfloat4*)(wp_0 + kk);
        const bfloat4 b1 = *(const threadgroup bfloat4*)(wp_0 + 8u * LD + kk);
        const bfloat4 b2 = *(const threadgroup bfloat4*)(wp_0 + 16u * LD + kk);
        const bfloat4 b3 = *(const threadgroup bfloat4*)(wp_0 + 24u * LD + kk);
        rb[0] = b0[0]; rb[1] = b0[1]; rb[2] = b0[2]; rb[3] = b0[3];
        rb[4] = b1[0]; rb[5] = b1[1]; rb[6] = b1[2]; rb[7] = b1[3];
        rb[8] = b2[0]; rb[9] = b2[1]; rb[10] = b2[2]; rb[11] = b2[3];
        rb[12] = b3[0]; rb[13] = b3[1]; rb[14] = b3[2]; rb[15] = b3[3];
        const bfloat4 a0 = *(const threadgroup bfloat4*)(xp_c + kk);
        const bfloat4 a1 = *(const threadgroup bfloat4*)(xp_c + 8u * LD + kk);
        la[0] = a0[0]; la[1] = a0[1]; la[2] = a0[2]; la[3] = a0[3];
        la[4] = a1[0]; la[5] = a1[1]; la[6] = a1[2]; la[7] = a1[3];
        op.run(la, rb, acc0);
        if (sg_m + 16u < rn) {
          const bfloat4 a2 = *(const threadgroup bfloat4*)(xp_c + 16u * LD + kk);
          const bfloat4 a3 = *(const threadgroup bfloat4*)(xp_c + 24u * LD + kk);
          la[0] = a2[0]; la[1] = a2[1]; la[2] = a2[2]; la[3] = a2[3];
          la[4] = a3[0]; la[5] = a3[1]; la[6] = a3[2]; la[7] = a3[3];
          op.run(la, rb, acc1);
        }
      }
    }

    if (has_next) {
      const uint next = cur ^ 1u;
      *(threadgroup uint4*)(Xs[next] + xs_off0) = nx0;
      *(threadgroup uint4*)(Xs[next] + xs_off1) = nx1;
      threadgroup bfloat4* ws_dst = (threadgroup bfloat4*)(Ws_tg[next] + ws_off);
      if (w_ok) {
        m5_store_fp4_16(ws_dst, nq, m5_e8m0(ns));
      } else {
        ws_dst[0] = zbf; ws_dst[1] = zbf; ws_dst[2] = zbf; ws_dst[3] = zbf;
      }
    }
  }

  const uint c_lo = n0 + sg_n + hx, c_hi = c_lo + 16u;
  auto store_row = [&](uint rr, float4 v0, float4 v1) {
    if (rr >= rn) return;
    if (ACT) {
      v0.x = m5_clamped_relu2(v0.x, a.clamp_scale); v0.y = m5_clamped_relu2(v0.y, a.clamp_scale);
      v0.z = m5_clamped_relu2(v0.z, a.clamp_scale); v0.w = m5_clamped_relu2(v0.w, a.clamp_scale);
      v1.x = m5_clamped_relu2(v1.x, a.clamp_scale); v1.y = m5_clamped_relu2(v1.y, a.clamp_scale);
      v1.z = m5_clamped_relu2(v1.z, a.clamp_scale); v1.w = m5_clamped_relu2(v1.w, a.clamp_scale);
    }
    device bfloat* yr = Y + uint64_t(first + rr) * a.N;
    if (c_lo + 4u <= a.N) *(device bfloat4*)(yr + c_lo) = bfloat4(v0);
    if (c_hi + 4u <= a.N) *(device bfloat4*)(yr + c_hi) = bfloat4(v1);
  };
  store_row(sg_m + hy, float4(acc0[0], acc0[1], acc0[2], acc0[3]), float4(acc0[8], acc0[9], acc0[10], acc0[11]));
  store_row(sg_m + hy + 8u, float4(acc0[4], acc0[5], acc0[6], acc0[7]), float4(acc0[12], acc0[13], acc0[14], acc0[15]));
  store_row(sg_m + 16u + hy, float4(acc1[0], acc1[1], acc1[2], acc1[3]), float4(acc1[8], acc1[9], acc1[10], acc1[11]));
  store_row(sg_m + 24u + hy, float4(acc1[4], acc1[5], acc1[6], acc1[7]), float4(acc1[12], acc1[13], acc1[14], acc1[15]));
}

template [[host_name("m5_mxfp4_nax64_w1")]] kernel void m5_mxfp4_nax64_impl<true, false>(
    device const uint4*, device const uint2*, device const uchar*, device const uint*,
    device const uint*, device const uint*, device bfloat*, constant Mxfp4Args&, uint2, uint, uint, uint);
template [[host_name("m5_mxfp4_nax64_w2")]] kernel void m5_mxfp4_nax64_impl<false, true>(
    device const uint4*, device const uint2*, device const uchar*, device const uint*,
    device const uint*, device const uint*, device bfloat*, constant Mxfp4Args&, uint2, uint, uint, uint);
#endif

struct CombineArgs {
  uint rows, D, topk, use_where;
  float eps;
};

// Combine routed expert outputs in latent space, round to BF16, then RMSNorm with routed_expert_norm. Register-buf.
[[kernel, max_total_threads_per_threadgroup(256)]] void m5_moe_combine_norm(
    device const bfloat* z [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const uint* where [[buffer(2)]],
    device const bfloat* norm_w [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    device float* out_xsum [[buffer(5)]],
    constant CombineArgs& a [[buffer(6)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  const uint topk = a.topk;
  const uint p0 = r * topk;
  float wk[16];
  uint pk[16];
  for (uint k = 0u; k < topk; ++k) {
    wk[k] = w[p0 + k];
    pk[k] = a.use_where ? where[p0 + k] : (p0 + k);
  }
  device bfloat* dst = out + uint64_t(r) * a.D;
  float buf[8]; // D=768 / 256 = 3 elements/thread
  float sum2 = 0.0f;
  uint n_it = 0u;
  for (uint d = tid; d < a.D; d += 256u) {
    float s = 0.0f;
    for (uint k = 0u; k < topk; ++k) {
      s = fma(wk[k], float(z[uint64_t(pk[k]) * a.D + d]), s);
    }
    const float sb = float(bfloat(s));
    buf[n_it++] = sb;
    sum2 = fma(sb, sb, sum2);
  }
  threadgroup float tgs[8];
  const float ss = simd_sum(sum2);
  if (lane == 0u) tgs[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = tgs[0] + tgs[1] + tgs[2] + tgs[3] + tgs[4] + tgs[5] + tgs[6] + tgs[7];
  const float inv = metal::rsqrt(total / float(a.D) + a.eps);
  uint it = 0u;
  for (uint d = tid; d < a.D; d += 256u) {
    const bfloat ov = bfloat(buf[it++] * inv * float(norm_w[d]));
    dst[d] = ov;
    const float s32 = simd_sum(float(ov));
    if (r < 16u && lane == 0u) out_xsum[(d >> 5u) * 16u + r] = s32;
  }
}

