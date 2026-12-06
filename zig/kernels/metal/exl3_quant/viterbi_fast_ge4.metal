// Specialized 12-bit SRAM DDFSE Viterbi kernels for k >= 4 (9.9 KiB SRAM -> 3 TGs/core, 2 barriers/step).

// Single-buffered bank-swizzled DP step for k >= 4 (register out_c, simd_shuffle_xor for k=4, half2 mul1 FMAs).
template <bool RecordPred, uint Cb, uint FixedK>
inline void tf_exl3q_fast_dp_step_ge4_cb(threadgroup half* tg_cost,
                                         threadgroup float* tg_sg_min,
                                         device uchar* pred_row,
                                         float target,
                                         thread float& prev_min,
                                         uint k_dyn,
                                         uint pred_pack_shift,
                                         uint sg,
                                         uint lane) {
  const uint k = (FixedK != 0u) ? FixedK : k_dyn;
  const float abs_t = fabs(target);
  const float ob = (abs_t > 4.5f) ? ((abs_t - 4.5f) * (abs_t - 4.5f)) : 0.0f;
  const half h_prev = half(fmin(prev_min, 60000.0f));
  const half h_ob = half(fmin(ob, 60000.0f));
  const half h_scale = as_type<half>(ushort(0x1EEEu));
  const half h_off = half(clamp(float(as_type<half>(ushort(0xC931u))) - target, -120.0f, 120.0f));
  const half h_target = half(clamp(target, -120.0f, 120.0f));

  half out_c[16];
  half local_min = half(INFINITY);

  if (k == 4u) {
    const uint r = lane & 15u;
    const half2 h_scale2 = half2(h_scale);
    const half2 h_off2 = half2(h_off);
    for (uint g = 0u; g < 16u; ++g) {
      const uint s_base = (g << 8) + (sg << 5);
      const uint s12 = s_base + lane;
      const uint q = s12 >> 4;
      const half raw_pc = tg_cost[tf_exl3q_cost_idx(q | (r << 8))];
      const half my_pc = (raw_pc < half(INFINITY)) ? fmax(raw_pc - h_prev, half(0.0h)) : half(INFINITY);
      half best_total = half(INFINITY);
      uint best_u = 0u;
      if (Cb == 2u) {
        const uint x_base = s12 * 0x83DCD12Du;
        const uint base_h = 1024u + (x_base & 255u);
        if (!RecordPred) {
          half2 best2 = half2(INFINITY);
          #pragma unroll
          for (uint j = 0u; j < 8u; ++j) {
            const uint u0 = r ^ (2u * j);
            const uint u1 = r ^ (2u * j + 1u);
            const half2 pc2 = half2(simd_shuffle_xor(my_pc, ushort(2u * j)),
                                    simd_shuffle_xor(my_pc, ushort(2u * j + 1u)));
            const uchar4 b0 = as_type<uchar4>(x_base + u0 * 0xCD12D000u);
            const uchar4 b1 = as_type<uchar4>(x_base + u1 * 0xCD12D000u);
            const half2 h2 = half2(half(base_h + uint(b0.y) + uint(b0.z) + uint(b0.w)),
                                   half(base_h + uint(b1.y) + uint(b1.z) + uint(b1.w)));
            const half2 diff2 = fma(h2, h_scale2, h_off2);
            best2 = fmin(best2, fma(diff2, diff2, pc2));
          }
          best_total = fmin(best2.x, best2.y);
        } else {
          #pragma unroll
          for (uint j = 0u; j < 8u; ++j) {
            const uint u0 = r ^ (2u * j);
            const uint u1 = r ^ (2u * j + 1u);
            const half2 pc2 = half2(simd_shuffle_xor(my_pc, ushort(2u * j)),
                                    simd_shuffle_xor(my_pc, ushort(2u * j + 1u)));
            const uchar4 b0 = as_type<uchar4>(x_base + u0 * 0xCD12D000u);
            const uchar4 b1 = as_type<uchar4>(x_base + u1 * 0xCD12D000u);
            const half2 h2 = half2(half(base_h + uint(b0.y) + uint(b0.z) + uint(b0.w)),
                                   half(base_h + uint(b1.y) + uint(b1.z) + uint(b1.w)));
            const half2 diff2 = fma(h2, h_scale2, h_off2);
            const half2 tot2 = fma(diff2, diff2, pc2);
            const bool y_lt = (tot2.y < tot2.x);
            const half pmin = y_lt ? tot2.y : tot2.x;
            const uint pu = y_lt ? u1 : u0;
            if (pmin < best_total) {
              best_total = pmin;
              best_u = pu;
            }
          }
        }
      } else {
        #pragma unroll
        for (uint u = 0u; u < 16u; ++u) {
          const uint ur = r ^ u;
          const half pc = simd_shuffle_xor(my_pc, ushort(u));
          const half diff = h_target - tf_exl3q_fast_value_cb<Cb>(ushort((ur << 12) | s12));
          const half total = fma(diff, diff, pc);
          if (total < best_total) {
            best_total = total;
            best_u = ur;
          }
        }
      }
      if (RecordPred) {
        uint p2 = (best_u & 0xFu) | ((simd_shuffle_down(best_u, 1u) & 0xFu) << 4);
        uint p4 = p2 | (simd_shuffle_down(p2, 2u) << 8);
        uint p8 = p4 | (simd_shuffle_down(p4, 4u) << 16);
        if ((lane & 7u) == 0u) {
          ((device uint*)pred_row)[(s_base + lane) >> 3] = p8;
        }
      }
      const half h_stored = (best_total < half(INFINITY))
                                ? fmin(fmax(best_total - h_ob, half(0.0h)), half(60000.0h))
                                : half(INFINITY);
      out_c[g] = h_stored;
      local_min = fmin(local_min, h_stored);
    }
  } else {
    const uint q_count = 1u << (12u - k);
    const uint branch = 1u << k;
    const uint h_lane = lane & 15u;
    const half2 h_scale2 = half2(h_scale);
    const half2 h_off2 = half2(h_off);
    for (uint g = 0u; g < 16u; ++g) {
      const uint s_base = (g << 8) + (sg << 5);
      const uint s12 = s_base + lane;
      const uint q = s12 >> k;
      half my_ph = half(INFINITY);
      uint my_hu = h_lane;
      if (lane < 16u) {
        for (uint u = h_lane; u < branch; u += 16u) {
          const half c = tg_cost[tf_exl3q_cost_idx(q + u * q_count)];
          if (c < my_ph) {
            my_ph = c;
            my_hu = u;
          }
        }
        my_ph = (my_ph < half(INFINITY)) ? fmax(my_ph - h_prev, half(0.0h)) : half(INFINITY);
      }
      half best_total = half(INFINITY);
      uint best_h = 0u;
      if (Cb == 2u) {
        const uint x_base = s12 * 0x83DCD12Du;
        const uint base_h = 1024u + (x_base & 255u);
        if (!RecordPred) {
          half2 best2 = half2(INFINITY);
          #pragma unroll
          for (uint j = 0u; j < 8u; ++j) {
            const uint h0 = 2u * j;
            const uint h1 = 2u * j + 1u;
            const half2 pc2 = half2(simd_shuffle(my_ph, ushort(h0)), simd_shuffle(my_ph, ushort(h1)));
            const uchar4 b0 = as_type<uchar4>(x_base + h0 * 0xCD12D000u);
            const uchar4 b1 = as_type<uchar4>(x_base + h1 * 0xCD12D000u);
            const half2 h2 = half2(half(base_h + uint(b0.y) + uint(b0.z) + uint(b0.w)),
                                   half(base_h + uint(b1.y) + uint(b1.z) + uint(b1.w)));
            const half2 diff2 = fma(h2, h_scale2, h_off2);
            best2 = fmin(best2, fma(diff2, diff2, pc2));
          }
          best_total = fmin(best2.x, best2.y);
        } else {
          #pragma unroll
          for (uint j = 0u; j < 8u; ++j) {
            const uint h0 = 2u * j;
            const uint h1 = 2u * j + 1u;
            const half2 pc2 = half2(simd_shuffle(my_ph, ushort(h0)), simd_shuffle(my_ph, ushort(h1)));
            const uchar4 b0 = as_type<uchar4>(x_base + h0 * 0xCD12D000u);
            const uchar4 b1 = as_type<uchar4>(x_base + h1 * 0xCD12D000u);
            const half2 h2 = half2(half(base_h + uint(b0.y) + uint(b0.z) + uint(b0.w)),
                                   half(base_h + uint(b1.y) + uint(b1.z) + uint(b1.w)));
            const half2 diff2 = fma(h2, h_scale2, h_off2);
            const half2 tot2 = fma(diff2, diff2, pc2);
            const bool y_lt = (tot2.y < tot2.x);
            const half pmin = y_lt ? tot2.y : tot2.x;
            const uint ph = y_lt ? h1 : h0;
            if (pmin < best_total) {
              best_total = pmin;
              best_h = ph;
            }
          }
        }
      } else {
        #pragma unroll
        for (uint h = 0u; h < 16u; ++h) {
          const half pc = simd_shuffle(my_ph, ushort(h));
          const half diff = h_target - tf_exl3q_fast_value_cb<Cb>(ushort((h << 12) | s12));
          const half total = fma(diff, diff, pc);
          if (total < best_total) {
            best_total = total;
            best_h = h;
          }
        }
      }
      if (RecordPred) {
        const uint best_u = simd_shuffle(my_hu, ushort(best_h));
        tf_exl3q_fast_store_pred(pred_row, s_base, lane, best_u, pred_pack_shift);
      }
      const half h_stored = (best_total < half(INFINITY))
                                ? fmin(fmax(best_total - h_ob, half(0.0h)), half(60000.0h))
                                : half(INFINITY);
      out_c[g] = h_stored;
      local_min = fmin(local_min, h_stored);
    }
  }

  const float smin = simd_min(float(local_min));
  if (lane == 0u) tg_sg_min[sg] = smin;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint g = 0u; g < 16u; ++g) {
    const uint s12 = (g << 8) + (sg << 5) + lane;
    tg_cost[tf_exl3q_cost_idx(s12)] = out_c[g];
  }
  float step_min = tg_sg_min[0];
  for (uint i = 1u; i < 8u; ++i) step_min = fmin(step_min, tg_sg_min[i]);
  prev_min = isfinite(step_min) ? step_min : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <bool RecordPred, uint FixedCb, uint FixedK>
inline void tf_exl3q_fast_dp_step_ge4(threadgroup half* tg_cost,
                                      threadgroup float* tg_sg_min,
                                      device uchar* pred_row,
                                      float target,
                                      thread float& prev_min,
                                      uint k,
                                      uint codebook,
                                      uint pred_pack_shift,
                                      uint sg,
                                      uint lane) {
  if (FixedCb != 255u) {
    tf_exl3q_fast_dp_step_ge4_cb<RecordPred, FixedCb, FixedK>(
        tg_cost, tg_sg_min, pred_row, target, prev_min, k, pred_pack_shift, sg, lane);
    return;
  }
  if (codebook == 2u) {
    tf_exl3q_fast_dp_step_ge4_cb<RecordPred, 2u, FixedK>(
        tg_cost, tg_sg_min, pred_row, target, prev_min, k, pred_pack_shift, sg, lane);
  } else if (codebook == 1u) {
    tf_exl3q_fast_dp_step_ge4_cb<RecordPred, 1u, FixedK>(
        tg_cost, tg_sg_min, pred_row, target, prev_min, k, pred_pack_shift, sg, lane);
  } else {
    tf_exl3q_fast_dp_step_ge4_cb<RecordPred, 0u, FixedK>(
        tg_cost, tg_sg_min, pred_row, target, prev_min, k, pred_pack_shift, sg, lane);
  }
}

struct TfExl3qFastGe4Shared {
  half tg_cost[4112];
  float tg_target[256];
  float tg_sg_min[8];
  uint tg_sg_arg[8];
  ushort tg_emitted[256];
  uint tg_words32[64];
};

// Templated 12-bit SRAM unfactored DDFSE Viterbi for k >= 4 (9.9 KiB SRAM -> 3 TGs/core, 2 barriers/step).
template <uint FixedCb, uint FixedK>
inline void tf_exl3q_viterbi_ge4_impl(
    const device float* w_in,
    device float* w_hat,
    device short* trellis_out,
    device uchar* pred_buf,
    constant TfExl3qFastViterbiArgs& a,
    threadgroup TfExl3qFastGe4Shared& sh,
    uint tid,
    uint lane,
    uint sg,
    uint tg) {
  if (tg >= a.batch_tiles) return;

  threadgroup half* tg_cost = sh.tg_cost;
  threadgroup float* tg_target = sh.tg_target;
  threadgroup float* tg_sg_min = sh.tg_sg_min;
  threadgroup uint* tg_sg_arg = sh.tg_sg_arg;
  threadgroup ushort* tg_emitted = sh.tg_emitted;
  threadgroup uint* tg_words32 = sh.tg_words32;

  const uint trellis_idx = a.trellis_base + tg;
  uint row_base;
  uint hat_row_base;
  uint col_base;
  if (a.strip_row == 0xFFFFFFFFu) {
    const uint tiles_n = a.n >> 4;
    const uint tk = trellis_idx / tiles_n;
    const uint tn = trellis_idx - tk * tiles_n;
    row_base = tk << 4;
    hat_row_base = row_base;
    col_base = tn << 4;
  } else {
    row_base = a.strip_row;
    hat_row_base = a.hat_row;
    col_base = (a.tile_n_start + tg) << 4;
  }

  const uint pl = tid >> 3;
  const uint pj = tid & 7u;
  const uint p_row = 2u * (pl & 3u) + (pj & 1u) + 8u * ((pj >> 1) & 1u);
  const uint p_col = (pl >> 2) + 8u * (pj >> 2);
  tg_target[tid] = w_in[ulong(row_base + p_row) * ulong(a.n) + ulong(col_base + p_col)];

  const uint k = (FixedK != 0u) ? FixedK : (a.halves >> 1);
  const uint cb = (FixedCb != 255u) ? FixedCb : a.codebook;
  const uint pshift = (FixedK == 4u) ? 1u : ((FixedK >= 5u) ? 0u : a.pred_pack_shift);
  const uint q_stride_bytes = a.q_stride >> pshift;
  device uchar* pred_tile = pred_buf + ulong(tg) * 256ul * ulong(q_stride_bytes);

  for (uint s12 = tid; s12 < 4096u; s12 += 256u) {
    tg_cost[tf_exl3q_cost_idx(s12)] = half(0.0h);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float prev_min = 0.0f;
  for (uint p = 192u; p < 256u; ++p) {
    tf_exl3q_fast_dp_step_ge4<false, FixedCb, FixedK>(
        tg_cost, tg_sg_min, pred_tile, tg_target[p], prev_min, k, cb, pshift, sg, lane);
  }

  half t_best = half(INFINITY);
  uint t_arg = 0u;
  for (uint s12 = tid; s12 < 4096u; s12 += 256u) {
    const half c = tg_cost[tf_exl3q_cost_idx(s12)];
    if (c < t_best) {
      t_best = c;
      t_arg = s12;
    }
  }
  const float sg_best = simd_min(float(t_best));
  const uint sg_arg = simd_min((float(t_best) == sg_best) ? t_arg : 0xFFFFFFFFu);
  if (lane == 0u) {
    tg_sg_min[sg] = sg_best;
    tg_sg_arg[sg] = sg_arg;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float g_best = tg_sg_min[0];
  uint anchor12 = tg_sg_arg[0];
  for (uint i = 1u; i < 8u; ++i) {
    const float ov = tg_sg_min[i];
    const uint oi = tg_sg_arg[i];
    if (ov < g_best || (ov == g_best && oi < anchor12)) {
      g_best = ov;
      anchor12 = oi;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint s12 = tid; s12 < 4096u; s12 += 256u) {
    tg_cost[tf_exl3q_cost_idx(s12)] = (s12 == anchor12) ? half(0.0h) : half(INFINITY);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  prev_min = 0.0f;
  for (uint p = 0u; p < 255u; ++p) {
    device uchar* pred_row = pred_tile + ulong(p) * ulong(q_stride_bytes);
    tf_exl3q_fast_dp_step_ge4<true, FixedCb, FixedK>(
        tg_cost, tg_sg_min, pred_row, tg_target[p], prev_min, k, cb, pshift, sg, lane);
  }

  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint s12 = anchor12;
    {
      const uint q = s12 >> k;
      const uint q_count = 1u << (12u - k);
      const uint branch = 1u << k;
      float best_any_c = INFINITY;
      uint best_any_u = 0u;
      for (uint u = 0u; u < branch; ++u) {
        const uint bp = q + u * q_count;
        const float pc = float(tg_cost[tf_exl3q_cost_idx(bp)]);
        if (pc >= INFINITY) continue;
        const uint nh4 = u & 0xFu;
        const uint s16 = (nh4 << 12) | s12;
        const float diff = tg_target[255] - float(tf_exl3q_fast_value(ushort(s16), cb));
        const float total = fma(diff, diff, pc - prev_min);
        if (total < best_any_c) {
          best_any_c = total;
          best_any_u = u;
        }
      }
      tg_emitted[255] = ushort(s12 & ((1u << k) - 1u));
      s12 = (q | (best_any_u << (12u - k))) & 0xFFFu;
    }
    const uint mask = (1u << k) - 1u;
    for (uint rev = 1u; rev < 256u; ++rev) {
      const uint step = 255u - rev;
      const uint q = s12 >> k;
      tg_emitted[step] = ushort(s12 & mask);
      const uchar pb = pred_tile[ulong(step) * ulong(q_stride_bytes) + (s12 >> pshift)];
      const uint u = (pshift == 1u) ? uint((pb >> ((s12 & 1u) << 2)) & 0xFu) : uint(pb);
      s12 = (q | (u << (12u - k))) & 0xFFFu;
    }

    const uint n_u32 = a.halves * 4u;
    for (uint i = 0u; i < n_u32; ++i) tg_words32[i] = 0u;
    uint bit_pos = 0u;
    for (uint p = 0u; p < 256u; ++p) {
      const uint chunk = uint(tg_emitted[p]) & mask;
      for (uint b = 0u; b < k; ++b) {
        const uint bit = (chunk >> (k - 1u - b)) & 1u;
        const uint wi = bit_pos >> 5;
        const uint shift = 31u - (bit_pos & 31u);
        tg_words32[wi] |= bit << shift;
        bit_pos += 1u;
      }
    }
    const ulong out_base = ulong(trellis_idx) * ulong(a.halves * 8u);
    for (uint i = 0u; i < n_u32; ++i) {
      const uint w32 = tg_words32[i];
      trellis_out[out_base + 2ul * i] = as_type<short>(ushort(w32 & 0xFFFFu));
      trellis_out[out_base + 2ul * i + 1ul] = as_type<short>(ushort(w32 >> 16));
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (a.write_deq != 0u) {
    const uint ring = 128u * a.halves;
    const uint end = ((tid + 1u) * a.halves) >> 1;
    const uint start = (end + ring - 16u) % ring;
    const uint wi = start >> 5;
    const uint off = start & 31u;
    const uint lo = tg_words32[wi];
    ushort s16;
    if (off <= 16u) {
      s16 = ushort(lo >> (16u - off));
    } else {
      const uint hi = tg_words32[(wi + 1u) % (a.halves * 4u)];
      s16 = ushort((lo << (off - 16u)) | (hi >> (48u - off)));
    }
    w_hat[ulong(hat_row_base + p_row) * ulong(a.n) + ulong(col_base + p_col)] =
        float(tf_exl3q_fast_value(s16, cb));
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_viterbi_tiles_fast_ge4(
    const device float* w_in [[buffer(0)]],
    device float* w_hat [[buffer(1)]],
    device short* trellis_out [[buffer(2)]],
    device uchar* pred_buf [[buffer(3)]],
    constant TfExl3qFastViterbiArgs& a [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  threadgroup TfExl3qFastGe4Shared sh;
  tf_exl3q_viterbi_ge4_impl<255u, 0u>(w_in, w_hat, trellis_out, pred_buf, a, sh, tid, lane, sg, tg);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_viterbi_tiles_fast_k4_mul1(
    const device float* w_in [[buffer(0)]],
    device float* w_hat [[buffer(1)]],
    device short* trellis_out [[buffer(2)]],
    device uchar* pred_buf [[buffer(3)]],
    constant TfExl3qFastViterbiArgs& a [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  threadgroup TfExl3qFastGe4Shared sh;
  tf_exl3q_viterbi_ge4_impl<2u, 4u>(w_in, w_hat, trellis_out, pred_buf, a, sh, tid, lane, sg, tg);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_viterbi_tiles_fast_k5_mul1(
    const device float* w_in [[buffer(0)]],
    device float* w_hat [[buffer(1)]],
    device short* trellis_out [[buffer(2)]],
    device uchar* pred_buf [[buffer(3)]],
    constant TfExl3qFastViterbiArgs& a [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  threadgroup TfExl3qFastGe4Shared sh;
  tf_exl3q_viterbi_ge4_impl<2u, 5u>(w_in, w_hat, trellis_out, pred_buf, a, sh, tid, lane, sg, tg);
}
