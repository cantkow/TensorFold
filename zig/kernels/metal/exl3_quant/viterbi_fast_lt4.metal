// Specialized 12-bit SRAM DDFSE Viterbi kernels for 2.0-3.5 bpw mul1 (halves 4..7, 9.6 KiB TG SRAM).

struct TfExl3qFastLt4Shared256 {
  union {
    struct {
      half tg_cost[4112];
      uchar tg_hi2[1028];
    } dp;
    struct {
      ushort tg_emitted[256];
      uint tg_words32[64];
    } pk;
  } u;
  half tg_target[256];
  float tg_sg_min[8];
  uint tg_sg_arg[8];
};

struct TfExl3qFastLt4Shared512 {
  union {
    struct {
      half tg_cost[4112];
      uchar tg_hi2[1028];
    } dp;
    struct {
      ushort tg_emitted[256];
      uint tg_words32[64];
    } pk;
  } u;
  half tg_target[256];
  float tg_sg_min[16];
  uint tg_sg_arg[16];
};

inline uint tf_exl3q_hi2_idx(uint byte_idx) {
  return byte_idx + (byte_idx >> 8);
}

inline half4 tf_exl3q_mul1_diff4(uint base_x, uint4 nh4, half4 h_scale4, half4 h_off4) {
  const uint4 x = uint4(base_x) + nh4 * 0xCD12D000u;
  const uint4 t = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu);
  const ushort4 h = ushort4((t + (t >> 16)) & 0xFFFFu);
  return fma(as_type<half4>(ushort4(0x6400u) | h), h_scale4, h_off4);
}

template <uint TgThreads, uint K, bool RecordPred>
inline void tf_exl3q_fast_dp_step_mul1(threadgroup half* tg_cost,
                                       threadgroup uchar* tg_hi2,
                                       threadgroup float* tg_sg_min,
                                       device uchar* pred_row,
                                       half target_h,
                                       thread float& prev_min,
                                       uint pred_pack_shift,
                                       uint sg,
                                       uint lane) {
  constexpr uint SgCount = TgThreads / 32u;
  constexpr uint GCount = 4096u / TgThreads;
  constexpr uint Branch = 1u << K;
  constexpr uint RMask = Branch - 1u;
  constexpr uint ShiftHi = 12u - K;

  const float target = float(target_h);
  const float abs_t = fabs(target);
  const float ob = (abs_t > 4.5f) ? ((abs_t - 4.5f) * (abs_t - 4.5f)) : 0.0f;
  const half h_prev = half(fmin(prev_min, 60000.0f));
  const half h_ob = half(fmin(ob, 60000.0f));
  const half4 h_scale4 = half4(as_type<half>(ushort(0x1EEEu)));
  const half4 h_off4 = half4(half(clamp(float(as_type<half>(ushort(0xC931u))) - target, -120.0f, 120.0f)));

  half out_c[GCount];
  uint out_h2 = 0u;
  half local_min = half(INFINITY);
  const uint r = lane & RMask;

  for (uint g = 0u; g < GCount; ++g) {
    const uint s_base = g * TgThreads + (sg << 5);
    const uint s12 = s_base + lane;
    const uint q = s12 >> K;
    const uint pred_s12 = q | (r << ShiftHi);
    const half raw_pc = tg_cost[tf_exl3q_cost_idx(pred_s12)];
    const half my_pc = (raw_pc < half(INFINITY)) ? fmax(raw_pc - h_prev, half(0.0h)) : half(INFINITY);
    const uint pred_hi2 =
        (K == 4u) ? 0u : ((uint(tg_hi2[tf_exl3q_hi2_idx(pred_s12 >> 2)]) >> ((pred_s12 & 3u) << 1)) & 3u);
    const uint my_nh4 = (K == 4u) ? r : (((pred_hi2 << K) | r) & 0xFu);
    const uint base_x = s12 * 0x83DCD12Du;

    half best_total;
    uint best_hi2;
    if (!RecordPred) {
      uint b0 = 0x1F003u, b1 = 0x1F003u, b2 = 0x1F003u, b3 = 0x1F003u;
      #pragma unroll
      for (uint j = 0u; j < (Branch >> 2); ++j) {
        const uint c0 = 4u * j + 0u, c1 = 4u * j + 1u, c2 = 4u * j + 2u, c3 = 4u * j + 3u;
        const half4 pc4 = half4(simd_shuffle_xor(my_pc, ushort(c0)), simd_shuffle_xor(my_pc, ushort(c1)),
                                simd_shuffle_xor(my_pc, ushort(c2)), simd_shuffle_xor(my_pc, ushort(c3)));
        const uint4 nh4 = (K == 4u)
                              ? uint4(r ^ c0, r ^ c1, r ^ c2, r ^ c3)
                              : uint4(simd_shuffle_xor(my_nh4, ushort(c0)), simd_shuffle_xor(my_nh4, ushort(c1)),
                                      simd_shuffle_xor(my_nh4, ushort(c2)), simd_shuffle_xor(my_nh4, ushort(c3)));
        const half4 diff4 = tf_exl3q_mul1_diff4(base_x, nh4, h_scale4, h_off4);
        const ushort4 u4 = as_type<ushort4>(fma(diff4, diff4, pc4));
        b0 = min(b0, (uint(u4.x) << 2) | (nh4.x & 3u));
        b1 = min(b1, (uint(u4.y) << 2) | (nh4.y & 3u));
        b2 = min(b2, (uint(u4.z) << 2) | (nh4.z & 3u));
        b3 = min(b3, (uint(u4.w) << 2) | (nh4.w & 3u));
      }
      const uint best = min(min(b0, b1), min(b2, b3));
      best_total = as_type<half>(ushort(best >> 2));
      best_hi2 = best & 3u;
    } else {
      uint b0 = 0x1F003Fu, b1 = 0x1F003Fu, b2 = 0x1F003Fu, b3 = 0x1F003Fu;
      #pragma unroll
      for (uint j = 0u; j < (Branch >> 2); ++j) {
        const uint c0 = 4u * j + 0u, c1 = 4u * j + 1u, c2 = 4u * j + 2u, c3 = 4u * j + 3u;
        const half4 pc4 = half4(simd_shuffle_xor(my_pc, ushort(c0)), simd_shuffle_xor(my_pc, ushort(c1)),
                                simd_shuffle_xor(my_pc, ushort(c2)), simd_shuffle_xor(my_pc, ushort(c3)));
        const uint4 nh4 = (K == 4u)
                              ? uint4(r ^ c0, r ^ c1, r ^ c2, r ^ c3)
                              : uint4(simd_shuffle_xor(my_nh4, ushort(c0)), simd_shuffle_xor(my_nh4, ushort(c1)),
                                      simd_shuffle_xor(my_nh4, ushort(c2)), simd_shuffle_xor(my_nh4, ushort(c3)));
        const half4 diff4 = tf_exl3q_mul1_diff4(base_x, nh4, h_scale4, h_off4);
        const ushort4 u4 = as_type<ushort4>(fma(diff4, diff4, pc4));
        b0 = min(b0, (uint(u4.x) << 6) | (c0 << 2) | (nh4.x & 3u));
        b1 = min(b1, (uint(u4.y) << 6) | (c1 << 2) | (nh4.y & 3u));
        b2 = min(b2, (uint(u4.z) << 6) | (c2 << 2) | (nh4.z & 3u));
        b3 = min(b3, (uint(u4.w) << 6) | (c3 << 2) | (nh4.w & 3u));
      }
      const uint best = min(min(b0, b1), min(b2, b3));
      best_total = as_type<half>(ushort(best >> 6));
      best_hi2 = best & 3u;
      const uint best_u = r ^ ((best >> 2) & 0xFu);
      if (pred_pack_shift == 2u) {
        const uint p2 = (best_u & 3u) | ((simd_shuffle_down(best_u, 1u) & 3u) << 2);
        const uint p4 = p2 | (simd_shuffle_down(p2, 2u) << 4);
        const uint p8 = p4 | (simd_shuffle_down(p4, 4u) << 8);
        const uint p16 = p8 | (simd_shuffle_down(p8, 8u) << 16);
        const uint q1 = simd_shuffle_down(p16, 16u);
        if (lane == 0u) {
          ((device uint2*)pred_row)[s_base >> 5] = uint2(p16, q1);
        }
      } else {
        const uint p2 = (best_u & 0xFu) | ((simd_shuffle_down(best_u, 1u) & 0xFu) << 4);
        const uint p4 = p2 | (simd_shuffle_down(p2, 2u) << 8);
        const uint p8 = p4 | (simd_shuffle_down(p4, 4u) << 16);
        const uint q1 = simd_shuffle_down(p8, 8u);
        const uint q2 = simd_shuffle_down(p8, 16u);
        const uint q3 = simd_shuffle_down(p8, 24u);
        if (lane == 0u) {
          ((device uint4*)pred_row)[s_base >> 5] = uint4(p8, q1, q2, q3);
        }
      }
    }

    const half h_stored = (best_total < half(INFINITY))
                              ? fmin(fmax(best_total - h_ob, half(0.0h)), half(60000.0h))
                              : half(INFINITY);
    out_c[g] = h_stored;
    out_h2 |= best_hi2 << (g * 2u);
    local_min = fmin(local_min, h_stored);
  }

  const float smin = simd_min(float(local_min));
  if (lane == 0u) tg_sg_min[sg] = smin;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint g = 0u; g < GCount; ++g) {
    const uint s12 = g * TgThreads + (sg << 5) + lane;
    tg_cost[tf_exl3q_cost_idx(s12)] = out_c[g];
    const uint h2 = (out_h2 >> (g * 2u)) & 3u;
    const uint p2 = h2 | (simd_shuffle_down(h2, 1u) << 2);
    const uint p4 = p2 | (simd_shuffle_down(p2, 2u) << 4);
    if ((lane & 3u) == 0u) {
      tg_hi2[tf_exl3q_hi2_idx(s12 >> 2)] = uchar(p4);
    }
  }
  const float step_min = simd_min((lane < SgCount) ? tg_sg_min[lane] : INFINITY);
  prev_min = isfinite(step_min) ? step_min : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint TgThreads, uint Halves, typename SharedT>
inline void tf_exl3q_viterbi_lt4_mul1_impl(
    const device float* w_in,
    device float* w_hat,
    device short* trellis_out,
    device uchar* pred_buf,
    constant TfExl3qFastViterbiArgs& a,
    threadgroup SharedT& sh,
    uint tid,
    uint lane,
    uint sg,
    uint tg) {
  if (tg >= a.batch_tiles) return;
  constexpr uint SgCount = TgThreads / 32u;
  constexpr uint KEven = Halves >> 1;
  constexpr uint KOdd = (Halves & 1u) ? (KEven + 1u) : KEven;
  constexpr uint PShift = (KOdd <= 2u) ? 2u : 1u;

  threadgroup half* tg_cost = sh.u.dp.tg_cost;
  threadgroup uchar* tg_hi2 = sh.u.dp.tg_hi2;
  threadgroup half* tg_target = sh.tg_target;
  threadgroup float* tg_sg_min = sh.tg_sg_min;
  threadgroup uint* tg_sg_arg = sh.tg_sg_arg;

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

  uint p_row = 0u;
  uint p_col = 0u;
  if (tid < 256u) {
    const uint pl = tid >> 3;
    const uint pj = tid & 7u;
    p_row = 2u * (pl & 3u) + (pj & 1u) + 8u * ((pj >> 1) & 1u);
    p_col = (pl >> 2) + 8u * (pj >> 2);
    tg_target[tid] = half(w_in[ulong(row_base + p_row) * ulong(a.n) + ulong(col_base + p_col)]);
  }

  const uint q_stride_bytes = a.q_stride >> PShift;
  device uchar* pred_tile = pred_buf + ulong(tg) * 256ul * ulong(q_stride_bytes);

  for (uint s12 = tid; s12 < 4096u; s12 += TgThreads) {
    tg_cost[tf_exl3q_cost_idx(s12)] = half(0.0h);
    if ((s12 & 3u) == 0u) tg_hi2[tf_exl3q_hi2_idx(s12 >> 2)] = uchar(0u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 1: 64-step warmup (p = 192..255).
  float prev_min = 0.0f;
  for (uint p = 192u; p < 256u; ++p) {
    if (KEven == KOdd || (p & 1u) == 0u) {
      tf_exl3q_fast_dp_step_mul1<TgThreads, KEven, false>(
          tg_cost, tg_hi2, tg_sg_min, pred_tile, tg_target[p], prev_min, PShift, sg, lane);
    } else {
      tf_exl3q_fast_dp_step_mul1<TgThreads, KOdd, false>(
          tg_cost, tg_hi2, tg_sg_min, pred_tile, tg_target[p], prev_min, PShift, sg, lane);
    }
  }

  half t_best = half(INFINITY);
  uint t_arg = 0u;
  for (uint s12 = tid; s12 < 4096u; s12 += TgThreads) {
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
  const float l_ov = (lane < SgCount) ? tg_sg_min[lane] : INFINITY;
  const uint l_oi = (lane < SgCount) ? tg_sg_arg[lane] : 0xFFFFFFFFu;
  const float g_best = simd_min(l_ov);
  const uint anchor12 = simd_min((l_ov == g_best) ? l_oi : 0xFFFFFFFFu);
  const uint anchor_hi2 =
      (uint(tg_hi2[tf_exl3q_hi2_idx(anchor12 >> 2)]) >> ((anchor12 & 3u) << 1)) & 3u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint s12 = tid; s12 < 4096u; s12 += TgThreads) {
    tg_cost[tf_exl3q_cost_idx(s12)] = (s12 == anchor12) ? half(0.0h) : half(INFINITY);
    if ((s12 & 3u) == 0u) {
      uint b = 0u;
      if ((anchor12 >> 2) == (s12 >> 2)) b = anchor_hi2 << ((anchor12 & 3u) << 1);
      tg_hi2[tf_exl3q_hi2_idx(s12 >> 2)] = uchar(b);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  prev_min = 0.0f;
  for (uint p = 0u; p < 255u; ++p) {
    device uchar* pred_row = pred_tile + ulong(p) * ulong(q_stride_bytes);
    if (KEven == KOdd || (p & 1u) == 0u) {
      tf_exl3q_fast_dp_step_mul1<TgThreads, KEven, true>(
          tg_cost, tg_hi2, tg_sg_min, pred_row, tg_target[p], prev_min, PShift, sg, lane);
    } else {
      tf_exl3q_fast_dp_step_mul1<TgThreads, KOdd, true>(
          tg_cost, tg_hi2, tg_sg_min, pred_row, tg_target[p], prev_min, PShift, sg, lane);
    }
  }

  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint s12 = anchor12;
    ushort e255 = 0u;
    {
      constexpr uint k = KOdd;
      constexpr uint k0 = KEven;
      const uint q = s12 >> k;
      constexpr uint q_count = 1u << (12u - k);
      constexpr uint branch = 1u << k;
      constexpr uint mask_hi = (k0 < 4u) ? ((1u << (4u - k0)) - 1u) : 0u;
      const float t255 = float(tg_target[255]);
      float best_match_c = INFINITY;
      uint best_match_u = 0u;
      float best_any_c = INFINITY;
      uint best_any_u = 0u;
      for (uint u = 0u; u < branch; ++u) {
        const uint bp = q + u * q_count;
        const float pc = float(tg_cost[tf_exl3q_cost_idx(bp)]);
        if (pc >= INFINITY) continue;
        const uint bp_hi2 = (uint(tg_hi2[tf_exl3q_hi2_idx(bp >> 2)]) >> ((bp & 3u) << 1)) & 3u;
        const uint nh4 = (((bp_hi2 << 12) | bp) >> (12u - k)) & 0xFu;
        const uint s16 = (nh4 << 12) | s12;
        const float diff = t255 - float(tf_exl3q_fast_value_cb<2u>(ushort(s16)));
        const float total = fma(diff, diff, pc - prev_min);
        if (total < best_any_c) {
          best_any_c = total;
          best_any_u = u;
        }
        if (((nh4 ^ anchor_hi2) & mask_hi) == 0u && total < best_match_c) {
          best_match_c = total;
          best_match_u = u;
        }
      }
      const uint chosen_u = (best_match_c < INFINITY) ? best_match_u : best_any_u;
      e255 = ushort(s12 & ((1u << k) - 1u));
      s12 = (q | (chosen_u << (12u - k))) & 0xFFFu;
    }
    threadgroup ushort* tg_emitted = sh.u.pk.tg_emitted;
    threadgroup uint* tg_words32 = sh.u.pk.tg_words32;
    tg_emitted[255] = e255;
    for (uint rev = 1u; rev < 256u; ++rev) {
      const uint step = 255u - rev;
      const uint k = (step & 1u) ? KOdd : KEven;
      const uint mask = (1u << k) - 1u;
      const uint q = s12 >> k;
      tg_emitted[step] = ushort(s12 & mask);
      const uchar pb = pred_tile[ulong(step) * ulong(q_stride_bytes) + (s12 >> PShift)];
      const uint u = (PShift == 2u) ? uint((pb >> ((s12 & 3u) << 1)) & 3u) : uint((pb >> ((s12 & 1u) << 2)) & 0xFu);
      s12 = (q | (u << (12u - k))) & 0xFFFu;
    }

    constexpr uint n_u32 = Halves * 4u;
    for (uint i = 0u; i < n_u32; ++i) tg_words32[i] = 0u;
    uint bit_pos = 0u;
    for (uint p = 0u; p < 256u; ++p) {
      const uint k = (p & 1u) ? KOdd : KEven;
      const uint chunk = uint(tg_emitted[p]) & ((1u << k) - 1u);
      for (uint b = 0u; b < k; ++b) {
        const uint bit = (chunk >> (k - 1u - b)) & 1u;
        const uint wi = bit_pos >> 5;
        const uint shift = 31u - (bit_pos & 31u);
        tg_words32[wi] |= bit << shift;
        bit_pos += 1u;
      }
    }
    const ulong out_base = ulong(trellis_idx) * ulong(Halves * 8u);
    for (uint i = 0u; i < n_u32; ++i) {
      const uint w32 = tg_words32[i];
      trellis_out[out_base + 2ul * i] = as_type<short>(ushort(w32 & 0xFFFFu));
      trellis_out[out_base + 2ul * i + 1ul] = as_type<short>(ushort(w32 >> 16));
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (a.write_deq != 0u && tid < 256u) {
    threadgroup uint* tg_words32 = sh.u.pk.tg_words32;
    constexpr uint ring = 128u * Halves;
    const uint end = ((tid + 1u) * Halves - ((Halves & 1u) ? ((tid + 1u) & 1u) : 0u)) >> 1;
    const uint start = (end + ring - 16u) % ring;
    const uint wi = start >> 5;
    const uint off = start & 31u;
    const uint lo = tg_words32[wi];
    ushort s16;
    if (off <= 16u) {
      s16 = ushort(lo >> (16u - off));
    } else {
      const uint hi = tg_words32[(wi + 1u) % (Halves * 4u)];
      s16 = ushort((lo << (off - 16u)) | (hi >> (48u - off)));
    }
    w_hat[ulong(hat_row_base + p_row) * ulong(a.n) + ulong(col_base + p_col)] =
        float(tf_exl3q_fast_value_cb<2u>(s16));
  }
}

#define TF_EXL3Q_LT4_KERNEL(NAME, TG, H, SH) \
  [[kernel, max_total_threads_per_threadgroup(TG)]] void NAME( \
      const device float* w_in [[buffer(0)]], \
      device float* w_hat [[buffer(1)]], \
      device short* trellis_out [[buffer(2)]], \
      device uchar* pred_buf [[buffer(3)]], \
      constant TfExl3qFastViterbiArgs& a [[buffer(4)]], \
      const device half* lut_fast [[buffer(5)]], \
      uint tid [[thread_index_in_threadgroup]], \
      uint lane [[thread_index_in_simdgroup]], \
      uint sg [[simdgroup_index_in_threadgroup]], \
      uint tg [[threadgroup_position_in_grid]]) { \
    (void)lut_fast; \
    threadgroup SH sh; \
    tf_exl3q_viterbi_lt4_mul1_impl<TG, H, SH>(w_in, w_hat, trellis_out, pred_buf, a, sh, tid, lane, sg, tg); \
  }

TF_EXL3Q_LT4_KERNEL(tf_exl3q_viterbi_tiles_fast_h4_256, 256u, 4u, TfExl3qFastLt4Shared256)
TF_EXL3Q_LT4_KERNEL(tf_exl3q_viterbi_tiles_fast_h5_256, 256u, 5u, TfExl3qFastLt4Shared256)
TF_EXL3Q_LT4_KERNEL(tf_exl3q_viterbi_tiles_fast_h6_256, 256u, 6u, TfExl3qFastLt4Shared256)
TF_EXL3Q_LT4_KERNEL(tf_exl3q_viterbi_tiles_fast_h7_256, 256u, 7u, TfExl3qFastLt4Shared256)
TF_EXL3Q_LT4_KERNEL(tf_exl3q_viterbi_tiles_fast_h4_512, 512u, 4u, TfExl3qFastLt4Shared512)
TF_EXL3Q_LT4_KERNEL(tf_exl3q_viterbi_tiles_fast_h5_512, 512u, 5u, TfExl3qFastLt4Shared512)
TF_EXL3Q_LT4_KERNEL(tf_exl3q_viterbi_tiles_fast_h6_512, 512u, 6u, TfExl3qFastLt4Shared512)
TF_EXL3Q_LT4_KERNEL(tf_exl3q_viterbi_tiles_fast_h7_512, 512u, 7u, TfExl3qFastLt4Shared512)
#undef TF_EXL3Q_LT4_KERNEL
