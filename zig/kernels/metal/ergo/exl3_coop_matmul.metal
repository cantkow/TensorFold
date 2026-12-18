// Metal 4 cooperative NAX EXL3 matmul, dequant, and dispatch macros after exl3_coop.metal.

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
inline short2 ergo_cp_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}
inline half ergo_cp_mcg_half(uint s) {
  const half2 p = as_type<half2>(((s * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u);
  return p.x + p.y;
}
inline half2 ergo_cp_mul1_h2(uint s0, uint s1) {
  const uint x0 = s0 * 0x83DCD12Du, x1 = s1 * 0x83DCD12Du;
  const uint t0 = (x0 & 0x00FF00FFu) + ((x0 >> 8) & 0x00FF00FFu);
  const uint t1 = (x1 & 0x00FF00FFu) + ((x1 >> 8) & 0x00FF00FFu);
  const ushort2 u0 = as_type<ushort2>(t0), u1 = as_type<ushort2>(t1);
  return fma(as_type<half2>((ushort2(u0.x, u1.x) + ushort2(u0.y, u1.y)) | ushort2(0x6400u)),
             half2(as_type<half>(ushort(0x1EEE))), half2(as_type<half>(ushort(0xC931))));
}
template <uint B, uint O1, bool IS_MCG>
inline half2 ergo_cp_pair(uint w0, uint w1, uint w2, uint w3) {
  constexpr uint W = 16u + O1, wi = B >> 5, bo = B & 31u;
  const uint hi = (wi == 0u) ? w0 : (wi == 1u ? w1 : (wi == 2u ? w2 : w3));
  const uint lo = (wi == 0u) ? w1 : (wi == 1u ? w2 : w3);
  uint win;
  if constexpr (bo + W <= 32u) win = hi >> (32u - W - bo);
  else win = uint(((ulong(hi) << 32) | ulong(lo)) >> (64u - W - bo));
  const uint sa = (win >> O1) & 0xFFFFu, sb = win & 0xFFFFu;
  if constexpr (IS_MCG) return half2(ergo_cp_mcg_half(sa), ergo_cp_mcg_half(sb));
  else return ergo_cp_mul1_h2(sa, sb);
}
template <uint HALVES, bool IS_MCG, typename R>
inline void ergo_cp_dec(uint a0, uint a1, uint a2, uint a3, uint a4, uint b0, uint b1, uint b2, uint b3, uint b4,
                        uint sl, uint sr, uint cmask, thread R& right) {
  constexpr bool ODD_E0 = ((HALVES & 2u) != 0u);
  const uint w0a = ODD_E0 ? ((a0 << sl) | (a1 >> sr)) : ((a0 << sl) | ((a1 >> sr) & cmask));
  const uint w1a = ODD_E0 ? ((a1 << sl) | (a2 >> sr)) : ((a1 << sl) | ((a2 >> sr) & cmask));
  const uint w2a = (HALVES >= 7u) ? (ODD_E0 ? ((a2 << sl) | (a3 >> sr)) : ((a2 << sl) | ((a3 >> sr) & cmask))) : 0u;
  const uint w0b = ODD_E0 ? ((b0 << sl) | (b1 >> sr)) : ((b0 << sl) | ((b1 >> sr) & cmask));
  const uint w1b = ODD_E0 ? ((b1 << sl) | (b2 >> sr)) : ((b1 << sl) | ((b2 >> sr) & cmask));
  const uint w2b = (HALVES >= 7u) ? (ODD_E0 ? ((b2 << sl) | (b3 >> sr)) : ((b2 << sl) | ((b3 >> sr) & cmask))) : 0u;
  const uint w3a = (HALVES >= 13u) ? (ODD_E0 ? ((a3 << sl) | (a4 >> sr)) : ((a3 << sl) | ((a4 >> sr) & cmask))) : 0u;
  const uint w3b = (HALVES >= 13u) ? (ODD_E0 ? ((b3 << sl) | (b4 >> sr)) : ((b3 << sl) | ((b4 >> sr) & cmask))) : 0u;
  constexpr uint H = HALVES, O1 = (H + 1u) >> 1;
  half2 p;
  p = ergo_cp_pair<0u, O1, IS_MCG>(w0a, w1a, w2a, w3a);   right[0] = p.x;  right[1] = p.y;
  p = ergo_cp_pair<4u*H, O1, IS_MCG>(w0a, w1a, w2a, w3a); right[2] = p.x;  right[3] = p.y;
  p = ergo_cp_pair<2u*H, O1, IS_MCG>(w0a, w1a, w2a, w3a); right[4] = p.x;  right[5] = p.y;
  p = ergo_cp_pair<6u*H, O1, IS_MCG>(w0a, w1a, w2a, w3a); right[6] = p.x;  right[7] = p.y;
  p = ergo_cp_pair<0u, O1, IS_MCG>(w0b, w1b, w2b, w3b);   right[8] = p.x;  right[9] = p.y;
  p = ergo_cp_pair<4u*H, O1, IS_MCG>(w0b, w1b, w2b, w3b); right[10] = p.x; right[11] = p.y;
  p = ergo_cp_pair<2u*H, O1, IS_MCG>(w0b, w1b, w2b, w3b); right[12] = p.x; right[13] = p.y;
  p = ergo_cp_pair<6u*H, O1, IS_MCG>(w0b, w1b, w2b, w3b); right[14] = p.x; right[15] = p.y;
}

// Double-buffered cooperative Metal 4 NAX EXL3 prefill (BM x 64 x 64): direct half4 TG staging for dense or routed MoE.
template <uint HALVES, bool IS_MCG, uint BM, uint BN, uint NSG, bool IS_DENSE, typename TW>
inline void ergo_exl3_coop_impl(const device half* X, const device ErgoCoopDesc* descs, const device uint* gbuf,
                                const device uchar* dense_t, device float* sums, constant ErgoCoopMatArgs& a,
                                uint2 tg, ushort sg, ushort lane, thread TW& tW0, thread TW& tW1,
                                threadgroup half* w_mem, threadgroup uint* raw_sm) {
  using namespace mpp::tensor_ops;
  constexpr uint BK = 64u, W32 = 4u * HALVES, RING = 128u * HALVES, E0 = HALVES >> 1, TILE_B = 32u * HALVES, U4P = 2u * HALVES;
  constexpr uint K_SUBS = BK / 16u, TILES_PER_SG = ((BN / 32u) * K_SUBS) / NSG;
  const uint K = a.k, N = a.n;
  uint m0, n0, m_rem, off = 0u, le = 0u;
  if constexpr (IS_DENSE) {
    const uint n_blocks = N / BN, m_blocks = (a.rows + BM - 1u) / BM;
    const uint lin = tg.y * n_blocks + tg.x;
    constexpr uint GW = 4u;
    const uint gm = lin / (GW * n_blocks), rem = lin % (GW * n_blocks), mg = min(GW, m_blocks - gm * GW);
    m0 = (gm * GW + (rem % mg)) * BM;
    n0 = (rem / mg) * BN;
    if (m0 >= a.rows || n0 >= N) return;
    m_rem = min(BM, a.rows - m0);
  } else {
    const uint packed = gbuf[784u + tg.x];
    le = packed & 0xFFFFu; m0 = packed >> 16; n0 = tg.y * BN;
    const uint count = gbuf[272u + le]; off = gbuf[528u + le];
    if (m0 >= count || n0 >= N) return;
    m_rem = min(BM, count - m0);
  }
  const short2 home = ergo_cp_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint p0 = (4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3);
  const uint start0 = ((p0 >> 1) * HALVES + E0 + RING - 16u) % RING;
  const uint s0 = start0 >> 5, sl = start0 & 31u, sr = (32u - sl) & 31u, cmask = 0u - uint(sl != 0u);
  const uint s1 = (s0 + 1u == W32) ? 0u : (s0 + 1u), s2 = (s1 + 1u == W32) ? 0u : (s1 + 1u), s3 = (s2 + 1u == W32) ? 0u : (s2 + 1u);
  const uint s4 = (HALVES >= 13u) ? ((s3 + 1u == W32) ? 0u : (s3 + 1u)) : 0u;
  const ulong n_stride = IS_DENSE ? (ulong(K >> 4) * ulong(TILE_B)) : descs[le].tile_n_stride;
  const device uchar* base_t = IS_DENSE ? dense_t : descs[le].trellis;
  threadgroup uint* st = raw_sm + uint(sg) * (2u * W32);

  tensor<device half, dextents<int32_t, 2>, tensor_inline> tX((device half*)(X + ulong(off + m0) * K), dextents<int32_t, 2>(K, m_rem));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(sums + ulong(off + m0) * N + n0, dextents<int32_t, 2>(N, m_rem));

  constexpr auto coop_shape = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<coop_shape, execution_simdgroups<NSG>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(tX), TW, float>();
  constexpr ushort C_ACC = (BM * BN) / (NSG * 32u);
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < C_ACC; ++i) acc[i] = 0.0f;

  auto decode_into = [&](uint k_tile_base, uint w_off) {
    #pragma clang loop unroll(full)
    for (uint ti = 0u; ti < TILES_PER_SG; ++ti) {
      const uint idx = uint(sg) * TILES_PER_SG + ti;
      const uint n_sub = idx / K_SUBS, k_sub = idx % K_SUBS;
      const device uchar* rp = base_t + ulong((n0 >> 5) + n_sub) * n_stride + ulong(k_tile_base + k_sub) * TILE_B;
      uint a0, a1, a2, a3 = 0u, a4 = 0u, b0, b1, b2, b3 = 0u, b4 = 0u;
      if constexpr (HALVES <= 8u) {
        const device uint* rpu = reinterpret_cast<const device uint*>(rp);
        a0 = rpu[s0]; a1 = rpu[s1]; a2 = rpu[s2]; a3 = (HALVES >= 7u) ? rpu[s3] : 0u;
        b0 = rpu[W32 + s0]; b1 = rpu[W32 + s1]; b2 = rpu[W32 + s2]; b3 = (HALVES >= 7u) ? rpu[W32 + s3] : 0u;
      } else {
        const device uint4* rp4 = reinterpret_cast<const device uint4*>(rp);
        threadgroup uint4* sp4 = reinterpret_cast<threadgroup uint4*>(st);
        if (U4P >= 32u || lane < U4P) sp4[lane] = rp4[lane];
        if (U4P > 32u && lane < (U4P - 32u)) sp4[32u + lane] = rp4[32u + lane];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        a0 = st[s0]; a1 = st[s1]; a2 = st[s2]; a3 = st[s3]; a4 = (HALVES >= 13u) ? st[s4] : 0u;
        b0 = st[W32 + s0]; b1 = st[W32 + s1]; b2 = st[W32 + s2]; b3 = st[W32 + s3]; b4 = (HALVES >= 13u) ? st[W32 + s4] : 0u;
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      half r[16];
      ergo_cp_dec<HALVES, IS_MCG>(a0, a1, a2, a3, a4, b0, b1, b2, b3, b4, sl, sr, cmask, r);
      const uint doff = w_off + (n_sub * 32u + hy) * BK + k_sub * 16u + hx;
      *(threadgroup half4*)(w_mem + doff) = half4(r[0], r[1], r[2], r[3]);
      *(threadgroup half4*)(w_mem + doff + 8u * BK) = half4(r[4], r[5], r[6], r[7]);
      *(threadgroup half4*)(w_mem + doff + 16u * BK) = half4(r[8], r[9], r[10], r[11]);
      *(threadgroup half4*)(w_mem + doff + 24u * BK) = half4(r[12], r[13], r[14], r[15]);
    }
  };

  decode_into(0u, 0u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = 0u; k < K; k += 2u * BK) {
    auto sX0 = tX.slice(int(k), 0);
    op.run(sX0, tW0, acc);
    decode_into((k + BK) >> 4, BN * BK);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sX1 = tX.slice(int(k + BK), 0);
    op.run(sX1, tW1, acc);
    if (k + 2u * BK < K) { decode_into((k + 2u * BK) >> 4, 0u); threadgroup_barrier(mem_flags::mem_threadgroup); }
  }
  auto sY = tY.slice(0, 0);
  acc.store(sY);
}

// SLC-resident dense EXL3 dequantizer: unpacks [n_off .. n_off+chunk_n) x K -> row-major FP16 W[chunk_n, K].
template <uint HALVES, bool IS_MCG>
inline void ergo_exl3_dense_deq_impl(const device uchar* trellis, device half* W, constant ErgoDeqArgs& a,
                                     uint2 tg, ushort sg, ushort lane) {
  constexpr uint W32 = 4u * HALVES, RING = 128u * HALVES, E0 = HALVES >> 1, TILE_B = 32u * HALVES;
  const uint n_pair = tg.x * 8u + uint(sg);
  if (n_pair * 32u >= a.chunk_n) return;
  const uint k_tiles = a.k >> 4, steps = k_tiles >> 4, k0_tile = tg.y * steps;
  const short2 home = ergo_cp_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint p0 = (4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3);
  const uint start0 = ((p0 >> 1) * HALVES + E0 + RING - 16u) % RING;
  const uint s0 = start0 >> 5, sl = start0 & 31u, sr = (32u - sl) & 31u, cmask = 0u - uint(sl != 0u);
  const uint s1 = (s0 + 1u == W32) ? 0u : (s0 + 1u), s2 = (s1 + 1u == W32) ? 0u : (s1 + 1u), s3 = (s2 + 1u == W32) ? 0u : (s2 + 1u);
  const uint s4 = (HALVES >= 13u) ? ((s3 + 1u == W32) ? 0u : (s3 + 1u)) : 0u;
  const ulong n_stride = ulong(k_tiles) * ulong(TILE_B);
  const device uchar* rp = trellis + ulong((a.n_off >> 5) + n_pair) * n_stride + ulong(k0_tile) * TILE_B;
  device half* dst = W + ulong(n_pair * 32u + hy) * a.k + ulong(k0_tile * 16u) + hx;
  half r[16];
  for (uint st = 0u; st < steps; ++st) {
    const device uint* rpu = reinterpret_cast<const device uint*>(rp);
    const uint a0 = rpu[s0], a1 = rpu[s1], a2 = rpu[s2], a3 = (HALVES >= 7u) ? rpu[s3] : 0u, a4 = (HALVES >= 13u) ? rpu[s4] : 0u;
    const uint b0 = rpu[W32 + s0], b1 = rpu[W32 + s1], b2 = rpu[W32 + s2], b3 = (HALVES >= 7u) ? rpu[W32 + s3] : 0u, b4 = (HALVES >= 13u) ? rpu[W32 + s4] : 0u;
    rp += TILE_B;
    ergo_cp_dec<HALVES, IS_MCG>(a0, a1, a2, a3, a4, b0, b1, b2, b3, b4, sl, sr, cmask, r);
    const ulong ko = ulong(st) * 16u;
    *(device half4*)(dst + ko) = half4(r[0], r[1], r[2], r[3]);
    *(device half4*)(dst + 8ul * a.k + ko) = half4(r[4], r[5], r[6], r[7]);
    *(device half4*)(dst + 16ul * a.k + ko) = half4(r[8], r[9], r[10], r[11]);
    *(device half4*)(dst + 24ul * a.k + ko) = half4(r[12], r[13], r[14], r[15]);
  }
}

// Pure Metal 4 NAX 64x128 4SG 2D-swizzled FP16 GEMM (dynamic_length_v<int>) for SLC-dequantized dense EXL3 slices.
[[kernel, max_total_threads_per_threadgroup(128)]]
void ergo_exl3_dense_nax_64x128(const device half* A [[buffer(0)]], const device half* W [[buffer(1)]],
                                device float* C [[buffer(2)]], constant ErgoDeqArgs& a [[buffer(3)]],
                                constant uint& rows [[buffer(4)]], uint2 gid [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  constexpr uint BM = 64u, BN = 128u, GW = 4u;
  const uint nb = a.chunk_n / BN, mb = (rows + BM - 1u) / BM;
  const uint lin = gid.y * nb + gid.x;
  const uint gm = lin / (GW * nb), rem = lin % (GW * nb), mg = min(GW, mb - gm * GW);
  const int r0 = int((gm * GW + (rem % mg)) * BM), c0 = int((rem / mg) * BN);
  if (uint(r0) >= rows || uint(c0) >= a.chunk_n) return;
  auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half*)A, dextents<int32_t, 2>(int(a.k), int(rows)));
  auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half*)W, dextents<int32_t, 2>(int(a.k), int(a.chunk_n)));
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(int(a.total_n), int(rows)));
  constexpr auto desc = matmul2d_descriptor(BM, BN, dynamic_length_v<int32_t>, false, true, false);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto sA = tA.slice(0, r0);
  auto sB = tB.slice(0, c0);
  auto sC = tC.slice(int(a.n_off) + c0, r0);
  op.run(sA, sB, sC);
}

// Pure Metal 4 NAX 128x128 8SG 2D-swizzled FP16 GEMM for SLC-dequantized dense EXL3 slices (rows >= 512).
[[kernel, max_total_threads_per_threadgroup(256)]]
void ergo_exl3_dense_nax_128x128(const device half* A [[buffer(0)]], const device half* W [[buffer(1)]],
                                 device float* C [[buffer(2)]], constant ErgoDeqArgs& a [[buffer(3)]],
                                 constant uint& rows [[buffer(4)]], uint2 gid [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  constexpr uint BM = 128u, BN = 128u, GW = 4u;
  const uint nb = a.chunk_n / BN, mb = (rows + BM - 1u) / BM;
  const uint lin = gid.y * nb + gid.x;
  const uint gm = lin / (GW * nb), rem = lin % (GW * nb), mg = min(GW, mb - gm * GW);
  const int r0 = int((gm * GW + (rem % mg)) * BM), c0 = int((rem / mg) * BN);
  if (uint(r0) >= rows || uint(c0) >= a.chunk_n) return;
  auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half*)A, dextents<int32_t, 2>(int(a.k), int(rows)));
  auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half*)W, dextents<int32_t, 2>(int(a.k), int(a.chunk_n)));
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(int(a.total_n), int(rows)));
  constexpr auto desc = matmul2d_descriptor(BM, BN, dynamic_length_v<int32_t>, false, true, false);
  matmul2d<desc, execution_simdgroups<8>> op;
  auto sA = tA.slice(0, r0);
  auto sB = tB.slice(0, c0);
  auto sC = tC.slice(int(a.n_off) + c0, r0);
  op.run(sA, sB, sC);
}

#define ERGO_COOP_SET_L1(NAME, H, MCG) \
  [[kernel, max_total_threads_per_threadgroup(256)]] void ergo_exl3_dense_##NAME##_deq(const device uchar* t [[buffer(0)]], device half* W [[buffer(1)]], constant ErgoDeqArgs& a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { ergo_exl3_dense_deq_impl<(H),(MCG)>(t,W,a,tg,sg,ln); } \
  [[kernel, max_total_threads_per_threadgroup(128)]] void ergo_exl3_dense_##NAME##_pf64(const device half* X [[buffer(0)]], const device uchar* t [[buffer(1)]], device float* s [[buffer(2)]], constant ErgoCoopMatArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup half w[2*64*64]; tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline> t0(w, extents<int32_t, 64, 64>()), t1(w + 64*64, extents<int32_t, 64, 64>()); ergo_exl3_coop_impl<(H),(MCG),64u,64u,4u,true>(X,nullptr,nullptr,t,s,a,tg,sg,ln,t0,t1,w,nullptr); } \
  [[kernel, max_total_threads_per_threadgroup(128)]] void ergo_exl3_dense_##NAME##_pf128(const device half* X [[buffer(0)]], const device uchar* t [[buffer(1)]], device float* s [[buffer(2)]], constant ErgoCoopMatArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup half w[2*64*64]; tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline> t0(w, extents<int32_t, 64, 64>()), t1(w + 64*64, extents<int32_t, 64, 64>()); ergo_exl3_coop_impl<(H),(MCG),128u,64u,4u,true>(X,nullptr,nullptr,t,s,a,tg,sg,ln,t0,t1,w,nullptr); } \
  [[kernel, max_total_threads_per_threadgroup(128)]] void ergo_exl3_##NAME##_pf64(const device half* X [[buffer(0)]], const device ErgoCoopDesc* d [[buffer(1)]], const device uint* g [[buffer(2)]], device float* s [[buffer(3)]], constant ErgoCoopMatArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup half w[2*64*64]; tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline> t0(w, extents<int32_t, 64, 64>()), t1(w + 64*64, extents<int32_t, 64, 64>()); const uint pk = g[784u + tg.x], m0 = pk >> 16, cnt = g[272u + (pk & 0xFFFFu)]; if (m0 >= cnt) return; if (cnt - m0 <= 32u) ergo_exl3_coop_impl<(H),(MCG),32u,64u,4u,false>(X,d,g,nullptr,s,a,tg,sg,ln,t0,t1,w,nullptr); else ergo_exl3_coop_impl<(H),(MCG),64u,64u,4u,false>(X,d,g,nullptr,s,a,tg,sg,ln,t0,t1,w,nullptr); }

#define ERGO_COOP_SET_SM(NAME, H, MCG) \
  [[kernel, max_total_threads_per_threadgroup(256)]] void ergo_exl3_dense_##NAME##_deq(const device uchar* t [[buffer(0)]], device half* W [[buffer(1)]], constant ErgoDeqArgs& a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { ergo_exl3_dense_deq_impl<(H),(MCG)>(t,W,a,tg,sg,ln); } \
  [[kernel, max_total_threads_per_threadgroup(128)]] void ergo_exl3_dense_##NAME##_pf64(const device half* X [[buffer(0)]], const device uchar* t [[buffer(1)]], device float* s [[buffer(2)]], constant ErgoCoopMatArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup half w[2*64*64]; threadgroup uint sm[4u*8u*(H)]; tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> t0(w, dextents<int32_t, 2>(64, 64)), t1(w + 64*64, dextents<int32_t, 2>(64, 64)); ergo_exl3_coop_impl<(H),(MCG),64u,64u,4u,true>(X,nullptr,nullptr,t,s,a,tg,sg,ln,t0,t1,w,sm); } \
  [[kernel, max_total_threads_per_threadgroup(128)]] void ergo_exl3_dense_##NAME##_pf128(const device half* X [[buffer(0)]], const device uchar* t [[buffer(1)]], device float* s [[buffer(2)]], constant ErgoCoopMatArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup half w[2*64*64]; threadgroup uint sm[4u*8u*(H)]; tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> t0(w, dextents<int32_t, 2>(64, 64)), t1(w + 64*64, dextents<int32_t, 2>(64, 64)); ergo_exl3_coop_impl<(H),(MCG),128u,64u,4u,true>(X,nullptr,nullptr,t,s,a,tg,sg,ln,t0,t1,w,sm); } \
  [[kernel, max_total_threads_per_threadgroup(128)]] void ergo_exl3_##NAME##_pf64(const device half* X [[buffer(0)]], const device ErgoCoopDesc* d [[buffer(1)]], const device uint* g [[buffer(2)]], device float* s [[buffer(3)]], constant ErgoCoopMatArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup half w[2*64*64]; threadgroup uint sm[4u*8u*(H)]; tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> t0(w, dextents<int32_t, 2>(64, 64)), t1(w + 64*64, dextents<int32_t, 2>(64, 64)); const uint pk = g[784u + tg.x], m0 = pk >> 16, cnt = g[272u + (pk & 0xFFFFu)]; if (m0 >= cnt) return; if (cnt - m0 <= 32u) ergo_exl3_coop_impl<(H),(MCG),32u,64u,4u,false>(X,d,g,nullptr,s,a,tg,sg,ln,t0,t1,w,sm); else ergo_exl3_coop_impl<(H),(MCG),64u,64u,4u,false>(X,d,g,nullptr,s,a,tg,sg,ln,t0,t1,w,sm); }

ERGO_COOP_SET_L1(mul1_4,   4u, false)
ERGO_COOP_SET_L1(mul1_5,   5u, false)
ERGO_COOP_SET_L1(mul1_6,   6u, false)
ERGO_COOP_SET_L1(mul1_7,   7u, false)
ERGO_COOP_SET_L1(mul1_8,   8u, false)
ERGO_COOP_SET_SM(mul1_9,   9u, false)
ERGO_COOP_SET_SM(mul1_10, 10u, false)
ERGO_COOP_SET_SM(mul1_11, 11u, false)
ERGO_COOP_SET_SM(mul1_12, 12u, false)
ERGO_COOP_SET_SM(mul1_13, 13u, false)
ERGO_COOP_SET_SM(mul1_14, 14u, false)
ERGO_COOP_SET_SM(mul1_15, 15u, false)
ERGO_COOP_SET_SM(mul1_16, 16u, false)
ERGO_COOP_SET_L1(mcg_4,    4u, true)
ERGO_COOP_SET_L1(mcg_6,    6u, true)
ERGO_COOP_SET_L1(mcg_8,    8u, true)
ERGO_COOP_SET_SM(mcg_10,  10u, true)
ERGO_COOP_SET_SM(mcg_12,  12u, true)
ERGO_COOP_SET_SM(mcg_14,  14u, true)
ERGO_COOP_SET_SM(mcg_16,  16u, true)
#undef ERGO_COOP_SET_L1
#undef ERGO_COOP_SET_SM
#endif
