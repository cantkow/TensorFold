// Ergo grouped EXL3 matmul fallback and KV compaction kernels after moe.metal.

inline half ergo_mul1_half(uint s) {
  const uint x = s * 0x83DCD12Du;
  const uint t = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu);
  const uint h = 1024u + (t & 0xFFFFu) + (t >> 16);
  return half(fma(float(h), float(as_type<half>(ushort(0x1EEE))), float(as_type<half>(ushort(0xC931)))));
}

inline half ergo_exl3_half(uint s, uint cb) {
  if (cb == 2u) return ergo_mul1_half(s);
  uint x = s * (cb == 1u ? 0xCBAC1FEDu : 89226354u);
  if (cb == 0u) x += 64248484u;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const half2 p = as_type<half2>(x);
  return p.x + p.y;
}

inline ushort ergo_u32_state(const device uint* tile, uint map) {
  const uint wi = map & 63u, off = (map >> 6) & 31u;
  const uint lo = tile[wi];
  const uint hi = tile[map >> 11];
  const uint carry = (hi >> ((32u - off) & 31u)) & (0u - uint(off != 0u));
  return ushort(((lo << off) | carry) >> 16);
}

struct ErgoExl3MatArgs { uint k, n, pad0, pad1; };
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
inline short2 ergo_frag_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

// Generic Metal 4 grouped EXL3 fallback for arbitrary bitrates/codebooks (SK=4, 16-row chunks).
[[kernel, max_total_threads_per_threadgroup(128)]]
void ergo_exl3_mul1_grouped(const device half* X [[buffer(0)]], const device ErgoExl3Desc* descs [[buffer(1)]],
                            const device uint* gbuf [[buffer(2)]], device float* sums [[buffer(3)]],
                            constant ErgoExl3MatArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint SK = 4u;
  const uint le = gbuf[16u + tg.y], count = gbuf[272u + le], off = gbuf[528u + le];
  const device uint* members = gbuf + 2832u;
  const uint w0 = 32u * tg.x, K = a.k, steps = K / (16u * SK), k_sg = uint(sg) * steps;
  const device ErgoExl3Desc* d = descs + le;
  const ulong ks = d->tile_k_stride, ns = d->tile_n_stride;
  const uint halves = d->halves, cb = d->codebook, ring = 128u * halves;
  const short2 home = ergo_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  uint maps[8];
  for (uint e = 0u; e < 8u; ++e) {
    const uint nl = hy + ((e >> 2) << 3), kl = hx + (e & 3u);
    const uint p = (4u * (nl & 7u) + ((kl & 7u) >> 1)) * 8u + 4u * (nl >> 3) + 2u * (kl >> 3) + (kl & 1u);
    const uint end = ((p + 1u) * halves - ((halves & 1u) ? ((p + 1u) & 1u) : 0u)) / 2u;
    const uint st = (end + ring - 16u) % ring, wi = st / 32u, nx = (wi + 1u == 4u * halves) ? 0u : (wi + 1u);
    maps[e] = wi | ((st % 32u) << 6) | (nx << 11);
  }
  const device uchar *base0 = d->trellis + ulong(k_sg) * ks + ulong(w0 / 16u) * ns, *base1 = base0 + ns;
  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  threadgroup float part[SK * 8u * 32u];
  for (uint m0 = 0u; m0 < count; m0 += 16u) {
    const uint chunk = min(16u, count - m0);
    const bool live0 = hy < chunk, live1 = (hy + 8u) < chunk;
    const device half* x0 = X + ulong(live0 ? members[off + m0 + hy] : 0u) * K + hx + 16u * k_sg;
    const device half* x1 = X + ulong(live1 ? members[off + m0 + hy + 8u] : 0u) * K + hx + 16u * k_sg;
    const device uchar *r0 = base0, *r1 = base1;
    auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
    for (uint step = 0u; step < steps; ++step) {
      const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
      const half4 lx1 = live1 ? *(const device half4*)x1 : half4(half(0.0));
      x0 += 16u; x1 += 16u;
      const device uint *t0 = reinterpret_cast<const device uint*>(r0), *t1 = reinterpret_cast<const device uint*>(r1);
      r0 += ks; r1 += ks;
      #pragma clang loop unroll(full)
      for (uint e = 0u; e < 8u; ++e) {
        right[e] = ergo_exl3_half(uint(ergo_u32_state(t0, maps[e])), cb);
        right[8u + e] = ergo_exl3_half(uint(ergo_u32_state(t1, maps[e])), cb);
      }
      left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
      left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
      op.run(left, right, acc);
    }
    if (live0) { const uint b = (uint(sg) * 8u + hy) * 32u + hx; for (short e = 0; e < 4; ++e) { part[b + uint(e)] = acc[e]; part[b + 16u + uint(e)] = acc[8 + e]; } }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = uint(sg); r < min(8u, chunk); r += SK) {
      float v = part[r * 32u + lane]; for (uint o = 1u; o < SK; ++o) v += part[(o * 8u + r) * 32u + lane];
      sums[ulong(members[off + m0 + r]) * a.n + w0 + lane] = v;
    }
    if (chunk > 8u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (live1) { const uint b = (uint(sg) * 8u + hy) * 32u + hx; for (short e = 0; e < 4; ++e) { part[b + uint(e)] = acc[4 + e]; part[b + 16u + uint(e)] = acc[12 + e]; } }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint r = uint(sg); r < chunk - 8u; r += SK) {
        float v = part[r * 32u + lane]; for (uint o = 1u; o < SK; ++o) v += part[(o * 8u + r) * 32u + lane];
        sums[ulong(members[off + m0 + 8u + r]) * a.n + w0 + lane] = v;
      }
    }
    if (m0 + 16u < count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
#else
// Pre-Metal-4 fallback: 4-simdgroup K-split grouped EXL3 matmul with pure ALU codebook decode.
[[kernel, max_total_threads_per_threadgroup(128)]]
void ergo_exl3_mul1_grouped(const device half* x [[buffer(0)]], const device ErgoExl3Desc* descs [[buffer(1)]],
                            const device uint* gbuf [[buffer(2)]], device float* sums [[buffer(3)]],
                            constant ErgoExl3MatArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint nb = tg.x * 32u, le = gbuf[16u + tg.y], count = gbuf[272u + le], off = gbuf[528u + le];
  const device uint* members = gbuf + 2832u;
  const device uchar* data = descs[le].trellis;
  const ulong ks = descs[le].tile_k_stride, ns = descs[le].tile_n_stride, col = ulong((nb >> 4) + (lane >> 4)) * ns;
  const uint halves = descs[le].halves, cb = descs[le].codebook, cc = lane & 15u, ring = 128u * halves;
  uint maps[16];
  for (uint i = 0u; i < 16u; ++i) {
    const uint p = (4u * (cc & 7u) + ((i & 7u) >> 1)) * 8u + 4u * (cc >> 3) + (i & 1u) + 2u * ((i >> 3) & 1u);
    const uint end = ((p + 1u) * halves - ((halves & 1u) ? ((p + 1u) & 1u) : 0u)) / 2u;
    const uint st = (end + ring - 16u) % ring, wi = st / 32u, nx = (wi + 1u == 4u * halves) ? 0u : (wi + 1u);
    maps[i] = wi | ((st % 32u) << 6) | (nx << 11);
  }
  threadgroup float red[4][32];
  for (uint m0 = 0u; m0 < count; ++m0) {
    const uint p0 = members[off + m0];
    const device half* x0 = x + ulong(p0) * a.k;
    float acc0 = 0.0f;
    for (uint kb = uint(sg) * 16u; kb < a.k; kb += 64u) {
      const device uint* t = reinterpret_cast<const device uint*>(data + ulong(kb >> 4) * ks + col);
      for (uint i = 0u; i < 16u; ++i)
        acc0 = fma(float(x0[kb + i]), float(ergo_exl3_half(uint(ergo_u32_state(t, maps[i])), cb)), acc0);
    }
    red[sg][lane] = acc0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) sums[ulong(p0) * a.n + nb + lane] = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
#endif

struct ErgoKvCompactArgs {
  uint slot, base, kept, ring_size;
  uint kv_slot_stride, row_b4, layer_stride_b4, pad;
  uint path[16];
};

// Compact non-contiguous accepted tree KV rows base+path[k] -> base+k in ascending k order across all layers.
kernel void ergo_kv_compact(device bfloat4* k_cache [[buffer(0)]], device bfloat4* v_cache [[buffer(1)]],
                            constant ErgoKvCompactArgs& a [[buffer(2)]],
                            uint layer [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
  const ulong lbase = ulong(layer) * a.layer_stride_b4 + ulong(a.slot) * a.kv_slot_stride * a.row_b4;
  for (uint k = 1u; k < a.kept; ++k) {
    const uint src_r = a.path[k];
    if (src_r == k) continue;
    const uint sp = (a.ring_size != 0u) ? ((a.base + src_r) % a.ring_size) : (a.base + src_r);
    const uint dp = (a.ring_size != 0u) ? ((a.base + k) % a.ring_size) : (a.base + k);
    const ulong so = lbase + ulong(sp) * a.row_b4;
    const ulong doff = lbase + ulong(dp) * a.row_b4;
    for (uint i = tid; i < a.row_b4; i += 256u) {
      k_cache[doff + i] = k_cache[so + i];
      v_cache[doff + i] = v_cache[so + i];
    }
    threadgroup_barrier(mem_flags::mem_device);
  }
}
