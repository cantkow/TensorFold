// Metal 4 cooperative NAX EXL3 prefill (64x64/128x64/64x128/128x128), CSR-sorted rot, and fused decode kernels.
#include <metal_stdlib>
#pragma METAL fp contract(off)
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct ErgoCoopDesc {
  const device uchar* trellis;
  const device ushort* su;
  const device ushort* sv;
  const device half* bias;
  ulong tile_k_stride, tile_n_stride;
  uint halves, codebook, su_signs, sv_signs, has_bias, reserved;
};
struct ErgoCoopMatArgs { uint k, n, rows, n_off; };
struct ErgoDeqArgs { uint k, chunk_n, n_off, total_n; };
struct ErgoCoopRotArgs { uint pairs, local_count, dim, top_k; };
struct ErgoRouterGroupArgs {
  uint rows, n_experts, top_k, local_count;
  float routed_scale;
  uint e_lo, e_hi, up_n, dn_n, pad0, pad1, pad2;
};
struct ErgoResExl3Args {
  uint rows, hidden, has_shared, has_next_norm;
  uint branch_rot_flags, shared_rot_flags, next_rot_flags;
  float eps;
};
struct ErgoCombResArgs {
  uint rows, hidden, top_k, use_inv_perm;
  uint has_next_norm, shared_rot_flags, next_rot_flags;
  float eps;
};

inline float ergo_coop_scale(const device ushort* p, uint i, uint signs) {
  if (signs) return ((p[i >> 4] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}
inline void ergo_coop_h128(thread float (&v)[4], uint lane) {
  for (uint d = 1u; d < 32u; d <<= 1) {
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? (peer - v[j]) : (v[j] + peer);
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}
inline float2 ergo_coop_spherical(float s) {
  float sig = (s >= 0.0f) ? (1.0f / (1.0f + exp(-s))) : (exp(s) / (1.0f + exp(s)));
  if (s < 1.0f) return float2(sig, sqrt(max(1.0f - sig * sig, 0.0f)));
  float es = exp(-s);
  return float2(sig, sig * sqrt(fma(2.0f, es, es * es)));
}
inline float ergo_coop_tg_sum32(float v, threadgroup float* sh, ushort sg, ushort lane) {
  float s = simd_sum(v);
  if (lane == 0u) sh[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return simd_sum(sh[lane]);
}

// CSR-sorted routed EXL3 input Hadamard rotation for cooperative prefill (4 rows/TG = 128 th/TG).
[[kernel, max_total_threads_per_threadgroup(128)]]
void ergo_exl3_rotate_in_sorted(const device bfloat* x [[buffer(0)]], const device ErgoCoopDesc* descs [[buffer(1)]],
                                const device uint* local_ids [[buffer(2)]], const device uint* gbuf [[buffer(3)]],
                                device half* dst [[buffer(4)]], constant ErgoCoopRotArgs& a [[buffer(5)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  const uint sp = tg.y * 4u + sg;
  if (sp >= gbuf[15u]) return;
  const uint pair = gbuf[2832u + sp];
  const uint le = local_ids[pair];
  if (le >= a.local_count) return;
  const uint row = pair / a.top_k, base = tg.x * 128u;
  const device ErgoCoopDesc* d = descs + le;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint n = base + lane + 32u * j;
    v[j] = float(x[ulong(row) * a.dim + n]) * ergo_coop_scale(d->su, n, d->su_signs);
  }
  ergo_coop_h128(v, lane);
  for (uint j = 0u; j < 4u; ++j) dst[ulong(sp) * a.dim + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
}

inline float ergo_coop_fp16_pow2_inv_scale(float row_max) {
  if (row_max <= 65504.0f) return 1.0f;
  const uint e = (as_type<uint>(row_max) >> 23) & 0xFFu;
  return (e < 255u) ? as_type<float>((268u - e) << 23) : 1.0f;
}

// CSR-sorted fused up rotate_out -> ReLU^2 -> down rotate_in with FP16 power-of-2 overflow guard (256 th/sp).
[[kernel, max_total_threads_per_threadgroup(256)]]
void ergo_exl3_up_relu2_down_rot_sorted(const device float* up_sums [[buffer(0)]],
                                        const device ErgoCoopDesc* up_descs [[buffer(1)]],
                                        const device ErgoCoopDesc* dn_descs [[buffer(2)]],
                                        const device uint* local_ids [[buffer(3)]],
                                        const device uint* gbuf [[buffer(4)]], device half* dn_rot [[buffer(5)]],
                                        constant ErgoCoopRotArgs& a [[buffer(6)]],
                                        uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float sh[8];
  const uint sp = tg.y;
  if (sp >= gbuf[15u]) return;
  const uint pair = gbuf[2832u + sp];
  const uint le = local_ids[pair];
  if (le >= a.local_count) return;
  const uint blocks = a.dim >> 7, nsg = min(blocks, 8u);
  const device ErgoCoopDesc *ud = up_descs + le, *dd = dn_descs + le;
  float ys[4][4];
  float mx = 0.0f;
  uint nb = 0u;
  for (uint blk = uint(sg); blk < blocks; blk += 8u, ++nb) {
    const uint base = blk * 128u;
    float v[4];
    for (uint j = 0u; j < 4u; ++j) v[j] = up_sums[ulong(sp) * a.dim + base + lane + 32u * j];
    ergo_coop_h128(v, lane);
    for (uint j = 0u; j < 4u; ++j) {
      const uint n = base + lane + 32u * j;
      float out = (v[j] * 0.08838834764831845f) * ergo_coop_scale(ud->sv, n, ud->sv_signs);
      if (ud->has_bias) out += float(ud->bias[n]);
      const float r = max(float(bfloat(out)), 0.0f);
      v[j] = float(bfloat(r * r)) * ergo_coop_scale(dd->su, n, dd->su_signs);
    }
    ergo_coop_h128(v, lane);
    for (uint j = 0u; j < 4u; ++j) {
      ys[nb][j] = v[j] * 0.08838834764831845f;
      mx = max(mx, abs(ys[nb][j]));
    }
  }
  const float sg_mx = simd_max(mx);
  if (lane == 0u) sh[sg] = sg_mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_s = ergo_coop_fp16_pow2_inv_scale(simd_max((lane < nsg) ? sh[lane] : 0.0f));
  for (uint k = 0u; k < nb; ++k) {
    const uint base = (uint(sg) + k * 8u) * 128u;
    for (uint j = 0u; j < 4u; ++j) dn_rot[ulong(sp) * a.dim + base + lane + 32u * j] = half(ys[k][j] * inv_s);
  }
}

// Parallel zero-barrier-topk router + 256-thread prefix-sum CSR grouping for decode (rows <= 16, 256 th).
[[kernel, max_total_threads_per_threadgroup(256)]]
void ergo_router_group(const device float* logits [[buffer(0)]], const device float* bias [[buffer(1)]],
                       device uint* out_ids [[buffer(2)]], device float* out_w [[buffer(3)]],
                       device uint* out_local_ids [[buffer(4)]], device uint* gbuf [[buffer(5)]],
                       constant ErgoRouterGroupArgs& a [[buffer(6)]], ushort tid [[thread_index_in_threadgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint tg_cnt[256];
  threadgroup uint sg_off[8], sg_act[8];
  if (tid < a.local_count) atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
  float b_l[8];
  for (uint j = 0u; j < 8u; ++j) {
    const uint e = uint(lane) + 32u * j;
    b_l[j] = (e < a.n_experts) ? bias[e] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint row = uint(sg); row < a.rows; row += 8u) {
    float p_l[8], sc_l[8];
    const ulong lbase = ulong(row) * a.n_experts;
    for (uint j = 0u; j < 8u; ++j) {
      const uint e = uint(lane) + 32u * j;
      if (e < a.n_experts) {
        const float lg = logits[lbase + e];
        const float p = (lg >= 0.0f) ? (1.0f / (1.0f + exp(-lg))) : (exp(lg) / (1.0f + exp(lg)));
        p_l[j] = p; sc_l[j] = p + b_l[j];
      } else { p_l[j] = 0.0f; sc_l[j] = -INFINITY; }
    }
    uint cid[16]; float cp[16];
    for (uint k = 0u; k < a.top_k; ++k) {
      float bv = sc_l[0]; uint bi = uint(lane);
      for (uint j = 1u; j < 8u; ++j) {
        const uint e = uint(lane) + 32u * j;
        if (sc_l[j] > bv || (sc_l[j] == bv && e < bi)) { bv = sc_l[j]; bi = e; }
      }
      for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_xor(bv, o); const uint oi = simd_shuffle_xor(bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      const uint wj = bi >> 5, wl = bi & 31u;
      const float wp = simd_broadcast(p_l[wj], ushort(wl));
      if (uint(lane) == wl) sc_l[wj] = -INFINITY;
      cid[k] = bi; cp[k] = wp;
    }
    if (lane < a.top_k) {
      float denom = 0.0f;
      for (uint k = 0u; k < a.top_k; ++k) denom += cp[k];
      const ulong base = ulong(row) * a.top_k;
      const uint id = cid[lane];
      out_ids[base + lane] = id;
      out_w[base + lane] = float(bfloat((cp[lane] / (denom + 1e-20f)) * a.routed_scale));
      const uint le = (id >= a.e_lo && id < a.e_hi) ? (id - a.e_lo) : 0xFFFFFFFFu;
      out_local_ids[base + lane] = le;
      if (le < a.local_count) atomic_fetch_add_explicit(&tg_cnt[le], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint c = (tid < a.local_count) ? atomic_load_explicit(&tg_cnt[tid], memory_order_relaxed) : 0u;
  const uint has = (c != 0u) ? 1u : 0u;
  const uint ex_c = simd_prefix_exclusive_sum(c), s_c = simd_sum(c);
  const uint ex_a = simd_prefix_exclusive_sum(has), s_a = simd_sum(has);
  if (lane == 0u) { sg_off[sg] = s_c; sg_act[sg] = s_a; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint base_c = 0u, base_a = 0u, tot_c = 0u, tot_a = 0u;
  for (uint s = 0u; s < 8u; ++s) {
    if (s < uint(sg)) { base_c += sg_off[s]; base_a += sg_act[s]; }
    tot_c += sg_off[s]; tot_a += sg_act[s];
  }
  device uint *active = gbuf + 16u, *counts = gbuf + 272u, *offsets = gbuf + 528u;
  device uint *tiles = gbuf + 784u, *members = gbuf + 2832u;
  if (tid < a.local_count) {
    offsets[tid] = base_c + ex_c; counts[tid] = c;
    if (has != 0u) { active[base_a + ex_a] = tid; tiles[base_a + ex_a] = tid; }
    atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
  }
  if (tid == 0u) {
    gbuf[15u] = tot_c;
    gbuf[0u] = a.up_n / 32u; gbuf[1u] = tot_a; gbuf[2u] = 1u;
    gbuf[4u] = a.dn_n / 32u; gbuf[5u] = tot_a; gbuf[6u] = 1u;
    gbuf[8u] = tot_a; gbuf[9u] = a.up_n / 32u; gbuf[10u] = 1u;
    gbuf[12u] = tot_a; gbuf[13u] = a.dn_n / 32u; gbuf[14u] = 1u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint pairs = a.rows * a.top_k;
  for (uint p = tid; p < pairs; p += 256u) {
    const uint le = out_local_ids[p];
    if (le < a.local_count) {
      const uint pos = atomic_fetch_add_explicit(&tg_cnt[le], 1u, memory_order_relaxed);
      members[offsets[le] + pos] = p;
    }
  }
}

inline void ergo_coop_sph_finish(thread float (&bv0)[4], thread float (&bv1)[4], bool has0, bool has1, uint b0, uint b1,
                                 uint H, ulong row_off, float eps, uint has_next_norm, uint next_rot_flags,
                                 const device float* post_w, const device float* res_scale, const device float* next_w,
                                 device float* residual, device bfloat* next_in, const device ushort* next_su,
                                 device half* next_rot_out, threadgroup float* sh_b, threadgroup float* sh_r,
                                 ushort sg, ushort lane) {
  float sq_b = 0.0f;
  if (has0) for (uint j = 0u; j < 4u; ++j) sq_b = fma(bv0[j], bv0[j], sq_b);
  if (has1) for (uint j = 0u; j < 4u; ++j) sq_b = fma(bv1[j], bv1[j], sq_b);
  const float inv_b = rsqrt(ergo_coop_tg_sum32(sq_b, sh_b, sg, lane) / float(H) + eps);
  float rn0[4], rn1[4], sq_r = 0.0f;
  if (has0) for (uint j = 0u; j < 4u; ++j) {
    const uint n = b0 * 128u + lane + 32u * j;
    const float2 c = ergo_coop_spherical(res_scale[n]);
    rn0[j] = fma(c.x, bv0[j] * inv_b * post_w[n], c.y * residual[row_off + n]);
    residual[row_off + n] = rn0[j]; sq_r = fma(rn0[j], rn0[j], sq_r);
  }
  if (has1) for (uint j = 0u; j < 4u; ++j) {
    const uint n = b1 * 128u + lane + 32u * j;
    const float2 c = ergo_coop_spherical(res_scale[n]);
    rn1[j] = fma(c.x, bv1[j] * inv_b * post_w[n], c.y * residual[row_off + n]);
    residual[row_off + n] = rn1[j]; sq_r = fma(rn1[j], rn1[j], sq_r);
  }
  if (has_next_norm != 0u) {
    const float inv_r = rsqrt(ergo_coop_tg_sum32(sq_r, sh_r, sg, lane) / float(H) + eps);
    const bool do_rot = (next_rot_flags & 1u) != 0u;
    const uint nsigns = (next_rot_flags >> 1) & 1u;
    const bool also_bf16 = (next_rot_flags & 4u) != 0u;
    auto emit_next = [&](uint blk, thread float (&rn)[4]) {
      const uint base = blk * 128u;
      float y[4];
      for (uint j = 0u; j < 4u; ++j) {
        const uint n = base + lane + 32u * j;
        const bfloat yb = bfloat(rn[j] * inv_r * next_w[n]);
        if (!do_rot || also_bf16) next_in[row_off + n] = yb;
        if (do_rot) y[j] = float(yb) * ergo_coop_scale(next_su, n, nsigns);
      }
      if (do_rot) { ergo_coop_h128(y, lane); for (uint j = 0u; j < 4u; ++j) next_rot_out[row_off + base + lane + 32u * j] = half(y[j] * 0.08838834764831845f); }
    };
    if (has0) emit_next(b0, rn0);
    if (has1) emit_next(b1, rn1);
  }
}

// Single-Mac 1024-thread spherical residual fused with optional EXL3 branch/shared rotate_out and next wqkv rotate_in.
[[kernel, max_total_threads_per_threadgroup(1024)]]
void ergo_residual_exl3_single(const device float* branch_in [[buffer(0)]], const device float* shared_in [[buffer(1)]],
                               const device float* shared_scale [[buffer(2)]], const device float* post_w [[buffer(3)]],
                               const device float* res_scale [[buffer(4)]], const device float* next_w [[buffer(5)]],
                               device float* residual [[buffer(6)]], device bfloat* next_in [[buffer(7)]],
                               const device ushort* branch_sv [[buffer(8)]], const device ushort* shared_sv [[buffer(9)]],
                               const device ushort* next_su [[buffer(10)]], device half* next_rot_out [[buffer(11)]],
                               constant ErgoResExl3Args& a [[buffer(12)]], uint2 gid [[threadgroup_position_in_grid]],
                               ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = gid.y;
  if (row >= a.rows) return;
  const uint H = a.hidden, blocks = H >> 7, b0 = uint(sg), b1 = uint(sg) + 32u;
  const bool has0 = b0 < blocks, has1 = b1 < blocks;
  const ulong row_off = ulong(row) * H;
  threadgroup float sh0[32], sh1[32];
  float bv0[4], bv1[4], sv0[4], sv1[4];
  float sq_s = 0.0f;
  auto load_vec = [&](const device float* src, const device ushort* svp, uint rot_f, uint blk, thread float (&v)[4]) {
    const uint base = blk * 128u;
    for (uint j = 0u; j < 4u; ++j) v[j] = src[row_off + base + lane + 32u * j];
    if ((rot_f & 1u) != 0u) {
      ergo_coop_h128(v, lane);
      const uint signs = (rot_f >> 1) & 1u;
      for (uint j = 0u; j < 4u; ++j) v[j] = float(bfloat((v[j] * 0.08838834764831845f) * ergo_coop_scale(svp, base + lane + 32u * j, signs)));
    } else {
      for (uint j = 0u; j < 4u; ++j) v[j] = float(bfloat(v[j]));
    }
  };
  if (has0) {
    load_vec(branch_in, branch_sv, a.branch_rot_flags, b0, bv0);
    if (a.has_shared != 0u) { load_vec(shared_in, shared_sv, a.shared_rot_flags, b0, sv0); for (uint j = 0u; j < 4u; ++j) sq_s = fma(sv0[j], sv0[j], sq_s); }
  }
  if (has1) {
    load_vec(branch_in, branch_sv, a.branch_rot_flags, b1, bv1);
    if (a.has_shared != 0u) { load_vec(shared_in, shared_sv, a.shared_rot_flags, b1, sv1); for (uint j = 0u; j < 4u; ++j) sq_s = fma(sv1[j], sv1[j], sq_s); }
  }
  if (a.has_shared != 0u) {
    const float inv_s = rsqrt(ergo_coop_tg_sum32(sq_s, sh0, sg, lane) / float(H) + a.eps);
    if (has0) for (uint j = 0u; j < 4u; ++j) bv0[j] = float(bfloat(bv0[j] + float(bfloat(sv0[j] * inv_s * shared_scale[b0 * 128u + lane + 32u * j]))));
    if (has1) for (uint j = 0u; j < 4u; ++j) bv1[j] = float(bfloat(bv1[j] + float(bfloat(sv1[j] * inv_s * shared_scale[b1 * 128u + lane + 32u * j]))));
  }
  ergo_coop_sph_finish(bv0, bv1, has0, has1, b0, b1, H, row_off, a.eps, a.has_next_norm, a.next_rot_flags,
                       post_w, res_scale, next_w, residual, next_in, next_su, next_rot_out, sh1, sh0, sg, lane);
}

// Single-Mac fused EXL3 MoE combine + shared rotate_out + spherical residual + next wqkv rotate_in (1024 th/row).
[[kernel, max_total_threads_per_threadgroup(1024)]]
void ergo_exl3_combine_res_single(const device float* dn_sums [[buffer(0)]], const device ErgoCoopDesc* dn_descs [[buffer(1)]],
                                  const device uint* expert_ids [[buffer(2)]], const device float* expert_w [[buffer(3)]],
                                  const device float* exp_norm [[buffer(4)]], const device uint* gbuf [[buffer(5)]],
                                  const device float* shared_in [[buffer(6)]], const device float* shared_scale [[buffer(7)]],
                                  const device float* post_w [[buffer(8)]], const device float* res_scale [[buffer(9)]],
                                  const device float* next_w [[buffer(10)]], device float* residual [[buffer(11)]],
                                  device bfloat* next_in [[buffer(12)]], const device ushort* shared_sv [[buffer(13)]],
                                  const device ushort* next_su [[buffer(14)]], device half* next_rot_out [[buffer(15)]],
                                  constant ErgoCombResArgs& a [[buffer(16)]], uint2 gid [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = gid.y;
  if (row >= a.rows) return;
  const uint H = a.hidden, blocks = H >> 7, b0 = uint(sg), b1 = uint(sg) + 32u;
  const bool has0 = b0 < blocks, has1 = b1 < blocks;
  const ulong row_off = ulong(row) * H;
  const device uint* inv_perm = gbuf + 2832u + ulong(a.rows) * a.top_k;
  threadgroup float sh[4][32];
  float bv0[4] = {0,0,0,0}, bv1[4] = {0,0,0,0};
  auto dec_blk = [&](const device float* src, const device ErgoCoopDesc* d, uint blk, thread float (&v)[4], thread float& sq) {
    const uint base = blk * 128u;
    for (uint j = 0u; j < 4u; ++j) v[j] = src[base + lane + 32u * j];
    ergo_coop_h128(v, lane);
    for (uint j = 0u; j < 4u; ++j) {
      const uint n = base + lane + 32u * j;
      float x = (v[j] * 0.08838834764831845f) * ergo_coop_scale(d->sv, n, d->sv_signs);
      if (d->has_bias) x += float(d->bias[n]);
      v[j] = x; sq = fma(x, x, sq);
    }
  };
  for (uint k = 0u; k < a.top_k; k += 2u) {
    const ulong pair0 = ulong(row) * a.top_k + k;
    const uint le0 = expert_ids[pair0];
    const device ErgoCoopDesc* d0 = dn_descs + le0;
    const float w0 = expert_w[pair0];
    const ulong src_row0 = (a.use_inv_perm != 0u) ? ulong(inv_perm[pair0]) : pair0;
    const device float* src0 = dn_sums + src_row0 * H;
    float v0a[4] = {0,0,0,0}, v1a[4] = {0,0,0,0}, sqa = 0.0f;
    if (has0) dec_blk(src0, d0, b0, v0a, sqa);
    if (has1) dec_blk(src0, d0, b1, v1a, sqa);
    const bool has_k1 = (k + 1u) < a.top_k;
    uint le1 = 0u; float w1 = 0.0f;
    float v0b[4] = {0,0,0,0}, v1b[4] = {0,0,0,0}, sqb = 0.0f;
    if (has_k1) {
      const ulong pair1 = pair0 + 1ul;
      le1 = expert_ids[pair1];
      const device ErgoCoopDesc* d1 = dn_descs + le1;
      w1 = expert_w[pair1];
      const ulong src_row1 = (a.use_inv_perm != 0u) ? ulong(inv_perm[pair1]) : pair1;
      const device float* src1 = dn_sums + src_row1 * H;
      if (has0) dec_blk(src1, d1, b0, v0b, sqb);
      if (has1) dec_blk(src1, d1, b1, v1b, sqb);
    }
    const uint sl = ((k >> 1) & 1u) * 2u;
    const float sa = simd_sum(sqa), sb = simd_sum(sqb);
    if (lane == 0u) { sh[sl][sg] = sa; sh[sl + 1u][sg] = sb; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inva = rsqrt(simd_sum(sh[sl][lane]) / float(H) + a.eps);
    const float invb = rsqrt(simd_sum(sh[sl + 1u][lane]) / float(H) + a.eps);
    const device float* ns0 = exp_norm + ulong(le0) * H;
    if (has0) for (uint j = 0u; j < 4u; ++j) { const uint n = b0 * 128u + lane + 32u * j; bv0[j] = fma(w0, float(bfloat(v0a[j] * inva * ns0[n])), bv0[j]); }
    if (has1) for (uint j = 0u; j < 4u; ++j) { const uint n = b1 * 128u + lane + 32u * j; bv1[j] = fma(w0, float(bfloat(v1a[j] * inva * ns0[n])), bv1[j]); }
    if (has_k1) {
      const device float* ns1 = exp_norm + ulong(le1) * H;
      if (has0) for (uint j = 0u; j < 4u; ++j) { const uint n = b0 * 128u + lane + 32u * j; bv0[j] = fma(w1, float(bfloat(v0b[j] * invb * ns1[n])), bv0[j]); }
      if (has1) for (uint j = 0u; j < 4u; ++j) { const uint n = b1 * 128u + lane + 32u * j; bv1[j] = fma(w1, float(bfloat(v1b[j] * invb * ns1[n])), bv1[j]); }
    }
  }
  float sv0[4] = {0,0,0,0}, sv1[4] = {0,0,0,0}, sq_s = 0.0f;
  auto load_sh = [&](uint blk, thread float (&v)[4]) {
    const uint base = blk * 128u;
    for (uint j = 0u; j < 4u; ++j) v[j] = shared_in[row_off + base + lane + 32u * j];
    if ((a.shared_rot_flags & 1u) != 0u) {
      ergo_coop_h128(v, lane);
      const uint signs = (a.shared_rot_flags >> 1) & 1u;
      for (uint j = 0u; j < 4u; ++j) v[j] = float(bfloat((v[j] * 0.08838834764831845f) * ergo_coop_scale(shared_sv, base + lane + 32u * j, signs)));
    } else {
      for (uint j = 0u; j < 4u; ++j) v[j] = float(bfloat(v[j]));
    }
    for (uint j = 0u; j < 4u; ++j) sq_s = fma(v[j], v[j], sq_s);
  };
  if (has0) load_sh(b0, sv0);
  if (has1) load_sh(b1, sv1);
  const uint s0 = (((a.top_k + 1u) >> 1) & 1u) * 2u, s1 = s0 + 1u;
  const float inv_s = rsqrt(ergo_coop_tg_sum32(sq_s, sh[s0], sg, lane) / float(H) + a.eps);
  if (has0) for (uint j = 0u; j < 4u; ++j) bv0[j] = float(bfloat(float(bfloat(bv0[j])) + float(bfloat(sv0[j] * inv_s * shared_scale[b0 * 128u + lane + 32u * j]))));
  if (has1) for (uint j = 0u; j < 4u; ++j) bv1[j] = float(bfloat(float(bfloat(bv1[j])) + float(bfloat(sv1[j] * inv_s * shared_scale[b1 * 128u + lane + 32u * j]))));
  ergo_coop_sph_finish(bv0, bv1, has0, has1, b0, b1, H, row_off, a.eps, a.has_next_norm, a.next_rot_flags,
                       post_w, res_scale, next_w, residual, next_in, next_su, next_rot_out, sh[s1], sh[s0], sg, lane);
}

// 32-TG parallel EXL3 MoE expert + shared rotate_out & exact-pair RMS sq (grid=(32, rows), 288 th/TG, 0-ULP).
[[kernel, max_total_threads_per_threadgroup(288)]]
void ergo_exl3_combine_p1(device float* dn_sums [[buffer(0)]], const device ErgoCoopDesc* dn_descs [[buffer(1)]],
                          const device uint* expert_ids [[buffer(2)]], const device float* shared_in [[buffer(3)]],
                          const device ushort* shared_sv [[buffer(4)]], device float* shared_out [[buffer(5)]],
                          device float* part_sq [[buffer(6)]], constant ErgoCombResArgs& a [[buffer(7)]],
                          uint2 gid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
  const uint H = a.hidden, blocks = H >> 7, b0 = gid.x, b1 = gid.x + 32u, row = gid.y, k = uint(sg);
  if (b0 >= 32u || row >= a.rows || k > a.top_k) return;
  const bool has0 = b0 < blocks, has1 = b1 < blocks;
  float sq = 0.0f;
  if (k < a.top_k) {
    const ulong pair = ulong(row) * a.top_k + k;
    const uint le = expert_ids[pair];
    const device ErgoCoopDesc* d = dn_descs + le;
    device float* row_src = dn_sums + pair * H;
    auto dec_blk = [&](uint blk) {
      const uint base = blk * 128u;
      device float* src = row_src + base;
      float v[4];
      for (uint j = 0u; j < 4u; ++j) v[j] = src[lane + 32u * j];
      ergo_coop_h128(v, lane);
      for (uint j = 0u; j < 4u; ++j) {
        const uint n = base + lane + 32u * j;
        float x = (v[j] * 0.08838834764831845f) * ergo_coop_scale(d->sv, n, d->sv_signs);
        if (d->has_bias) x += float(d->bias[n]);
        src[lane + 32u * j] = x;
        sq = fma(x, x, sq);
      }
    };
    if (has0) dec_blk(b0);
    if (has1) dec_blk(b1);
  } else {
    const ulong row_off = ulong(row) * H;
    auto dec_sh = [&](uint blk) {
      const uint base = blk * 128u;
      float v[4];
      for (uint j = 0u; j < 4u; ++j) v[j] = shared_in[row_off + base + lane + 32u * j];
      if ((a.shared_rot_flags & 1u) != 0u) {
        ergo_coop_h128(v, lane);
        const uint signs = (a.shared_rot_flags >> 1) & 1u;
        for (uint j = 0u; j < 4u; ++j) v[j] = float(bfloat((v[j] * 0.08838834764831845f) * ergo_coop_scale(shared_sv, base + lane + 32u * j, signs)));
      } else {
        for (uint j = 0u; j < 4u; ++j) v[j] = float(bfloat(v[j]));
      }
      device float* dst = shared_out + row_off + base;
      for (uint j = 0u; j < 4u; ++j) { dst[lane + 32u * j] = v[j]; sq = fma(v[j], v[j], sq); }
    };
    if (has0) dec_sh(b0);
    if (has1) dec_sh(b1);
  }
  const float s = simd_sum(sq);
  if (lane == 0u) part_sq[(ulong(row) * (a.top_k + 1u) + k) * 32u + b0] = s;
}

// 64-TG parallel EXL3 MoE expert_norm + weighted combine + shared add -> bv_out (grid=(H/128, rows), 32 th/TG, 0-ULP).
[[kernel, max_total_threads_per_threadgroup(32)]]
void ergo_exl3_combine_p2(const device float* dn_rot [[buffer(0)]], const device uint* expert_ids [[buffer(1)]],
                          const device float* expert_w [[buffer(2)]], const device float* exp_norm [[buffer(3)]],
                          const device float* shared_rot [[buffer(4)]], const device float* shared_scale [[buffer(5)]],
                          const device float* part_sq [[buffer(6)]], device float* bv_out [[buffer(7)]],
                          constant ErgoCombResArgs& a [[buffer(8)]], uint2 gid [[threadgroup_position_in_grid]],
                          ushort lane [[thread_index_in_simdgroup]]) {
  const uint H = a.hidden, blocks = H >> 7, blk = gid.x, row = gid.y;
  if (blk >= blocks || row >= a.rows) return;
  const uint base = blk * 128u;
  const ulong row_off = ulong(row) * H;
  float bv[4] = {0,0,0,0};
  for (uint k = 0u; k < a.top_k; ++k) {
    const ulong p_base = (ulong(row) * (a.top_k + 1u) + k) * 32u;
    const float inv = rsqrt(simd_sum(part_sq[p_base + lane]) / float(H) + a.eps);
    const ulong pair = ulong(row) * a.top_k + k;
    const uint le = expert_ids[pair];
    const float w = expert_w[pair];
    const device float* ns = exp_norm + ulong(le) * H + base;
    const device float* src = dn_rot + pair * H + base;
    for (uint j = 0u; j < 4u; ++j) {
      const uint idx = lane + 32u * j;
      bv[j] = fma(w, float(bfloat(src[idx] * inv * ns[idx])), bv[j]);
    }
  }
  const ulong p_s = (ulong(row) * (a.top_k + 1u) + a.top_k) * 32u;
  const float inv_s = rsqrt(simd_sum(part_sq[p_s + lane]) / float(H) + a.eps);
  const device float* ssrc = shared_rot + row_off + base;
  device float* dst = bv_out + row_off + base;
  for (uint j = 0u; j < 4u; ++j) {
    const uint idx = lane + 32u * j;
    dst[idx] = float(bfloat(float(bfloat(bv[j])) + float(bfloat(ssrc[idx] * inv_s * shared_scale[base + idx]))));
  }
}
