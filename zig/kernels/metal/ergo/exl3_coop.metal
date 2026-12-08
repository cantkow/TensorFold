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

// CSR-sorted routed EXL3 input Hadamard rotation for cooperative prefill (writes contiguous sorted_pos order).
kernel void ergo_exl3_rotate_in_sorted(const device bfloat* x [[buffer(0)]], const device ErgoCoopDesc* descs [[buffer(1)]],
                                       const device uint* local_ids [[buffer(2)]], const device uint* gbuf [[buffer(3)]],
                                       device half* dst [[buffer(4)]], constant ErgoCoopRotArgs& a [[buffer(5)]],
                                       uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint sp = tg.y;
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

// CSR-sorted fused up rotate_out -> BF16 -> ReLU^2 -> BF16 -> down rotate_in in contiguous sorted_pos order.
kernel void ergo_exl3_up_relu2_down_rot_sorted(const device float* up_sums [[buffer(0)]],
                                               const device ErgoCoopDesc* up_descs [[buffer(1)]],
                                               const device ErgoCoopDesc* dn_descs [[buffer(2)]],
                                               const device uint* local_ids [[buffer(3)]],
                                               const device uint* gbuf [[buffer(4)]], device half* dn_rot [[buffer(5)]],
                                               constant ErgoCoopRotArgs& a [[buffer(6)]],
                                               uint2 tg [[threadgroup_position_in_grid]],
                                               uint lane [[thread_index_in_simdgroup]]) {
  const uint sp = tg.y;
  if (sp >= gbuf[15u]) return;
  const uint pair = gbuf[2832u + sp];
  const uint le = local_ids[pair];
  if (le >= a.local_count) return;
  const uint base = tg.x * 128u;
  const device ErgoCoopDesc *ud = up_descs + le, *dd = dn_descs + le;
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
  for (uint j = 0u; j < 4u; ++j) dn_rot[ulong(sp) * a.dim + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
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
    auto emit_next = [&](uint blk, thread float (&rn)[4]) {
      const uint base = blk * 128u;
      float y[4];
      for (uint j = 0u; j < 4u; ++j) {
        const uint n = base + lane + 32u * j;
        const bfloat yb = bfloat(rn[j] * inv_r * next_w[n]);
        if (!do_rot) next_in[row_off + n] = yb; else y[j] = float(yb) * ergo_coop_scale(next_su, n, nsigns);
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
  threadgroup float sh[2][32];
  float bv0[4] = {0,0,0,0}, bv1[4] = {0,0,0,0};
  for (uint k = 0u; k < a.top_k; ++k) {
    const ulong pair = ulong(row) * a.top_k + k;
    const uint le = expert_ids[pair];
    const device ErgoCoopDesc* d = dn_descs + le;
    const float w = expert_w[pair];
    const ulong src_row = (a.use_inv_perm != 0u) ? ulong(inv_perm[pair]) : pair;
    const device float* src = dn_sums + src_row * H;
    float v0[4] = {0,0,0,0}, v1[4] = {0,0,0,0}, sq = 0.0f;
    auto dec_blk = [&](uint blk, thread float (&v)[4]) {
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
    if (has0) dec_blk(b0, v0);
    if (has1) dec_blk(b1, v1);
    const float inv = rsqrt(ergo_coop_tg_sum32(sq, sh[k & 1u], sg, lane) / float(H) + a.eps);
    const device float* ns = exp_norm + ulong(le) * H;
    if (has0) for (uint j = 0u; j < 4u; ++j) { const uint n = b0 * 128u + lane + 32u * j; bv0[j] = fma(w, float(bfloat(v0[j] * inv * ns[n])), bv0[j]); }
    if (has1) for (uint j = 0u; j < 4u; ++j) { const uint n = b1 * 128u + lane + 32u * j; bv1[j] = fma(w, float(bfloat(v1[j] * inv * ns[n])), bv1[j]); }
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
  const uint s0 = a.top_k & 1u, s1 = s0 ^ 1u;
  const float inv_s = rsqrt(ergo_coop_tg_sum32(sq_s, sh[s0], sg, lane) / float(H) + a.eps);
  if (has0) for (uint j = 0u; j < 4u; ++j) bv0[j] = float(bfloat(float(bfloat(bv0[j])) + float(bfloat(sv0[j] * inv_s * shared_scale[b0 * 128u + lane + 32u * j]))));
  if (has1) for (uint j = 0u; j < 4u; ++j) bv1[j] = float(bfloat(float(bfloat(bv1[j])) + float(bfloat(sv1[j] * inv_s * shared_scale[b1 * 128u + lane + 32u * j]))));
  ergo_coop_sph_finish(bv0, bv1, has0, has1, b0, b1, H, row_off, a.eps, a.has_next_norm, a.next_rot_flags,
                       post_w, res_scale, next_w, residual, next_in, next_su, next_rot_out, sh[s1], sh[s0], sg, lane);
}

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
  else win = (hi << (bo + W - 32u)) | (lo >> (64u - W - bo));
  const uint sa = (win >> O1) & 0xFFFFu, sb = win & 0xFFFFu;
  if constexpr (IS_MCG) return half2(ergo_cp_mcg_half(sa), ergo_cp_mcg_half(sb));
  else return ergo_cp_mul1_h2(sa, sb);
}
template <uint HALVES, bool IS_MCG, typename R>
inline void ergo_cp_dec(uint a0, uint a1, uint a2, uint a3, uint a4, uint b0, uint b1, uint b2, uint b3, uint b4,
                        uint sl, uint sr, uint cmask, thread R& right) {
  const uint w0a = (a0 << sl) | ((a1 >> sr) & cmask), w1a = (a1 << sl) | ((a2 >> sr) & cmask);
  const uint w2a = (HALVES >= 7u) ? ((a2 << sl) | ((a3 >> sr) & cmask)) : 0u;
  const uint w0b = (b0 << sl) | ((b1 >> sr) & cmask), w1b = (b1 << sl) | ((b2 >> sr) & cmask);
  const uint w2b = (HALVES >= 7u) ? ((b2 << sl) | ((b3 >> sr) & cmask)) : 0u;
  const uint w3a = (HALVES >= 13u) ? ((a3 << sl) | ((a4 >> sr) & cmask)) : 0u;
  const uint w3b = (HALVES >= 13u) ? ((b3 << sl) | ((b4 >> sr) & cmask)) : 0u;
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

// Double-buffered cooperative Metal 4 NAX EXL3 prefill (BM x BN x 32): 2D-swizzled dense or CSR-sorted routed MoE.
template <uint HALVES, bool IS_MCG, uint BM, uint BN, uint NSG, bool IS_DENSE, typename TW>
inline void ergo_exl3_coop_impl(const device half* X, const device ErgoCoopDesc* descs, const device uint* gbuf,
                                const device uchar* dense_t, device float* sums, constant ErgoCoopMatArgs& a,
                                uint2 tg, ushort sg, ushort lane, thread TW& tW0, thread TW& tW1, threadgroup uint* raw_sm) {
  using namespace mpp::tensor_ops;
  constexpr uint BK = 32u, W32 = 4u * HALVES, RING = 128u * HALVES, E0 = HALVES >> 1, TILE_B = 32u * HALVES, U4P = 2u * HALVES;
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
  const uint n_sub = uint(sg) >> 1, k_sub = uint(sg) & 1u, n_tile_idx = (n0 >> 5) + n_sub;
  const short2 home = ergo_cp_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint p0 = (4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3);
  const uint start0 = ((p0 >> 1) * HALVES + E0 + RING - 16u) % RING;
  const uint s0 = start0 >> 5, sl = start0 & 31u, sr = (32u - sl) & 31u, cmask = 0u - uint(sl != 0u);
  const uint s1 = (s0 + 1u == W32) ? 0u : (s0 + 1u), s2 = (s1 + 1u == W32) ? 0u : (s1 + 1u), s3 = (s2 + 1u == W32) ? 0u : (s2 + 1u);
  const uint s4 = (HALVES >= 13u) ? ((s3 + 1u == W32) ? 0u : (s3 + 1u)) : 0u;
  const ulong n_stride = IS_DENSE ? (ulong(K >> 4) * ulong(TILE_B)) : descs[le].tile_n_stride;
  const device uchar* base_t = IS_DENSE ? dense_t : descs[le].trellis;
  const device uchar* r_ptr = base_t + ulong(n_tile_idx) * n_stride + ulong(k_sub) * TILE_B;
  threadgroup uint* st = raw_sm + uint(sg) * (2u * W32);

  constexpr auto dec_shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dec_shape, execution_simdgroup> dec_op;
  auto right = dec_op.template get_right_input_cooperative_tensor<half, half, float>();
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tX((device half*)(X + ulong(off + m0) * K), dextents<int32_t, 2>(K, m_rem));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(sums + ulong(off + m0) * N + n0, dextents<int32_t, 2>(N, m_rem));
  auto sW0_sg = tW0.slice(int(k_sub * 16u), int(n_sub * 32u));
  auto sW1_sg = tW1.slice(int(k_sub * 16u), int(n_sub * 32u));

  constexpr auto coop_shape = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<coop_shape, execution_simdgroups<NSG>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(tX), TW, float>();
  constexpr ushort C_ACC = (BM * BN) / (NSG * 32u);
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < C_ACC; ++i) acc[i] = 0.0f;

  auto decode_into = [&](thread auto& sW_dst) {
    uint a0, a1, a2, a3 = 0u, a4 = 0u, b0, b1, b2, b3 = 0u, b4 = 0u;
    if constexpr (HALVES <= 7u) {
      const device uint* rpu = reinterpret_cast<const device uint*>(r_ptr);
      a0 = rpu[s0]; a1 = rpu[s1]; a2 = rpu[s2]; a3 = (HALVES >= 7u) ? rpu[s3] : 0u;
      b0 = rpu[W32 + s0]; b1 = rpu[W32 + s1]; b2 = rpu[W32 + s2]; b3 = (HALVES >= 7u) ? rpu[W32 + s3] : 0u;
    } else {
      const device uint4* rp4 = reinterpret_cast<const device uint4*>(r_ptr);
      threadgroup uint4* sp4 = reinterpret_cast<threadgroup uint4*>(st);
      if (U4P >= 32u || lane < U4P) sp4[lane] = rp4[lane];
      if (U4P > 32u && lane < (U4P - 32u)) sp4[32u + lane] = rp4[32u + lane];
      simdgroup_barrier(mem_flags::mem_threadgroup);
      a0 = st[s0]; a1 = st[s1]; a2 = st[s2]; a3 = st[s3]; a4 = (HALVES >= 13u) ? st[s4] : 0u;
      b0 = st[W32 + s0]; b1 = st[W32 + s1]; b2 = st[W32 + s2]; b3 = st[W32 + s3]; b4 = (HALVES >= 13u) ? st[W32 + s4] : 0u;
    }
    r_ptr += 2u * TILE_B;
    ergo_cp_dec<HALVES, IS_MCG>(a0, a1, a2, a3, a4, b0, b1, b2, b3, b4, sl, sr, cmask, right);
    right.store(sW_dst);
  };

  decode_into(sW0_sg);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = 0u; k < K; k += 2u * BK) {
    auto sX0 = tX.slice(int(k), 0);
    op.run(sX0, tW0, acc);
    decode_into(sW1_sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sX1 = tX.slice(int(k + BK), 0);
    op.run(sX1, tW1, acc);
    if (k + 2u * BK < K) { decode_into(sW0_sg); threadgroup_barrier(mem_flags::mem_threadgroup); }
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
  const uint k_tiles = a.k >> 4, steps = k_tiles >> 3, k0_tile = tg.y * steps;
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

#define ERGO_COOP_SET(NAME, H, MCG) \
  [[kernel, max_total_threads_per_threadgroup(256)]] void ergo_exl3_dense_##NAME##_deq(const device uchar* t [[buffer(0)]], device half* W [[buffer(1)]], constant ErgoDeqArgs& a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { ergo_exl3_dense_deq_impl<(H),(MCG)>(t,W,a,tg,sg,ln); } \
  [[kernel, max_total_threads_per_threadgroup(128)]] void ergo_exl3_dense_##NAME##_pf64(const device half* X [[buffer(0)]], const device uchar* t [[buffer(1)]], device float* s [[buffer(2)]], constant ErgoCoopMatArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup half w[2*64*32]; threadgroup uint sm[(H)<=7u?1u:4u*8u*(H)]; tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> t0(w, dextents<int32_t, 2>(32, 64)), t1(w + 64*32, dextents<int32_t, 2>(32, 64)); ergo_exl3_coop_impl<(H),(MCG),64u,64u,4u,true>(X,nullptr,nullptr,t,s,a,tg,sg,ln,t0,t1,sm); } \
  [[kernel, max_total_threads_per_threadgroup(128)]] void ergo_exl3_dense_##NAME##_pf128(const device half* X [[buffer(0)]], const device uchar* t [[buffer(1)]], device float* s [[buffer(2)]], constant ErgoCoopMatArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup half w[2*64*32]; threadgroup uint sm[(H)<=7u?1u:4u*8u*(H)]; tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> t0(w, dextents<int32_t, 2>(32, 64)), t1(w + 64*32, dextents<int32_t, 2>(32, 64)); ergo_exl3_coop_impl<(H),(MCG),128u,64u,4u,true>(X,nullptr,nullptr,t,s,a,tg,sg,ln,t0,t1,sm); } \
  [[kernel, max_total_threads_per_threadgroup(128)]] void ergo_exl3_##NAME##_pf32(const device half* X [[buffer(0)]], const device ErgoCoopDesc* d [[buffer(1)]], const device uint* g [[buffer(2)]], device float* s [[buffer(3)]], constant ErgoCoopMatArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup half w[2*64*32]; threadgroup uint sm[(H)<=7u?1u:4u*8u*(H)]; tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> t0(w, dextents<int32_t, 2>(32, 64)), t1(w + 64*32, dextents<int32_t, 2>(32, 64)); ergo_exl3_coop_impl<(H),(MCG),32u,64u,4u,false>(X,d,g,nullptr,s,a,tg,sg,ln,t0,t1,sm); } \
  [[kernel, max_total_threads_per_threadgroup(128)]] void ergo_exl3_##NAME##_pf64(const device half* X [[buffer(0)]], const device ErgoCoopDesc* d [[buffer(1)]], const device uint* g [[buffer(2)]], device float* s [[buffer(3)]], constant ErgoCoopMatArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup half w[2*64*32]; threadgroup uint sm[(H)<=7u?1u:4u*8u*(H)]; tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> t0(w, dextents<int32_t, 2>(32, 64)), t1(w + 64*32, dextents<int32_t, 2>(32, 64)); ergo_exl3_coop_impl<(H),(MCG),64u,64u,4u,false>(X,d,g,nullptr,s,a,tg,sg,ln,t0,t1,sm); } \
  [[kernel, max_total_threads_per_threadgroup(128)]] void ergo_exl3_##NAME##_pf128(const device half* X [[buffer(0)]], const device ErgoCoopDesc* d [[buffer(1)]], const device uint* g [[buffer(2)]], device float* s [[buffer(3)]], constant ErgoCoopMatArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { threadgroup half w[2*64*32]; threadgroup uint sm[(H)<=7u?1u:4u*8u*(H)]; tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> t0(w, dextents<int32_t, 2>(32, 64)), t1(w + 64*32, dextents<int32_t, 2>(32, 64)); ergo_exl3_coop_impl<(H),(MCG),128u,64u,4u,false>(X,d,g,nullptr,s,a,tg,sg,ln,t0,t1,sm); }

ERGO_COOP_SET(mul1_4,   4u, false)
ERGO_COOP_SET(mul1_5,   5u, false)
ERGO_COOP_SET(mul1_6,   6u, false)
ERGO_COOP_SET(mul1_7,   7u, false)
ERGO_COOP_SET(mul1_8,   8u, false)
ERGO_COOP_SET(mul1_9,   9u, false)
ERGO_COOP_SET(mul1_10, 10u, false)
ERGO_COOP_SET(mul1_11, 11u, false)
ERGO_COOP_SET(mul1_12, 12u, false)
ERGO_COOP_SET(mul1_13, 13u, false)
ERGO_COOP_SET(mul1_14, 14u, false)
ERGO_COOP_SET(mul1_15, 15u, false)
ERGO_COOP_SET(mul1_16, 16u, false)
ERGO_COOP_SET(mcg_4,    4u, true)
ERGO_COOP_SET(mcg_6,    6u, true)
ERGO_COOP_SET(mcg_8,    8u, true)
ERGO_COOP_SET(mcg_10,  10u, true)
ERGO_COOP_SET(mcg_12,  12u, true)
ERGO_COOP_SET(mcg_14,  14u, true)
ERGO_COOP_SET(mcg_16,  16u, true)
#undef ERGO_COOP_SET
#endif
