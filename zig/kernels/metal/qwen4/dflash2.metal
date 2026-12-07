// Metal kernels for Qwen4 external DFlash2 drafter (sliding GQA, dynamic conv, parallel radix top-k, selector).
#include <metal_stdlib>
using namespace metal;

struct Qwen4DfTapArgs { uint rows, hidden, streams, taps, at, mode; };
struct Qwen4DfNormArgs { uint rows, width; float eps; uint add; };
struct Qwen4DfConvNormArgs { uint rows, width, block, groups, taps; float eps; };
struct Qwen4DfPrepArgs { uint rows, heads, kv_heads, pos0, stride, q_off, k_off, v_off, ring; float eps; };
struct Qwen4DfConvArgs { uint rows, width, block, groups, side, taps; };
struct Qwen4DfAttnArgs { uint rows, pos0, heads, kv_heads, hi, window, ring, floor, causal; float scale; };
struct Qwen4DfTopkP2Args { uint rows, n, k; };
struct Qwen4DfWalkArgs { uint slots, rank, top, stride, vocab; };

// Copy target 1-stream HC-mixed hidden state [rows, hidden] into F[rows, taps, hidden] at slot `at`.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_df_tap(
    const device bfloat* H [[buffer(0)]], device bfloat* F [[buffer(1)]],
    constant Qwen4DfTapArgs& a [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.hidden || p.y >= a.rows) return;
  F[((size_t)p.y * a.taps + a.at) * a.hidden + p.x] = H[(size_t)p.y * a.hidden + p.x];
}

// Qwen3 RMSNorm over fp32 residual R (optionally adding bf16 X first): bf16(w * bf16(x * rsqrt(mean(x^2) + eps))).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_df_norm(
    device float* R [[buffer(0)]], const device bfloat* X [[buffer(1)]], const device bfloat* w [[buffer(2)]],
    constant Qwen4DfNormArgs& a [[buffer(3)]], device bfloat* out [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
    uint n [[threads_per_threadgroup]]) {
  threadgroup float part[8];
  device float* x = R + (size_t)row * a.width;
  float sum = 0.0f;
  for (uint i = t; i < a.width; i += n) {
    float v = x[i];
    if (a.add) {
      v = float(bfloat(v + float(X[(size_t)row * a.width + i])));
      x[i] = v;
    }
    sum = fma(v, v, sum);
  }
  sum = simd_sum(sum);
  if (t % 32u == 0u) part[t / 32u] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0u; s < n / 32u; ++s) total += part[s];
  const float inv = precise::rsqrt(total / float(a.width) + a.eps);
  device bfloat* y = out + (size_t)row * a.width;
  for (uint i = t; i < a.width; i += n) y[i] = bfloat(float(w[i]) * float(bfloat(x[i] * inv)));
}

// Fused post-conv (side 1) + residual add into fp32 R + Qwen3 RMSNorm into out.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_df_conv_norm(
    const device bfloat* Y [[buffer(0)]], const device bfloat* D [[buffer(1)]], const device bfloat* base [[buffer(2)]],
    device float* R [[buffer(3)]], const device bfloat* w [[buffer(4)]], constant Qwen4DfConvNormArgs& a [[buffer(5)]],
    device bfloat* out [[buffer(6)]], uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  threadgroup float part[8];
  const uint gsize = a.width / a.groups;
  const device bfloat* d = D + (size_t)r * 2u * a.taps * a.groups + a.taps * a.groups;
  const device bfloat* bs = base + (size_t)a.taps * a.width;
  device float* xr = R + (size_t)r * a.width;
  const bool has_prev = (r % a.block) >= 1u;
  float sum = 0.0f;
  for (uint ch = tid; ch < a.width; ch += 256u) {
    const uint g = ch / gsize;
    const float x0 = float(Y[(size_t)r * a.width + ch]);
    float yc = float(bfloat(float(bs[ch]) * x0));
    yc = float(bfloat(fma(float(d[g]), x0, yc)));
    if (has_prev && a.taps >= 2u) {
      const float x1 = float(Y[(size_t)(r - 1u) * a.width + ch]);
      yc = float(bfloat(yc + float(bfloat(float(bs[a.width + ch]) * x1))));
      yc = float(bfloat(fma(float(d[a.groups + g]), x1, yc)));
    }
    const float v = float(bfloat(xr[ch] + yc));
    xr[ch] = v;
    sum = fma(v, v, sum);
  }
  sum = simd_sum(sum);
  if (tid % 32u == 0u) part[tid / 32u] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0u; s < 8u; ++s) total += part[s];
  const float inv = precise::rsqrt(total / float(a.width) + a.eps);
  device bfloat* dst = out + (size_t)r * a.width;
  for (uint ch = tid; ch < a.width; ch += 256u) dst[ch] = bfloat(float(w[ch]) * float(bfloat(xr[ch] * inv)));
}

// Qwen3 RMSNorm over bf16 rows (used for hidden_norm after fc projection).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_df_norm16(
    const device bfloat* X [[buffer(0)]], const device bfloat* w [[buffer(1)]],
    constant Qwen4DfNormArgs& a [[buffer(2)]], device bfloat* out [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
    uint n [[threads_per_threadgroup]]) {
  threadgroup float part[8];
  const device bfloat* x = X + (size_t)row * a.width;
  float sum = 0.0f;
  for (uint i = t; i < a.width; i += n) {
    const float v = float(x[i]);
    sum = fma(v, v, sum);
  }
  sum = simd_sum(sum);
  if (t % 32u == 0u) part[t / 32u] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0u; s < n / 32u; ++s) total += part[s];
  const float inv = precise::rsqrt(total / float(a.width) + a.eps);
  device bfloat* y = out + (size_t)row * a.width;
  for (uint i = t; i < a.width; i += n) y[i] = bfloat(float(w[i]) * float(bfloat(float(x[i]) * inv)));
}

// Per-head QK RMSNorm + NeoX RoPE (using host-precomputed f64->f32 inv_freq[64]) + ring KV write.
[[kernel, max_total_threads_per_threadgroup(32)]] void qwen4_df_prep(
    const device bfloat* X [[buffer(0)]], const device bfloat* qw [[buffer(1)]], const device bfloat* kw [[buffer(2)]],
    const device float* inv_freq [[buffer(3)]], constant Qwen4DfPrepArgs& a [[buffer(4)]],
    device bfloat* Q [[buffer(5)]], device bfloat* K [[buffer(6)]], device bfloat* V [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint unit = tg.x, row = tg.y;
  if (unit >= a.heads + a.kv_heads || row >= a.rows) return;
  const bool is_q = unit < a.heads;
  const uint head = is_q ? unit : unit - a.heads;
  const device bfloat* src = X + (size_t)row * a.stride + (is_q ? a.q_off : a.k_off) + (size_t)head * 128u;
  const device bfloat* w = is_q ? qw : kw;
  const uint p = a.pos0 + row;
  const size_t slot = p % a.ring;
  device bfloat* y = is_q ? Q + ((size_t)row * a.heads + head) * 128u : K + (slot * a.kv_heads + head) * 128u;
  float v[4];
  float sum = 0.0f;
  for (uint j = 0u; j < 4u; ++j) {
    v[j] = float(src[lane + 32u * j]);
    sum = fma(v[j], v[j], sum);
  }
  const float inv = precise::rsqrt(simd_sum(sum) / 128.0f + a.eps);
  threadgroup float nrm[128];
  for (uint j = 0u; j < 4u; ++j) nrm[lane + 32u * j] = float(bfloat(float(w[lane + 32u * j]) * float(bfloat(v[j] * inv))));
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = 0u; j < 4u; ++j) {
    const uint d = lane + 32u * j;
    const uint i = d % 64u;
    const float angle = float(p) * inv_freq[i];
    const float c = float(bfloat(precise::cos(angle))), s = float(bfloat(precise::sin(angle)));
    const float rot = d < 64u ? -nrm[d + 64u] : nrm[d - 64u];
    y[d] = bfloat(float(bfloat(nrm[d] * c)) + float(bfloat(rot * s)));
  }
  if (is_q) return;
  const device bfloat* vs = X + (size_t)row * a.stride + a.v_off + (size_t)head * 128u;
  device bfloat* vd = V + (slot * a.kv_heads + head) * 128u;
  for (uint j = 0u; j < 4u; ++j) vd[lane + 32u * j] = vs[lane + 32u * j];
}

// z-lab dynamic causal conv within each block (side 0 prepare).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_df_conv(
    const device bfloat* X [[buffer(0)]], const device bfloat* D [[buffer(1)]], const device bfloat* base [[buffer(2)]],
    constant Qwen4DfConvArgs& a [[buffer(3)]], device bfloat* Y [[buffer(4)]],
    uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  const uint ch = p.x, r = p.y, g = ch / (a.width / a.groups);
  const device bfloat* d = D + (size_t)r * 2u * a.taps * a.groups + a.side * a.taps * a.groups;
  const device bfloat* bs = base + (size_t)a.side * a.taps * a.width;
  float y = 0.0f;
  for (uint t = 0u; t < a.taps; ++t) {
    if (r % a.block < t) break;
    const float x = float(X[(size_t)(r - t) * a.width + ch]);
    y = float(bfloat(y + float(bfloat(float(bs[(size_t)t * a.width + ch]) * x))));
    y = float(bfloat(fma(float(d[t * a.groups + g]), x, y)));
  }
  Y[(size_t)r * a.width + ch] = bfloat(y);
}

// Single-pass sliding-window GQA attention: 1 TG per (head, row) = 128 TGs, 4 SGs split keys and merge in TG mem.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_df_attn(
    const device bfloat* Q [[buffer(0)]], const device bfloat* K [[buffer(1)]], const device bfloat* V [[buffer(2)]],
    constant Qwen4DfAttnArgs& a [[buffer(3)]], device bfloat* O [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint head = tg.x, row = tg.y;
  const uint kv = head / (a.heads / a.kv_heads);
  const uint p = a.pos0 + row;
  const uint lo = max(p + 1u > a.window ? p + 1u - a.window : 0u, a.floor);
  const uint hi_row = a.causal ? (p + 1u) : a.hi;
  const size_t ld = (size_t)a.kv_heads * 128u;
  const float4 qv = a.scale * float4(*(const device bfloat4*)(Q + ((size_t)row * a.heads + head) * 128u + 4u * lane));
  float4 acc = 0.0f;
  float top = -INFINITY, mass = 0.0f;
  for (uint i = lo + sg; i < hi_row; i += 4u) {
    const size_t at = (size_t)(i % a.ring) * ld + kv * 128u + 4u * lane;
    const float4 vr = float4(*(const device bfloat4*)(V + at));
    const float sc = simd_sum(dot(qv, float4(*(const device bfloat4*)(K + at))));
    const float peak = max(top, sc);
    const float rescale = fast::exp(top - peak);
    const float w = fast::exp(sc - peak);
    mass = mass * rescale + w;
    acc = acc * rescale + w * vr;
    top = peak;
  }
  threadgroup float sm[4], sl[4], so[4][128];
  if (lane == 0u) { sm[sg] = top; sl[sg] = mass; }
  *(threadgroup float4*)(&so[sg][4u * lane]) = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float peak = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
    float denom = 0.0f;
    float4 out = 0.0f;
    if (isfinite(peak)) {
      for (uint s = 0u; s < 4u; ++s) {
        if (!isfinite(sm[s])) continue;
        const float sc = fast::exp(sm[s] - peak);
        denom += sc * sl[s];
        out += sc * (*(threadgroup float4*)(&so[s][4u * lane]));
      }
    }
    *(device bfloat4*)(O + ((size_t)row * a.heads + head) * 128u + 4u * lane) = bfloat4(denom > 0.0f ? out / denom : 0.0f);
  }
}

// Merge chunk winners per row (up to 4096 candidates) into exact top-k using 8 SGs (256 threads).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_df_topk_p2(
    const device float* VIN [[buffer(0)]], const device uint* IIN [[buffer(1)]],
    constant Qwen4DfTopkP2Args& p [[buffer(2)]], device float* VOUT [[buffer(3)]], device uint* IOUT [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (row >= p.rows) return;
  const size_t base = (size_t)row * p.n;
  threadgroup float sg_v[8];
  threadgroup uint sg_i[8];
  float lv[16];
  uint li[16];
  uint cnt = 0u;
  for (uint idx = t; idx < p.n && cnt < 16u; idx += 256u) {
    lv[cnt] = VIN[base + idx];
    li[cnt] = IIN[base + idx];
    ++cnt;
  }
  for (uint m = 0u; m < p.k; ++m) {
    float bv = -INFINITY;
    uint bi = 0xffffffffu, bp = 0u;
    for (uint c = 0u; c < cnt; ++c) {
      if (lv[c] > bv || (lv[c] == bv && li[c] < bi)) { bv = lv[c]; bi = li[c]; bp = c; }
    }
    const float sm = simd_max(bv);
    const uint si = simd_min(bv == sm ? bi : 0xffffffffu);
    if (lane == 0u) { sg_v[sg] = sm; sg_i[sg] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float v = lane < 8u ? sg_v[lane] : -INFINITY;
      const uint id = lane < 8u ? sg_i[lane] : 0xffffffffu;
      const float gm = simd_max(v);
      const uint gi = simd_min(v == gm ? id : 0xffffffffu);
      if (lane == 0u) {
        sg_v[0] = gm; sg_i[0] = gi;
        VOUT[(size_t)row * p.k + m] = gm;
        IOUT[(size_t)row * p.k + m] = gi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (cnt > 0u && bi == sg_i[0]) lv[bp] = -INFINITY;
  }
}

// z-lab CandidateSelector greedy path: slot e scores c after prev as bf16(unary + bf16(dot(bf16(A[p]*H[e]), B[c]))).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_df_walk(
    const device float* UV [[buffer(0)]], const device uint* UI [[buffer(1)]], const device bfloat* H [[buffer(2)]],
    const device bfloat* A [[buffer(3)]], const device bfloat* B [[buffer(4)]],
    constant Qwen4DfWalkArgs& a [[buffer(5)]], device uint* seq [[buffer(6)]],
    uint t [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[8][32];
  threadgroup uint prev;
  if (t == 0u) prev = seq[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = 0u; e < a.slots; ++e) {
    const float ah = float(bfloat(float(A[(size_t)prev * a.rank + t]) * float(H[(size_t)e * a.rank + t])));
    const size_t row_off = (size_t)e * a.stride;
    for (uint c = 0u; c < a.top; ++c) {
      const uint cand = UI[row_off + c];
      const float s = simd_sum(ah * float(B[(size_t)min(cand, a.vocab - 1u) * a.rank + t]));
      if (lane == 0u) part[sg][c] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      float best = -INFINITY;
      uint bi = 0u;
      float sc[32];
      for (uint c = 0u; c < a.top; ++c) {
        float pair = 0.0f;
        for (uint k = 0u; k < a.rank / 32u; ++k) pair += part[k][c];
        const float s = float(bfloat(UV[row_off + c] + float(bfloat(pair))));
        sc[c] = s;
        if (UI[row_off + c] < a.vocab && s > best) { best = s; bi = c; }
      }
      float denom = 0.0f;
      for (uint c = 0u; c < a.top; ++c) {
        if (UI[row_off + c] < a.vocab) denom += exp(sc[c] - best);
      }
      prev = UI[row_off + bi];
      seq[1u + e] = prev;
      seq[16u + e] = as_type<uint>(denom > 0.0f ? (1.0f / denom) : 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
