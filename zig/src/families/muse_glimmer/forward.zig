//! Full 52-layer forward pass encoding for Muse Glimmer 1.5 on Metal 4.
const std = @import("std");
const mtl = @import("metal");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const State = @import("state.zig").State;
const round = @import("round.zig");
const dflash2 = @import("dflash2.zig");
const vision = @import("vision.zig");

pub const VisSpan = struct {
    pos: u32,
    count: u32,
    src_row: u32,
};

pub const VisOverride = struct {
    pipes: *const vision.VisionPipelines,
    rows_buf: mtl.Buffer,
    spans: []const VisSpan,
    chunk_pos: u32,
};

pub const LmHeadQ6 = struct {
    wlo: mtl.Buffer,
    whi: mtl.Buffer,
    sc: mtl.Buffer,
    xh: mtl.Buffer,
};

pub const Options = struct {
    /// Number of trailing rows to compute final norm + LM head + softcap + argmax for (0 = skip head, 1 = last row, rows = all).
    logits_rows: u32 = 1,
    /// Optional DFlash-2 drafter to capture target layer taps and update context KV cache.
    drafter: ?*const dflash2.Drafter = null,
    /// Optional pre-encoded multimodal (image/video) embeddings to splice into `sc.h` during single-slot prefill.
    vis: ?VisOverride = null,
    /// Optional load-time Q6 NAX quantized target LM head (shared with drafter when present; 0-ULP bit-exact for rows 1..128).
    lm_head_q6: ?LmHeadQ6 = null,
};

inline fn sync(e: mtl.ComputeEncoder) void {
    if (e.dispatchType() == .concurrent) e.barrier();
}

inline fn project(
    k: *const kernels.Kernels,
    e: mtl.ComputeEncoder,
    sc: *const round.Scratch,
    x: kernels.Ref,
    lin: weights.Linear,
    y: kernels.Ref,
    k_dim: u32,
    n_dim: u32,
    rows: u32,
) void {
    switch (lin) {
        .bf16 => |w| k.dense(e, x, w, y, false, .{ .K = k_dim, .N = n_dim, .rows = rows, .x_stride = k_dim, .y_stride = n_dim }),
        .exl3 => |mat| k.exl3Linear(e, x, mat, y, sc.exl3_rot.?, sc.exl3_sums0.?, sc.exl3_deq.?, rows),
    }
}

pub fn encode(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *const round.Scratch,
    e: mtl.ComputeEncoder,
    opt: Options,
) void {
    const c = m.c;
    const rows = sc.rows;
    const H = c.hidden;
    const I = c.intermediate;
    const Q = c.qDim();
    const KV = c.kvDim();
    const sm_scale = c.smScale();

    // 1. Embedding lookup + weightless RMSNorm -> sc.h
    k.embedRmsNorm(e, sc.ref("ids"), m.embed, sc.ref("h"), .{
        .D = H,
        .rows = rows,
        .x_stride = H,
        .y_stride = H,
        .eps = c.rms_norm_eps,
    });
    sync(e);

    // 1b. Splice pre-encoded vision/video embeddings into sc.h for any overlapping visual spans.
    if (opt.vis) |vis| {
        const chunk_start = vis.chunk_pos;
        const chunk_end = chunk_start + rows;
        var patched = false;
        for (vis.spans) |sp| {
            const ov_start = @max(chunk_start, sp.pos);
            const ov_end = @min(chunk_end, sp.pos + sp.count);
            if (ov_start < ov_end) {
                vis.pipes.embedOverride(e, .{ .buf = vis.rows_buf }, sc.ref("h"), .{
                    .count = ov_end - ov_start,
                    .D = H,
                    .src_row = sp.src_row + (ov_start - sp.pos),
                    .dst_row = ov_start - chunk_start,
                });
                patched = true;
            }
        }
        if (patched) sync(e);
    }

    // 2. Transformer layers (3:1 sliding RoPE / full NoPE + gated attention + sandwich Gemma norms + SwiGLU)
    var qkvg_rot_ready = false;
    for (m.layers, 0..) |*lay, li| {
        const is_full = c.is_full[li];
        const kv_idx = c.layer_kv_idx[li];
        const k_cache: kernels.Ref = .{ .buf = if (is_full) st.full_k[kv_idx] else st.slide_k[kv_idx] };
        const v_cache: kernels.Ref = .{ .buf = if (is_full) st.full_v[kv_idx] else st.slide_v[kv_idx] };
        const kv_stride: u32 = if (is_full) st.limits.max_ctx else st.limits.ring_size;
        const ring_mask: u32 = if (is_full) 0 else (st.limits.ring_size - 1);
        const window: u32 = if (is_full) 0 else c.sliding_window;

        // Pre-attention Gemma RMSNorm + Q, K, V, Gate projections
        if (lay.shared_qkvg_suh and lay.q_proj == .exl3 and lay.k_proj == .exl3 and lay.v_proj == .exl3 and lay.gate_proj == .exl3) {
            if (!qkvg_rot_ready) {
                k.rmsNormGemmaExl3RotIn(e, sc.ref("h"), lay.input_norm, lay.q_proj.exl3.suh, sc.exl3_rot.?, H, rows, c.rms_norm_eps);
                sync(e);
            }
            qkvg_rot_ready = false;
            k.exl3QkvgFromRot(
                e,
                lay.q_proj.exl3,
                lay.k_proj.exl3,
                lay.v_proj.exl3,
                lay.gate_proj.exl3,
                sc.ref("q"),
                sc.ref("k"),
                sc.ref("v"),
                sc.ref("g"),
                sc.exl3_rot.?,
                sc.exl3_sums0.?,
                sc.exl3_sums1.?,
                sc.exl3_deq.?,
                rows,
            );
            sync(e);
        } else {
            k.rmsNormGemma(e, sc.ref("h"), lay.input_norm, sc.ref("x"), .{
                .D = H,
                .rows = rows,
                .x_stride = H,
                .y_stride = H,
                .eps = c.rms_norm_eps,
            });
            sync(e);
            if (lay.q_proj == .bf16 and lay.k_proj == .bf16 and lay.v_proj == .bf16 and lay.gate_proj == .bf16) {
                k.dense(e, sc.ref("x"), lay.q_proj.bf16, sc.ref("q"), false, .{ .K = H, .N = Q, .rows = rows, .x_stride = H, .y_stride = Q });
                k.dense(e, sc.ref("x"), lay.k_proj.bf16, sc.ref("k"), false, .{ .K = H, .N = KV, .rows = rows, .x_stride = H, .y_stride = KV });
                k.dense(e, sc.ref("x"), lay.v_proj.bf16, sc.ref("v"), false, .{ .K = H, .N = KV, .rows = rows, .x_stride = H, .y_stride = KV });
                k.dense(e, sc.ref("x"), lay.gate_proj.bf16, sc.ref("g"), false, .{ .K = H, .N = Q, .rows = rows, .x_stride = H, .y_stride = Q });
                sync(e);
            } else {
                project(k, e, sc, sc.ref("x"), lay.q_proj, sc.ref("q"), H, Q, rows);
                sync(e);
                project(k, e, sc, sc.ref("x"), lay.k_proj, sc.ref("k"), H, KV, rows);
                sync(e);
                project(k, e, sc, sc.ref("x"), lay.v_proj, sc.ref("v"), H, KV, rows);
                sync(e);
                project(k, e, sc, sc.ref("x"), lay.gate_proj, sc.ref("g"), H, Q, rows);
                sync(e);
            }
        }

        // QK-norm + qk_scale on Q + RoPE (when theta > 0) + KV cache store
        k.qkNormRopeKv(e, sc.ref("q"), sc.ref("k"), sc.ref("v"), k_cache, v_cache, sc.ref("mrows"), .{
            .rows = rows,
            .n_heads = c.n_heads,
            .n_kv = c.n_kv,
            .head_dim = c.head_dim,
            .kv_stride_slot = kv_stride,
            .ring_mask = ring_mask,
            .eps = c.rms_norm_eps,
            .qk_scale = c.qk_scale_factor,
            .theta = c.rope_theta[li],
        });
        sync(e);

        // Attention: Metal 4 NAX FlashAttention for single-slot large batches, fixed-split FlashDecoding otherwise
        // so 16-row speculative verify is 0-ULP bit-exact with 1-row plain decode at every position.
        if (sc.single_slot and rows > 16) {
            const slot_off: usize = @as(usize, sc.first_slot) * kv_stride * KV * 2;
            const nax_ok = (c.n_heads == 32 and c.n_kv == 2 and c.head_dim == 128) and (if (is_full)
                k.attnPrefillNaxFull(e, sc.ref("q"), k_cache.at(slot_off), v_cache.at(slot_off), sc.ref("attn_out"), rows, sc.first_pos)
            else
                k.attnPrefillNaxSlide(e, sc.ref("q"), k_cache.at(slot_off), v_cache.at(slot_off), sc.ref("attn_out"), rows, sc.first_pos, window, st.limits.ring_size));
            if (!nax_ok) {
                k.attnPrefill(e, sc.ref("q"), k_cache, v_cache, sc.ref("mrows"), sc.ref("attn_out"), .{
                    .rows = rows,
                    .n_heads = c.n_heads,
                    .n_kv = c.n_kv,
                    .head_dim = c.head_dim,
                    .kv_stride_slot = kv_stride,
                    .ring_mask = ring_mask,
                    .window = window,
                    .splits = 1,
                    .sm_scale = sm_scale,
                });
            }
        } else {
            const splits: u32 = if (is_full) round.max_splits else 4;
            k.attnDecode(
                e,
                sc.ref("q"),
                k_cache,
                v_cache,
                sc.ref("mrows"),
                sc.ref("attn_out"),
                sc.ref("part_o"),
                sc.ref("part_m"),
                sc.ref("part_l"),
                .{
                    .rows = rows,
                    .n_heads = c.n_heads,
                    .n_kv = c.n_kv,
                    .head_dim = c.head_dim,
                    .kv_stride_slot = kv_stride,
                    .ring_mask = ring_mask,
                    .window = window,
                    .splits = splits,
                    .sm_scale = sm_scale,
                },
            );
        }
        sync(e);

        // Sigmoid output gate + O projection + post-attention Gemma RMSNorm + residual add into sc.h
        const ffn_fused_exl3 = (lay.shared_gu_suh and lay.mlp_gate == .exl3 and lay.mlp_up == .exl3 and lay.mlp_down == .exl3 and H <= 8192);
        var ffn_rot_ready = false;
        if (lay.o_proj == .exl3 and H <= 8192) {
            k.sigmoidMulExl3RotIn(e, sc.ref("g"), sc.ref("attn_out"), lay.o_proj.exl3.suh, sc.exl3_rot.?, Q, rows);
            sync(e);
            if (ffn_fused_exl3) {
                k.exl3MatmulPostNormPreNormRotInFromRot(
                    e,
                    lay.o_proj.exl3,
                    sc.ref("h"),
                    lay.post_attn_norm,
                    c.post_norm_eps,
                    lay.pre_ffn_norm,
                    c.rms_norm_eps,
                    lay.mlp_gate.exl3.suh,
                    sc.exl3_rot.?,
                    sc.exl3_sums0.?,
                    sc.exl3_deq.?,
                    rows,
                );
                sync(e);
                ffn_rot_ready = true;
            } else {
                k.exl3MatmulPostNormAddFromRot(e, lay.o_proj.exl3, sc.ref("h"), lay.post_attn_norm, c.post_norm_eps, sc.exl3_rot.?, sc.exl3_sums0.?, sc.exl3_deq.?, rows);
                sync(e);
            }
        } else {
            k.sigmoidMul(e, sc.ref("g"), sc.ref("attn_out"), rows * Q);
            sync(e);
            project(k, e, sc, sc.ref("attn_out"), lay.o_proj, sc.ref("o"), Q, H, rows);
            sync(e);
            k.postNormAdd(e, sc.ref("h"), sc.ref("o"), lay.post_attn_norm, .{
                .D = H,
                .rows = rows,
                .x_stride = H,
                .y_stride = H,
                .eps = c.post_norm_eps,
            });
            sync(e);
        }

        // Pre-FFN Gemma RMSNorm + MLP gate/up + SwiGLU + MLP down + post-FFN Gemma RMSNorm + residual add
        if (ffn_fused_exl3) {
            if (!ffn_rot_ready) {
                k.rmsNormGemmaExl3RotIn(e, sc.ref("h"), lay.pre_ffn_norm, lay.mlp_gate.exl3.suh, sc.exl3_rot.?, H, rows, c.rms_norm_eps);
                sync(e);
            }
            k.exl3GuSwigluRotInFromRot(
                e,
                lay.mlp_gate.exl3,
                lay.mlp_up.exl3,
                lay.mlp_down.exl3.suh,
                sc.exl3_rot.?,
                sc.exl3_sums0.?,
                sc.exl3_sums1.?,
                sc.exl3_deq.?,
                rows,
            );
            sync(e);
            const next_fused_qkvg = (li + 1 < m.layers.len) and
                m.layers[li + 1].shared_qkvg_suh and
                m.layers[li + 1].q_proj == .exl3 and
                m.layers[li + 1].k_proj == .exl3 and
                m.layers[li + 1].v_proj == .exl3 and
                m.layers[li + 1].gate_proj == .exl3;
            if (next_fused_qkvg) {
                k.exl3MatmulPostNormPreNormRotInFromRot(
                    e,
                    lay.mlp_down.exl3,
                    sc.ref("h"),
                    lay.post_ffn_norm,
                    c.post_norm_eps,
                    m.layers[li + 1].input_norm,
                    c.rms_norm_eps,
                    m.layers[li + 1].q_proj.exl3.suh,
                    sc.exl3_rot.?,
                    sc.exl3_sums0.?,
                    sc.exl3_deq.?,
                    rows,
                );
                sync(e);
                qkvg_rot_ready = true;
            } else {
                k.exl3MatmulPostNormAddFromRot(e, lay.mlp_down.exl3, sc.ref("h"), lay.post_ffn_norm, c.post_norm_eps, sc.exl3_rot.?, sc.exl3_sums0.?, sc.exl3_deq.?, rows);
                sync(e);
            }
        } else {
            k.rmsNormGemma(e, sc.ref("h"), lay.pre_ffn_norm, sc.ref("x"), .{
                .D = H,
                .rows = rows,
                .x_stride = H,
                .y_stride = H,
                .eps = c.rms_norm_eps,
            });
            sync(e);
            if (lay.shared_gu_suh and lay.mlp_gate == .exl3 and lay.mlp_up == .exl3) {
                k.exl3GuShared(
                    e,
                    sc.ref("x"),
                    lay.mlp_gate.exl3,
                    lay.mlp_up.exl3,
                    sc.ref("mlp_gate"),
                    sc.ref("mlp_up"),
                    sc.exl3_rot.?,
                    sc.exl3_sums0.?,
                    sc.exl3_sums1.?,
                    sc.exl3_deq.?,
                    rows,
                );
                sync(e);
            } else if (lay.mlp_gate == .bf16 and lay.mlp_up == .bf16) {
                k.dense(e, sc.ref("x"), lay.mlp_gate.bf16, sc.ref("mlp_gate"), false, .{ .K = H, .N = I, .rows = rows, .x_stride = H, .y_stride = I });
                k.dense(e, sc.ref("x"), lay.mlp_up.bf16, sc.ref("mlp_up"), false, .{ .K = H, .N = I, .rows = rows, .x_stride = H, .y_stride = I });
                sync(e);
            } else {
                project(k, e, sc, sc.ref("x"), lay.mlp_gate, sc.ref("mlp_gate"), H, I, rows);
                sync(e);
                project(k, e, sc, sc.ref("x"), lay.mlp_up, sc.ref("mlp_up"), H, I, rows);
                sync(e);
            }
            k.swiglu(e, sc.ref("mlp_gate"), sc.ref("mlp_up"), sc.ref("mlp_act"), rows * I);
            sync(e);
            project(k, e, sc, sc.ref("mlp_act"), lay.mlp_down, sc.ref("o"), I, H, rows);
            sync(e);
            k.postNormAdd(e, sc.ref("h"), sc.ref("o"), lay.post_ffn_norm, .{
                .D = H,
                .rows = rows,
                .x_stride = H,
                .y_stride = H,
                .eps = c.post_norm_eps,
            });
            sync(e);
        }

        // Capture residual tap for DFlash-2 drafter if this layer is tapped.
        // When qkvg_rot_ready is true, sc.h is untouched until the next layer's O-proj post-norm,
        // so encodeTap runs concurrently with the next layer's QKVG projection with zero extra barrier!
        if (opt.drafter) |dr| {
            if (dr.c.tapIndexOf(li)) |tap_idx| {
                dr.encodeTap(e, sc.ref("h"), rows, tap_idx);
                if (!qkvg_rot_ready) sync(e);
            }
        }
    }

    // 2b. Update DFlash-2 drafter context KV cache from captured taps.
    if (opt.drafter) |dr| {
        dr.encodeContextUpdate(k, e, sc.ref("mrows"), rows);
    }

    // 3. Final plain RMSNorm (no +1 offset) + LM head + output_multiplier + tanh softcap + argmax
    const lrows = opt.logits_rows;
    if (lrows > 0) {
        const first_row: usize = rows - lrows;
        const h_tail = sc.ref("h").at(first_row * H * 2);
        if (opt.lm_head_q6) |lq| {
            k.rmsNormPlainF16(e, h_tail, m.final_norm, lq.xh, H, lrows, c.rms_norm_eps);
            sync(e);
            k.q6LmHeadF32(e, lq.xh, lq.wlo, lq.whi, lq.sc, sc.ref("logits"), lrows, c.vocab, H);
            sync(e);
        } else {
            k.rmsNormPlain(e, h_tail, m.final_norm, sc.ref("x"), .{
                .D = H,
                .rows = lrows,
                .x_stride = H,
                .y_stride = H,
                .eps = c.rms_norm_eps,
            });
            sync(e);

            k.denseLmHead(e, sc.ref("x"), m.lm_head, sc.ref("logits"), .{
                .K = H,
                .N = c.vocab,
                .rows = lrows,
                .x_stride = H,
                .y_stride = c.vocab,
            });
            sync(e);
        }

        k.softcapArgmax(e, sc.ref("logits"), sc.ref("tokens"), .{
            .vocab = c.vocab,
            .rows = lrows,
            .out_mult = c.output_multiplier,
            .softcap = c.final_logit_softcapping,
        });
    }
}
