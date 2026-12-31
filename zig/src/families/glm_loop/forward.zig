//! GLM-5.4 (glm_loop) 106-slot forward pass with Cycle-1 SWA MLA, EXL3, Q8/Q4 KV, and DFlash2 taps.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const wt = @import("weights.zig");
const kn = @import("kernels.zig");
const st = @import("state.zig");
const rd = @import("round.zig");
const ec = @import("expert_cache.zig");
const x3_gl = @import("exl3.zig");
const fq2_gl = @import("fitq2.zig");
const ep_split = @import("ep_split.zig");
const rdma = @import("rdma_moe.zig");
pub const TapCapture = @import("dflash2_taps.zig").TapCapture;

pub const LogitsMode = enum {
    none,
    last_row,
    all_rows,
};

pub const PassMode = enum {
    decode,
    prefill,
};

pub const VisSpan = struct {
    pos: u32,
    count: u32,
    src_row: u32,
};

pub const VisOverride = struct {
    rows_buf: mtl.Buffer,
    spans: []const VisSpan,
    chunk_pos: u32,
};

fn ceilDiv(a: u32, b: u32) usize {
    return @intCast((@as(u64, a) + b - 1) / b);
}

fn encodeIndexFull(
    model: *const wt.Model,
    k: *const kn.Kernels,
    state: *const st.State,
    sc: *const rd.Scratch,
    enc: mtl.ComputeEncoder,
    ix: wt.IndexerW,
    phys: u32,
    topk_bank: rd.TopkBank,
    rows: u32,
    max_seq_pos: u32,
    allow_nax: bool,
) !void {
    const c = &model.c;
    const idx_kv_idx = c.fullIndexerBank(phys) orelse return error.MissingFullIndexer;
    const idx_kv = state.index_kv[idx_kv_idx];
    const total_keys = max_seq_pos + 1;
    const need_scores = total_keys > c.i_topk;

    // 1) wk(x_norm) -> idx_wk (always needed to populate index_kv for future tokens > i_topk);
    //    wq_b and weights_proj are dead when total_keys <= c.i_topk (index_topk selects 0..seq_pos directly).
    if (need_scores) {
        try k.encodeLinearEx(enc, sc.q_a_norm, sc.exl3_scratch, ix.wq_b, sc.idx_wqb, rows, allow_nax);
        if ((ix.wq_b.exl3 != null or ix.wq_b.fitq2 != null) and (ix.wk.exl3 != null or ix.wk.fitq2 != null)) enc.barrier();
    }
    try k.encodeLinearEx(enc, sc.x_norm, sc.exl3_scratch, ix.wk, sc.idx_wk, rows, allow_nax);
    if (need_scores) {
        try k.encodeLinearBf16F32(enc, sc.x_norm, 0, ix.weights_proj, sc.idx_wts, rows, c.hidden, c.i_heads, allow_nax);
    }
    enc.barrier();

    const kv_mode = state.limits.kv_mode;
    const score_stride: u32 = @max(sc.max_ctx, 256);
    var iargs: kn.IndexArgs = .{
        .rows = rows,
        .ih = c.i_heads,
        .id = c.i_dim,
        .rope = c.rope,
        .topk = c.i_topk,
        .max_ctx = state.limits.max_ctx,
        .score_stride = score_stride,
        .row_offset = 0,
        .eps = 1e-6,
        .key_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_dim))),
        .head_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_heads))),
    };

    // 2) index_key (LayerNorm + MRoPE + WHT -> index_kv) and index_q_prep (only when scoring)
    enc.setPipeline(if (kv_mode == .bf16) k.index_key else k.index_key_q8);
    enc.setBuffer(sc.idx_wk, 0, 0);
    enc.setBuffer(ix.k_norm_w.buf, ix.k_norm_w.off, 1);
    enc.setBuffer(ix.k_norm_b.buf, ix.k_norm_b.off, 2);
    enc.setBuffer(model.inv_freq_buf, 0, 3);
    enc.setBuffer(model.axis_map_buf, 0, 4);
    enc.setBuffer(sc.row_meta, 0, 5);
    enc.setBuffer(idx_kv, 0, 6);
    enc.setValue(iargs, 7);
    enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

    if (need_scores) {
        enc.setPipeline(k.index_q_prep);
        enc.setBuffer(sc.idx_wqb, 0, 0);
        enc.setBuffer(model.inv_freq_buf, 0, 1);
        enc.setBuffer(model.axis_map_buf, 0, 2);
        enc.setBuffer(sc.row_meta, 0, 3);
        enc.setBuffer(sc.idx_q, 0, 4);
        enc.setValue(iargs, 5);
        enc.dispatchGroups(.{ .width = c.i_heads, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    }
    enc.barrier();

    // 3) Chunked score + Top-K selection (bounded by sc.score_rows so 1M ctx fits small score scratch).
    if (!need_scores) {
        enc.setPipeline(k.index_topk);
        enc.setBuffer(sc.idx_scores, 0, 0);
        enc.setBuffer(sc.row_meta, 0, 1);
        enc.setBuffer(topk_bank.indices, 0, 2);
        enc.setBuffer(topk_bank.nkeys, 0, 3);
        enc.setValue(iargs, 4);
        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        return;
    }

    const use_off = (kv_mode != .bf16) or (rows > sc.score_rows);
    const nax_idx_pipe: ?mtl.Pipeline = if (k.use_nax and allow_nax and kv_mode == .bf16 and rows >= 16 and c.i_dim == 128)
        (if (c.i_heads == 32) k.nax_index_scores_h32_bf else if (c.i_heads == 64) k.nax_index_scores_h64_bf else null)
    else
        null;
    const use_nax_idx = nax_idx_pipe != null;
    var r_off: u32 = 0;
    while (r_off < rows) {
        const chunk = @min(sc.score_rows, rows - r_off);
        iargs.rows = chunk;
        iargs.row_offset = r_off;
        if (nax_idx_pipe) |p_nax| {
            enc.setPipeline(p_nax);
            enc.setBuffer(sc.idx_q, 0, 0);
            enc.setBuffer(sc.idx_wts, 0, 1);
            enc.setBuffer(idx_kv, 0, 2);
            enc.setBuffer(sc.row_meta, 0, 3);
            enc.setBuffer(sc.idx_scores, 0, 4);
            enc.setValue(iargs, 5);
            enc.dispatchGroups(.{ .width = ceilDiv(total_keys, 1024), .height = ceilDiv(chunk, 4), .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        } else {
            enc.setPipeline(if (kv_mode != .bf16) k.index_scores_q8 else if (use_off) k.index_scores_bf16_off else k.index_scores);
            enc.setBuffer(sc.idx_q, 0, 0);
            enc.setBuffer(sc.idx_wts, 0, 1);
            enc.setBuffer(idx_kv, 0, 2);
            enc.setBuffer(sc.row_meta, 0, 3);
            enc.setBuffer(sc.idx_scores, 0, 4);
            enc.setValue(iargs, 5);
            enc.dispatchGroups(.{ .width = ceilDiv(total_keys, 8), .height = chunk, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }
        enc.barrier();

        enc.setPipeline(if (use_off or use_nax_idx) k.index_topk_off else k.index_topk);
        enc.setBuffer(sc.idx_scores, 0, 0);
        enc.setBuffer(sc.row_meta, 0, 1);
        enc.setBuffer(topk_bank.indices, 0, 2);
        enc.setBuffer(topk_bank.nkeys, 0, 3);
        enc.setValue(iargs, 4);
        enc.dispatchGroups(.{ .width = chunk, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        r_off += chunk;
    }
}

fn encodeQAbsorb(
    model: *const wt.Model,
    k: *const kn.Kernels,
    sc: *const rd.Scratch,
    enc: mtl.ComputeEncoder,
    lw: wt.LayerW,
    margs: kn.MlaArgs,
    rows: u32,
    allow_nax: bool,
) void {
    const c = &model.c;
    if (lw.kv_b.s) |sref| {
        const use_nax_q = k.use_nax and allow_nax and rows > 8 and (c.nope % 32) == 0 and (c.kv_lora % 32) == 0 and k.nax_mla_q_abs_mx != null;
        const use_nax_m8 = !use_nax_q and k.use_nax and (c.nope % 32) == 0 and (c.kv_lora % 32) == 0 and k.nax_mla_q_abs_mx_m8 != null;
        enc.setPipeline(if (use_nax_q) k.nax_mla_q_abs_mx.? else if (use_nax_m8) k.nax_mla_q_abs_mx_m8.? else k.mla_q_abs_mx);
        enc.setBuffer(sc.q_b, 0, 0);
        enc.setBuffer(lw.kv_b.w.buf, lw.kv_b.w.off, 1);
        enc.setBuffer(sref.buf, sref.off, 2);
        enc.setBuffer(model.inv_freq_buf, 0, 3);
        enc.setBuffer(model.axis_map_buf, 0, 4);
        enc.setBuffer(sc.row_meta, 0, 5);
        enc.setBuffer(sc.q_lat, 0, 6);
        enc.setBuffer(sc.q_rope, 0, 7);
        enc.setValue(margs, 8);
        if (use_nax_q) {
            enc.dispatchGroups(.{ .width = ceilDiv(c.kv_lora, 64), .height = c.heads, .depth = ceilDiv(rows, 64) }, .{ .width = 128, .height = 1, .depth = 1 });
        } else if (use_nax_m8) {
            enc.dispatchGroups(.{ .width = ceilDiv(c.kv_lora, 64), .height = c.heads, .depth = ceilDiv(rows, 8) }, .{ .width = 128, .height = 1, .depth = 1 });
        } else {
            enc.dispatchGroups(.{ .width = ceilDiv(c.kv_lora, 256), .height = c.heads, .depth = ceilDiv(rows, 8) }, .{ .width = 256, .height = 1, .depth = 1 });
        }
    } else {
        const use_nax_pf = k.use_nax and allow_nax and rows > 8 and (c.nope % 32) == 0 and (c.kv_lora % 32) == 0 and k.nax_mla_q_abs_bf != null;
        const use_nax_m8 = !use_nax_pf and k.use_nax and (c.nope % 32) == 0 and (c.kv_lora % 32) == 0 and k.nax_mla_q_abs_bf_m8 != null;
        enc.setPipeline(if (use_nax_pf) k.nax_mla_q_abs_bf.? else if (use_nax_m8) k.nax_mla_q_abs_bf_m8.? else k.mla_q_abs_bf);
        enc.setBuffer(sc.q_b, 0, 0);
        enc.setBuffer(lw.kv_b.w.buf, lw.kv_b.w.off, 1);
        enc.setBuffer(model.inv_freq_buf, 0, 2);
        enc.setBuffer(model.axis_map_buf, 0, 3);
        enc.setBuffer(sc.row_meta, 0, 4);
        enc.setBuffer(sc.q_lat, 0, 5);
        enc.setBuffer(sc.q_rope, 0, 6);
        enc.setValue(margs, 7);
        if (use_nax_pf) {
            enc.dispatchGroups(.{ .width = ceilDiv(c.kv_lora, 64), .height = c.heads, .depth = ceilDiv(rows, 64) }, .{ .width = 128, .height = 1, .depth = 1 });
        } else if (use_nax_m8) {
            enc.dispatchGroups(.{ .width = ceilDiv(c.kv_lora, 64), .height = c.heads, .depth = ceilDiv(rows, 8) }, .{ .width = 128, .height = 1, .depth = 1 });
        } else {
            enc.dispatchGroups(.{ .width = ceilDiv(c.kv_lora, 64), .height = c.heads, .depth = ceilDiv(rows, 8) }, .{ .width = 128, .height = 1, .depth = 1 });
        }
    }
}

fn encodeVUp(
    model: *const wt.Model,
    k: *const kn.Kernels,
    sc: *const rd.Scratch,
    enc: mtl.ComputeEncoder,
    lw: wt.LayerW,
    margs: kn.MlaArgs,
    rows: u32,
    allow_nax: bool,
) void {
    const c = &model.c;
    if (lw.kv_b.s) |sref| {
        const use_nax_v = k.use_nax and allow_nax and rows > 8 and (c.kv_lora % 32) == 0 and (c.v_dim % 32) == 0 and k.nax_mla_v_up_mx != null;
        const use_nax_n32 = !use_nax_v and k.use_nax and (c.kv_lora % 32) == 0 and (c.v_dim % 32) == 0 and k.nax_mla_v_up_mx_m8_n32 != null;
        const use_nax_m8 = !use_nax_v and !use_nax_n32 and k.use_nax and (c.kv_lora % 32) == 0 and (c.v_dim % 32) == 0 and k.nax_mla_v_up_mx_m8 != null;
        enc.setPipeline(if (use_nax_v) k.nax_mla_v_up_mx.? else if (use_nax_n32) k.nax_mla_v_up_mx_m8_n32.? else if (use_nax_m8) k.nax_mla_v_up_mx_m8.? else k.mla_v_up_mx);
        enc.setBuffer(sc.o_lat, 0, 0);
        enc.setBuffer(lw.kv_b.w.buf, lw.kv_b.w.off, 1);
        enc.setBuffer(sref.buf, sref.off, 2);
        enc.setBuffer(sc.o_v, 0, 3);
        enc.setValue(margs, 4);
        if (use_nax_v) {
            enc.dispatchGroups(.{ .width = ceilDiv(c.v_dim, 64), .height = c.heads, .depth = ceilDiv(rows, 64) }, .{ .width = 128, .height = 1, .depth = 1 });
        } else if (use_nax_n32) {
            enc.dispatchGroups(.{ .width = ceilDiv(c.v_dim, 32), .height = c.heads, .depth = ceilDiv(rows, 8) }, .{ .width = 64, .height = 1, .depth = 1 });
        } else if (use_nax_m8) {
            enc.dispatchGroups(.{ .width = ceilDiv(c.v_dim, 64), .height = c.heads, .depth = ceilDiv(rows, 8) }, .{ .width = 128, .height = 1, .depth = 1 });
        } else {
            enc.dispatchGroups(.{ .width = ceilDiv(c.v_dim, 8), .height = c.heads, .depth = ceilDiv(rows, 8) }, .{ .width = 256, .height = 1, .depth = 1 });
        }
    } else {
        const use_nax_pf = k.use_nax and allow_nax and rows > 8 and (c.kv_lora % 32) == 0 and (c.v_dim % 32) == 0 and k.nax_mla_v_up_bf != null;
        const use_nax_m8 = !use_nax_pf and k.use_nax and (c.kv_lora % 32) == 0 and (c.v_dim % 32) == 0 and k.nax_mla_v_up_bf_m8 != null;
        enc.setPipeline(if (use_nax_pf) k.nax_mla_v_up_bf.? else if (use_nax_m8) k.nax_mla_v_up_bf_m8.? else k.mla_v_up_bf);
        enc.setBuffer(sc.o_lat, 0, 0);
        enc.setBuffer(lw.kv_b.w.buf, lw.kv_b.w.off, 1);
        enc.setBuffer(sc.o_v, 0, 2);
        enc.setValue(margs, 3);
        if (use_nax_pf) {
            enc.dispatchGroups(.{ .width = ceilDiv(c.v_dim, 64), .height = c.heads, .depth = ceilDiv(rows, 64) }, .{ .width = 128, .height = 1, .depth = 1 });
        } else if (use_nax_m8) {
            enc.dispatchGroups(.{ .width = ceilDiv(c.v_dim, 64), .height = c.heads, .depth = ceilDiv(rows, 8) }, .{ .width = 128, .height = 1, .depth = 1 });
        } else {
            enc.dispatchGroups(.{ .width = ceilDiv(c.v_dim, 8), .height = c.heads, .depth = ceilDiv(rows, 8) }, .{ .width = 256, .height = 1, .depth = 1 });
        }
    }
}

/// Overlapped full indexer (BF16) + q_b (EXL3 NAX) + mla_q_abs (BF16) with 0-ULP identical outputs.
fn encodeIndexAndQbOverlapped(
    model: *const wt.Model,
    k: *const kn.Kernels,
    state: *const st.State,
    sc: *const rd.Scratch,
    enc: mtl.ComputeEncoder,
    lw: wt.LayerW,
    ix: wt.IndexerW,
    phys: u32,
    topk_bank: rd.TopkBank,
    margs: kn.MlaArgs,
    rows: u32,
    max_seq_pos: u32,
    allow_nax: bool,
) !void {
    const c = &model.c;
    const idx_kv_idx = c.fullIndexerBank(phys) orelse return error.MissingFullIndexer;
    const idx_kv = state.index_kv[idx_kv_idx];
    const xp = &k.exl3.?;
    const np = &xp.nax.?;
    const qb_m = lw.q_b.exl3.?;
    const qb_nr = lw.q_b.nax.?;
    const sb = sc.exl3_scratch.?;
    const qb_rot: x3_gl.View = .{ .buffer = sb, .offset = 0 };
    const qb_sums: x3_gl.View = .{ .buffer = sb, .offset = try x3_gl.x3.rotatedBytes(qb_m.k, rows) };
    const qb_rs: x3_gl.x3.Rows = .{ .count = rows, .x_stride = qb_m.k, .y_stride = qb_m.n, .output = .bf16 };

    const total_keys = max_seq_pos + 1;
    const need_scores = total_keys > c.i_topk;

    // Stage 1 (parallel): indexer wk (+ wq_b/weights_proj only when scoring) + q_b rotate_in (EXL3)
    if (need_scores) {
        try k.encodeLinear(enc, sc.q_a_norm, ix.wq_b, sc.idx_wqb, rows, allow_nax);
    }
    try k.encodeLinear(enc, sc.x_norm, ix.wk, sc.idx_wk, rows, allow_nax);
    if (need_scores) {
        try k.encodeLinearBf16F32(enc, sc.x_norm, 0, ix.weights_proj, sc.idx_wts, rows, c.hidden, c.i_heads, allow_nax);
    }
    try x3_gl.x3_nax.encodeRotateIn(&xp.proj, enc, qb_m, .{ .buffer = sc.q_a_norm, .offset = 0 }, qb_rot, qb_rs);
    enc.barrier();

    const kv_mode = state.limits.kv_mode;
    const score_stride: u32 = @max(sc.max_ctx, 256);
    var iargs: kn.IndexArgs = .{
        .rows = rows,
        .ih = c.i_heads,
        .id = c.i_dim,
        .rope = c.rope,
        .topk = c.i_topk,
        .max_ctx = state.limits.max_ctx,
        .score_stride = score_stride,
        .row_offset = 0,
        .eps = 1e-6,
        .key_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_dim))),
        .head_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_heads))),
    };

    // Stage 2 (parallel): index_key (+ index_q_prep only when scoring) + q_b NAX matmul
    enc.setPipeline(if (kv_mode == .bf16) k.index_key else k.index_key_q8);
    enc.setBuffer(sc.idx_wk, 0, 0);
    enc.setBuffer(ix.k_norm_w.buf, ix.k_norm_w.off, 1);
    enc.setBuffer(ix.k_norm_b.buf, ix.k_norm_b.off, 2);
    enc.setBuffer(model.inv_freq_buf, 0, 3);
    enc.setBuffer(model.axis_map_buf, 0, 4);
    enc.setBuffer(sc.row_meta, 0, 5);
    enc.setBuffer(idx_kv, 0, 6);
    enc.setValue(iargs, 7);
    enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

    if (need_scores) {
        enc.setPipeline(k.index_q_prep);
        enc.setBuffer(sc.idx_wqb, 0, 0);
        enc.setBuffer(model.inv_freq_buf, 0, 1);
        enc.setBuffer(model.axis_map_buf, 0, 2);
        enc.setBuffer(sc.row_meta, 0, 3);
        enc.setBuffer(sc.idx_q, 0, 4);
        enc.setValue(iargs, 5);
        enc.dispatchGroups(.{ .width = c.i_heads, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    }

    try np.encodeMatmul(enc, qb_m, qb_nr.kind, qb_nr.buf, qb_nr.off, qb_rot, qb_sums, rows);
    enc.barrier();

    if (!need_scores) {
        // Stage 3 (parallel): index_topk + q_b rotate_out
        enc.setPipeline(k.index_topk);
        enc.setBuffer(sc.idx_scores, 0, 0);
        enc.setBuffer(sc.row_meta, 0, 1);
        enc.setBuffer(topk_bank.indices, 0, 2);
        enc.setBuffer(topk_bank.nkeys, 0, 3);
        enc.setValue(iargs, 4);
        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        try x3_gl.x3_nax.encodeRotateOut(&xp.proj, enc, qb_m, qb_sums, .{ .buffer = sc.q_b, .offset = 0 }, qb_rs);
        enc.barrier();

        // Stage 4: MLA Q absorb + MRoPE
        encodeQAbsorb(model, k, sc, enc, lw, margs, rows, allow_nax);
        enc.barrier();
        return;
    }

    const use_off = (kv_mode != .bf16) or (rows > sc.score_rows);
    const nax_idx_pipe: ?mtl.Pipeline = if (k.use_nax and allow_nax and kv_mode == .bf16 and rows >= 16 and c.i_dim == 128)
        (if (c.i_heads == 32) k.nax_index_scores_h32_bf else if (c.i_heads == 64) k.nax_index_scores_h64_bf else null)
    else
        null;
    const use_nax_idx = nax_idx_pipe != null;
    var r_off: u32 = 0;
    while (r_off < rows) {
        const chunk = @min(sc.score_rows, rows - r_off);
        iargs.rows = chunk;
        iargs.row_offset = r_off;
        if (nax_idx_pipe) |p_nax| {
            enc.setPipeline(p_nax);
            enc.setBuffer(sc.idx_q, 0, 0);
            enc.setBuffer(sc.idx_wts, 0, 1);
            enc.setBuffer(idx_kv, 0, 2);
            enc.setBuffer(sc.row_meta, 0, 3);
            enc.setBuffer(sc.idx_scores, 0, 4);
            enc.setValue(iargs, 5);
            enc.dispatchGroups(.{ .width = ceilDiv(total_keys, 1024), .height = ceilDiv(chunk, 4), .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        } else {
            enc.setPipeline(if (kv_mode != .bf16) k.index_scores_q8 else if (use_off) k.index_scores_bf16_off else k.index_scores);
            enc.setBuffer(sc.idx_q, 0, 0);
            enc.setBuffer(sc.idx_wts, 0, 1);
            enc.setBuffer(idx_kv, 0, 2);
            enc.setBuffer(sc.row_meta, 0, 3);
            enc.setBuffer(sc.idx_scores, 0, 4);
            enc.setValue(iargs, 5);
            enc.dispatchGroups(.{ .width = ceilDiv(total_keys, 8), .height = chunk, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }
        if (r_off == 0) {
            try x3_gl.x3_nax.encodeRotateOut(&xp.proj, enc, qb_m, qb_sums, .{ .buffer = sc.q_b, .offset = 0 }, qb_rs);
        }
        enc.barrier();

        enc.setPipeline(if (use_off or use_nax_idx) k.index_topk_off else k.index_topk);
        enc.setBuffer(sc.idx_scores, 0, 0);
        enc.setBuffer(sc.row_meta, 0, 1);
        enc.setBuffer(topk_bank.indices, 0, 2);
        enc.setBuffer(topk_bank.nkeys, 0, 3);
        enc.setValue(iargs, 4);
        enc.dispatchGroups(.{ .width = chunk, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        if (r_off == 0) {
            encodeQAbsorb(model, k, sc, enc, lw, margs, rows, allow_nax);
        }
        enc.barrier();
        r_off += chunk;
    }
}

const TapOp = struct {
    tc: TapCapture,
    ti: u32,
};

const NextLayerFuse = struct {
    next_lw: wt.LayerW,
    eps: f32,
};

fn canFusedExl3QaQb(c: *const cfg.Config, lw: wt.LayerW, is_later: bool, k: *const kn.Kernels, sc: *const rd.Scratch, rows: u32, allow_nax: bool) bool {
    if (lw.q_a.exl3 == null or lw.q_a.nax == null or lw.q_b.exl3 == null or lw.q_b.nax == null or lw.kv_a.exl3 != null) return false;
    if (k.exl3 == null or k.exl3.?.nax == null or k.exl3.?.nax_moe == null or sc.exl3_scratch == null) return false;
    if (rows > (if (allow_nax) @as(u32, 64) else @as(u32, 16))) return false;
    if (c.q_lora > 4096 or (c.q_lora % 128) != 0) return false;
    if (!is_later) if (lw.indexer) |ix| if (ix.wq_b.exl3 != null or ix.wk.exl3 != null) return false;
    return true;
}

fn canFusedFitq2QaQb(c: *const cfg.Config, lw: wt.LayerW, is_later: bool, k: *const kn.Kernels, sc: *const rd.Scratch, rows: u32, allow_nax: bool) bool {
    const qa = lw.q_a.fitq2 orelse return false;
    const qb = lw.q_b.fitq2 orelse return false;
    if (lw.kv_a.fitq2 != null or qa.rot_out != 128 or qb.rot_in != 128) return false;
    if (k.fitq2 == null or sc.exl3_scratch == null) return false;
    if (rows > (if (allow_nax) @as(u32, 64) else @as(u32, 16))) return false;
    if (c.q_lora > 4096 or (c.q_lora % 128) != 0) return false;
    if (!is_later) if (lw.indexer) |ix| if (ix.wq_b.fitq2 != null or ix.wk.fitq2 != null) return false;
    return true;
}

/// Fused EXL3 NAX Q_a + KV_a + kv_store + fused(q_a_rot_out + q_a_norm + q_b_rot_in) + Q_b + Q_absorb
/// (+ fully overlapped BF16 full indexer when `ix_opt != null`). 0-ULP row-invariant across rows=1..64.
fn encodeFusedExl3QaQb(
    model: *const wt.Model,
    k: *const kn.Kernels,
    state: *const st.State,
    sc: *const rd.Scratch,
    enc: mtl.ComputeEncoder,
    lw: wt.LayerW,
    ix_opt: ?wt.IndexerW,
    phys: u32,
    topk_bank: rd.TopkBank,
    store_cache: mtl.Buffer,
    store_pipe: mtl.Pipeline,
    margs: kn.MlaArgs,
    rows: u32,
    max_seq_pos: u32,
    allow_nax: bool,
    qa_rot_pre: ?mtl.Buffer,
    tap_op: ?TapOp,
) !bool {
    const c = &model.c;
    if (lw.q_a.exl3 == null or lw.q_a.nax == null or lw.q_b.exl3 == null or lw.q_b.nax == null or lw.kv_a.exl3 != null) return false;
    if (k.exl3 == null or k.exl3.?.nax == null or k.exl3.?.nax_moe == null or sc.exl3_scratch == null) return false;
    if (rows > (if (allow_nax) @as(u32, 64) else @as(u32, 16))) return false;
    if (c.q_lora > 4096 or (c.q_lora % 128) != 0) return false;
    if (ix_opt) |ix| if (ix.wq_b.exl3 != null or ix.wk.exl3 != null) return false;

    const xp = &k.exl3.?;
    const np = &xp.nax.?;
    const nm = &xp.nax_moe.?;
    const qa_m = lw.q_a.exl3.?;
    const qa_nr = lw.q_a.nax.?;
    const qb_m = lw.q_b.exl3.?;
    const qb_nr = lw.q_b.nax.?;
    const sb = sc.exl3_scratch.?;

    const qa_ks: u32 = if (!allow_nax and rows <= 16 and x3_gl.denseSkPipe(nm, qa_m) != null)
        (if (qa_m.n <= 2048 and qa_m.k >= 6144) @as(u32, 5) else if (qa_m.n <= 6144) @as(u32, 2) else @as(u32, 1))
    else
        1;
    const total_keys = max_seq_pos + 1;
    const need_scores = total_keys > c.i_topk;
    const ix_score_opt: ?wt.IndexerW = if (need_scores) ix_opt else null;
    const rot_qa_b = x3_gl.align256(try x3_gl.x3.rotatedBytes(qa_m.k, rows));
    const sum_qa_b = x3_gl.align256(qa_ks * (try x3_gl.x3_nax.sumsBytes(qa_m.n, rows)));
    const rot_qb_b = x3_gl.align256(try x3_gl.x3.rotatedBytes(qb_m.k, rows));
    const sum_qb_b = x3_gl.align256(try x3_gl.x3_nax.sumsBytes(qb_m.n, rows));
    const qa_sum_off = @max(rot_qa_b, rot_qb_b);
    if (@max(qa_sum_off + sum_qa_b, rot_qb_b + sum_qb_b) > sb.length()) return false;

    const qa_rot: x3_gl.View = if (qa_rot_pre) |buf| .{ .buffer = buf, .offset = 0 } else .{ .buffer = sb, .offset = 0 };
    const qa_sums: x3_gl.View = .{ .buffer = sb, .offset = qa_sum_off };
    const qb_rot: x3_gl.View = .{ .buffer = sb, .offset = 0 };
    const qb_sums: x3_gl.View = .{ .buffer = sb, .offset = rot_qb_b };
    const qa_rs: x3_gl.x3.Rows = .{ .count = rows, .x_stride = qa_m.k, .y_stride = qa_m.n, .output = .bf16 };
    const qb_rs: x3_gl.x3.Rows = .{ .count = rows, .x_stride = qb_m.k, .y_stride = qb_m.n, .output = .bf16 };

    const kv_mode = state.limits.kv_mode;
    const score_stride: u32 = @max(sc.max_ctx, 256);
    var iargs: kn.IndexArgs = .{
        .rows = rows,
        .ih = c.i_heads,
        .id = c.i_dim,
        .rope = c.rope,
        .topk = c.i_topk,
        .max_ctx = state.limits.max_ctx,
        .score_stride = score_stride,
        .row_offset = 0,
        .eps = 1e-6,
        .key_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_dim))),
        .head_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_heads))),
    };

    // Wave 1 (parallel): kv_a (4-SG sk4 MXFP8/BF16!) + (q_a NAX directly if pre-rotated, else q_a rot_in) + indexer wk/weights_proj (+ tap)
    const kv_w = c.kv_lora + c.rope;
    const kv_sk_off: usize = 0;
    const wk_sk_off: usize = x3_gl.align256(@as(usize, 32) * 16 * kv_w * 4);
    const wts_sk_off: usize = wk_sk_off + x3_gl.align256(@as(usize, 32) * 16 * c.i_dim * 4);
    const use_kv_sk4 = (!allow_nax and rows <= 16 and kv_mode == .bf16 and kv_w <= 640 and lw.kv_a.exl3 == null) and
        (if (lw.kv_a.s != null)
            try k.encodeLinearMxfp8Sk4M8(enc, sc.x_norm, lw.kv_a, sc.sk_partial, kv_sk_off, rows, 4)
        else
            try k.encodeLinearBf16Sk4M8(enc, sc.x_norm, lw.kv_a.w, lw.kv_a.in_dim, lw.kv_a.out_dim, sc.sk_partial, kv_sk_off, rows, 4));
    const kv_splits = if (!use_kv_sk4 and !allow_nax and rows <= 16 and kv_mode == .bf16 and kv_w <= 640 and lw.kv_a.s == null and lw.kv_a.exl3 == null)
        kn.Kernels.pickBf16SkSplits(lw.kv_a.in_dim, lw.kv_a.out_dim)
    else
        0;
    const use_kv_sk = !use_kv_sk4 and (kv_splits > 1) and
        try k.encodeLinearBf16SkM8(enc, sc.x_norm, lw.kv_a.w, lw.kv_a.in_dim, lw.kv_a.out_dim, sc.sk_partial, kv_sk_off, rows, kv_splits);
    if (!use_kv_sk4 and !use_kv_sk) {
        try k.encodeLinear(enc, sc.x_norm, lw.kv_a, sc.kv_a, rows, allow_nax);
    }
    if (qa_rot_pre != null) {
        if (qa_ks > 1) {
            _ = x3_gl.encodeDenseSk(nm, enc, qa_m, qa_nr, qa_rot, qa_sums, rows, qa_ks);
        } else {
            try np.encodeMatmul(enc, qa_m, qa_nr.kind, qa_nr.buf, qa_nr.off, qa_rot, qa_sums, rows);
        }
    } else if ((qa_m.k % 128) == 0) {
        x3_gl.encodeRotInBf16(nm, enc, qa_m, .{ .buffer = sc.x_norm, .offset = 0 }, qa_rot, rows);
    } else {
        try x3_gl.x3_nax.encodeRotateIn(&xp.proj, enc, qa_m, .{ .buffer = sc.x_norm, .offset = 0 }, qa_rot, qa_rs);
    }
    if (tap_op) |tp| {
        try tp.tc.encode(enc, sc.residual, rows, c.hidden, tp.ti);
    }
    var use_wk_sk4 = false;
    var use_wk_sk = false;
    var wk_splits: u32 = 0;
    var use_wts_sk4 = false;
    var use_wts_sk = false;
    var wts_splits: u32 = 0;
    if (ix_opt) |ix| {
        if (!allow_nax and rows <= 16 and ix.wk.exl3 == null) {
            use_wk_sk4 = if (ix.wk.s != null)
                try k.encodeLinearMxfp8Sk4M8(enc, sc.x_norm, ix.wk, sc.sk_partial, wk_sk_off, rows, 4)
            else
                try k.encodeLinearBf16Sk4M8(enc, sc.x_norm, ix.wk.w, ix.wk.in_dim, ix.wk.out_dim, sc.sk_partial, wk_sk_off, rows, 4);
            if (!use_wk_sk4 and ix.wk.s == null) {
                wk_splits = kn.Kernels.pickBf16SkSplits(ix.wk.in_dim, ix.wk.out_dim);
                use_wk_sk = (wk_splits > 1) and
                    try k.encodeLinearBf16SkM8(enc, sc.x_norm, ix.wk.w, ix.wk.in_dim, ix.wk.out_dim, sc.sk_partial, wk_sk_off, rows, wk_splits);
            }
        }
        if (!use_wk_sk4 and !use_wk_sk) {
            try k.encodeLinear(enc, sc.x_norm, ix.wk, sc.idx_wk, rows, allow_nax);
        }
        if (need_scores) {
            if (!allow_nax and rows <= 16) {
                use_wts_sk4 = try k.encodeLinearBf16Sk4M8(enc, sc.x_norm, ix.weights_proj, c.hidden, c.i_heads, sc.sk_partial, wts_sk_off, rows, 4);
                if (!use_wts_sk4) {
                    wts_splits = kn.Kernels.pickBf16SkSplits(c.hidden, c.i_heads);
                    use_wts_sk = (wts_splits > 1) and
                        try k.encodeLinearBf16SkM8(enc, sc.x_norm, ix.weights_proj, c.hidden, c.i_heads, sc.sk_partial, wts_sk_off, rows, wts_splits);
                }
            }
            if (!use_wts_sk4 and !use_wts_sk) {
                try k.encodeLinearBf16F32(enc, sc.x_norm, 0, ix.weights_proj, sc.idx_wts, rows, c.hidden, c.i_heads, allow_nax);
            }
        }
    }
    enc.barrier();

    // Wave 2 (parallel): mla_kv_store(_sk4/_sk) + (qa_norm_rot if qa ran in Wave 1, else q_a NAX) + indexer reduce/key
    if (use_kv_sk4) {
        enc.setPipeline(k.mla_kv_store_sk4);
        enc.setBuffer(sc.sk_partial, kv_sk_off, 0);
        enc.setBuffer(lw.kv_a_norm.buf, lw.kv_a_norm.off, 1);
        enc.setBuffer(model.inv_freq_buf, 0, 2);
        enc.setBuffer(model.axis_map_buf, 0, 3);
        enc.setBuffer(sc.row_meta, 0, 4);
        enc.setBuffer(store_cache, 0, 5);
        enc.setValue(margs, 6);
    } else if (use_kv_sk) {
        enc.setPipeline(k.mla_kv_store_sk);
        enc.setBuffer(sc.sk_partial, kv_sk_off, 0);
        enc.setBuffer(lw.kv_a_norm.buf, lw.kv_a_norm.off, 1);
        enc.setBuffer(model.inv_freq_buf, 0, 2);
        enc.setBuffer(model.axis_map_buf, 0, 3);
        enc.setBuffer(sc.row_meta, 0, 4);
        enc.setBuffer(store_cache, 0, 5);
        enc.setValue(margs, 6);
        enc.setValue(kv_splits, 7);
    } else {
        enc.setPipeline(store_pipe);
        enc.setBuffer(sc.kv_a, 0, 0);
        enc.setBuffer(lw.kv_a_norm.buf, lw.kv_a_norm.off, 1);
        enc.setBuffer(model.inv_freq_buf, 0, 2);
        enc.setBuffer(model.axis_map_buf, 0, 3);
        enc.setBuffer(sc.row_meta, 0, 4);
        enc.setBuffer(store_cache, 0, 5);
        enc.setValue(margs, 6);
    }
    enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    if (qa_rot_pre != null) {
        x3_gl.encodeRotOutRmsRotInSk(nm, enc, qa_m, qb_m, lw.q_a_norm.buf, lw.q_a_norm.off, qa_sums, sc.q_a_norm, qb_rot, rows, c.eps, ix_score_opt != null, qa_ks);
    } else {
        if (qa_ks > 1) {
            _ = x3_gl.encodeDenseSk(nm, enc, qa_m, qa_nr, qa_rot, qa_sums, rows, qa_ks);
        } else {
            try np.encodeMatmul(enc, qa_m, qa_nr.kind, qa_nr.buf, qa_nr.off, qa_rot, qa_sums, rows);
        }
    }
    var idx_kv_opt: ?mtl.Buffer = null;
    const wk_needs_red = use_wk_sk4 or use_wk_sk;
    if (ix_opt) |ix| {
        const idx_kv_idx = c.fullIndexerBank(phys) orelse return error.MissingFullIndexer;
        const idx_kv = state.index_kv[idx_kv_idx];
        idx_kv_opt = idx_kv;
        if (use_wk_sk4) {
            k.encodeSk4Reduce(enc, sc.sk_partial, wk_sk_off, sc.idx_wk, rows, ix.wk.out_dim, false);
        } else if (use_wk_sk) {
            k.encodeSkReduce(enc, sc.sk_partial, wk_sk_off, sc.idx_wk, rows, ix.wk.out_dim, wk_splits, false);
        } else {
            enc.setPipeline(if (kv_mode == .bf16) k.index_key else k.index_key_q8);
            enc.setBuffer(sc.idx_wk, 0, 0);
            enc.setBuffer(ix.k_norm_w.buf, ix.k_norm_w.off, 1);
            enc.setBuffer(ix.k_norm_b.buf, ix.k_norm_b.off, 2);
            enc.setBuffer(model.inv_freq_buf, 0, 3);
            enc.setBuffer(model.axis_map_buf, 0, 4);
            enc.setBuffer(sc.row_meta, 0, 5);
            enc.setBuffer(idx_kv, 0, 6);
            enc.setValue(iargs, 7);
            enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        }
        if (use_wts_sk4) {
            k.encodeSk4Reduce(enc, sc.sk_partial, wts_sk_off, sc.idx_wts, rows, c.i_heads, true);
        } else if (use_wts_sk) {
            k.encodeSkReduce(enc, sc.sk_partial, wts_sk_off, sc.idx_wts, rows, c.i_heads, wts_splits, true);
        }
    }
    enc.barrier();

    if (qa_rot_pre == null) {
        // Wave 3 (parallel): fused q_a rot_out + q_a_layernorm + q_b rot_in (+ index_key when wk used Split-K)
        x3_gl.encodeRotOutRmsRotInSk(nm, enc, qa_m, qb_m, lw.q_a_norm.buf, lw.q_a_norm.off, qa_sums, sc.q_a_norm, qb_rot, rows, c.eps, ix_score_opt != null, qa_ks);
        if (wk_needs_red) if (ix_opt) |ix| {
            const idx_kv = idx_kv_opt.?;
            enc.setPipeline(if (kv_mode == .bf16) k.index_key else k.index_key_q8);
            enc.setBuffer(sc.idx_wk, 0, 0);
            enc.setBuffer(ix.k_norm_w.buf, ix.k_norm_w.off, 1);
            enc.setBuffer(ix.k_norm_b.buf, ix.k_norm_b.off, 2);
            enc.setBuffer(model.inv_freq_buf, 0, 3);
            enc.setBuffer(model.axis_map_buf, 0, 4);
            enc.setBuffer(sc.row_meta, 0, 5);
            enc.setBuffer(idx_kv, 0, 6);
            enc.setValue(iargs, 7);
            enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        };
        enc.barrier();
    }

    // Wave 4 (Wave 3 if qa_rot_pre): q_b NAX matmul (ping-ponged dense_sk4 on decode!) + indexer wq_b (only when scoring) + index_key
    const did_qb_sk = (!allow_nax and rows <= 16) and x3_gl.encodeDenseSk(nm, enc, qb_m, qb_nr, qb_rot, qb_sums, rows, 1);
    if (!did_qb_sk) {
        try np.encodeMatmul(enc, qb_m, qb_nr.kind, qb_nr.buf, qb_nr.off, qb_rot, qb_sums, rows);
    }
    if (ix_score_opt) |ix| {
        const did_wqb_nax = (!allow_nax and rows <= 16) and
            (if (ix.wq_b.s != null)
                try k.encodeLinearMxfp8NaxM8(enc, sc.q_a_norm, ix.wq_b, sc.idx_wqb, rows)
            else
                try k.encodeLinearBf16NaxM8(enc, sc.q_a_norm, ix.wq_b, sc.idx_wqb, rows));
        if (!did_wqb_nax) {
            try k.encodeLinear(enc, sc.q_a_norm, ix.wq_b, sc.idx_wqb, rows, allow_nax);
        }
    }
    if (ix_opt) |ix| if (qa_rot_pre != null and wk_needs_red) {
        const idx_kv = idx_kv_opt.?;
        enc.setPipeline(if (kv_mode == .bf16) k.index_key else k.index_key_q8);
        enc.setBuffer(sc.idx_wk, 0, 0);
        enc.setBuffer(ix.k_norm_w.buf, ix.k_norm_w.off, 1);
        enc.setBuffer(ix.k_norm_b.buf, ix.k_norm_b.off, 2);
        enc.setBuffer(model.inv_freq_buf, 0, 3);
        enc.setBuffer(model.axis_map_buf, 0, 4);
        enc.setBuffer(sc.row_meta, 0, 5);
        enc.setBuffer(idx_kv, 0, 6);
        enc.setValue(iargs, 7);
        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    };
    enc.barrier();

    // Wave 5 (Wave 4 if qa_rot_pre): fast 1-SG q_b rotate_out (+ index_q_prep only when scoring)
    if ((qb_m.n % 128) == 0) {
        x3_gl.encodeRotOutBf16(nm, enc, qb_m, qb_sums, sc.q_b, rows);
    } else {
        try x3_gl.x3_nax.encodeRotateOut(&xp.proj, enc, qb_m, qb_sums, .{ .buffer = sc.q_b, .offset = 0 }, qb_rs);
    }
    if (ix_score_opt != null) {
        enc.setPipeline(k.index_q_prep);
        enc.setBuffer(sc.idx_wqb, 0, 0);
        enc.setBuffer(model.inv_freq_buf, 0, 1);
        enc.setBuffer(model.axis_map_buf, 0, 2);
        enc.setBuffer(sc.row_meta, 0, 3);
        enc.setBuffer(sc.idx_q, 0, 4);
        enc.setValue(iargs, 5);
        enc.dispatchGroups(.{ .width = c.i_heads, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    }
    enc.barrier();

    // Wave 6+: Q absorb (+ overlapped index_scores / index_topk when full indexer present)
    if (ix_opt == null) {
        encodeQAbsorb(model, k, sc, enc, lw, margs, rows, allow_nax);
        enc.barrier();
        return true;
    }

    const idx_kv = idx_kv_opt.?;
    if (!need_scores) {
        enc.setPipeline(k.index_topk);
        enc.setBuffer(sc.idx_scores, 0, 0);
        enc.setBuffer(sc.row_meta, 0, 1);
        enc.setBuffer(topk_bank.indices, 0, 2);
        enc.setBuffer(topk_bank.nkeys, 0, 3);
        enc.setValue(iargs, 4);
        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        encodeQAbsorb(model, k, sc, enc, lw, margs, rows, allow_nax);
        enc.barrier();
        return true;
    }

    const use_off = (kv_mode != .bf16) or (rows > sc.score_rows);
    const nax_idx_pipe: ?mtl.Pipeline = if (k.use_nax and allow_nax and kv_mode == .bf16 and rows >= 16 and c.i_dim == 128)
        (if (c.i_heads == 32) k.nax_index_scores_h32_bf else if (c.i_heads == 64) k.nax_index_scores_h64_bf else null)
    else
        null;
    const use_nax_idx = nax_idx_pipe != null;
    var r_off: u32 = 0;
    while (r_off < rows) {
        const chunk = @min(sc.score_rows, rows - r_off);
        iargs.rows = chunk;
        iargs.row_offset = r_off;
        if (nax_idx_pipe) |p_nax| {
            enc.setPipeline(p_nax);
            enc.setBuffer(sc.idx_q, 0, 0);
            enc.setBuffer(sc.idx_wts, 0, 1);
            enc.setBuffer(idx_kv, 0, 2);
            enc.setBuffer(sc.row_meta, 0, 3);
            enc.setBuffer(sc.idx_scores, 0, 4);
            enc.setValue(iargs, 5);
            enc.dispatchGroups(.{ .width = ceilDiv(total_keys, 1024), .height = ceilDiv(chunk, 4), .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        } else {
            enc.setPipeline(if (kv_mode != .bf16) k.index_scores_q8 else if (use_off) k.index_scores_bf16_off else k.index_scores);
            enc.setBuffer(sc.idx_q, 0, 0);
            enc.setBuffer(sc.idx_wts, 0, 1);
            enc.setBuffer(idx_kv, 0, 2);
            enc.setBuffer(sc.row_meta, 0, 3);
            enc.setBuffer(sc.idx_scores, 0, 4);
            enc.setValue(iargs, 5);
            enc.dispatchGroups(.{ .width = ceilDiv(total_keys, 8), .height = chunk, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }
        if (r_off == 0) {
            encodeQAbsorb(model, k, sc, enc, lw, margs, rows, allow_nax);
        }
        enc.barrier();

        enc.setPipeline(if (use_off or use_nax_idx) k.index_topk_off else k.index_topk);
        enc.setBuffer(sc.idx_scores, 0, 0);
        enc.setBuffer(sc.row_meta, 0, 1);
        enc.setBuffer(topk_bank.indices, 0, 2);
        enc.setBuffer(topk_bank.nkeys, 0, 3);
        enc.setValue(iargs, 4);
        enc.dispatchGroups(.{ .width = chunk, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        r_off += chunk;
    }
    return true;
}

/// Fused FITQ 2.0 NAX Q_a + KV_a + kv_store + fused(q_a_rot_out + q_a_norm + q_b_rot_in) + Q_b + Q_absorb
/// (+ fully overlapped BF16 full indexer when `ix_opt != null`). 0-ULP row-invariant across rows=1..16.
fn encodeFusedFitq2QaQb(
    model: *const wt.Model,
    k: *const kn.Kernels,
    state: *const st.State,
    sc: *const rd.Scratch,
    enc: mtl.ComputeEncoder,
    lw: wt.LayerW,
    ix_opt: ?wt.IndexerW,
    phys: u32,
    topk_bank: rd.TopkBank,
    store_cache: mtl.Buffer,
    store_pipe: mtl.Pipeline,
    margs: kn.MlaArgs,
    rows: u32,
    max_seq_pos: u32,
    allow_nax: bool,
    qa_rot_pre: ?mtl.Buffer,
    tap_op: ?TapOp,
) !bool {
    const c = &model.c;
    const qa = lw.q_a.fitq2 orelse return false;
    const qb = lw.q_b.fitq2 orelse return false;
    if (lw.kv_a.fitq2 != null or qa.rot_out != 128 or qb.rot_in != 128) return false;
    if (k.fitq2 == null or sc.exl3_scratch == null) return false;
    if (rows > (if (allow_nax) @as(u32, 64) else @as(u32, 16))) return false;
    if (c.q_lora > 4096 or (c.q_lora % 128) != 0) return false;
    if (ix_opt) |ix| if (ix.wq_b.fitq2 != null or ix.wk.fitq2 != null) return false;

    const fp = &k.fitq2.?;
    const sb = sc.exl3_scratch.?;
    const qa_ks = fq2_gl.denseKSplits(qa, rows, allow_nax);
    const qb_ks = fq2_gl.denseKSplits(qb, rows, allow_nax);
    const total_keys = max_seq_pos + 1;
    const need_scores = total_keys > c.i_topk;
    const ix_score_opt: ?wt.IndexerW = if (need_scores) ix_opt else null;
    const rot_qa_b = fq2_gl.align256(@as(usize, rows) * qa.k * 2);
    const sum_qa_b = fq2_gl.align256(@as(usize, qa_ks) * rows * qa.n * 4);
    const rot_qb_b = fq2_gl.align256(@as(usize, rows) * qb.k * 2);
    const sum_qb_b = fq2_gl.align256(@as(usize, qb_ks) * rows * qb.n * 4);
    const qa_sum_off = @max(rot_qa_b, rot_qb_b);
    if (@max(qa_sum_off + sum_qa_b, rot_qb_b + sum_qb_b) > sb.length()) return false;

    const kv_mode = state.limits.kv_mode;
    const score_stride: u32 = @max(sc.max_ctx, 256);
    var iargs: kn.IndexArgs = .{
        .rows = rows,
        .ih = c.i_heads,
        .id = c.i_dim,
        .rope = c.rope,
        .topk = c.i_topk,
        .max_ctx = state.limits.max_ctx,
        .score_stride = score_stride,
        .row_offset = 0,
        .eps = 1e-6,
        .key_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_dim))),
        .head_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_heads))),
    };

    // Wave 1 (parallel): kv_a (4-SG sk4 MXFP8/BF16!) + (q_a NAX directly if pre-rotated, else q_a rot_in) + indexer wk/weights_proj (+ tap)
    const kv_w = c.kv_lora + c.rope;
    const kv_sk_off: usize = 0;
    const wk_sk_off: usize = fq2_gl.align256(@as(usize, 32) * 16 * kv_w * 4);
    const wts_sk_off: usize = wk_sk_off + fq2_gl.align256(@as(usize, 32) * 16 * c.i_dim * 4);
    const use_kv_sk4 = (!allow_nax and rows <= 16 and kv_mode == .bf16 and kv_w <= 640 and lw.kv_a.fitq2 == null) and
        (if (lw.kv_a.s != null)
            try k.encodeLinearMxfp8Sk4M8(enc, sc.x_norm, lw.kv_a, sc.sk_partial, kv_sk_off, rows, 4)
        else
            try k.encodeLinearBf16Sk4M8(enc, sc.x_norm, lw.kv_a.w, lw.kv_a.in_dim, lw.kv_a.out_dim, sc.sk_partial, kv_sk_off, rows, 4));
    const kv_splits = if (!use_kv_sk4 and !allow_nax and rows <= 16 and kv_mode == .bf16 and kv_w <= 640 and lw.kv_a.s == null and lw.kv_a.fitq2 == null)
        kn.Kernels.pickBf16SkSplits(lw.kv_a.in_dim, lw.kv_a.out_dim)
    else
        0;
    const use_kv_sk = !use_kv_sk4 and (kv_splits > 1) and
        try k.encodeLinearBf16SkM8(enc, sc.x_norm, lw.kv_a.w, lw.kv_a.in_dim, lw.kv_a.out_dim, sc.sk_partial, kv_sk_off, rows, kv_splits);
    if (!use_kv_sk4 and !use_kv_sk) {
        try k.encodeLinear(enc, sc.x_norm, lw.kv_a, sc.kv_a, rows, allow_nax);
    }
    if (qa_rot_pre) |qbuf| {
        fq2_gl.encodeDenseMatmul(fp, enc, qa, qbuf, 0, sb, qa_sum_off, rows, qa_ks, allow_nax);
    } else {
        fq2_gl.encodeRotIn(fp, enc, sc.x_norm, 0, qa.sign_in, sb, 0, rows, qa.k, qa.rot_in);
    }
    if (tap_op) |tp| {
        try tp.tc.encode(enc, sc.residual, rows, c.hidden, tp.ti);
    }
    var use_wk_sk4 = false;
    var use_wk_sk = false;
    var wk_splits: u32 = 0;
    var use_wts_sk4 = false;
    var use_wts_sk = false;
    var wts_splits: u32 = 0;
    if (ix_opt) |ix| {
        if (!allow_nax and rows <= 16 and ix.wk.fitq2 == null) {
            use_wk_sk4 = if (ix.wk.s != null)
                try k.encodeLinearMxfp8Sk4M8(enc, sc.x_norm, ix.wk, sc.sk_partial, wk_sk_off, rows, 4)
            else
                try k.encodeLinearBf16Sk4M8(enc, sc.x_norm, ix.wk.w, ix.wk.in_dim, ix.wk.out_dim, sc.sk_partial, wk_sk_off, rows, 4);
            if (!use_wk_sk4 and ix.wk.s == null) {
                wk_splits = kn.Kernels.pickBf16SkSplits(ix.wk.in_dim, ix.wk.out_dim);
                use_wk_sk = (wk_splits > 1) and
                    try k.encodeLinearBf16SkM8(enc, sc.x_norm, ix.wk.w, ix.wk.in_dim, ix.wk.out_dim, sc.sk_partial, wk_sk_off, rows, wk_splits);
            }
        }
        if (!use_wk_sk4 and !use_wk_sk) try k.encodeLinear(enc, sc.x_norm, ix.wk, sc.idx_wk, rows, allow_nax);
        if (need_scores) {
            if (!allow_nax and rows <= 16) {
                use_wts_sk4 = try k.encodeLinearBf16Sk4M8(enc, sc.x_norm, ix.weights_proj, c.hidden, c.i_heads, sc.sk_partial, wts_sk_off, rows, 4);
                if (!use_wts_sk4) {
                    wts_splits = kn.Kernels.pickBf16SkSplits(c.hidden, c.i_heads);
                    use_wts_sk = (wts_splits > 1) and
                        try k.encodeLinearBf16SkM8(enc, sc.x_norm, ix.weights_proj, c.hidden, c.i_heads, sc.sk_partial, wts_sk_off, rows, wts_splits);
                }
            }
            if (!use_wts_sk4 and !use_wts_sk) try k.encodeLinearBf16F32(enc, sc.x_norm, 0, ix.weights_proj, sc.idx_wts, rows, c.hidden, c.i_heads, allow_nax);
        }
    }
    enc.barrier();

    // Wave 2 (parallel): mla_kv_store(_sk4/_sk) + (qa_norm_rot if pre-rotated, else q_a NAX) + indexer reduce/key
    if (use_kv_sk4) {
        enc.setPipeline(k.mla_kv_store_sk4);
        enc.setBuffer(sc.sk_partial, kv_sk_off, 0);
        enc.setBuffer(lw.kv_a_norm.buf, lw.kv_a_norm.off, 1);
        enc.setBuffer(model.inv_freq_buf, 0, 2);
        enc.setBuffer(model.axis_map_buf, 0, 3);
        enc.setBuffer(sc.row_meta, 0, 4);
        enc.setBuffer(store_cache, 0, 5);
        enc.setValue(margs, 6);
    } else if (use_kv_sk) {
        enc.setPipeline(k.mla_kv_store_sk);
        enc.setBuffer(sc.sk_partial, kv_sk_off, 0);
        enc.setBuffer(lw.kv_a_norm.buf, lw.kv_a_norm.off, 1);
        enc.setBuffer(model.inv_freq_buf, 0, 2);
        enc.setBuffer(model.axis_map_buf, 0, 3);
        enc.setBuffer(sc.row_meta, 0, 4);
        enc.setBuffer(store_cache, 0, 5);
        enc.setValue(margs, 6);
        enc.setValue(kv_splits, 7);
    } else {
        enc.setPipeline(store_pipe);
        enc.setBuffer(sc.kv_a, 0, 0);
        enc.setBuffer(lw.kv_a_norm.buf, lw.kv_a_norm.off, 1);
        enc.setBuffer(model.inv_freq_buf, 0, 2);
        enc.setBuffer(model.axis_map_buf, 0, 3);
        enc.setBuffer(sc.row_meta, 0, 4);
        enc.setBuffer(store_cache, 0, 5);
        enc.setValue(margs, 6);
    }
    enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    if (qa_rot_pre != null) {
        fq2_gl.encodeQaNormRot(fp, enc, qa, qb, sb, qa_sum_off, .{ .buf = lw.q_a_norm.buf, .off = lw.q_a_norm.off }, sc.q_a_norm, sb, 0, rows, qa_ks, c.eps, ix_score_opt != null);
    } else {
        fq2_gl.encodeDenseMatmul(fp, enc, qa, sb, 0, sb, qa_sum_off, rows, qa_ks, allow_nax);
    }
    var idx_kv_opt: ?mtl.Buffer = null;
    const wk_needs_red = use_wk_sk4 or use_wk_sk;
    if (ix_opt) |ix| {
        const idx_kv_idx = c.fullIndexerBank(phys) orelse return error.MissingFullIndexer;
        const idx_kv = state.index_kv[idx_kv_idx];
        idx_kv_opt = idx_kv;
        if (use_wk_sk4) {
            k.encodeSk4Reduce(enc, sc.sk_partial, wk_sk_off, sc.idx_wk, rows, ix.wk.out_dim, false);
        } else if (use_wk_sk) {
            k.encodeSkReduce(enc, sc.sk_partial, wk_sk_off, sc.idx_wk, rows, ix.wk.out_dim, wk_splits, false);
        } else {
            enc.setPipeline(if (kv_mode == .bf16) k.index_key else k.index_key_q8);
            enc.setBuffer(sc.idx_wk, 0, 0);
            enc.setBuffer(ix.k_norm_w.buf, ix.k_norm_w.off, 1);
            enc.setBuffer(ix.k_norm_b.buf, ix.k_norm_b.off, 2);
            enc.setBuffer(model.inv_freq_buf, 0, 3);
            enc.setBuffer(model.axis_map_buf, 0, 4);
            enc.setBuffer(sc.row_meta, 0, 5);
            enc.setBuffer(idx_kv, 0, 6);
            enc.setValue(iargs, 7);
            enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        }
        if (use_wts_sk4) {
            k.encodeSk4Reduce(enc, sc.sk_partial, wts_sk_off, sc.idx_wts, rows, c.i_heads, true);
        } else if (use_wts_sk) {
            k.encodeSkReduce(enc, sc.sk_partial, wts_sk_off, sc.idx_wts, rows, c.i_heads, wts_splits, true);
        }
    }
    enc.barrier();

    if (qa_rot_pre == null) {
        // Wave 3 (parallel): fused q_a rot_out + q_a_layernorm + q_b rot_in (+ index_key if wk used Split-K)
        fq2_gl.encodeQaNormRot(fp, enc, qa, qb, sb, qa_sum_off, .{ .buf = lw.q_a_norm.buf, .off = lw.q_a_norm.off }, sc.q_a_norm, sb, 0, rows, qa_ks, c.eps, ix_score_opt != null);
        if (wk_needs_red) if (ix_opt) |ix| {
            const idx_kv = idx_kv_opt.?;
            enc.setPipeline(if (kv_mode == .bf16) k.index_key else k.index_key_q8);
            enc.setBuffer(sc.idx_wk, 0, 0);
            enc.setBuffer(ix.k_norm_w.buf, ix.k_norm_w.off, 1);
            enc.setBuffer(ix.k_norm_b.buf, ix.k_norm_b.off, 2);
            enc.setBuffer(model.inv_freq_buf, 0, 3);
            enc.setBuffer(model.axis_map_buf, 0, 4);
            enc.setBuffer(sc.row_meta, 0, 5);
            enc.setBuffer(idx_kv, 0, 6);
            enc.setValue(iargs, 7);
            enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        };
        enc.barrier();
    }

    // Wave 4 (Wave 3 if qa_rot_pre): q_b NAX matmul + indexer wq_b (only when scoring) + index_key
    fq2_gl.encodeDenseMatmul(fp, enc, qb, sb, 0, sb, rot_qb_b, rows, qb_ks, allow_nax);
    if (ix_score_opt) |ix| {
        const did_wqb_nax = (!allow_nax and rows <= 16) and
            (if (ix.wq_b.s != null)
                try k.encodeLinearMxfp8NaxM8(enc, sc.q_a_norm, ix.wq_b, sc.idx_wqb, rows)
            else
                try k.encodeLinearBf16NaxM8(enc, sc.q_a_norm, ix.wq_b, sc.idx_wqb, rows));
        if (!did_wqb_nax) try k.encodeLinear(enc, sc.q_a_norm, ix.wq_b, sc.idx_wqb, rows, allow_nax);
    }
    if (ix_opt) |ix| if (qa_rot_pre != null and wk_needs_red) {
        const idx_kv = idx_kv_opt.?;
        enc.setPipeline(if (kv_mode == .bf16) k.index_key else k.index_key_q8);
        enc.setBuffer(sc.idx_wk, 0, 0);
        enc.setBuffer(ix.k_norm_w.buf, ix.k_norm_w.off, 1);
        enc.setBuffer(ix.k_norm_b.buf, ix.k_norm_b.off, 2);
        enc.setBuffer(model.inv_freq_buf, 0, 3);
        enc.setBuffer(model.axis_map_buf, 0, 4);
        enc.setBuffer(sc.row_meta, 0, 5);
        enc.setBuffer(idx_kv, 0, 6);
        enc.setValue(iargs, 7);
        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    };
    enc.barrier();

    // Wave 5 (parallel): q_b rot_out (+ index_q_prep only when scoring)
    fq2_gl.encodeDenseRotOut(fp, enc, qb, sb, rot_qb_b, sc.q_b, 0, rows, qb_ks, false);
    if (ix_score_opt != null) {
        enc.setPipeline(k.index_q_prep);
        enc.setBuffer(sc.idx_wqb, 0, 0);
        enc.setBuffer(model.inv_freq_buf, 0, 1);
        enc.setBuffer(model.axis_map_buf, 0, 2);
        enc.setBuffer(sc.row_meta, 0, 3);
        enc.setBuffer(sc.idx_q, 0, 4);
        enc.setValue(iargs, 5);
        enc.dispatchGroups(.{ .width = c.i_heads, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    }
    enc.barrier();

    // Wave 6+: Q absorb (+ overlapped index_scores / index_topk when full indexer present)
    if (ix_opt == null) {
        encodeQAbsorb(model, k, sc, enc, lw, margs, rows, allow_nax);
        enc.barrier();
        return true;
    }

    const idx_kv = idx_kv_opt.?;
    if (!need_scores) {
        enc.setPipeline(k.index_topk);
        enc.setBuffer(sc.idx_scores, 0, 0);
        enc.setBuffer(sc.row_meta, 0, 1);
        enc.setBuffer(topk_bank.indices, 0, 2);
        enc.setBuffer(topk_bank.nkeys, 0, 3);
        enc.setValue(iargs, 4);
        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        encodeQAbsorb(model, k, sc, enc, lw, margs, rows, allow_nax);
        enc.barrier();
        return true;
    }

    const use_off = (kv_mode != .bf16) or (rows > sc.score_rows);
    const nax_idx_pipe: ?mtl.Pipeline = if (k.use_nax and allow_nax and kv_mode == .bf16 and rows >= 16 and c.i_dim == 128)
        (if (c.i_heads == 32) k.nax_index_scores_h32_bf else if (c.i_heads == 64) k.nax_index_scores_h64_bf else null)
    else
        null;
    const use_nax_idx = nax_idx_pipe != null;
    var r_off: u32 = 0;
    while (r_off < rows) {
        const chunk = @min(sc.score_rows, rows - r_off);
        iargs.rows = chunk;
        iargs.row_offset = r_off;
        if (nax_idx_pipe) |p_nax| {
            enc.setPipeline(p_nax);
            enc.setBuffer(sc.idx_q, 0, 0);
            enc.setBuffer(sc.idx_wts, 0, 1);
            enc.setBuffer(idx_kv, 0, 2);
            enc.setBuffer(sc.row_meta, 0, 3);
            enc.setBuffer(sc.idx_scores, 0, 4);
            enc.setValue(iargs, 5);
            enc.dispatchGroups(.{ .width = ceilDiv(total_keys, 1024), .height = ceilDiv(chunk, 4), .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        } else {
            enc.setPipeline(if (kv_mode != .bf16) k.index_scores_q8 else if (use_off) k.index_scores_bf16_off else k.index_scores);
            enc.setBuffer(sc.idx_q, 0, 0);
            enc.setBuffer(sc.idx_wts, 0, 1);
            enc.setBuffer(idx_kv, 0, 2);
            enc.setBuffer(sc.row_meta, 0, 3);
            enc.setBuffer(sc.idx_scores, 0, 4);
            enc.setValue(iargs, 5);
            enc.dispatchGroups(.{ .width = ceilDiv(total_keys, 8), .height = chunk, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }
        if (r_off == 0) {
            encodeQAbsorb(model, k, sc, enc, lw, margs, rows, allow_nax);
        }
        enc.barrier();

        enc.setPipeline(if (use_off or use_nax_idx) k.index_topk_off else k.index_topk);
        enc.setBuffer(sc.idx_scores, 0, 0);
        enc.setBuffer(sc.row_meta, 0, 1);
        enc.setBuffer(topk_bank.indices, 0, 2);
        enc.setBuffer(topk_bank.nkeys, 0, 3);
        enc.setValue(iargs, 4);
        enc.dispatchGroups(.{ .width = chunk, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
        r_off += chunk;
    }
    return true;
}

fn encodeAttention(
    model: *const wt.Model,
    k: *const kn.Kernels,
    state: *const st.State,
    sc: *const rd.Scratch,
    enc: mtl.ComputeEncoder,
    slot: u32,
    phys: u32,
    post_norm_opt: ?wt.Ref,
    rows: u32,
    max_seq_pos: u32,
    allow_nax: bool,
    qa_rot_pre: ?mtl.Buffer,
    tap_op: ?TapOp,
) !bool {
    const c = &model.c;
    const lw = model.layers[phys];
    const is_later = c.isLaterCycle(slot);
    const kv_w = c.kv_lora + c.rope;
    const topk_bank = sc.topk_banks[sc.anchor_bank[slot]];
    const kv_mode = state.limits.kv_mode;

    const cache_a = state.full_kv[phys];
    const cache_b = if (c.laterCycleIdx(slot)) |lc| state.swa_kv[lc] else cache_a;
    const store_cache = if (is_later) cache_b else cache_a;
    const store_pipe = if (is_later or kv_mode == .bf16) k.mla_kv_store else if (kv_mode == .q8) k.mla_kv_store_q8 else k.mla_kv_store_q4;

    const margs: kn.MlaArgs = .{
        .rows = rows,
        .heads = c.heads,
        .nope = c.nope,
        .rope = c.rope,
        .v_dim = c.v_dim,
        .kv_lora = c.kv_lora,
        .kv_width = kv_w,
        .kvb_scale_cols = if (lw.kv_b.s != null) c.kv_lora / 32 else 0,
        .max_ctx = state.limits.max_ctx,
        .swa_window = c.loop_swa_window,
        .topk = c.i_topk,
        .is_dual = @intFromBool(is_later),
        .is_swa_store = @intFromBool(is_later),
        .eps = c.eps,
        .scale = c.attnScale(),
        .swa_cap = st.State.swaCap(c.*, state.limits),
    };

    const ix_active: ?wt.IndexerW = if (!is_later) lw.indexer else null;
    const did_fused_qa_qb = (try encodeFusedExl3QaQb(model, k, state, sc, enc, lw, ix_active, phys, topk_bank, store_cache, store_pipe, margs, rows, max_seq_pos, allow_nax, qa_rot_pre, tap_op)) or
        (try encodeFusedFitq2QaQb(model, k, state, sc, enc, lw, ix_active, phys, topk_bank, store_cache, store_pipe, margs, rows, max_seq_pos, allow_nax, qa_rot_pre, tap_op));
    if (!did_fused_qa_qb) {
        if (tap_op) |tp| {
            try tp.tc.encode(enc, sc.residual, rows, c.hidden, tp.ti);
            enc.barrier();
        }
        // Q_a and KV_a projections in parallel (kv_a is verbatim BF16 in EXL3/FITQ2 checkpoints so no scratch conflict).
        const qa_q = lw.q_a.exl3 != null or lw.q_a.fitq2 != null;
        const kva_q = lw.kv_a.exl3 != null or lw.kv_a.fitq2 != null;
        if (qa_q and !kva_q) {
            try k.encodeLinear(enc, sc.x_norm, lw.kv_a, sc.kv_a, rows, allow_nax);
            try k.encodeLinearEx(enc, sc.x_norm, sc.exl3_scratch, lw.q_a, sc.q_a, rows, allow_nax);
        } else {
            try k.encodeLinearEx(enc, sc.x_norm, sc.exl3_scratch, lw.q_a, sc.q_a, rows, allow_nax);
            if (qa_q and kva_q) enc.barrier();
            try k.encodeLinearEx(enc, sc.x_norm, sc.exl3_scratch, lw.kv_a, sc.kv_a, rows, allow_nax);
        }
        enc.barrier();

        // q_a_layernorm -> q_a_norm; kv_a -> kv_cache (full bank or Cycle-1 SWA ring bank)
        try k.encodeRms(enc, sc.q_a, lw.q_a_norm, sc.q_a_norm, rows, c.q_lora, c.eps);

        enc.setPipeline(store_pipe);
        enc.setBuffer(sc.kv_a, 0, 0);
        enc.setBuffer(lw.kv_a_norm.buf, lw.kv_a_norm.off, 1);
        enc.setBuffer(model.inv_freq_buf, 0, 2);
        enc.setBuffer(model.axis_map_buf, 0, 3);
        enc.setBuffer(sc.row_meta, 0, 4);
        enc.setBuffer(store_cache, 0, 5);
        enc.setValue(margs, 6);
        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        // Full indexer + q_b + Q absorb (overlap BF16 indexer with EXL3 NAX q_b + mla_q_abs when possible).
        const can_overlap_idx_qb = ix_active != null and
            ix_active.?.wq_b.exl3 == null and ix_active.?.wk.exl3 == null and
            lw.q_b.exl3 != null and lw.q_b.nax != null and
            k.exl3 != null and k.exl3.?.nax != null and sc.exl3_scratch != null and
            rows <= (if (allow_nax) @as(u32, 64) else @as(u32, 16)) and
            (x3_gl.x3.scratchBytes(lw.q_b.in_dim, lw.q_b.out_dim, rows) catch std.math.maxInt(usize)) <= sc.exl3_scratch.?.length();

        if (can_overlap_idx_qb) {
            try encodeIndexAndQbOverlapped(model, k, state, sc, enc, lw, ix_active.?, phys, topk_bank, margs, rows, max_seq_pos, allow_nax);
        } else {
            if (ix_active) |ix| {
                try encodeIndexFull(model, k, state, sc, enc, ix, phys, topk_bank, rows, max_seq_pos, allow_nax);
            }
            try k.encodeLinearEx(enc, sc.q_a_norm, sc.exl3_scratch, lw.q_b, sc.q_b, rows, allow_nax);
            enc.barrier();
            encodeQAbsorb(model, k, sc, enc, lw, margs, rows, allow_nax);
            enc.barrier();
        }
    }

    // Sparse MLA attend -> o_lat:
    // - Prefill (allow_nax, rows >= 16, BF16): Metal 4 NAX Flash-MLA M32 single-pass
    // - Decode (!allow_nax, BF16, kv_lora=512, rope=64, NAX): 16-split Metal 4 NAX Flash-MLA + LSE merge (0-ULP row-invariant)
    // - Other (Metal 3 or Q8/Q4 KV or non-512): exact 16/17 split-K + LSE merge
    if (allow_nax and rows >= 16 and kv_mode == .bf16 and c.kv_lora == 512 and c.rope == 64 and k.nax_mla_attend_prefill_m32_bf != null) {
        enc.setPipeline(k.nax_mla_attend_prefill_m32_bf.?);
        enc.setBuffer(sc.q_lat, 0, 0);
        enc.setBuffer(sc.q_rope, 0, 1);
        enc.setBuffer(sc.row_meta, 0, 2);
        enc.setBuffer(topk_bank.indices, 0, 3);
        enc.setBuffer(topk_bank.nkeys, 0, 4);
        enc.setBuffer(cache_a, 0, 5);
        enc.setBuffer(cache_b, 0, 6);
        enc.setBuffer(sc.o_lat, 0, 7);
        enc.setValue(margs, 8);
        enc.dispatchGroups(.{ .width = ceilDiv(c.heads, 32), .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
    } else if (allow_nax and rows >= 16 and kv_mode == .bf16 and c.kv_lora == 512 and c.rope == 64 and k.nax_mla_attend_bf != null) {
        enc.setPipeline(k.nax_mla_attend_bf.?);
        enc.setBuffer(sc.q_lat, 0, 0);
        enc.setBuffer(sc.q_rope, 0, 1);
        enc.setBuffer(sc.row_meta, 0, 2);
        enc.setBuffer(topk_bank.indices, 0, 3);
        enc.setBuffer(topk_bank.nkeys, 0, 4);
        enc.setBuffer(cache_a, 0, 5);
        enc.setBuffer(cache_b, 0, 6);
        enc.setBuffer(sc.o_lat, 0, 7);
        enc.setValue(margs, 8);
        enc.dispatchGroups(.{ .width = ceilDiv(c.heads, 16), .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();
    } else if (!allow_nax and kv_mode == .bf16 and c.kv_lora == 512 and c.rope == 64 and k.nax_mla_attend_sk_m32_bf != null and k.nax_mla_attend_direct_m32_bf != null) {
        const max_na = @min(max_seq_pos + 1, c.i_topk);
        const max_nb = if (is_later) @min(max_seq_pos + 1, c.loop_swa_window) else 0;
        const max_ntot = max_na + max_nb;
        const sk_cap: usize = if (k.nax_mla_attend_sk8_m32_bf != null) 8 else 16;
        const max_splits: u32 = @intCast(@max(@as(usize, 1), @min(sk_cap, ceilDiv(max_ntot, 64))));
        if (max_splits == 1) {
            if (k.nax_mla_attend_direct_m32_d2_bf) |p_d2| {
                enc.setPipeline(p_d2);
                enc.setBuffer(sc.q_lat, 0, 0);
                enc.setBuffer(sc.q_rope, 0, 1);
                enc.setBuffer(sc.row_meta, 0, 2);
                enc.setBuffer(topk_bank.indices, 0, 3);
                enc.setBuffer(topk_bank.nkeys, 0, 4);
                enc.setBuffer(cache_a, 0, 5);
                enc.setBuffer(cache_b, 0, 6);
                enc.setBuffer(sc.o_lat, 0, 7);
                enc.setValue(margs, 8);
                enc.dispatchGroups(.{ .width = ceilDiv(c.heads, 32) * 2, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            } else {
                enc.setPipeline(k.nax_mla_attend_direct_m32_bf.?);
                enc.setBuffer(sc.q_lat, 0, 0);
                enc.setBuffer(sc.q_rope, 0, 1);
                enc.setBuffer(sc.row_meta, 0, 2);
                enc.setBuffer(topk_bank.indices, 0, 3);
                enc.setBuffer(topk_bank.nkeys, 0, 4);
                enc.setBuffer(cache_a, 0, 5);
                enc.setBuffer(cache_b, 0, 6);
                enc.setBuffer(sc.o_lat, 0, 7);
                enc.setValue(margs, 8);
                enc.dispatchGroups(.{ .width = ceilDiv(c.heads, 32), .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }
            enc.barrier();
        } else {
            enc.setPipeline(k.nax_mla_attend_sk8_m32_bf orelse k.nax_mla_attend_sk_m32_bf.?);
            enc.setBuffer(sc.q_lat, 0, 0);
            enc.setBuffer(sc.q_rope, 0, 1);
            enc.setBuffer(sc.row_meta, 0, 2);
            enc.setBuffer(topk_bank.indices, 0, 3);
            enc.setBuffer(topk_bank.nkeys, 0, 4);
            enc.setBuffer(cache_a, 0, 5);
            enc.setBuffer(cache_b, 0, 6);
            enc.setBuffer(sc.mla_partial, 0, 7);
            enc.setValue(margs, 8);
            enc.dispatchGroups(.{ .width = ceilDiv(c.heads, 32), .height = max_splits, .depth = rows }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(k.mla_merge_sk);
            enc.setBuffer(sc.mla_partial, 0, 0);
            enc.setBuffer(sc.o_lat, 0, 1);
            enc.setValue(margs, 2);
            enc.setValue(max_splits, 3);
            enc.dispatchGroups(.{ .width = c.heads, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();
        }
    } else if (!allow_nax and kv_mode == .bf16 and c.kv_lora == 512 and c.rope == 64 and k.nax_mla_attend_sk_bf != null) {
        const max_na = @min(max_seq_pos + 1, c.i_topk);
        const max_nb = if (is_later) @min(max_seq_pos + 1, c.loop_swa_window) else 0;
        const max_splits: u32 = @intCast(@max(@as(usize, 1), @min(@as(usize, 16), ceilDiv(max_na + max_nb, 64))));
        enc.setPipeline(k.nax_mla_attend_sk_bf.?);
        enc.setBuffer(sc.q_lat, 0, 0);
        enc.setBuffer(sc.q_rope, 0, 1);
        enc.setBuffer(sc.row_meta, 0, 2);
        enc.setBuffer(topk_bank.indices, 0, 3);
        enc.setBuffer(topk_bank.nkeys, 0, 4);
        enc.setBuffer(cache_a, 0, 5);
        enc.setBuffer(cache_b, 0, 6);
        enc.setBuffer(sc.mla_partial, 0, 7);
        enc.setValue(margs, 8);
        enc.dispatchGroups(.{ .width = ceilDiv(c.heads, 16), .height = max_splits, .depth = rows }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(k.mla_merge_sk);
        enc.setBuffer(sc.mla_partial, 0, 0);
        enc.setBuffer(sc.o_lat, 0, 1);
        enc.setValue(margs, 2);
        enc.setValue(max_splits, 3);
        enc.dispatchGroups(.{ .width = c.heads, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();
    } else {
        const n_splits: usize = if (is_later) 17 else 16;
        const attend_pipe = switch (kv_mode) {
            .bf16 => k.mla_attend,
            .q8 => k.mla_attend_q8,
            .q4 => k.mla_attend_q4,
        };
        var r_off: u32 = 0;
        while (r_off < rows) {
            const chunk = @min(sc.mla_partial_rows, rows - r_off);
            var sub_margs = margs;
            sub_margs.rows = chunk;
            const ql_off = @as(usize, r_off) * c.heads * c.kv_lora * 2;
            const qr_off = @as(usize, r_off) * c.heads * c.rope * 2;
            const rm_off = @as(usize, r_off) * @sizeOf(kn.RowMeta);
            const ti_off = @as(usize, r_off) * c.i_topk * 4;
            const tn_off = @as(usize, r_off) * 4;
            enc.setPipeline(attend_pipe);
            enc.setBuffer(sc.q_lat, ql_off, 0);
            enc.setBuffer(sc.q_rope, qr_off, 1);
            enc.setBuffer(sc.row_meta, rm_off, 2);
            enc.setBuffer(topk_bank.indices, ti_off, 3);
            enc.setBuffer(topk_bank.nkeys, tn_off, 4);
            enc.setBuffer(cache_a, 0, 5);
            enc.setBuffer(cache_b, 0, 6);
            enc.setBuffer(sc.mla_partial, 0, 7);
            enc.setValue(sub_margs, 8);
            enc.dispatchGroups(.{ .width = ceilDiv(c.heads, 4), .height = n_splits, .depth = chunk }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();

            // Exact LSE split merge -> o_lat
            enc.setPipeline(k.mla_merge);
            enc.setBuffer(sc.mla_partial, 0, 0);
            enc.setBuffer(sc.o_lat, ql_off, 1);
            enc.setValue(sub_margs, 2);
            enc.dispatchGroups(.{ .width = c.heads, .height = chunk, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
            r_off += chunk;
        }
    }

    // V up-projection + o_proj input Hadamard rotation + o_proj + post_norm AddRms.
    if (post_norm_opt) |pn| if (lw.o_proj.fitq2) |op| if (k.fitq2 != null and sc.exl3_scratch != null and
        rows <= (if (allow_nax) @as(u32, 64) else @as(u32, 16)) and c.hidden <= 8192 and (c.hidden % 128) == 0)
    {
        const fp = &k.fitq2.?;
        const sb = sc.exl3_scratch.?;
        const op_ks = fq2_gl.denseKSplits(op, rows, allow_nax);
        const rot_o_b = fq2_gl.align256(@as(usize, rows) * op.k * 2);
        const sum_o_b = fq2_gl.align256(@as(usize, op_ks) * rows * op.n * 4);
        if (rot_o_b + sum_o_b <= sb.length()) {
            if (!allow_nax and rows <= 16 and lw.kv_b.s != null and c.v_dim == 128 and c.kv_lora == 512 and op.rot_in == 128 and k.nax_mla_v_up_mx_m8_rot_sk2 != null) {
                const su_mode: u32 = 2;
                enc.setPipeline(k.nax_mla_v_up_mx_m8_rot_sk2.?);
                enc.setBuffer(sc.o_lat, 0, 0);
                enc.setBuffer(lw.kv_b.w.buf, lw.kv_b.w.off, 1);
                enc.setBuffer(lw.kv_b.s.?.buf, lw.kv_b.s.?.off, 2);
                enc.setBuffer(op.sign_in.buf, op.sign_in.off, 3);
                enc.setBuffer(sb, 0, 4);
                enc.setValue(margs, 5);
                enc.setValue(su_mode, 6);
                enc.dispatchGroups(.{ .width = c.heads, .height = ceilDiv(rows, 8), .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
            } else {
                encodeVUp(model, k, sc, enc, lw, margs, rows, allow_nax);
                enc.barrier();
                fq2_gl.encodeRotIn(fp, enc, sc.o_v, 0, op.sign_in, sb, 0, rows, op.k, op.rot_in);
                enc.barrier();
            }
            fq2_gl.encodeDenseMatmul(fp, enc, op, sb, 0, sb, rot_o_b, rows, op_ks, allow_nax);
            enc.barrier();
            fq2_gl.encodeOAddRms2Pass(fp, enc, op, sb, rot_o_b, sc.residual, .{ .buf = pn.buf, .off = pn.off }, sc.x_norm, sb, 0, rows, op_ks, c.eps);
            enc.barrier();
            return true;
        }
    };
    if (post_norm_opt) |pn| if (lw.o_proj.exl3 != null and lw.o_proj.nax != null and
        k.exl3 != null and k.exl3.?.nax != null and k.exl3.?.nax_moe != null and sc.exl3_scratch != null and
        rows <= (if (allow_nax) @as(u32, 64) else @as(u32, 16)) and (c.hidden % 128) == 0)
    {
        const xp = &k.exl3.?;
        const np = &xp.nax.?;
        const nm = &xp.nax_moe.?;
        const op_m = lw.o_proj.exl3.?;
        const op_nr = lw.o_proj.nax.?;
        const sb = sc.exl3_scratch.?;
        const op_ks: u32 = if (!allow_nax and rows <= 16 and x3_gl.denseSkPipe(nm, op_m) != null) 2 else 1;
        const rot_o_b = x3_gl.align256(try x3_gl.x3.rotatedBytes(op_m.k, rows));
        const sum_o_b = x3_gl.align256(op_ks * (try x3_gl.x3_nax.sumsBytes(op_m.n, rows)));
        if (rot_o_b + sum_o_b <= sb.length()) {
            const o_rot: x3_gl.View = .{ .buffer = sb, .offset = 0 };
            const o_sums: x3_gl.View = .{ .buffer = sb, .offset = rot_o_b };
            const o_rs: x3_gl.x3.Rows = .{ .count = rows, .x_stride = op_m.k, .y_stride = op_m.n, .output = .bf16 };
            if (!allow_nax and rows <= 16 and lw.kv_b.s != null and c.v_dim == 128 and c.kv_lora == 512 and (op_m.k % 128) == 0 and k.nax_mla_v_up_mx_m8_rot_sk2 != null) {
                const su_mode: u32 = @intFromBool(op_m.suh_format == .packed_signs);
                enc.setPipeline(k.nax_mla_v_up_mx_m8_rot_sk2.?);
                enc.setBuffer(sc.o_lat, 0, 0);
                enc.setBuffer(lw.kv_b.w.buf, lw.kv_b.w.off, 1);
                enc.setBuffer(lw.kv_b.s.?.buf, lw.kv_b.s.?.off, 2);
                enc.setBuffer(op_m.suh.buffer, op_m.suh.offset, 3);
                enc.setBuffer(o_rot.buffer, o_rot.offset, 4);
                enc.setValue(margs, 5);
                enc.setValue(su_mode, 6);
                enc.dispatchGroups(.{ .width = c.heads, .height = ceilDiv(rows, 8), .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
            } else {
                encodeVUp(model, k, sc, enc, lw, margs, rows, allow_nax);
                enc.barrier();
                if ((op_m.k % 128) == 0) {
                    x3_gl.encodeRotInBf16(nm, enc, op_m, .{ .buffer = sc.o_v, .offset = 0 }, o_rot, rows);
                } else {
                    try x3_gl.x3_nax.encodeRotateIn(&xp.proj, enc, op_m, .{ .buffer = sc.o_v, .offset = 0 }, o_rot, o_rs);
                }
                enc.barrier();
            }
            if (op_ks > 1) {
                _ = x3_gl.encodeDenseSk(nm, enc, op_m, op_nr, o_rot, o_sums, rows, op_ks);
            } else {
                try np.encodeMatmul(enc, op_m, op_nr.kind, op_nr.buf, op_nr.off, o_rot, o_sums, rows);
            }
            enc.barrier();
            if (c.hidden <= 8192) {
                x3_gl.encodeRotOutAddRms2Pass(nm, enc, op_m, o_sums, sc.residual, pn.buf, pn.off, sc.x_norm, o_rot, rows, c.eps, op_ks);
            } else {
                x3_gl.encodeRotOutAddRmsSk(nm, enc, op_m, o_sums, sc.residual, pn.buf, pn.off, sc.x_norm, rows, c.eps, op_ks);
            }
            enc.barrier();
            return true;
        }
    };

    encodeVUp(model, k, sc, enc, lw, margs, rows, allow_nax);
    enc.barrier();
    try k.encodeLinearEx(enc, sc.o_v, sc.exl3_scratch, lw.o_proj, sc.h, rows, allow_nax);
    enc.barrier();
    return false;
}

fn encodeDenseMlp(
    k: *const kn.Kernels,
    sc: *const rd.Scratch,
    enc: mtl.ComputeEncoder,
    w: wt.DenseMlpW,
    out_buf: mtl.Buffer,
    rows: u32,
    allow_nax: bool,
) !void {
    if (w.gate.fitq2 != null and w.up.fitq2 != null and w.down.fitq2 != null) {
        const fp = if (k.fitq2) |*p| p else return error.MissingFitq2Pipelines;
        const sb = sc.exl3_scratch orelse return error.MissingFitq2Scratch;
        try fq2_gl.encodeDenseMlp(fp, enc, w.gate.fitq2.?, w.up.fitq2.?, w.down.fitq2.?, sc.x_norm, out_buf, sb, rows, allow_nax);
        enc.barrier();
        return;
    }
    if (w.gate.exl3 != null and w.up.exl3 != null and w.down.exl3 != null) {
        const xp = if (k.exl3) |*p| p else return error.MissingExl3Pipelines;
        const sb = sc.exl3_scratch orelse return error.MissingExl3Scratch;
        try x3_gl.encodeDenseMlp(xp, enc, k, w.gate.exl3.?, w.up.exl3.?, w.down.exl3.?, w.gate.nax, w.up.nax, w.down.nax, sc.x_norm, sc.mlp_g, sc.mlp_u, sc.mlp_act, out_buf, sb, rows, allow_nax);
        enc.barrier();
        return;
    }
    try k.encodeLinearEx(enc, sc.x_norm, sc.exl3_scratch, w.gate, sc.mlp_g, rows, allow_nax);
    if ((w.gate.exl3 != null or w.gate.fitq2 != null) and (w.up.exl3 != null or w.up.fitq2 != null)) enc.barrier();
    try k.encodeLinearEx(enc, sc.x_norm, sc.exl3_scratch, w.up, sc.mlp_u, rows, allow_nax);
    enc.barrier();
    try k.encodeSiluMul(enc, sc.mlp_g, sc.mlp_u, sc.mlp_act, rows, w.gate.out_dim);
    enc.barrier();
    try k.encodeLinearEx(enc, sc.mlp_act, sc.exl3_scratch, w.down, out_buf, rows, allow_nax);
    enc.barrier();
}

pub fn runMoe(
    model: *wt.Model,
    k: *const kn.Kernels,
    queue: mtl.Queue,
    sc: *const rd.Scratch,
    cb_ptr: *mtl.CommandBuffer,
    enc_ptr: *mtl.ComputeEncoder,
    enc_open: *bool,
    mm: wt.MoeMlpW,
    phys: u32,
    rows: u32,
    allow_nax: bool,
) !void {
    _ = try runMoeFused(model, k, queue, sc, cb_ptr, enc_ptr, enc_open, mm, phys, rows, allow_nax, null, false);
}

fn runMoeFused(
    model: *wt.Model,
    k: *const kn.Kernels,
    queue: mtl.Queue,
    sc: *const rd.Scratch,
    cb_ptr: *mtl.CommandBuffer,
    enc_ptr: *mtl.ComputeEncoder,
    enc_open: *bool,
    mm: wt.MoeMlpW,
    phys: u32,
    rows: u32,
    allow_nax: bool,
    next_fuse: ?NextLayerFuse,
    next_is_later: bool,
) !bool {
    const c = &model.c;
    if (model.fitq2_experts) |*fe| {
        const fp = if (k.fitq2) |*p| p else return error.MissingFitq2Pipelines;
        const sb = sc.exl3_scratch orelse return error.MissingFitq2Scratch;
        if (mm.shared) |sh_w| if (sh_w.gate.fitq2 == null or sh_w.up.fitq2 == null or sh_w.down.fitq2 == null) {
            try encodeDenseMlp(k, sc, enc_ptr.*, sh_w, sc.mlp_shared, rows, allow_nax);
        };
        const fq_nf: ?fq2_gl.NextLayerFuse = if (next_fuse) |nf|
            if (canFusedFitq2QaQb(c, nf.next_lw, next_is_later, k, sc, rows, allow_nax))
                .{
                    .residual = sc.residual,
                    .norm_w = .{ .buf = nf.next_lw.in_norm.buf, .off = nf.next_lw.in_norm.off },
                    .x_norm = sc.x_norm,
                    .qa = nf.next_lw.q_a.fitq2.?,
                    .qa_rot = sc.h,
                    .eps = nf.eps,
                }
            else
                null
        else
            null;
        const fused = try fq2_gl.encodeMoeFused(fp, enc_ptr.*, k, fe, phys, mm.router_w, mm.router_bias, mm.shared, sc.x_norm, sc.moe_logits, sc.moe_pick, sc.moe_wts, sc.mlp_shared, sc.h, sb, rows, c, allow_nax, fq_nf);
        enc_ptr.barrier();
        return fused;
    }
    if (model.exl3_experts) |*xe| {
        const xp = if (k.exl3) |*p| p else return error.MissingExl3Pipelines;
        const sb = sc.exl3_scratch orelse return error.MissingExl3Scratch;
        const x3_nf: ?x3_gl.NextLayerFuse = if (next_fuse) |nf|
            if (canFusedExl3QaQb(c, nf.next_lw, next_is_later, k, sc, rows, allow_nax))
                .{
                    .residual = sc.residual,
                    .norm_w = nf.next_lw.in_norm.buf,
                    .norm_w_off = nf.next_lw.in_norm.off,
                    .x_norm = sc.x_norm,
                    .qa = nf.next_lw.q_a.exl3.?,
                    .qa_rot = sc.h,
                    .eps = nf.eps,
                }
            else
                null
        else
            null;
        const fused = try x3_gl.encodeMoeFused(xp, enc_ptr.*, k, xe, phys, mm.router_w, mm.router_bias, mm.shared, sc.x_norm, sc.moe_logits, sc.moe_pick, sc.moe_wts, sc.mlp_g, sc.mlp_u, sc.mlp_act, sc.mlp_shared, sc.moe_act, sc.moe_routed, sc.h, sb, rows, c, allow_nax, x3_nf);
        enc_ptr.barrier();
        return fused;
    }
    const nax_flag: u32 = if (allow_nax) rdma.flag_nax else 0;
    if (model.remote_moe != null and model.remote_moe.?.ep_mode) {
        const rm = model.remote_moe.?;
        try k.encodeLinearBf16F32(enc_ptr.*, sc.x_norm, 0, mm.router_w, sc.moe_logits, rows, c.hidden, c.experts, allow_nax);
        enc_ptr.barrier();
        try k.encodeMoeRoute(enc_ptr.*, sc.moe_logits, mm.router_bias, sc.moe_pick, sc.moe_wts, rows, c.experts, c.topk, c.routed_scale);
        enc_ptr.end();
        enc_open.* = false;
        cb_ptr.commit();
        cb_ptr.wait();
        if (cb_ptr.failure() != null) return error.GlmLoopGpuFailed;

        const pick_n: usize = @as(usize, rows) * c.topk;
        const pick = sc.moe_pick.slice(u32, pick_n);
        const wts = sc.moe_wts.slice(f32, pick_n);
        const row_b: usize = @as(usize, c.hidden) * 2;
        const x_all = sc.x_norm.contents()[0 .. @as(usize, rows) * row_b];
        const routed_all = sc.moe_routed.contents()[0 .. pick_n * row_b];

        const first_n: u32 = @min(rows, ep_split.ep_chunk_rows);
        const first_p: usize = @as(usize, first_n) * c.topk;
        const first_seq = try rm.sendReq(phys, first_n, rdma.flag_ep | nax_flag, pick[0..first_p], wts[0..first_p], x_all[0 .. @as(usize, first_n) * row_b]);

        const jobs = sc.moe_jobs.slice(ec.MoeJob, c.experts);
        const pairs = sc.moe_pairs.slice(u32, pick_n);
        const n_loc = ep_split.prepareOwnedJobs(&model.experts, phys, pick, rows, jobs, pairs);
        const run_gpu = (n_loc > 0 or mm.shared != null);
        if (run_gpu) {
            cb_ptr.* = queue.commandBufferUnretained();
            enc_ptr.* = cb_ptr.compute(.concurrent);
            enc_open.* = true;
            if (mm.shared) |sh_w| try encodeDenseMlp(k, sc, enc_ptr.*, sh_w, sc.mlp_shared, rows, allow_nax);
            if (n_loc > 0) {
                try k.encodeMoeExperts(enc_ptr.*, &model.experts, phys, sc.x_norm, sc.moe_jobs, sc.moe_pairs, sc.moe_act, sc.moe_routed, n_loc, allow_nax);
            }
            enc_ptr.end();
            enc_open.* = false;
            cb_ptr.commit();
        }
        const first_rem = try rm.recvRespVar(first_seq, phys, first_n, sc.ep_remote);
        if (run_gpu) {
            cb_ptr.wait();
            if (cb_ptr.failure() != null) return error.GlmLoopGpuFailed;
        }
        try ep_split.scatterRemotePairs(&model.experts, phys, pick[0..first_p], first_rem, routed_all[0 .. first_p * row_b]);

        var r_off: u32 = first_n;
        while (r_off < rows) {
            const take: u32 = @min(rows - r_off, ep_split.ep_chunk_rows);
            const p0: usize = @as(usize, r_off) * c.topk;
            const pn: usize = @as(usize, take) * c.topk;
            const seq = try rm.sendReq(phys, take, rdma.flag_ep | nax_flag, pick[p0..][0..pn], wts[p0..][0..pn], x_all[@as(usize, r_off) * row_b ..][0 .. @as(usize, take) * row_b]);
            const rem = try rm.recvRespVar(seq, phys, take, sc.ep_remote);
            try ep_split.scatterRemotePairs(&model.experts, phys, pick[p0..][0..pn], rem, routed_all[p0 * row_b ..][0 .. pn * row_b]);
            r_off += take;
        }

        cb_ptr.* = queue.commandBufferUnretained();
        enc_ptr.* = cb_ptr.compute(.concurrent);
        enc_open.* = true;
        try k.encodeMoeCombine(enc_ptr.*, sc.moe_routed, sc.moe_wts, if (mm.shared != null) sc.mlp_shared else null, sc.h, rows, c.hidden, c.topk);
        enc_ptr.barrier();
        return false;
    }
    const use_remote = if (model.remote_moe) |rm| phys >= rm.split_layer else false;
    const pinned_jb = if (!use_remote and c.experts <= 256) model.experts.pinnedJobsBuf(phys) else null;
    try k.encodeLinearBf16F32(enc_ptr.*, sc.x_norm, 0, mm.router_w, sc.moe_logits, rows, c.hidden, c.experts, allow_nax);
    enc_ptr.barrier();
    try k.encodeMoeRoute(enc_ptr.*, sc.moe_logits, mm.router_bias, sc.moe_pick, sc.moe_wts, rows, c.experts, c.topk, c.routed_scale);
    if (pinned_jb) |pjb| {
        if (mm.shared) |sh_w| try encodeDenseMlp(k, sc, enc_ptr.*, sh_w, sc.mlp_shared, rows, allow_nax);
        enc_ptr.barrier();
        const max_act: u32 = @min(rows * c.topk, c.experts);
        try k.encodeMoePackPinned(enc_ptr.*, sc.moe_pick, pjb, sc.moe_jobs, sc.moe_pairs, rows, c.topk, c.experts, max_act);
        enc_ptr.barrier();
        try k.encodeMoeExperts(enc_ptr.*, &model.experts, phys, sc.x_norm, sc.moe_jobs, sc.moe_pairs, sc.moe_act, sc.moe_routed, max_act, allow_nax);
        enc_ptr.barrier();
        try k.encodeMoeCombine(enc_ptr.*, sc.moe_routed, sc.moe_wts, if (mm.shared != null) sc.mlp_shared else null, sc.h, rows, c.hidden, c.topk);
        enc_ptr.barrier();
        return false;
    }
    if (!use_remote) if (mm.shared) |sh_w| {
        try encodeDenseMlp(k, sc, enc_ptr.*, sh_w, sc.mlp_shared, rows, allow_nax);
    };
    enc_ptr.end();
    enc_open.* = false;
    cb_ptr.commit();
    cb_ptr.wait();
    if (cb_ptr.failure() != null) return error.GlmLoopGpuFailed;

    const pick = sc.moe_pick.slice(u32, @as(usize, rows) * c.topk);
    if (use_remote) {
        const rm = model.remote_moe.?;
        const wts = sc.moe_wts.slice(f32, @as(usize, rows) * c.topk);
        const x_bytes = sc.x_norm.contents()[0 .. @as(usize, rows) * c.hidden * 2];
        const seq = try rm.sendReq(phys, rows, nax_flag, pick, wts, x_bytes);

        if (mm.shared) |sh_w| {
            cb_ptr.* = queue.commandBufferUnretained();
            enc_ptr.* = cb_ptr.compute(.concurrent);
            enc_open.* = true;
            try encodeDenseMlp(k, sc, enc_ptr.*, sh_w, sc.mlp_shared, rows, allow_nax);
            enc_ptr.end();
            enc_open.* = false;
            cb_ptr.commit();
        }
        const h_bytes = sc.h.contents()[0 .. @as(usize, rows) * c.hidden * 2];
        try rm.recvResp(seq, phys, rows, h_bytes);
        if (mm.shared != null) {
            cb_ptr.wait();
            if (cb_ptr.failure() != null) return error.GlmLoopGpuFailed;
            cb_ptr.* = queue.commandBufferUnretained();
            enc_ptr.* = cb_ptr.compute(.concurrent);
            enc_open.* = true;
            enc_ptr.setPipeline(k.add_inplace);
            enc_ptr.setBuffer(sc.h, 0, 0);
            enc_ptr.setBuffer(sc.mlp_shared, 0, 1);
            enc_ptr.setValue(rows * c.hidden, 2);
            enc_ptr.dispatchGroups(.{ .width = ceilDiv(rows * c.hidden, 256), .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc_ptr.barrier();
        } else {
            cb_ptr.* = queue.commandBufferUnretained();
            enc_ptr.* = cb_ptr.compute(.concurrent);
            enc_open.* = true;
        }
    } else {
        const jobs = sc.moe_jobs.slice(ec.MoeJob, c.experts);
        const pairs = sc.moe_pairs.slice(u32, @as(usize, rows) * c.topk);
        const n_jobs = try model.experts.prepareLayerJobs(phys, pick, rows, jobs, pairs);

        cb_ptr.* = queue.commandBufferUnretained();
        enc_ptr.* = cb_ptr.compute(.concurrent);
        enc_open.* = true;
        try k.encodeMoeExperts(enc_ptr.*, &model.experts, phys, sc.x_norm, sc.moe_jobs, sc.moe_pairs, sc.moe_act, sc.moe_routed, n_jobs, allow_nax);
        enc_ptr.barrier();
        try k.encodeMoeCombine(enc_ptr.*, sc.moe_routed, sc.moe_wts, if (mm.shared != null) sc.mlp_shared else null, sc.h, rows, c.hidden, c.topk);
        enc_ptr.barrier();
    }
    return false;
}

/// Execute full GLM-5.4 forward pass on GPU (with LRU expert paging on unpinned MoE layers).
pub fn run(model: *wt.Model, k: *const kn.Kernels, queue: mtl.Queue, state: *st.State, sc: *rd.Scratch, metas: []const kn.RowMeta, ids: []const u32, logits_mode: LogitsMode, vis: ?VisOverride, mode: PassMode) !void {
    return runWithTaps(model, k, queue, state, sc, metas, ids, logits_mode, vis, mode, null);
}

/// Execute full GLM-5.4 forward pass, optionally capturing committed boundary residuals for DFlash2.
pub fn runWithTaps(model: *wt.Model, k: *const kn.Kernels, queue: mtl.Queue, state: *st.State, sc: *rd.Scratch, metas: []const kn.RowMeta, ids: []const u32, logits_mode: LogitsMode, vis: ?VisOverride, mode: PassMode, taps: ?TapCapture) !void {
    const rows: u32 = @intCast(ids.len);
    if (rows == 0 or rows > sc.max_rows or rows > state.limits.max_rows or metas.len != rows) return error.InvalidForwardRows;
    if (logits_mode == .all_rows and rows > sc.logits_rows) return error.InvalidForwardRows;
    const c = &model.c;
    const allow_nax = (mode == .prefill);

    var max_seq_pos: u32 = 0;
    for (metas) |m| {
        if (m.slot >= state.limits.slots or m.seq_pos >= state.limits.max_ctx) return error.ContextFull;
        if (m.seq_pos > max_seq_pos) max_seq_pos = m.seq_pos;
    }

    @memcpy(sc.ids.slice(u32, rows), ids);
    @memcpy(sc.row_meta.slice(kn.RowMeta, rows), metas);

    const pool = mtl.objc.Pool.push();
    defer pool.pop();

    var cb = queue.commandBufferUnretained();
    var enc = cb.compute(.concurrent);
    var enc_open = true;
    errdefer if (enc_open) enc.end();

    // 1) Embedding lookup (+ optional vision embedding splice)
    try k.encodeEmbed(enc, sc.ids, model.embed, sc.h, rows, c.hidden, c.vocab);
    enc.barrier();

    if (vis) |vo| {
        enc.end();
        enc_open = false;
        const blit = cb.blit();
        const row_bytes: usize = @as(usize, c.hidden) * 2;
        for (vo.spans) |sp| {
            const sp_end = sp.pos + sp.count;
            const ch_end = vo.chunk_pos + rows;
            const lo = @max(sp.pos, vo.chunk_pos);
            const hi = @min(sp_end, ch_end);
            if (lo >= hi) continue;
            const n_copy = hi - lo;
            const src_off = (@as(usize, sp.src_row) + (lo - sp.pos)) * row_bytes;
            const dst_off = @as(usize, lo - vo.chunk_pos) * row_bytes;
            blit.copy(vo.rows_buf, src_off, sc.h, dst_off, @as(usize, n_copy) * row_bytes);
        }
        blit.end();
        enc = cb.compute(.concurrent);
        enc_open = true;
    }

    // 2) 106 effective layers (prelude -> cycle 0 -> cycle 1 -> coda)
    const eff = c.effectiveLayers();
    var has_res = false;
    var fused_in_norm = false;
    for (0..eff) |slot_us| {
        const slot: u32 = @intCast(slot_us);
        const phys = c.slotToPhysical(slot);
        const lw = model.layers[phys];

        var qa_rot_pre: ?mtl.Buffer = null;
        var tap_op: ?TapOp = null;
        if (fused_in_norm) {
            qa_rot_pre = sc.h;
            if (taps) |tc| if (tc.indexOf(slot)) |ti| {
                tap_op = .{ .tc = tc, .ti = ti };
            };
            fused_in_norm = false;
        } else {
            if (c.regionBoundaryIndex(slot)) |region| {
                const gate: ?wt.LoopGateW = if (region < c.loop_cycles) model.loop_gates[region] else null;
                try k.encodeEnterRegion(enc, sc.h, sc.residual, sc.cycle_input, sc.beta, gate, rows, c.hidden, has_res, region > 0);
                enc.barrier();
                has_res = false;
            }

            try k.encodeAddRms(enc, sc.h, sc.residual, lw.in_norm, sc.x_norm, rows, c.hidden, c.eps, has_res);
            enc.barrier();
            if (taps) |tc| if (tc.indexOf(slot)) |ti| {
                try tc.encode(enc, sc.residual, rows, c.hidden, ti);
                enc.barrier();
            };
        }

        const fused_pn = try encodeAttention(model, k, state, sc, enc, slot, phys, lw.post_norm, rows, max_seq_pos, allow_nax, qa_rot_pre, tap_op);

        if (!fused_pn) {
            try k.encodeAddRms(enc, sc.h, sc.residual, lw.post_norm, sc.x_norm, rows, c.hidden, c.eps, true);
            enc.barrier();
        }

        switch (lw.mlp) {
            .dense => |dm| {
                try encodeDenseMlp(k, sc, enc, dm, sc.h, rows, allow_nax);
            },
            .moe => |mm| {
                const next_slot = slot + 1;
                const can_fuse_next = (next_slot < eff) and (c.regionBoundaryIndex(next_slot) == null) and
                    !allow_nax and rows <= 16 and c.hidden <= 8192;
                const nf: ?NextLayerFuse = if (can_fuse_next)
                    .{ .next_lw = model.layers[c.slotToPhysical(next_slot)], .eps = c.eps }
                else
                    null;
                const next_later = if (can_fuse_next) c.isLaterCycle(next_slot) else false;
                fused_in_norm = try runMoeFused(model, k, queue, sc, &cb, &enc, &enc_open, mm, phys, rows, allow_nax, nf, next_later);
            },
        }
        has_res = true;
    }

    // 3) Final boundary (if coda == 0) + final RMSNorm -> sc.x_norm
    if (c.firstCodaSlot() == eff) {
        try k.encodeEnterRegion(enc, sc.h, sc.residual, sc.cycle_input, sc.beta, null, rows, c.hidden, has_res, true);
        enc.barrier();
        has_res = false;
    }
    try k.encodeAddRms(enc, sc.h, sc.residual, model.norm, sc.x_norm, rows, c.hidden, c.eps, has_res);
    enc.barrier();
    if (taps) |tc| if (tc.indexOf(eff)) |ti| {
        try tc.encode(enc, sc.residual, rows, c.hidden, ti);
        enc.barrier();
    };

    // 4) Optional lm_head + GPU argmax (always scalar row-invariant)
    switch (logits_mode) {
        .none => {},
        .last_row => {
            const last_off: usize = @as(usize, rows - 1) * c.hidden * 2;
            try k.encodeLinearF32Ex(enc, sc.x_norm, last_off, sc.exl3_scratch, model.lm_head, sc.logits, 1, false);
            enc.barrier();
            try k.encodeArgmax(enc, sc.logits, sc.tokens, c.vocab, 1);
        },
        .all_rows => {
            try k.encodeLinearF32Ex(enc, sc.x_norm, 0, sc.exl3_scratch, model.lm_head, sc.logits, rows, false);
            enc.barrier();
            try k.encodeArgmax(enc, sc.logits, sc.tokens, c.vocab, rows);
        },
    }

    enc.end();
    enc_open = false;
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GlmLoopGpuFailed;
}

pub const StageProfile = struct {
    embed_norms_ms: f64 = 0,
    attn_ms: f64 = 0,
    dense_mlp_ms: f64 = 0,
    moe_ms: f64 = 0,
    lm_head_ms: f64 = 0,
    total_ms: f64 = 0,
    unsplit_ms: f64 = 0,
};

fn profNowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
}

/// Optional per-stage GPU profiler (gated by TF_GLM_LOOP_PROFILE=1 in check.zig; zero overhead normally).
pub fn profileRun(
    model: *wt.Model,
    k: *const kn.Kernels,
    queue: mtl.Queue,
    state: *st.State,
    sc: *rd.Scratch,
    metas: []const kn.RowMeta,
    ids: []const u32,
    logits_mode: LogitsMode,
    mode: PassMode,
) !StageProfile {
    const rows: u32 = @intCast(ids.len);
    if (rows == 0 or rows > sc.max_rows or rows > state.limits.max_rows or metas.len != rows) return error.InvalidForwardRows;
    if (logits_mode == .all_rows and rows > sc.logits_rows) return error.InvalidForwardRows;
    const c = &model.c;
    const allow_nax = (mode == .prefill);
    var max_seq_pos: u32 = 0;
    for (metas) |m| {
        if (m.slot >= state.limits.slots or m.seq_pos >= state.limits.max_ctx) return error.ContextFull;
        if (m.seq_pos > max_seq_pos) max_seq_pos = m.seq_pos;
    }
    @memcpy(sc.ids.slice(u32, rows), ids);
    @memcpy(sc.row_meta.slice(kn.RowMeta, rows), metas);

    var prof: StageProfile = .{};
    const t_all = profNowNs();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();

    const flush = struct {
        fn f(q: mtl.Queue, cb: *mtl.CommandBuffer, enc: *mtl.ComputeEncoder, open: *bool, acc_ms: *f64, t0: *i128) !void {
            if (open.*) {
                enc.end();
                open.* = false;
            }
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return error.GlmLoopGpuFailed;
            const now = profNowNs();
            acc_ms.* += @as(f64, @floatFromInt(now - t0.*)) * 1e-6;
            t0.* = now;
            cb.* = q.commandBufferUnretained();
            enc.* = cb.compute(.concurrent);
            open.* = true;
        }
    }.f;

    var cb = queue.commandBufferUnretained();
    var enc = cb.compute(.concurrent);
    var enc_open = true;
    errdefer if (enc_open) enc.end();
    var t0 = profNowNs();

    try k.encodeEmbed(enc, sc.ids, model.embed, sc.h, rows, c.hidden, c.vocab);
    try flush(queue, &cb, &enc, &enc_open, &prof.embed_norms_ms, &t0);

    const eff = c.effectiveLayers();
    var has_res = false;
    for (0..eff) |slot_us| {
        const slot: u32 = @intCast(slot_us);
        const phys = c.slotToPhysical(slot);
        const lw = model.layers[phys];

        if (c.regionBoundaryIndex(slot)) |region| {
            const gate: ?wt.LoopGateW = if (region < c.loop_cycles) model.loop_gates[region] else null;
            try k.encodeEnterRegion(enc, sc.h, sc.residual, sc.cycle_input, sc.beta, gate, rows, c.hidden, has_res, region > 0);
            enc.barrier();
            has_res = false;
        }
        try k.encodeAddRms(enc, sc.h, sc.residual, lw.in_norm, sc.x_norm, rows, c.hidden, c.eps, has_res);
        try flush(queue, &cb, &enc, &enc_open, &prof.embed_norms_ms, &t0);

        const fused_pn = try encodeAttention(model, k, state, sc, enc, slot, phys, lw.post_norm, rows, max_seq_pos, allow_nax, null, null);
        try flush(queue, &cb, &enc, &enc_open, &prof.attn_ms, &t0);

        if (!fused_pn) {
            try k.encodeAddRms(enc, sc.h, sc.residual, lw.post_norm, sc.x_norm, rows, c.hidden, c.eps, true);
            try flush(queue, &cb, &enc, &enc_open, &prof.embed_norms_ms, &t0);
        }

        switch (lw.mlp) {
            .dense => |dm| {
                try encodeDenseMlp(k, sc, enc, dm, sc.h, rows, allow_nax);
                try flush(queue, &cb, &enc, &enc_open, &prof.dense_mlp_ms, &t0);
            },
            .moe => |mm| {
                try runMoe(model, k, queue, sc, &cb, &enc, &enc_open, mm, phys, rows, allow_nax);
                try flush(queue, &cb, &enc, &enc_open, &prof.moe_ms, &t0);
            },
        }
        has_res = true;
    }

    if (c.firstCodaSlot() == eff) {
        try k.encodeEnterRegion(enc, sc.h, sc.residual, sc.cycle_input, sc.beta, null, rows, c.hidden, has_res, true);
        enc.barrier();
        has_res = false;
    }
    try k.encodeAddRms(enc, sc.h, sc.residual, model.norm, sc.x_norm, rows, c.hidden, c.eps, has_res);
    try flush(queue, &cb, &enc, &enc_open, &prof.embed_norms_ms, &t0);

    switch (logits_mode) {
        .none => {},
        .last_row => {
            const last_off: usize = @as(usize, rows - 1) * c.hidden * 2;
            try k.encodeLinearF32Ex(enc, sc.x_norm, last_off, sc.exl3_scratch, model.lm_head, sc.logits, 1, false);
            enc.barrier();
            try k.encodeArgmax(enc, sc.logits, sc.tokens, c.vocab, 1);
            try flush(queue, &cb, &enc, &enc_open, &prof.lm_head_ms, &t0);
        },
        .all_rows => {
            try k.encodeLinearF32Ex(enc, sc.x_norm, 0, sc.exl3_scratch, model.lm_head, sc.logits, rows, false);
            enc.barrier();
            try k.encodeArgmax(enc, sc.logits, sc.tokens, c.vocab, rows);
            try flush(queue, &cb, &enc, &enc_open, &prof.lm_head_ms, &t0);
        },
    }
    if (enc_open) {
        enc.end();
        enc_open = false;
    }
    cb.commit();
    cb.wait();
    prof.total_ms = @as(f64, @floatFromInt(profNowNs() - t_all)) * 1e-6;
    const t_un = profNowNs();
    try runWithTaps(model, k, queue, state, sc, metas, ids, logits_mode, null, mode, null);
    prof.unsplit_ms = @as(f64, @floatFromInt(profNowNs() - t_un)) * 1e-6;
    return prof;
}

/// Returns true when TF_GLM_LOOP_PROFILE is set to a non-zero truthy value.
pub fn profileEnvEnabled() bool {
    const raw = std.c.getenv("TF_GLM_LOOP_PROFILE") orelse return false;
    const s = std.mem.trim(u8, std.mem.sliceTo(raw, 0), " \t\r\n");
    if (s.len == 0) return false;
    return !(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off"));
}

pub fn profileEnvLevel() u32 {
    const raw = std.c.getenv("TF_GLM_LOOP_PROFILE") orelse return 0;
    const s = std.mem.trim(u8, std.mem.sliceTo(raw, 0), " \t\r\n");
    return std.fmt.parseInt(u32, s, 10) catch if (profileEnvEnabled()) 1 else 0;
}

/// Zero-CB-distortion single-CB-per-component real-weight profiler across all 106 layers (TF_GLM_LOOP_PROFILE=2).
pub fn profileDetailed(
    model: *wt.Model,
    k: *const kn.Kernels,
    queue: mtl.Queue,
    state: *st.State,
    sc: *rd.Scratch,
    metas: []const kn.RowMeta,
    ids: []const u32,
) !void {
    const rows: u32 = @intCast(ids.len);
    const c = &model.c;
    const eff = c.effectiveLayers();
    var max_seq_pos: u32 = 0;
    for (metas) |m| if (m.seq_pos > max_seq_pos) {
        max_seq_pos = m.seq_pos;
    };

    // Warmup + measure full unsplit median of 5 runs
    try runWithTaps(model, k, queue, state, sc, metas, ids, .all_rows, null, .decode, null);
    var unsplit_arr: [5]f64 = undefined;
    for (0..5) |it| {
        const t0 = profNowNs();
        try runWithTaps(model, k, queue, state, sc, metas, ids, .all_rows, null, .decode, null);
        unsplit_arr[it] = @as(f64, @floatFromInt(profNowNs() - t0)) * 1e-6;
    }
    std.mem.sort(f64, &unsplit_arr, {}, std.sort.asc(f64));
    const unsplit_med = unsplit_arr[2];

    @memcpy(sc.ids.slice(u32, rows), ids);
    @memcpy(sc.row_meta.slice(kn.RowMeta, rows), metas);

    // Measure average real active buckets/layer by running one pass with bucket inspection
    var total_buckets: u64 = 0;
    var moe_layers: u64 = 0;
    var saved_picks: [cfg.max_effective_layers][128]u32 = undefined;
    var saved_wts: [cfg.max_effective_layers][128]f32 = undefined;
    const slots: usize = @as(usize, rows) * c.topk;
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        var has_res = false;
        {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            try k.encodeEmbed(enc, sc.ids, model.embed, sc.h, rows, c.hidden, c.vocab);
            enc.end();
            cb.commit();
            cb.wait();
        }
        for (0..eff) |slot_us| {
            const slot: u32 = @intCast(slot_us);
            const phys = c.slotToPhysical(slot);
            const lw = model.layers[phys];
            const cb = queue.commandBufferUnretained();
            var cb_v = cb;
            var enc = cb_v.compute(.concurrent);
            var open = true;
            if (c.regionBoundaryIndex(slot)) |region| {
                const gate: ?wt.LoopGateW = if (region < c.loop_cycles) model.loop_gates[region] else null;
                try k.encodeEnterRegion(enc, sc.h, sc.residual, sc.cycle_input, sc.beta, gate, rows, c.hidden, has_res, region > 0);
                enc.barrier();
                has_res = false;
            }
            try k.encodeAddRms(enc, sc.h, sc.residual, lw.in_norm, sc.x_norm, rows, c.hidden, c.eps, has_res);
            enc.barrier();
            const fp = try encodeAttention(model, k, state, sc, enc, slot, phys, lw.post_norm, rows, max_seq_pos, false, null, null);
            if (!fp) {
                try k.encodeAddRms(enc, sc.h, sc.residual, lw.post_norm, sc.x_norm, rows, c.hidden, c.eps, true);
                enc.barrier();
            }
            switch (lw.mlp) {
                .dense => |dm| try encodeDenseMlp(k, sc, enc, dm, sc.h, rows, false),
                .moe => |mm| try runMoe(model, k, queue, sc, &cb_v, &enc, &open, mm, phys, rows, false),
            }
            if (open) enc.end();
            cb_v.commit();
            cb_v.wait();
            if (lw.mlp == .moe) {
                total_buckets += if (model.fitq2_experts != null) fq2_gl.readPlanBuckets(sc.exl3_scratch.?) else x3_gl.readPlanBuckets(sc.exl3_scratch.?);
                @memcpy(saved_picks[slot_us][0..slots], sc.moe_pick.slice(u32, slots));
                @memcpy(saved_wts[slot_us][0..slots], sc.moe_wts.slice(f32, slots));
                moe_layers += 1;
            }
            has_res = true;
        }
    }

    const avg_buckets = if (moe_layers > 0) @as(f64, @floatFromInt(total_buckets)) / @as(f64, @floatFromInt(moe_layers)) else 0.0;
    const kv_w = c.kv_lora + c.rope;
    const kv_mode = state.limits.kv_mode;

    if (model.fitq2_experts != null) {
        const fp = &k.fitq2.?;
        const fe = &model.fitq2_experts.?;
        const sb = sc.exl3_scratch.?;
        const FqCtx = struct {
            model: *wt.Model,
            k: *const kn.Kernels,
            state: *st.State,
            sc: *rd.Scratch,
            rows: u32,
            max_seq_pos: u32,
            fp: *const fq2_gl.Pipes,
            fe: *const fq2_gl.Experts,
            sb: mtl.Buffer,
        };
        const fq_ctx: FqCtx = .{ .model = model, .k = k, .state = state, .sc = sc, .rows = rows, .max_seq_pos = max_seq_pos, .fp = fp, .fe = fe, .sb = sb };
        const timeFq = struct {
            fn run(q: mtl.Queue, ctx: FqCtx, comptime body: fn (FqCtx, mtl.ComputeEncoder) anyerror!void) !f64 {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                var best: f64 = std.math.inf(f64);
                for (0..4) |rep| {
                    const t0 = profNowNs();
                    const cb = q.commandBufferUnretained();
                    const enc = cb.compute(.concurrent);
                    try body(ctx, enc);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (cb.failure() != null) return error.GlmLoopGpuFailed;
                    const dt = @as(f64, @floatFromInt(profNowNs() - t0)) * 1e-6;
                    if (rep >= 1 and dt < best) best = dt;
                }
                return best;
            }
        }.run;
        const attn_ms = try timeFq(queue, fq_ctx, struct {
            fn f(x: FqCtx, enc: mtl.ComputeEncoder) !void {
                for (0..x.model.c.effectiveLayers()) |s| {
                    const slot: u32 = @intCast(s);
                    const phys = x.model.c.slotToPhysical(slot);
                    _ = try encodeAttention(x.model, x.k, x.state, x.sc, enc, slot, phys, x.model.layers[phys].post_norm, x.rows, x.max_seq_pos, false, null, null);
                }
            }
        }.f);
        const lm_ms = try timeFq(queue, fq_ctx, struct {
            fn f(x: FqCtx, enc: mtl.ComputeEncoder) !void {
                try x.k.encodeLinearF32Ex(enc, x.sc.x_norm, 0, x.sc.exl3_scratch, x.model.lm_head, x.sc.logits, x.rows, false);
                enc.barrier();
                try x.k.encodeArgmax(enc, x.sc.logits, x.sc.tokens, x.model.c.vocab, x.rows);
            }
        }.f);
        std.debug.print("DETAILED_PROFILE_FITQ2 rows={d} seq_pos={d} unsplit_med={d:.2}ms (avg_buckets={d:.1}) | ATTN={d:.2}ms LM_HEAD={d:.2}ms\n", .{
            rows, max_seq_pos, unsplit_med, avg_buckets, attn_ms, lm_ms,
        });
        return;
    }

    const xp = &k.exl3.?;
    const np = &xp.nax.?;
    const nm = &xp.nax_moe.?;
    const xe = &model.exl3_experts.?;
    const sb = sc.exl3_scratch.?;

    const timeCb = struct {
        fn run(q: mtl.Queue, ctx: anytype, comptime body: fn (@TypeOf(ctx), mtl.ComputeEncoder) anyerror!void) !f64 {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            // 1 warmup + 3 timed, return min
            var best: f64 = std.math.inf(f64);
            for (0..4) |rep| {
                const t0 = profNowNs();
                const cb = q.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                try body(ctx, enc);
                enc.end();
                cb.commit();
                cb.wait();
                if (cb.failure() != null) return error.GlmLoopGpuFailed;
                const dt = @as(f64, @floatFromInt(profNowNs() - t0)) * 1e-6;
                if (rep >= 1 and dt < best) best = dt;
            }
            return best;
        }
    }.run;

    const Ctx = struct {
        model: *wt.Model,
        k: *const kn.Kernels,
        state: *st.State,
        sc: *rd.Scratch,
        rows: u32,
        max_seq_pos: u32,
        kv_w: u32,
        kv_mode: st.KvMode,
        xp: *const x3_gl.Pipes,
        np: *const x3_gl.x3_nax.Pipelines,
        nm: *const x3_gl.NaxMoePipes,
        xe: *const x3_gl.Experts,
        sb: mtl.Buffer,
        saved_picks: *const [cfg.max_effective_layers][128]u32,
        saved_wts: *const [cfg.max_effective_layers][128]f32,
        stage: x3_gl.MoeProfStage = .full,
    };
    const base_ctx: Ctx = .{
        .model = model,
        .k = k,
        .state = state,
        .sc = sc,
        .rows = rows,
        .max_seq_pos = max_seq_pos,
        .kv_w = kv_w,
        .kv_mode = kv_mode,
        .xp = xp,
        .np = np,
        .nm = nm,
        .xe = xe,
        .sb = sb,
        .saved_picks = &saved_picks,
        .saved_wts = &saved_wts,
    };

    const in_norm_ms = try timeCb(queue, base_ctx, struct {
        fn f(x: Ctx, enc: mtl.ComputeEncoder) !void {
            for (0..x.model.c.effectiveLayers()) |s| {
                const lw = x.model.layers[x.model.c.slotToPhysical(@intCast(s))];
                try x.k.encodeAddRms(enc, x.sc.h, x.sc.residual, lw.in_norm, x.sc.x_norm, x.rows, x.model.c.hidden, x.model.c.eps, true);
                enc.barrier();
            }
        }
    }.f);

    const attn_all_ms = try timeCb(queue, base_ctx, struct {
        fn f(x: Ctx, enc: mtl.ComputeEncoder) !void {
            for (0..x.model.c.effectiveLayers()) |s| {
                const slot: u32 = @intCast(s);
                const phys = x.model.c.slotToPhysical(slot);
                const lw = x.model.layers[phys];
                _ = try encodeAttention(x.model, x.k, x.state, x.sc, enc, slot, phys, lw.post_norm, x.rows, x.max_seq_pos, false, null, null);
            }
        }
    }.f);

    const qa_kva_ms = try timeCb(queue, base_ctx, struct {
        fn f(x: Ctx, enc: mtl.ComputeEncoder) !void {
            const cc = &x.model.c;
            for (0..cc.effectiveLayers()) |s| {
                const slot: u32 = @intCast(s);
                const phys = cc.slotToPhysical(slot);
                const lw = x.model.layers[phys];
                const is_later = cc.isLaterCycle(slot);
                const qa_m = lw.q_a.exl3.?;
                const qa_nr = lw.q_a.nax.?;
                const qb_m = lw.q_b.exl3.?;
                const rot_qa_b = x3_gl.align256(try x3_gl.x3.rotatedBytes(qa_m.k, x.rows));
                const rot_qb_b = x3_gl.align256(try x3_gl.x3.rotatedBytes(qb_m.k, x.rows));
                const qa_rot: x3_gl.View = .{ .buffer = x.sb, .offset = 0 };
                const qa_sums: x3_gl.View = .{ .buffer = x.sb, .offset = @max(rot_qa_b, rot_qb_b) };
                const qa_ks: u32 = if (x3_gl.denseSkPipe(x.nm, qa_m) != null)
                    (if (qa_m.n <= 2048 and qa_m.k >= 6144) @as(u32, 4) else if (qa_m.n <= 6144) @as(u32, 2) else @as(u32, 1))
                else
                    1;
                const need_scores = (x.max_seq_pos + 1) > cc.i_topk;
                const did_kv4 = if (lw.kv_a.s != null)
                    try x.k.encodeLinearMxfp8Sk4M8(enc, x.sc.x_norm, lw.kv_a, x.sc.sk_partial, 0, x.rows, 4)
                else
                    try x.k.encodeLinearBf16Sk4M8(enc, x.sc.x_norm, lw.kv_a.w, lw.kv_a.in_dim, lw.kv_a.out_dim, x.sc.sk_partial, 0, x.rows, 4);
                if (!did_kv4) try x.k.encodeLinear(enc, x.sc.x_norm, lw.kv_a, x.sc.kv_a, x.rows, false);
                x3_gl.encodeRotInBf16(x.nm, enc, qa_m, .{ .buffer = x.sc.x_norm, .offset = 0 }, qa_rot, x.rows);
                enc.barrier();
                if (qa_ks > 1) {
                    _ = x3_gl.encodeDenseSk(x.nm, enc, qa_m, qa_nr, qa_rot, qa_sums, x.rows, qa_ks);
                } else {
                    try x.np.encodeMatmul(enc, qa_m, qa_nr.kind, qa_nr.buf, qa_nr.off, qa_rot, qa_sums, x.rows);
                }
                enc.barrier();
                x3_gl.encodeRotOutRmsRotInSk(x.nm, enc, qa_m, qb_m, lw.q_a_norm.buf, lw.q_a_norm.off, qa_sums, x.sc.q_a_norm, qa_rot, x.rows, cc.eps, !is_later and lw.indexer != null and need_scores, qa_ks);
                enc.barrier();
            }
        }
    }.f);

    const qb_ms = try timeCb(queue, base_ctx, struct {
        fn f(x: Ctx, enc: mtl.ComputeEncoder) !void {
            const cc = &x.model.c;
            for (0..cc.effectiveLayers()) |s| {
                const lw = x.model.layers[cc.slotToPhysical(@intCast(s))];
                const qb_m = lw.q_b.exl3.?;
                const qb_nr = lw.q_b.nax.?;
                const rot_qb_b = x3_gl.align256(try x3_gl.x3.rotatedBytes(qb_m.k, x.rows));
                const qb_rot: x3_gl.View = .{ .buffer = x.sb, .offset = 0 };
                const qb_sums: x3_gl.View = .{ .buffer = x.sb, .offset = rot_qb_b };
                if (!x3_gl.encodeDenseSk(x.nm, enc, qb_m, qb_nr, qb_rot, qb_sums, x.rows, 1)) {
                    try x.np.encodeMatmul(enc, qb_m, qb_nr.kind, qb_nr.buf, qb_nr.off, qb_rot, qb_sums, x.rows);
                }
                enc.barrier();
                x3_gl.encodeRotOutBf16(x.nm, enc, qb_m, qb_sums, x.sc.q_b, x.rows);
                enc.barrier();
            }
        }
    }.f);

    const idx_ms = try timeCb(queue, base_ctx, struct {
        fn f(x: Ctx, enc: mtl.ComputeEncoder) !void {
            const cc = &x.model.c;
            for (0..cc.effectiveLayers()) |s| {
                const slot: u32 = @intCast(s);
                if (cc.isLaterCycle(slot)) continue;
                const phys = cc.slotToPhysical(slot);
                const lw = x.model.layers[phys];
                if (lw.indexer) |ix| {
                    try encodeIndexFull(x.model, x.k, x.state, x.sc, enc, ix, phys, x.sc.topk_banks[x.sc.anchor_bank[slot]], x.rows, x.max_seq_pos, false);
                }
            }
        }
    }.f);

    const qabs_ms = try timeCb(queue, base_ctx, struct {
        fn f(x: Ctx, enc: mtl.ComputeEncoder) !void {
            const cc = &x.model.c;
            for (0..cc.effectiveLayers()) |s| {
                const slot: u32 = @intCast(s);
                const phys = cc.slotToPhysical(slot);
                const lw = x.model.layers[phys];
                const is_later = cc.isLaterCycle(slot);
                const ma: kn.MlaArgs = .{
                    .rows = x.rows,
                    .heads = cc.heads,
                    .nope = cc.nope,
                    .rope = cc.rope,
                    .v_dim = cc.v_dim,
                    .kv_lora = cc.kv_lora,
                    .kv_width = x.kv_w,
                    .kvb_scale_cols = if (lw.kv_b.s != null) cc.kv_lora / 32 else 0,
                    .max_ctx = x.state.limits.max_ctx,
                    .swa_window = cc.loop_swa_window,
                    .topk = cc.i_topk,
                    .is_dual = @intFromBool(is_later),
                    .is_swa_store = @intFromBool(is_later),
                    .eps = cc.eps,
                    .scale = cc.attnScale(),
                    .swa_cap = st.State.swaCap(cc.*, x.state.limits),
                };
                encodeQAbsorb(x.model, x.k, x.sc, enc, lw, ma, x.rows, false);
                enc.barrier();
            }
        }
    }.f);

    const attend_ms = try timeCb(queue, base_ctx, struct {
        fn f(x: Ctx, enc: mtl.ComputeEncoder) !void {
            const cc = &x.model.c;
            for (0..cc.effectiveLayers()) |s| {
                const slot: u32 = @intCast(s);
                const phys = cc.slotToPhysical(slot);
                const is_later = cc.isLaterCycle(slot);
                const cache_a = x.state.full_kv[phys];
                const cache_b = if (cc.laterCycleIdx(slot)) |lc| x.state.swa_kv[lc] else cache_a;
                const topk_bank = x.sc.topk_banks[x.sc.anchor_bank[slot]];
                const ma: kn.MlaArgs = .{
                    .rows = x.rows,
                    .heads = cc.heads,
                    .nope = cc.nope,
                    .rope = cc.rope,
                    .v_dim = cc.v_dim,
                    .kv_lora = cc.kv_lora,
                    .kv_width = x.kv_w,
                    .kvb_scale_cols = 0,
                    .max_ctx = x.state.limits.max_ctx,
                    .swa_window = cc.loop_swa_window,
                    .topk = cc.i_topk,
                    .is_dual = @intFromBool(is_later),
                    .is_swa_store = @intFromBool(is_later),
                    .eps = cc.eps,
                    .scale = cc.attnScale(),
                    .swa_cap = st.State.swaCap(cc.*, x.state.limits),
                };
                if (x.k.nax_mla_attend_sk_m32_bf != null and x.k.nax_mla_attend_direct_m32_bf != null) {
                    const max_na = @min(x.max_seq_pos + 1, cc.i_topk);
                    const max_nb = if (is_later) @min(x.max_seq_pos + 1, cc.loop_swa_window) else 0;
                    const sk_cap: usize = if (x.k.nax_mla_attend_sk8_m32_bf != null) 8 else 16;
                    const max_sp: u32 = @intCast(@max(@as(usize, 1), @min(sk_cap, ceilDiv(max_na + max_nb, 64))));
                    if (max_sp == 1) {
                        if (x.k.nax_mla_attend_direct_m32_d2_bf) |p_d2| {
                            enc.setPipeline(p_d2);
                            enc.setBuffer(x.sc.q_lat, 0, 0);
                            enc.setBuffer(x.sc.q_rope, 0, 1);
                            enc.setBuffer(x.sc.row_meta, 0, 2);
                            enc.setBuffer(topk_bank.indices, 0, 3);
                            enc.setBuffer(topk_bank.nkeys, 0, 4);
                            enc.setBuffer(cache_a, 0, 5);
                            enc.setBuffer(cache_b, 0, 6);
                            enc.setBuffer(x.sc.o_lat, 0, 7);
                            enc.setValue(ma, 8);
                            enc.dispatchGroups(.{ .width = ceilDiv(cc.heads, 32) * 2, .height = x.rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        } else {
                            enc.setPipeline(x.k.nax_mla_attend_direct_m32_bf.?);
                            enc.setBuffer(x.sc.q_lat, 0, 0);
                            enc.setBuffer(x.sc.q_rope, 0, 1);
                            enc.setBuffer(x.sc.row_meta, 0, 2);
                            enc.setBuffer(topk_bank.indices, 0, 3);
                            enc.setBuffer(topk_bank.nkeys, 0, 4);
                            enc.setBuffer(cache_a, 0, 5);
                            enc.setBuffer(cache_b, 0, 6);
                            enc.setBuffer(x.sc.o_lat, 0, 7);
                            enc.setValue(ma, 8);
                            enc.dispatchGroups(.{ .width = ceilDiv(cc.heads, 32), .height = x.rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        }
                    } else {
                        enc.setPipeline(x.k.nax_mla_attend_sk8_m32_bf orelse x.k.nax_mla_attend_sk_m32_bf.?);
                        enc.setBuffer(x.sc.q_lat, 0, 0);
                        enc.setBuffer(x.sc.q_rope, 0, 1);
                        enc.setBuffer(x.sc.row_meta, 0, 2);
                        enc.setBuffer(topk_bank.indices, 0, 3);
                        enc.setBuffer(topk_bank.nkeys, 0, 4);
                        enc.setBuffer(cache_a, 0, 5);
                        enc.setBuffer(cache_b, 0, 6);
                        enc.setBuffer(x.sc.mla_partial, 0, 7);
                        enc.setValue(ma, 8);
                        enc.dispatchGroups(.{ .width = ceilDiv(cc.heads, 32), .height = max_sp, .depth = x.rows }, .{ .width = 256, .height = 1, .depth = 1 });
                    }
                    enc.barrier();
                } else {
                    enc.setPipeline(x.k.mla_attend);
                    enc.setBuffer(x.sc.q_lat, 0, 0);
                    enc.setBuffer(x.sc.q_rope, 0, 1);
                    enc.setBuffer(x.sc.row_meta, 0, 2);
                    enc.setBuffer(topk_bank.indices, 0, 3);
                    enc.setBuffer(topk_bank.nkeys, 0, 4);
                    enc.setBuffer(cache_a, 0, 5);
                    enc.setBuffer(cache_b, 0, 6);
                    enc.setBuffer(x.sc.mla_partial, 0, 7);
                    enc.setValue(ma, 8);
                    enc.dispatchGroups(.{ .width = ceilDiv(cc.heads, 4), .height = if (is_later) 17 else 16, .depth = x.rows }, .{ .width = 128, .height = 1, .depth = 1 });
                    enc.barrier();
                }
            }
        }
    }.f);

    const merge_ms = try timeCb(queue, base_ctx, struct {
        fn f(x: Ctx, enc: mtl.ComputeEncoder) !void {
            const cc = &x.model.c;
            for (0..cc.effectiveLayers()) |s| {
                const slot: u32 = @intCast(s);
                const is_later = cc.isLaterCycle(slot);
                const ma: kn.MlaArgs = .{
                    .rows = x.rows,
                    .heads = cc.heads,
                    .nope = cc.nope,
                    .rope = cc.rope,
                    .v_dim = cc.v_dim,
                    .kv_lora = cc.kv_lora,
                    .kv_width = x.kv_w,
                    .kvb_scale_cols = 0,
                    .max_ctx = x.state.limits.max_ctx,
                    .swa_window = cc.loop_swa_window,
                    .topk = cc.i_topk,
                    .is_dual = @intFromBool(is_later),
                    .is_swa_store = @intFromBool(is_later),
                    .eps = cc.eps,
                    .scale = cc.attnScale(),
                    .swa_cap = st.State.swaCap(cc.*, x.state.limits),
                };
                const max_na = @min(x.max_seq_pos + 1, cc.i_topk);
                const max_nb = if (is_later) @min(x.max_seq_pos + 1, cc.loop_swa_window) else 0;
                const sk_cap: usize = if (x.k.nax_mla_attend_sk8_m32_bf != null) 8 else 16;
                const max_sp: u32 = @intCast(@max(@as(usize, 1), @min(sk_cap, ceilDiv(max_na + max_nb, 64))));
                if (max_sp > 1) {
                    enc.setPipeline(x.k.mla_merge_sk);
                    enc.setBuffer(x.sc.mla_partial, 0, 0);
                    enc.setBuffer(x.sc.o_lat, 0, 1);
                    enc.setValue(ma, 2);
                    enc.setValue(max_sp, 3);
                    enc.dispatchGroups(.{ .width = cc.heads, .height = x.rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    enc.barrier();
                }
            }
        }
    }.f);

    const vup_ms = try timeCb(queue, base_ctx, struct {
        fn f(x: Ctx, enc: mtl.ComputeEncoder) !void {
            const cc = &x.model.c;
            for (0..cc.effectiveLayers()) |s| {
                const slot: u32 = @intCast(s);
                const phys = cc.slotToPhysical(slot);
                const lw = x.model.layers[phys];
                const is_later = cc.isLaterCycle(slot);
                const ma: kn.MlaArgs = .{
                    .rows = x.rows,
                    .heads = cc.heads,
                    .nope = cc.nope,
                    .rope = cc.rope,
                    .v_dim = cc.v_dim,
                    .kv_lora = cc.kv_lora,
                    .kv_width = x.kv_w,
                    .kvb_scale_cols = if (lw.kv_b.s != null) cc.kv_lora / 32 else 0,
                    .max_ctx = x.state.limits.max_ctx,
                    .swa_window = cc.loop_swa_window,
                    .topk = cc.i_topk,
                    .is_dual = @intFromBool(is_later),
                    .is_swa_store = @intFromBool(is_later),
                    .eps = cc.eps,
                    .scale = cc.attnScale(),
                    .swa_cap = st.State.swaCap(cc.*, x.state.limits),
                };
                if (lw.kv_b.s != null and cc.v_dim == 128 and cc.kv_lora == 512 and x.k.nax_mla_v_up_mx_m8_rot_sk2 != null) {
                    const op_m = lw.o_proj.exl3.?;
                    const su_mode: u32 = @intFromBool(op_m.suh_format == .packed_signs);
                    enc.setPipeline(x.k.nax_mla_v_up_mx_m8_rot_sk2.?);
                    enc.setBuffer(x.sc.o_lat, 0, 0);
                    enc.setBuffer(lw.kv_b.w.buf, lw.kv_b.w.off, 1);
                    enc.setBuffer(lw.kv_b.s.?.buf, lw.kv_b.s.?.off, 2);
                    enc.setBuffer(op_m.suh.buffer, op_m.suh.offset, 3);
                    enc.setBuffer(x.sb, 0, 4);
                    enc.setValue(ma, 5);
                    enc.setValue(su_mode, 6);
                    enc.dispatchGroups(.{ .width = cc.heads, .height = ceilDiv(x.rows, 8), .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                } else {
                    encodeVUp(x.model, x.k, x.sc, enc, lw, ma, x.rows, false);
                }
                enc.barrier();
            }
        }
    }.f);

    const oproj_ms = try timeCb(queue, base_ctx, struct {
        fn f(x: Ctx, enc: mtl.ComputeEncoder) !void {
            const cc = &x.model.c;
            for (0..cc.effectiveLayers()) |s| {
                const lw = x.model.layers[cc.slotToPhysical(@intCast(s))];
                const op_m = lw.o_proj.exl3.?;
                const op_nr = lw.o_proj.nax.?;
                const op_ks: u32 = if (x3_gl.denseSkPipe(x.nm, op_m) != null) 2 else 1;
                const rot_o_b = x3_gl.align256(try x3_gl.x3.rotatedBytes(op_m.k, x.rows));
                const o_rot: x3_gl.View = .{ .buffer = x.sb, .offset = 0 };
                const o_sums: x3_gl.View = .{ .buffer = x.sb, .offset = rot_o_b };
                if (lw.kv_b.s == null or x.k.nax_mla_v_up_mx_m8_rot_sk2 == null) {
                    x3_gl.encodeRotInBf16(x.nm, enc, op_m, .{ .buffer = x.sc.o_v, .offset = 0 }, o_rot, x.rows);
                    enc.barrier();
                }
                if (op_ks > 1) {
                    _ = x3_gl.encodeDenseSk(x.nm, enc, op_m, op_nr, o_rot, o_sums, x.rows, op_ks);
                } else {
                    try x.np.encodeMatmul(enc, op_m, op_nr.kind, op_nr.buf, op_nr.off, o_rot, o_sums, x.rows);
                }
                enc.barrier();
                x3_gl.encodeRotOutAddRms2Pass(x.nm, enc, op_m, o_sums, x.sc.residual, lw.post_norm.buf, lw.post_norm.off, x.sc.x_norm, o_rot, x.rows, cc.eps, op_ks);
                enc.barrier();
            }
        }
    }.f);

    // Measure MoE stages using real saved picks per layer (populate bucket_plan before routed stages)
    // Build a small host-visible buffer containing all 103 layers' picks to avoid copying on CPU mid-CB.
    const moe_all_ms = try timeCb(queue, base_ctx, struct {
        fn f(x: Ctx, enc: mtl.ComputeEncoder) !void {
            const cc = &x.model.c;
            for (0..cc.effectiveLayers()) |s| {
                const phys = cc.slotToPhysical(@intCast(s));
                const lw = x.model.layers[phys];
                if (lw.mlp == .moe) {
                    const mm = lw.mlp.moe;
                    try x3_gl.encodeMoe(x.xp, enc, x.k, x.xe, phys, mm.router_w, mm.router_bias, mm.shared, x.sc.x_norm, x.sc.moe_logits, x.sc.moe_pick, x.sc.moe_wts, x.sc.mlp_g, x.sc.mlp_u, x.sc.mlp_act, x.sc.mlp_shared, x.sc.moe_act, x.sc.moe_routed, x.sc.h, x.sb, x.rows, cc, false);
                    enc.barrier();
                }
            }
        }
    }.f);

    const timeMoeStage = struct {
        fn run(q: mtl.Queue, ctx_in: Ctx, stg: x3_gl.MoeProfStage, prep_plan: bool) !f64 {
            var cx = ctx_in;
            cx.stage = stg;
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            // Make a device buffer with all saved picks [eff, 128]
            // Note: we can just use sc.moe_pick with saved_picks[0] OR run router_bucket once for each layer!
            // Actually running with real layer activations: use saved_picks[slot] via a tiny staging buffer? No,
            // even better: pass prep_plan to run route_bucket per layer and subtract router_bucket_ms!
            _ = prep_plan;
            var best: f64 = std.math.inf(f64);
            for (0..4) |rep| {
                const t0 = profNowNs();
                const cb = q.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                const cc = &cx.model.c;
                for (0..cc.effectiveLayers()) |s| {
                    const phys = cc.slotToPhysical(@intCast(s));
                    const lw = cx.model.layers[phys];
                    if (lw.mlp == .moe) {
                        const mm = lw.mlp.moe;
                        try x3_gl.encodeMoeNaxStage(cx.xp, cx.nm, enc, cx.k, cx.xe.layers[phys], mm.router_w, mm.router_bias, mm.shared, cx.sc.x_norm, cx.sc.moe_logits, cx.sc.moe_pick, cx.sc.moe_wts, cx.sc.mlp_shared, cx.sc.h, cx.sb, cx.rows, cc, cx.stage);
                    }
                }
                enc.end();
                cb.commit();
                cb.wait();
                if (cb.failure() != null) return error.GlmLoopGpuFailed;
                const dt = @as(f64, @floatFromInt(profNowNs() - t0)) * 1e-6;
                if (rep >= 1 and dt < best) best = dt;
            }
            return best;
        }
    }.run;

    // Seed sc.moe_pick and scratch plan with a representative layer (layer 40) that matches avg_buckets
    var best_s: usize = 3;
    var best_diff: f64 = 1e9;
    for (0..eff) |s| {
        const phys = c.slotToPhysical(@intCast(s));
        if (model.layers[phys].mlp != .moe) continue;
        // Count unique in saved_picks[s]
        var seen: [256]bool = @splat(false);
        var uniq: u32 = 0;
        for (saved_picks[s][0..slots]) |e| {
            if (e < 256 and !seen[e]) {
                seen[e] = true;
                uniq += 1;
            }
        }
        const diff = @abs(@as(f64, @floatFromInt(uniq)) - avg_buckets);
        if (diff < best_diff) {
            best_diff = diff;
            best_s = s;
        }
    }
    @memcpy(sc.moe_pick.slice(u32, slots), saved_picks[best_s][0..slots]);
    @memcpy(sc.moe_wts.slice(f32, slots), saved_wts[best_s][0..slots]);
    // Run bucket_plan once for best_s so lay.plan has real buckets matching avg_buckets
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        const phys = c.slotToPhysical(@intCast(best_s));
        const ml = xe.layers[phys];
        const lay_slots: usize = slots;
        const plan_args: x3_gl.NaxMoeArgs = .{
            .rows = rows,
            .hidden = c.hidden,
            .moe_inter = c.moe_inter,
            .num_experts = ml.count,
            .top_k = c.topk,
            .bmax = 8,
            .has_shared = 1,
            .routed_scale = c.routed_scale,
        };
        const plan_b = x3_gl.align256(@sizeOf(x3_gl.NaxPlan));
        const pair_b = x3_gl.align256(lay_slots * 4);
        enc.setPipeline(nm.bucket_plan);
        enc.setBuffer(sc.moe_pick, 0, 0);
        enc.setBuffer(ml.gateView().buffer, ml.gateView().offset, 1);
        enc.setBuffer(ml.upView().buffer, ml.upView().offset, 2);
        enc.setBuffer(ml.downView().buffer, ml.downView().offset, 3);
        enc.setBuffer(sb, 0, 4);
        enc.setBuffer(sb, plan_b, 5);
        enc.setBuffer(sb, plan_b + pair_b, 6);
        enc.setValue(plan_args, 7);
        enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
        enc.end();
        cb.commit();
        cb.wait();
    }
    const seed_buckets = x3_gl.readPlanBuckets(sb);

    const router_ms = try timeMoeStage(queue, base_ctx, .router_bucket, false);
    const shared_ms = try timeMoeStage(queue, base_ctx, .shared_only, false);
    // Re-seed plan with best_s before routed stages (router_bucket overwrote lay.plan)
    {
        @memcpy(sc.moe_pick.slice(u32, slots), saved_picks[best_s][0..slots]);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        const phys = c.slotToPhysical(@intCast(best_s));
        const ml = xe.layers[phys];
        const plan_args: x3_gl.NaxMoeArgs = .{
            .rows = rows,
            .hidden = c.hidden,
            .moe_inter = c.moe_inter,
            .num_experts = ml.count,
            .top_k = c.topk,
            .bmax = 8,
            .has_shared = 1,
            .routed_scale = c.routed_scale,
        };
        const plan_b = x3_gl.align256(@sizeOf(x3_gl.NaxPlan));
        const pair_b = x3_gl.align256(slots * 4);
        enc.setPipeline(nm.bucket_plan);
        enc.setBuffer(sc.moe_pick, 0, 0);
        enc.setBuffer(ml.gateView().buffer, ml.gateView().offset, 1);
        enc.setBuffer(ml.upView().buffer, ml.upView().offset, 2);
        enc.setBuffer(ml.downView().buffer, ml.downView().offset, 3);
        enc.setBuffer(sb, 0, 4);
        enc.setBuffer(sb, plan_b, 5);
        enc.setBuffer(sb, plan_b + pair_b, 6);
        enc.setValue(plan_args, 7);
        enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
        enc.end();
        cb.commit();
        cb.wait();
    }
    const rot_in_gu_ms = try timeMoeStage(queue, base_ctx, .rot_in_gu, false);
    const routed_gu_ms = try timeMoeStage(queue, base_ctx, .routed_gu, false);
    const swiglu_ms = try timeMoeStage(queue, base_ctx, .swiglu_rot, false);
    const routed_dn_ms = try timeMoeStage(queue, base_ctx, .routed_down, false);
    const combine_ms = try timeMoeStage(queue, base_ctx, .combine, false);

    const lm_ms = try timeCb(queue, base_ctx, struct {
        fn f(x: Ctx, enc: mtl.ComputeEncoder) !void {
            try x.k.encodeLinearF32Ex(enc, x.sc.x_norm, 0, x.sc.exl3_scratch, x.model.lm_head, x.sc.logits, x.rows, false);
            enc.barrier();
            try x.k.encodeArgmax(enc, x.sc.logits, x.sc.tokens, x.model.c.vocab, x.rows);
        }
    }.f);

    const gu_gb = @as(f64, @floatFromInt(moe_layers)) * @as(f64, @floatFromInt(seed_buckets)) * 2.0 * @as(f64, @floatFromInt(c.hidden)) * @as(f64, @floatFromInt(c.moe_inter)) * 2.5 / 8.0 / 1e9;
    const dn_gb = gu_gb * 0.5;
    std.debug.print(
        \\DETAILED_PROFILE rows={d} seq_pos={d} unsplit_med={d:.2}ms (avg_buckets={d:.1} seed_buckets={d})
        \\  ATTN_ALL={d:.2}ms | in_norm={d:.2} qa_kva={d:.2} qb={d:.2} idx21={d:.2} q_abs={d:.2} attend={d:.2} merge={d:.2} v_up={d:.2} o_proj={d:.2}
        \\  MOE_ALL={d:.2}ms  | router_bkt={d:.2} shared={d:.2} rot_gu={d:.2} routed_gu={d:.2} ({d:.0}GB/s) swiglu={d:.2} routed_dn={d:.2} ({d:.0}GB/s) combine={d:.2}
        \\  LM_HEAD={d:.2}ms  | sum(in_norm+attn+moe+lm)={d:.2}ms
        \\
    , .{
        rows,                         max_seq_pos,                                   unsplit_med,  avg_buckets,                  seed_buckets,
        attn_all_ms,                  in_norm_ms,                                    qa_kva_ms,    qb_ms,                        idx_ms,
        qabs_ms,                      attend_ms,                                     merge_ms,     vup_ms,                       oproj_ms,
        moe_all_ms,                   router_ms,                                     shared_ms,    rot_in_gu_ms,                 routed_gu_ms,
        gu_gb / (routed_gu_ms / 1e3), swiglu_ms,                                     routed_dn_ms, dn_gb / (routed_dn_ms / 1e3), combine_ms,
        lm_ms,                        in_norm_ms + attn_all_ms + moe_all_ms + lm_ms,
    });
}

/// Real-weight prefill profiler across all 106 effective layers (breakdown of dense, indexer, MLA, and MoE).
pub fn profilePrefill(
    model: *wt.Model,
    k: *const kn.Kernels,
    queue: mtl.Queue,
    state: *st.State,
    sc: *rd.Scratch,
    metas: []const kn.RowMeta,
    ids: []const u32,
) !void {
    const rows: u32 = @intCast(ids.len);
    const c = &model.c;
    const eff = c.effectiveLayers();
    var max_seq_pos: u32 = 0;
    for (metas) |m| if (m.seq_pos > max_seq_pos) {
        max_seq_pos = m.seq_pos;
    };

    // Warmup + unsplit timing (2 reps, min)
    try runWithTaps(model, k, queue, state, sc, metas, ids, .none, null, .prefill, null);
    var unsplit_ms: f64 = std.math.inf(f64);
    for (0..2) |_| {
        const t0 = profNowNs();
        try runWithTaps(model, k, queue, state, sc, metas, ids, .none, null, .prefill, null);
        const dt = @as(f64, @floatFromInt(profNowNs() - t0)) * 1e-6;
        if (dt < unsplit_ms) unsplit_ms = dt;
    }

    const prof = try profileRun(model, k, queue, state, sc, metas, ids, .none, .prefill);

    // Sub-breakdown of attention (qa/kva, idx_proj+prep, idx_scores, idx_topk, qb, q_abs, attend, v_up, o_proj)
    @memcpy(sc.ids.slice(u32, rows), ids);
    @memcpy(sc.row_meta.slice(kn.RowMeta, rows), metas);
    const PCtx = struct {
        model: *wt.Model,
        k: *const kn.Kernels,
        state: *st.State,
        sc: *rd.Scratch,
        rows: u32,
        max_seq_pos: u32,
        eff: u32,
    };
    const pctx: PCtx = .{ .model = model, .k = k, .state = state, .sc = sc, .rows = rows, .max_seq_pos = max_seq_pos, .eff = eff };
    const timeOne = struct {
        fn run(q: mtl.Queue, x: PCtx, comptime body: fn (PCtx, mtl.ComputeEncoder) anyerror!void) !f64 {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            var best: f64 = std.math.inf(f64);
            for (0..2) |_| {
                const t0 = profNowNs();
                const cb = q.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                try body(x, enc);
                enc.end();
                cb.commit();
                cb.wait();
                if (cb.failure() != null) return error.GlmLoopGpuFailed;
                const dt = @as(f64, @floatFromInt(profNowNs() - t0)) * 1e-6;
                if (dt < best) best = dt;
            }
            return best;
        }
    }.run;

    const qa_kva_ms = try timeOne(queue, pctx, struct {
        fn f(x: PCtx, enc: mtl.ComputeEncoder) !void {
            for (0..x.eff) |s| {
                const lw = x.model.layers[x.model.c.slotToPhysical(@intCast(s))];
                try x.k.encodeLinear(enc, x.sc.x_norm, lw.kv_a, x.sc.kv_a, x.rows, true);
                try x.k.encodeLinearEx(enc, x.sc.x_norm, x.sc.exl3_scratch, lw.q_a, x.sc.q_a, x.rows, true);
                enc.barrier();
            }
        }
    }.f);
    const qb_ms = try timeOne(queue, pctx, struct {
        fn f(x: PCtx, enc: mtl.ComputeEncoder) !void {
            for (0..x.eff) |s| {
                const lw = x.model.layers[x.model.c.slotToPhysical(@intCast(s))];
                try x.k.encodeLinearEx(enc, x.sc.q_a_norm, x.sc.exl3_scratch, lw.q_b, x.sc.q_b, x.rows, true);
                enc.barrier();
            }
        }
    }.f);
    const idx_proj_ms = try timeOne(queue, pctx, struct {
        fn f(x: PCtx, enc: mtl.ComputeEncoder) !void {
            const cc = &x.model.c;
            const total_keys = x.max_seq_pos + 1;
            const need_scores = total_keys > cc.i_topk;
            for (0..x.eff) |s| {
                const slot: u32 = @intCast(s);
                if (cc.isLaterCycle(slot)) continue;
                const phys = cc.slotToPhysical(slot);
                const ix = x.model.layers[phys].indexer orelse continue;
                if (need_scores) {
                    try x.k.encodeLinearEx(enc, x.sc.q_a_norm, x.sc.exl3_scratch, ix.wq_b, x.sc.idx_wqb, x.rows, true);
                }
                try x.k.encodeLinearEx(enc, x.sc.x_norm, x.sc.exl3_scratch, ix.wk, x.sc.idx_wk, x.rows, true);
                if (need_scores) {
                    try x.k.encodeLinearBf16F32(enc, x.sc.x_norm, 0, ix.weights_proj, x.sc.idx_wts, x.rows, cc.hidden, cc.i_heads, true);
                }
                enc.barrier();
            }
        }
    }.f);
    const idx_score_ms = try timeOne(queue, pctx, struct {
        fn f(x: PCtx, enc: mtl.ComputeEncoder) !void {
            const cc = &x.model.c;
            const total_keys = x.max_seq_pos + 1;
            if (total_keys <= cc.i_topk) return;
            const kv_mode = x.state.limits.kv_mode;
            const score_stride: u32 = @max(x.sc.max_ctx, 256);
            var iargs: kn.IndexArgs = .{
                .rows = x.rows,
                .ih = cc.i_heads,
                .id = cc.i_dim,
                .rope = cc.rope,
                .topk = cc.i_topk,
                .max_ctx = x.state.limits.max_ctx,
                .score_stride = score_stride,
                .row_offset = 0,
                .eps = 1e-6,
                .key_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(cc.i_dim))),
                .head_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(cc.i_heads))),
            };
            const use_off = (kv_mode != .bf16) or (x.rows > x.sc.score_rows);
            const nax_idx_pipe: ?mtl.Pipeline = if (x.k.use_nax and kv_mode == .bf16 and x.rows >= 16 and cc.i_dim == 128)
                (if (cc.i_heads == 32) x.k.nax_index_scores_h32_bf else if (cc.i_heads == 64) x.k.nax_index_scores_h64_bf else null)
            else
                null;
            for (0..x.eff) |s| {
                const slot: u32 = @intCast(s);
                if (cc.isLaterCycle(slot)) continue;
                const phys = cc.slotToPhysical(slot);
                if (x.model.layers[phys].indexer == null) continue;
                const idx_kv = x.state.index_kv[cc.fullIndexerBank(phys).?];
                var r_off: u32 = 0;
                while (r_off < x.rows) {
                    const chunk = @min(x.sc.score_rows, x.rows - r_off);
                    iargs.rows = chunk;
                    iargs.row_offset = r_off;
                    if (nax_idx_pipe) |p_nax| {
                        enc.setPipeline(p_nax);
                        enc.setBuffer(x.sc.idx_q, 0, 0);
                        enc.setBuffer(x.sc.idx_wts, 0, 1);
                        enc.setBuffer(idx_kv, 0, 2);
                        enc.setBuffer(x.sc.row_meta, 0, 3);
                        enc.setBuffer(x.sc.idx_scores, 0, 4);
                        enc.setValue(iargs, 5);
                        enc.dispatchGroups(.{ .width = ceilDiv(total_keys, 1024), .height = ceilDiv(chunk, 4), .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    } else {
                        enc.setPipeline(if (kv_mode != .bf16) x.k.index_scores_q8 else if (use_off) x.k.index_scores_bf16_off else x.k.index_scores);
                        enc.setBuffer(x.sc.idx_q, 0, 0);
                        enc.setBuffer(x.sc.idx_wts, 0, 1);
                        enc.setBuffer(idx_kv, 0, 2);
                        enc.setBuffer(x.sc.row_meta, 0, 3);
                        enc.setBuffer(x.sc.idx_scores, 0, 4);
                        enc.setValue(iargs, 5);
                        enc.dispatchGroups(.{ .width = ceilDiv(total_keys, 8), .height = chunk, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    }
                    enc.barrier();
                    r_off += chunk;
                }
            }
        }
    }.f);
    const idx_topk_ms = try timeOne(queue, pctx, struct {
        fn f(x: PCtx, enc: mtl.ComputeEncoder) !void {
            const cc = &x.model.c;
            const total_keys = x.max_seq_pos + 1;
            const kv_mode = x.state.limits.kv_mode;
            const score_stride: u32 = @max(x.sc.max_ctx, 256);
            var iargs: kn.IndexArgs = .{
                .rows = x.rows,
                .ih = cc.i_heads,
                .id = cc.i_dim,
                .rope = cc.rope,
                .topk = cc.i_topk,
                .max_ctx = x.state.limits.max_ctx,
                .score_stride = score_stride,
                .row_offset = 0,
                .eps = 1e-6,
                .key_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(cc.i_dim))),
                .head_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(cc.i_heads))),
            };
            const use_off = (kv_mode != .bf16) or (x.rows > x.sc.score_rows);
            for (0..x.eff) |s| {
                const slot: u32 = @intCast(s);
                if (cc.isLaterCycle(slot)) continue;
                const phys = cc.slotToPhysical(slot);
                if (x.model.layers[phys].indexer == null) continue;
                const topk_bank = x.sc.topk_banks[x.sc.anchor_bank[slot]];
                if (total_keys <= cc.i_topk) {
                    enc.setPipeline(x.k.index_topk);
                    enc.setBuffer(x.sc.idx_scores, 0, 0);
                    enc.setBuffer(x.sc.row_meta, 0, 1);
                    enc.setBuffer(topk_bank.indices, 0, 2);
                    enc.setBuffer(topk_bank.nkeys, 0, 3);
                    enc.setValue(iargs, 4);
                    enc.dispatchGroups(.{ .width = x.rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();
                } else {
                    var r_off: u32 = 0;
                    while (r_off < x.rows) {
                        const chunk = @min(x.sc.score_rows, x.rows - r_off);
                        iargs.rows = chunk;
                        iargs.row_offset = r_off;
                        enc.setPipeline(if (use_off) x.k.index_topk_off else x.k.index_topk);
                        enc.setBuffer(x.sc.idx_scores, 0, 0);
                        enc.setBuffer(x.sc.row_meta, 0, 1);
                        enc.setBuffer(topk_bank.indices, 0, 2);
                        enc.setBuffer(topk_bank.nkeys, 0, 3);
                        enc.setValue(iargs, 4);
                        enc.dispatchGroups(.{ .width = chunk, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                        r_off += chunk;
                    }
                }
            }
        }
    }.f);
    const qabs_ms = try timeOne(queue, pctx, struct {
        fn f(x: PCtx, enc: mtl.ComputeEncoder) !void {
            const cc = &x.model.c;
            for (0..x.eff) |s| {
                const lw = x.model.layers[cc.slotToPhysical(@intCast(s))];
                const margs: kn.MlaArgs = .{
                    .rows = x.rows,
                    .heads = cc.heads,
                    .nope = cc.nope,
                    .rope = cc.rope,
                    .v_dim = cc.v_dim,
                    .kv_lora = cc.kv_lora,
                    .kv_width = cc.kv_lora + cc.rope,
                    .kvb_scale_cols = if (lw.kv_b.s != null) cc.kv_lora / 32 else 0,
                    .max_ctx = x.state.limits.max_ctx,
                    .swa_window = cc.loop_swa_window,
                    .topk = cc.i_topk,
                    .is_dual = 0,
                    .is_swa_store = 0,
                    .eps = cc.eps,
                    .scale = cc.attnScale(),
                    .swa_cap = st.State.swaCap(cc.*, x.state.limits),
                };
                encodeQAbsorb(x.model, x.k, x.sc, enc, lw, margs, x.rows, true);
                enc.barrier();
            }
        }
    }.f);
    const attend_ms = try timeOne(queue, pctx, struct {
        fn f(x: PCtx, enc: mtl.ComputeEncoder) !void {
            const cc = &x.model.c;
            for (0..x.eff) |s| {
                const slot: u32 = @intCast(s);
                const phys = cc.slotToPhysical(slot);
                const is_later = cc.isLaterCycle(slot);
                const topk_bank = x.sc.topk_banks[x.sc.anchor_bank[slot]];
                const cache_a = x.state.full_kv[phys];
                const cache_b = if (cc.laterCycleIdx(slot)) |lc| x.state.swa_kv[lc] else cache_a;
                const margs: kn.MlaArgs = .{
                    .rows = x.rows,
                    .heads = cc.heads,
                    .nope = cc.nope,
                    .rope = cc.rope,
                    .v_dim = cc.v_dim,
                    .kv_lora = cc.kv_lora,
                    .kv_width = cc.kv_lora + cc.rope,
                    .kvb_scale_cols = 0,
                    .max_ctx = x.state.limits.max_ctx,
                    .swa_window = cc.loop_swa_window,
                    .topk = cc.i_topk,
                    .is_dual = @intFromBool(is_later),
                    .is_swa_store = @intFromBool(is_later),
                    .eps = cc.eps,
                    .scale = cc.attnScale(),
                    .swa_cap = st.State.swaCap(cc.*, x.state.limits),
                };
                enc.setPipeline(x.k.nax_mla_attend_prefill_m32_bf orelse x.k.nax_mla_attend_bf.?);
                enc.setBuffer(x.sc.q_lat, 0, 0);
                enc.setBuffer(x.sc.q_rope, 0, 1);
                enc.setBuffer(x.sc.row_meta, 0, 2);
                enc.setBuffer(topk_bank.indices, 0, 3);
                enc.setBuffer(topk_bank.nkeys, 0, 4);
                enc.setBuffer(cache_a, 0, 5);
                enc.setBuffer(cache_b, 0, 6);
                enc.setBuffer(x.sc.o_lat, 0, 7);
                enc.setValue(margs, 8);
                enc.dispatchGroups(.{ .width = ceilDiv(cc.heads, 32), .height = x.rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
            }
        }
    }.f);
    const vup_ms = try timeOne(queue, pctx, struct {
        fn f(x: PCtx, enc: mtl.ComputeEncoder) !void {
            const cc = &x.model.c;
            for (0..x.eff) |s| {
                const lw = x.model.layers[cc.slotToPhysical(@intCast(s))];
                const margs: kn.MlaArgs = .{
                    .rows = x.rows,
                    .heads = cc.heads,
                    .nope = cc.nope,
                    .rope = cc.rope,
                    .v_dim = cc.v_dim,
                    .kv_lora = cc.kv_lora,
                    .kv_width = cc.kv_lora + cc.rope,
                    .kvb_scale_cols = if (lw.kv_b.s != null) cc.kv_lora / 32 else 0,
                    .max_ctx = x.state.limits.max_ctx,
                    .swa_window = cc.loop_swa_window,
                    .topk = cc.i_topk,
                    .is_dual = 0,
                    .is_swa_store = 0,
                    .eps = cc.eps,
                    .scale = cc.attnScale(),
                    .swa_cap = st.State.swaCap(cc.*, x.state.limits),
                };
                encodeVUp(x.model, x.k, x.sc, enc, lw, margs, x.rows, true);
                enc.barrier();
            }
        }
    }.f);
    const oproj_ms = try timeOne(queue, pctx, struct {
        fn f(x: PCtx, enc: mtl.ComputeEncoder) !void {
            const cc = &x.model.c;
            for (0..x.eff) |s| {
                const lw = x.model.layers[cc.slotToPhysical(@intCast(s))];
                try x.k.encodeLinearEx(enc, x.sc.o_v, x.sc.exl3_scratch, lw.o_proj, x.sc.h, x.rows, true);
                enc.barrier();
            }
        }
    }.f);

    std.debug.print(
        \\PREFILL_PROFILE ({s}) rows={d} max_pos={d} unsplit={d:.2}ms ({d:.1} tok/s) split={d:.2}ms
        \\  STAGE: embed_norms={d:.2}ms attn={d:.2}ms dense_mlp={d:.2}ms moe={d:.2}ms
        \\  ATTN_SUB: qa_kva={d:.2}ms qb={d:.2}ms idx_proj={d:.2}ms idx_score={d:.2}ms idx_topk={d:.2}ms q_abs={d:.2}ms attend={d:.2}ms v_up={d:.2}ms o_proj={d:.2}ms
        \\
    , .{
        @tagName(c.quant),   rows,         max_seq_pos,       unsplit_ms,  @as(f64, @floatFromInt(rows)) / (unsplit_ms * 1e-3), prof.total_ms,
        prof.embed_norms_ms, prof.attn_ms, prof.dense_mlp_ms, prof.moe_ms, qa_kva_ms,                                           qb_ms,
        idx_proj_ms,         idx_score_ms, idx_topk_ms,       qabs_ms,     attend_ms,                                           vup_ms,
        oproj_ms,
    });
}
