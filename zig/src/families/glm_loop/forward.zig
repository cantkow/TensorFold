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

    // 1) wq_b(q_a_norm) -> idx_wqb, wk(x_norm) -> idx_wk, weights_proj(x_norm) -> idx_wts
    try k.encodeLinearEx(enc, sc.q_a_norm, sc.exl3_scratch, ix.wq_b, sc.idx_wqb, rows, allow_nax);
    if (ix.wq_b.exl3 != null and ix.wk.exl3 != null) enc.barrier();
    try k.encodeLinearEx(enc, sc.x_norm, sc.exl3_scratch, ix.wk, sc.idx_wk, rows, allow_nax);
    try k.encodeLinearBf16F32(enc, sc.x_norm, 0, ix.weights_proj, sc.idx_wts, rows, c.hidden, c.i_heads, allow_nax);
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

    // 2) index_key (LayerNorm + MRoPE + WHT -> index_kv) and index_q_prep (MRoPE + WHT -> idx_q)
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

    enc.setPipeline(k.index_q_prep);
    enc.setBuffer(sc.idx_wqb, 0, 0);
    enc.setBuffer(model.inv_freq_buf, 0, 1);
    enc.setBuffer(model.axis_map_buf, 0, 2);
    enc.setBuffer(sc.row_meta, 0, 3);
    enc.setBuffer(sc.idx_q, 0, 4);
    enc.setValue(iargs, 5);
    enc.dispatchGroups(.{ .width = c.i_heads, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();

    // 3) Chunked score + Top-K selection (bounded by sc.score_rows so 1M ctx fits small score scratch).
    const total_keys = max_seq_pos + 1;
    if (total_keys <= c.i_topk) {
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
    var r_off: u32 = 0;
    while (r_off < rows) {
        const chunk = @min(sc.score_rows, rows - r_off);
        iargs.rows = chunk;
        iargs.row_offset = r_off;
        enc.setPipeline(if (kv_mode != .bf16) k.index_scores_q8 else if (use_off) k.index_scores_bf16_off else k.index_scores);
        enc.setBuffer(sc.idx_q, 0, 0);
        enc.setBuffer(sc.idx_wts, 0, 1);
        enc.setBuffer(idx_kv, 0, 2);
        enc.setBuffer(sc.row_meta, 0, 3);
        enc.setBuffer(sc.idx_scores, 0, 4);
        enc.setValue(iargs, 5);
        enc.dispatchGroups(.{ .width = ceilDiv(total_keys, 8), .height = chunk, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(if (use_off) k.index_topk_off else k.index_topk);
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
        const use_nax_q = k.use_nax and allow_nax and (c.nope % 32) == 0 and (c.kv_lora % 32) == 0 and k.nax_mla_q_abs_mx != null;
        enc.setPipeline(if (use_nax_q) k.nax_mla_q_abs_mx.? else k.mla_q_abs_mx);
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
        const use_nax_v = k.use_nax and allow_nax and (c.kv_lora % 32) == 0 and (c.v_dim % 32) == 0 and k.nax_mla_v_up_mx != null;
        enc.setPipeline(if (use_nax_v) k.nax_mla_v_up_mx.? else k.mla_v_up_mx);
        enc.setBuffer(sc.o_lat, 0, 0);
        enc.setBuffer(lw.kv_b.w.buf, lw.kv_b.w.off, 1);
        enc.setBuffer(sref.buf, sref.off, 2);
        enc.setBuffer(sc.o_v, 0, 3);
        enc.setValue(margs, 4);
        if (use_nax_v) {
            enc.dispatchGroups(.{ .width = ceilDiv(c.v_dim, 64), .height = c.heads, .depth = ceilDiv(rows, 64) }, .{ .width = 128, .height = 1, .depth = 1 });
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

    // Stage 1 (parallel): indexer wq_b/wk/weights_proj (BF16) + q_b rotate_in (EXL3)
    try k.encodeLinear(enc, sc.q_a_norm, ix.wq_b, sc.idx_wqb, rows, allow_nax);
    try k.encodeLinear(enc, sc.x_norm, ix.wk, sc.idx_wk, rows, allow_nax);
    try k.encodeLinearBf16F32(enc, sc.x_norm, 0, ix.weights_proj, sc.idx_wts, rows, c.hidden, c.i_heads, allow_nax);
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

    // Stage 2 (parallel): index_key + index_q_prep + q_b NAX matmul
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

    enc.setPipeline(k.index_q_prep);
    enc.setBuffer(sc.idx_wqb, 0, 0);
    enc.setBuffer(model.inv_freq_buf, 0, 1);
    enc.setBuffer(model.axis_map_buf, 0, 2);
    enc.setBuffer(sc.row_meta, 0, 3);
    enc.setBuffer(sc.idx_q, 0, 4);
    enc.setValue(iargs, 5);
    enc.dispatchGroups(.{ .width = c.i_heads, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

    try np.encodeMatmul(enc, qb_m, qb_nr.kind, qb_nr.buf, qb_nr.off, qb_rot, qb_sums, rows);
    enc.barrier();

    const total_keys = max_seq_pos + 1;
    if (total_keys <= c.i_topk) {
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
    var r_off: u32 = 0;
    while (r_off < rows) {
        const chunk = @min(sc.score_rows, rows - r_off);
        iargs.rows = chunk;
        iargs.row_offset = r_off;
        enc.setPipeline(if (kv_mode != .bf16) k.index_scores_q8 else if (use_off) k.index_scores_bf16_off else k.index_scores);
        enc.setBuffer(sc.idx_q, 0, 0);
        enc.setBuffer(sc.idx_wts, 0, 1);
        enc.setBuffer(idx_kv, 0, 2);
        enc.setBuffer(sc.row_meta, 0, 3);
        enc.setBuffer(sc.idx_scores, 0, 4);
        enc.setValue(iargs, 5);
        enc.dispatchGroups(.{ .width = ceilDiv(total_keys, 8), .height = chunk, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        if (r_off == 0) {
            try x3_gl.x3_nax.encodeRotateOut(&xp.proj, enc, qb_m, qb_sums, .{ .buffer = sc.q_b, .offset = 0 }, qb_rs);
        }
        enc.barrier();

        enc.setPipeline(if (use_off) k.index_topk_off else k.index_topk);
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

    const rot_qa_b = x3_gl.align256(try x3_gl.x3.rotatedBytes(qa_m.k, rows));
    const sum_qa_b = x3_gl.align256(try x3_gl.x3_nax.sumsBytes(qa_m.n, rows));
    const rot_qb_b = x3_gl.align256(try x3_gl.x3.rotatedBytes(qb_m.k, rows));
    const sum_qb_b = x3_gl.align256(try x3_gl.x3_nax.sumsBytes(qb_m.n, rows));
    const qa_sum_off = @max(rot_qa_b, rot_qb_b);
    if (@max(qa_sum_off + sum_qa_b, rot_qb_b + sum_qb_b) > sb.length()) return false;

    const qa_rot: x3_gl.View = .{ .buffer = sb, .offset = 0 };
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

    // Wave 1 (parallel): kv_a + q_a rotate_in (+ indexer wk, weights_proj when present)
    try k.encodeLinear(enc, sc.x_norm, lw.kv_a, sc.kv_a, rows, allow_nax);
    try x3_gl.x3_nax.encodeRotateIn(&xp.proj, enc, qa_m, .{ .buffer = sc.x_norm, .offset = 0 }, qa_rot, qa_rs);
    if (ix_opt) |ix| {
        try k.encodeLinear(enc, sc.x_norm, ix.wk, sc.idx_wk, rows, allow_nax);
        try k.encodeLinearBf16F32(enc, sc.x_norm, 0, ix.weights_proj, sc.idx_wts, rows, c.hidden, c.i_heads, allow_nax);
    }
    enc.barrier();

    // Wave 2 (parallel): mla_kv_store + q_a NAX matmul (+ index_key when present)
    enc.setPipeline(store_pipe);
    enc.setBuffer(sc.kv_a, 0, 0);
    enc.setBuffer(lw.kv_a_norm.buf, lw.kv_a_norm.off, 1);
    enc.setBuffer(model.inv_freq_buf, 0, 2);
    enc.setBuffer(model.axis_map_buf, 0, 3);
    enc.setBuffer(sc.row_meta, 0, 4);
    enc.setBuffer(store_cache, 0, 5);
    enc.setValue(margs, 6);
    enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    try np.encodeMatmul(enc, qa_m, qa_nr.kind, qa_nr.buf, qa_nr.off, qa_rot, qa_sums, rows);
    var idx_kv_opt: ?mtl.Buffer = null;
    if (ix_opt) |ix| {
        const idx_kv_idx = c.fullIndexerBank(phys) orelse return error.MissingFullIndexer;
        const idx_kv = state.index_kv[idx_kv_idx];
        idx_kv_opt = idx_kv;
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
    enc.barrier();

    // Wave 3: fused q_a rot_out + q_a_layernorm (+ optional q_a_norm write) + q_b rot_in
    x3_gl.encodeRotOutRmsRotIn(nm, enc, qa_m, qb_m, lw.q_a_norm.buf, lw.q_a_norm.off, qa_sums, sc.q_a_norm, qb_rot, rows, c.eps, ix_opt != null);
    enc.barrier();

    // Wave 4 (parallel): q_b NAX matmul (+ indexer wq_b when present)
    try np.encodeMatmul(enc, qb_m, qb_nr.kind, qb_nr.buf, qb_nr.off, qb_rot, qb_sums, rows);
    if (ix_opt) |ix| {
        try k.encodeLinear(enc, sc.q_a_norm, ix.wq_b, sc.idx_wqb, rows, allow_nax);
    }
    enc.barrier();

    // Wave 5 (parallel): q_b rotate_out (+ index_q_prep when present)
    try x3_gl.x3_nax.encodeRotateOut(&xp.proj, enc, qb_m, qb_sums, .{ .buffer = sc.q_b, .offset = 0 }, qb_rs);
    if (ix_opt != null) {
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
    const total_keys = max_seq_pos + 1;
    if (total_keys <= c.i_topk) {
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
    var r_off: u32 = 0;
    while (r_off < rows) {
        const chunk = @min(sc.score_rows, rows - r_off);
        iargs.rows = chunk;
        iargs.row_offset = r_off;
        enc.setPipeline(if (kv_mode != .bf16) k.index_scores_q8 else if (use_off) k.index_scores_bf16_off else k.index_scores);
        enc.setBuffer(sc.idx_q, 0, 0);
        enc.setBuffer(sc.idx_wts, 0, 1);
        enc.setBuffer(idx_kv, 0, 2);
        enc.setBuffer(sc.row_meta, 0, 3);
        enc.setBuffer(sc.idx_scores, 0, 4);
        enc.setValue(iargs, 5);
        enc.dispatchGroups(.{ .width = ceilDiv(total_keys, 8), .height = chunk, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        if (r_off == 0) {
            encodeQAbsorb(model, k, sc, enc, lw, margs, rows, allow_nax);
        }
        enc.barrier();

        enc.setPipeline(if (use_off) k.index_topk_off else k.index_topk);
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
    const did_fused_qa_qb = try encodeFusedExl3QaQb(model, k, state, sc, enc, lw, ix_active, phys, topk_bank, store_cache, store_pipe, margs, rows, max_seq_pos, allow_nax);
    if (!did_fused_qa_qb) {
        // Q_a and KV_a projections in parallel (kv_a is verbatim BF16 in EXL3 checkpoints so no scratch conflict).
        if (lw.q_a.exl3 != null and lw.kv_a.exl3 == null) {
            try k.encodeLinear(enc, sc.x_norm, lw.kv_a, sc.kv_a, rows, allow_nax);
            try k.encodeLinearEx(enc, sc.x_norm, sc.exl3_scratch, lw.q_a, sc.q_a, rows, allow_nax);
        } else {
            try k.encodeLinearEx(enc, sc.x_norm, sc.exl3_scratch, lw.q_a, sc.q_a, rows, allow_nax);
            if (lw.q_a.exl3 != null and lw.kv_a.exl3 != null) enc.barrier();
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

    // Sparse MLA attend -> o_lat (Metal 4 NAX Flash-MLA during BF16 prefill; exact split-K + merge on decode)
    if (allow_nax and rows >= 16 and kv_mode == .bf16 and c.kv_lora == 512 and c.rope == 64 and k.nax_mla_attend_bf != null) {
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
    } else {
        const n_splits: usize = if (is_later) 17 else 16;
        const attend_pipe = switch (kv_mode) {
            .bf16 => k.mla_attend,
            .q8 => k.mla_attend_q8,
            .q4 => k.mla_attend_q4,
        };
        enc.setPipeline(attend_pipe);
        enc.setBuffer(sc.q_lat, 0, 0);
        enc.setBuffer(sc.q_rope, 0, 1);
        enc.setBuffer(sc.row_meta, 0, 2);
        enc.setBuffer(topk_bank.indices, 0, 3);
        enc.setBuffer(topk_bank.nkeys, 0, 4);
        enc.setBuffer(cache_a, 0, 5);
        enc.setBuffer(cache_b, 0, 6);
        enc.setBuffer(sc.mla_partial, 0, 7);
        enc.setValue(margs, 8);
        enc.dispatchGroups(.{ .width = ceilDiv(c.heads, 4), .height = n_splits, .depth = rows }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();

        // Exact LSE split merge -> o_lat
        enc.setPipeline(k.mla_merge);
        enc.setBuffer(sc.mla_partial, 0, 0);
        enc.setBuffer(sc.o_lat, 0, 1);
        enc.setValue(margs, 2);
        enc.dispatchGroups(.{ .width = c.heads, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
    }

    // V up-projection -> o_v [rows, heads * v_dim]
    encodeVUp(model, k, sc, enc, lw, margs, rows, allow_nax);
    enc.barrier();

    // Output projection (+ optional fused post_norm AddRms for EXL3 NAX -> skips sc.h DRAM round-trip & 1 barrier)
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
        const rot_o_b = x3_gl.align256(try x3_gl.x3.rotatedBytes(op_m.k, rows));
        const sum_o_b = x3_gl.align256(try x3_gl.x3_nax.sumsBytes(op_m.n, rows));
        if (rot_o_b + sum_o_b <= sb.length()) {
            const o_rot: x3_gl.View = .{ .buffer = sb, .offset = 0 };
            const o_sums: x3_gl.View = .{ .buffer = sb, .offset = rot_o_b };
            const o_rs: x3_gl.x3.Rows = .{ .count = rows, .x_stride = op_m.k, .y_stride = op_m.n, .output = .bf16 };
            try x3_gl.x3_nax.encodeRotateIn(&xp.proj, enc, op_m, .{ .buffer = sc.o_v, .offset = 0 }, o_rot, o_rs);
            enc.barrier();
            try np.encodeMatmul(enc, op_m, op_nr.kind, op_nr.buf, op_nr.off, o_rot, o_sums, rows);
            enc.barrier();
            x3_gl.encodeRotOutAddRms(nm, enc, op_m, o_sums, sc.residual, pn.buf, pn.off, sc.x_norm, rows, c.eps);
            enc.barrier();
            return true;
        }
    };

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
    if (w.gate.exl3 != null and w.up.exl3 != null and w.down.exl3 != null) {
        const xp = if (k.exl3) |*p| p else return error.MissingExl3Pipelines;
        const sb = sc.exl3_scratch orelse return error.MissingExl3Scratch;
        try x3_gl.encodeDenseMlp(xp, enc, k, w.gate.exl3.?, w.up.exl3.?, w.down.exl3.?, w.gate.nax, w.up.nax, w.down.nax, sc.x_norm, sc.mlp_g, sc.mlp_u, sc.mlp_act, out_buf, sb, rows, allow_nax);
        enc.barrier();
        return;
    }
    try k.encodeLinearEx(enc, sc.x_norm, sc.exl3_scratch, w.gate, sc.mlp_g, rows, allow_nax);
    if (w.gate.exl3 != null and w.up.exl3 != null) enc.barrier();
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
    const c = &model.c;
    if (model.exl3_experts) |*xe| {
        const xp = if (k.exl3) |*p| p else return error.MissingExl3Pipelines;
        const sb = sc.exl3_scratch orelse return error.MissingExl3Scratch;
        try x3_gl.encodeMoe(xp, enc_ptr.*, k, xe, phys, mm.router_w, mm.router_bias, mm.shared, sc.x_norm, sc.moe_logits, sc.moe_pick, sc.moe_wts, sc.mlp_g, sc.mlp_u, sc.mlp_act, sc.mlp_shared, sc.moe_act, sc.moe_routed, sc.h, sb, rows, c, allow_nax);
        enc_ptr.barrier();
        return;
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
        return;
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
        return;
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
}

/// Execute full GLM-5.4 forward pass on GPU (with LRU expert paging on unpinned MoE layers).
pub fn run(model: *wt.Model, k: *const kn.Kernels, queue: mtl.Queue, state: *st.State, sc: *rd.Scratch, metas: []const kn.RowMeta, ids: []const u32, logits_mode: LogitsMode, vis: ?VisOverride, mode: PassMode) !void {
    return runWithTaps(model, k, queue, state, sc, metas, ids, logits_mode, vis, mode, null);
}

/// Execute full GLM-5.4 forward pass, optionally capturing committed boundary residuals for DFlash2.
pub fn runWithTaps(model: *wt.Model, k: *const kn.Kernels, queue: mtl.Queue, state: *st.State, sc: *rd.Scratch, metas: []const kn.RowMeta, ids: []const u32, logits_mode: LogitsMode, vis: ?VisOverride, mode: PassMode, taps: ?TapCapture) !void {
    const rows: u32 = @intCast(ids.len);
    if (rows == 0 or rows > sc.max_rows or rows > state.limits.max_rows or metas.len != rows) return error.InvalidForwardRows;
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
        enc.barrier();
        if (taps) |tc| if (tc.indexOf(slot)) |ti| {
            try tc.encode(enc, sc.residual, rows, c.hidden, ti);
            enc.barrier();
        };

        const fused_pn = try encodeAttention(model, k, state, sc, enc, slot, phys, lw.post_norm, rows, max_seq_pos, allow_nax);

        if (!fused_pn) {
            try k.encodeAddRms(enc, sc.h, sc.residual, lw.post_norm, sc.x_norm, rows, c.hidden, c.eps, true);
            enc.barrier();
        }

        switch (lw.mlp) {
            .dense => |dm| {
                try encodeDenseMlp(k, sc, enc, dm, sc.h, rows, allow_nax);
            },
            .moe => |mm| {
                try runMoe(model, k, queue, sc, &cb, &enc, &enc_open, mm, phys, rows, allow_nax);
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

        const fused_pn = try encodeAttention(model, k, state, sc, enc, slot, phys, lw.post_norm, rows, max_seq_pos, allow_nax);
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
