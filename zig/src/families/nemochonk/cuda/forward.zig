// Full target forward pass, MTP forward pass, fused MTP+verify, TP=2+EP=2 fused RoCE reductions, and CUDA Graph cache.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("../config.zig");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const layer = @import("layer.zig");
const taps_mod = @import("taps.zig");
const tp_mod = @import("tp.zig");
const vision_mod = @import("vision.zig");
const State = @import("state.zig").State;
const Scratch = @import("round.zig").Scratch;

const Stream = cuda.Stream;
const Ref = kernels.Ref;

pub const VisionScatter = struct {
    vemb: cuda.DeviceBuffer,
    spans: []const vision_mod.VisSpan,
    chunk_start: u32,
};

pub const ForwardOpts = struct {
    logits_rows: u32 = 1,
    stop_after_block: ?u32 = null,
    argmax_only: bool = false,
    taps: ?taps_mod.TapCtx = null,
    tp: tp_mod.TpGroup = .{},
    vision: ?VisionScatter = null,
};

pub fn encodeTarget(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *const Scratch,
    s: Stream,
    opts: ForwardOpts,
) !void {
    const c = &m.c;
    const H = c.hidden;
    const rows = sc.rows;
    const tp = opts.tp;
    const x = layer.Ctx{ .c = c, .m = m, .k = k, .st = st, .sc = sc, .tp = tp };
    const wide_args = kernels.WideArgs{ .D = H, .rows = rows, .eps = c.norm_eps, .max_forget = c.max_forget };
    const zero3 = [3]f32{ 0, 0, 0 };

    if (m.head.emb_sharded and tp.active()) {
        const v_lo: u32 = if (tp.rank == 0) 0 else m.head.vocab_half;
        const v_hi: u32 = if (tp.rank == 0) m.head.vocab_half else c.vocab;
        const tbl = if (tp.rank == 0) m.head.tok_emb_lo else m.head.tok_emb_hi;
        try k.embedShard(s, sc.ref("ids"), tbl, sc.ref("x_mixer"), rows, H, v_lo, v_hi);
        try tp.allReduceBf16(k, s, sc.ref("x_mixer"), sc.ref("tp_recv"), sc.tp_recv_bytes, rows * H);
        try k.replicateWide(s, sc.ref("x_mixer"), sc.ref("streams"), rows, H);
    } else {
        try k.embedWide(s, sc.ref("ids"), m.head.tok_emb_lo, m.head.tok_emb_hi, sc.ref("streams"), rows, H, m.head.vocab_half);
    }
    if (opts.vision) |vs| {
        if (vs.spans.len > 0) {
            _ = try vision_mod.scatterSpans(k, s, vs.vemb, sc.ref("streams"), vs.spans, vs.chunk_start, rows, H);
        }
    }

    const b0 = &m.blocks[0];
    const b0_has_sc = (b0.ffn == .moe and b0.ffn.moe.shortcut_norm != null);
    const b0_snw: ?Ref = if (b0_has_sc) b0.ffn.moe.shortcut_norm else null;
    try k.wideReadNormFast(s, sc.ref("streams"), b0.attn_norm, sc.ref("x_mixer"), b0_snw, if (b0_has_sc) sc.ref("x_shortcut") else null, .{
        .D = H,
        .rows = rows,
        .eps = c.norm_eps,
        .flags = if (b0_has_sc) 2 else 0,
        .f1 = b0.attn_conn.rd,
        .f2 = if (b0_has_sc) b0.ffn.moe.shortcut_rd else zero3,
    });

    const tr = tp_mod.traceOn();
    const prof = tp_mod.profileOn() and tp.rank == 0 and !sc.graph_mode;
    const subprof = tp_mod.subProfileOn() and tp.rank == 0 and !sc.graph_mode;
    const tp_ov = tp_mod.tpOverlapOn() and sc.concurrent_moe and !prof and !subprof;
    var sp_buf: ?layer.SubProf = if (subprof) try layer.SubProf.init(sc.d) else null;
    defer if (sp_buf) |*p| p.deinit();
    const x_run = layer.Ctx{ .c = c, .m = m, .k = k, .st = st, .sc = sc, .tp = tp, .sp = if (sp_buf) |*p| p else null };
    if (tr) std.log.info("[nc-trace] r{d} encodeTarget start rows={d} lr={d} argmax={}", .{ tp.rank, rows, opts.logits_rows, opts.argmax_only });

    var t_gdp: f64 = 0;
    var t_dsa: f64 = 0;
    var t_dense: f64 = 0;
    var t_moe_r: f64 = 0;
    var t_moe_fin: f64 = 0;
    var t_moe_sh: f64 = 0;
    var t_comm: f64 = 0;
    var t_wide: f64 = 0;
    var t_lmh: f64 = 0;
    var ev0: ?cuda.Event = if (prof) try cuda.Event.init(sc.d, true) else null;
    var ev1: ?cuda.Event = if (prof) try cuda.Event.init(sc.d, true) else null;
    defer {
        if (ev0) |*e| e.deinit();
        if (ev1) |*e| e.deinit();
    }
    const markMs = struct {
        fn go(st_s: Stream, a: *cuda.Event, b: *cuda.Event, acc: *f64) !void {
            try b.record(st_s);
            try b.synchronize();
            acc.* += @as(f64, @floatCast(try cuda.Event.elapsedMs(a.*, b.*)));
            try a.record(st_s);
        }
    }.go;
    if (prof) try ev0.?.record(s);

    const last_block: u32 = opts.stop_after_block orelse (c.num_blocks - 1);

    for (0..last_block + 1) |bi_usize| {
        const bi: u32 = @intCast(bi_usize);
        const blk = &m.blocks[bi];
        if (tr and (bi < 5 or bi == last_block)) std.log.info("[nc-trace] r{d} blk={d} start", .{ tp.rank, bi });

        const is_exl3_sc_moe = (blk.ffn == .moe and blk.ffn.moe.exl3_moe != null and blk.ffn.moe.shortcut_norm != null);
        // When TP=2 + EXL3 shortcut MoE: run Mixer and local EP routed experts BEFORE the single fused RoCE gather!
        const fuse_tp_pair = tp.active() and is_exl3_sc_moe;
        // Wave 1 (gdp || moe_r) regresses large prefill due to L2 thrashing; Wave 2 (moe_fin || moe_sh) is opt-in via TF_NEMOCHONK_TP_OVERLAP=1.
        const overlap_pair = fuse_tp_pair and tp_ov and (rows >= 17) and (rows < 512);
        const overlap_wave2 = fuse_tp_pair and tp_ov and (rows >= 17);
        const overlap_moe = sc.concurrent_moe and (rows >= 17) and (blk.ffn == .moe) and !fuse_tp_pair;
        if (overlap_moe or overlap_pair) {
            try sc.ev_fork.record(s);
            try sc.s_moe.wait(sc.ev_fork);
        }

        if (overlap_pair) {
            // Wave 1: launch EP=2 routed MoE on s_moe in parallel with Mixer (GDP/DSA) on s!
            try layer.runMoeRoutedExl3Local(x_run, sc.s_moe, &blk.ffn.moe, sc.ref("x_shortcut"), rows);
        }

        switch (blk.mixer) {
            .gdp => |*g| {
                try layer.runGdp(x_run, s, blk.spec.gdp_idx, g);
                if (prof) try markMs(s, &ev0.?, &ev1.?, &t_gdp);
            },
            .dsa => |*d| {
                const arena = st.dsa[blk.spec.dsa_idx];
                try layer.runDsa(x_run, s, d, arena.kv, arena.ix, sc.ref("mrows"), rows, sc.max_pos, blk.spec.use_sparse);
                if (prof) try markMs(s, &ev0.?, &ev1.?, &t_dsa);
            },
        }

        if (fuse_tp_pair) {
            if (overlap_pair) {
                try sc.ev_join.record(sc.s_moe);
                try s.wait(sc.ev_join);
            } else {
                try layer.runMoeRoutedExl3Local(x_run, s, &blk.ffn.moe, sc.ref("x_shortcut"), rows);
                if (prof) try markMs(s, &ev0.?, &ev1.?, &t_moe_r);
            }
            // ONE fused RoCE allGather reduces BOTH m_out (TP=2) + lat_sum (EP=2)!
            try tp.allReducePairedBf16F32(
                k,
                s,
                sc.ref("m_out"),
                rows * H,
                sc.ref("lat_sum"),
                rows * c.latent,
                sc.ref("tp_send"),
                sc.tp_send_bytes,
                sc.ref("tp_recv"),
                sc.tp_recv_bytes,
            );
            if (prof) try markMs(s, &ev0.?, &ev1.?, &t_comm);
        } else {
            try tp.allReduceBf16(k, s, sc.ref("m_out"), sc.ref("tp_recv"), sc.tp_recv_bytes, rows * H);
            if (prof) try markMs(s, &ev0.?, &ev1.?, &t_comm);
            if (overlap_moe) {
                try layer.runMoeRouted(x, sc.s_moe, &blk.ffn.moe, sc.ref("x_shortcut"), rows);
            }
        }

        var last_conn = blk.attn_conn;
        var last_upd = sc.ref("m_out");
        var last_extra: ?Ref = null;

        if (blk.ffn != .none) {
            const fc = blk.ffn_conn.?;
            const fn_w = blk.ffn_norm.?;
            if (overlap_wave2) {
                // Wave 2: hide routed MoE finish (RMSNorm + up_proj -> f_out) on s_moe behind wideWriteReadFast + Shared + RoCE on s!
                try sc.ev_fork.record(s);
                try sc.s_moe.wait(sc.ev_fork);
                try layer.runMoeRoutedExl3Finish(x, sc.s_moe, &blk.ffn.moe, rows);
            }
            try k.wideWriteReadFast(s, sc.ref("streams"), sc.ref("m_out"), null, fn_w, sc.ref("x_ffn"), null, null, .{
                .D = H,
                .rows = rows,
                .eps = c.norm_eps,
                .flags = 0,
                .ww = blk.attn_conn.ww,
                .rt = blk.attn_conn.rt,
                .f1 = fc.rd,
            });
            if (prof) try markMs(s, &ev0.?, &ev1.?, &t_wide);
            switch (blk.ffn) {
                .dense => |*df| {
                    try layer.runDenseFfn(x, s, df, rows);
                    if (prof) try markMs(s, &ev0.?, &ev1.?, &t_dense);
                    try tp.allReduceBf16(k, s, sc.ref("f_out"), sc.ref("tp_recv"), sc.tp_recv_bytes, rows * H);
                    if (prof) try markMs(s, &ev0.?, &ev1.?, &t_comm);
                    last_upd = sc.ref("f_out");
                    last_extra = null;
                },
                .moe => |*moe| {
                    if (fuse_tp_pair) {
                        if (!overlap_wave2) {
                            try layer.runMoeRoutedExl3Finish(x, s, moe, rows);
                            if (prof) try markMs(s, &ev0.?, &ev1.?, &t_moe_fin);
                        }
                        try layer.runMoeShared(x, s, moe, rows);
                        if (prof) try markMs(s, &ev0.?, &ev1.?, &t_moe_sh);
                        if (moe.up_proj_sharded) {
                            if (overlap_wave2) {
                                try sc.ev_join.record(sc.s_moe);
                                try s.wait(sc.ev_join);
                            }
                            try k.addBf16Inplace(s, sc.ref("s_out"), sc.ref("f_out"), rows, H);
                            try tp.allReduceBf16(k, s, sc.ref("s_out"), sc.ref("tp_recv"), sc.tp_recv_bytes, rows * H);
                            if (prof) try markMs(s, &ev0.?, &ev1.?, &t_comm);
                            last_upd = sc.ref("s_out");
                            last_extra = null;
                        } else {
                            try tp.allReduceBf16(k, s, sc.ref("s_out"), sc.ref("tp_recv"), sc.tp_recv_bytes, rows * H);
                            if (prof) try markMs(s, &ev0.?, &ev1.?, &t_comm);
                            if (overlap_wave2) {
                                try sc.ev_join.record(sc.s_moe);
                                try s.wait(sc.ev_join);
                            }
                            last_upd = sc.ref("f_out");
                            last_extra = sc.ref("s_out");
                        }
                    } else if (overlap_moe) {
                        try layer.runMoeShared(x, s, moe, rows);
                        try tp.allReduceBf16(k, s, sc.ref("s_out"), sc.ref("tp_recv"), sc.tp_recv_bytes, rows * H);
                        try sc.ev_join.record(sc.s_moe);
                        try s.wait(sc.ev_join);
                        last_upd = sc.ref("f_out");
                        last_extra = sc.ref("s_out");
                    } else {
                        const moe_x = if (moe.shortcut_norm != null) sc.ref("x_shortcut") else sc.ref("x_ffn");
                        try layer.runMoe(x, s, moe, moe_x, rows);
                        last_upd = sc.ref("f_out");
                        last_extra = sc.ref("s_out");
                    }
                },
                .none => unreachable,
            }
            last_conn = fc;
        }

        const extra_flag: u32 = if (last_extra != null) 1 else 0;
        if (bi < last_block) {
            const nxt = &m.blocks[bi + 1];
            const nxt_has_sc = (nxt.ffn == .moe and nxt.ffn.moe.shortcut_norm != null);
            const nxt_snw: ?Ref = if (nxt_has_sc) nxt.ffn.moe.shortcut_norm else null;
            try k.wideWriteReadFast(s, sc.ref("streams"), last_upd, last_extra, nxt.attn_norm, sc.ref("x_mixer"), nxt_snw, if (nxt_has_sc) sc.ref("x_shortcut") else null, .{
                .D = H,
                .rows = rows,
                .eps = c.norm_eps,
                .flags = extra_flag | (if (nxt_has_sc) @as(u32, 2) else 0),
                .ww = last_conn.ww,
                .rt = last_conn.rt,
                .f1 = nxt.attn_conn.rd,
                .f2 = if (nxt_has_sc) nxt.ffn.moe.shortcut_rd else zero3,
            });
            if (opts.taps) |tc| if (tc.plan.slotOf(bi)) |slot_at| {
                try taps_mod.encodeTap(tc, s, sc.ref("x_mixer"), rows, H, slot_at);
            };
        } else if (opts.stop_after_block != null) {
            try k.wideWrite(s, sc.ref("streams"), last_upd, last_extra, last_conn.write_logit, last_conn.ret_logit, wide_args);
            return;
        } else {
            try k.wideWriteReadFast(s, sc.ref("streams"), last_upd, last_extra, m.head.norm, sc.ref("h_final"), null, null, .{
                .D = H,
                .rows = rows,
                .eps = c.norm_eps,
                .flags = extra_flag,
                .ww = last_conn.ww,
                .rt = last_conn.rt,
                .f1 = m.head.read_sc,
            });
            if (opts.taps) |tc| if (tc.plan.slotOf(bi)) |slot_at| {
                try taps_mod.encodeTap(tc, s, sc.ref("h_final"), rows, H, slot_at);
            };
        }
        if (prof) try markMs(s, &ev0.?, &ev1.?, &t_wide);
        if (tr and (bi < 5 or bi == last_block)) {
            try s.synchronize();
            std.log.info("[nc-trace] r{d} blk={d} done", .{ tp.rank, bi });
        }
    }

    const lr = @min(opts.logits_rows, @min(rows, sc.logits_rows_max));
    if (tr) std.log.info("[nc-trace] r{d} lm_head lr={d} argmax={}", .{ tp.rank, lr, opts.argmax_only });
    if (lr > 0) {
        const row0 = rows - lr;
        const h_ref = sc.ref("h_final").at(@as(usize, row0) * H * 2);
        if (tp.active() and m.head.lm_head_hi == null) {
            // Vocab-sharded TP=2 LM head!
            const v_loc = m.head.lm_head_local_v;
            const da_loc = kernels.DenseArgs{ .K = H, .N = v_loc, .rows = lr, .x_stride = H, .y_stride = v_loc };
            if (opts.argmax_only) {
                if (try k.lmheadArgmaxLocalPairs(s, h_ref, m.head.lm_head_lo, m.head.lm_head_row_off, null, sc.ref("argmax_part"), sc.ref("lmh_local_pairs"), da_loc)) {
                    try tp.allGatherArgmaxPairs(k, s, sc.ref("lmh_local_pairs"), sc.ref("tp_recv"), sc.ref("tokens"), lr);
                    if (prof) {
                        try markMs(s, &ev0.?, &ev1.?, &t_lmh);
                        const tot = t_gdp + t_dsa + t_dense + t_moe_r + t_moe_fin + t_moe_sh + t_comm + t_wide + t_lmh;
                        std.log.info("[nc-prof] rows={d} tot={d:.2}ms | gdp={d:.2} dsa={d:.2} dense={d:.2} moe_r={d:.2} moe_fin={d:.2} moe_sh={d:.2} comm={d:.2} wide={d:.2} lmh={d:.2}", .{ rows, tot, t_gdp, t_dsa, t_dense, t_moe_r, t_moe_fin, t_moe_sh, t_comm, t_wide, t_lmh });
                    }
                    if (sp_buf) |*p| {
                        std.log.info("[nc-sub] rows={d} pos={d} | gdp(qkvg={d:.2} body={d:.2} wo={d:.2}) | dsa(qkv={d:.2} kvw={d:.2} ixp={d:.2} ixs={d:.2} ixt={d:.2} mqa={d:.2} wo={d:.2}) | moe(gd={d:.2} rt={d:.2} xp={d:.2})", .{ rows, sc.max_pos, p.gdp_qkvg, p.gdp_body, p.gdp_wo, p.dsa_qkv, p.dsa_kvw, p.dsa_ixp, p.dsa_ixs, p.dsa_ixt, p.dsa_mqa, p.dsa_wo, p.moe_gd, p.moe_rt, p.moe_xp });
                    }
                    return;
                }
            }
            // Full logits path: compute local [lr, v_loc] FP32 into tp_send (or logits_lo) and gather into sc.logits [lr, V].
            const local_buf = if (lr == 1) sc.ref("logits").at(@as(usize, tp.rank) * v_loc * 4) else sc.ref("logits");
            try k.dense(s, h_ref, m.head.lm_head_lo, local_buf, true, da_loc);
            try tp.allGatherLogits(k, s, local_buf, sc.ref("tp_recv"), sc.ref("logits"), lr, v_loc);
            try k.argmaxF32(s, sc.ref("logits"), sc.ref("argmax_part"), sc.ref("tokens"), lr, c.vocab);
        } else {
            const da = kernels.DenseArgs{ .K = H, .N = c.vocab, .rows = lr, .x_stride = H, .y_stride = c.vocab };
            const fused_done = if (opts.argmax_only) blk: {
                if (lr == 1) break :blk try k.lmheadArgmaxR1(s, h_ref, m.head.lm_head_lo, m.head.lm_head_hi, null, sc.ref("argmax_part"), sc.ref("tokens"), da);
                if (lr <= 16) break :blk try k.lmheadArgmaxMr(s, h_ref, m.head.lm_head_lo, m.head.lm_head_hi, null, sc.ref("argmax_part"), sc.ref("tokens"), da);
                break :blk false;
            } else false;
            if (!fused_done) {
                const da_lo = kernels.DenseArgs{ .K = H, .N = m.head.lm_head_lo.rows(), .rows = lr, .x_stride = H, .y_stride = c.vocab };
                try k.dense(s, h_ref, m.head.lm_head_lo, sc.ref("logits"), true, da_lo);
                if (m.head.lm_head_hi) |wh| {
                    const da_hi = kernels.DenseArgs{ .K = H, .N = wh.rows(), .rows = lr, .x_stride = H, .y_stride = c.vocab };
                    try k.dense(s, h_ref, wh, sc.ref("logits").at(@as(usize, m.head.lm_head_lo.rows()) * 4), true, da_hi);
                }
                try k.argmaxF32(s, sc.ref("logits"), sc.ref("argmax_part"), sc.ref("tokens"), lr, c.vocab);
            }
        }
        if (prof) try markMs(s, &ev0.?, &ev1.?, &t_lmh);
    }
    if (prof) {
        const tot = t_gdp + t_dsa + t_dense + t_moe_r + t_moe_fin + t_moe_sh + t_comm + t_wide + t_lmh;
        std.log.info("[nc-prof] rows={d} tot={d:.2}ms | gdp={d:.2} dsa={d:.2} dense={d:.2} moe_r={d:.2} moe_fin={d:.2} moe_sh={d:.2} comm={d:.2} wide={d:.2} lmh={d:.2}", .{ rows, tot, t_gdp, t_dsa, t_dense, t_moe_r, t_moe_fin, t_moe_sh, t_comm, t_wide, t_lmh });
    }
    if (sp_buf) |*p| {
        std.log.info("[nc-sub] rows={d} pos={d} | gdp(qkvg={d:.2} body={d:.2} wo={d:.2}) | dsa(qkv={d:.2} kvw={d:.2} ixp={d:.2} ixs={d:.2} ixt={d:.2} mqa={d:.2} wo={d:.2}) | moe(gd={d:.2} rt={d:.2} xp={d:.2})", .{ rows, sc.max_pos, p.gdp_qkvg, p.gdp_body, p.gdp_wo, p.dsa_qkv, p.dsa_kvw, p.dsa_ixp, p.dsa_ixs, p.dsa_ixt, p.dsa_mqa, p.dsa_wo, p.moe_gd, p.moe_rt, p.moe_xp });
    }
}

pub fn encodeMtpEx(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *const Scratch,
    s: Stream,
    ids_ref: Ref,
    h_in_ref: Ref,
    mrows_ref: Ref,
    out_h_ref: Ref,
    out_tok_ref: ?Ref,
    rows: u32,
    max_pos: u32,
    tp: tp_mod.TpGroup,
) !void {
    const c = &m.c;
    const H = c.hidden;
    const mtp = &m.mtp.?;
    const x = layer.Ctx{ .c = c, .m = m, .k = k, .st = st, .sc = sc, .tp = tp };
    const norm_args = kernels.NormArgs{ .D = H, .x_stride = H, .y_stride = H, .eps = c.norm_eps };
    const wide_args = kernels.WideArgs{ .D = H, .rows = rows, .eps = c.norm_eps, .max_forget = 0.0 };

    if (m.head.emb_sharded and tp.active()) {
        const v_lo: u32 = if (tp.rank == 0) 0 else m.head.vocab_half;
        const v_hi: u32 = if (tp.rank == 0) m.head.vocab_half else c.vocab;
        const tbl = if (tp.rank == 0) m.head.tok_emb_lo else m.head.tok_emb_hi;
        try k.embedShard(s, ids_ref, tbl, sc.ref("x_mixer"), rows, H, v_lo, v_hi);
        try tp.allReduceBf16(k, s, sc.ref("x_mixer"), sc.ref("tp_recv"), sc.tp_recv_bytes, rows * H);
        try k.mtpPrepEmb(s, sc.ref("x_mixer"), h_in_ref, mtp.norm_e, mtp.norm_h, sc.ref("mtp_cat"), rows, norm_args);
    } else {
        try k.mtpPrep(s, ids_ref, m.head.tok_emb_lo, m.head.tok_emb_hi, h_in_ref, mtp.norm_e, mtp.norm_h, sc.ref("mtp_cat"), rows, norm_args, m.head.vocab_half);
    }
    try k.denseMat(s, sc.ref("mtp_cat"), mtp.linear, sc.ref("mtp_res"), sc.ref("lbf11_tmp_a"), false, .{
        .K = 2 * H,
        .N = H,
        .rows = rows,
        .x_stride = 2 * H,
        .y_stride = H,
    });

    const arena = st.mtp_dsa.?;
    var mtp_upd = sc.ref("f_out");
    var mtp_extra: ?Ref = sc.ref("s_out");
    if (mtp.moe.shortcut_norm) |sn| {
        // Shortcut MTP (Nano-95B): routed MoE reads pre-DSA x_shortcut.
        try k.dualRmsNorm(s, sc.ref("mtp_res"), mtp.attn_norm, sc.ref("x_mixer"), sn, sc.ref("x_shortcut"), rows, norm_args);
        if (tp.active() and mtp.moe.exl3_moe != null) {
            try layer.runDsa(x, s, &mtp.dsa, arena.kv, arena.ix, mrows_ref, rows, max_pos, true);
            try layer.runMoeRoutedExl3Local(x, s, &mtp.moe, sc.ref("x_shortcut"), rows);
            try tp.allReducePairedBf16F32(k, s, sc.ref("m_out"), rows * H, sc.ref("lat_sum"), rows * c.latent, sc.ref("tp_send"), sc.tp_send_bytes, sc.ref("tp_recv"), sc.tp_recv_bytes);
            try k.addRmsNorm(s, sc.ref("mtp_res"), sc.ref("m_out"), null, mtp.ffn_norm, sc.ref("x_ffn"), wide_args);
            try layer.runMoeRoutedExl3Finish(x, s, &mtp.moe, rows);
            try layer.runMoeShared(x, s, &mtp.moe, rows);
            if (mtp.moe.up_proj_sharded) {
                try k.addBf16Inplace(s, sc.ref("s_out"), sc.ref("f_out"), rows, H);
                try tp.allReduceBf16(k, s, sc.ref("s_out"), sc.ref("tp_recv"), sc.tp_recv_bytes, rows * H);
                mtp_upd = sc.ref("s_out");
                mtp_extra = null;
            } else {
                try tp.allReduceBf16(k, s, sc.ref("s_out"), sc.ref("tp_recv"), sc.tp_recv_bytes, rows * H);
            }
        } else if (sc.concurrent_moe and rows >= 17 and !tp.active()) {
            try sc.ev_fork.record(s);
            try sc.s_moe.wait(sc.ev_fork);
            try layer.runDsa(x, s, &mtp.dsa, arena.kv, arena.ix, mrows_ref, rows, max_pos, true);
            try layer.runMoeRouted(x, sc.s_moe, &mtp.moe, sc.ref("x_shortcut"), rows);
            try k.addRmsNorm(s, sc.ref("mtp_res"), sc.ref("m_out"), null, mtp.ffn_norm, sc.ref("x_ffn"), wide_args);
            try layer.runMoeShared(x, s, &mtp.moe, rows);
            try sc.ev_join.record(sc.s_moe);
            try s.wait(sc.ev_join);
        } else {
            try layer.runDsa(x, s, &mtp.dsa, arena.kv, arena.ix, mrows_ref, rows, max_pos, true);
            try tp.allReduceBf16(k, s, sc.ref("m_out"), sc.ref("tp_recv"), sc.tp_recv_bytes, rows * H);
            try k.addRmsNorm(s, sc.ref("mtp_res"), sc.ref("m_out"), null, mtp.ffn_norm, sc.ref("x_ffn"), wide_args);
            try layer.runMoe(x, s, &mtp.moe, sc.ref("x_shortcut"), rows);
        }
    } else {
        // Sequential MTP (Flash-422B): routed MoE & shared expert both read post-DSA x_ffn!
        try k.rmsNorm(s, sc.ref("mtp_res"), mtp.attn_norm, sc.ref("x_mixer"), rows, norm_args);
        try layer.runDsa(x, s, &mtp.dsa, arena.kv, arena.ix, mrows_ref, rows, max_pos, true);
        try tp.allReduceBf16(k, s, sc.ref("m_out"), sc.ref("tp_recv"), sc.tp_recv_bytes, rows * H);
        try k.addRmsNorm(s, sc.ref("mtp_res"), sc.ref("m_out"), null, mtp.ffn_norm, sc.ref("x_ffn"), wide_args);
        if (tp.active() and mtp.moe.exl3_moe != null) {
            // Fuse s_out (TP) + lat_sum (EP) into ONE RoCE all-gather!
            try layer.runMoeRoutedExl3Local(x, s, &mtp.moe, sc.ref("x_ffn"), rows);
            try layer.runMoeShared(x, s, &mtp.moe, rows);
            try tp.allReducePairedBf16F32(k, s, sc.ref("s_out"), rows * H, sc.ref("lat_sum"), rows * c.latent, sc.ref("tp_send"), sc.tp_send_bytes, sc.ref("tp_recv"), sc.tp_recv_bytes);
            try layer.runMoeRoutedExl3Finish(x, s, &mtp.moe, rows);
        } else {
            try layer.runMoe(x, s, &mtp.moe, sc.ref("x_ffn"), rows);
        }
    }
    try k.addRmsNorm(s, sc.ref("mtp_res"), mtp_upd, mtp_extra, mtp.final_norm, out_h_ref, wide_args);

    if (out_tok_ref) |tok_dst| {
        const last_h = out_h_ref.at(@as(usize, rows - 1) * H * 2);
        // Prefer exact LBF11 UTF-8 shortlist head; vocab-shard across TP ranks for worldx less DRAM!
        if (sc.draft_vocab > 0 and m.head.draft_lm_head != null and m.head.draft_lut != null and sc.draft_vocab <= m.head.draft_lm_head.?.rows()) {
            const dv = sc.draft_vocab;
            if (tp.active() and (dv % tp.world) == 0) {
                const dv_loc = dv / tp.world;
                const row0 = tp.rank * dv_loc;
                const dh_loc = m.head.draft_lm_head.?.sliceRows(row0, dv_loc);
                const lut_loc = m.head.draft_lut.?.at(@as(usize, row0) * 4);
                const da_loc = kernels.DenseArgs{ .K = H, .N = dv_loc, .rows = 1, .x_stride = H, .y_stride = dv_loc };
                if (try k.lmheadArgmaxLocalPairs(s, last_h, dh_loc, 0, lut_loc, sc.ref("argmax_part"), sc.ref("lmh_local_pairs"), da_loc)) {
                    try tp.allGatherArgmaxPairs(k, s, sc.ref("lmh_local_pairs"), sc.ref("tp_recv"), tok_dst, 1);
                }
            } else {
                const dh = m.head.draft_lm_head.?.sliceRows(0, dv);
                const da = kernels.DenseArgs{ .K = H, .N = dh.rows(), .rows = 1, .x_stride = H, .y_stride = dh.rows() };
                _ = try k.lmheadArgmaxR1(s, last_h, dh, null, m.head.draft_lut, sc.ref("argmax_part"), tok_dst, da);
            }
        } else if (tp.active() and m.head.lm_head_hi == null) {
            const v_loc = m.head.lm_head_local_v;
            const da_loc = kernels.DenseArgs{ .K = H, .N = v_loc, .rows = 1, .x_stride = H, .y_stride = v_loc };
            if (try k.lmheadArgmaxLocalPairs(s, last_h, m.head.lm_head_lo, m.head.lm_head_row_off, null, sc.ref("argmax_part"), sc.ref("lmh_local_pairs"), da_loc)) {
                try tp.allGatherArgmaxPairs(k, s, sc.ref("lmh_local_pairs"), sc.ref("tp_recv"), tok_dst, 1);
            }
        } else {
            const lo_n = m.head.lm_head_lo.rows();
            const draft_n: u32 = if (sc.draft_vocab > 0 and sc.draft_vocab <= lo_n) sc.draft_vocab else c.vocab;
            const da = kernels.DenseArgs{ .K = H, .N = draft_n, .rows = 1, .x_stride = H, .y_stride = draft_n };
            const w_hi: ?kernels.DenseWeight = if (draft_n <= lo_n) null else m.head.lm_head_hi;
            if (!try k.lmheadArgmaxR1(s, last_h, m.head.lm_head_lo, w_hi, null, sc.ref("argmax_part"), tok_dst, da)) {
                if (w_hi) |wh| {
                    try k.dense(s, last_h, m.head.lm_head_lo, sc.ref("logits"), true, .{ .K = H, .N = lo_n, .rows = 1, .x_stride = H, .y_stride = draft_n });
                    try k.dense(s, last_h, wh, sc.ref("logits").at(@as(usize, lo_n) * 4), true, .{ .K = H, .N = wh.rows(), .rows = 1, .x_stride = H, .y_stride = draft_n });
                } else {
                    try k.dense(s, last_h, m.head.lm_head_lo, sc.ref("logits"), true, da);
                }
                try k.argmaxF32(s, sc.ref("logits"), sc.ref("argmax_part"), tok_dst, 1, draft_n);
            }
        }
    }
}

pub fn encodeFusedMtpVerifyEx(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *const Scratch,
    s: Stream,
    sync_rows: u32,
    draft_depth: u32,
    mtp_pos: u32,
    tp: tp_mod.TpGroup,
) !void {
    const H: usize = m.c.hidden;
    const row_sz = @sizeOf(kernels.DsaRow);
    var cur_h = sc.ref("mtp_h_out");
    var mrow_idx: usize = 0;

    if (sync_rows > 0) {
        try encodeMtpEx(
            m,
            k,
            st,
            sc,
            s,
            sc.ref("mtp_sync_ids"),
            sc.ref("h_final"),
            sc.ref("mtp_mrows"),
            sc.ref("mtp_h_out"),
            sc.ref("ids").at(4),
            sync_rows,
            mtp_pos + sync_rows - 1,
            tp,
        );
        cur_h = sc.ref("mtp_h_out").at(@as(usize, sync_rows - 1) * H * 2);
        mrow_idx = sync_rows;
    }

    var ping: bool = true;
    var step_i: u32 = 1;
    while (step_i < draft_depth) : (step_i += 1) {
        const out_h = if (ping) sc.ref("mtp_h_b") else sc.ref("mtp_h_out");
        ping = !ping;
        const d_pos = mtp_pos + sync_rows + (step_i - 1);
        try encodeMtpEx(
            m,
            k,
            st,
            sc,
            s,
            sc.ref("ids").at(@as(usize, step_i) * 4),
            cur_h,
            sc.ref("mtp_mrows").at(mrow_idx * row_sz),
            out_h,
            sc.ref("ids").at(@as(usize, step_i + 1) * 4),
            1,
            d_pos,
            tp,
        );
        cur_h = out_h;
        mrow_idx += 1;
    }

    try encodeTarget(m, k, st, sc, s, .{ .logits_rows = draft_depth + 1, .argmax_only = true, .tp = tp });
}

pub fn encodeMtpTop4Ex(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *const Scratch,
    s: Stream,
    rows: u32,
    max_pos: u32,
    absorb_h_final: bool,
    mrows_off: usize,
    tp: tp_mod.TpGroup,
) !void {
    const H: usize = m.c.hidden;
    const h_in = if (absorb_h_final) sc.ref("h_final") else sc.ref("mtp_h_in");
    try encodeMtpEx(
        m,
        k,
        st,
        sc,
        s,
        sc.ref("mtp_sync_ids"),
        h_in,
        sc.ref("mtp_mrows").at(mrows_off),
        sc.ref("mtp_h_out"),
        null,
        rows,
        max_pos,
        tp,
    );
    const dh_full = m.head.draft_lm_head.?;
    const dv: u32 = if (sc.draft_vocab > 0 and sc.draft_vocab <= dh_full.rows()) sc.draft_vocab else dh_full.rows();
    const dh = dh_full.sliceRows(0, dv);
    const score_rows: u32 = if (absorb_h_final) 1 else rows;
    const score_h = if (absorb_h_final) sc.ref("mtp_h_out").at(@as(usize, rows - 1) * H * 2) else sc.ref("mtp_h_out");
    try k.dense(s, score_h, dh, sc.ref("logits"), true, .{
        .K = @intCast(H),
        .N = dv,
        .rows = score_rows,
        .x_stride = @intCast(H),
        .y_stride = dv,
    });
    try k.draftTop4Softmax(s, sc.ref("logits"), m.head.draft_lut, sc.ref("draft_top4"), score_rows, dv, dv);
}

pub fn encodeMtpTop4(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    st: *const State,
    sc: *const Scratch,
    s: Stream,
    rows: u32,
    max_pos: u32,
    absorb_h_final: bool,
    tp: tp_mod.TpGroup,
) !void {
    return encodeMtpTop4Ex(m, k, st, sc, s, rows, max_pos, absorb_h_final, 0, tp);
}

// CUDA Graph replay cache for zero-overhead decode, verify, draft, tree top-4, and fused MTP+verify.
const forward_graphs = @import("forward_graphs.zig");
pub const GraphKey = forward_graphs.GraphKey;
pub const GraphCache = forward_graphs.GraphCache;
