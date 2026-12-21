//! CUDA Graph capture and replay cache for NemoChonk decode, verify, and fused MTP steps.
const std = @import("std");
const cuda = @import("cuda");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const taps_mod = @import("taps.zig");
const tp_mod = @import("tp.zig");
const State = @import("state.zig").State;
const Scratch = @import("round.zig").Scratch;
const fwd = @import("forward.zig");

const Stream = cuda.Stream;
const ForwardOpts = fwd.ForwardOpts;
const encodeTarget = fwd.encodeTarget;
const encodeMtpEx = fwd.encodeMtpEx;
const encodeFusedMtpVerifyEx = fwd.encodeFusedMtpVerifyEx;
const encodeMtpTop4 = fwd.encodeMtpTop4;
const encodeMtpTop4Ex = fwd.encodeMtpTop4Ex;

pub const GraphKey = struct {
    kind: enum(u8) { decode_r1, verify_single, draft_chain, fused_mtp, mtp_top4, draft_fixed_tree },
    p1: u8 = 0,
    p2: u8 = 0,
    ctx_bucket: u8 = 0,
};

fn sparseBucket(active_len: u32, topk: u32, max_ctx: u32) struct { id: u8, len: u32 } {
    if (active_len <= topk) return .{ .id = 0, .len = 0 };
    var cap: u32 = 4096;
    var id: u8 = 1;
    while (cap < active_len and cap < max_ctx and id < 15) {
        cap <<= 1;
        id += 1;
    }
    return .{ .id = id, .len = @min(cap, max_ctx) };
}

pub const GraphCache = struct {
    const max_entries = 128;
    enabled: bool = true,
    allow_tp_graphs: bool = true,
    keys: [max_entries]GraphKey = undefined,
    execs: [max_entries]cuda.graph.Exec = undefined,
    len: usize = 0,

    fn canGraphTp(gc: *const GraphCache, tp: tp_mod.TpGroup, needs_full_logits: bool, logits_bytes: usize) bool {
        if (!tp.active()) return true;
        if (!gc.allow_tp_graphs) return false;
        const g = tp.group.?;
        if (g.fast == null and g.multi == null) return false;
        if (needs_full_logits) {
            const fits_fast = if (g.fast) |f| f.fits(logits_bytes) else false;
            const fits_multi = if (g.multi) |m| m.fits(m.ctx, logits_bytes) else false;
            if (!fits_fast and !fits_multi) return false;
        }
        return true;
    }

    pub fn deinit(gc: *GraphCache) void {
        for (gc.execs[0..gc.len]) |*e| e.deinit();
        gc.len = 0;
    }

    pub fn find(gc: *const GraphCache, key: GraphKey) ?cuda.graph.Exec {
        for (gc.keys[0..gc.len], gc.execs[0..gc.len]) |k, e| {
            if (std.meta.eql(k, key)) return e;
        }
        return null;
    }

    pub fn insert(gc: *GraphCache, key: GraphKey, exec: cuda.graph.Exec) void {
        if (gc.len < max_entries) {
            gc.keys[gc.len] = key;
            gc.execs[gc.len] = exec;
            gc.len += 1;
        } else {
            var tmp = exec;
            tmp.deinit();
        }
    }

    fn finishCapture(gc: *GraphCache, s: Stream, key: GraphKey) !bool {
        var g = try cuda.graph.endCapture(s);
        defer g.deinit();
        var exec = g.instantiate() catch |err| switch (err) {
            error.GraphNotPermitted => {
                gc.enabled = false;
                return false;
            },
            else => return err,
        };
        try exec.upload(s);
        try exec.launchOn(s);
        gc.insert(key, exec);
        return true;
    }

    pub fn runTargetDecode1(
        gc: *GraphCache,
        m: *const weights.Model,
        k: *const kernels.Kernels,
        st: *const State,
        sc: *Scratch,
        s: Stream,
        argmax_only: bool,
        taps: ?taps_mod.TapCtx,
        tp: tp_mod.TpGroup,
    ) !void {
        const bkt = sparseBucket(sc.max_pos + 1, m.c.dsa_topk, st.limits.max_ctx);
        const logits_bytes: usize = @as(usize, m.head.lm_head_local_v) * 4;
        if (!gc.enabled or !gc.canGraphTp(tp, !argmax_only, logits_bytes) or sc.nseg != 1 or sc.rows != 1 or !sc.gdp_commit_nokept) {
            try encodeTarget(m, k, st, sc, s, .{ .logits_rows = 1, .argmax_only = argmax_only, .taps = taps, .tp = tp });
            return;
        }
        const p2: u8 = @intCast(@as(u32, @intFromBool(argmax_only)) | (@as(u32, @intFromBool(taps != null)) << 1));
        const key = GraphKey{ .kind = .decode_r1, .p1 = 1, .p2 = p2, .ctx_bucket = bkt.id };
        if (gc.find(key)) |exec| {
            try exec.launchOn(s);
            return;
        }
        const prev_gm = sc.graph_mode;
        const prev_sl = sc.graph_sparse_len;
        sc.graph_mode = true;
        sc.graph_sparse_len = bkt.len;
        defer {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
        }
        try cuda.graph.beginCapture(s, .thread_local);
        encodeTarget(m, k, st, sc, s, .{ .logits_rows = 1, .argmax_only = argmax_only, .taps = taps, .tp = tp }) catch |err| {
            var g = cuda.graph.endCapture(s) catch null;
            if (g) |*gr| gr.deinit();
            return err;
        };
        if (!try gc.finishCapture(s, key)) {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
            try encodeTarget(m, k, st, sc, s, .{ .logits_rows = 1, .argmax_only = argmax_only, .taps = taps, .tp = tp });
        }
    }

    pub fn runVerifySingle(
        gc: *GraphCache,
        m: *const weights.Model,
        k: *const kernels.Kernels,
        st: *const State,
        sc: *Scratch,
        s: Stream,
        logits_rows: u32,
        argmax_only: bool,
        taps: ?taps_mod.TapCtx,
        tp: tp_mod.TpGroup,
    ) !void {
        const bkt = sparseBucket(sc.max_pos + 1, m.c.dsa_topk, st.limits.max_ctx);
        const logits_bytes: usize = @as(usize, logits_rows) * m.head.lm_head_local_v * 4;
        if (!gc.enabled or !gc.canGraphTp(tp, !argmax_only, logits_bytes) or sc.nseg != 1 or sc.rows > 16 or sc.gdp_commit_nokept) {
            try encodeTarget(m, k, st, sc, s, .{ .logits_rows = logits_rows, .argmax_only = argmax_only, .taps = taps, .tp = tp });
            return;
        }
        const p2: u8 = @intCast((logits_rows & 0x1F) | (@as(u32, @intFromBool(argmax_only)) << 5) | (@as(u32, @intFromBool(taps != null)) << 6));
        const key = GraphKey{ .kind = .verify_single, .p1 = @intCast(sc.rows), .p2 = p2, .ctx_bucket = bkt.id };
        if (gc.find(key)) |exec| {
            try exec.launchOn(s);
            return;
        }
        const prev_gm = sc.graph_mode;
        const prev_sl = sc.graph_sparse_len;
        sc.graph_mode = true;
        sc.graph_sparse_len = bkt.len;
        defer {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
        }
        try cuda.graph.beginCapture(s, .thread_local);
        encodeTarget(m, k, st, sc, s, .{ .logits_rows = logits_rows, .argmax_only = argmax_only, .taps = taps, .tp = tp }) catch |err| {
            var g = cuda.graph.endCapture(s) catch null;
            if (g) |*gr| gr.deinit();
            return err;
        };
        if (!try gc.finishCapture(s, key)) {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
            try encodeTarget(m, k, st, sc, s, .{ .logits_rows = logits_rows, .argmax_only = argmax_only, .taps = taps, .tp = tp });
        }
    }

    pub fn runFusedMtpVerifyEx(
        gc: *GraphCache,
        m: *const weights.Model,
        k: *const kernels.Kernels,
        st: *const State,
        sc: *Scratch,
        s: Stream,
        sync_rows: u32,
        draft_depth: u32,
        mtp_pos: u32,
        tp: tp_mod.TpGroup,
    ) !void {
        const bkt = sparseBucket(@max(sc.max_pos + 1, mtp_pos + sync_rows + draft_depth), m.c.dsa_topk, st.limits.max_ctx);
        if (!gc.enabled or !gc.canGraphTp(tp, false, 0) or sync_rows > 6 or draft_depth > 6) {
            try encodeFusedMtpVerifyEx(m, k, st, sc, s, sync_rows, draft_depth, mtp_pos, tp);
            return;
        }
        const key = GraphKey{ .kind = .fused_mtp, .p1 = @intCast(sync_rows), .p2 = @intCast(draft_depth), .ctx_bucket = bkt.id };
        if (gc.find(key)) |exec| {
            try exec.launchOn(s);
            return;
        }
        const prev_gm = sc.graph_mode;
        const prev_sl = sc.graph_sparse_len;
        sc.graph_mode = true;
        sc.graph_sparse_len = bkt.len;
        defer {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
        }
        try cuda.graph.beginCapture(s, .thread_local);
        encodeFusedMtpVerifyEx(m, k, st, sc, s, sync_rows, draft_depth, mtp_pos, tp) catch |err| {
            var g = cuda.graph.endCapture(s) catch null;
            if (g) |*gr| gr.deinit();
            return err;
        };
        if (!try gc.finishCapture(s, key)) {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
            try encodeFusedMtpVerifyEx(m, k, st, sc, s, sync_rows, draft_depth, mtp_pos, tp);
        }
    }

    pub fn runDraftChain(
        gc: *GraphCache,
        m: *const weights.Model,
        k: *const kernels.Kernels,
        st: *const State,
        sc: *Scratch,
        s: Stream,
        sync_rows: u32,
        depth: u32,
        mtp_start: u32,
        tp: tp_mod.TpGroup,
    ) !void {
        const row_sz = @sizeOf(kernels.DsaRow);
        const encodeBody = struct {
            fn go(
                mm: *const weights.Model,
                kk: *const kernels.Kernels,
                stt: *const State,
                scc: *const Scratch,
                ss: Stream,
                sr: u32,
                dep: u32,
                ms: u32,
                tpg: tp_mod.TpGroup,
            ) !void {
                try encodeMtpEx(
                    mm,
                    kk,
                    stt,
                    scc,
                    ss,
                    scc.ref("mtp_sync_ids"),
                    scc.ref("h_final"),
                    scc.ref("mtp_mrows"),
                    scc.ref("mtp_h_out"),
                    if (dep >= 1) scc.ref("ids").at(4) else null,
                    sr,
                    ms + sr - 1,
                    tpg,
                );
                if (dep > 1) {
                    const hh: usize = mm.c.hidden;
                    var cur_h = scc.ref("mtp_h_out").at(@as(usize, sr - 1) * hh * 2);
                    var ping: bool = true;
                    for (1..dep) |step_i| {
                        const out_h = if (ping) scc.ref("mtp_h_b") else scc.ref("mtp_h_out");
                        ping = !ping;
                        const d_pos = ms + sr + @as(u32, @intCast(step_i - 1));
                        try encodeMtpEx(
                            mm,
                            kk,
                            stt,
                            scc,
                            ss,
                            scc.ref("ids").at(step_i * 4),
                            cur_h,
                            scc.ref("mtp_mrows").at((sr + step_i - 1) * row_sz),
                            out_h,
                            scc.ref("ids").at((step_i + 1) * 4),
                            1,
                            d_pos,
                            tpg,
                        );
                        cur_h = out_h;
                    }
                }
            }
        }.go;

        const bkt = sparseBucket(mtp_start + sync_rows + depth, m.c.dsa_topk, st.limits.max_ctx);
        if (!gc.enabled or !gc.canGraphTp(tp, false, 0) or sync_rows == 0 or sync_rows > 8 or depth > 8) {
            try encodeBody(m, k, st, sc, s, sync_rows, depth, mtp_start, tp);
            return;
        }
        const key = GraphKey{ .kind = .draft_chain, .p1 = @intCast(sync_rows), .p2 = @intCast(depth), .ctx_bucket = bkt.id };
        if (gc.find(key)) |exec| {
            try exec.launchOn(s);
            return;
        }
        const prev_gm = sc.graph_mode;
        const prev_sl = sc.graph_sparse_len;
        sc.graph_mode = true;
        sc.graph_sparse_len = bkt.len;
        defer {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
        }
        try cuda.graph.beginCapture(s, .thread_local);
        encodeBody(m, k, st, sc, s, sync_rows, depth, mtp_start, tp) catch |err| {
            var g = cuda.graph.endCapture(s) catch null;
            if (g) |*gr| gr.deinit();
            return err;
        };
        if (!try gc.finishCapture(s, key)) {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
            try encodeBody(m, k, st, sc, s, sync_rows, depth, mtp_start, tp);
        }
    }

    pub fn runMtpTop4(
        gc: *GraphCache,
        m: *const weights.Model,
        k: *const kernels.Kernels,
        st: *const State,
        sc: *Scratch,
        s: Stream,
        rows: u32,
        max_pos: u32,
        absorb_h_final: bool,
        tp: tp_mod.TpGroup,
    ) !void {
        const bkt = sparseBucket(max_pos + 1, m.c.dsa_topk, st.limits.max_ctx);
        const max_r: u32 = if (absorb_h_final) 8 else 4;
        if (!gc.enabled or !gc.canGraphTp(tp, false, 0) or rows == 0 or rows > max_r or m.head.draft_lm_head == null) {
            try encodeMtpTop4(m, k, st, sc, s, rows, max_pos, absorb_h_final, tp);
            return;
        }
        const key = GraphKey{ .kind = .mtp_top4, .p1 = @intCast(rows), .p2 = @intFromBool(absorb_h_final), .ctx_bucket = bkt.id };
        if (gc.find(key)) |exec| {
            try exec.launchOn(s);
            return;
        }
        const prev_gm = sc.graph_mode;
        const prev_sl = sc.graph_sparse_len;
        sc.graph_mode = true;
        sc.graph_sparse_len = bkt.len;
        defer {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
        }
        try cuda.graph.beginCapture(s, .thread_local);
        encodeMtpTop4(m, k, st, sc, s, rows, max_pos, absorb_h_final, tp) catch |err| {
            var g = cuda.graph.endCapture(s) catch null;
            if (g) |*gr| gr.deinit();
            return err;
        };
        if (!try gc.finishCapture(s, key)) {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
            try encodeMtpTop4(m, k, st, sc, s, rows, max_pos, absorb_h_final, tp);
        }
    }

    /// Single-CUDA-Graph zero-host-sync GPU Tree-MTP drafter (shapes: 5=d3-5n, 6=d4-6n, 7=d3-7n, 74=d4-7n).
    pub fn runDraftFixedTree(
        gc: *GraphCache,
        m: *const weights.Model,
        k: *const kernels.Kernels,
        st: *const State,
        sc: *Scratch,
        s: Stream,
        sync_rows: u32,
        shape: u8,
        mtp_start: u32,
        tp: tp_mod.TpGroup,
    ) !void {
        const row_sz = @sizeOf(kernels.DsaRow);
        const encodeBody = struct {
            fn packE(a: u32, b: u32, c: u32, d: u32) u32 {
                return a | (b << 8) | (c << 16) | (d << 24);
            }
            fn packN(hr: u32, tr: u32, kk: u32) u32 {
                return (hr << 8) | (tr << 2) | kk;
            }
            fn go(
                mm: *const weights.Model,
                kk: *const kernels.Kernels,
                stt: *const State,
                scc: *const Scratch,
                ss: Stream,
                sr: u32,
                sh: u8,
                ms: u32,
                tpg: tp_mod.TpGroup,
            ) !void {
                const H = mm.c.hidden;
                const d1_n: u32 = if (sh == 7 or sh == 74) 2 else 1;
                const has_d3 = (sh == 54 or sh == 6 or sh == 74);
                const base = ms + sr;
                // Depth 0: absorb sync_rows -> top4[0]
                try encodeMtpTop4Ex(mm, kk, stt, scc, ss, sr, base - 1, true, 0, tpg);
                const n0_spec: u32 = if (d1_n == 2)
                    packN(sr - 1, 0, 0) | (packN(sr - 1, 0, 1) << 16)
                else
                    packN(sr - 1, 0, 0);
                // Emit [t0, t1] -> sc.ids[1..2], prepare Depth 1
                try kk.mtpTreeStep(ss, scc.ref("draft_top4"), scc.ref("mtp_h_out"), scc.ref("mtp_h_in"), scc.ref("mtp_sync_ids"), scc.ref("ids").at(4), H, 2, packE(0, 1, 0, 0), d1_n, n0_spec);

                // Depth 1: 1 row (t0) or 2 rows (t0, t1)
                try encodeMtpTop4Ex(mm, kk, stt, scc, ss, d1_n, base + d1_n - 1, false, sr * row_sz, tpg);
                const d1_emit_n: u32 = if (sh == 4 or sh == 54) 1 else if (d1_n == 2) 3 else 2;
                const d1_emit_spec: u32 = if (d1_n == 2) packE(0, 1, 4, 0) else packE(0, 1, 0, 0);
                // Emit [t00, t01 (, t10)] -> sc.ids[3..], prepare Depth 2 (1 row: t00 from h_out[0])
                try kk.mtpTreeStep(ss, scc.ref("draft_top4"), scc.ref("mtp_h_out"), scc.ref("mtp_h_in"), scc.ref("mtp_sync_ids"), scc.ref("ids").at(12), H, d1_emit_n, d1_emit_spec, 1, packN(0, 0, 0));

                // Depth 2: 1 row (t00)
                try encodeMtpTop4Ex(mm, kk, stt, scc, ss, 1, base + d1_n, false, (sr + d1_n) * row_sz, tpg);
                const d2_out_off: usize = (1 + 2 + d1_emit_n) * 4;
                if (has_d3) {
                    // Emit t000, prepare Depth 3 (1 row: t000 from h_out[0])
                    try kk.mtpTreeStep(ss, scc.ref("draft_top4"), scc.ref("mtp_h_out"), scc.ref("mtp_h_in"), scc.ref("mtp_sync_ids"), scc.ref("ids").at(d2_out_off), H, 1, packE(0, 0, 0, 0), 1, packN(0, 0, 0));
                    // Depth 3: 1 row (t000) -> emit t0000
                    try encodeMtpTop4Ex(mm, kk, stt, scc, ss, 1, base + d1_n + 1, false, (sr + d1_n + 1) * row_sz, tpg);
                    try kk.mtpTreeStep(ss, scc.ref("draft_top4"), scc.ref("mtp_h_out"), scc.ref("mtp_h_in"), scc.ref("mtp_sync_ids"), scc.ref("ids").at(d2_out_off + 4), H, 1, packE(0, 0, 0, 0), 0, 0);
                } else {
                    const d2_emit_n: u32 = if (sh == 7) 2 else 1;
                    try kk.mtpTreeStep(ss, scc.ref("draft_top4"), scc.ref("mtp_h_out"), scc.ref("mtp_h_in"), scc.ref("mtp_sync_ids"), scc.ref("ids").at(d2_out_off), H, d2_emit_n, packE(0, 1, 0, 0), 0, 0);
                }
            }
        }.go;

        const bkt = sparseBucket(mtp_start + sync_rows + 6, m.c.dsa_topk, st.limits.max_ctx);
        if (!gc.enabled or !gc.canGraphTp(tp, false, 0) or sync_rows == 0 or sync_rows > 8 or m.head.draft_lm_head == null) {
            try encodeBody(m, k, st, sc, s, sync_rows, shape, mtp_start, tp);
            return;
        }
        const key = GraphKey{ .kind = .draft_fixed_tree, .p1 = @intCast(sync_rows), .p2 = shape, .ctx_bucket = bkt.id };
        if (gc.find(key)) |exec| {
            try exec.launchOn(s);
            return;
        }
        const prev_gm = sc.graph_mode;
        const prev_sl = sc.graph_sparse_len;
        sc.graph_mode = true;
        sc.graph_sparse_len = bkt.len;
        defer {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
        }
        try cuda.graph.beginCapture(s, .thread_local);
        encodeBody(m, k, st, sc, s, sync_rows, shape, mtp_start, tp) catch |err| {
            var g = cuda.graph.endCapture(s) catch null;
            if (g) |*gr| gr.deinit();
            return err;
        };
        if (!try gc.finishCapture(s, key)) {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
            try encodeBody(m, k, st, sc, s, sync_rows, shape, mtp_start, tp);
        }
    }
};
