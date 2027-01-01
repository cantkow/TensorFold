//! Per-token confidence-pruned Dynamic Speculative Tree-MTP (`Dyn16_adp`), tree verify, and O(0) commit.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const be = lanes.backend;
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const State = @import("state.zig").State;
const Scratch = @import("round.zig").Scratch;
const forward = @import("forward.zig");
const layer = @import("layer.zig");
const prefill_mod = @import("backend_prefill.zig");
const Metal = @import("backend.zig").Metal;
const window = @import("backend.zig").window;

pub const TreeCfg = struct {
    max_nodes: u32 = 15,
    max_depth: u8 = 7,
    beam_w0: u32 = 6,
    beam_w: u32 = 4,
    stop_thresh: f32 = 0.08,
    node_prune: f32 = 0.015,
    d0_vocab: u32 = 49152,
    deep_vocab: u32 = 24576,
    cb1_levels: u32 = 2,
    cb2_thresh: f32 = 0.18,
    cb3_thresh: f32 = 0.14,
    cal: f32 = 1.15,
    d1_bn: u32 = 2,
    use_cost_prune: bool = true,
};

pub const PendingCommit = struct { slot: u32, prefix_len: u32, accepted_node: i32, n_accept: u32 };

pub const TreeOut = struct {
    count: u32 = 0,
    levels: u32 = 0,
    tokens: [window]u32 = @splat(0),
    parents: [window]i32 = @splat(-1),
};

const TreeCand = extern struct {
    token: u32,
    parent: i32,
    depth: u32,
    cum_p: f32,
    h_slot: u32,
    _pad: u32,
    anc: u64,
};

const lbf = @import("kernels_lbf11.zig");

const TreeStateFull = extern struct {
    hdr: lbf.TreeStateHdr,
    cands: [160]TreeCand,
};

comptime {
    if (@sizeOf(lbf.TreeStateHdr) != 296 or @sizeOf(TreeCand) != 32 or @offsetOf(TreeStateFull, "cands") != 296)
        @compileError("TreeStateFull ABI mismatch with wide_res.metal TreeState");
}

// Calibrated exact LBF11+MXFP4 FullTarget verify latency (ms) by rows = 1 + M_draft.
const verify_ms_table = [17]f32{
    9.28,  9.28,  10.45, 11.13, 11.80, 12.25, 12.71, 13.16, 13.61,
    14.29, 14.98, 15.66, 16.34, 16.93, 17.52, 18.10, 18.69,
};
const flash_verify_ms_table = [17]f32{
    30.41, 30.41, 34.51, 37.10, 39.61, 41.80, 44.00, 46.20, 48.35,
    51.80, 55.25, 58.70, 62.14, 67.95, 73.75, 79.55, 85.36,
};
// Calibrated EXL3 dead-neuron-pruned Flash-422B FullTarget verify latency (ms) by rows = 1 + M_draft (1..32).
// Note: rows=17..32 crosses the 16-row slice boundary (2x LBF11 LMHead/gateDown/up + m32 EXL3 + gdp_r32), ~+7.1ms step then +0.71ms/row.
const flash_exl3_verify_ms_table = [33]f32{
    18.64, 18.64, 22.12, 24.22, 26.33, 27.33, 28.33, 29.33, 30.34,
    31.24, 32.14, 33.03, 33.93, 34.79, 35.66, 36.52, 37.39, 43.05,
    43.76, 44.47, 45.18, 45.89, 46.60, 47.31, 48.02, 48.73, 49.44,
    50.15, 50.86, 51.57, 52.28, 52.99, 53.70,
};

fn runCb(cb: mtl.CommandBuffer) !void {
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.NemochonkGpuFailed;
}

/// Throughput-optimal CPU tree selection (<2us); any prefix of (cum_p desc, depth asc) is parent-closed.
fn selectOptimalTree(st: *const TreeStateFull, max_nodes: u32, cal: f32, t_draft_ms: f32, is_flash: bool, has_exl3: bool) TreeOut {
    const vms: []const f32 = if (is_flash and has_exl3) &flash_exl3_verify_ms_table else if (is_flash) &flash_verify_ms_table else &verify_ms_table;
    const max_cap: usize = if (is_flash and has_exl3) 31 else 15;
    const nc: usize = @min(st.hdr.ncands, 160);
    if (nc == 0 or max_nodes == 0) return .{ .levels = st.hdr.levels_used };
    const max_m: usize = @min(@min(max_nodes, max_cap), nc);

    var ord: [160]u32 = undefined;
    for (0..nc) |i| ord[i] = @intCast(i);
    for (0..max_m) |i| {
        var best = i;
        for (i + 1..nc) |j| {
            const ca = st.cands[ord[j]];
            const cb = st.cands[ord[best]];
            if (ca.cum_p > cb.cum_p or (ca.cum_p == cb.cum_p and ca.depth < cb.depth)) best = j;
        }
        const tmp = ord[i];
        ord[i] = ord[best];
        ord[best] = tmp;
    }

    var best_m: usize = 1;
    var best_tps: f32 = -1.0;
    var ev: f32 = 0.0;
    for (0..max_m) |i| {
        ev += cal * st.cands[ord[i]].cum_p;
        const m = i + 1;
        const tps = (1.0 + ev) / (t_draft_ms + vms[m + 1]);
        if (tps > best_tps) {
            best_tps = tps;
            best_m = m;
        }
    }
    var ch: [window]u32 = undefined;
    for (0..best_m) |i| ch[i] = ord[i];
    // Topological sort: depth asc, then cum_p desc.
    for (1..best_m) |i| {
        const key = ch[i];
        const ck = st.cands[key];
        var j: usize = i;
        while (j > 0) : (j -= 1) {
            const cj = st.cands[ch[j - 1]];
            if (cj.depth > ck.depth or (cj.depth == ck.depth and cj.cum_p < ck.cum_p)) {
                ch[j] = ch[j - 1];
            } else break;
        }
        ch[j] = key;
    }

    var res = TreeOut{ .count = @intCast(best_m), .levels = st.hdr.levels_used };
    for (0..best_m) |i| {
        const ci = st.cands[ch[i]];
        res.tokens[i] = ci.token;
        var np: i32 = -1;
        if (ci.parent >= 0) {
            const up: u32 = @intCast(ci.parent);
            for (0..i) |k_idx| {
                if (ch[k_idx] == up) {
                    np = @intCast(k_idx);
                    break;
                }
            }
        }
        res.parents[i] = np;
    }
    return res;
}

fn encodeLevel(
    model: *const weights.Model,
    k: *const kernels.Kernels,
    state: *const State,
    sc: *const Scratch,
    enc: mtl.ComputeEncoder,
    lut_ref: kernels.Ref,
    slot: u32,
    prefix_after_sync: u32,
    q_off: u32,
    bn: u32,
    v_deep: u32,
    ba: lbf.TreeBeamArgs,
) void {
    const H: u32 = model.c.hidden;
    k.gatherBf16Rows(enc, sc.ref("mtp_tree_h"), sc.ref("mtp_tree_h_idx"), sc.ref("mtp_tree_h_in"), bn, H);
    layer.sync(enc);
    const out_h_ref = sc.ref("mtp_tree_h").at(@as(usize, 1 + q_off) * H * 2);
    forward.encodeMtpTreeLevel(
        model,
        k,
        state,
        sc,
        enc,
        sc.ref("mtp_draft_ids"),
        sc.ref("mtp_tree_h_in"),
        sc.ref("mtp_tree_qkv"),
        q_off,
        sc.ref("mtp_tree_anc"),
        sc.ref("tree_ix_mrows"),
        out_h_ref,
        bn,
        slot,
        prefix_after_sync,
    );
    layer.sync(enc);
    k.shortlistTop6(enc, out_h_ref, model.head.draft_head, sc.ref("short_vals"), sc.ref("short_ids"), sc.ref("short_lse"), sc.ref("short_out_ids"), sc.ref("short_out_probs"), bn, H, v_deep);
    layer.sync(enc);
    k.lbf11.treeBeamStep(enc, sc.ref("short_out_ids"), sc.ref("short_out_probs"), lut_ref, sc.ref("mtp_tree_state"), sc.ref("mtp_draft_ids"), sc.ref("mtp_tree_h_idx"), sc.ref("mtp_tree_anc"), ba);
}

/// Adaptive multi-stage zero-sync GPU dynamic tree drafter + exact cost-model pruning.
pub fn growDynamicTree(
    model: *const weights.Model,
    k: *const kernels.Kernels,
    state: *const State,
    sc: *Scratch,
    queue: mtl.Queue,
    slot: u32,
    sync_rows: u32,
    mtp_start: u32,
    cfg: TreeCfg,
    pending_commit: ?PendingCommit,
) !TreeOut {
    const c = &model.c;
    const H: usize = c.hidden;
    const head = &model.head;
    const v_full = head.draft_head.N;
    const v_d0: u32 = @min(cfg.d0_vocab, v_full);
    const v_deep: u32 = @min(cfg.deep_vocab, v_full);
    const is_large = (c.hidden >= 4096);
    const is_flash_exl3 = is_large and model.has_exl3;
    const max_nodes_cap: u32 = if (is_flash_exl3) 31 else 15;
    const max_nodes: u32 = @min(cfg.max_nodes, max_nodes_cap);
    const bw: u32 = @min(cfg.beam_w, 4);
    const stride_k: u32 = if (head.draft_head.q4_draft != null or head.draft_head.lbf11 != null) 6 else 4;
    const has_lut: u32 = @intFromBool(head.short_to_vocab != null);
    const lut_ref: kernels.Ref = if (head.short_to_vocab) |b| .{ .buf = b } else sc.ref("mtp_draft_ids");

    const mr = sc.mtp_mrows.slice(kernels.DsaRow, sync_rows);
    for (0..sync_rows) |j| mr[j] = .{ .slot = slot, .pos = mtp_start + @as(u32, @intCast(j)) };
    const h_idx = sc.mtp_tree_h_idx.slice(u32, 64);
    h_idx[63] = sync_rows - 1;
    const prefix_after_sync: u32 = mtp_start + sync_rows;
    const pref_last: u32 = if (prefix_after_sync > 0) prefix_after_sync - 1 else 0;
    const ix_mr = sc.tree_ix_mrows.slice(kernels.DsaRow, 4);
    for (0..4) |j| ix_mr[j] = .{ .slot = slot, .pos = pref_last };

    const base_ba = lbf.TreeBeamArgs{
        .d = 0,
        .bn_prev = bw,
        .next_bn = bw,
        .beam_w = bw,
        .beam_w0 = @min(cfg.beam_w0, 6),
        .stride_k = stride_k,
        .v_short = v_d0,
        .max_nodes = max_nodes,
        .has_lut = has_lut,
        .node_prune = cfg.node_prune,
        .stop_thresh = cfg.stop_thresh,
        .verify_base_ms = if (is_large and model.has_exl3) 20.5 else if (is_large) 33.5 else 0.0,
        .verify_slope_ms = if (is_large and model.has_exl3) 0.96 else if (is_large) 2.25 else 0.0,
    };

    const cb1_levels: u32 = if (max_nodes == 0) 0 else @min(@as(u32, cfg.max_depth), @max(@min(cfg.cb1_levels, 4), 1));
    const cb1_bns = [_]u32{ 1, @min(bw, cfg.d1_bn), if (is_large) 1 else @min(bw, 2), if (is_large) 1 else @min(bw, 2) };
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        if (pending_commit) |pc| {
            forward.encodeTreeCommit(model, k, state, sc, enc, pc.slot, pc.prefix_len, pc.accepted_node, pc.n_accept);
        }
        forward.encodeMtpEx(model, k, state, sc, enc, sc.ref("mtp_sync_ids"), sc.ref("h_final"), sc.ref("mtp_mrows"), sc.ref("mtp_h_out"), null, sync_rows, mtp_start + sync_rows - 1);
        if (cb1_levels > 0) {
            layer.sync(enc);
            const root_h = sc.ref("mtp_h_out").at(@as(usize, sync_rows - 1) * H * 2);
            k.gatherBf16Rows(enc, sc.ref("mtp_h_out"), sc.ref("mtp_tree_h_idx").at(63 * 4), sc.ref("mtp_tree_h"), 1, @intCast(H));
            k.shortlistTop6(enc, root_h, head.draft_head, sc.ref("short_vals"), sc.ref("short_ids"), sc.ref("short_lse"), sc.ref("short_out_ids"), sc.ref("short_out_probs"), 1, @intCast(H), v_d0);
            layer.sync(enc);
            var ba0 = base_ba;
            ba0.beam_w = cb1_bns[1];
            ba0.next_bn = cb1_bns[1];
            k.lbf11.treeBeamInit(enc, sc.ref("short_out_ids"), sc.ref("short_out_probs"), lut_ref, sc.ref("mtp_tree_state"), sc.ref("mtp_draft_ids"), sc.ref("mtp_tree_h_idx"), sc.ref("mtp_tree_anc"), ba0);
            var q_off: u32 = 0;
            for (1..cb1_levels) |di| {
                layer.sync(enc);
                const cur_bn = cb1_bns[di];
                const nxt_bn: u32 = if (di + 1 < cb1_levels) cb1_bns[di + 1] else @min(bw, 2);
                var ba = base_ba;
                ba.d = @intCast(di);
                ba.bn_prev = cur_bn;
                ba.beam_w = nxt_bn;
                ba.next_bn = nxt_bn;
                ba.v_short = v_deep;
                encodeLevel(model, k, state, sc, enc, lut_ref, slot, prefix_after_sync, q_off, cur_bn, v_deep, ba);
                q_off += cur_bn;
            }
            if (!cfg.use_cost_prune) {
                layer.sync(enc);
                k.lbf11.treeFinalize(enc, sc.ref("mtp_tree_state"), base_ba);
            }
        }
        enc.end();
        try runCb(cb);
    }
    if (cb1_levels == 0) return .{};

    const st_full = &sc.mtp_tree_state.slice(TreeStateFull, 1)[0];
    const st_hdr = &st_full.hdr;
    var cur_d: u32 = cb1_levels;
    const head_rate: f32 = if (head.draft_head.q4_draft != null) 210000.0 else 85000.0;
    const head_d0_ms: f32 = @as(f32, @floatFromInt(v_d0)) / head_rate;
    const head_deep_ms: f32 = @as(f32, @floatFromInt(v_deep)) / head_rate;
    var draft_ms: f32 = if (is_large)
        (0.85 + head_d0_ms) + (0.70 + head_deep_ms) * @as(f32, @floatFromInt(cb1_levels - 1))
    else
        0.80 + 0.65 * @as(f32, @floatFromInt(cb1_levels - 1));

    // CB 2 (mid levels): only launch if the frontier survives above cb2_thresh.
    const cb2_limit: u32 = if (cb1_levels >= 3) @min(@as(u32, cfg.max_depth), cb1_levels + 2) else @min(@as(u32, cfg.max_depth), 4);
    if (cur_d < cb2_limit and st_hdr.flen > 0 and st_hdr.best_fp >= cfg.cb2_thresh) {
        const end_d: u32 = cb2_limit;
        var q_off: u32 = st_hdr.qkv_cursor;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        var d: u32 = cur_d;
        if (is_large) draft_ms += 0.15;
        while (d < end_d and q_off + 2 <= 47) : (d += 1) {
            const cur_bn: u32 = if (d == cur_d) @min(if (is_large and cb1_levels >= 3) @as(u32, 1) else @min(bw, 2), st_hdr.flen) else if (is_large) 1 else @min(bw, 2);
            const nxt_bn: u32 = if (is_large) 1 else @min(bw, 2);
            var ba = base_ba;
            ba.d = d;
            ba.bn_prev = cur_bn;
            ba.beam_w = nxt_bn;
            ba.next_bn = nxt_bn;
            ba.v_short = v_deep;
            encodeLevel(model, k, state, sc, enc, lut_ref, slot, prefix_after_sync, q_off, cur_bn, v_deep, ba);
            q_off += cur_bn;
            layer.sync(enc);
            draft_ms += if (is_large) (0.65 + head_deep_ms) else 0.60;
        }
        if (!cfg.use_cost_prune) k.lbf11.treeFinalize(enc, sc.ref("mtp_tree_state"), base_ba);
        enc.end();
        try runCb(cb);
        cur_d = end_d;
    }

    // CB 3 (deep confident burst d=4..6 or d=5..6): ONLY if frontier is still confident above cb3_thresh!
    if (cur_d >= cb2_limit and cur_d < cfg.max_depth and st_hdr.flen > 0 and st_hdr.best_fp >= cfg.cb3_thresh) {
        const end_d: u32 = @min(@as(u32, cfg.max_depth), cur_d + 3);
        var q_off: u32 = st_hdr.qkv_cursor;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        var d: u32 = cur_d;
        if (is_large) draft_ms += 0.15;
        while (d < end_d and q_off + 2 <= 47) : (d += 1) {
            const cur_bn: u32 = if (d == cur_d) @min(if (is_large) @as(u32, 1) else @min(bw, 2), st_hdr.flen) else 1;
            const nxt_bn: u32 = 1;
            var ba = base_ba;
            ba.d = d;
            ba.bn_prev = cur_bn;
            ba.beam_w = nxt_bn;
            ba.next_bn = nxt_bn;
            ba.v_short = v_deep;
            encodeLevel(model, k, state, sc, enc, lut_ref, slot, prefix_after_sync, q_off, cur_bn, v_deep, ba);
            q_off += cur_bn;
            layer.sync(enc);
            draft_ms += if (is_large) (0.60 + head_deep_ms) else 0.55;
        }
        if (!cfg.use_cost_prune) k.lbf11.treeFinalize(enc, sc.ref("mtp_tree_state"), base_ba);
        enc.end();
        try runCb(cb);
        cur_d = end_d;
    }

    if (cfg.use_cost_prune) {
        return selectOptimalTree(st_full, max_nodes, cfg.cal, draft_ms, model.c.hidden >= 4096, model.has_exl3);
    }
    var res = TreeOut{ .count = @min(st_hdr.out_count, max_nodes_cap), .levels = st_hdr.levels_used };
    for (0..res.count) |i| {
        res.tokens[i] = st_hdr.out_tokens[i];
        res.parents[i] = st_hdr.out_parents[i];
    }
    return res;
}

pub fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) !void {
    const m = Metal.fromPtr(ptr);
    if (!m.use_mtp) {
        for (requests) |r| if (r.depth != 0 or r.lanes != null) return error.NemochonkNoDraftHead;
        return;
    }
    try m.finishPendingDraft();
    const H: usize = m.graph.c.hidden;

    for (requests) |r| {
        const slot = try m.find(r.stream);
        const rec = &m.slots[slot];
        var sync_rows: u32 = 0;
        var mtp_start: u32 = rec.mtp_pos;
        if (r.rows == null) {
            const tok0: u32 = if (r.first) |f| switch (f) {
                .value => |v| v,
                .handle => |h| try m.readHandle(h),
            } else if (r.follow.len > 0) r.follow[0] else return error.NemochonkDraftArgs;
            m.scratch.mtp_sync_ids.slice(u32, 1)[0] = tok0;
            @memcpy(m.scratch.h_final.slice(u8, H * 2), m.hLastBytes(slot));
            sync_rows = 1;
            mtp_start = if (r.start > 0) @as(u32, @intCast(r.start)) - 1 else 0;
        } else {
            const rows = r.rows.?;
            if (rows.len == 0 or rows.len != r.follow.len or rows.len > window) return error.NemochonkDraftArgs;
            sync_rows = @intCast(rows.len);
            @memcpy(m.scratch.mtp_sync_ids.slice(u32, sync_rows), r.follow);
            const src_all = m.slot_verify_h.slice(u8, m.slots.len * window * H * 2)[@as(usize, slot) * window * H * 2 ..][0 .. window * H * 2];
            const dst_all = m.scratch.h_final.slice(u8, sync_rows * H * 2);
            for (rows, 0..) |row_idx, j| {
                if (row_idx >= window) return error.NemochonkDraftArgs;
                @memcpy(dst_all[j * H * 2 ..][0 .. H * 2], src_all[@as(usize, row_idx) * H * 2 ..][0 .. H * 2]);
            }
            mtp_start = @intCast(r.start);
        }

        const room: u32 = if (mtp_start + sync_rows < m.state.limits.max_ctx)
            m.state.limits.max_ctx - (mtp_start + sync_rows)
        else
            0;
        const is_large = (m.graph.c.hidden >= 4096);
        const is_flash_exl3 = is_large and m.graph.model.has_exl3;
        const max_cap: u32 = if (is_flash_exl3) 31 else 15;
        const want_nodes: u32 = if (r.depth == 0 or room == 0) 0 else if (requests.len > 1) @min(r.depth, 4) else @min(max_cap, room);
        const cfg: TreeCfg = if (requests.len > 1)
            .{
                .max_nodes = want_nodes,
                .max_depth = @intCast(@min(want_nodes, 4)),
                .beam_w = 1,
                .stop_thresh = 0.0,
                .node_prune = 0.0,
                .cb1_levels = 4,
                .use_cost_prune = false,
            }
        else if (is_flash_exl3)
            .{
                .max_nodes = @min(want_nodes, 7),
                .max_depth = @intCast(@min(@as(u32, 6), @max(room, 1))),
                .d0_vocab = 65536,
                .deep_vocab = 65536,
                .cb1_levels = 3,
                .cb2_thresh = 0.22,
                .cb3_thresh = 0.35,
                .use_cost_prune = true,
            }
        else if (is_large)
            .{
                .max_nodes = @min(want_nodes, 15),
                .max_depth = @intCast(@min(@as(u32, 7), @max(room, 1))),
                .d0_vocab = 65536,
                .deep_vocab = 32768,
                .cb1_levels = 2,
                .cb2_thresh = 0.18,
                .cb3_thresh = 0.30,
                .use_cost_prune = true,
            }
        else
            .{
                .max_nodes = @min(want_nodes, 15),
                .max_depth = @intCast(@min(@as(u32, 7), @max(room, 1))),
            };

        const pc: ?PendingCommit = if (m.pending_commit) |c0| blk: {
            if (c0.slot == slot) {
                m.pending_commit = null;
                break :blk c0;
            }
            try m.flushPendingCommit();
            break :blk null;
        } else null;
        const out = try growDynamicTree(&m.graph.model, m.k, &m.state, &m.scratch, m.queue, slot, sync_rows, mtp_start, cfg, pc);
        rec.mtp_pos = mtp_start + sync_rows;
        rec.held_count = out.count;
        @memcpy(rec.held[0..out.count], out.tokens[0..out.count]);
        @memcpy(rec.held_parents[0..out.count], out.parents[0..out.count]);
    }
}

pub fn treeFn(ptr: *anyopaque, s: *lanes.Stream, gpa: std.mem.Allocator) !?lanes.stream.Held {
    const m = Metal.fromPtr(ptr);
    try m.finishPendingDraft();
    const slot = try m.find(s);
    const rec = &m.slots[slot];
    if (rec.held_count == 0) return null;
    const n: usize = rec.held_count;
    const toks = try gpa.dupe(u32, rec.held[0..n]);
    errdefer gpa.free(toks);
    const pars = try gpa.dupe(i32, rec.held_parents[0..n]);
    return .{ .count = rec.held_count, .tokens = toks, .parents = pars };
}

/// 100% bit-exact Speculative Tree (or Chain) Verify (rows <= 16, arbitrary topological parent[i] < i).
pub fn verifyTree(m: *Metal, w: be.Window, o: be.Verified) !void {
    try m.finishPendingDraft();
    const slot = try m.find(w.stream);
    const pc: ?PendingCommit = if (m.pending_commit) |c0| blk: {
        if (c0.slot == slot) {
            m.pending_commit = null;
            break :blk c0;
        }
        try m.flushPendingCommit();
        break :blk null;
    } else null;
    const rec = &m.slots[slot];
    const rows = w.rows();
    var chain_parents: [window]i32 = undefined;
    const parents: []const i32 = if (w.parents) |p| p else blk: {
        for (0..rows) |r| chain_parents[r] = @as(i32, @intCast(r)) - 1;
        break :blk chain_parents[0..rows];
    };
    if (rows == 0 or rows > window or parents.len != rows) return error.NemochonkWindow;
    if (o.sampled.len != rows or o.drafts.len != rows - 1 or w.positions.len != rows) return error.NemochonkWindow;
    if (w.held > rec.held_count) return error.TooFewDrafts;

    var toks: [window]u32 = undefined;
    toks[0] = w.pending;
    if (w.held > 0) @memcpy(toks[1 .. 1 + w.held], rec.held[0..w.held]);
    if (w.tokens.len > 0) @memcpy(toks[1 + w.held .. rows], w.tokens);
    for (toks[0..rows]) |id| if (id >= m.graph.c.vocab) return error.NemochonkTokenOutOfRange;

    try m.scratch.loadTree(&m.state, slot, toks[0..rows], parents);
    const is_greedy = (w.stream.sampling == null or w.stream.sampling.?.temperature <= 0);
    const gpu_gumbel = !is_greedy and w.masks.len == 0 and o.rows.len == 0 and m.graph.model.head.lm_head.lbf11 != null and blk_g: {
        const sp = w.stream.sampling.?;
        break :blk_g (sp.top_p >= 1.0 and sp.top_k == 0 and sp.min_p <= 0.0);
    };
    const gpu_minp = !is_greedy and w.masks.len == 0 and o.rows.len == 0 and m.graph.model.head.lm_head.lbf11 != null and blk_m: {
        const sp = w.stream.sampling.?;
        break :blk_m (sp.top_p >= 1.0 and sp.top_k == 0 and sp.min_p > 0.0);
    };
    const argmax_only = (is_greedy or gpu_gumbel or gpu_minp) and w.masks.len == 0 and o.rows.len == 0;
    var sa = kernels.Lbf11SampleArgs{};
    var key_base_hi: [16]u64 = @splat(0);
    if (gpu_gumbel or gpu_minp) {
        const sp = w.stream.sampling.?;
        sa.inv_t = @floatCast(1.0 / @max(sp.temperature, 1e-6));
        sa.min_log = if (gpu_minp) @floatCast(sp.minLog()) else -std.math.inf(f32);
        for (0..rows) |r| {
            const kb = lanes.sampling.keyBase(sp.seed, w.positions[r]);
            if (r < 16) sa.key_base[r] = kb else key_base_hi[r - 16] = kb;
        }
    }
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = m.queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        if (pc) |c0| {
            forward.encodeTreeCommit(&m.graph.model, m.k, &m.state, &m.scratch, enc, c0.slot, c0.prefix_len, c0.accepted_node, c0.n_accept);
            layer.sync(enc);
        }
        forward.encodeTarget(&m.graph.model, m.k, &m.state, &m.scratch, enc, .{
            .logits_rows = @intCast(rows),
            .logits_only_argmax = argmax_only,
            .sample_args = sa,
            .sample_key_base_hi = key_base_hi,
            .taps = m.tapCtx(),
        });
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) {
            m.healthy.store(false, .release);
            return error.NemochonkGpuFailed;
        }
    }
    if (m.taps) |*ts| ts.recordVerify(slot, 0, m.state.streams[slot].pos, @intCast(rows));

    const H: usize = m.graph.c.hidden;
    const vocab: usize = m.graph.c.vocab;
    const all_toks = m.scratch.tokens.slice(u32, rows);
    const all_hf = m.scratch.h_final.slice(u8, rows * H * 2);
    if (w.held > 0) @memcpy(o.drafts[0..w.held], rec.held[0..w.held]);
    if (w.tokens.len > 0) @memcpy(o.drafts[w.held..][0..w.tokens.len], w.tokens);
    if (argmax_only) {
        @memcpy(o.sampled, all_toks);
    } else {
        const all_logits = m.scratch.logits.slice(f32, rows * vocab);
        const words = (vocab + 31) / 32;
        for (o.sampled, 0..) |*sampled, r| {
            const mask = if (w.masks.len >= (r + 1) * words) w.masks[r * words ..][0..words] else &.{};
            sampled.* = try prefill_mod.draw(m, w.stream, all_logits[r * vocab ..][0..vocab], all_toks[r], w.positions[r], mask);
        }
    }
    if (m.use_mtp) {
        const dst_base = @as(usize, slot) * window * H * 2;
        const dst = m.slot_verify_h.slice(u8, m.slots.len * window * H * 2)[dst_base .. dst_base + rows * H * 2];
        @memcpy(dst, all_hf);
    }
    rec.first = 0;

    rec.verified = rows;
    rec.start = m.state.streams[slot].pos;
    rec.tree_verified = true;
}

/// O(0) Speculative Tree Commit: copies winning GDP leaf state + winning DSA path KV/ix!
pub fn keepTree(m: *Metal, slot: u32, path: []const u32) !void {
    const rec = &m.slots[slot];
    if (path.len == 0 or path.len > rec.verified) return error.NemochonkWindow;
    try m.flushPendingCommit();
    const n_accept: u32 = @intCast(path.len);
    const accepted_node: i32 = @intCast(path[path.len - 1]);
    @memcpy(m.scratch.tree_accept_ids.slice(u32, n_accept), path);
    m.pending_commit = .{ .slot = slot, .prefix_len = rec.start, .accepted_node = accepted_node, .n_accept = n_accept };
    m.state.streams[slot].pos = rec.start + n_accept;
    m.state.streams[slot].kept = 0;
    rec.verified = 0;
    rec.tree_verified = false;
}
