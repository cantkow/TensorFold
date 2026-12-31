//! Native Metal DFlash2 speculative drafter and target boundary TapStore for GLM-5.4 (glm_loop).
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const wt = @import("weights.zig");
const kn = @import("kernels.zig");
const x3_gl = @import("exl3.zig");
const fq2_gl = @import("fitq2.zig");
const cfg = @import("dflash2_config.zig");
const dw = @import("dflash2_weights.zig");
const dk = @import("dflash2_kernels.zig");
const dfwd = @import("dflash2_forward.zig");
const snapshot = @import("snapshot.zig");
const backend_mod = @import("backend.zig");
pub const taps = @import("dflash2_taps.zig");
pub const TapCapture = taps.TapCapture;
pub const TapStore = taps.TapStore;

const dr = lanes.drafter;
const Stream = lanes.Stream;
const Ref = wt.Ref;

/// Calibrated GLM-5.4 MXFP8 2-node RDMA target verify costs (ms) for widths 1..8 and 16.
pub const verify_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 131.4 },
    .{ .width = 2, .ms = 145.0 },
    .{ .width = 3, .ms = 158.0 },
    .{ .width = 4, .ms = 171.0 },
    .{ .width = 5, .ms = 184.0 },
    .{ .width = 6, .ms = 197.0 },
    .{ .width = 7, .ms = 210.0 },
    .{ .width = 8, .ms = 223.0 },
    .{ .width = 12, .ms = 275.0 },
    .{ .width = 16, .ms = 325.0 },
};

/// Calibrated GLM-5.4 EXL3 2.5bpw+ 1x M5 Ultra NAX MoE target verify costs (ms) for widths 1..8 and 16.
pub const exl3_verify_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 55.9 },
    .{ .width = 2, .ms = 62.5 },
    .{ .width = 3, .ms = 69.2 },
    .{ .width = 4, .ms = 75.9 },
    .{ .width = 5, .ms = 81.5 },
    .{ .width = 6, .ms = 87.0 },
    .{ .width = 7, .ms = 92.2 },
    .{ .width = 8, .ms = 97.5 },
    .{ .width = 12, .ms = 122.0 },
    .{ .width = 16, .ms = 148.0 },
};

/// Calibrated GLM-5.4 2.0bpw+dense3bpw 1x M5 Ultra concave MoE target verify costs (ms) for widths 1..16.
pub const exl3_2bpw_verify_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 42.2 },
    .{ .width = 2, .ms = 48.0 },
    .{ .width = 3, .ms = 53.6 },
    .{ .width = 4, .ms = 59.0 },
    .{ .width = 5, .ms = 64.2 },
    .{ .width = 6, .ms = 69.4 },
    .{ .width = 7, .ms = 74.5 },
    .{ .width = 8, .ms = 79.5 },
    .{ .width = 9, .ms = 86.6 },
    .{ .width = 10, .ms = 90.9 },
    .{ .width = 11, .ms = 95.0 },
    .{ .width = 12, .ms = 99.0 },
    .{ .width = 13, .ms = 102.9 },
    .{ .width = 14, .ms = 106.6 },
    .{ .width = 15, .ms = 110.2 },
    .{ .width = 16, .ms = 113.7 },
};

/// Calibrated GLM-5.4 FITQ 2.0 2.0bpw+dense3bpw 1x M5 Ultra concave MoE target verify costs (ms) for widths 1..16.
pub const fitq2_2bpw_verify_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 39.4 },
    .{ .width = 2, .ms = 45.2 },
    .{ .width = 3, .ms = 50.8 },
    .{ .width = 4, .ms = 56.2 },
    .{ .width = 5, .ms = 61.4 },
    .{ .width = 6, .ms = 66.6 },
    .{ .width = 7, .ms = 71.7 },
    .{ .width = 8, .ms = 76.7 },
    .{ .width = 9, .ms = 83.8 },
    .{ .width = 10, .ms = 88.1 },
    .{ .width = 11, .ms = 92.2 },
    .{ .width = 12, .ms = 96.2 },
    .{ .width = 13, .ms = 100.1 },
    .{ .width = 14, .ms = 103.8 },
    .{ .width = 15, .ms = 107.4 },
    .{ .width = 16, .ms = 110.9 },
};

/// Parallel DFlash2 mask probability calibration exponent on greedy decode.
pub const greedy_prob_pow: f64 = 1.6;

/// Minimum Pass-1 joint survival required to trigger a chained Pass-2 DFlash2 block (0 ms overhead below gate).
pub const chain_min_reach: f64 = 0.60;

/// Conservative marginal discount on chained Pass-2 slots conditioned on Pass-1 draft KVs.
pub const chain_pass2_discount: f32 = 0.85;

/// Compute Pass-1 joint survival probability across `probs` under greedy or sampled decode.
pub fn pass1Reach(probs: []const f32, is_greedy: bool) f64 {
    var reach: f64 = 1.0;
    for (probs) |p| {
        const pf = std.math.clamp(@as(f64, p), 0.0, 1.0);
        reach *= if (is_greedy) std.math.pow(f64, pf, greedy_prob_pow) else pf;
    }
    return reach;
}

/// Prior acceptance curve for 7-slot DFlash2 drafting (GSM8K/HumanEval/MT-Bench midpoint).
pub const draft_prior = [_]f64{ 0.90, 0.82, 0.74, 0.66, 0.58, 0.50, 0.43, 0.36, 0.30, 0.25, 0.20, 0.16, 0.13, 0.10, 0.08 };

fn nowMs() f64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1e3 + @as(f64, @floatFromInt(ts.nsec)) * 1e-6;
}

fn at(buf: mtl.Buffer, off: usize) Ref {
    return .{ .buf = buf, .off = off };
}

pub fn exl3HeadScratchBytes(xm: x3_gl.Matrix, slots: u32) !usize {
    return @max(
        try x3_gl.x3_fast.partialsOffset(xm.k, xm.n, slots),
        try x3_gl.x3.scratchBytes(xm.k, xm.n, slots),
    );
}

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const kn.Kernels,
    target: *const wt.Model,
    max_ctx: u32,
    loaded: dw.Loaded,
    pipes: dk.Pipelines,
    scratch: dfwd.Scratch,
    exl3_scratch: ?mtl.Buffer = null,
    resident: ?mtl.ResidencySet = null,
    lanes_map: std.AutoHashMapUnmanaged(*Stream, *dfwd.Lane) = .empty,
    free_lanes: [2]?*dfwd.Lane = .{ null, null },
    target_backend: ?*backend_mod.Metal = null,
    step_ms: f64 = 1.0,
    block_ms: f64 = 7.0,

    pub fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        device: mtl.Device,
        queue: mtl.Queue,
        lib: mtl.Library,
        k: *const kn.Kernels,
        target: *const wt.Model,
        dir: []const u8,
        max_ctx: u32,
    ) !*Drafter {
        return initWithQuant(gpa, io, device, queue, lib, k, target, dir, max_ctx, .bf16);
    }

    pub fn initWithQuant(
        gpa: std.mem.Allocator,
        io: std.Io,
        device: mtl.Device,
        queue: mtl.Queue,
        lib: mtl.Library,
        k: *const kn.Kernels,
        target: *const wt.Model,
        dir: []const u8,
        max_ctx: u32,
        quant_mode: dw.QuantMode,
    ) !*Drafter {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();

        const d = try gpa.create(Drafter);
        errdefer gpa.destroy(d);
        var pipes = try dk.Pipelines.load(device, lib);
        errdefer pipes.deinit();
        var loaded = try dw.loadWithQuant(gpa, io, device, queue, &pipes, &target.c, dir, quant_mode);
        errdefer loaded.deinit();
        var scratch = try dfwd.Scratch.init(device, &loaded.config, max_ctx);
        errdefer scratch.deinit();
        const exl3_scratch: ?mtl.Buffer = if (target.lm_head.fitq2) |fm|
            try device.buffer(@max(fq2_gl.headScratchBytes(fm.k, fm.n, loaded.config.depth()), 256), mtl.ResourceOptions.shared)
        else if (target.lm_head.exl3) |xm|
            try device.buffer(@max(try exl3HeadScratchBytes(xm, loaded.config.depth()), 256), mtl.ResourceOptions.shared)
        else
            null;
        errdefer if (exl3_scratch) |b| b.deinit();

        var bufs: std.ArrayList(mtl.Buffer) = .empty;
        defer bufs.deinit(gpa);
        try loaded.buffers(&bufs, gpa);
        try scratch.buffers(&bufs, gpa);
        try bufs.append(gpa, target.embed.buf);
        if (exl3_scratch) |b| try bufs.append(gpa, b);
        if (target.lm_head.nax) |nr| try bufs.append(gpa, nr.buf);
        if (target.lm_head.exl3) |xm| {
            try bufs.append(gpa, xm.suh.buffer);
            try bufs.append(gpa, xm.svh.buffer);
        }
        if (target.lm_head.fitq2) |fm| {
            try bufs.append(gpa, fm.w_k.buf);
            try bufs.append(gpa, fm.s_row.buf);
            try bufs.append(gpa, fm.sign_in.buf);
            try bufs.append(gpa, fm.sign_out.buf);
        }
        const resident = device.residencySet(bufs.items.len + 32) catch null;
        errdefer if (resident) |r| r.deinit();
        if (resident) |r| {
            for (bufs.items) |b| r.add(b);
            r.commit();
            r.requestResidency();
            queue.addResidencySet(r);
        }

        d.* = .{
            .gpa = gpa,
            .device = device,
            .queue = queue,
            .k = k,
            .target = target,
            .max_ctx = max_ctx,
            .loaded = loaded,
            .pipes = pipes,
            .scratch = scratch,
            .exl3_scratch = exl3_scratch,
            .resident = resident,
        };
        try d.warm();
        std.log.info("glm_loop DFlash2: loaded {s} (schema={s}, quant={s}, weights={d:.0}MiB, layers={d}, heads={d}/{d}, hd={d}, block={d}, taps={any}, exl3_head={}, nax={}, block_ms={d:.2})", .{
            dir,
            @tagName(d.loaded.config.schema),
            @tagName(d.loaded.quant_mode),
            @as(f64, @floatFromInt(d.loaded.fixedBytes())) / (1024.0 * 1024.0),
            d.loaded.config.layers,
            d.loaded.config.heads,
            d.loaded.config.kv_heads,
            d.loaded.config.head_dim,
            d.loaded.config.block,
            d.loaded.config.boundarySlice(),
            target.lm_head.exl3 != null or target.lm_head.fitq2 != null,
            d.pipes.nax_lin_bf16 != null,
            d.block_ms,
        });
        return d;
    }

    pub fn deinit(d: *Drafter) void {
        if (d.target_backend) |tb| {
            if (tb.draft_snap) |ds| if (ds.ptr == @as(*anyopaque, d)) {
                tb.draft_snap = null;
            };
            d.target_backend = null;
        }
        var it = d.lanes_map.valueIterator();
        while (it.next()) |lp| d.dropLane(lp.*);
        d.lanes_map.deinit(d.gpa);
        for (&d.free_lanes) |*slot| if (slot.*) |fl| {
            d.dropLane(fl);
            slot.* = null;
        };
        if (d.resident) |r| {
            d.queue.removeResidencySet(r);
            r.deinit();
        }
        if (d.exl3_scratch) |b| b.deinit();
        d.scratch.deinit();
        d.pipes.deinit();
        d.loaded.deinit();
        d.gpa.destroy(d);
    }

    pub fn collectBuffers(d: *const Drafter, gpa: std.mem.Allocator, out: *std.ArrayList(mtl.Buffer)) !void {
        try d.loaded.buffers(out, gpa);
        try d.scratch.buffers(out, gpa);
        if (d.exl3_scratch) |b| try out.append(gpa, b);
    }

    pub fn attachSnapshot(d: *Drafter, m: *backend_mod.Metal) void {
        // Uniform SWA-window snapshots cover all layers only when every layer's span fits within window.
        if (d.loaded.config.maxSpan(d.max_ctx) > d.loaded.config.window) return;
        d.target_backend = m;
        m.draft_snap = .{
            .ptr = d,
            .bound = snapBoundFn,
            .save = snapSaveFn,
            .restore = snapRestoreFn,
            .reset = snapResetFn,
        };
    }

    pub fn drafter(d: *Drafter) dr.Drafter {
        const snap_on = d.target_backend != null;
        return .{
            .kind = "DFlash2",
            .fresh_only = !snap_on,
            .marks_after_absorb = snap_on,
            .ptr = d,
            .vtable = &.{
                .taps = tapsFn,
                .facts = factsFn,
                .open = openFn,
                .absorb = absorbFn,
                .hold = holdFn,
                .draft_round = draftRoundFn,
                .clear_proposals = clearProposalsFn,
                .held = heldFn,
                .chances = chancesFn,
                .release = releaseFn,
            },
        };
    }

    fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(ptr: *anyopaque) []const u32 {
        return cast(ptr).loaded.config.boundarySlice();
    }

    fn factsFn(ptr: *anyopaque) dr.Facts {
        const d = cast(ptr);
        const c = &d.loaded.config;
        const depth = c.chainedDepth();
        const exl3_nax_b: u64 = if (d.target.exl3_experts) |ex| ex.total_nax_bytes else 0;
        const costs: []const lanes.config.Cost = if (d.target.c.quant == .fitq2)
            &fitq2_2bpw_verify_window_costs
        else if (d.target.c.quant == .exl3)
            (if (exl3_nax_b > 0 and exl3_nax_b < (190 * @as(u64, 1 << 30)))
                &exl3_2bpw_verify_window_costs
            else
                &exl3_verify_window_costs)
        else
            &verify_window_costs;
        return .{
            .fixed_block = true,
            .depth = depth,
            .step_ms = d.step_ms,
            .prior = draft_prior[0..@min(depth, draft_prior.len)],
            .plain_guard = false,
            .chances = true,
            .slack = depth,
            .copy_first = true,
            .stream_bytes = @intCast(dfwd.Lane.streamBytes(c, d.max_ctx)),
            .window_costs = costs,
            .lane_costs = costs,
            .prompt_reach = c.maxSpan(d.max_ctx) - 1,
            .prefill_warm_last_row = true,
        };
    }

    fn ensureRings(d: *Drafter, l: *dfwd.Lane) !void {
        if (l.made) return;
        try l.makeRings(d.device, &d.loaded.config, d.max_ctx);
        if (d.resident) |r| {
            for (0..l.layers) |i| {
                r.add(l.k[i]);
                r.add(l.v[i]);
            }
            r.commit();
        }
    }

    fn dropLane(d: *Drafter, l: *dfwd.Lane) void {
        if (l.made) if (d.resident) |r| {
            for (0..l.layers) |i| {
                r.remove(l.k[i]);
                r.remove(l.v[i]);
            }
            r.commit();
        };
        l.deinit();
        d.gpa.destroy(l);
    }

    fn borrowLane(d: *Drafter) !*dfwd.Lane {
        for (&d.free_lanes) |*slot| if (slot.*) |fl| {
            slot.* = null;
            fl.clear();
            return fl;
        };
        const l = try d.gpa.create(dfwd.Lane);
        l.* = .{};
        return l;
    }

    fn recycleLane(d: *Drafter, l: *dfwd.Lane) void {
        if (l.made) {
            for (&d.free_lanes) |*slot| if (slot.* == null) {
                l.clear();
                slot.* = l;
                return;
            };
        }
        d.dropLane(l);
    }

    fn openFn(ptr: *anyopaque, s: *Stream) anyerror!void {
        const d = cast(ptr);
        if (d.lanes_map.get(s)) |existing| {
            if (existing.restored_for == s) {
                existing.restored_for = null;
                existing.held_len = 0;
                existing.probs_valid = false;
                return;
            }
            return error.DraftStreamOpen;
        }
        const l = try d.borrowLane();
        errdefer d.recycleLane(l);
        try d.lanes_map.put(d.gpa, s, l);
    }

    fn releaseFn(ptr: *anyopaque, s: *Stream) void {
        const d = cast(ptr);
        if (d.lanes_map.fetchRemove(s)) |entry| d.recycleLane(entry.value);
    }

    fn clearProposalsFn(ptr: *anyopaque, s: *Stream) void {
        if (cast(ptr).lanes_map.get(s)) |l| {
            l.held_len = 0;
            l.probs_valid = false;
        }
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const d = cast(ptr);
        for (streams, out) |s, dst| {
            const l = d.lanes_map.get(s) orelse return error.DraftStreamUnknown;
            if (dst.len > l.held_len) return error.DraftHeldFewer;
            @memcpy(dst, l.held[0..dst.len]);
        }
    }

    fn chancesFn(ptr: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
        const d = cast(ptr);
        const l = d.lanes_map.get(s) orelse return false;
        if (l.held_len == 0 or !l.probs_valid or out.len > l.held_len) return false;
        const is_greedy = if (s.sampling) |sp| !(std.math.isFinite(sp.temperature) and sp.temperature > 0) else true;
        // Parallel DFlash2 mask probabilities slightly overestimate joint survival on MoE verify rows;
        // exponent greedy_prob_pow trims low-prob tail rows on greedy decode; sampled decode stays exact.
        var reach: f64 = 1.0;
        for (out, l.probs[0..out.len]) |*o, p| {
            const pf = std.math.clamp(@as(f64, p), 0.0, 1.0);
            const adj = if (is_greedy) std.math.pow(f64, pf, greedy_prob_pow) else pf;
            reach *= adj;
            o.* = reach;
        }
        return true;
    }

    fn runCtx(d: *const Drafter) dfwd.RunCtx {
        return .{
            .k = d.k,
            .embed = d.target.embed,
            .lm_head = d.target.lm_head,
            .exl3_scratch = d.exl3_scratch,
            .config = &d.loaded.config,
            .weights = &d.loaded.weights,
            .inv_freq = d.loaded.inv_freq_buf,
            .pipes = &d.pipes,
            .scratch = &d.scratch,
            .max_ctx = d.max_ctx,
            .allow_nax = d.pipes.use_nax,
        };
    }

    fn validateAbsorb(d: *Drafter, items: []const dr.Absorb) !void {
        const c = &d.loaded.config;
        const row_bytes: usize = @as(usize, c.tapWidth()) * 2;
        for (items) |it| {
            const l = d.lanes_map.get(it.stream) orelse return error.DraftStreamUnknown;
            try d.ensureRings(l);
            const f = it.features;
            if (f.space != .device or f.dtype != .bf16 or f.row_bytes != row_bytes or f.rows == 0)
                return error.DraftFeaturesUnsupported;
            if (it.rows) |rs| {
                if (rs.len == 0 or rs.len > cfg.max_block) return error.DraftFeaturesUnsupported;
                for (rs) |r| if (r >= f.rows) return error.DraftFeaturesUnsupported;
            }
        }
    }

    fn isContiguousRows(rows: []const u32) bool {
        if (rows.len == 0) return false;
        const base = rows[0];
        for (rows, 0..) |r, j| if (r != base + @as(u32, @intCast(j))) return false;
        return true;
    }

    fn gatherRows(dst_buf: mtl.Buffer, src_buf: mtl.Buffer, src_off: usize, src_rows: u32, row_bytes: usize, rows: []const u32) void {
        const src = src_buf.slice(u8, src_off + @as(usize, src_rows) * row_bytes);
        const dst = dst_buf.slice(u8, rows.len * row_bytes);
        for (rows, 0..) |r, j| {
            @memcpy(dst[j * row_bytes ..][0..row_bytes], src[src_off + @as(usize, r) * row_bytes ..][0..row_bytes]);
        }
    }

    fn encodeAbsorbItems(d: *Drafter, e: mtl.ComputeEncoder, items: []const dr.Absorb) !void {
        const c = &d.loaded.config;
        const row_bytes: usize = @as(usize, c.tapWidth()) * 2;
        const keep_window: u64 = c.maxSpan(d.max_ctx) + c.block;
        for (items) |it| {
            const l = d.lanes_map.get(it.stream).?;
            const f = it.features;
            const src = mtl.Buffer{ .id = @ptrFromInt(f.buffer) };
            const n_rows: u32 = if (it.rows) |rs| @intCast(rs.len) else f.rows;
            const end = it.start + n_rows;
            if (l.end >= end and l.from <= it.start) continue;
            if (it.start > l.end or l.end == 0) l.from = it.start;
            if (it.rows) |rs| {
                const taps_ref = if (isContiguousRows(rs))
                    at(src, f.offset + @as(usize, rs[0]) * row_bytes)
                else blk: {
                    gatherRows(d.scratch.tap_gather, src, f.offset, f.rows, row_bytes, rs);
                    break :blk at(d.scratch.tap_gather, 0);
                };
                try dfwd.absorbRows(d.runCtx(), e, l, taps_ref, it.start, n_rows);
            } else {
                var keep_from = if (it.prompt) @max(it.start, it.stream.prompt_len -| keep_window) else it.start;
                if (l.end > keep_from and l.end < end and l.from <= keep_from) keep_from = l.end;
                if (keep_from > it.start and l.end <= it.start) l.from = @max(l.from, keep_from);
                var pos = keep_from;
                while (pos < end) {
                    const rows: u32 = @intCast(@min(dfwd.absorb_rows, end - pos));
                    const off = f.offset + @as(usize, @intCast(pos - it.start)) * row_bytes;
                    try dfwd.absorbRows(d.runCtx(), e, l, at(src, off), pos, rows);
                    pos += rows;
                }
            }
            l.end = end;
            l.held_len = 0;
            l.probs_valid = false;
        }
    }

    fn decodePassOutput(
        d: *Drafter,
        anchor_tok: u32,
        first_pos: u64,
        count: usize,
        sampling: ?lanes.Sampling,
        out_toks: []u32,
        out_probs: []f32,
    ) !void {
        const c = &d.loaded.config;
        const slots = c.block - 1;
        if (sampling) |sp| if (std.math.isFinite(sp.temperature) and sp.temperature > 0) {
            try dfwd.sampleCoupledWalk(c, &d.loaded.weights, &d.scratch, anchor_tok, first_pos, count, sp, out_toks[0..count], out_probs[0..count]);
            return;
        };
        const seq = d.scratch.seq.slice(u32, c.block);
        for (seq[1..][0..count], out_toks[0..count]) |tok, *dst| {
            if (tok >= c.vocab) return error.DraftNonfinite;
            dst.* = tok;
        }
        const gpu_probs = d.scratch.probs.slice(f32, slots);
        @memcpy(out_probs[0..count], gpu_probs[0..count]);
    }

    fn finishHold(d: *Drafter, l: *dfwd.Lane, it: dr.Hold, inv_t: f32) !void {
        const c = &d.loaded.config;
        const slots: usize = c.block - 1;
        const want: usize = @min(it.depth, c.chainedDepth());
        const n1: usize = @min(want, slots);
        try d.decodePassOutput(it.pending, it.position, n1, it.sampling, l.held[0..n1], l.probs[0..n1]);

        if (want > slots) {
            const is_greedy = if (it.sampling) |sp| !(std.math.isFinite(sp.temperature) and sp.temperature > 0) else true;
            const reach = pass1Reach(l.probs[0..slots], is_greedy);
            const pass2_anchor = (it.position - 1) + slots;
            if (reach >= chain_min_reach and c.layers > 0 and pass2_anchor + c.block <= std.math.maxInt(u32)) {
                const n2: usize = want - slots;
                const pass2_tok = l.held[slots - 1];
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = d.queue.commandBufferUnretained();
                const e = cb.compute(.concurrent);
                dfwd.encodeBlock(d.runCtx(), e, l, pass2_tok, pass2_anchor, inv_t) catch |err| {
                    e.end();
                    return err;
                };
                e.end();
                cb.commit();
                cb.wait();
                if (cb.failure() != null) return error.GlmLoopGpuFailed;
                try d.decodePassOutput(pass2_tok, it.position + slots, n2, it.sampling, l.held[slots..want], l.probs[slots..want]);
                for (l.probs[slots..want]) |*p| p.* *= chain_pass2_discount;
            } else {
                @memset(l.held[slots..want], 0);
                @memset(l.probs[slots..want], 0.0);
            }
        }
        l.probs_valid = true;
        l.held_len = @intCast(want);
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const d = cast(ptr);
        if (items.len == 0) return;
        try d.validateAbsorb(items);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = d.queue.commandBufferUnretained();
        const e = cb.compute(.concurrent);
        d.encodeAbsorbItems(e, items) catch |err| {
            e.end();
            return err;
        };
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.GlmLoopGpuFailed;
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const d = cast(ptr);
        for (items) |it| {
            const l = d.lanes_map.get(it.stream) orelse return error.DraftStreamUnknown;
            try d.ensureRings(l);
            if (it.depth == 0 or it.position == 0) return error.DraftDepth;
            const anchor = it.position - 1;
            if (l.end != anchor) return error.DraftContextGap;
            const inv_t: f32 = if (it.sampling) |sp| (if (sp.temperature > 0) @floatCast(1.0 / @max(sp.temperature, 1e-6)) else 1.0) else 1.0;
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = d.queue.commandBufferUnretained();
            const e = cb.compute(.concurrent);
            dfwd.encodeBlock(d.runCtx(), e, l, it.pending, anchor, inv_t) catch |err| {
                e.end();
                return err;
            };
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return error.GlmLoopGpuFailed;
            try d.finishHold(l, it, inv_t);
        }
    }

    fn draftRoundFn(ptr: *anyopaque, absorbs: []const dr.Absorb, holds: []const dr.Hold) anyerror!void {
        const d = cast(ptr);
        if (holds.len == 1 and absorbs.len == 1 and absorbs[0].stream == holds[0].stream and
            !absorbs[0].prompt and absorbs[0].features.rows > 0 and absorbs[0].features.rows <= dfwd.absorb_rows)
        {
            const a0 = absorbs[0];
            const it = holds[0];
            const l = d.lanes_map.get(it.stream) orelse return error.DraftStreamUnknown;
            try d.ensureRings(l);
            try d.validateAbsorb(absorbs);
            if (it.depth == 0 or it.position == 0) return error.DraftDepth;
            const a_n: u32 = if (a0.rows) |rs| @intCast(rs.len) else a0.features.rows;
            const anchor = it.position - 1;
            if (a0.start + a_n != anchor) return error.DraftContextGap;
            if (a0.start > l.end or l.end == 0) l.from = a0.start;
            l.end = a0.start + a_n;
            l.held_len = 0;
            l.probs_valid = false;
            const src = mtl.Buffer{ .id = @ptrFromInt(a0.features.buffer) };
            const taps_ref = if (a0.rows) |rs| blk: {
                const rb: usize = @as(usize, d.loaded.config.tapWidth()) * 2;
                if (isContiguousRows(rs)) break :blk at(src, a0.features.offset + @as(usize, rs[0]) * rb);
                gatherRows(d.scratch.tap_gather, src, a0.features.offset, a0.features.rows, rb, rs);
                break :blk at(d.scratch.tap_gather, 0);
            } else at(src, a0.features.offset);
            const inv_t: f32 = if (it.sampling) |sp| (if (sp.temperature > 0) @floatCast(1.0 / @max(sp.temperature, 1e-6)) else 1.0) else 1.0;
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = d.queue.commandBufferUnretained();
            const e = cb.compute(.concurrent);
            dfwd.encodeRound(d.runCtx(), e, l, .{ .taps = taps_ref, .start = a0.start, .rows = a_n }, it.pending, anchor, inv_t) catch |err| {
                e.end();
                return err;
            };
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return error.GlmLoopGpuFailed;
            return d.finishHold(l, it, inv_t);
        }
        if (absorbs.len > 0) try absorbFn(ptr, absorbs);
        if (holds.len > 0) try holdFn(ptr, holds);
    }

    fn warm(d: *Drafter) !void {
        const l = try d.borrowLane();
        defer d.recycleLane(l);
        try d.ensureRings(l);
        var best: f64 = std.math.inf(f64);
        for (0..8) |run| {
            const t0 = nowMs();
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = d.queue.commandBufferUnretained();
            const e = cb.compute(.concurrent);
            dfwd.encodeBlock(d.runCtx(), e, l, 1, 0, 1.0) catch |err| {
                e.end();
                return err;
            };
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return error.GlmLoopGpuFailed;
            const dt = nowMs() - t0;
            if (run >= 3 and dt < best) best = dt;
        }
        d.block_ms = best;
        d.step_ms = best / @as(f64, @floatFromInt(d.loaded.config.chainedDepth()));
    }

    pub const RingPlan = struct {
        keep: usize,
        row_bytes: usize,
        data_len: usize,
    };

    pub fn ringPlan(c: *const cfg.Config, max_ctx: u32, from: u64, end: u64, layers: u32, kvw: u32, expected_len: ?usize) !RingPlan {
        if (layers != c.layers or kvw != c.kvWidth() or end <= from) return error.GlmLoopSnapshotShape;
        const keep: usize = @intCast(end - from);
        if (keep > c.window) return error.GlmLoopSnapshotShape;
        for (0..layers) |li| {
            if (keep > c.ring(li, max_ctx)) return error.GlmLoopSnapshotShape;
        }
        const row_bytes: usize = @as(usize, kvw) * 2;
        const data_len: usize = @as(usize, layers) * 2 * keep * row_bytes;
        if (expected_len) |want| if (want != data_len) return error.GlmLoopSnapshotShape;
        return .{ .keep = keep, .row_bytes = row_bytes, .data_len = data_len };
    }

    pub fn encodeRingCopy(
        c: *const cfg.Config,
        max_ctx: u32,
        from: u64,
        plan: RingPlan,
        k_rings: anytype,
        v_rings: anytype,
        snap_buf: anytype,
        bl: anytype,
        comptime to_snap: bool,
    ) void {
        var snap_off: usize = 0;
        const layer_bytes = plan.keep * plan.row_bytes;
        for (0..c.layers) |li| {
            const ring: usize = c.ring(li, max_ctx);
            const r0: usize = @intCast(from % ring);
            const first: usize = @min(plan.keep, ring - r0);
            const first_bytes = first * plan.row_bytes;
            const tail_bytes = (plan.keep - first) * plan.row_bytes;
            const ring_off = r0 * plan.row_bytes;
            inline for (.{ k_rings[li], v_rings[li] }) |ring_buf| {
                if (to_snap) {
                    bl.copy(ring_buf, ring_off, snap_buf, snap_off, first_bytes);
                    if (tail_bytes > 0) bl.copy(ring_buf, 0, snap_buf, snap_off + first_bytes, tail_bytes);
                } else {
                    bl.copy(snap_buf, snap_off, ring_buf, ring_off, first_bytes);
                    if (tail_bytes > 0) bl.copy(snap_buf, snap_off + first_bytes, ring_buf, 0, tail_bytes);
                }
                snap_off += layer_bytes;
            }
        }
    }

    fn snapBoundFn(ptr: *anyopaque, at_pos: u32) u64 {
        const d = cast(ptr);
        const c = &d.loaded.config;
        const keep: u64 = @min(at_pos, c.window);
        return @as(u64, c.layers) * 2 * keep * c.kvWidth() * 2;
    }

    fn snapSaveFn(ptr: *anyopaque, slot: u32, at_pos: u32) anyerror!?snapshot.DraftKvSnap {
        const d = cast(ptr);
        const m = d.target_backend orelse return null;
        if (at_pos == 0 or slot >= m.slots.len) return null;
        const cur_stream = m.slots[slot].stream orelse return null;
        const lane = d.lanes_map.get(cur_stream) orelse return null;
        try d.ensureRings(lane);
        const c = &d.loaded.config;
        const at_u64: u64 = at_pos;
        const want_from: u64 = at_u64 -| c.window;
        var abs_from: u64 = want_from;
        if (lane.end > lane.from and lane.end <= at_u64 and lane.end > want_from) abs_from = lane.end;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        if (abs_from < at_u64) {
            const ts = if (m.taps) |*x| x else return null;
            const st_tap = ts.slots[slot];
            const tbuf = st_tap.buf orelse return null;
            const ts_end = st_tap.start + st_tap.rows;
            if (ts_end < at_u64 or st_tap.start >= at_u64) return null;
            const avail_from = @max(abs_from, st_tap.start);
            if (avail_from > lane.end or lane.end == lane.from) lane.from = avail_from;
            const cb = d.queue.commandBufferUnretained();
            const e = cb.compute(.concurrent);
            var pos = avail_from;
            while (pos < at_u64) {
                const take_n: u32 = @intCast(@min(dfwd.absorb_rows, at_u64 - pos));
                const off = st_tap.off + @as(usize, @intCast(pos - st_tap.start)) * ts.row_bytes;
                dfwd.absorbRows(d.runCtx(), e, lane, at(tbuf, off), pos, take_n) catch |err| {
                    e.end();
                    return err;
                };
                pos += take_n;
            }
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return error.GlmLoopGpuFailed;
            lane.end = at_u64;
            lane.held_len = 0;
            lane.probs_valid = false;
        }
        const save_from = @max(want_from, lane.from);
        if (lane.end != at_u64 or lane.end <= save_from) return null;
        const plan = try ringPlan(c, d.max_ctx, save_from, at_u64, c.layers, c.kvWidth(), null);
        const out_buf = try d.device.buffer(@max(plan.data_len, 16), mtl.ResourceOptions.private);
        errdefer out_buf.deinit();
        const cb = d.queue.commandBuffer();
        const bl = cb.blit();
        encodeRingCopy(c, d.max_ctx, save_from, plan, &lane.k, &lane.v, out_buf, bl, true);
        bl.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.GlmLoopGpuFailed;
        return .{
            .buf = out_buf,
            .data_len = plan.data_len,
            .from = save_from,
            .end = at_u64,
            .layers = c.layers,
            .kvw = c.kvWidth(),
        };
    }

    fn snapRestoreFn(ptr: *anyopaque, _: u32, stream: *Stream, dk_snap: snapshot.DraftKvSnap) anyerror!void {
        const d = cast(ptr);
        const c = &d.loaded.config;
        const plan = try ringPlan(c, d.max_ctx, dk_snap.from, dk_snap.end, dk_snap.layers, dk_snap.kvw, dk_snap.data_len);
        const lane = d.lanes_map.get(stream) orelse blk: {
            const nl = try d.borrowLane();
            errdefer d.recycleLane(nl);
            try d.lanes_map.put(d.gpa, stream, nl);
            break :blk nl;
        };
        try d.ensureRings(lane);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = d.queue.commandBuffer();
        const bl = cb.blit();
        encodeRingCopy(c, d.max_ctx, dk_snap.from, plan, &lane.k, &lane.v, dk_snap.buf, bl, false);
        bl.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.GlmLoopGpuFailed;
        lane.from = dk_snap.from;
        lane.end = dk_snap.end;
        lane.held_len = 0;
        lane.probs_valid = false;
        lane.restored_for = stream;
    }

    fn snapResetFn(ptr: *anyopaque, stream: *Stream) void {
        const d = cast(ptr);
        if (d.lanes_map.fetchRemove(stream)) |entry| d.recycleLane(entry.value);
    }
};
