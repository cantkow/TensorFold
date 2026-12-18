//! DFly2 on Metal. The scheduler supplies the target KV and retained indices for each draft layer.
const std = @import("std");
const mtl = @import("metal");
const source = @import("kernel_sources");
const dense_ops = @import("draft_ops");
const ck = @import("loader.zig");
const model = @import("metal_model.zig");
const common = @import("metal_dense.zig");
const mla = @import("mla_metal.zig");
const weights = @import("model_weights.zig");
const exl3_metal = @import("exl3_metal.zig");
const x3 = @import("../../core/exl3_projection.zig");

pub const Ref = common.Ref;

const dw = @import("metal_draft_weights.zig");
const Linear = dw.Linear;
const Feed = dw.Feed;
pub const Block = dw.Block;
const dr = dw.dr;

fn reference(b: mtl.Buffer) Ref {
    return .{ .buffer = b };
}

fn offset(x: Ref, words: usize) Ref {
    return .{ .buffer = x.buffer, .offset = x.offset + words * @sizeOf(u16) };
}

pub const Draft = struct {
    own: common.Buffers,
    blocks: []Block,
    width: u32,
    hidden: u32,
    epsilon: f32,
    anchor_norm: mtl.Buffer,
    hidden_norm: mtl.Buffer,
    fusion: Linear,
    fusion_gate: mtl.Buffer,
    final_norm: mtl.Buffer,
    correct_hidden: mtl.Buffer,
    correct_embed: mtl.Buffer,
    correction: Feed,
    head_q3: ?exl3_metal.DraftHeadQ3 = null,
    fuse: mtl.Pipeline,
    residual: mtl.Pipeline,

    pub fn open(a: std.mem.Allocator, d: mtl.Device, host: *ck.Loaded) !Draft {
        var b: common.Buffers = .{ .a = a, .d = d };
        errdefer b.clear();
        const cfg = host.config.value;
        const t = cfg.text_config;
        const h = t.hidden_size;
        const blocks = try a.alloc(Block, cfg.dfly_num_hidden_layers);
        errdefer a.free(blocks);
        const lib = try mtl.Library.fromSource(d, source.hy4_flash_ihc, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var fuse = try mtl.Pipeline.init(d, lib, "tf_hy4_draft_fuse", false);
        errdefer fuse.deinit();
        if (host.format == .exl3) {
            for (blocks, 0..) |*layer, i| layer.* = try Block.uploadExl3(&b, host, @intCast(i));
            const checkpoint = &host.checkpoint;
            const root = "model.dfly_layers.";
            var out: Draft = .{
                .own = undefined,
                .blocks = blocks,
                .width = cfg.speculative_config.num_speculative_tokens + 1,
                .hidden = h,
                .epsilon = t.rms_norm_eps,
                .anchor_norm = try exl3_metal.uploadBf16Tensor(&b, checkpoint, root ++ "mtp_fusion.enorm.weight", &.{h}),
                .hidden_norm = try exl3_metal.uploadBf16Tensor(&b, checkpoint, root ++ "mtp_fusion.hnorm.weight", &.{h}),
                .fusion = try Linear.uploadExl3(&b, checkpoint, root ++ "mtp_fusion.eh_proj", @as(usize, h) * 2, h),
                .fusion_gate = try exl3_metal.uploadBf16Tensor(&b, checkpoint, root ++ "mtp_fusion.gate", &.{h}),
                .final_norm = try exl3_metal.uploadBf16Tensor(&b, checkpoint, root ++ "final_norm.weight", &.{h}),
                .correct_hidden = try exl3_metal.uploadBf16Tensor(&b, checkpoint, root ++ "hidden_correction.hidden_norm.weight", &.{h}),
                .correct_embed = try exl3_metal.uploadBf16Tensor(&b, checkpoint, root ++ "hidden_correction.embed_norm.weight", &.{h}),
                .correction = .{
                    .gate = try Linear.uploadExl3(&b, checkpoint, root ++ "hidden_correction.gate_proj", @as(usize, h) * 2, h),
                    .up = try Linear.uploadExl3(&b, checkpoint, root ++ "hidden_correction.up_proj", @as(usize, h) * 2, h),
                    .down = try Linear.uploadExl3(&b, checkpoint, root ++ "hidden_correction.down_proj", h, h),
                },
                .fuse = fuse,
                .residual = try mtl.Pipeline.init(d, lib, "tf_hy4_draft_residual", false),
            };
            out.own = b;
            return out;
        }
        for (blocks, 0..) |*layer, i| layer.* = try Block.upload(&b, host, @intCast(i));
        const w = try weights.DraftHead.read(host);
        var out: Draft = .{
            .own = undefined,
            .blocks = blocks,
            .width = cfg.speculative_config.num_speculative_tokens + 1,
            .hidden = h,
            .epsilon = t.rms_norm_eps,
            .anchor_norm = try b.upload(w.anchor_norm.bytes),
            .hidden_norm = try b.upload(w.hidden_norm.bytes),
            .fusion = try Linear.upload(&b, w.fusion),
            .fusion_gate = try b.upload(w.fusion_gate.bytes),
            .final_norm = try b.upload(w.norm.bytes),
            .correct_hidden = try b.upload(w.correction_hidden_norm.bytes),
            .correct_embed = try b.upload(w.correction_embedding_norm.bytes),
            .correction = .{
                .gate = try Linear.upload(&b, w.correction.gate),
                .up = try Linear.upload(&b, w.correction.up),
                .down = try Linear.upload(&b, w.correction.down),
            },
            .fuse = fuse,
            .residual = try mtl.Pipeline.init(d, lib, "tf_hy4_draft_residual", false),
        };
        out.own = b;
        return out;
    }

    pub fn collectExl3(self: *const Draft, a: std.mem.Allocator, list: *std.ArrayList(x3.Matrix)) !void {
        try self.fusion.collectExl3(a, list);
        try self.correction.gate.collectExl3(a, list);
        try self.correction.up.collectExl3(a, list);
        try self.correction.down.collectExl3(a, list);
        for (self.blocks) |block| try block.collectExl3(a, list);
    }

    pub fn deinit(self: *Draft) void {
        if (self.head_q3) |*h| h.deinit();
        self.fuse.deinit();
        self.residual.deinit();
        self.own.a.free(self.blocks);
        self.own.clear();
    }

    fn norm(self: *const Draft, ops: dense_ops.Ops, e: mtl.ComputeEncoder, x: Ref, gain: mtl.Buffer, y: Ref, rows: u32, dim: u32, xs: u32, ys: u32) !void {
        try ops.norm(e, dr(x), .{ .buf = gain }, dr(y), .{
            .rows = rows,
            .heads = 1,
            .dim = dim,
            .x_stride = xs,
            .y_stride = ys,
            .eps = self.epsilon,
        });
    }

    fn add(self: *const Draft, e: mtl.ComputeEncoder, x: Ref, y: Ref, out: Ref, rows: u32, stride: u32) void {
        e.setPipeline(self.residual);
        for ([_]Ref{ x, y, out }, 0..) |r, i| e.setBuffer(r.buffer, r.offset, i);
        e.setValue([2]u32{ self.hidden, stride }, 3);
        e.dispatchThreads(mtl.Size.of(self.hidden, rows, 1), mtl.Size.of(128, 1, 1));
    }

    fn mlp(kernels: *const common.Kernels, e: mtl.ComputeEncoder, w: Feed, temp: *const common.Scratch, x: Ref, y: Ref, rows: u32) !void {
        const ops = kernels.dense;
        const n = w.gate.n;
        if (n > temp.inner_capacity) return error.ShortHy4Scratch;
        if (w.gate.x3 != null and w.up.x3 != null and w.down.x3 != null) {
            if (kernels.exl3) |*xk| {
                return xk.encodeMlpFused(e, w.gate.x3.?.exl3, w.up.x3.?.exl3, w.down.x3.?.exl3, x, y, rows, &ops, temp.gate, temp.up, temp.inner);
            }
        }
        try w.gate.run(kernels, e, x, temp.gate, rows);
        try w.up.run(kernels, e, x, temp.up, rows);
        e.barrier();
        try ops.swiglu(e, dr(temp.gate), dr(temp.up), dr(temp.inner), .{
            .rows = rows,
            .width = n,
            .gate_stride = n,
            .up_stride = n,
            .y_stride = n,
        });
        e.barrier();
        try w.down.run(kernels, e, temp.inner, y, rows);
    }

    pub fn encode(self: *const Draft, target: *const model.Model, e: mtl.ComputeEncoder, s: *Frame, ids: Ref, anchors: Ref, lanes: u32, caches: []const model.LayerCache) !void {
        s.lanes = 0;
        if (lanes == 0 or lanes > s.capacity or caches.len != self.blocks.len) return error.BadHy4DraftFrame;
        const begin = s.streams[0];
        const rows = lanes * self.width;
        const h = self.hidden;
        const ops = target.common.dense;
        target.embedRows(e, ids, begin, rows);
        try self.norm(ops, e, anchors, self.hidden_norm, offset(s.concat, h), lanes, h, h, 2 * h);
        e.barrier();
        try self.norm(ops, e, begin, self.anchor_norm, s.concat, lanes, h, self.width * h, 2 * h);
        e.barrier();
        try self.fusion.run(&target.common, e, s.concat, s.delta, lanes);
        if (self.fusion.x3 == null) e.barrier();
        e.setPipeline(self.fuse);
        e.setBuffer(begin.buffer, begin.offset, 0);
        e.setBuffer(s.delta.buffer, s.delta.offset, 1);
        e.setBuffer(self.fusion_gate, 0, 2);
        e.setValue([2]u32{ h, self.width }, 3);
        e.dispatchThreads(mtl.Size.of(h, lanes, 1), mtl.Size.of(128, 1, 1));
        e.barrier();
        var x = begin;
        var y = s.streams[1];
        for (self.blocks, caches) |block, cache| {
            try s.common.bind(rows, block.heads, cache.key_stride);
            try self.encodeBlock(target, e, block, s, cache.rows, x, y);
            e.barrier();
            std.mem.swap(Ref, &x, &y);
        }
        try self.norm(ops, e, x, self.final_norm, s.normalized, rows, h, h, h);
        s.lanes = lanes;
    }

    fn encodeBlock(self: *const Draft, target: *const model.Model, e: mtl.ComputeEncoder, w: Block, s: *const Frame, cache: common.CacheRows, x: Ref, y: Ref) !void {
        const ops = target.common.dense;
        const v = &s.common;
        const rows = v.shape.rows;
        const h = self.hidden;
        const pre_rot = w.q_low.x3 != null;
        var kv_cached = false;
        var gates_ov: ?mla.GatesOverlap = null;
        const can_flash_decode = target.common.projections.nax != null and rows <= 16 and w.heads % 16 == 0 and v.flash_parts != null;
        if (pre_rot) target.common.projections.rotaryTable(e, cache.positions, v.rotary, rows, w.rope);
        try self.norm(ops, e, x, w.norm, v.normalized, rows, h, h, h);
        e.barrier();
        if (w.q_low.x3 != null and w.kv.x3 != null and w.gate.x3 != null and w.q_high.x3 != null and target.common.exl3 != null) {
            const xk = &target.common.exl3.?;
            const ql = w.q_low.x3.?.exl3;
            const kvl = w.kv.x3.?.exl3;
            const gl = w.gate.x3.?.exl3;
            const qhl = w.q_high.x3.?.exl3;
            const w1 = [_]exl3_metal.WaveItem{
                .{ .lin = ql, .x = v.normalized, .y = v.query_a },
                .{ .lin = kvl, .x = v.normalized, .y = v.kv },
                .{ .lin = gl, .x = v.normalized, .y = v.value_logits },
            };
            const qh_items = [_]exl3_metal.WaveItem{.{ .lin = qhl, .x = v.query_norm, .y = v.query }};
            const defer_gates = can_flash_decode and w.heads <= 32 and xk.nax_map.get(exl3_metal.trellisKey(gl.m)) != null;
            if (xk.planNaxWaveSplits(3, if (defer_gates) w1[0..2] else &w1, rows, defer_gates)) |plan1| {
                if (defer_gates) {
                    const gm = gl.m;
                    const g_rot_b = ((@as(usize, rows) * gm.k * 2) + 255) & ~@as(usize, 255);
                    const g_sum_b = ((@as(usize, rows) * gm.n * 4) + 255) & ~@as(usize, 255);
                    const g_tot = g_rot_b + g_sum_b;
                    if (g_tot + 8 * 1024 * 1024 <= xk.scratch.length()) {
                        const g_base = xk.scratch.length() - g_tot;
                        gates_ov = .{
                            .xk = xk,
                            .lin = gl,
                            .entry = xk.nax_map.get(exl3_metal.trellisKey(gm)).?,
                            .rot_v = .{ .buffer = xk.scratch, .offset = g_base },
                            .sum_v = .{ .buffer = xk.scratch, .offset = g_base + g_rot_b },
                            .y = v.value_logits,
                        };
                    }
                }
                if (w.q_low.n <= 4096 and w.q_low.n % 128 == 0 and ql.m.n == ql.n_logical) {
                    const fused_qplan: ?exl3_metal.WavePlan(1) = if (xk.planNaxWaveOffset(1, &qh_items, rows, false, plan1.used_bytes)) |qp|
                        (if (gates_ov == null or qp.used_bytes <= gates_ov.?.rot_v.offset) qp else null)
                    else
                        null;
                    if (fused_qplan) |qplan| {
                        try xk.encodeWaveRotInNoBarrier(e, 3, &plan1, rows);
                        if (gates_ov) |g| {
                            const gr: x3.Rows = .{ .count = rows, .x_stride = g.lin.m.k, .y_stride = g.lin.m.n, .output = .bf16 };
                            try @import("../../core/exl3_fast.zig").encode.encodeDenseRotateInNoBarrier(
                                &xk.fast,
                                e,
                                g.lin.m,
                                .{ .buffer = v.normalized.buffer, .offset = v.normalized.offset },
                                g.rot_v,
                                gr,
                            );
                        } else if (defer_gates) {
                            try xk.encodeLinear(e, gl, v.normalized, v.value_logits, rows);
                        }
                        e.barrier();
                        xk.encodeWaveMatmulNoBarrier(e, 3, &plan1, rows);
                        e.barrier();
                        const qrot: x3.View = .{ .buffer = xk.scratch, .offset = qplan.rot_off[0] };
                        xk.encodeQaNormRotInNoBarrier(e, ql, .{ .buffer = xk.scratch, .offset = plan1.sum_off[0] }, plan1.splits[0], w.q_norm, self.epsilon, v.query_norm, qhl.m, qrot, null, qrot, rows, false);
                        if (kvl.n_logical == 576 and kvl.m.n <= 1024 and kvl.m.n % 128 == 0) {
                            xk.encodeKvaCacheKeysNoBarrier(e, kvl, .{ .buffer = xk.scratch, .offset = plan1.sum_off[1] }, plan1.splits[1], w.kv_norm, v.rotary, cache.write_slots, cache.cache, cache.capacity, self.epsilon, rows);
                            kv_cached = true;
                        } else {
                            try xk.encodeLinearRotOutSplitsNoBarrier(e, kvl, .{ .buffer = xk.scratch, .offset = plan1.sum_off[1] }, v.kv, rows, plan1.splits[1]);
                        }
                        if (!defer_gates) {
                            try xk.encodeLinearRotOutSplitsNoBarrier(e, gl, .{ .buffer = xk.scratch, .offset = plan1.sum_off[2] }, v.value_logits, rows, plan1.splits[2]);
                        }
                        e.barrier();
                        xk.encodeWaveMatmulNoBarrier(e, 1, &qplan, rows);
                        e.barrier();
                        try xk.encodeWaveRotOutNoBarrier(e, 1, &qplan, rows);
                        e.barrier();
                    } else {
                        gates_ov = null;
                        try xk.encodeWave(e, &w1, rows);
                        try self.norm(ops, e, v.query_a, w.q_norm, v.query_norm, rows, w.q_low.n, w.q_low.n, w.q_low.n);
                        e.barrier();
                        try w.q_high.run(&target.common, e, v.query_norm, v.query, rows);
                    }
                } else {
                    gates_ov = null;
                    try xk.encodeWave(e, &w1, rows);
                    try self.norm(ops, e, v.query_a, w.q_norm, v.query_norm, rows, w.q_low.n, w.q_low.n, w.q_low.n);
                    e.barrier();
                    try w.q_high.run(&target.common, e, v.query_norm, v.query, rows);
                }
            } else {
                try xk.encodeWave(e, &w1, rows);
                try self.norm(ops, e, v.query_a, w.q_norm, v.query_norm, rows, w.q_low.n, w.q_low.n, w.q_low.n);
                e.barrier();
                try w.q_high.run(&target.common, e, v.query_norm, v.query, rows);
            }
        } else {
            try w.q_low.run(&target.common, e, v.normalized, v.query_a, rows);
            try w.kv.run(&target.common, e, v.normalized, v.kv, rows);
            try w.gate.run(&target.common, e, v.normalized, v.value_logits, rows);
            e.barrier();
            try self.norm(ops, e, v.query_a, w.q_norm, v.query_norm, rows, w.q_low.n, w.q_low.n, w.q_low.n);
            e.barrier();
            try w.q_high.run(&target.common, e, v.query_norm, v.query, rows);
            e.barrier();
        }
        try mla.forward(target.common.projections, target.common.attention, e, .{
            .query = v.query,
            .key_weights = reference(w.wk),
            .value_weights = reference(w.wv),
            .value_logits = v.value_logits,
            .positions = cache.positions,
            .rotary_table = v.rotary,
            .values = v.values,
            .skip_rotary_table = pre_rot,
            .kv_b_q8 = w.kv_b_q8,
            .kv = if (kv_cached) null else .{ .projection = v.kv, .gain = reference(w.kv_norm), .write_slots = cache.write_slots, .capacity = cache.capacity, .epsilon = self.epsilon },
            .overlap_gates = gates_ov,
            .attention = .{
                .query = v.absorbed,
                .cache = cache.cache,
                .slots = cache.retained,
                .counts = cache.counts,
                .ranges = cache.ranges,
                .sinks = reference(w.sinks),
                .scratch = v.attention,
                .output = v.latent,
                .key_scores = v.key_scores,
                .flash_parts = v.flash_parts,
                .live_keys = cache.live_keys,
            },
        }, v.shape, w.rope);
        e.barrier();
        try w.o.run(&target.common, e, v.values, v.branch, rows);
        if (w.o.x3 == null) e.barrier();
        try self.norm(ops, e, v.branch, w.o_norm, v.normalized, rows, h, h, h);
        e.barrier();
        self.add(e, x, v.normalized, s.after_attention, rows, h);
        e.barrier();
        if (w.mlp.gate.x3 != null and w.mlp.up.x3 != null and w.mlp.down.x3 != null and target.common.exl3 != null and w.mlp.gate.n <= v.inner_capacity) {
            try target.common.exl3.?.encodeNormMlpFused(
                e,
                w.mlp.gate.x3.?.exl3,
                w.mlp.up.x3.?.exl3,
                w.mlp.down.x3.?.exl3,
                s.after_attention,
                .{ .gain = w.mlp_norm, .eps = self.epsilon, .norm_out = v.normalized },
                v.branch,
                rows,
                &ops,
                v.gate,
                v.up,
                v.inner,
            );
        } else {
            try self.norm(ops, e, s.after_attention, w.mlp_norm, v.normalized, rows, h, h, h);
            e.barrier();
            try mlp(&target.common, e, w.mlp, v, v.normalized, v.branch, rows);
            if (w.mlp.down.x3 == null) e.barrier();
        }
        self.add(e, s.after_attention, v.branch, y, rows, h);
    }

    /// Apply the hidden correction at the chosen draft column with the previous proposal's token.
    pub fn next(self: *const Draft, target: *const model.Model, e: mtl.ComputeEncoder, s: *const Frame, previous: Ref, column: u32) !Ref {
        if (column == 0 or column >= self.width or s.lanes == 0) return error.BadHy4DraftColumn;
        const ops = target.common.dense;
        const rows = s.lanes;
        const h = self.hidden;
        const draft = offset(s.normalized, @as(usize, column) * h);
        target.embedRows(e, previous, s.previous, rows);
        try self.norm(ops, e, draft, self.correct_hidden, s.concat, rows, h, h * self.width, 2 * h);
        e.barrier();
        try self.norm(ops, e, s.previous, self.correct_embed, offset(s.concat, h), rows, h, h, 2 * h);
        e.barrier();
        try mlp(&target.common, e, self.correction, &s.common, s.concat, s.delta, rows);
        if (self.correction.down.x3 == null) e.barrier();
        self.add(e, draft, s.delta, s.previous, rows, h * self.width);
        e.barrier();
        try target.readout(e, s.previous, s.logits, rows);
        return s.logits;
    }

    /// Fast 1-lane correction + SLC-resident Q3 draft lm_head + fused argmax directly into `out_tokens[column - 1]`.
    pub fn nextPick(
        self: *const Draft,
        target: *const model.Model,
        e: mtl.ComputeEncoder,
        s: *const Frame,
        previous: Ref,
        out_tokens: Ref,
        column: u32,
        pick: anytype,
        vocab: u32,
    ) !void {
        if (column == 0 or column >= self.width or s.lanes == 0) return error.BadHy4DraftColumn;
        if (s.lanes == 1) {
            if (self.head_q3) |*hq| {
                if (target.common.exl3) |*xk| {
                    const h = self.hidden;
                    const draft = offset(s.normalized, @as(usize, column) * h);
                    if (self.correction.gate.x3 != null and self.correction.up.x3 != null and self.correction.down.x3 != null) {
                        target.embedRows(e, previous, s.previous, 1);
                        e.barrier();
                        if (xk.encodeDraftCorrectionAndPick(
                            e,
                            draft,
                            s.previous,
                            self.correct_hidden,
                            self.correct_embed,
                            self.epsilon,
                            self.correction.gate.x3.?.exl3,
                            self.correction.up.x3.?.exl3,
                            self.correction.down.x3.?.exl3,
                            hq,
                            out_tokens,
                            column - 1,
                            s.common.gate,
                            s.common.up,
                        )) return;
                    }
                    const ops = target.common.dense;
                    target.embedRows(e, previous, s.previous, 1);
                    try self.norm(ops, e, draft, self.correct_hidden, s.concat, 1, h, h * self.width, 2 * h);
                    e.barrier();
                    try self.norm(ops, e, s.previous, self.correct_embed, offset(s.concat, h), 1, h, h, 2 * h);
                    e.barrier();
                    try mlp(&target.common, e, self.correction, &s.common, s.concat, s.delta, 1);
                    if (self.correction.down.x3 == null) e.barrier();
                    xk.encodeDraftAddAndPick(e, draft, s.delta, hq, out_tokens, column - 1);
                    return;
                }
            }
        }
        const logits = try self.next(target, e, s, previous, column);
        if (target.head.vocab != .exl3) e.barrier();
        pick.pick(e, logits, out_tokens, column - 1, 1, vocab);
        e.barrier();
    }
};

pub const Frame = struct {
    own: common.Buffers,
    capacity: u32,
    lanes: u32 = 0,
    common: common.Scratch,
    streams: [2]Ref,
    concat: Ref,
    delta: Ref,
    normalized: Ref,
    after_attention: Ref,
    previous: Ref,
    logits: Ref,

    pub fn init(a: std.mem.Allocator, d: mtl.Device, target: *const model.Model, draft: *const Draft, lanes: u32, keys: u32) !Frame {
        if (lanes == 0 or draft.blocks.len == 0) return error.BadHy4DraftFrame;
        const rows = try std.math.mul(u32, lanes, draft.width);
        const h = draft.hidden;
        const t = target.host.config.value.text_config;
        var max_inner = draft.correction.gate.n;
        var max_heads: u32 = 0;
        var target_layer: u32 = 0;
        for (draft.blocks) |block| {
            max_inner = @max(max_inner, block.mlp.gate.n);
            if (block.heads > max_heads) {
                max_heads = block.heads;
                target_layer = block.target_kv;
            }
        }
        var temp = try common.Scratch.initForModelWithFlash(a, d, &target.blocks[target_layer].attention, max_inner, keys, rows, false, target.common.projections.nax != null);
        errdefer temp.deinit();
        var b: common.Buffers = .{ .a = a, .d = d };
        errdefer b.clear();
        var out: Frame = .{
            .own = undefined,
            .capacity = lanes,
            .common = temp,
            .streams = .{ try b.rows(rows, h), try b.rows(rows, h) },
            .concat = try b.rows(lanes, 2 * h),
            .delta = try b.rows(lanes, h),
            .normalized = try b.rows(rows, h),
            .after_attention = try b.rows(rows, h),
            .previous = try b.rows(lanes, h),
            .logits = try b.rows(lanes, t.vocab_size),
        };
        out.own = b;
        return out;
    }

    pub fn deinit(self: *Frame) void {
        self.common.deinit();
        self.own.clear();
    }
};
