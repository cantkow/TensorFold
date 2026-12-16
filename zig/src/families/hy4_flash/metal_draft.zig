//! DFly2 on Metal. The scheduler supplies the target KV and retained indices for each draft layer.
const std = @import("std");
const mtl = @import("metal");
const source = @import("kernel_sources");
const dense_ops = @import("draft_ops");
const affine = @import("../../core/row_projection.zig");
const ck = @import("loader.zig");
const model = @import("metal_model.zig");
const common = @import("metal_dense.zig");
const mla = @import("mla_metal.zig");
const weights = @import("model_weights.zig");
const geom = @import("mla_weights.zig");
const rope = @import("rope.zig");
const exl3_metal = @import("exl3_metal.zig");
const x3 = @import("../../core/exl3_projection.zig");

pub const Ref = common.Ref;

/// TF_HY4_DRAFT_BITS=4 or 8 quantizes DFly2's BF16 linears at load (MLX affine
fn draftBits() !?u8 {
    const bits = try @import("sys").environment.read(u32, "TF_HY4_DRAFT_BITS", 16);
    return if (bits == 16) null else @intCast(bits);
}

fn bf16Round(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @intCast((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn bf16Value(w: u16) f32 {
    return @bitCast(@as(u32, w) << 16);
}

/// MLX affine quantization of a BF16 [n, k] matrix
fn quantize(b: *common.Buffers, bytes: []const u8, n: u32, k: u32, bits: u8) !affine.Weights {
    const group = 64;
    const groups = k / group;
    const per_row = k * bits / 32;
    const words = try b.alloc(@as(usize, n) * per_row * 4);
    const scales = try b.alloc(@as(usize, n) * groups * 2);
    const biases = try b.alloc(@as(usize, n) * groups * 2);
    const wq = words.slice(u32, @as(usize, n) * per_row);
    const sq = scales.slice(u16, @as(usize, n) * groups);
    const bq = biases.slice(u16, @as(usize, n) * groups);
    @memset(wq, 0);
    const levels: f32 = @floatFromInt((@as(u32, 1) << @intCast(bits)) - 1);
    for (0..n) |r| for (0..groups) |g| {
        var lo: f32 = std.math.inf(f32);
        var hi: f32 = -std.math.inf(f32);
        const base = r * k + g * group;
        for (0..group) |i| {
            const v = bf16Value(std.mem.readInt(u16, bytes[2 * (base + i) ..][0..2], .little));
            lo = @min(lo, v);
            hi = @max(hi, v);
        }
        var scale = (hi - lo) / levels;
        if (!(scale > 0)) scale = 1;
        const s16 = bf16Round(scale);
        const b16 = bf16Round(lo);
        sq[r * groups + g] = s16;
        bq[r * groups + g] = b16;
        const sf = bf16Value(s16);
        const bf = bf16Value(b16);
        for (0..group) |i| {
            const v = bf16Value(std.mem.readInt(u16, bytes[2 * (base + i) ..][0..2], .little));
            const code: u32 = @intFromFloat(std.math.clamp(@round((v - bf) / sf), 0, levels));
            const at = (g * group + i) * bits;
            wq[r * per_row + at / 32] |= code << @intCast(at % 32);
        }
    };
    const out: affine.Weights = .{ .w = words, .scales = scales, .biases = biases, .n = n, .k = k, .bits = bits, .group = group };
    try out.validate();
    return out;
}

const Linear = struct {
    w: ?mtl.Buffer = null,
    q: ?affine.Weights = null,
    x3: ?common.Linear = null,
    n: u32,
    k: u32,
    fn upload(b: *common.Buffers, t: @import("core").checkpoint_host.Tensor) !Linear {
        const n: u32 = @intCast(t.shape[0]);
        const k: u32 = @intCast(t.shape[1]);
        if (try draftBits()) |bits| if (k % 512 == 0 and n % 8 == 0) {
            if (quantize(b, t.bytes, n, k, bits)) |q| return .{ .w = null, .q = q, .n = n, .k = k } else |_| {}
        };
        return .{ .w = try b.upload(t.bytes), .n = n, .k = k };
    }
    fn uploadExl3(b: *common.Buffers, checkpoint: *@import("core").Checkpoint, prefix: []const u8, k: usize, n_logical: usize) !Linear {
        const lin = try exl3_metal.loadLinear(b, checkpoint, prefix, k, n_logical);
        return .{ .x3 = .{ .exl3 = lin }, .n = @intCast(n_logical), .k = @intCast(k) };
    }
    fn collectExl3(self: Linear, a: std.mem.Allocator, list: *std.ArrayList(x3.Matrix)) !void {
        if (self.x3) |xl| try xl.collectExl3(a, list);
    }
    fn run(p: Linear, kernels: *const common.Kernels, e: mtl.ComputeEncoder, x: Ref, y: Ref, rows: u32) !void {
        if (p.x3) |xl| return kernels.linear(e, xl, x, y, rows);
        if (p.q) |q| return kernels.project(e, q, x, y, rows);
        try kernels.dense.linear(e, dr(x), .{ .buf = p.w.? }, dr(y), .{
            .rows = rows,
            .n = p.n,
            .k = p.k,
            .x_stride = p.k,
            .w_stride = p.k,
            .y_stride = p.n,
        });
    }
};

fn reference(b: mtl.Buffer) Ref {
    return .{ .buffer = b };
}

fn dr(x: Ref) dense_ops.Ref {
    return .{ .buf = x.buffer, .off = x.offset };
}

fn offset(x: Ref, words: usize) Ref {
    return .{ .buffer = x.buffer, .offset = x.offset + words * @sizeOf(u16) };
}

const Feed = struct { gate: Linear, up: Linear, down: Linear };

pub const Block = struct {
    target_kv: u32,
    target_index: u32,
    heads: u32,
    rope: rope.Parameters,
    norm: mtl.Buffer,
    q_low: Linear,
    q_norm: mtl.Buffer,
    q_high: Linear,
    kv: Linear,
    kv_norm: mtl.Buffer,
    wk: mtl.Buffer,
    wv: mtl.Buffer,
    kv_b_q8: bool = false,
    gate: Linear,
    o: Linear,
    o_norm: mtl.Buffer,
    sinks: mtl.Buffer,
    mlp_norm: mtl.Buffer,
    mlp: Feed,

    fn upload(b: *common.Buffers, host: *ck.Loaded, layer: u32) !Block {
        var weights_ = try weights.DraftLayer.read(b.a, host, layer, .{ .rank = 0, .world = 1 });
        defer weights_.deinit(b.a);
        const t = host.config.value.text_config;
        const heads = weights_.heads.count;
        return .{
            .target_kv = weights_.target_kv,
            .target_index = weights_.target_index,
            .heads = heads,
            .rope = try t.rotary(t.layer_types[weights_.target_kv]),
            .norm = try b.upload(weights_.input_norm.bytes),
            .q_low = try Linear.upload(b, weights_.query_low),
            .q_norm = try b.upload(weights_.query_norm.bytes),
            .q_high = try Linear.upload(b, weights_.query_high),
            .kv = try Linear.upload(b, weights_.kv_low),
            .kv_norm = try b.upload(weights_.kv_norm.bytes),
            .wk = try b.upload(std.mem.sliceAsBytes(weights_.absorbed.key)),
            .wv = try b.upload(std.mem.sliceAsBytes(weights_.absorbed.value)),
            .gate = try Linear.upload(b, weights_.gate),
            .o = try Linear.upload(b, weights_.output),
            .o_norm = try b.upload(weights_.output_norm.bytes),
            .sinks = try b.upload(std.mem.sliceAsBytes(weights_.sinks[0..heads])),
            .mlp_norm = try b.upload(weights_.mlp_norm.bytes),
            .mlp = .{
                .gate = try Linear.upload(b, weights_.mlp.gate),
                .up = try Linear.upload(b, weights_.mlp.up),
                .down = try Linear.upload(b, weights_.mlp.down),
            },
        };
    }

    fn uploadExl3(b: *common.Buffers, host: *ck.Loaded, layer: u32) !Block {
        const cfg = host.config.value;
        const t = cfg.text_config;
        const h = t.hidden_size;
        const inner = cfg.dfly_intermediate_size orelse try std.math.mul(u32, h, 3);
        const target_kv = cfg.dfly_target_kv_layers[layer];
        const target_index = cfg.dfly_target_index_layer[layer];
        const shape = t.headShape(target_kv);
        const heads = shape.heads;
        const channels: usize = @as(usize, heads) * geom.value_width;
        const checkpoint = &host.checkpoint;

        var pb: [96]u8 = undefined;
        const p = try std.fmt.bufPrint(&pb, "model.dfly_layers.{d}.", .{layer});
        var nb: [160]u8 = undefined;

        const kv_rows: usize = @as(usize, heads) * (geom.nope + geom.value_width);
        const kv_b_t = try checkpoint.get(try std.fmt.bufPrint(&nb, "{s}self_attn.kv_b_proj.weight", .{p}));
        if (kv_b_t.rank != 2 or kv_b_t.shape[0] != kv_rows or kv_b_t.shape[1] != geom.latent)
            return error.BadHy4MlaWeight;
        var absorbed = switch (kv_b_t.dtype) {
            .f16 => try geom.splitF16(b.a, kv_b_t.bytes, heads),
            .bf16 => try geom.splitBf16(b.a, kv_b_t.bytes, heads),
            else => return error.BadTensorDType,
        };
        defer absorbed.deinit(b.a);

        var all_sinks: [64]f32 = undefined;
        const sink = try host.attentionSink(.draft, layer, &all_sinks);

        const use_q8 = b.d.tensorUnits();
        var wk_buf: mtl.Buffer = undefined;
        var wv_buf: mtl.Buffer = undefined;
        if (use_q8) {
            var q8 = try geom.quantizeQ8(b.a, absorbed, heads);
            defer q8.deinit(b.a);
            wk_buf = try b.upload(q8.key);
            wv_buf = try b.upload(q8.value);
        } else {
            wk_buf = try b.upload(std.mem.sliceAsBytes(absorbed.key));
            wv_buf = try b.upload(std.mem.sliceAsBytes(absorbed.value));
        }

        return .{
            .target_kv = target_kv,
            .target_index = target_index,
            .heads = heads,
            .rope = try t.rotary(t.layer_types[target_kv]),
            .norm = try exl3_metal.uploadBf16Tensor(b, checkpoint, try std.fmt.bufPrint(&nb, "{s}input_layernorm.weight", .{p}), &.{h}),
            .q_low = try Linear.uploadExl3(b, checkpoint, try std.fmt.bufPrint(&nb, "{s}self_attn.q_a_proj", .{p}), h, t.q_lora_rank),
            .q_norm = try exl3_metal.uploadBf16Tensor(b, checkpoint, try std.fmt.bufPrint(&nb, "{s}self_attn.q_a_layernorm.weight", .{p}), &.{t.q_lora_rank}),
            .q_high = try Linear.uploadExl3(b, checkpoint, try std.fmt.bufPrint(&nb, "{s}self_attn.q_b_proj", .{p}), t.q_lora_rank, shape.queryRows()),
            .kv = try Linear.uploadExl3(b, checkpoint, try std.fmt.bufPrint(&nb, "{s}self_attn.kv_a_proj_with_mqa", .{p}), h, geom.absorbed_stride),
            .kv_norm = try exl3_metal.uploadBf16Tensor(b, checkpoint, try std.fmt.bufPrint(&nb, "{s}self_attn.kv_a_layernorm.weight", .{p}), &.{t.kv_lora_rank}),
            .wk = wk_buf,
            .wv = wv_buf,
            .kv_b_q8 = use_q8,
            .gate = try Linear.uploadExl3(b, checkpoint, try std.fmt.bufPrint(&nb, "{s}self_attn.linear_gate", .{p}), h, channels),
            .o = try Linear.uploadExl3(b, checkpoint, try std.fmt.bufPrint(&nb, "{s}self_attn.o_proj", .{p}), channels, h),
            .o_norm = try exl3_metal.uploadBf16Tensor(b, checkpoint, try std.fmt.bufPrint(&nb, "{s}self_attn.post_proj_norm.weight", .{p}), &.{h}),
            .sinks = try b.upload(std.mem.sliceAsBytes(sink)),
            .mlp_norm = try exl3_metal.uploadBf16Tensor(b, checkpoint, try std.fmt.bufPrint(&nb, "{s}post_attention_layernorm.weight", .{p}), &.{h}),
            .mlp = .{
                .gate = try Linear.uploadExl3(b, checkpoint, try std.fmt.bufPrint(&nb, "{s}mlp.gate_proj", .{p}), h, inner),
                .up = try Linear.uploadExl3(b, checkpoint, try std.fmt.bufPrint(&nb, "{s}mlp.up_proj", .{p}), h, inner),
                .down = try Linear.uploadExl3(b, checkpoint, try std.fmt.bufPrint(&nb, "{s}mlp.down_proj", .{p}), inner, h),
            },
        };
    }

    fn collectExl3(self: Block, a: std.mem.Allocator, list: *std.ArrayList(x3.Matrix)) !void {
        try self.q_low.collectExl3(a, list);
        try self.q_high.collectExl3(a, list);
        try self.kv.collectExl3(a, list);
        try self.gate.collectExl3(a, list);
        try self.o.collectExl3(a, list);
        try self.mlp.gate.collectExl3(a, list);
        try self.mlp.up.collectExl3(a, list);
        try self.mlp.down.collectExl3(a, list);
    }
};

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
