//! DFly2 Metal linear, feed-forward, and block weight loaders for Hy4-flash.
const std = @import("std");
const mtl = @import("metal");
const dense_ops = @import("draft_ops");
const affine = @import("../../core/row_projection.zig");
const ck = @import("loader.zig");
const common = @import("metal_dense.zig");
const weights = @import("model_weights.zig");
const geom = @import("mla_weights.zig");
const rope = @import("rope.zig");
const exl3_metal = @import("exl3_metal.zig");
const x3 = @import("../../core/exl3_projection.zig");

const Ref = common.Ref;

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

pub const Linear = struct {
    w: ?mtl.Buffer = null,
    q: ?affine.Weights = null,
    x3: ?common.Linear = null,
    n: u32,
    k: u32,
    pub fn upload(b: *common.Buffers, t: @import("core").checkpoint_host.Tensor) !Linear {
        const n: u32 = @intCast(t.shape[0]);
        const k: u32 = @intCast(t.shape[1]);
        if (try draftBits()) |bits| if (k % 512 == 0 and n % 8 == 0) {
            if (quantize(b, t.bytes, n, k, bits)) |q| return .{ .w = null, .q = q, .n = n, .k = k } else |_| {}
        };
        return .{ .w = try b.upload(t.bytes), .n = n, .k = k };
    }
    pub fn uploadExl3(b: *common.Buffers, checkpoint: *@import("core").Checkpoint, prefix: []const u8, k: usize, n_logical: usize) !Linear {
        const lin = try exl3_metal.loadLinear(b, checkpoint, prefix, k, n_logical);
        return .{ .x3 = .{ .exl3 = lin }, .n = @intCast(n_logical), .k = @intCast(k) };
    }
    pub fn collectExl3(self: Linear, a: std.mem.Allocator, list: *std.ArrayList(x3.Matrix)) !void {
        if (self.x3) |xl| try xl.collectExl3(a, list);
    }
    pub fn run(p: Linear, kernels: *const common.Kernels, e: mtl.ComputeEncoder, x: Ref, y: Ref, rows: u32) !void {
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

pub fn dr(x: Ref) dense_ops.Ref {
    return .{ .buf = x.buffer, .off = x.offset };
}

pub const Feed = struct { gate: Linear, up: Linear, down: Linear };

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

    pub fn upload(b: *common.Buffers, host: *ck.Loaded, layer: u32) !Block {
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

    pub fn uploadExl3(b: *common.Buffers, host: *ck.Loaded, layer: u32) !Block {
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

    pub fn collectExl3(self: Block, a: std.mem.Allocator, list: *std.ArrayList(x3.Matrix)) !void {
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
