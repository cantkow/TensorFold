//! Metal buffer, linear, attention, and dense feed-forward weight loaders for Hy4-flash.
const std = @import("std");
const mtl = @import("metal");
const affine = @import("../../core/row_projection.zig");
const core = @import("core");
const cfg = @import("config.zig");
const ihc = @import("ihc.zig");
const mla_gpu = @import("mla_metal.zig");
const shape_ = @import("mla_weights.zig");
const weights = @import("model_weights.zig");
const rope = @import("rope.zig");
const gpu_qkv = @import("metal_tensor_qkv.zig");
const lane = @import("../../core/lane_projection.zig");
const index = @import("metal_index.zig");
const loader = @import("loader.zig");
const exl3_metal = @import("exl3_metal.zig");
const x3 = @import("../../core/exl3_projection.zig");

pub const Ref = mla_gpu.Ref;

pub const Buffers = struct {
    a: std.mem.Allocator,
    d: mtl.Device,
    list: std.ArrayList(mtl.Buffer) = .empty,

    pub fn alloc(self: *Buffers, bytes: usize) !mtl.Buffer {
        const b = try self.d.buffer(bytes, mtl.ResourceOptions.shared);
        errdefer b.deinit();
        try self.list.append(self.a, b);
        return b;
    }

    pub fn upload(self: *Buffers, bytes: []const u8) !mtl.Buffer {
        const b = try self.alloc(bytes.len);
        @memcpy(b.slice(u8, bytes.len), bytes);
        return b;
    }

    pub fn clear(self: *Buffers) void {
        for (self.list.items) |b| b.deinit();
        self.list.deinit(self.a);
    }

    pub fn matrix(self: *Buffers, w: core.quant.mlx.Host) !affine.Weights {
        const view: affine.Weights = .{
            .w = try self.upload(w.words.bytes),
            .scales = try self.upload(w.scales.bytes),
            .biases = try self.upload(w.biases.bytes),
            .n = w.words.shape[0],
            .k = w.scales.shape[1] * w.group,
            .bits = w.bits,
            .group = w.group,
        };
        try view.validate();
        return view;
    }

    /// A dense projection's weights: packed for the tensor units' lane projection when `tensors`
    pub fn linear(self: *Buffers, w: core.quant.mlx.Host, tensors: bool) !Linear {
        const n: u32 = @intCast(w.words.shape[0]);
        const k: u32 = @intCast(w.scales.shape[1] * w.group);
        if (tensors and n % 32 == 0 and w.group == 64 and (w.bits == 4 or w.bits == 8)) {
            const packed_ = try gpu_qkv.Packed.upload(self, &.{w}, gpu_qkv.denseLayout(w.bits, n, k));
            return .{ .tensor = .{ .w = packed_.w, .sb = packed_.sb, .n = n, .k = k } };
        }
        return .{ .portable = try self.matrix(w) };
    }

    pub fn rows(self: *Buffers, count: u32, columns: u32) !Ref {
        return .{ .buffer = try self.alloc(@as(usize, count) * columns * @sizeOf(u16)) };
    }
};

/// A dense projection [n, k]: core affine row kernels, tensor-unit lane projection, BF16 dense, or EXL3.
pub const Linear = union(enum) {
    portable: affine.Weights,
    tensor: struct { w: lane.Ref, sb: lane.Ref, n: u32, k: u32 },
    bf16: struct { w: mtl.Buffer, n: u32, k: u32 },
    exl3: exl3_metal.Linear,

    pub fn outputs(self: Linear) u32 {
        return switch (self) {
            .portable => |w| @intCast(w.n),
            .tensor => |t| t.n,
            .bf16 => |b| b.n,
            .exl3 => |x| x.n_logical,
        };
    }

    pub fn collectExl3(self: Linear, a: std.mem.Allocator, list: *std.ArrayList(x3.Matrix)) !void {
        if (self == .exl3) try list.append(a, self.exl3.m);
    }
};

pub const Linears = @import("metal_linears.zig").Linears;

pub const Merge = struct {
    project: mtl.Buffer,
    bias: mtl.Buffer,
    scale: mtl.Buffer,
    shape: ihc.Shape,

    pub fn upload(b: *Buffers, w: ihc.Weights) !Merge {
        return .{
            .project = try b.upload(w.project.bytes),
            .bias = try b.upload(w.bias.bytes),
            .scale = try b.upload(w.scale.bytes),
            .shape = w.shape,
        };
    }
};

pub const InputWeights = union(enum) {
    portable: struct { q_a: affine.Weights, q_b: affine.Weights, kv_a: affine.Weights, gates: affine.Weights },
    tensor: struct { qkv: gpu_qkv.Packed, q_b: gpu_qkv.Packed, flavor: usize },
    exl3: struct { q_a: Linear, q_b: Linear, kv_a: Linear, gates: Linear },
};

pub const Attention = struct {
    own: Buffers,
    hidden: u32,
    query_rank: u32,
    heads: u32,
    epsilon: f32,
    rope: rope.Parameters,
    merge: Merge,
    norm: mtl.Buffer,
    inputs: InputWeights,
    q_norm: mtl.Buffer,
    kv_norm: mtl.Buffer,
    o: Linear,
    o_norm: mtl.Buffer,
    wk: mtl.Buffer,
    wv: mtl.Buffer,
    kv_b_q8: bool = false,
    bits: u8 = 4,
    sinks: mtl.Buffer,
    /// A sparse layer's compressed indexer (null on sliding layers).
    index: ?index.Weights = null,

    pub fn upload(a: std.mem.Allocator, device: mtl.Device, w: *const weights.TargetLayer, t: cfg.Text) !Attention {
        return uploadForModel(a, device, w, t, false);
    }

    pub fn uploadForModel(a: std.mem.Allocator, device: mtl.Device, w: *const weights.TargetLayer, t: cfg.Text, use_tensors: bool) !Attention {
        if (w.attention.owns_output) return error.Hy4MetalAttentionNeedsFullHeadRange;
        var b: Buffers = .{ .a = a, .d = device };
        errdefer b.clear();
        const heads = w.attention.heads.count;
        const bits = w.project_query.bits;
        const inputs: InputWeights = if (use_tensors)
            .{ .tensor = .{
                .qkv = try gpu_qkv.Packed.upload(&b, &.{ w.project_query, w.project_kv, w.attention.gate }, gpu_qkv.inputLayout(t, bits, heads)),
                .q_b = try gpu_qkv.Packed.upload(&b, &.{w.attention.query}, gpu_qkv.queryLayout(t, bits, heads)),
                .flavor = gpu_qkv.flavor(t, heads),
            } }
        else
            .{ .portable = .{
                .q_a = try b.matrix(w.project_query),
                .q_b = try b.matrix(w.attention.query),
                .kv_a = try b.matrix(w.project_kv),
                .gates = try b.matrix(w.attention.gate),
            } };
        const out: Attention = .{
            .own = undefined,
            .hidden = t.hidden_size,
            .query_rank = t.q_lora_rank,
            .heads = heads,
            .epsilon = t.rms_norm_eps,
            .rope = w.position,
            .merge = try Merge.upload(&b, w.attention_hc),
            .norm = try b.upload(w.attention_norm.bytes),
            .inputs = inputs,
            .q_norm = try b.upload(w.norm_query.bytes),
            .kv_norm = try b.upload(w.norm_kv.bytes),
            .o = try b.linear(w.attention.output, use_tensors),
            .o_norm = try b.upload(w.attention_output_norm.bytes),
            .wk = try b.upload(std.mem.sliceAsBytes(w.absorbed.key)),
            .wv = try b.upload(std.mem.sliceAsBytes(w.absorbed.value)),
            .bits = if (w.absorbed.packed_rows) |p| p.bits else 4,
            .sinks = try b.upload(std.mem.sliceAsBytes(w.sinks[0..heads])),
            .index = if (w.index) |*ix| try index.Weights.upload(&b, ix, use_tensors) else null,
        };
        return withAllocation(out, b);
    }

    pub fn uploadExl3(a: std.mem.Allocator, device: mtl.Device, host: *loader.Loaded, layer: u32) !Attention {
        const t = host.config.value.text_config;
        const h = t.hidden_size;
        const shape = t.headShape(layer);
        const heads = shape.heads;
        const kind = t.layer_types[layer];
        var b: Buffers = .{ .a = a, .d = device };
        errdefer b.clear();
        const ck = &host.checkpoint;

        var pb: [96]u8 = undefined;
        const p = try std.fmt.bufPrint(&pb, "model.layers.{d}.", .{layer});
        var nb: [160]u8 = undefined;

        const kv_rows: usize = @as(usize, heads) * (shape_.nope + shape_.value_width);
        const kv_b_t = try ck.get(try std.fmt.bufPrint(&nb, "{s}self_attn.kv_b_proj.weight", .{p}));
        if (kv_b_t.rank != 2 or kv_b_t.shape[0] != kv_rows or kv_b_t.shape[1] != shape_.latent)
            return error.BadHy4MlaWeight;
        var absorbed = switch (kv_b_t.dtype) {
            .f16 => try shape_.splitF16(a, kv_b_t.bytes, heads),
            .bf16 => try shape_.splitBf16(a, kv_b_t.bytes, heads),
            else => return error.BadTensorDType,
        };
        defer absorbed.deinit(a);

        var all_sinks: [64]f32 = undefined;
        const sink = try host.attentionSink(.target, layer, &all_sinks);

        const q_a = try exl3_metal.loadLinear(&b, ck, try std.fmt.bufPrint(&nb, "{s}self_attn.q_a_proj", .{p}), h, t.q_lora_rank);
        const q_b = try exl3_metal.loadLinear(&b, ck, try std.fmt.bufPrint(&nb, "{s}self_attn.q_b_proj", .{p}), t.q_lora_rank, shape.queryRows());
        const kv_a = try exl3_metal.loadLinear(&b, ck, try std.fmt.bufPrint(&nb, "{s}self_attn.kv_a_proj_with_mqa", .{p}), h, shape_.absorbed_stride);
        const gates = try exl3_metal.loadLinear(&b, ck, try std.fmt.bufPrint(&nb, "{s}self_attn.linear_gate", .{p}), h, @as(usize, heads) * shape_.value_width);
        const o = try exl3_metal.loadLinear(&b, ck, try std.fmt.bufPrint(&nb, "{s}self_attn.o_proj", .{p}), @as(usize, heads) * shape_.value_width, h);

        const use_q8 = device.tensorUnits();
        var wk_buf: mtl.Buffer = undefined;
        var wv_buf: mtl.Buffer = undefined;
        if (use_q8) {
            var q8 = try shape_.quantizeQ8(a, absorbed, heads);
            defer q8.deinit(a);
            wk_buf = try b.upload(q8.key);
            wv_buf = try b.upload(q8.value);
        } else {
            wk_buf = try b.upload(std.mem.sliceAsBytes(absorbed.key));
            wv_buf = try b.upload(std.mem.sliceAsBytes(absorbed.value));
        }
        const hc = try ihc.Weights.read(host, .{ .attention = layer }, 1);
        const out: Attention = .{
            .own = undefined,
            .hidden = h,
            .query_rank = t.q_lora_rank,
            .heads = heads,
            .epsilon = t.rms_norm_eps,
            .rope = try t.rotary(kind),
            .merge = try Merge.upload(&b, hc),
            .norm = try exl3_metal.uploadBf16Tensor(&b, ck, try std.fmt.bufPrint(&nb, "{s}input_layernorm.weight", .{p}), &.{h}),
            .inputs = .{ .exl3 = .{
                .q_a = .{ .exl3 = q_a },
                .q_b = .{ .exl3 = q_b },
                .kv_a = .{ .exl3 = kv_a },
                .gates = .{ .exl3 = gates },
            } },
            .q_norm = try exl3_metal.uploadBf16Tensor(&b, ck, try std.fmt.bufPrint(&nb, "{s}self_attn.q_a_layernorm.weight", .{p}), &.{t.q_lora_rank}),
            .kv_norm = try exl3_metal.uploadBf16Tensor(&b, ck, try std.fmt.bufPrint(&nb, "{s}self_attn.kv_a_layernorm.weight", .{p}), &.{t.kv_lora_rank}),
            .o = .{ .exl3 = o },
            .o_norm = try exl3_metal.uploadBf16Tensor(&b, ck, try std.fmt.bufPrint(&nb, "{s}self_attn.post_proj_norm.weight", .{p}), &.{h}),
            .wk = wk_buf,
            .wv = wv_buf,
            .kv_b_q8 = use_q8,
            .bits = 4,
            .sinks = try b.upload(std.mem.sliceAsBytes(sink)),
            .index = if (kind == .deepseek_sparse_attention) try index.Weights.uploadExl3(&b, host, layer) else null,
        };
        return withAllocation(out, b);
    }

    pub fn collectExl3(self: *const Attention, a: std.mem.Allocator, list: *std.ArrayList(x3.Matrix)) !void {
        if (self.inputs == .exl3) {
            const m = self.inputs.exl3;
            try m.q_a.collectExl3(a, list);
            try m.q_b.collectExl3(a, list);
            try m.kv_a.collectExl3(a, list);
            try m.gates.collectExl3(a, list);
        }
        try self.o.collectExl3(a, list);
        if (self.index) |*ix| {
            try ix.query.collectExl3(a, list);
            try ix.token_keys.collectExl3(a, list);
            try ix.head_weights.collectExl3(a, list);
        }
    }

    pub fn deinit(self: *Attention) void {
        self.own.clear();
        self.* = undefined;
    }
};

pub const Feed = struct {
    own: Buffers,
    merge: Merge,
    norm: mtl.Buffer,
    gate: Linear,
    up: Linear,
    down: Linear,
    output_norm: mtl.Buffer,

    pub fn upload(a: std.mem.Allocator, device: mtl.Device, w: *const weights.TargetLayer) !Feed {
        return uploadForModel(a, device, w, false);
    }

    pub fn uploadForModel(a: std.mem.Allocator, device: mtl.Device, w: *const weights.TargetLayer, use_tensors: bool) !Feed {
        if (w.feed != .dense) return error.Hy4DenseFeedRequired;
        var b: Buffers = .{ .a = a, .d = device };
        errdefer b.clear();
        const feed = w.feed.dense;
        const out: Feed = .{
            .own = undefined,
            .merge = try Merge.upload(&b, w.mlp_hc),
            .norm = try b.upload(w.mlp_norm.bytes),
            .gate = try b.linear(feed.projections.gate, use_tensors),
            .up = try b.linear(feed.projections.up, use_tensors),
            .down = try b.linear(feed.projections.down, use_tensors),
            .output_norm = try b.upload(feed.norm.bytes),
        };
        return withAllocation(out, b);
    }

    pub fn uploadExl3(a: std.mem.Allocator, device: mtl.Device, host: *loader.Loaded, layer: u32) !Feed {
        const t = host.config.value.text_config;
        const h = t.hidden_size;
        const inner = t.intermediate_size;
        var b: Buffers = .{ .a = a, .d = device };
        errdefer b.clear();
        const ck = &host.checkpoint;
        var nb: [160]u8 = undefined;
        const hc = try ihc.Weights.read(host, .{ .feed_forward = layer }, 1);
        const out: Feed = .{
            .own = undefined,
            .merge = try Merge.upload(&b, hc),
            .norm = try exl3_metal.uploadBf16Tensor(&b, ck, try std.fmt.bufPrint(&nb, "model.layers.{d}.post_attention_layernorm.weight", .{layer}), &.{h}),
            .gate = .{ .exl3 = try exl3_metal.loadLinear(&b, ck, try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.gate_proj", .{layer}), h, inner) },
            .up = .{ .exl3 = try exl3_metal.loadLinear(&b, ck, try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.up_proj", .{layer}), h, inner) },
            .down = .{ .exl3 = try exl3_metal.loadLinear(&b, ck, try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.down_proj", .{layer}), inner, h) },
            .output_norm = try exl3_metal.uploadBf16Tensor(&b, ck, try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.post_fc2_norm.weight", .{layer}), &.{h}),
        };
        return withAllocation(out, b);
    }

    pub fn collectExl3(self: *const Feed, a: std.mem.Allocator, list: *std.ArrayList(x3.Matrix)) !void {
        try self.gate.collectExl3(a, list);
        try self.up.collectExl3(a, list);
        try self.down.collectExl3(a, list);
    }

    pub fn deinit(self: *Feed) void {
        self.own.clear();
        self.* = undefined;
    }
};

pub fn withAllocation(out: anytype, b: Buffers) @TypeOf(out) {
    var owned = out;
    owned.own = b;
    return owned;
}
