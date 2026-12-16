//! The native Metal attention and dense feed-forward layer passes for Hy4-flash.
const std = @import("std");
const mtl = @import("metal");
const affine = @import("../../core/row_projection.zig");
const dense = @import("draft_ops");
const core = @import("core");
const cfg = @import("config.zig");
const ihc = @import("ihc.zig");
const ihc_gpu = @import("ihc_metal.zig");
const mla_gpu = @import("mla_metal.zig");
const mha = @import("mla_attention.zig");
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

const InputWeights = union(enum) {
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

pub const Scratch = @import("metal_scratch.zig").Scratch;

pub const Rows = @import("metal_linears.zig").Rows;

fn twoStep(keys: u32) bool {
    return keys >= 1024;
}

pub const CacheRows = struct {
    positions: Ref,
    write_slots: Ref,
    retained: Ref,
    counts: Ref,
    cache: Ref,
    capacity: u32,
    /// When every row's keys are one contiguous run: their ranges and tiles, for the tensor units' flash kernel.
    ranges: ?mla_gpu.KeyRanges = null,
    /// The widest row's live key count this pass (0: unknown), which sizes the decode attention split.
    live_keys: u32 = 0,
    /// A sparse layer's indexer for this pass (null: it attends `retained`, the probe's contexts under 2,048).
    index: ?index.Pass = null,
};

pub const Kernels = struct {
    affine: affine.Pipelines,
    dense: dense.Ops,
    merge: ihc_gpu.Kernels,
    projections: mla_gpu.Projections,
    attention: mla_gpu.Attention,
    tensors: ?gpu_qkv.Kernels = null,
    rows: ?Rows = null,
    linears: ?Linears = null,
    exl3: ?exl3_metal.Kernels = null,

    pub fn load(device: mtl.Device) !Kernels {
        var row_project = try affine.Pipelines.load(device);
        errdefer row_project.deinit();
        const normalize = try dense.Ops.init(device);
        errdefer normalize.deinit();
        var merge = try ihc_gpu.Kernels.load(device);
        errdefer merge.deinit();
        var proj = try mla_gpu.Projections.load(device);
        errdefer proj.deinit();
        return .{
            .affine = row_project,
            .dense = normalize,
            .merge = merge,
            .projections = proj,
            .attention = try mla_gpu.Attention.load(device),
        };
    }

    pub fn deinit(self: *Kernels) void {
        if (self.exl3) |*x| x.deinit();
        if (self.linears) |*l| l.deinit();
        if (self.rows) |r| r.deinit();
        if (self.tensors) |t| t.deinit();
        self.attention.deinit();
        self.projections.deinit();
        self.merge.deinit();
        self.dense.deinit();
        self.affine.deinit();
    }

    pub fn loadForModel(a: std.mem.Allocator, device: mtl.Device, t: cfg.Text, bits: u8) !Kernels {
        var out = try load(device);
        errdefer out.deinit();
        if (device.tensorUnits()) out.tensors = try gpu_qkv.Kernels.load(a, device, t, bits);
        if (device.tensorUnits()) out.linears = try Linears.load(a, device, t, bits);
        out.rows = try Rows.load(a, device);
        if (device.tensorUnits()) out.projections.nax = try mla_gpu.Nax.load(a, device);
        return out;
    }

    pub fn loadExl3(a: std.mem.Allocator, device: mtl.Device) !Kernels {
        var out = try load(device);
        errdefer out.deinit();
        out.rows = try Rows.load(a, device);
        if (device.tensorUnits()) out.projections.nax = try mla_gpu.Nax.load(a, device);
        out.exl3 = try exl3_metal.Kernels.load(device);
        return out;
    }

    pub fn project(self: *const Kernels, e: mtl.ComputeEncoder, w: affine.Weights, x: Ref, y: Ref, rows: u32) !void {
        var call = try affine.call(&self.affine, w, rows, false);
        if (self.rows) |r| if (r.choose(w, rows)) |pipe| {
            call.pipeline = pipe;
            call.groups = w.n / (r.rps * r.sg());
            call.threads = 32 * r.sg();
        };
        e.setPipeline(call.pipeline);
        e.setBuffer(x.buffer, x.offset, 0);
        e.setBuffer(w.w, w.w_off, 1);
        e.setBuffer(w.scales, w.s_off, 2);
        e.setBuffer(w.biases, w.b_off, 3);
        e.setValue(call.dims, 4);
        e.setBuffer(y.buffer, y.offset, 5);
        e.dispatchGroups(mtl.Size.of(call.groups, 1, 1), mtl.Size.of(call.threads, 1, 1));
    }

    /// y = x W^T for a dense projection, on whichever kernels its weights were packed for.
    pub fn linear(self: *const Kernels, e: mtl.ComputeEncoder, w: Linear, x: Ref, y: Ref, rows: u32) !void {
        return self.linearsFrom(e, x, &.{.{ .w = w, .y = y }}, rows);
    }

    pub const Out = struct { w: Linear, y: Ref };

    /// Every projection of the same input x: on tensor units one group-sums pass, a barrier
    pub fn linearsFrom(self: *const Kernels, e: mtl.ComputeEncoder, x: Ref, outs: []const Out, rows: u32) !void {
        if (outs.len == 0) return;
        if (outs[0].w != .tensor) {
            if (outs.len > 1 and outs[0].w == .exl3) {
                var all_exl3 = true;
                for (outs[1..]) |o| if (o.w != .exl3) {
                    all_exl3 = false;
                    break;
                };
                if (all_exl3 and outs.len <= 8) {
                    const xk = if (self.exl3) |*p| p else return error.Hy4LinearsMissing;
                    var items: [8]exl3_metal.WaveItem = undefined;
                    for (outs, 0..) |o, i| items[i] = .{ .lin = o.w.exl3, .x = x, .y = o.y };
                    return xk.encodeWave(e, items[0..outs.len], rows);
                }
            }
            for (outs) |o| {
                switch (o.w) {
                    .portable => |w| try self.project(e, w, x, o.y, rows),
                    .bf16 => |w| {
                        if (self.exl3) |*xk| {
                            if (rows <= 8 and w.k % 4 == 0 and (w.n <= 256 or rows <= 2) and xk.encodeBf16GemvNoBarrier(e, x, w.w, o.y, rows, w.n, w.k)) continue;
                            if ((w.n >= 1024 or rows >= 16) and xk.encodeBfGemmNoBarrier(e, x, w.w, o.y, rows, w.n, w.k)) continue;
                        }
                        try self.dense.linear(e, dref(x), .{ .buf = w.w }, dref(o.y), .{
                            .rows = rows,
                            .n = w.n,
                            .k = w.k,
                            .x_stride = w.k,
                            .w_stride = w.k,
                            .y_stride = w.n,
                        });
                    },
                    .exl3 => |w| {
                        const xk = if (self.exl3) |*p| p else return error.Hy4LinearsMissing;
                        try xk.encodeLinear(e, w, x, o.y, rows);
                    },
                    .tensor => return error.Hy4LinearsMissing,
                }
            }
            return;
        }
        const all = &(self.linears orelse return error.Hy4LinearsMissing);
        const k = outs[0].w.tensor.k;
        // small passes: the kernels that add their own group sums (the same words, no sums pass or barrier)
        if (rows <= gpu_qkv.inline_rows) inline_sums: {
            for (outs) |o| if (all.findInline(o.w.tensor.n, o.w.tensor.k) == null) break :inline_sums;
            for (outs) |o| try all.findInline(o.w.tensor.n, o.w.tensor.k).?.encode(e, tref(x), o.w.tensor.w, o.w.tensor.sb, tref(o.y), rows);
            return;
        }
        const first = all.find(outs[0].w.tensor.n, k) orelse return error.Hy4LinearShapeMissing;
        const shared = first.reg and first.sums_pipe != null and rows <= Linears.sum_rows;
        const stride: u32 = 16 * ((rows + 15) / 16);
        if (shared) {
            e.setPipeline(first.sums_pipe.?);
            e.setBuffer(x.buffer, x.offset, 0);
            e.setValue(@as(i32, @intCast(rows)), 1);
            e.setBuffer(all.sums.?, 0, 2);
            e.setValue(@as(i32, @intCast(stride)), 3);
            e.dispatchThreads(.{ .width = stride * (k / 64) }, .{ .width = 256 });
            e.barrier();
        }
        for (outs) |o| {
            const m = o.w.tensor;
            if (m.k != k) return error.Hy4LinearInputsDiffer;
            const p = all.find(m.n, m.k) orelse return error.Hy4LinearShapeMissing;
            if (shared)
                try p.encodeSums(e, tref(x), m.w, m.sb, .{ .ref = .{ .buf = all.sums.? }, .stride = stride }, tref(o.y), rows)
            else
                try p.encode(e, tref(x), m.w, m.sb, tref(o.y), rows);
        }
    }

    pub fn dref(x: Ref) dense.Ref {
        return .{ .buf = x.buffer, .off = x.offset };
    }

    fn tref(x: Ref) lane.Ref {
        return .{ .buf = x.buffer, .off = x.offset };
    }

    pub fn norm(self: *const Kernels, e: mtl.ComputeEncoder, x: Ref, gain: mtl.Buffer, y: Ref, rows: u32, width: u32, epsilon: f32) !void {
        try self.dense.norm(e, dref(x), .{ .buf = gain }, dref(y), .{
            .rows = rows,
            .heads = 1,
            .dim = width,
            .x_stride = width,
            .y_stride = width,
            .eps = epsilon,
        });
    }

    /// Where a sub-block sits between seams: `ready` when the previous tail already wrote this collapse's partials
    pub const Seam = struct { ready: bool = false, headed: bool = false, next: ?Merge = null, next_gain: ?mtl.Buffer = null };

    /// Decode passes fuse each tail with the next head.
    pub fn fusedSeams(rows: u32) bool {
        return rows <= ihc_gpu.Kernels.seam_rows;
    }

    /// The collapse and input norm in two launches at most (partials unless `ready`, then gates, row and norm).
    pub fn collapseSeam(self: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Merge, gain: mtl.Buffer, s: *const Scratch, ready: bool) !ihc.Shape {
        return self.collapseSeamFrom(e, x, w, gain, s, .{ .ready = ready });
    }

    pub fn collapseSeamFrom(self: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Merge, gain: mtl.Buffer, s: *const Scratch, seam: Seam) !ihc.Shape {
        const ready = seam.ready;
        var shape = w.shape;
        shape.rows = s.shape.rows;
        if (seam.headed) return shape;
        const part: ihc_gpu.Ref = .{ .buffer = s.ihc_partials.buffer, .offset = s.ihc_partials.offset };
        const hidden: ihc_gpu.Ref = .{ .buffer = x.buffer, .offset = x.offset };
        if (!ready) {
            try self.merge.seamPartials(e, hidden, .{ .buffer = w.project }, part, shape);
            e.barrier();
        }
        try self.merge.headPass(e, .{
            .hidden = hidden,
            .partials = part,
            .bias = .{ .buffer = w.bias },
            .scale = .{ .buffer = w.scale },
            .gain = .{ .buffer = gain },
            .collapsed = .{ .buffer = s.merged.buffer, .offset = s.merged.offset },
            .normalized = .{ .buffer = s.normalized.buffer, .offset = s.normalized.offset },
            .post = .{ .buffer = s.post.buffer, .offset = s.post.offset },
        }, shape, shape.eps);
        e.barrier();
        return shape;
    }

    /// A sub-block's end: its branch (two added, for the experts) through the output norm, mixed into `out`
    pub fn tail(self: *const Kernels, e: mtl.ComputeEncoder, branch: Ref, branch2: ?Ref, gain: mtl.Buffer, eps: f32, x: Ref, out: Ref, s: *const Scratch, shape: ihc.Shape, next: ?Merge) !void {
        return self.tailTo(e, branch, branch2, gain, eps, x, out, s, shape, .{ .next = next });
    }

    pub fn tailTo(self: *const Kernels, e: mtl.ComputeEncoder, branch: Ref, branch2: ?Ref, gain: mtl.Buffer, eps: f32, x: Ref, out: Ref, s: *const Scratch, shape: ihc.Shape, seam: Seam) !void {
        const next = seam.next;
        if (next) |n| if (seam.next_gain) |ng| if (fusedSeams(shape.rows) and shape.width == 12 * 256) {
            const r = ihc_gpu.Ref;
            return self.merge.seamPass(e, .{
                .branch = r{ .buffer = branch.buffer, .offset = branch.offset },
                .branch2 = if (branch2) |b2| r{ .buffer = b2.buffer, .offset = b2.offset } else null,
                .gain = .{ .buffer = gain },
                .residual = .{ .buffer = x.buffer, .offset = x.offset },
                .post = .{ .buffer = s.post.buffer, .offset = s.post.offset },
                .output = .{ .buffer = out.buffer, .offset = out.offset },
                .next = r{ .buffer = n.project },
                .partials = .{ .buffer = s.ihc_partials.buffer, .offset = s.ihc_partials.offset },
            }, .{
                .bias = .{ .buffer = n.bias },
                .scale = .{ .buffer = n.scale },
                .gain = .{ .buffer = ng },
                .collapsed = .{ .buffer = s.merged.buffer, .offset = s.merged.offset },
                .normalized = .{ .buffer = s.normalized.buffer, .offset = s.normalized.offset },
                .shape = n.shape,
                .barriers = .{ .buffer = s.seam_barriers.buffer, .offset = s.seam_barriers.offset },
            }, shape.rows, shape.width, eps);
        };
        const r = ihc_gpu.Ref;
        self.merge.tailPass(e, .{
            .branch = r{ .buffer = branch.buffer, .offset = branch.offset },
            .branch2 = if (branch2) |b2| r{ .buffer = b2.buffer, .offset = b2.offset } else null,
            .gain = .{ .buffer = gain },
            .residual = .{ .buffer = x.buffer, .offset = x.offset },
            .post = .{ .buffer = s.post.buffer, .offset = s.post.offset },
            .output = .{ .buffer = out.buffer, .offset = out.offset },
            .next = if (next) |n| r{ .buffer = n.project } else null,
            .partials = .{ .buffer = s.ihc_partials.buffer, .offset = s.ihc_partials.offset },
        }, shape.rows, shape.width, eps, if (next) |n| n.shape.gates else 8);
    }

    pub fn collapse(self: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Merge, gain: mtl.Buffer, s: *const Scratch) !ihc.Shape {
        var shape = w.shape;
        shape.rows = s.shape.rows;
        try self.merge.collapse(e, .{
            .hidden = .{ .buffer = x.buffer, .offset = x.offset },
            .projection = .{ .buffer = w.project },
            .bias = .{ .buffer = w.bias },
            .scale = .{ .buffer = w.scale },
            .output = .{ .buffer = s.merged.buffer, .offset = s.merged.offset },
            .post = .{ .buffer = s.post.buffer, .offset = s.post.offset },
            .partials = .{ .buffer = s.ihc_partials.buffer, .offset = s.ihc_partials.offset },
        }, shape);
        e.barrier();
        try self.norm(e, s.merged, gain, s.normalized, shape.rows, shape.width, shape.eps);
        e.barrier();
        return shape;
    }

    pub fn residual(self: *const Kernels, e: mtl.ComputeEncoder, x: Ref, branch: Ref, post: Ref, out: Ref, shape: ihc.Shape) !void {
        try self.merge.add(e, .{
            .residual = .{ .buffer = x.buffer, .offset = x.offset },
            .branch = .{ .buffer = branch.buffer, .offset = branch.offset },
            .post = .{ .buffer = post.buffer, .offset = post.offset },
            .output = .{ .buffer = out.buffer, .offset = out.offset },
        }, shape);
    }

    /// The caller supplies the retained list for this lane from its sliding or sparse index state.
    pub fn attend(self: *const Kernels, e: mtl.ComputeEncoder, w: *const Attention, s: *const Scratch, cache: CacheRows, x: Ref, out: Ref) !void {
        return self.attendSeam(e, w, s, cache, x, out, .{});
    }

    pub fn attendSeam(self: *const Kernels, e: mtl.ComputeEncoder, w: *const Attention, s: *const Scratch, cache: CacheRows, x: Ref, out: Ref, seam: Seam) !void {
        if (s.shape.heads != w.heads) return error.Hy4WrongAttentionHeadCount;
        if (w.inputs == .tensor and (self.tensors == null or s.qkv == null)) return error.ShortHy4Scratch;
        const shape = try self.collapseSeamFrom(e, x, w.merge, w.norm, s, seam);
        const rows = shape.rows;
        var q_a = s.query_a;
        var kv = s.kv;
        var gates = s.value_logits;
        const ix_pass: ?index.Pass = if (cache.index) |p| (if (w.index != null) p else null) else null;
        var ix_done = false;
        var rotary_ready = false;
        var kv_cached = false;
        var gates_ov: ?mla_gpu.GatesOverlap = null;
        // past 2,048 keys a sparse layer attends each row's recalled slots
        const lists_pre = if (ix_pass) |p| p.scratch.selects() else false;
        const lists_from_pre: ?u32 = if (lists_pre and cache.ranges != null and ix_pass.?.scratch.first < index.keys_a_row) index.keys_a_row - ix_pass.?.scratch.first else null;
        const can_flash_decode = self.projections.nax != null and rows <= 16 and w.heads % 16 == 0 and s.flash_parts != null and lists_from_pre == null;
        switch (w.inputs) {
            .portable => |m| {
                try self.project(e, m.q_a, s.normalized, q_a, rows);
                try self.project(e, m.kv_a, s.normalized, kv, rows);
                try self.project(e, m.gates, s.normalized, gates, rows);
                e.barrier();
                try self.norm(e, q_a, w.q_norm, s.query_norm, rows, w.query_rank, w.epsilon);
                e.barrier();
                try self.project(e, m.q_b, s.query_norm, s.query, rows);
                e.barrier();
            },
            .tensor => |m| {
                const kernels = &self.tensors.?;
                const qkv = s.qkv.?;
                try kernels.inputFor(m.flavor, rows).encode(e, tref(s.normalized), m.qkv.w, m.qkv.sb, tref(qkv), rows);
                e.barrier();
                if (rows == 1) {
                    q_a = qkv;
                    kv = .{ .buffer = qkv.buffer, .offset = @as(usize, w.query_rank) * @sizeOf(u16) };
                    gates = .{ .buffer = qkv.buffer, .offset = (@as(usize, w.query_rank) + shape_.absorbed_stride) * @sizeOf(u16) };
                } else {
                    kernels.split(e, tref(qkv), tref(q_a), tref(kv), tref(gates), rows, w.query_rank, w.heads * shape_.value_width);
                    e.barrier();
                }
                try self.norm(e, q_a, w.q_norm, s.query_norm, rows, w.query_rank, w.epsilon);
                e.barrier();
                try kernels.queryFor(m.flavor, rows).encode(e, tref(s.query_norm), m.q_b.w, m.q_b.sb, tref(s.query), rows);
                e.barrier();
            },
            .exl3 => |m| {
                const xk = if (self.exl3) |*p| p else return error.Hy4LinearsMissing;
                if (ix_pass) |p| if (p.scratch.rows != rows) return error.Hy4IndexRowsOutOfStep;
                const ix_selects = if (ix_pass) |p| p.scratch.selects() else false;
                const wave1_items = [_]exl3_metal.WaveItem{
                    .{ .lin = m.q_a.exl3, .x = s.normalized, .y = q_a },
                    .{ .lin = m.kv_a.exl3, .x = s.normalized, .y = kv },
                    .{ .lin = m.gates.exl3, .x = s.normalized, .y = gates },
                };
                const defer_gates = can_flash_decode and w.heads <= 32 and xk.nax_map.get(exl3_metal.trellisKey(m.gates.exl3.m)) != null;
                if (xk.planNaxWaveSplits(3, if (defer_gates) wave1_items[0..2] else &wave1_items, rows, defer_gates)) |plan1| {
                    if (defer_gates) {
                        const gm = m.gates.exl3.m;
                        const g_rot_b = ((@as(usize, rows) * gm.k * 2) + 255) & ~@as(usize, 255);
                        const g_sum_b = ((@as(usize, rows) * gm.n * 4) + 255) & ~@as(usize, 255);
                        const g_tot = g_rot_b + g_sum_b;
                        if (g_tot + 8 * 1024 * 1024 <= xk.scratch.length()) {
                            const g_base = xk.scratch.length() - g_tot;
                            gates_ov = .{
                                .xk = xk,
                                .lin = m.gates.exl3,
                                .entry = xk.nax_map.get(exl3_metal.trellisKey(gm)).?,
                                .rot_v = .{ .buffer = xk.scratch, .offset = g_base },
                                .sum_v = .{ .buffer = xk.scratch, .offset = g_base + g_rot_b },
                                .y = gates,
                            };
                        }
                    }
                    // Decode NAX Waves A1-A5: q_a + kv_a (+ gates rot_in deferred to flashDecode on sparse) overlapped with indexer.
                    if (ix_pass) |p| {
                        try index.encodePreWave1(p, self, self.projections, e, &w.index.?, s.normalized, cache.positions, s.rotary, w.rope);
                    } else {
                        self.projections.rotaryTable(e, cache.positions, s.rotary, rows, w.rope);
                    }
                    rotary_ready = true;
                    try xk.encodeWaveRotInNoBarrier(e, 3, &plan1, rows);
                    if (gates_ov) |g| {
                        const gr: x3.Rows = .{ .count = rows, .x_stride = g.lin.m.k, .y_stride = g.lin.m.n, .output = .bf16 };
                        try @import("../../core/exl3_fast.zig").encode.encodeDenseRotateInNoBarrier(
                            &xk.fast,
                            e,
                            g.lin.m,
                            .{ .buffer = s.normalized.buffer, .offset = s.normalized.offset },
                            g.rot_v,
                            gr,
                        );
                    } else if (defer_gates) {
                        try xk.encodeLinear(e, m.gates.exl3, s.normalized, gates, rows);
                    }
                    e.barrier();
                    if (ix_pass) |p| index.encodeKeysNoBarrier(p, e, &w.index.?, cache.write_slots, w.epsilon);
                    xk.encodeWaveMatmulNoBarrier(e, 3, &plan1, rows);
                    e.barrier();
                    // Plan Wave A4 (q_b + optional ix.query) ahead so Wave A3 fuses q_a rot_out + q_norm + q_b rot_in directly!
                    var q_buf: [2]exl3_metal.WaveItem = undefined;
                    q_buf[0] = .{ .lin = m.q_b.exl3, .x = s.query_norm, .y = s.query };
                    var q_len: usize = 1;
                    if (ix_selects and w.index.?.query == .exl3) {
                        q_buf[1] = .{ .lin = w.index.?.query.exl3, .x = s.query_norm, .y = ix_pass.?.scratch.query };
                        q_len = 2;
                    }
                    const fused_qplan: ?exl3_metal.WavePlan(2) = if (w.query_rank <= 4096 and w.query_rank % 128 == 0 and m.q_a.exl3.m.n == m.q_a.exl3.n_logical and m.q_a.exl3.m.n == w.query_rank)
                        if (xk.planNaxWaveOffset(2, q_buf[0..q_len], rows, false, plan1.used_bytes)) |qp|
                            (if (gates_ov == null or qp.used_bytes <= gates_ov.?.rot_v.offset) qp else null)
                        else
                            null
                    else
                        null;

                    // Wave A3: fused q_a rot_out+q_norm+q_b rot_in + fused kv_a rot_out+cacheKeys (+ gates rot_out on sliding) + ix groups!
                    if (ix_pass) |p| index.encodeGroupsNoBarrier(p, e, &w.index.?, w.epsilon);
                    if (fused_qplan) |qplan| {
                        const sec_m: ?x3.Matrix = if (qplan.len == 2) qplan.items[1].lin.m else null;
                        const sec_rot: x3.View = .{ .buffer = xk.scratch, .offset = if (qplan.len == 2) qplan.rot_off[1] else qplan.rot_off[0] };
                        const need_norm = ix_selects and qplan.len == 1;
                        xk.encodeQaNormRotInNoBarrier(
                            e,
                            plan1.items[0].lin,
                            .{ .buffer = xk.scratch, .offset = plan1.sum_off[0] },
                            plan1.splits[0],
                            w.q_norm,
                            w.epsilon,
                            s.query_norm,
                            qplan.items[0].lin.m,
                            .{ .buffer = xk.scratch, .offset = qplan.rot_off[0] },
                            sec_m,
                            sec_rot,
                            rows,
                            need_norm,
                        );
                        if (m.kv_a.exl3.n_logical == 576 and m.kv_a.exl3.m.n <= 1024 and m.kv_a.exl3.m.n % 128 == 0) {
                            xk.encodeKvaCacheKeysNoBarrier(
                                e,
                                plan1.items[1].lin,
                                .{ .buffer = xk.scratch, .offset = plan1.sum_off[1] },
                                plan1.splits[1],
                                w.kv_norm,
                                s.rotary,
                                cache.write_slots,
                                cache.cache,
                                cache.capacity,
                                w.epsilon,
                                rows,
                            );
                            kv_cached = true;
                        } else {
                            try xk.encodeLinearRotOutSplitsNoBarrier(e, plan1.items[1].lin, .{ .buffer = xk.scratch, .offset = plan1.sum_off[1] }, plan1.items[1].y, rows, plan1.splits[1]);
                        }
                        if (plan1.len > 2) {
                            try xk.encodeLinearRotOutSplitsNoBarrier(e, plan1.items[2].lin, .{ .buffer = xk.scratch, .offset = plan1.sum_off[2] }, plan1.items[2].y, rows, plan1.splits[2]);
                        }
                        e.barrier();

                        // Wave A4: q_b (+ ix.query) NAX matmul overlapped with group RoPE (old Wave A4 deleted!)
                        if (ix_pass) |p| try index.encodeGroupRotateNoBarrier(p, self.projections, e);
                        xk.encodeWaveMatmulNoBarrier(e, 2, &qplan, rows);
                        e.barrier();
                        try xk.encodeWaveRotOutNoBarrier(e, 2, &qplan, rows);
                        e.barrier();
                        if (need_norm) {
                            try self.linear(e, w.index.?.query, s.query_norm, ix_pass.?.scratch.query, rows);
                            e.barrier();
                        }
                        if (ix_pass) |p| {
                            if (ix_selects) try index.encodeSelectTail(p, self.projections, e, s.rotary);
                            ix_done = true;
                        }
                    } else {
                        try xk.encodeWaveRotOutNoBarrier(e, 3, &plan1, rows);
                        e.barrier();
                        if (ix_pass) |p| try index.encodeGroupRotateNoBarrier(p, self.projections, e);
                        try self.norm(e, q_a, w.q_norm, s.query_norm, rows, w.query_rank, w.epsilon);
                        e.barrier();
                        try xk.encodeWave(e, q_buf[0..q_len], rows);
                        if (ix_selects and q_len == 1) {
                            try self.linear(e, w.index.?.query, s.query_norm, ix_pass.?.scratch.query, rows);
                            e.barrier();
                        }
                        if (ix_pass) |p| {
                            if (ix_selects) try index.encodeSelectTail(p, self.projections, e, s.rotary);
                            ix_done = true;
                        }
                    }
                } else {
                    // Prefill or fallback: concurrent deq/bf_gemm waves overlapped with indexer and rotary table.
                    if (ix_pass) |p| {
                        try index.encodePreWave1(p, self, self.projections, e, &w.index.?, s.normalized, cache.positions, s.rotary, w.rope);
                    } else {
                        self.projections.rotaryTable(e, cache.positions, s.rotary, rows, w.rope);
                    }
                    rotary_ready = true;
                    try xk.encodeWave(e, &wave1_items, rows);
                    if (ix_pass) |p| index.encodeKeysNoBarrier(p, e, &w.index.?, cache.write_slots, w.epsilon);
                    try self.norm(e, q_a, w.q_norm, s.query_norm, rows, w.query_rank, w.epsilon);
                    e.barrier();
                    if (ix_pass) |p| index.encodeGroupsNoBarrier(p, e, &w.index.?, w.epsilon);
                    if (ix_selects and w.index.?.query == .exl3) {
                        try xk.encodeWave(e, &.{
                            .{ .lin = m.q_b.exl3, .x = s.query_norm, .y = s.query },
                            .{ .lin = w.index.?.query.exl3, .x = s.query_norm, .y = ix_pass.?.scratch.query },
                        }, rows);
                    } else {
                        try xk.encodeLinear(e, m.q_b.exl3, s.query_norm, s.query, rows);
                        if (ix_selects) {
                            try self.linear(e, w.index.?.query, s.query_norm, ix_pass.?.scratch.query, rows);
                            e.barrier();
                        }
                    }
                    if (ix_pass) |p| {
                        try index.encodeGroupRotateNoBarrier(p, self.projections, e);
                        e.barrier();
                        if (ix_selects) try index.encodeSelectTail(p, self.projections, e, s.rotary);
                        ix_done = true;
                    }
                }
            },
        }
        if (ix_pass != null and !ix_done) {
            const p = ix_pass.?;
            if (p.scratch.rows != rows) return error.Hy4IndexRowsOutOfStep;
            try index.run(p, self, self.projections, e, &w.index.?, s.normalized, s.query_norm, cache.write_slots, cache.positions, s.rotary, w.rope, w.epsilon);
            e.barrier();
        }
        // past 2,048 keys a sparse layer attends each row's recalled slots
        const lists = if (ix_pass) |p| p.scratch.selects() else false;
        // rows of a pass across 2,048 keys that sit before it attend as they would in any other pass
        const lists_from: ?u32 = if (lists and cache.ranges != null and ix_pass.?.scratch.first < index.keys_a_row) index.keys_a_row - ix_pass.?.scratch.first else null;
        try mla_gpu.forward(self.projections, self.attention, e, .{
            .query = s.query,
            .key_weights = .{ .buffer = w.wk },
            .value_weights = .{ .buffer = w.wv },
            .value_logits = gates,
            .positions = cache.positions,
            .rotary_table = s.rotary,
            .values = s.values,
            .skip_rotary_table = rotary_ready or ix_done,
            .kv_b_q8 = w.kv_b_q8,
            .overlap_gates = gates_ov,
            .kv = if (kv_cached) null else .{ .projection = kv, .gain = .{ .buffer = w.kv_norm }, .write_slots = cache.write_slots, .capacity = cache.capacity, .epsilon = w.epsilon },
            .attention = .{
                .query = s.absorbed,
                .cache = cache.cache,
                .slots = if (lists) ix_pass.?.cache.tokens else cache.retained,
                .counts = if (lists) ix_pass.?.cache.counts else cache.counts,
                .sinks = .{ .buffer = w.sinks },
                .scratch = s.attention,
                .output = s.latent,
                // two steps pay off from two chunks of keys; below that the one-step kernel is quicker
                .key_scores = if (twoStep(s.shape.key_stride)) s.key_scores else null,
                .ranges = if (lists and lists_from == null) null else cache.ranges,
                .lists_from = lists_from,
                .flash_parts = s.flash_parts,
                .live_keys = if (lists) index.keys_a_row else cache.live_keys,
            },
        }, s.shape, w.rope);
        e.barrier();
        try self.linear(e, w.o, s.values, s.branch, rows);
        if (w.o != .exl3) e.barrier();
        try self.tailTo(e, s.branch, null, w.o_norm, w.epsilon, x, out, s, shape, seam);
    }

    pub fn feed(self: *const Kernels, e: mtl.ComputeEncoder, w: *const Feed, s: *const Scratch, x: Ref, out: Ref) !void {
        return self.feedSeam(e, w, s, x, out, .{});
    }

    pub fn feedSeam(self: *const Kernels, e: mtl.ComputeEncoder, w: *const Feed, s: *const Scratch, x: Ref, out: Ref, seam: Seam) !void {
        const inner: u32 = w.gate.outputs();
        if (inner > s.inner_capacity) return error.ShortHy4Scratch;
        const shape = try self.collapseSeamFrom(e, x, w.merge, w.norm, s, seam);
        if (w.gate == .exl3 and w.up == .exl3 and w.down == .exl3) {
            const xk = if (self.exl3) |*p| p else return error.Hy4LinearsMissing;
            try xk.encodeMlpFused(e, w.gate.exl3, w.up.exl3, w.down.exl3, s.normalized, s.branch, shape.rows, &self.dense, s.gate, s.up, s.inner);
            try self.tailTo(e, s.branch, null, w.output_norm, shape.eps, x, out, s, shape, seam);
            return;
        }
        try self.linearsFrom(e, s.normalized, &.{ .{ .w = w.gate, .y = s.gate }, .{ .w = w.up, .y = s.up } }, shape.rows);
        e.barrier();
        try self.dense.swiglu(e, dref(s.gate), dref(s.up), dref(s.inner), .{
            .rows = shape.rows,
            .width = inner,
            .gate_stride = inner,
            .up_stride = inner,
            .y_stride = inner,
        });
        e.barrier();
        try self.linear(e, w.down, s.inner, s.branch, shape.rows);
        e.barrier();
        try self.tailTo(e, s.branch, null, w.output_norm, shape.eps, x, out, s, shape, seam);
    }
};
