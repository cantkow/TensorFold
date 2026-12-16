//! Metal Engram weights and apply pass. The large lookup table stays in the checkpoint mapping.
const std = @import("std");
const core = @import("core");
const mtl = @import("metal");
const affine = @import("../../core/row_projection.zig");
const sources = @import("kernel_sources");
const common = @import("metal_dense.zig");
const engram = @import("engram.zig");
const row_table = @import("engram_rows.zig");
const weights = @import("model_weights.zig");
const ihc = @import("ihc.zig");
const loader = @import("loader.zig");
const exl3_metal = @import("exl3_metal.zig");

const Ref = common.Ref;
const width = 96;

/// Where the n-gram tables live (TF_HY4_ENGRAM)
pub const Placement = enum { nvme, ram, gpu };

pub fn placement() !Placement {
    return @fromBackingInt(@intCast(try @import("sys").environment.read(u32, "TF_HY4_ENGRAM", 0)));
}

pub const ProjStacked = struct { w: mtl.Buffer, k: u32 };

pub const Layer = struct {
    own: common.Buffers,
    table: row_table.Table,
    /// The tables in memory of ours (ram or gpu placement).
    resident: ?struct { words: mtl.Buffer, scales: mtl.Buffer, biases: mtl.Buffer, gpu: bool } = null,
    resident_exl3: ?struct { trellis: mtl.Buffer, head_bias: mtl.Buffer, gpu: bool } = null,
    lookup_gamma: mtl.Buffer,
    key: [ihc.streams]common.Linear,
    key_bias: mtl.Buffer,
    key_gain: mtl.Buffer,
    query_gain: mtl.Buffer,
    delta_gain: mtl.Buffer,
    value: common.Linear,
    value_bias: mtl.Buffer,
    value_gain: mtl.Buffer,
    /// Stacked exact BF16 [value, key0..3] ([5*hidden, k] BF16) for single-dispatch Metal 4 NAX decode and direct prefill GEMM.
    proj_stacked: ?ProjStacked = null,
    fp8: bool,
    hidden: u32,

    pub fn upload(a: std.mem.Allocator, d: mtl.Device, w: *const weights.Engram, hidden: u32, fp8: bool) !Layer {
        return uploadForModel(a, d, w, hidden, fp8, false);
    }

    pub fn uploadForModel(a: std.mem.Allocator, d: mtl.Device, w: *const weights.Engram, hidden: u32, fp8: bool, use_tensors: bool) !Layer {
        if (w.table.width != width or hidden == 0) return error.BadHy4EngramShape;
        var b: common.Buffers = .{ .a = a, .d = d };
        errdefer b.clear();
        var out: Layer = .{
            .own = undefined,
            .table = w.table,
            .lookup_gamma = try concatenate(&b, &w.lookup_norm),
            .key = undefined,
            .key_bias = undefined,
            .key_gain = undefined,
            .query_gain = undefined,
            .delta_gain = undefined,
            .value = try b.linear(w.value, use_tensors),
            .value_bias = try b.upload(w.value_bias.bytes),
            .value_gain = try b.upload(w.pre_gamma.bytes),
            .fp8 = fp8,
            .hidden = hidden,
        };
        switch (try placement()) {
            .nvme => {},
            .ram, .gpu => |where| {
                if (out.table.backing == .affine) {
                    const t = &out.table.backing.affine;
                    const words = try b.upload(t.words.bytes);
                    const scales = try b.upload(t.scales.bytes);
                    const biases = try b.upload(t.biases.bytes);
                    // the host's gather reads the copies from here on
                    t.words.bytes = words.slice(u8, t.words.bytes.len);
                    t.scales.bytes = scales.slice(u8, t.scales.bytes.len);
                    t.biases.bytes = biases.slice(u8, t.biases.bytes.len);
                    out.resident = .{ .words = words, .scales = scales, .biases = biases, .gpu = where == .gpu };
                }
            },
        }
        for (&out.key, w.key) |*dst, src| dst.* = try b.linear(src.key, use_tensors);
        inline for (.{ "key_bias", "key_gain", "query_gain", "delta_gain" }, .{ "bias", "key_norm", "query_norm", "residual_scale" }) |dst, field| {
            var tensors: [ihc.streams]core.checkpoint_host.Tensor = undefined;
            for (&tensors, w.key) |*tensor, src| tensor.* = @field(src, field);
            @field(out, dst) = try concatenate(&b, &tensors);
        }
        out.own = b;
        return out;
    }

    pub fn uploadExl3(a: std.mem.Allocator, d: mtl.Device, host: *loader.Loaded, layer: u32) !Layer {
        const t = host.config.value.text_config;
        const h = t.hidden_size;
        const ck = &host.checkpoint;
        const table = try row_table.Table.open(host, layer + 1);
        if (table.width != width or h == 0) return error.BadHy4EngramShape;
        const input: u32 = @intCast(table.elementsPerToken());

        var b: common.Buffers = .{ .a = a, .d = d };
        errdefer b.clear();
        var pb: [96]u8 = undefined;
        const p = try std.fmt.bufPrint(&pb, "model.layers.{d}.engram_layer.", .{layer});
        var nb: [160]u8 = undefined;

        const key_t = try ck.get(try std.fmt.bufPrint(&nb, "{s}key_proj.weight", .{p}));
        if (key_t.rank != 2 or key_t.shape[0] != ihc.streams * h or key_t.shape[1] != input)
            return error.BadHy4EngramShape;
        const val_t = try ck.get(try std.fmt.bufPrint(&nb, "{s}value_proj.weight", .{p}));
        if (val_t.rank != 2 or val_t.shape[0] != h or val_t.shape[1] != input)
            return error.BadHy4EngramShape;
        const key_bf16 = try exl3_metal.asBf16(a, key_t);
        defer a.free(key_bf16);
        const val_bf16 = try exl3_metal.asBf16(a, val_t);
        defer a.free(val_bf16);

        // On Metal 4, stack exact BF16 [value, key0..3] ([5*h, input]) into one buffer for 1-dispatch NAX decode and direct bf_gemm prefill.
        const use_stacked = d.hasMetal4();
        var keys: [ihc.streams]common.Linear = undefined;
        var val_lin: common.Linear = undefined;
        var proj_stacked: ?ProjStacked = null;
        if (use_stacked) {
            const n_total: usize = @as(usize, 1 + ihc.streams) * h;
            const stacked_w = try b.alloc(n_total * input * @sizeOf(u16));
            const dst_bytes = stacked_w.slice(u8, n_total * input * @sizeOf(u16));
            @memcpy(dst_bytes[0..val_bf16.len], val_bf16);
            @memcpy(dst_bytes[val_bf16.len..][0..key_bf16.len], key_bf16);
            for (&keys) |*dst| dst.* = .{ .bf16 = .{ .w = stacked_w, .n = h, .k = input } };
            val_lin = .{ .bf16 = .{ .w = stacked_w, .n = h, .k = input } };
            proj_stacked = .{ .w = stacked_w, .k = input };
        } else {
            const slice_bytes = @as(usize, h) * input * @sizeOf(u16);
            for (&keys, 0..) |*dst, i| {
                const kw = try b.upload(key_bf16[i * slice_bytes ..][0..slice_bytes]);
                dst.* = .{ .bf16 = .{ .w = kw, .n = h, .k = input } };
            }
            val_lin = .{ .bf16 = .{ .w = try b.upload(val_bf16), .n = h, .k = input } };
        }

        // ExLlamaV3 exl3_ngram_trellis encodes the FP8-rounded rows, so disable duplicate FP8 simulation in lookup.
        var out: Layer = .{
            .own = undefined,
            .table = table,
            .lookup_gamma = try exl3_metal.uploadBf16Tensor(&b, ck, try std.fmt.bufPrint(&nb, "{s}head_norm.weight", .{p}), &.{ engram.columns, width }),
            .key = keys,
            .key_bias = try exl3_metal.uploadBf16Tensor(&b, ck, try std.fmt.bufPrint(&nb, "{s}key_proj.bias", .{p}), &.{ihc.streams * h}),
            .key_gain = try exl3_metal.uploadBf16Tensor(&b, ck, try std.fmt.bufPrint(&nb, "{s}norm_key.weight", .{p}), &.{ ihc.streams, h }),
            .query_gain = try exl3_metal.uploadBf16Tensor(&b, ck, try std.fmt.bufPrint(&nb, "{s}norm_query.weight", .{p}), &.{ ihc.streams, h }),
            .delta_gain = try exl3_metal.uploadBf16Tensor(&b, ck, try std.fmt.bufPrint(&nb, "{s}branch_scales", .{p}), &.{ ihc.streams, h }),
            .value = val_lin,
            .value_bias = try exl3_metal.uploadBf16Tensor(&b, ck, try std.fmt.bufPrint(&nb, "{s}value_proj.bias", .{p}), &.{h}),
            .value_gain = try exl3_metal.uploadBf16Tensor(&b, ck, try std.fmt.bufPrint(&nb, "{s}unified_pre_gamma", .{p}), &.{h}),
            .proj_stacked = proj_stacked,
            .fp8 = false,
            .hidden = h,
        };
        switch (try placement()) {
            .nvme => {},
            .ram, .gpu => |where| {
                if (out.table.backing == .exl3) {
                    const ex = &out.table.backing.exl3;
                    const trellis_buf = try b.upload(ex.trellis_bytes);
                    const bias_buf = try b.upload(&ex.head_bias);
                    ex.trellis_bytes = trellis_buf.slice(u8, ex.trellis_bytes.len);
                    out.resident_exl3 = .{ .trellis = trellis_buf, .head_bias = bias_buf, .gpu = where == .gpu };
                }
            },
        }
        out.own = b;
        return out;
    }

    pub fn deinit(self: *Layer) void {
        self.own.clear();
        self.* = undefined;
    }
};

fn concatenate(b: *common.Buffers, weights_: []const core.checkpoint_host.Tensor) !mtl.Buffer {
    const size = weights_[0].bytes.len;
    const result = try b.alloc(size * weights_.len);
    const bytes = result.slice(u8, size * weights_.len);
    for (weights_, 0..) |tensor, i| @memcpy(bytes[i * size ..][0..size], tensor.bytes);
    return result;
}

pub const Scratch = struct {
    own: common.Buffers,
    capacity: u32,
    raw: Ref,
    normalized: Ref,
    keys: Ref,
    value: Ref,
    media_mask: Ref,
    /// Table rows a token and column, for the GPU gather.
    table_rows: Ref,

    pub fn init(a: std.mem.Allocator, d: mtl.Device, capacity: u32, hidden: u32) !Scratch {
        if (capacity == 0 or hidden == 0) return error.BadHy4EngramShape;
        var b: common.Buffers = .{ .a = a, .d = d };
        errdefer b.clear();
        var out: Scratch = .{
            .own = undefined,
            .capacity = capacity,
            .raw = try b.rows(capacity, engram.columns * width),
            .normalized = try b.rows(capacity, engram.columns * width),
            .keys = try b.rows(capacity, ihc.streams * hidden),
            .value = try b.rows(capacity, hidden),
            .media_mask = .{ .buffer = try b.alloc(@as(usize, capacity) * @sizeOf(u32)) },
            .table_rows = .{ .buffer = try b.alloc(@as(usize, capacity) * engram.columns * @sizeOf(u32)) },
        };
        out.own = b;
        return out;
    }

    pub fn deinit(self: *Scratch) void {
        self.own.clear();
        self.* = undefined;
    }

    /// Windows come from committed or speculative lane token history. A media row leaves its hidden streams untouched.
    pub fn stage(self: *const Scratch, a: std.mem.Allocator, layer: *const Layer, windows: []const [engram.order]u32, media: []const u32) !void {
        if (windows.len == 0 or windows.len > self.capacity or windows.len != media.len) return error.BadHy4EngramRows;
        const cells = windows.len * engram.columns * width;
        if (layer.resident) |r| if (r.gpu) {
            const out = self.table_rows.buffer.slice(u32, windows.len * engram.columns);
            for (windows, 0..) |window, t| out[t * engram.columns ..][0..engram.columns].* = layer.table.windowRows(window);
            @memcpy(self.media_mask.buffer.slice(u32, media.len), media);
            return;
        };
        if (layer.resident_exl3) |r| if (r.gpu) {
            const out = self.table_rows.buffer.slice(u32, windows.len * engram.columns);
            for (windows, 0..) |window, t| out[t * engram.columns ..][0..engram.columns].* = layer.table.windowRows(window);
            @memcpy(self.media_mask.buffer.slice(u32, media.len), media);
            return;
        };
        try layer.table.gather(a, windows, self.raw.buffer.slice(u16, cells));
        @memcpy(self.media_mask.buffer.slice(u32, media.len), media);
    }
};

const Exl3LookupArgs = extern struct {
    words_per_row: u32,
    k_bits: u32,
    table_rows_cap: u32,
    pad0: u32 = 0,
};

const EngramNaxArgs = extern struct {
    rows: u32,
    hidden: u32,
    k: u32,
    n_total: u32,
};

pub const Kernels = struct {
    lookup: mtl.Pipeline,
    lookup_exl3: mtl.Pipeline,
    apply: mtl.Pipeline,
    gather: mtl.Pipeline,

    pub fn load(d: mtl.Device) !Kernels {
        const library = try mtl.Library.fromSource(d, sources.hy4_flash_engram, mtl.CompileOptions.mlx());
        defer library.deinit();
        var lookup = try mtl.Pipeline.init(d, library, "tf_hy4_engram_lookup", false);
        errdefer lookup.deinit();
        var lookup_exl3 = try mtl.Pipeline.init(d, library, "tf_hy4_engram_lookup_exl3", false);
        errdefer lookup_exl3.deinit();
        var apply = try mtl.Pipeline.init(d, library, "tf_hy4_engram_apply", false);
        errdefer apply.deinit();
        return .{
            .lookup = lookup,
            .lookup_exl3 = lookup_exl3,
            .apply = apply,
            .gather = try mtl.Pipeline.init(d, library, "tf_hy4_engram_gather", false),
        };
    }

    pub fn deinit(self: *Kernels) void {
        self.lookup.deinit();
        self.lookup_exl3.deinit();
        self.apply.deinit();
        self.gather.deinit();
    }

    fn encodeProjections(self: Kernels, ops: *const common.Kernels, e: mtl.ComputeEncoder, w: *const Layer, s: *const Scratch, rows: u32) !void {
        _ = self;
        if (w.proj_stacked) |ps| {
            const n_total: u32 = (1 + ihc.streams) * w.hidden;
            if (rows > 8 and w.hidden % 128 == 0 and ps.k % 64 == 0) {
                if (ops.exl3) |*xk| {
                    if (xk.nax) |*np| {
                        const x3 = @import("../../core/exl3_projection.zig");
                        const dummy_m: x3.Matrix = .{
                            .trellis = .{ .buffer = ps.w },
                            .suh = .{ .buffer = ps.w },
                            .svh = .{ .buffer = ps.w },
                            .k = ps.k,
                            .n = w.hidden,
                            .width = .{ .halves = 8 },
                            .codebook = .mul1,
                        };
                        const row_mat_bytes: usize = @as(usize, w.hidden) * ps.k * 2;
                        np.encodeBfGemmNoBarrier(e, dummy_m, .{ .buffer = s.normalized.buffer, .offset = s.normalized.offset }, .{ .buffer = ps.w, .offset = 0 }, .{ .buffer = s.value.buffer, .offset = s.value.offset }, rows, false);
                        for (0..ihc.streams) |i| {
                            np.encodeBfGemmNoBarrier(
                                e,
                                dummy_m,
                                .{ .buffer = s.normalized.buffer, .offset = s.normalized.offset },
                                .{ .buffer = ps.w, .offset = (1 + i) * row_mat_bytes },
                                .{ .buffer = s.keys.buffer, .offset = s.keys.offset + @as(usize, i) * @as(usize, rows) * w.hidden * @sizeOf(u16) },
                                rows,
                                false,
                            );
                        }
                        return;
                    }
                }
            }
            if (ops.projections.nax) |nax| {
                if (n_total % 64 == 0 and ps.k % 16 == 0) {
                    const args: EngramNaxArgs = .{ .rows = rows, .hidden = w.hidden, .k = ps.k, .n_total = n_total };
                    e.setPipeline(nax.engram_bf16);
                    e.setBuffer(s.normalized.buffer, s.normalized.offset, 0);
                    e.setBuffer(ps.w, 0, 1);
                    e.setBuffer(s.value.buffer, s.value.offset, 2);
                    e.setBuffer(s.keys.buffer, s.keys.offset, 3);
                    e.setValue(args, 4);
                    e.dispatchGroups(mtl.Size.of(n_total / 64, (rows + 15) / 16, 1), mtl.Size.of(64, 1, 1));
                    return;
                }
            }
        }
        var outs: [1 + ihc.streams]common.Kernels.Out = undefined;
        outs[0] = .{ .w = w.value, .y = s.value };
        for (w.key, 0..) |projection, i| {
            outs[1 + i] = .{ .w = projection, .y = .{ .buffer = s.keys.buffer, .offset = s.keys.offset + @as(usize, i) * @as(usize, rows) * w.hidden * @sizeOf(u16) } };
        }
        try ops.linearsFrom(e, s.normalized, &outs, rows);
    }

    pub fn forward(self: Kernels, ops: *const common.Kernels, e: mtl.ComputeEncoder, w: *const Layer, s: *const Scratch, x: Ref, output: Ref, rows: u32) !void {
        if (rows == 0 or rows > s.capacity) return error.BadHy4EngramRows;
        if (w.resident_exl3) |r| if (r.gpu) {
            const ex = w.table.backing.exl3;
            const args: Exl3LookupArgs = .{
                .words_per_row = @intCast(ex.row_bytes / 2),
                .k_bits = ex.k_bits,
                .table_rows_cap = @intCast(ex.rows),
            };
            e.setPipeline(self.lookup_exl3);
            e.setBuffer(r.trellis, 0, 0);
            e.setBuffer(r.head_bias, 0, 1);
            e.setBuffer(s.table_rows.buffer, 0, 2);
            e.setBuffer(w.lookup_gamma, 0, 3);
            e.setBuffer(s.normalized.buffer, 0, 4);
            e.setValue(args, 5);
            e.dispatchGroups(mtl.Size.of(engram.columns, rows, 1), mtl.Size.of(32, 1, 1));
            e.barrier();
            try self.encodeProjections(ops, e, w, s, rows);
            e.barrier();
            e.setPipeline(self.apply);
            const buffers = [_]Ref{
                x,                           s.keys,  .{ .buffer = w.key_bias },   .{ .buffer = w.key_gain },   .{ .buffer = w.query_gain },
                .{ .buffer = w.delta_gain }, s.value, .{ .buffer = w.value_bias }, .{ .buffer = w.value_gain }, s.media_mask,
                output,
            };
            for (buffers, 0..) |b, i| e.setBuffer(b.buffer, b.offset, i);
            e.setValue([2]u32{ rows, w.hidden }, buffers.len);
            e.dispatchGroups(mtl.Size.of(ihc.streams, rows, 1), mtl.Size.of(128, 1, 1));
            return;
        };
        if (w.resident) |r| if (r.gpu) {
            const cells: u32 = rows * engram.columns * width;
            e.setPipeline(self.gather);
            e.setBuffer(r.words, 0, 0);
            e.setBuffer(r.scales, 0, 1);
            e.setBuffer(r.biases, 0, 2);
            e.setBuffer(s.table_rows.buffer, 0, 3);
            e.setBuffer(s.raw.buffer, 0, 4);
            e.setValue([2]u32{ w.table.backing.affine.bits, cells }, 5);
            e.dispatchThreads(mtl.Size.of(cells, 1, 1), mtl.Size.of(256, 1, 1));
            e.barrier();
        };
        e.setPipeline(self.lookup);
        e.setBuffer(s.raw.buffer, 0, 0);
        e.setBuffer(w.lookup_gamma, 0, 1);
        e.setBuffer(s.normalized.buffer, 0, 2);
        e.setValue(@as(u32, @intFromBool(w.fp8)), 3);
        e.dispatchGroups(mtl.Size.of(engram.columns, rows, 1), mtl.Size.of(32, 1, 1));
        e.barrier();
        try self.encodeProjections(ops, e, w, s, rows);
        e.barrier();
        e.setPipeline(self.apply);
        const buffers = [_]Ref{
            x,                           s.keys,  .{ .buffer = w.key_bias },   .{ .buffer = w.key_gain },   .{ .buffer = w.query_gain },
            .{ .buffer = w.delta_gain }, s.value, .{ .buffer = w.value_bias }, .{ .buffer = w.value_gain }, s.media_mask,
            output,
        };
        for (buffers, 0..) |b, i| e.setBuffer(b.buffer, b.offset, i);
        e.setValue([2]u32{ rows, w.hidden }, buffers.len);
        e.dispatchGroups(mtl.Size.of(ihc.streams, rows, 1), mtl.Size.of(128, 1, 1));
    }
};
