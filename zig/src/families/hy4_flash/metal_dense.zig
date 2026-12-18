//! The native Metal attention and dense feed-forward layer passes for Hy4-flash.
const std = @import("std");
const mtl = @import("metal");
const affine = @import("../../core/row_projection.zig");
const dense = @import("draft_ops");
const cfg = @import("config.zig");
const ihc = @import("ihc.zig");
const ihc_gpu = @import("ihc_metal.zig");
const mla_gpu = @import("mla_metal.zig");
const gpu_qkv = @import("metal_tensor_qkv.zig");
const lane = @import("../../core/lane_projection.zig");
const index = @import("metal_index.zig");
const exl3_metal = @import("exl3_metal.zig");

pub const Ref = mla_gpu.Ref;

const dw = @import("metal_dense_weights.zig");
const da = @import("metal_dense_attend.zig");
pub const Buffers = dw.Buffers;
pub const Linear = dw.Linear;
pub const Linears = dw.Linears;
pub const Merge = dw.Merge;
pub const Attention = dw.Attention;
pub const Feed = dw.Feed;
pub const withAllocation = dw.withAllocation;

pub const Scratch = @import("metal_scratch.zig").Scratch;

pub const Rows = @import("metal_linears.zig").Rows;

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

    pub fn tref(x: Ref) lane.Ref {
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
        return da.attendSeam(self, e, w, s, cache, x, out, seam);
    }

    pub fn feed(self: *const Kernels, e: mtl.ComputeEncoder, w: *const Feed, s: *const Scratch, x: Ref, out: Ref) !void {
        return self.feedSeam(e, w, s, x, out, .{});
    }

    pub fn feedSeam(self: *const Kernels, e: mtl.ComputeEncoder, w: *const Feed, s: *const Scratch, x: Ref, out: Ref, seam: Seam) !void {
        return da.feedSeam(self, e, w, s, x, out, seam);
    }
};
