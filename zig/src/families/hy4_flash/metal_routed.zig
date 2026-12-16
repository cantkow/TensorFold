//! A Metal routed Hy4-flash feed-forward block, including the shared branch and residual merge.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const affine = @import("../../core/row_projection.zig");
const route = @import("../../core/moe_route.zig");
const experts = @import("affine_experts_metal.zig");
const dense = @import("metal_dense.zig");
const weights = @import("model_weights.zig");
const config = @import("config.zig");
const gpu_experts = @import("metal_tensor_experts.zig");
const lane = @import("../../core/lane_projection.zig");
const loader = @import("loader.zig");
const ihc = @import("ihc.zig");
const exl3_metal = @import("exl3_metal.zig");
const x3 = @import("../../core/exl3_projection.zig");
const x3_fast = @import("../../core/exl3_fast.zig");
const x3_nax = @import("../../core/exl3_nax.zig");
const x3_nax_moe = @import("../../core/exl3_nax_moe.zig");

const Ref = dense.Ref;
const RouteRef = @import("draft_ops").Ref;
const RouteOutputs = route.Outputs(RouteRef);
const window = @import("route_window.zig");
pub const max_rows = window.max_rows;
pub const prompt_rows = window.prompt_rows;
comptime {
    if (@import("metal_tensor_qkv.zig").prompt_rows != prompt_rows) @compileError("the tensor QKV's prompt chunk is the routed one");
}

const ExpertWeights = union(enum) {
    portable: struct { up: experts.Weights, down: experts.Weights },
    tensor: gpu_experts.Weights,
    exl3: exl3_metal.RoutedExperts,
};

pub const Layer = struct {
    own: dense.Buffers,
    merge: dense.Merge,
    input_norm: mtl.Buffer,
    output_norm: mtl.Buffer,
    router: RouteRef,
    correction: RouteRef,
    down: dense.Linear,
    up: dense.Linear,
    expert_weights: ExpertWeights,
    shared_gate: dense.Linear,
    shared_up: dense.Linear,
    shared_down: dense.Linear,
    precision: experts.Precision,
    size: experts.Shape,
    scale: f32,

    pub fn upload(a: std.mem.Allocator, device: mtl.Device, w: *const weights.TargetLayer, t: config.Text) !Layer {
        return uploadForModel(a, device, w, t, false);
    }

    pub fn uploadForModel(a: std.mem.Allocator, device: mtl.Device, w: *const weights.TargetLayer, t: config.Text, use_tensors: bool) !Layer {
        if (w.feed != .routed) return error.Hy4RoutedFeedRequired;
        const f = w.feed.routed;
        if (f.experts.ids.first != 0 or f.experts.ids.count != t.n_routed_experts) return error.Hy4MetalNeedsWholeExpertSet;
        var b: dense.Buffers = .{ .a = a, .d = device };
        errdefer b.clear();
        const packed_router = try b.alloc(f.router.bytes.len);
        const router = try a.alloc(u16, f.router.bytes.len / @sizeOf(u16));
        defer a.free(router);
        @memcpy(std.mem.sliceAsBytes(router), f.router.bytes);
        route.pack(router, packed_router.slice(u16, router.len), t.n_routed_experts, t.hidden_size);
        const precision: experts.Precision = switch (f.experts.gate_up.bits) {
            4 => .q4,
            8 => .q8,
            else => return error.BadHy4ExpertBits,
        };
        var out: Layer = .{
            .own = undefined,
            .merge = try dense.Merge.upload(&b, w.mlp_hc),
            .input_norm = try b.upload(w.mlp_norm.bytes),
            .output_norm = try b.upload(f.norm.bytes),
            .router = .{ .buf = packed_router },
            .correction = .{ .buf = try b.upload(f.correction.bytes) },
            .down = try b.linear(f.down, use_tensors),
            .up = try b.linear(f.up, use_tensors),
            .expert_weights = if (use_tensors)
                .{ .tensor = try gpu_experts.Weights.upload(&b, f.experts.gate_up, f.experts.down) }
            else
                .{ .portable = .{ .up = try uploadExperts(&b, f.experts.gate_up), .down = try uploadExperts(&b, f.experts.down) } },
            .shared_gate = try b.linear(f.shared.gate, use_tensors),
            .shared_up = try b.linear(f.shared.up, use_tensors),
            .shared_down = try b.linear(f.shared.down, use_tensors),
            .precision = precision,
            .size = .{
                .width = t.routed_expert_hidden_size,
                .inner = t.moe_intermediate_size,
                .first = 0,
                .experts = t.n_routed_experts,
                .rows = 1,
                .pairs = t.num_experts_per_tok,
                .swiglu_limit = t.swiglu_limit,
            },
            .scale = t.routed_scaling_factor,
        };
        try out.size.check();
        out.own = b;
        return out;
    }

    pub fn uploadExl3(a: std.mem.Allocator, device: mtl.Device, host: *loader.Loaded, layer: u32) !Layer {
        const t = host.config.value.text_config;
        const h = t.hidden_size;
        const latent = t.routed_expert_hidden_size;
        const shared_inner = t.moe_intermediate_size * t.n_shared_experts;
        const ck = &host.checkpoint;
        var b: dense.Buffers = .{ .a = a, .d = device };
        errdefer b.clear();
        var pb: [96]u8 = undefined;
        const p = try std.fmt.bufPrint(&pb, "model.layers.{d}.", .{layer});
        var nb: [160]u8 = undefined;

        const gate_t = try ck.get(try std.fmt.bufPrint(&nb, "{s}mlp.gate.weight", .{p}));
        if (gate_t.rank != 2 or gate_t.shape[0] != t.n_routed_experts or gate_t.shape[1] != h)
            return error.BadTensorShape;
        const gate_bf16 = try exl3_metal.asBf16(a, gate_t);
        defer a.free(gate_bf16);
        const packed_router = try b.alloc(gate_bf16.len);
        const router_u16 = try a.alloc(u16, gate_bf16.len / 2);
        defer a.free(router_u16);
        @memcpy(std.mem.sliceAsBytes(router_u16), gate_bf16);
        route.pack(router_u16, packed_router.slice(u16, router_u16.len), t.n_routed_experts, h);

        var exl3_exp = try exl3_metal.loadRoutedExperts(a, device, ck, layer, t);
        errdefer exl3_exp.deinit();

        const hc = try ihc.Weights.read(host, .{ .feed_forward = layer }, 1);
        const bias_t = try ck.expect(try std.fmt.bufPrint(&nb, "{s}mlp.gate.e_score_correction_bias", .{p}), .f32, &.{t.n_routed_experts});

        var out: Layer = .{
            .own = undefined,
            .merge = try dense.Merge.upload(&b, hc),
            .input_norm = try exl3_metal.uploadBf16Tensor(&b, ck, try std.fmt.bufPrint(&nb, "{s}post_attention_layernorm.weight", .{p}), &.{h}),
            .output_norm = try exl3_metal.uploadBf16Tensor(&b, ck, try std.fmt.bufPrint(&nb, "{s}mlp.combine_output_norm.weight", .{p}), &.{h}),
            .router = .{ .buf = packed_router },
            .correction = .{ .buf = try b.upload(bias_t.bytes) },
            .down = .{ .exl3 = try exl3_metal.loadLinear(&b, ck, try std.fmt.bufPrint(&nb, "{s}mlp.routed_expert_down_proj", .{p}), h, latent) },
            .up = .{ .exl3 = try exl3_metal.loadLinear(&b, ck, try std.fmt.bufPrint(&nb, "{s}mlp.routed_expert_up_proj", .{p}), latent, h) },
            .expert_weights = .{ .exl3 = exl3_exp },
            .shared_gate = .{ .exl3 = try exl3_metal.loadLinear(&b, ck, try std.fmt.bufPrint(&nb, "{s}mlp.shared_experts.gate_proj", .{p}), h, shared_inner) },
            .shared_up = .{ .exl3 = try exl3_metal.loadLinear(&b, ck, try std.fmt.bufPrint(&nb, "{s}mlp.shared_experts.up_proj", .{p}), h, shared_inner) },
            .shared_down = .{ .exl3 = try exl3_metal.loadLinear(&b, ck, try std.fmt.bufPrint(&nb, "{s}mlp.shared_experts.down_proj", .{p}), shared_inner, h) },
            .precision = .q4,
            .size = .{
                .width = latent,
                .inner = t.moe_intermediate_size,
                .first = 0,
                .experts = t.n_routed_experts,
                .rows = 1,
                .pairs = t.num_experts_per_tok,
                .swiglu_limit = t.swiglu_limit,
            },
            .scale = t.routed_scaling_factor,
        };
        try out.size.check();
        out.own = b;
        return out;
    }

    pub fn collectExl3(self: *const Layer, a: std.mem.Allocator, list: *std.ArrayList(x3.Matrix)) !void {
        try self.down.collectExl3(a, list);
        try self.up.collectExl3(a, list);
        try self.shared_gate.collectExl3(a, list);
        try self.shared_up.collectExl3(a, list);
        try self.shared_down.collectExl3(a, list);
    }

    pub fn deinit(self: *Layer) void {
        if (self.expert_weights == .exl3) self.expert_weights.exl3.deinit();
        self.own.clear();
        self.* = undefined;
    }
};

fn uploadExperts(b: *dense.Buffers, w: @import("core").quant.mlx.Host) !experts.Weights {
    return .{
        .words = .{ .buffer = try b.upload(w.words.bytes) },
        .scales = .{ .buffer = try b.upload(w.scales.bytes) },
        .biases = .{ .buffer = try b.upload(w.biases.bytes) },
    };
}

fn raw(b: *dense.Buffers, elements: usize) !RouteRef {
    return .{ .buf = try b.alloc(elements * @sizeOf(u32)) };
}

pub const Scratch = struct {
    own: dense.Buffers,
    rows: u32,
    picks: u32,
    logits: RouteRef,
    select: RouteOutputs,
    expert_rows: ?mtl.Buffer,
    tensors: ?gpu_experts.Scratch,
    latent: Ref,
    weighted: Ref,
    pair_activations: Ref,
    pair_outputs: mtl.Buffer,
    routed: Ref,
    shared: Ref,
    /// A prompt chunk's expert ids, the identity (job e = expert e).
    group_ids: RouteRef,
    exl3_scratch: ?mtl.Buffer = null,

    pub fn init(a: std.mem.Allocator, d: mtl.Device, t: config.Text, rows: u32) !Scratch {
        return initForModel(a, d, t, rows, false);
    }

    pub fn initForModel(a: std.mem.Allocator, d: mtl.Device, t: config.Text, rows: u32, use_tensors: bool) !Scratch {
        return initForModelWithExl3(a, d, t, rows, use_tensors, false);
    }

    pub fn initForModelWithExl3(a: std.mem.Allocator, d: mtl.Device, t: config.Text, rows: u32, use_tensors: bool, use_exl3: bool) !Scratch {
        if (!window.fits(rows)) return error.BadHy4RouteRows;
        var b: dense.Buffers = .{ .a = a, .d = d };
        errdefer b.clear();
        const slots = t.num_experts_per_tok;
        const total = rows * slots;
        const e = t.n_routed_experts;
        const width = t.routed_expert_hidden_size;
        const si = if (use_tensors or use_exl3) null else (try raw(&b, total)).buf;
        if (si) |ids| for (ids.slice(i32, total), 0..) |*dst, i| {
            dst.* = @intCast(i / slots);
        };
        const x3_sc: ?mtl.Buffer = if (use_exl3)
            try b.alloc(try exl3_metal.routedScratchBytes(width, t.moe_intermediate_size, rows, slots))
        else
            null;
        var out: Scratch = .{
            .own = undefined,
            .rows = rows,
            .picks = slots,
            .logits = try raw(&b, rows * e),
            .select = .{
                .pick = try raw(&b, total),
                .wts = try raw(&b, total),
                .ids = try raw(&b, e),
                .members = try raw(&b, e * max_rows),
                .count = try raw(&b, 1),
                .mine = try raw(&b, total),
                .theirs = try raw(&b, total),
                .counts = try raw(&b, 2),
                .word = try raw(&b, 1),
            },
            .expert_rows = si,
            .tensors = if (use_tensors) try gpu_experts.Scratch.init(&b, rows, slots, width, t.moe_intermediate_size) else null,
            .latent = try b.rows(rows, width),
            .weighted = try b.rows(rows, width),
            .pair_activations = try b.rows(total, t.moe_intermediate_size),
            .pair_outputs = (try raw(&b, @as(usize, total) * width)).buf,
            .routed = try b.rows(rows, t.hidden_size),
            .shared = try b.rows(rows, t.hidden_size),
            .group_ids = try raw(&b, e),
            .exl3_scratch = x3_sc,
        };
        out.own = b;
        return out;
    }

    pub fn deinit(self: *Scratch) void {
        self.own.clear();
        self.* = undefined;
    }
};

pub const Kernels = struct {
    shape: route.Shape,
    logits: mtl.Pipeline,
    select: mtl.Pipeline,
    /// A prompt chunk's picks and weights, a threadgroup a row (the core select's per-row arithmetic).
    select_rows: mtl.Pipeline,
    /// The same picks and weights by ranks, a thread an expert (TF_HY4_SELECT_LOOP keeps the arg-max rounds).
    select_rank: mtl.Pipeline,
    experts: ?experts.Kernels,
    tensors: ?gpu_experts.Kernels,
    sum: mtl.Pipeline,
    add: mtl.Pipeline,

    pub fn load(a: std.mem.Allocator, device: mtl.Device, t: config.Text) !Kernels {
        return loadImpl(a, device, t, null, false);
    }

    pub fn loadForModel(a: std.mem.Allocator, device: mtl.Device, t: config.Text, bits: u8) !Kernels {
        return loadImpl(a, device, t, if (device.tensorUnits()) bits else null, false);
    }

    pub fn loadExl3(a: std.mem.Allocator, device: mtl.Device, t: config.Text) !Kernels {
        return loadImpl(a, device, t, null, true);
    }

    fn loadImpl(a: std.mem.Allocator, device: mtl.Device, t: config.Text, tensor_bits: ?u8, is_exl3: bool) !Kernels {
        const shape: route.Shape = .{ .hidden = t.hidden_size, .experts = t.n_routed_experts, .topk = t.num_experts_per_tok, .max_rows = max_rows };
        const core_src = try route.source(a, shape);
        defer a.free(core_src);
        const src = try std.mem.concat(a, u8, &.{ core_src, sources.hy4_flash_route_rows });
        defer a.free(src);
        const routes = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        defer routes.deinit();
        const sums = try mtl.Library.fromSource(device, sources.hy4_flash_affine_experts, mtl.CompileOptions.mlx());
        defer sums.deinit();
        const adds = try mtl.Library.fromSource(device, sources.elementwise, mtl.CompileOptions.mlx());
        defer adds.deinit();
        var logits = try mtl.Pipeline.init(device, routes, route.names[0], false);
        errdefer logits.deinit();
        var select = try mtl.Pipeline.init(device, routes, route.names[1], false);
        errdefer select.deinit();
        var select_rows = try mtl.Pipeline.init(device, routes, "tf_hy4_route_select_rows", false);
        errdefer select_rows.deinit();
        var select_rank = try mtl.Pipeline.init(device, routes, "tf_hy4_route_select_rank", false);
        errdefer select_rank.deinit();
        var expert = if (!is_exl3 and tensor_bits == null) try experts.Kernels.load(device) else null;
        errdefer if (expert) |*op| op.deinit();
        const tensors = if (!is_exl3) (if (tensor_bits) |bits| try gpu_experts.Kernels.load(a, device, bits) else null) else null;
        errdefer if (tensors) |op| op.deinit();
        var sum = try mtl.Pipeline.init(device, sums, "tf_hy4_routed_sum", false);
        errdefer sum.deinit();
        return .{
            .shape = shape,
            .logits = logits,
            .select = select,
            .select_rows = select_rows,
            .select_rank = select_rank,
            .experts = expert,
            .tensors = tensors,
            .sum = sum,
            .add = try mtl.Pipeline.init(device, adds, "tf_add_bf16", false),
        };
    }

    pub fn deinit(self: *Kernels) void {
        self.logits.deinit();
        self.select.deinit();
        self.select_rows.deinit();
        self.select_rank.deinit();
        if (self.experts) |*op| op.deinit();
        if (self.tensors) |op| op.deinit();
        self.sum.deinit();
        self.add.deinit();
    }

    pub fn forward(self: *const Kernels, shared: *const dense.Kernels, e: mtl.ComputeEncoder, w: *const Layer, d: *const dense.Scratch, s: *const Scratch, x: Ref, out: Ref) !void {
        return self.forwardSeam(shared, e, w, d, s, x, out, .{});
    }

    fn encodeSelect(self: *const Kernels, e: mtl.ComputeEncoder, w: *const Layer, s: *const Scratch, rows: u32) void {
        if (rows <= max_rows) {
            route.select(e, self.select, s.logits, w.correction, w.scale, rows, .{ 0, w.size.experts }, s.select);
        } else {
            // every row's picks and weights at once; the expert grouping comes from the picks
            const rank = w.size.experts <= 512;
            e.setPipeline(if (rank) self.select_rank else self.select_rows);
            e.setBuffer(s.logits.buf, s.logits.off, 0);
            e.setBuffer(w.correction.buf, w.correction.off, 1);
            e.setValue(route.Args{ .rows = @intCast(rows), .lo = 0, .hi = @intCast(w.size.experts), .scale = w.scale }, 2);
            e.setBuffer(s.select.pick.buf, s.select.pick.off, 3);
            e.setBuffer(s.select.wts.buf, s.select.wts.off, 4);
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(if (rank) 512 else 32, 1, 1));
        }
    }

    fn forwardExl3(
        self: *const Kernels,
        shared: *const dense.Kernels,
        e: mtl.ComputeEncoder,
        w: *const Layer,
        d: *const dense.Scratch,
        s: *const Scratch,
        x: Ref,
        out: Ref,
        seam: dense.Kernels.Seam,
        merge: ihc.Shape,
        rows: u32,
        inner: u32,
    ) !void {
        const xk = if (shared.exl3) |*p| p else return error.Hy4ExpertKernelsMissing;
        const ms = s.exl3_scratch orelse return error.ShortHy4Scratch;
        const mat = &w.expert_weights.exl3;
        const nm = if (xk.nax_moe) |*p| p else return error.Exl3NaxMoeUnavailable;
        var shape = w.size;
        shape.rows = rows;
        shape.pairs = rows * s.picks;
        if (@hasDecl(mtl.ComputeEncoder, "useResource")) e.useResource(mat.backing, mtl.ResourceUsage.read);

        const wave1_items = [_]exl3_metal.WaveItem{
            .{ .lin = w.down.exl3, .x = d.normalized, .y = s.latent },
            .{ .lin = w.shared_gate.exl3, .x = d.normalized, .y = d.gate },
            .{ .lin = w.shared_up.exl3, .x = d.normalized, .y = d.up },
        };

        // 10-wave overlapped NAX decode path: w.down + shared expert + router + routed MoE + fused combine+prerot -> w.up.
        if (rows < 256) {
            if (xk.planNaxWave(3, &wave1_items, rows)) |plan1| {
                const sd_lin = w.shared_down.exl3;
                const up_lin = w.up.exl3;
                if (xk.nax_map.get(exl3_metal.trellisKey(sd_lin.m))) |sd_entry| {
                    if (xk.nax_map.get(exl3_metal.trellisKey(up_lin.m))) |up_entry| {
                        const align256 = struct {
                            fn f(v: usize) usize {
                                return (v + 255) & ~@as(usize, 255);
                            }
                        }.f;
                        const sd_splits = exl3_metal.Kernels.naxSplits(sd_lin, rows);
                        const up_splits = exl3_metal.Kernels.naxSplits(up_lin, rows);
                        const sd_rot_off = plan1.used_bytes;
                        const sd_rot_bytes = align256(std.math.mul(usize, rows, sd_lin.m.k * 2) catch std.math.maxInt(usize));
                        const sd_sum_off = std.math.add(usize, sd_rot_off, sd_rot_bytes) catch std.math.maxInt(usize);
                        const sd_sum_bytes = align256(std.math.mul(usize, @as(usize, rows) * sd_splits, sd_lin.m.n * 4) catch std.math.maxInt(usize));
                        const sd_end = std.math.add(usize, sd_sum_off, sd_sum_bytes) catch std.math.maxInt(usize);
                        const up_rot_bytes = align256(std.math.mul(usize, rows, up_lin.m.k * 2) catch std.math.maxInt(usize));
                        const up_sum_bytes = align256(std.math.mul(usize, @as(usize, rows) * up_splits, up_lin.m.n * 4) catch std.math.maxInt(usize));
                        const up_end = std.math.add(usize, up_rot_bytes, up_sum_bytes) catch std.math.maxInt(usize);
                        if (sd_end <= xk.scratch.length() and up_end <= xk.scratch.length()) {
                            const slots: usize = @as(usize, rows) * s.picks;
                            const gu_slots: usize = slots * 2;
                            const gu_part = try x3_fast.partialsOffset(shape.width, shape.inner, gu_slots);
                            const dn_part = try x3_fast.partialsOffset(shape.inner, shape.width, slots);
                            const tail_off = @max(gu_part, dn_part);
                            const routes_bytes = x3_fast.align16(gu_slots * 4);
                            const fused_ids: x3.View = .{ .buffer = ms, .offset = tail_off };
                            const fused_sources: x3.View = .{ .buffer = ms, .offset = tail_off + routes_bytes };
                            const plan: x3.View = .{ .buffer = ms, .offset = tail_off + routes_bytes * 2 };
                            const mode = x3_nax_moe.modeFor(rows);
                            const picks_v: x3.View = .{ .buffer = s.select.pick.buf };
                            const gate_desc: x3.View = .{ .buffer = mat.desc, .offset = 0 };
                            const scratch_v: x3.View = .{ .buffer = ms, .offset = 0 };

                            // Wave 1: w.down + shared_gate + shared_up rotate_in + router logits
                            try xk.encodeWaveRotInNoBarrier(e, 3, &plan1, rows);
                            route.logits(e, self.logits, self.shape, dense.Kernels.dref(d.normalized), w.router, s.logits, rows);
                            e.barrier();

                            // Wave 2: w.down + shared_gate + shared_up NAX matmuls + router select
                            xk.encodeWaveMatmulNoBarrier(e, 3, &plan1, rows);
                            self.encodeSelect(e, w, s, rows);
                            e.barrier();

                            // Wave 3: w.down rot_out + shared swiglu_prerot + gateup_routes + bucket
                            try xk.encodeLinearRotOutNoBarrier(e, w.down.exl3, .{ .buffer = xk.scratch, .offset = plan1.sum_off[0] }, s.latent, rows);
                            xk.encodeSwigluPrerotNoBarrier(
                                e,
                                w.shared_gate.exl3,
                                w.shared_up.exl3,
                                sd_lin,
                                .{ .buffer = xk.scratch, .offset = plan1.sum_off[1] },
                                .{ .buffer = xk.scratch, .offset = plan1.sum_off[2] },
                                .{ .buffer = xk.scratch, .offset = sd_rot_off },
                                rows,
                            );
                            x3_fast.encode.encodeGateUpRoutesNoBarrier(&xk.fast, e, picks_v, fused_ids, fused_sources, .{
                                .rows = rows,
                                .picks = s.picks,
                                .experts = mat.count,
                            });
                            nm.encodeBucketNoBarrier(e, picks_v, plan, @intCast(slots), mat.count, shape.inner, shape.width, mode);
                            e.barrier();

                            // Wave 4: shared_down NAX matmul (xk.scratch) + routed indexed_rot_in (moe_scratch)
                            xk.nax.?.encodeMatmulSplitsNoBarrier(
                                e,
                                sd_lin.m,
                                sd_entry.kind,
                                sd_entry.buf,
                                sd_entry.off,
                                .{ .buffer = xk.scratch, .offset = sd_rot_off },
                                .{ .buffer = xk.scratch, .offset = sd_sum_off },
                                rows,
                                sd_splits,
                            );
                            try x3_fast.encode.encodeIndexedRotateInNoBarrier(&xk.fast, e, .{
                                .descriptors = gate_desc,
                                .count = @as(usize, mat.count) * 2,
                                .k = shape.width,
                                .n = shape.inner,
                            }, .{ .buffer = s.latent.buffer, .offset = s.latent.offset }, scratch_v, .{
                                .count = gu_slots,
                                .x_stride = shape.width,
                                .y_stride = shape.inner,
                                .input_ids = fused_sources,
                                .input_rows = rows,
                                .output_rows = gu_slots,
                                .routes = .{ .ids = fused_ids, .repeat = 1 },
                            });
                            e.barrier();

                            // Waves 5-8: shared_down rot_out overlapped with routed gate+up -> SwiGLU -> down -> combine+prerot(w.up)
                            const up_rot_v: x3.View = .{ .buffer = xk.scratch, .offset = 0 };
                            try xk.encodeRoutedTail(
                                e,
                                mat,
                                s.select.pick.buf,
                                s.select.wts.buf,
                                up_lin,
                                s.weighted,
                                up_rot_v,
                                ms,
                                rows,
                                shape.width,
                                shape.inner,
                                s.picks,
                                shape.swiglu_limit,
                                true,
                                .{ .lin = sd_lin, .entry = sd_entry, .rot_off = sd_rot_off, .sum_off = sd_sum_off, .splits = sd_splits, .out = s.shared },
                            );

                            // Wave 9: w.up NAX matmul (grid Split-K)
                            const up_sum_v: x3.View = .{ .buffer = xk.scratch, .offset = up_rot_bytes };
                            xk.nax.?.encodeMatmulSplitsNoBarrier(e, up_lin.m, up_entry.kind, up_entry.buf, up_entry.off, up_rot_v, up_sum_v, rows, up_splits);
                            e.barrier();

                            // Wave 10: w.up 4-warp rotate_out (+ Split-K reduce)
                            try xk.encodeLinearRotOutSplitsNoBarrier(e, up_lin, up_sum_v, s.routed, rows, up_splits);
                            e.barrier();
                            try shared.tailTo(e, s.routed, s.shared, w.output_norm, merge.eps, x, out, d, merge, seam);
                            return;
                        }
                    }
                }
            }
        }

        // Prefill / fallback path: concurrent deq/bf_gemm waves, overlapped shared_down + routed MoE, fused combine.
        route.logits(e, self.logits, self.shape, dense.Kernels.dref(d.normalized), w.router, s.logits, rows);
        try xk.encodeWave(e, &wave1_items, rows);
        self.encodeSelect(e, w, s, rows);
        try shared.dense.swiglu(e, dense.Kernels.dref(d.gate), dense.Kernels.dref(d.up), dense.Kernels.dref(d.inner), .{
            .rows = rows,
            .width = inner,
            .gate_stride = inner,
            .up_stride = inner,
            .y_stride = inner,
        });
        e.barrier();

        const sd_lin = w.shared_down.exl3;
        var overlapped_prefill = false;
        if (rows >= 256) {
            if (xk.nax) |*np| {
                if (sd_lin.m.k % 128 == 0 and sd_lin.m.n % 128 == 0) {
                    if (x3_nax.FastKind.from(sd_lin.m.codebook, sd_lin.m.width.halves)) |sd_kind| {
                        const need = std.math.mul(usize, sd_lin.m.n, sd_lin.m.k * 2) catch std.math.maxInt(usize);
                        if (need <= xk.scratch.length()) {
                            if (try xk.encodeRoutedPrefillP32Rot(
                                e,
                                mat,
                                s.select.pick.buf,
                                s.select.wts.buf,
                                s.latent,
                                s.weighted,
                                ms,
                                rows,
                                shape.width,
                                shape.inner,
                                s.picks,
                                shape.swiglu_limit,
                                .{ .lin = sd_lin, .kind = sd_kind, .x = d.inner, .y = s.shared },
                            )) {
                                overlapped_prefill = true;
                            } else {
                                const slots: usize = @as(usize, rows) * s.picks;
                                const gu_slots: usize = slots * 2;
                                const gu_part = try x3_fast.partialsOffset(shape.width, shape.inner, gu_slots);
                                const dn_part = try x3_fast.partialsOffset(shape.inner, shape.width, slots);
                                const tail_off = @max(gu_part, dn_part);
                                const routes_bytes = x3_fast.align16(gu_slots * 4);
                                const fused_ids: x3.View = .{ .buffer = ms, .offset = tail_off };
                                const fused_sources: x3.View = .{ .buffer = ms, .offset = tail_off + routes_bytes };
                                const plan: x3.View = .{ .buffer = ms, .offset = tail_off + routes_bytes * 2 };
                                const mode = x3_nax_moe.modeFor(rows);
                                const picks_v: x3.View = .{ .buffer = s.select.pick.buf };
                                const gate_desc: x3.View = .{ .buffer = mat.desc, .offset = 0 };
                                const scratch_v: x3.View = .{ .buffer = ms, .offset = 0 };
                                const sv: x3.View = .{ .buffer = xk.scratch, .offset = 0 };

                                try np.encodeDeqNoBarrier(e, sd_lin.m, sd_kind, sv);
                                x3_fast.encode.encodeGateUpRoutesNoBarrier(&xk.fast, e, picks_v, fused_ids, fused_sources, .{
                                    .rows = rows,
                                    .picks = s.picks,
                                    .experts = mat.count,
                                });
                                nm.encodeBucketNoBarrier(e, picks_v, plan, @intCast(slots), mat.count, shape.inner, shape.width, mode);
                                e.barrier();

                                np.encodeBfGemmNoBarrier(e, sd_lin.m, .{ .buffer = d.inner.buffer, .offset = d.inner.offset }, sv, .{ .buffer = s.shared.buffer, .offset = s.shared.offset }, rows, false);
                                try x3_fast.encode.encodeIndexedRotateInNoBarrier(&xk.fast, e, .{
                                    .descriptors = gate_desc,
                                    .count = @as(usize, mat.count) * 2,
                                    .k = shape.width,
                                    .n = shape.inner,
                                }, .{ .buffer = s.latent.buffer, .offset = s.latent.offset }, scratch_v, .{
                                    .count = gu_slots,
                                    .x_stride = shape.width,
                                    .y_stride = shape.inner,
                                    .input_ids = fused_sources,
                                    .input_rows = rows,
                                    .output_rows = gu_slots,
                                    .routes = .{ .ids = fused_ids, .repeat = 1 },
                                });
                                e.barrier();

                                try xk.encodeRoutedTail(e, mat, s.select.pick.buf, s.select.wts.buf, w.up.exl3, s.weighted, .{ .buffer = s.weighted.buffer, .offset = s.weighted.offset }, ms, rows, shape.width, shape.inner, s.picks, shape.swiglu_limit, false, null);
                                overlapped_prefill = true;
                            }
                        }
                    }
                }
            }
        }
        if (!overlapped_prefill) {
            try xk.encodeLinear(e, sd_lin, d.inner, s.shared, rows);
            try xk.encodeRouted(e, mat, s.select.pick.buf, s.select.wts.buf, w.up.exl3, s.latent, s.weighted, ms, rows, shape.width, shape.inner, s.picks, shape.swiglu_limit);
        }
        try xk.encodeLinear(e, w.up.exl3, s.weighted, s.routed, rows);
        try shared.tailTo(e, s.routed, s.shared, w.output_norm, merge.eps, x, out, d, merge, seam);
    }

    pub fn forwardSeam(self: *const Kernels, shared: *const dense.Kernels, e: mtl.ComputeEncoder, w: *const Layer, d: *const dense.Scratch, s: *const Scratch, x: Ref, out: Ref, seam: dense.Kernels.Seam) !void {
        const rows = d.shape.rows;
        const inner: u32 = w.shared_gate.outputs();
        if (rows > s.rows or s.picks != self.shape.topk or inner > d.inner_capacity) return error.ShortHy4Scratch;
        const merge = try shared.collapseSeamFrom(e, x, w.merge, w.input_norm, d, seam);
        if (w.expert_weights == .exl3 and w.down == .exl3 and w.up == .exl3 and w.shared_gate == .exl3 and w.shared_up == .exl3 and w.shared_down == .exl3) {
            return self.forwardExl3(shared, e, w, d, s, x, out, seam, merge, rows, inner);
        }
        try shared.linearsFrom(e, d.normalized, &.{
            .{ .w = w.down, .y = s.latent },
            .{ .w = w.shared_gate, .y = d.gate },
            .{ .w = w.shared_up, .y = d.up },
        }, rows);
        route.logits(e, self.logits, self.shape, dense.Kernels.dref(d.normalized), w.router, s.logits, rows);
        e.barrier();
        self.encodeSelect(e, w, s, rows);
        try shared.dense.swiglu(e, dense.Kernels.dref(d.gate), dense.Kernels.dref(d.up), dense.Kernels.dref(d.inner), .{
            .rows = rows,
            .width = inner,
            .gate_stride = inner,
            .up_stride = inner,
            .y_stride = inner,
        });
        e.barrier();
        var shape = w.size;
        shape.rows = rows;
        shape.pairs = rows * s.picks;
        switch (w.expert_weights) {
            .portable => |mat| {
                const ops = self.experts orelse return error.Hy4ExpertKernelsMissing;
                const ids: experts.Ref = .{ .buffer = s.select.pick.buf };
                try ops.run(e, w.precision, .up, .{
                    .input = .{ .buffer = s.latent.buffer },
                    .ids = ids,
                    .src_rows = .{ .buffer = s.expert_rows orelse return error.ShortHy4Scratch },
                    .weights = mat.up,
                    .output = .{ .buffer = s.pair_activations.buffer },
                }, shape);
                try shared.linear(e, w.shared_down, d.inner, s.shared, rows);
                e.barrier();
                try ops.run(e, w.precision, .down, .{
                    .input = .{ .buffer = s.pair_activations.buffer },
                    .ids = ids,
                    .weights = mat.down,
                    .output = .{ .buffer = s.pair_outputs },
                }, shape);
            },
            .tensor => |mat| {
                const ops = self.tensors orelse return error.Hy4ExpertKernelsMissing;
                const tensor_scratch = s.tensors orelse return error.ShortHy4Scratch;
                const latent: lane.Ref = .{ .buf = s.latent.buffer, .off = s.latent.offset };
                const prompt = rows > max_rows;
                const jobs = if (prompt)
                    ops.group(e, tensor_scratch, tensorRef(s.select.pick), tensorRef(s.group_ids), latent, rows, shape.pairs, shape.experts, shape.width)
                else
                    ops.prepare(e, tensor_scratch, .{
                        .pick = tensorRef(s.select.pick),
                        .ids = tensorRef(s.select.ids),
                        .members = tensorRef(s.select.members),
                        .count = tensorRef(s.select.count),
                    }, latent, rows, shape.pairs, max_rows, shape.width);
                try shared.linear(e, w.shared_down, d.inner, s.shared, rows);
                e.barrier();
                ops.applyJobs(e, mat, tensor_scratch, jobs, latent, .{ .buf = s.pair_activations.buffer, .off = s.pair_activations.offset }, .{ .buf = s.pair_outputs }, shape.pairs, if (prompt) shape.experts else shape.pairs, s.picks, shape.swiglu_limit);
            },
            .exl3 => unreachable,
        }
        e.barrier();
        e.setPipeline(self.sum);
        e.setBuffer(s.pair_outputs, 0, 0);
        e.setBuffer(s.select.wts.buf, 0, 1);
        e.setBuffer(s.weighted.buffer, 0, 2);
        e.setValue([2]u32{ shape.width, s.picks }, 3);
        e.dispatchThreads(mtl.Size.of(shape.width, rows, 1), mtl.Size.of(128, 1, 1));
        e.barrier();
        try shared.linear(e, w.up, s.weighted, s.routed, rows);
        e.barrier();
        try shared.tailTo(e, s.routed, s.shared, w.output_norm, merge.eps, x, out, d, merge, seam);
    }
};

fn tensorRef(ref: RouteRef) lane.Ref {
    return .{ .buf = ref.buf, .off = ref.off };
}
