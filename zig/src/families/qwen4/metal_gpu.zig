//! Dense graph operations on one Metal inference session; all layer arithmetic stays on the device.
const std = @import("std");
const cfg = @import("config.zig");
const core = @import("core");
pub fn Gpu(comptime M: type) type {
    const B = @import("metal_storage.zig").Backend(M);
    const Model = @import("model.zig").Model(B);
    const Scratch = @import("arena.zig").Arena(B);
    const Tensor = Scratch.Tensor;
    const Routed = if (@hasDecl(core, "tfq5_store")) @import("metal_experts.zig").Experts(M, core.tfq5_metal, core.tfq5_store) else void;
    const packed_moe = @import("metal_tfq6.zig");
    const Tfp6 = if (@hasDecl(core, "tfq5_store") and @hasDecl(core, "tfq6_format")) packed_moe.Experts(M) else void;
    const Exl3 = @import("metal_exl3.zig").Experts(M);
    const bf16_moe = @import("metal_bf16_moe.zig");
    const Bf16Moe = bf16_moe.Experts(M);
    const Bf16 = @import("metal_bf16.zig").Kernels(M);
    const Projection = core.weight_only_metal_adapter(core.weight_only, M);
    const Activation = core.hc_activation_metal_adapter(core.hc_activation, M);
    const Pointwise = core.hc_pointwise_metal_adapter(core.hc_pointwise, M);
    const Hc = @import("metal_hc.zig").Kernels(M);
    const Gdn = @import("metal_gdn.zig").Kernels(M);
    const Attention = @import("metal_attention.zig").Kernels(M);
    const Ple = @import("metal_ple.zig").Kernels(M);
    return struct {
        const Self = @This();
        pub const Metal = M;
        pub const Storage = B;
        pub const kind: @import("native_admission.zig").Backend = .metal;
        pub const projection_rows = 8192; // Bf16 handles arbitrary rows; weight_only slices at core.weight_only.max_rows
        pub const MtpExperts = struct {
            descs: M.Buffer,
            ids: []M.objc.Id,
        };
        pub const MoeCalibHook = struct {
            ctx: *anyopaque,
            record: *const fn (ctx: *anyopaque, backend: *B, layer: usize, x_buf: M.Buffer, x_off: usize, picks_buf: M.Buffer, picks_off: usize, act_buf: M.Buffer, act_off: usize, rows: usize, pairs: usize) anyerror!void,
        };
        experts: ?Routed = null,
        tfp6: ?Tfp6 = null,
        exl3: ?Exl3 = null,
        bf16_moe: ?Bf16Moe = null,
        moe_calib: ?MoeCalibHook = null,
        backend: *B,
        c: *const cfg.Config,
        rounding: core.hc_pointwise.Rounding,
        projection: ?Projection.Kernels = null,
        bf16: ?Bf16 = null,
        argmax_out: ?M.Buffer = null,
        pre_normed: ?M.Buffer = null,
        tap_pipe: ?M.Pipeline = null,
        tap_mode: u32 = 0,
        last_state_only: bool = false,
        activation: ?Activation.Kernels = null,
        pointwise: ?Pointwise.Kernels = null,
        hc: ?Hc = null,
        gdn: ?Gdn = null,
        attention: ?Attention = null,
        lexical: ?Ple = null,
        rope: ?M.Buffer = null,
        trace: ?@import("node_trace.zig").Sink(B) = null,
        profile: ?@import("profile.zig").Profile = null,
        pub fn load(a: std.mem.Allocator, b: *B, c: *const cfg.Config, p: *cfg.Problem, rounding: core.hc_pointwise.Rounding) !Self {
            _ = b.commands orelse return error.Qwen4CommandSessionMissing;
            const g = try @import("native_admission.zig").check(c, .metal, p);
            var out: Self = .{ .backend = b, .c = c, .rounding = rounding };
            errdefer out.drop();
            const body = @embedFile("../../../kernels/metal/core/weight_only.h");
            const hc_body = @embedFile("../../../kernels/metal/core/hc_activation.h");
            const projection_text = try Projection.source(a, body, @embedFile("../../../kernels/metal/core/weight_only.metal"), false);
            defer a.free(projection_text);
            out.projection = try Projection.Kernels.load(b.device, projection_text, false);
            out.bf16 = try Bf16.load(b.device);
            out.argmax_out = try b.allocate(4);
            const pn_rows: usize = if (comptime @import("builtin").os.tag == .ios) 512 else 8192;
            out.pre_normed = try b.device.buffer(pn_rows * c.wide() * 2, M.ResourceOptions.private);
            const activation_text = try Activation.source(a, body, hc_body, @embedFile("../../../kernels/metal/core/hc_activation.metal"), false);
            defer a.free(activation_text);
            out.activation = try Activation.Kernels.load(b.device, activation_text, false);
            const pointwise_text = try Pointwise.source(a, body, hc_body, @embedFile("../../../kernels/metal/core/hc_pointwise.metal"), false);
            defer a.free(pointwise_text);
            out.pointwise = try Pointwise.Kernels.load(b.device, pointwise_text, false);
            out.hc = try Hc.load(a, b.device, .{ .hidden = c.hidden, .streams = c.streams });
            var linear = false;
            var has_indexed = false;
            for (c.kinds[0..c.layers]) |layer_kind| {
                linear = linear or layer_kind == .linear_attention;
                has_indexed = has_indexed or layer_kind == .indexed_attention;
            }
            if (linear) {
                const text = try @import("../flashnext/hybrid_sources.zig").Gdn.metal(a, @embedFile("../../../kernels/metal/decode/fn_gdn.metal"), @embedFile("../../../kernels/metal/flashnext/q4_gdn_step_af87f500308a9afb.metal"), c.key_heads, c.value_heads, c.gate == .sigmoid);
                defer a.free(text);
                out.gdn = try Gdn.load(b.device, text, c.key_heads, c.value_heads, if (c.gate == .silu) .silu else .sigmoid);
            }
            if (has_indexed) {
                out.attention = try Attention.load(a, b.device, g);
                const table = try a.alloc(f32, 3 + c.rotary / 2);
                defer a.free(table);
                try @import("rotary_table.zig").fill(c.theta, c.rotary, table);
                out.rope = try b.upload(std.mem.sliceAsBytes(table));
            }
            if (c.ple_count > 0) out.lexical = try Ple.load(a, b.device, c);
            return out;
        }
        pub fn loadExperts(g: *Self, a: std.mem.Allocator, io: std.Io, dir: []const u8, rows: usize, p: *cfg.Problem) !void {
            if (Routed == void) return error.Qwen4RoutedLayer;
            g.experts = try Routed.load(a, io, dir, g, rows, p);
        }
        pub fn usesTfp6(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
            return Tfp6 != void and packed_moe.hasFirst(a, io, dir);
        }
        pub fn tfp6Bytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, rows: usize, p: *cfg.Problem) !usize {
            if (Tfp6 == void) return error.Qwen4RoutedLayer;
            const layers = try @import("metal_tfq6_layout.zig").bytes(a, io, dir, c, p);
            return std.math.add(usize, layers, packed_moe.scratchBytes(rows));
        }
        pub fn loadTfp6(g: *Self, a: std.mem.Allocator, io: std.Io, dir: []const u8, rows: usize, budget: usize, p: *cfg.Problem) !void {
            if (Tfp6 == void) return error.Qwen4RoutedLayer;
            g.tfp6 = try Tfp6.load(a, io, dir, g, rows, budget, p);
        }
        pub fn usesExl3(c: *const cfg.Config) bool {
            return c.experts > 0 and c.quant.mode == .exl3;
        }
        pub fn exl3Bytes(reader: *const @import("reader.zig").Reader, c: *const cfg.Config, rows: usize, p: *cfg.Problem) !usize {
            return @import("metal_exl3.zig").bytesBudgeted(reader, c, rows, 0, p);
        }
        pub fn exl3BytesBudgeted(reader: *const @import("reader.zig").Reader, c: *const cfg.Config, rows: usize, cache_bytes: u64, p: *cfg.Problem) !usize {
            return @import("metal_exl3.zig").bytesBudgeted(reader, c, rows, cache_bytes, p);
        }
        pub fn loadExl3(g: *Self, a: std.mem.Allocator, reader: *@import("reader.zig").Reader, rows: usize, p: *cfg.Problem) !void {
            g.exl3 = try Exl3.loadBudgeted(a, reader, g, rows, 0, p);
        }
        pub fn loadExl3Budgeted(g: *Self, a: std.mem.Allocator, reader: *@import("reader.zig").Reader, rows: usize, cache_bytes: u64, p: *cfg.Problem) !void {
            g.exl3 = try Exl3.loadBudgeted(a, reader, g, rows, cache_bytes, p);
        }
        pub fn exl3Stats(g: *const Self) @import("metal_exl3.zig").LruStats {
            if (g.exl3) |*v| return v.stats();
            return .{};
        }
        pub fn isStreamingExl3(g: *const Self) bool {
            return if (g.exl3) |*v| v.isStreaming() else false;
        }
        pub fn suspendExl3Lru(g: *Self) void {
            if (g.exl3) |*v| v.suspendCache(g.backend);
        }
        pub fn resumeExl3Lru(g: *Self) !void {
            if (g.exl3) |*v| try v.resumeCache(g.backend.device, g.backend);
        }
        pub fn usesBf16Moe(reader: *const @import("reader.zig").Reader, c: *const cfg.Config) bool {
            return bf16_moe.matches(reader, c);
        }
        pub fn bf16MoeBytes(reader: *@import("reader.zig").Reader, c: *const cfg.Config, p: *cfg.Problem) !usize {
            return bf16_moe.bytes(reader, c, p);
        }
        pub fn loadBf16Moe(g: *Self, a: std.mem.Allocator, reader: *@import("reader.zig").Reader, p: *cfg.Problem) !void {
            g.bf16_moe = try Bf16Moe.load(a, reader, g, p);
        }
        pub fn sharedExpertForward(g: *Self, layer: usize, x: Tensor, acts: Tensor, out: Tensor) !void {
            if (Tfp6 == void) return error.Qwen4RoutedLayer;
            const packed_experts = if (g.tfp6) |*v| v else return error.Qwen4RoutedLayer;
            try packed_experts.shared(g, layer, x, acts, out);
        }
        pub fn expertsForward(g: *Self, layer: usize, x: Tensor, logits: Tensor, shared_gate: Tensor, shared: Tensor, picks: Tensor, weights: Tensor, acts: Tensor, expert_out: Tensor, y: Tensor) !void {
            if (g.exl3) |*v|
                return v.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
            if (g.bf16_moe) |*v|
                return v.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
            if (Tfp6 != void) if (g.tfp6) |*v|
                return v.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
            if (Routed == void) return error.Qwen4RoutedLayer;
            try g.experts.?.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
        }
        pub fn routedFused(
            g: *Self,
            layer: usize,
            router_w: Model.Matrix,
            shared_router_w: Model.Matrix,
            dense: Model.Dense,
            x: Tensor,
            logits: Tensor,
            shared_gate: Tensor,
            shared_g: Tensor,
            shared_u: Tensor,
            shared_act: Tensor,
            shared: Tensor,
            picks: Tensor,
            weights: Tensor,
            y: Tensor,
        ) !bool {
            const ex = if (g.exl3) |*v| v else return false;
            if (ex.isStreaming()) {
                if (layer >= ex.layers.items.len or x.rows == 0 or x.rows > ex.max_rows or x.rows > projection_rows) return false;
                const cmd = g.backend.commands orelse return false;
                // CB #1 (open): router + shared_router + route (or route+bucket for small multi-row).
                if (!(try g.projectPair(router_w, shared_router_w, x, logits, shared_gate))) {
                    try g.project(router_w, x, logits);
                    try g.project(shared_router_w, x, shared_gate);
                }
                const enc0 = try cmd.encoder();
                const did_bucket = ex.canRouteBucket(g, layer, x.rows);
                if (did_bucket) {
                    ex.encodeRouteBucket(enc0, g, x.rows, logits, picks, weights, true);
                } else {
                    ex.encodeRoute(enc0, g, x.rows, logits, picks, weights, true);
                }
                const route_cb = (cmd.active orelse return false).retain();
                defer route_cb.release();
                try cmd.flush();
                // CB #2: shared_expert runs concurrently on the GPU while CPU waits for CB #1 and loads missed LRU experts.
                if (!(try g.sharedGuSwiglu(dense.gate, dense.up, x, shared_act))) {
                    if (!(try g.projectPair(dense.gate, dense.up, x, shared_g, shared_u))) {
                        try g.project(dense.gate, x, shared_g);
                        try g.project(dense.up, x, shared_u);
                    }
                    try g.swiglu(shared_g, shared_u, shared_act);
                }
                try g.project(dense.down, shared_act, shared);
                try cmd.flush();
                // Wait only for CB #1 (route) while GPU executes CB #2 (shared_expert); ensureActive is 100% disjoint from CB #2.
                try cmd.waitOnly(route_cb);
                try ex.ensureActive(layer, picks.buffer, picks.offset, x.rows * g.c.top_k, g.c.experts);
                // CB #3 (open): MoE matmuls + combine run after CB #2 in queue order.
                const enc2 = try cmd.encoder();
                ex.useWeightResources(enc2, layer);
                if (did_bucket) {
                    ex.encodeRotGuIn(enc2, g, layer, x, picks, true);
                } else {
                    ex.encodePreMatmul(enc2, g, layer, x, picks, true);
                }
                ex.encodeMatmulsAndCombine(enc2, g, layer, x, shared_gate, shared, picks, weights, y);
                return true;
            }
            const fast = if (g.bf16) |*f| f else return false;
            if (layer >= ex.layers.items.len or x.rows == 0 or x.rows > ex.max_rows or x.rows > projection_rows) return false;
            var rp = router_w.params;
            var srp = shared_router_w.params;
            var gp = dense.gate.params;
            var up = dense.up.params;
            var dp = dense.down.params;
            rp.rows = @intCast(x.rows);
            srp.rows = @intCast(x.rows);
            gp.rows = @intCast(x.rows);
            up.rows = @intCast(x.rows);
            dp.rows = @intCast(x.rows);
            if (!Bf16.canHandle(rp, x.offset) or !Bf16.canHandle(srp, x.offset) or !Bf16.canHandle(gp, x.offset) or !Bf16.canHandle(up, x.offset) or !Bf16.canHandle(dp, shared_act.offset) or gp.n != up.n or gp.k != up.k) return false;
            _ = .{ shared_g, shared_u };
            const enc = try g.encoder();
            if (x.rows == 1 and g.c.experts <= 256) {
                fast.encode(enc, rp, x.buffer, x.offset, router_w.weight, logits.buffer, logits.offset, logits.width, 0, false);
                fast.encode(enc, srp, x.buffer, x.offset, shared_router_w.weight, shared_gate.buffer, shared_gate.offset, shared_gate.width, 0, true);
                ex.encodeRouteRotGuR1(enc, g, layer, x, logits, picks, weights, false);
                fast.encodeGuSwiglu(enc, gp, x.buffer, x.offset, dense.gate.weight, dense.up.weight, shared_act.buffer, shared_act.offset, true);
                ex.encodeGu(enc, g, layer, x, picks, true);
                ex.encodeSwigluRot(enc, g, layer, x.rows, picks, false);
                fast.encode(enc, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
                ex.encodeDown(enc, g, layer, x.rows, picks, true);
                ex.encodeCombine(enc, g, layer, x.rows, shared_gate, shared, picks, weights, y);
                return true;
            }
            fast.encode(enc, rp, x.buffer, x.offset, router_w.weight, logits.buffer, logits.offset, logits.width, 0, false);
            fast.encode(enc, srp, x.buffer, x.offset, shared_router_w.weight, shared_gate.buffer, shared_gate.offset, shared_gate.width, 0, false);
            fast.encodeGuSwiglu(enc, gp, x.buffer, x.offset, dense.gate.weight, dense.up.weight, shared_act.buffer, shared_act.offset, true);
            if (ex.canRouteBucket(g, layer, x.rows)) {
                ex.encodeRouteBucket(enc, g, x.rows, logits, picks, weights, false);
                fast.encode(enc, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
                ex.encodeRotGuIn(enc, g, layer, x, picks, true);
                ex.encodeGu(enc, g, layer, x, picks, true);
            } else {
                ex.encodeRoute(enc, g, x.rows, logits, picks, weights, false);
                fast.encode(enc, dp, shared_act.buffer, shared_act.offset, dense.down.weight, shared.buffer, shared.offset, shared.width, 0, true);
                ex.encodePreMatmul(enc, g, layer, x, picks, true);
                ex.encodeGu(enc, g, layer, x, picks, true);
            }
            ex.encodeSwigluRot(enc, g, layer, x.rows, picks, true);
            ex.encodeDown(enc, g, layer, x.rows, picks, true);
            ex.encodeCombine(enc, g, layer, x.rows, shared_gate, shared, picks, weights, y);
            return true;
        }
        fn drop(g: *Self) void {
            if (g.exl3) |*e| e.deinit(g.backend);
            if (g.bf16_moe) |*e| e.deinit(g.backend);
            if (Routed != void) if (g.experts) |*e| e.deinit();
            if (Tfp6 != void) if (g.tfp6) |*e| e.deinit();
            inline for (.{ "lexical", "attention", "gdn", "hc", "pointwise", "activation", "bf16", "projection" }) |field| if (@field(g, field)) |*k| k.deinit();
            if (g.rope) |b| g.backend.release(b);
            if (g.pre_normed) |b| g.backend.release(b);
            if (g.argmax_out) |b| g.backend.release(b);
            g.* = undefined;
        }
        pub fn close(g: *Self) !void {
            try g.backend.drain();
            g.drop();
        }
        pub fn deinitDrained(g: *Self) void {
            g.drop();
        }
        pub fn enableQ8(g: *Self, a: std.mem.Allocator) void {
            if (g.bf16) |*b| b.enableQ8(a, g.backend.device);
        }
        pub fn begin(g: *Self) !void {
            try g.backend.commands.?.begin();
        }
        pub fn roundBegin(g: *Self, rows: usize) void {
            var buf: [24]u8 = undefined;
            g.backend.commands.?.roundBegin(std.fmt.bufPrint(&buf, "decode {d} rows", .{rows}) catch "decode");
        }
        pub fn submit(g: *Self) !void {
            try g.backend.commands.?.submit();
        }
        pub fn flush(g: *Self) !void {
            try g.backend.commands.?.flush();
        }
        pub fn discard(g: *Self) void {
            g.backend.commands.?.discard();
        }
        /// GPU timestamps' host clock; other hosts only compile the profiled path.
        pub fn profileNow(_: *Self) f64 {
            return if (comptime @import("builtin").os.tag.isDarwin()) M.clock.seconds() else 0;
        }
        /// TF_QWEN4_PROFILE only: the open command buffer's GPU seconds, after committing it and waiting.
        pub fn profileCut(g: *Self) !f64 {
            return (g.backend.commands orelse return error.Qwen4CommandSessionMissing).cut();
        }
        fn encoder(g: *Self) !M.ComputeEncoder {
            return (g.backend.commands orelse return error.Qwen4CommandSessionMissing).encoder();
        }
        fn view(comptime V: type, t: Tensor) !V {
            return .{ .buffer = t.buffer, .offset = t.offset, .len = try t.bytes() };
        }
        fn raw(comptime V: type, b: M.Buffer) V {
            return .{ .buffer = b, .len = b.length() };
        }
        pub fn project(g: *Self, w: Model.Matrix, x: Tensor, y: Tensor) !void {
            var p = w.params;
            p.rows = @intCast(x.rows);
            if (y.rows != x.rows or y.width != w.params.n) return error.Qwen4ProjectionShape;
            if (g.bf16) |*fast| if (Bf16.canHandle(p, x.offset)) {
                fast.encode(try g.encoder(), p, x.buffer, x.offset, w.weight, y.buffer, y.offset, y.width, 0, true);
                return;
            };
            const xv = try view(Projection.View, x);
            if (g.projection != null and x.rows <= projection_rows and
                Projection.Kernels.canFastMlx4(p, xv, raw(Projection.View, w.weight), raw(Projection.View, w.scales), raw(Projection.View, w.biases)))
            {
                try g.projection.?.encode(try g.encoder(), p, xv, raw(Projection.View, w.weight), raw(Projection.View, w.scales), raw(Projection.View, w.biases), try view(Projection.View, y));
                return;
            }
            var from: usize = 0;
            while (from < x.rows) : (from += core.weight_only.max_rows) {
                const n = @min(core.weight_only.max_rows, x.rows - from);
                var sp = p;
                sp.rows = @intCast(n);
                try g.projection.?.encode(try g.encoder(), sp, try view(Projection.View, try x.subRows(from, n)), raw(Projection.View, w.weight), raw(Projection.View, w.scales), raw(Projection.View, w.biases), try view(Projection.View, try y.subRows(from, n)));
            }
        }
        pub fn projectPair(g: *Self, w0: Model.Matrix, w1: Model.Matrix, x: Tensor, y0: Tensor, y1: Tensor) !bool {
            if (x.rows == 0 or x.rows > projection_rows) return false;
            var p0 = w0.params;
            var p1 = w1.params;
            p0.rows = @intCast(x.rows);
            p1.rows = @intCast(x.rows);
            const xv = try view(Projection.View, x);
            const b0 = g.bf16 != null and Bf16.canHandle(p0, x.offset);
            const b1 = g.bf16 != null and Bf16.canHandle(p1, x.offset);
            const m0 = !b0 and g.projection != null and
                Projection.Kernels.canFastMlx4(p0, xv, raw(Projection.View, w0.weight), raw(Projection.View, w0.scales), raw(Projection.View, w0.biases));
            const m1 = !b1 and g.projection != null and
                Projection.Kernels.canFastMlx4(p1, xv, raw(Projection.View, w1.weight), raw(Projection.View, w1.scales), raw(Projection.View, w1.biases));
            if ((!b0 and !m0) or (!b1 and !m1)) return false;
            if (y0.rows != x.rows or y0.width != w0.params.n or y1.rows != x.rows or y1.width != w1.params.n) return error.Qwen4ProjectionShape;
            const enc = try g.encoder();
            if (b0) {
                g.bf16.?.encode(enc, p0, x.buffer, x.offset, w0.weight, y0.buffer, y0.offset, y0.width, 0, false);
            } else {
                try g.projection.?.encodeOpt(enc, p0, xv, raw(Projection.View, w0.weight), raw(Projection.View, w0.scales), raw(Projection.View, w0.biases), try view(Projection.View, y0), 0, 0, false);
            }
            if (b1) {
                g.bf16.?.encode(enc, p1, x.buffer, x.offset, w1.weight, y1.buffer, y1.offset, y1.width, 0, false);
            } else {
                try g.projection.?.encodeOpt(enc, p1, xv, raw(Projection.View, w1.weight), raw(Projection.View, w1.scales), raw(Projection.View, w1.biases), try view(Projection.View, y1), 0, 0, false);
            }
            enc.barrier();
            return true;
        }
        pub fn projectPacked(g: *Self, matrices: []const Model.Matrix, x: Tensor, out: Tensor) !bool {
            if (x.rows == 0 or x.rows > projection_rows) return false;
            var total_n: usize = 0;
            const xv = try view(Projection.View, x);
            for (matrices) |m| {
                if (m.params.k != @as(c_int, @intCast(x.width))) return false;
                var mp = m.params;
                mp.rows = @intCast(x.rows);
                const ok_bf16 = g.bf16 != null and Bf16.canHandle(mp, x.offset);
                const ok_mlx4 = !ok_bf16 and g.projection != null and
                    Projection.Kernels.canFastMlx4(mp, xv, raw(Projection.View, m.weight), raw(Projection.View, m.scales), raw(Projection.View, m.biases));
                if (!ok_bf16 and !ok_mlx4) return false;
                total_n += @intCast(m.params.n);
            }
            if (out.rows != x.rows or out.width != total_n) return error.Qwen4ProjectionShape;
            const enc = try g.encoder();
            const ov = try view(Projection.View, out);
            var col: usize = 0;
            for (matrices) |m| {
                var p = m.params;
                p.rows = @intCast(x.rows);
                if (g.bf16) |*fast| if (Bf16.canHandle(p, x.offset)) {
                    fast.encode(enc, p, x.buffer, x.offset, m.weight, out.buffer, out.offset, out.width, col, false);
                    col += @intCast(m.params.n);
                    continue;
                };
                try g.projection.?.encodeOpt(enc, p, xv, raw(Projection.View, m.weight), raw(Projection.View, m.scales), raw(Projection.View, m.biases), ov, @intCast(out.width), @intCast(col), false);
                col += @intCast(m.params.n);
            }
            enc.barrier();
            return true;
        }
        pub fn sharedGuSwiglu(g: *Self, gate_m: Model.Matrix, up_m: Model.Matrix, x: Tensor, act: Tensor) !bool {
            if (x.rows == 0 or gate_m.params.n != up_m.params.n or gate_m.params.k != up_m.params.k) return false;
            var gp = gate_m.params;
            var up = up_m.params;
            gp.rows = @intCast(x.rows);
            up.rows = @intCast(x.rows);
            if (g.bf16) |*fast| if (Bf16.canHandle(gp, x.offset) and Bf16.canHandle(up, x.offset)) {
                fast.encodeGuSwiglu(try g.encoder(), gp, x.buffer, x.offset, gate_m.weight, up_m.weight, act.buffer, act.offset, true);
                return true;
            };
            const proj = if (g.projection) |*pr| pr else return false;
            // Fused wide K-split gate+up+SwiGLU beats NAX for small batches (rows <= 256); larger batches use NAX16 via projectPair + swiglu.
            if (x.rows > 256) return false;
            const xv = try view(Projection.View, x);
            if (!Projection.Kernels.canFastMlx4(gp, xv, raw(Projection.View, gate_m.weight), raw(Projection.View, gate_m.scales), raw(Projection.View, gate_m.biases))) return false;
            if (!Projection.Kernels.canFastMlx4(up, xv, raw(Projection.View, up_m.weight), raw(Projection.View, up_m.scales), raw(Projection.View, up_m.biases))) return false;
            try proj.encodeMlx4GuSwiglu(
                try g.encoder(),
                gp,
                xv,
                raw(Projection.View, gate_m.weight),
                raw(Projection.View, gate_m.scales),
                raw(Projection.View, gate_m.biases),
                raw(Projection.View, up_m.weight),
                raw(Projection.View, up_m.scales),
                raw(Projection.View, up_m.biases),
                try view(Projection.View, act),
                true,
            );
            return true;
        }
        fn hcFusedDispatch(g: *Self, hc: Model.Hc, rows: usize, normed_buf: M.Buffer, normed_off: usize, low: Tensor, mixed: Tensor, inject_out: ?Tensor, up_tmp: ?Tensor) !bool {
            const fast = if (g.bf16) |*f| f else return false;
            var down_p = hc.down.params;
            down_p.rows = @intCast(rows);
            var up_p = hc.up.params;
            up_p.rows = @intCast(rows);
            var inj_p: core.weight_only.Params = undefined;
            if (inject_out != null) {
                const iw = hc.inject orelse return error.Qwen4InjectionMissing;
                inj_p = iw.params;
                inj_p.rows = @intCast(rows);
            }
            const bf16_ok = Bf16.canHandle(down_p, normed_off) and Bf16.canHandle(up_p, low.offset) and (inject_out == null or Bf16.canHandle(inj_p, normed_off));
            if (bf16_ok) {
                const enc = try g.encoder();
                if (inject_out) |inj| {
                    fast.encodeHcDownInject(enc, down_p, inj_p, normed_buf, normed_off, hc.down.weight, hc.inject.?.weight, low.buffer, low.offset, low.width, inj.buffer, inj.offset, inj.width, @intCast(g.c.streams));
                } else {
                    fast.encodeAct(enc, down_p, normed_buf, normed_off, hc.down.weight, low.buffer, low.offset, low.width, 0, 1, @intCast(g.c.streams), true);
                }
                fast.hcUpMix(enc, rows, g.c.hidden, low.width, g.c.streams, low.buffer, low.offset, hc.up.weight, normed_buf, normed_off, mixed.buffer, mixed.offset);
                return true;
            }
            const proj = if (g.projection) |*pr| pr else return false;
            if (rows > projection_rows) return false;
            const norm_v: Projection.View = .{ .buffer = normed_buf, .offset = normed_off, .len = rows * g.c.wide() * 2 };
            const low_v = try view(Projection.View, low);
            if (!Projection.Kernels.canFastMlx4(down_p, norm_v, raw(Projection.View, hc.down.weight), raw(Projection.View, hc.down.scales), raw(Projection.View, hc.down.biases))) return false;
            if (!Projection.Kernels.canFastMlx4(up_p, low_v, raw(Projection.View, hc.up.weight), raw(Projection.View, hc.up.scales), raw(Projection.View, hc.up.biases))) return false;
            if (@as(usize, @intCast(up_p.n)) != g.c.streams * g.c.hidden) return false;
            var inj_bf16 = false;
            if (inject_out != null) {
                const iw = hc.inject.?;
                inj_bf16 = Bf16.canHandle(inj_p, normed_off);
                if (!inj_bf16 and !Projection.Kernels.canFastMlx4(inj_p, norm_v, raw(Projection.View, iw.weight), raw(Projection.View, iw.scales), raw(Projection.View, iw.biases))) return false;
            }
            const enc = try g.encoder();
            try proj.encodeActOpt(enc, down_p, norm_v, raw(Projection.View, hc.down.weight), raw(Projection.View, hc.down.scales), raw(Projection.View, hc.down.biases), low_v, 0, 0, 1, @intCast(g.c.streams), inject_out == null);
            if (inject_out) |inj| {
                const iw = hc.inject.?;
                if (inj_bf16) {
                    fast.encodeAct(enc, inj_p, normed_buf, normed_off, iw.weight, inj.buffer, inj.offset, inj.width, 0, 2, @intCast(g.c.streams), true);
                } else {
                    try proj.encodeActOpt(enc, inj_p, norm_v, raw(Projection.View, iw.weight), raw(Projection.View, iw.scales), raw(Projection.View, iw.biases), try view(Projection.View, inj), 0, 0, 2, @intCast(g.c.streams), true);
                }
            }
            if (rows >= 5) {
                if (up_tmp) |up_t| {
                    const step = @min(up_t.rows, @as(usize, 128));
                    var from: usize = 0;
                    while (from < rows) : (from += step) {
                        const chunk = @min(step, rows - from);
                        var cup = up_p;
                        cup.rows = @intCast(chunk);
                        const up_slice = try up_t.subRows(0, chunk);
                        try proj.encodeOpt(enc, cup, try view(Projection.View, try low.subRows(from, chunk)), raw(Projection.View, hc.up.weight), raw(Projection.View, hc.up.scales), raw(Projection.View, hc.up.biases), try view(Projection.View, up_slice), 0, 0, true);
                        const norm_hc: Hc.View = .{ .buffer = normed_buf, .offset = normed_off + from * g.c.wide() * 2, .len = chunk * g.c.wide() * 2 };
                        try g.hc.?.encode(enc, .mix, .{ .rows = chunk }, &.{ try view(Hc.View, up_slice), norm_hc, try view(Hc.View, try mixed.subRows(from, chunk)) });
                    }
                    return true;
                }
            }
            try proj.encodeMlx4HcUpMix(enc, up_p, low_v, raw(Projection.View, hc.up.weight), raw(Projection.View, hc.up.scales), raw(Projection.View, hc.up.biases), norm_v, try view(Projection.View, mixed), @intCast(g.c.hidden), @intCast(g.c.streams), true);
            return true;
        }
        pub fn hcFused(g: *Self, hc: Model.Hc, h: Tensor, normed: Tensor, low: Tensor, mixed: Tensor, inject_out: ?Tensor, up_tmp: ?Tensor, eps: f32) !bool {
            const fast = if (g.bf16) |*f| f else return false;
            if (!hc.norm.prepared or h.rows == 0 or h.rows > projection_rows) return false;
            if ((h.offset & 7) != 0 or (normed.offset & 7) != 0 or (low.offset & 7) != 0 or (g.c.hidden & 3) != 0) return false;
            // Verify down/up/inject are supported before encoding hcNormFused so we never emit orphan work on false.
            var down_p = hc.down.params;
            down_p.rows = @intCast(h.rows);
            var up_p = hc.up.params;
            up_p.rows = @intCast(h.rows);
            var inj_bf16_ok = true;
            var inj_mlx4_ok = true;
            if (inject_out != null) {
                const iw = hc.inject orelse return error.Qwen4InjectionMissing;
                var inj_p = iw.params;
                inj_p.rows = @intCast(h.rows);
                inj_bf16_ok = Bf16.canHandle(inj_p, normed.offset);
                inj_mlx4_ok = inj_bf16_ok or (g.projection != null and Projection.Kernels.canFastMlx4(inj_p, try view(Projection.View, normed), raw(Projection.View, iw.weight), raw(Projection.View, iw.scales), raw(Projection.View, iw.biases)));
            }
            const bf16_ok = Bf16.canHandle(down_p, normed.offset) and Bf16.canHandle(up_p, low.offset) and inj_bf16_ok;
            const mlx4_ok = g.projection != null and
                @as(usize, @intCast(up_p.n)) == g.c.streams * g.c.hidden and
                inj_mlx4_ok and
                Projection.Kernels.canFastMlx4(down_p, try view(Projection.View, normed), raw(Projection.View, hc.down.weight), raw(Projection.View, hc.down.scales), raw(Projection.View, hc.down.biases)) and
                Projection.Kernels.canFastMlx4(up_p, try view(Projection.View, low), raw(Projection.View, hc.up.weight), raw(Projection.View, hc.up.scales), raw(Projection.View, hc.up.biases));
            if (!bf16_ok and !mlx4_ok) return false;
            const enc = try g.encoder();
            fast.hcNormFused(enc, h.rows, g.c.hidden, g.c.streams, eps, h.buffer, h.offset, hc.norm.buffer, normed.buffer, normed.offset);
            return g.hcFusedDispatch(hc, h.rows, normed.buffer, normed.offset, low, mixed, inject_out, up_tmp);
        }
        pub fn embedBroadcast(g: *Self, src: Tensor, dst: Tensor, hidden: usize, streams: usize) !bool {
            const fast = if (g.bf16) |*f| f else return false;
            if ((hidden & 7) != 0 or (src.offset & 15) != 0 or (dst.offset & 15) != 0 or src.rows == 0) return false;
            fast.embedBroadcast(try g.encoder(), src.buffer, src.offset, dst.buffer, dst.offset, src.rows, hidden, streams);
            return true;
        }
        pub fn hcWritebackNorm(g: *Self, h: Tensor, branch: Tensor, injection: Tensor, next_norm: Model.Norm, eps: f32) !bool {
            const fast = if (g.bf16) |*f| f else return false;
            const pn = g.pre_normed orelse return false;
            const pn_rows: usize = if (comptime @import("builtin").os.tag == .ios) 512 else 8192;
            if (!next_norm.prepared or h.rows == 0 or h.rows > pn_rows or (h.offset & 7) != 0 or (branch.offset & 7) != 0 or (g.c.hidden & 3) != 0) return false;
            fast.hcWritebackNorm(try g.encoder(), h.rows, g.c.hidden, g.c.streams, @intFromBool(g.rounding == .hf), eps, h.buffer, h.offset, branch.buffer, branch.offset, injection.buffer, injection.offset, next_norm.buffer, pn);
            return true;
        }
        pub fn hcFusedPreNormed(g: *Self, hc: Model.Hc, rows: usize, low: Tensor, mixed: Tensor, inject_out: ?Tensor, up_tmp: ?Tensor) !bool {
            if (g.bf16 == null) return false;
            const pn = g.pre_normed orelse return false;
            const pn_rows: usize = if (comptime @import("builtin").os.tag == .ios) 512 else 8192;
            if (rows == 0 or rows > pn_rows or rows > projection_rows or (low.offset & 7) != 0 or (g.c.hidden & 3) != 0) return false;
            return g.hcFusedDispatch(hc, rows, pn, 0, low, mixed, inject_out, up_tmp);
        }
        pub fn setTapPipe(g: *Self, pipe: ?M.Pipeline, mode: u32) void {
            g.tap_pipe = pipe;
            g.tap_mode = mode;
        }
        pub fn recordTap(g: *Self, h: Tensor, dst: M.Buffer, taps: usize, at: usize) !void {
            const pipe = g.tap_pipe orelse return error.Qwen4FeatureTaps;
            const TapArgs = extern struct { rows: u32, hidden: u32, streams: u32, taps: u32, at: u32, mode: u32 };
            const args: TapArgs = .{
                .rows = @intCast(h.rows),
                .hidden = @intCast(g.c.hidden),
                .streams = @intCast(g.c.streams),
                .taps = @intCast(taps),
                .at = @intCast(at),
                .mode = 0,
            };
            const enc = try g.encoder();
            enc.setPipeline(pipe);
            enc.setBuffer(h.buffer, h.offset, 0);
            enc.setBuffer(dst, 0, 1);
            enc.setBytes(std.mem.asBytes(&args), 2);
            enc.dispatchGroups(M.Size.of((g.c.hidden + 255) / 256, h.rows, 1), M.Size.of(256, 1, 1));
            enc.barrier();
        }
        pub fn argmax(g: *Self, logits: Tensor) !u32 {
            const fast = if (g.bf16) |*f| f else return error.Qwen4ProjectionShape;
            const out_buf = g.argmax_out orelse return error.Qwen4ProjectionShape;
            fast.argmax(try g.encoder(), logits.buffer, logits.offset, out_buf, logits.width);
            try g.submit();
            try g.backend.drain();
            return std.mem.readInt(u32, out_buf.contents()[0..4], .little);
        }
        pub fn prepareMtpExperts(g: *Self, a: std.mem.Allocator, list: []const Model.Expert) !MtpExperts {
            const Descs = @import("metal_bf16.zig").MtpExpertDesc;
            const descs = try a.alloc(Descs, list.len);
            defer a.free(descs);
            const ids = try a.alloc(M.objc.Id, list.len * 3);
            errdefer a.free(ids);
            for (list, 0..) |e, i| {
                descs[i] = .{
                    .gate = e.gate.weight.gpuAddress(),
                    .up = e.up.weight.gpuAddress(),
                    .down = e.down.weight.gpuAddress(),
                };
                ids[3 * i + 0] = e.gate.weight.id;
                ids[3 * i + 1] = e.up.weight.id;
                ids[3 * i + 2] = e.down.weight.id;
            }
            const buf = try g.backend.upload(std.mem.sliceAsBytes(descs));
            return .{ .descs = buf, .ids = ids };
        }
        pub fn deinitMtpExperts(g: *Self, a: std.mem.Allocator, m: MtpExperts) void {
            g.backend.release(m.descs);
            a.free(m.ids);
        }
        pub fn mtpExperts(g: *Self, m: *const MtpExperts, x: Tensor, logits: Tensor, shared_gate: Tensor, shared: Tensor, picks: Tensor, weights: Tensor, acts: Tensor, y: Tensor) !void {
            const fast = if (g.bf16) |*f| f else return error.Qwen4RoutedLayer;
            fast.mtpMoe(
                try g.encoder(),
                g.c.hidden,
                g.c.intermediate,
                g.c.experts,
                g.c.top_k,
                m.descs,
                m.ids,
                x.buffer,
                x.offset,
                logits.buffer,
                logits.offset,
                shared_gate.buffer,
                shared_gate.offset,
                shared.buffer,
                shared.offset,
                picks.buffer,
                picks.offset,
                weights.buffer,
                weights.offset,
                acts.buffer,
                acts.offset,
                y.buffer,
                y.offset,
            );
        }
        pub fn hcNorm(g: *Self, n: Model.Norm, x: Tensor, sums: Tensor, y: Tensor, eps: f32) !void {
            if (!n.prepared) return error.Qwen4NormNotPrepared;
            if (g.trace == null) if (g.bf16) |*fast| if ((x.offset & 7) == 0 and (y.offset & 7) == 0 and (g.c.hidden & 3) == 0) {
                fast.hcNormFused(try g.encoder(), x.rows, g.c.hidden, g.c.streams, eps, x.buffer, x.offset, n.buffer, y.buffer, y.offset);
                return;
            };
            var from: usize = 0;
            while (from < x.rows) : (from += 128) {
                const chunk = @min(@as(usize, 128), x.rows - from);
                const p: @import("hc_layout.zig").Call = .{ .rows = chunk, .eps = eps };
                try g.hc.?.encode(try g.encoder(), .sum, p, &.{ try view(Hc.View, try x.subRows(from, chunk)), try view(Hc.View, try sums.subRows(from, chunk)) });
                try g.hc.?.encode(try g.encoder(), .norm, p, &.{ try view(Hc.View, try x.subRows(from, chunk)), try view(Hc.View, try sums.subRows(from, chunk)), raw(Hc.View, n.buffer), try view(Hc.View, try y.subRows(from, chunk)) });
            }
        }
        pub fn hcActivation(g: *Self, x: Tensor, y: Tensor, streams: usize, injection: bool) !void {
            var from: usize = 0;
            while (from < x.rows) : (from += 128) {
                const n = @min(@as(usize, 128), x.rows - from);
                try g.activation.?.encode(try g.encoder(), .{ .rows = @intCast(n), .cols = @intCast(x.width), .streams = @intCast(streams), .injection = @intFromBool(injection) }, try view(Activation.View, try x.subRows(from, n)), try view(Activation.View, try y.subRows(from, n)));
            }
        }
        pub fn hcMix(g: *Self, up: Tensor, x: Tensor, y: Tensor, _: Tensor) !void {
            var from: usize = 0;
            while (from < x.rows) : (from += 128) {
                const chunk = @min(@as(usize, 128), x.rows - from);
                try g.hc.?.encode(try g.encoder(), .mix, .{ .rows = chunk }, &.{
                    try view(Hc.View, try up.subRows(from, chunk)),
                    try view(Hc.View, try x.subRows(from, chunk)),
                    try view(Hc.View, try y.subRows(from, chunk)),
                });
            }
        }
        pub fn writeback(g: *Self, x: Tensor, branch: Tensor, injection: Tensor, y: Tensor) !void {
            var from: usize = 0;
            while (from < x.rows) : (from += 128) {
                const n = @min(@as(usize, 128), x.rows - from);
                const p: core.hc_pointwise.Params = .{ .rows = @intCast(n), .hidden = @intCast(g.c.hidden), .streams = @intCast(g.c.streams), .op = .branch, .round_mid = g.rounding };
                try g.pointwise.?.encode(try g.encoder(), p, .{ try view(Pointwise.View, try x.subRows(from, n)), try view(Pointwise.View, try branch.subRows(from, n)), try view(Pointwise.View, try injection.subRows(from, n)), try view(Pointwise.View, try y.subRows(from, n)) });
            }
        }
        pub fn swiglu(g: *Self, gate: Tensor, up: Tensor, y: Tensor) !void {
            var from: usize = 0;
            while (from < gate.rows) : (from += 128) {
                const n = @min(@as(usize, 128), gate.rows - from);
                try g.hc.?.encode(try g.encoder(), .act, .{ .rows = n, .width = gate.width }, &.{ try view(Hc.View, try gate.subRows(from, n)), try view(Hc.View, try up.subRows(from, n)), try view(Hc.View, try y.subRows(from, n)) });
            }
        }
        fn stateView(comptime V: type, v: anytype) V {
            return .{ .buffer = v.buffer, .offset = v.offset, .len = v.len };
        }
        fn note(g: *Self, layer: usize, scope: []const u8, node: []const u8, v: anytype, rows: usize, width: usize, element: @import("node_trace.zig").Kind, first: usize) !void {
            const sink = g.trace orelse return;
            var key: [192]u8 = undefined;
            try sink.view(try @import("node_trace.zig").label(&key, layer, scope, node), v, rows, width, element, first);
        }
        pub fn delta(g: *Self, w: Model.Linear, state: anytype, layer: usize, x: Tensor, y: Tensor, _: Tensor) !void {
            const l = state.layout.layers[layer];
            const p: @import("cuda_gdn.zig").Params = .{ .rows = x.rows, .keys = g.c.key_heads, .values = g.c.value_heads, .eps = g.c.eps, .gate = if (g.c.gate == .silu) .silu else .sigmoid, .row_stride = 0, .weight_flags = @import("cuda_gdn.zig").weightFlags(w.conv_bf16, w.norm.mid_bf16) };
            try g.gdn.?.encodeLastOnly(try g.encoder(), p, .{
                try view(Gdn.View, x),                               stateView(Gdn.View, try state.current(l.conv)), stateView(Gdn.View, try state.current(l.recurrent)),
                raw(Gdn.View, w.conv),                               raw(Gdn.View, w.alog),                          raw(Gdn.View, w.dt),
                raw(Gdn.View, w.norm.buffer),                        try view(Gdn.View, y),                          stateView(Gdn.View, try state.rowSpan(l.conv)),
                stateView(Gdn.View, try state.rowSpan(l.recurrent)),
            }, g.last_state_only and x.rows > 1);
            if (g.trace != null) for (0..x.rows) |r| {
                const conv = try state.row(r, l.conv);
                const recurrent = try state.row(r, l.recurrent);
                try g.note(layer, "linear_attn", "conv_tail", conv, 1, conv.len / 2, .bf16, r);
                try g.note(layer, "linear_attn", "recurrent", recurrent, 1, recurrent.len / 4, .f32, r);
            };
        }
        pub fn indexed(g: *Self, scratch: *Scratch, w: Model.Indexed, state: anytype, layer: usize, x: Tensor, y: Tensor) !void {
            const k = &g.attention.?;
            const p: @import("cuda_attention.zig").Call = .{ .rows = x.rows, .start = state.base_pos, .capacity = state.layout.capacity, .eps = g.c.eps };
            const z = try @import("metal_attention.zig").sizes(k.geometry, p);
            const l = state.layout.layers[layer];
            var v: [18]Attention.View = undefined;
            v[0] = try view(Attention.View, x);
            v[1] = raw(Attention.View, w.qn.buffer);
            v[2] = raw(Attention.View, w.kn.buffer);
            v[3] = raw(Attention.View, w.iqn.buffer);
            v[4] = raw(Attention.View, w.ikn.buffer);
            v[5] = raw(Attention.View, g.rope.?);
            v[8] = stateView(Attention.View, try state.kv(l.key));
            v[9] = stateView(Attention.View, try state.kv(l.value));
            v[11] = stateView(Attention.View, try state.kv(l.index));
            v[12] = stateView(Attention.View, try state.kv(l.pooled));
            const mark = scratch.used;
            defer scratch.rewind(mark) catch unreachable;
            for ([_]usize{ 6, 7, 10, 13, 14, 15, 16, 17 }) |i| {
                const buffer = try scratch.take(1, (z.bytes[i] + 3) / 4, .f32);
                v[i] = try view(Attention.View, buffer);
            }
            const cache_pipe = if (g.bf16) |*f| f.qsaCachePipe() else null;
            const fuse_gate = g.trace == null and g.bf16 != null;
            const merge_pipe = if (fuse_gate) g.bf16.?.qsaMergePipe() else null;
            const gated_view: ?Attention.View = if (fuse_gate) try view(Attention.View, y) else null;
            if (state.vision) |*vis| {
                const plan = try @import("attention_plan.zig").Plan.init(k.geometry, p);
                var pos3_buf: [256 * 3]i32 = undefined;
                var bpos3_buf: [128 * 3]i32 = undefined;
                if (p.rows > 256 or plan.pool_count > 128) return error.Qwen4AttentionBuffer;
                for (0..p.rows) |r| pos3_buf[r * 3 ..][0..3].* = vis.atPos(p.start + r);
                for (0..plan.pool_count) |j| bpos3_buf[j * 3 ..][0..3].* = vis.atPos((plan.first_pool + j) * g.c.index_ratio);
                try k.encodeFastMrope(g.backend.commands.?, p, v, cache_pipe, merge_pipe, gated_view, @intFromBool(g.rounding == .hf), g.trace != null, .{ .pos3 = pos3_buf[0 .. p.rows * 3], .block_pos3 = bpos3_buf[0 .. plan.pool_count * 3] });
            } else {
                try k.encodeFast(g.backend.commands.?, p, v, cache_pipe, merge_pipe, gated_view, @intFromBool(g.rounding == .hf), g.trace != null);
            }
            if (g.trace != null) {
                try g.note(layer, "self_attn", "query", v[6], x.rows, g.c.heads * 256, .bf16, 0);
                try g.note(layer, "self_attn", "key", v[7], x.rows, g.c.kv_heads * 256, .bf16, 0);
                try g.note(layer, "self_attn", "index_query", v[10], x.rows, g.c.index_heads * g.c.index_dim, .bf16, 0);
                const plan = try @import("attention_plan.zig").Plan.init(k.geometry, p);
                for (0..plan.pool_count) |i| {
                    var pooled = v[12];
                    pooled.offset += (plan.first_pool + i) * g.c.index_dim * 2;
                    try g.note(layer, "self_attn", "pooled", pooled, 1, g.c.index_dim, .bf16, (plan.first_pool + i + 1) * g.c.index_ratio - 1);
                }
                for (0..x.rows) |r| if (plan.complete[r] > 0) {
                    var scores = v[13];
                    scores.offset += r * z.score_stride * 4;
                    try g.note(layer, "self_attn", "scores", scores, 1, @intCast(plan.complete[r]), .f32, r);
                };
                try g.note(layer, "self_attn", "parts_output", v[15], x.rows, g.c.heads * @import("metal_attention_source.zig").parts * 256, .f32, 0);
                try g.note(layer, "self_attn", "parts_stats", v[16], x.rows, g.c.heads * @import("metal_attention_source.zig").parts * 2, .f32, 0);
                try g.note(layer, "self_attn", "attention", v[17], x.rows, y.width, .bf16, 0);
                // No selection writes or IDS reads occur in this two-row dense range.
                var sparse: usize = 0;
                for (plan.sparse[0..p.rows]) |flag| sparse += @intFromBool(flag != 0);
                std.debug.print("QWEN4_SELECTION start={d} dense_rows={d} sparse_rows={d}\n", .{ p.start, p.rows - sparse, sparse });
            }
            if (!fuse_gate) {
                const pt: core.hc_pointwise.Params = .{ .rows = @intCast(x.rows), .hidden = @intCast(y.width), .streams = 1, .op = .output_gate, .round_mid = g.rounding, .gate_stride = @intCast(x.width), .gate_dim = 256 };
                try g.pointwise.?.encode(try g.encoder(), pt, .{ .{ .buffer = v[17].buffer, .offset = v[17].offset, .len = v[17].len }, try view(Pointwise.View, x), raw(Pointwise.View, w.qn.buffer), try view(Pointwise.View, y) });
            }
        }
        pub fn ple(g: *Self, _: *Scratch, w: Model.Ple, state: anytype, layer: usize, projections: Tensor, h: Tensor, gated: Tensor, normed: Tensor, cin: Tensor) !void {
            const l = state.layout.layers[layer];
            try g.lexical.?.encodeLastOnly(g.backend.commands.?, h.rows, .{
                try view(Ple.View, projections),               try view(Ple.View, h),      raw(Ple.View, w.key_norm.buffer), raw(Ple.View, w.query_norm.buffer), raw(Ple.View, w.conv_norm.buffer),
                try view(Ple.View, gated),                     try view(Ple.View, normed), try view(Ple.View, cin),          raw(Ple.View, w.conv),              stateView(Ple.View, try state.current(l.ple)),
                stateView(Ple.View, try state.rowSpan(l.ple)),
            }, l.ple.bytes, g.last_state_only);
        }
    };
}
