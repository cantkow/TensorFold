//! Qwen4 causal DFlash2 Metal drafter (`DFlash2DraftModel`) over the target's tapped hidden states.
const std = @import("std");
const cfg = @import("config.zig");
const df_cfg = @import("dflash2_config.zig");
const core = @import("core");
const wo = core.weight_only;

pub const source: []const u8 = @embedFile("../../../kernels/metal/qwen4/dflash2.metal");

pub fn Drafter(comptime E: type, comptime A: type, comptime L: type) type {
    const dr = L.drafter;
    const Cost = std.meta.Elem(@FieldType(dr.Facts, "window_costs"));
    const G = E.Gpu;
    const M = G.Metal;
    const Proj = core.weight_only_metal_adapter(wo, M);
    const Config = df_cfg.Config;
    const max_layers = df_cfg.max_layers;
    const max_block = df_cfg.max_block;
    const max_absorb = 128;
    const default_prior = [_]f64{ 0.88, 0.82, 0.78, 0.74, 0.70, 0.66, 0.62 };

    return struct {
        const Self = @This();
        const Conv = struct { base: M.Buffer, proj: M.Buffer };
        const LayerW = struct {
            in_norm: M.Buffer,
            post_norm: M.Buffer,
            q_norm: M.Buffer,
            k_norm: M.Buffer,
            q: M.Buffer,
            k: M.Buffer,
            v: M.Buffer,
            o: M.Buffer,
            gate: M.Buffer,
            up: M.Buffer,
            down: M.Buffer,
            attn_conv: Conv,
            mlp_conv: Conv,
        };
        const Lane = struct {
            k: [max_layers]M.Buffer = undefined,
            v: [max_layers]M.Buffer = undefined,
            end: u64 = 0,
            from: u64 = 0,
            held: [max_block]u32 = undefined,
            count: u32 = 0,
        };
        const Pipes = struct {
            norm: M.Pipeline,
            prep: M.Pipeline,
            attn: M.Pipeline,
            conv: M.Pipeline,
            silu: M.Pipeline,
            topk: M.Pipeline,
            walk: M.Pipeline,
            fn load(device: M.Device) !Pipes {
                const pool = M.objc.Pool.push();
                defer pool.pop();
                const lib = try M.Library.fromSource(device, source, M.CompileOptions.mlx());
                defer lib.deinit();
                const names = .{ "q4_df_norm", "q4_df_prep", "q4_df_attn", "q4_df_conv", "q4_df_silu", "q4_df_topk", "q4_df_walk" };
                var ps: [names.len]M.Pipeline = undefined;
                var made: usize = 0;
                errdefer for (ps[0..made]) |p| p.deinit();
                inline for (names, 0..) |name, i| {
                    ps[i] = try M.Pipeline.init(device, lib, name, false);
                    made += 1;
                }
                return .{ .norm = ps[0], .prep = ps[1], .attn = ps[2], .conv = ps[3], .silu = ps[4], .topk = ps[5], .walk = ps[6] };
            }
            fn deinit(p: *Pipes) void {
                inline for (.{ "walk", "topk", "silu", "conv", "attn", "prep", "norm" }) |f| @field(p, f).deinit();
            }
        };

        a: std.mem.Allocator,
        e: *E,
        adapter: *A,
        c: Config,
        pipes: Pipes,
        allocs: std.ArrayList(M.Buffer) = .empty,
        fc: M.Buffer = undefined,
        hidden_norm: M.Buffer = undefined,
        norm: M.Buffer = undefined,
        hproj: M.Buffer = undefined,
        pred: M.Buffer = undefined,
        succ: M.Buffer = undefined,
        layers: [max_layers]LayerW = undefined,
        mask_embed: []u16 = &.{},
        lanes: []Lane = &.{},
        costs: [max_block]Cost = undefined,
        step_ms: f64 = 0.3,
        w_tap: M.Buffer = undefined,
        w_fcx: M.Buffer = undefined,
        w_hctx: M.Buffer = undefined,
        w_resid: M.Buffer = undefined,
        w_x: M.Buffer = undefined,
        w_dyn: M.Buffer = undefined,
        w_xc: M.Buffer = undefined,
        w_q_in: M.Buffer = undefined,
        w_k_in: M.Buffer = undefined,
        w_v_in: M.Buffer = undefined,
        w_q: M.Buffer = undefined,
        w_attn: M.Buffer = undefined,
        w_y: M.Buffer = undefined,
        w_yc: M.Buffer = undefined,
        w_gate: M.Buffer = undefined,
        w_up: M.Buffer = undefined,
        w_act: M.Buffer = undefined,
        w_logits: M.Buffer = undefined,
        w_hid: M.Buffer = undefined,
        w_tv: M.Buffer = undefined,
        w_ti: M.Buffer = undefined,
        w_uv: M.Buffer = undefined,
        w_ui: M.Buffer = undefined,
        w_seq: M.Buffer = undefined,
        problem: cfg.Problem = .{},

        fn uploadTensor(d: *Self, ck: *core.checkpoint.Checkpoint, name: []const u8, why: *cfg.Problem) !M.Buffer {
            const t = ck.get(name) catch return why.reject(name);
            if (t.dtype != .bf16) return why.reject(name);
            const buf = try d.e.backend.upload(t.bytes);
            errdefer d.e.backend.release(buf);
            try d.allocs.append(d.a, buf);
            return buf;
        }

        fn allocBuf(d: *Self, nbytes: usize) !M.Buffer {
            const buf = try d.e.backend.allocate(nbytes);
            errdefer d.e.backend.release(buf);
            try d.allocs.append(d.a, buf);
            return buf;
        }

        pub fn load(a: std.mem.Allocator, io: std.Io, dir: []const u8, e: *E, adapter: *A, budget: u64, why: *cfg.Problem) !*Self {
            const c = try Config.parse(a, io, dir, &e.c, why);
            var ck = core.checkpoint.Checkpoint.openModel(a, io, dir) catch return why.reject("drafter model.safetensors");
            defer ck.close();
            if (budget < (900 << 20)) return error.Qwen4PathDoesNotFit;
            const d = try a.create(Self);
            errdefer a.destroy(d);
            d.* = .{ .a = a, .e = e, .adapter = adapter, .c = c, .pipes = try Pipes.load(e.backend.device) };
            errdefer d.deinitDrained();
            d.fc = try d.uploadTensor(&ck, "fc.weight", why);
            d.hidden_norm = try d.uploadTensor(&ck, "hidden_norm.weight", why);
            d.norm = try d.uploadTensor(&ck, "norm.weight", why);
            d.hproj = try d.uploadTensor(&ck, "candidate_selector.hidden_projection.weight", why);
            d.pred = try d.uploadTensor(&ck, "candidate_selector.predecessor_codebook", why);
            d.succ = try d.uploadTensor(&ck, "candidate_selector.successor_codebook", why);
            var nb: [128]u8 = undefined;
            for (0..c.layers) |i| {
                const lw = &d.layers[i];
                const up = struct {
                    fn f(s: *Self, k: *core.checkpoint.Checkpoint, b: []u8, idx: usize, suf: []const u8, w: *cfg.Problem) !M.Buffer {
                        return s.uploadTensor(k, try std.fmt.bufPrint(b, "layers.{d}.{s}", .{ idx, suf }), w);
                    }
                }.f;
                lw.* = .{
                    .in_norm = try up(d, &ck, &nb, i, "input_layernorm.weight", why),
                    .post_norm = try up(d, &ck, &nb, i, "post_attention_layernorm.weight", why),
                    .q_norm = try up(d, &ck, &nb, i, "self_attn.q_norm.weight", why),
                    .k_norm = try up(d, &ck, &nb, i, "self_attn.k_norm.weight", why),
                    .q = try up(d, &ck, &nb, i, "self_attn.q_proj.weight", why),
                    .k = try up(d, &ck, &nb, i, "self_attn.k_proj.weight", why),
                    .v = try up(d, &ck, &nb, i, "self_attn.v_proj.weight", why),
                    .o = try up(d, &ck, &nb, i, "self_attn.o_proj.weight", why),
                    .gate = try up(d, &ck, &nb, i, "mlp.gate_proj.weight", why),
                    .up = try up(d, &ck, &nb, i, "mlp.up_proj.weight", why),
                    .down = try up(d, &ck, &nb, i, "mlp.down_proj.weight", why),
                    .attn_conv = .{ .base = try up(d, &ck, &nb, i, "attention_conv.base_kernel", why), .proj = try up(d, &ck, &nb, i, "attention_conv.kernel_projection.weight", why) },
                    .mlp_conv = .{ .base = try up(d, &ck, &nb, i, "mlp_conv.base_kernel", why), .proj = try up(d, &ck, &nb, i, "mlp_conv.kernel_projection.weight", why) },
                };
            }
            d.mask_embed = try a.alloc(u16, c.hidden);
            try e.model.weights.lookup(e.model.embedding, c.mask, d.mask_embed, &d.problem);
            const h: usize = c.hidden;
            const qw: usize = c.heads * 128;
            const kvw: usize = c.kv_heads * 128;
            const groups: usize = h / c.group;
            const chunks: usize = (c.vocab + 2047) / 2048;
            const slots: usize = c.block - 1;
            d.w_tap = try d.allocBuf(max_absorb * c.tap_count * h * 2);
            d.w_fcx = try d.allocBuf(max_absorb * h * 2);
            d.w_hctx = try d.allocBuf(max_absorb * h * 2);
            d.w_resid = try d.allocBuf(c.block * h * 2);
            d.w_x = try d.allocBuf(c.block * h * 2);
            d.w_dyn = try d.allocBuf(c.block * 4 * groups * 2);
            d.w_xc = try d.allocBuf(c.block * h * 2);
            d.w_q_in = try d.allocBuf(c.block * qw * 2);
            d.w_k_in = try d.allocBuf(max_absorb * kvw * 2);
            d.w_v_in = try d.allocBuf(max_absorb * kvw * 2);
            d.w_q = try d.allocBuf(c.block * qw * 2);
            d.w_attn = try d.allocBuf(c.block * qw * 2);
            d.w_y = try d.allocBuf(c.block * h * 2);
            d.w_yc = try d.allocBuf(c.block * h * 2);
            d.w_gate = try d.allocBuf(c.block * c.inter * 2);
            d.w_up = try d.allocBuf(c.block * c.inter * 2);
            d.w_act = try d.allocBuf(c.block * c.inter * 2);
            d.w_logits = try d.allocBuf(slots * c.vocab * 2);
            d.w_hid = try d.allocBuf(slots * c.rank * 2);
            d.w_tv = try d.allocBuf(slots * chunks * c.top_k * 4);
            d.w_ti = try d.allocBuf(slots * chunks * c.top_k * 4);
            d.w_uv = try d.allocBuf(slots * c.top_k * 4);
            d.w_ui = try d.allocBuf(slots * c.top_k * 4);
            d.w_seq = try d.allocBuf(16 * 4);

            const kv_bytes = @as(usize, c.ring()) * kvw * 2;
            d.lanes = try a.alloc(Lane, e.slots.len);
            for (d.lanes) |*l| {
                l.* = .{};
                for (0..c.layers) |i| {
                    l.k[i] = try d.allocBuf(kv_bytes);
                    l.v[i] = try d.allocBuf(kv_bytes);
                }
            }
            e.absorb_rows = max_absorb;
            try d.warm(io);
            return d;
        }

        fn warm(d: *Self, io: std.Io) !void {
            const c = &d.c;
            const slot = try d.e.lease();
            defer d.e.release(slot) catch {};
            const toks = [max_block]u32{ 40, 279, 1024, 3821, 7912, 15200, 31000, 50000 };
            for (0..3) |_| {
                try slot.state.reset();
                try d.e.forward(&.{.{ .state = &slot.state, .tokens = toks[0..c.block] }}, E.NoDraw{}, &d.problem);
                try d.e.backend.drain();
            }
            for (1..c.block + 1) |w| {
                try slot.state.reset();
                try d.e.backend.drain();
                const t0 = std.Io.Timestamp.now(io, .awake).nanoseconds;
                try d.e.forward(&.{.{ .state = &slot.state, .tokens = toks[0..w] }}, E.NoDraw{}, &d.problem);
                try d.e.backend.drain();
                const ms = @as(f64, @floatFromInt(std.Io.Timestamp.now(io, .awake).nanoseconds - t0)) / 1e6;
                d.costs[w - 1] = .{ .width = @intCast(w), .ms = ms };
            }
            try slot.state.reset();
            try d.e.backend.drain();
            const embed_row = try d.a.alloc(u16, c.hidden);
            defer d.a.free(embed_row);
            var block_ms: f64 = 2.0;
            for (0..3) |run| {
                const t0 = std.Io.Timestamp.now(io, .awake).nanoseconds;
                try d.runBlock(&d.lanes[0], 1, 0, embed_row);
                const ms = @as(f64, @floatFromInt(std.Io.Timestamp.now(io, .awake).nanoseconds - t0)) / 1e6;
                if (run == 2) block_ms = ms;
            }
            d.step_ms = block_ms / @as(f64, @floatFromInt(c.block - 1));
            std.log.info("Qwen4 DFlash2: block={d} draft={d:.2}ms window(1={d:.1}ms, 4={d:.1}ms, {d}={d:.1}ms)", .{
                c.block, block_ms, d.costs[0].ms, d.costs[@min(3, c.block - 1)].ms, c.block, d.costs[c.block - 1].ms,
            });
        }

        pub fn deinitDrained(d: *Self) void {
            if (d.lanes.len > 0) d.a.free(d.lanes);
            if (d.mask_embed.len > 0) d.a.free(d.mask_embed);
            for (d.allocs.items) |buf| d.e.backend.release(buf);
            d.allocs.deinit(d.a);
            d.pipes.deinit();
            d.a.destroy(d);
        }

        pub fn drafter(d: *Self) dr.Drafter {
            return .{ .kind = "Qwen4 DFlash2", .ptr = d, .vtable = &vtable };
        }
        const vtable: dr.Drafter.VTable = .{ .taps = tapsFn, .facts = factsFn, .open = openFn, .absorb = absorbFn, .hold = holdFn, .held = heldFn, .release = releaseFn };

        fn self(p: *anyopaque) *Self {
            return @ptrCast(@alignCast(p));
        }
        fn tapsFn(p: *anyopaque) []const u32 {
            const d = self(p);
            return d.c.taps[0..d.c.tap_count];
        }
        fn laneBytes(d: *const Self) usize {
            return @as(usize, d.c.layers) * 2 * d.c.ring() * d.c.kv_heads * 128 * 2;
        }
        fn factsFn(p: *anyopaque) dr.Facts {
            const d = self(p);
            return .{
                .depth = d.c.block - 1,
                .step_ms = d.step_ms,
                .fixed_block = true,
                .prior = &default_prior,
                .plain_guard = true,
                .shared_heads = false,
                .stream_bytes = d.laneBytes(),
                .window_costs = d.costs[0..d.c.block],
            };
        }
        fn laneOf(d: *Self, s: *L.Stream) !struct { lane: *Lane, slot: *E.Slot } {
            const slot = (try d.adapter.find(s)).slot orelse return error.Qwen4ForeignStream;
            const i = (@intFromPtr(slot) - @intFromPtr(d.e.slots.ptr)) / @sizeOf(E.Slot);
            return .{ .lane = &d.lanes[i], .slot = slot };
        }
        fn openFn(p: *anyopaque, s: *L.Stream) !void {
            const x = try self(p).laneOf(s);
            x.lane.end = 0;
            x.lane.from = 0;
            x.lane.count = 0;
        }
        fn releaseFn(_: *anyopaque, _: *L.Stream) void {}

        fn proj(d: *Self, enc: M.ComputeEncoder, w: M.Buffer, x_buf: M.Buffer, x_off: usize, y_buf: M.Buffer, rows: usize, n: usize, k: usize, barrier: bool) !void {
            const p: wo.Params = .{ .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k), .format = .bf16, .group = 64, .scale_kind = .bf16 };
            const dummy: Proj.View = .{ .buffer = d.e.weights.dummy, .len = d.e.weights.dummy.length() };
            try d.e.gpu.projection.?.encodeOpt(enc, p, .{ .buffer = x_buf, .offset = x_off, .len = rows * k * 2 }, .{ .buffer = w, .len = w.length() }, dummy, dummy, .{ .buffer = y_buf, .len = rows * n * 2 }, 0, 0, barrier);
        }

        fn normOp(d: *Self, enc: M.ComputeEncoder, resid: M.Buffer, y: M.Buffer, w: M.Buffer, out: M.Buffer, rows: usize, add: bool) void {
            const args = extern struct { rows: u32, width: u32, add: u32, eps: f32 }{ .rows = @intCast(rows), .width = d.c.hidden, .add = @intFromBool(add), .eps = d.c.eps };
            enc.setPipeline(d.pipes.norm);
            enc.setBuffer(resid, 0, 0);
            enc.setBuffer(y, 0, 1);
            enc.setBuffer(w, 0, 2);
            enc.setBuffer(out, 0, 3);
            enc.setBytes(std.mem.asBytes(&args), 4);
            enc.dispatchGroups(M.Size.of(rows, 1, 1), M.Size.of(256, 1, 1));
            enc.barrier();
        }

        fn convOp(d: *Self, enc: M.ComputeEncoder, x: M.Buffer, base: M.Buffer, y: M.Buffer, rows: usize, side: u32) void {
            const args = extern struct { rows: u32, width: u32, block: u32, groups: u32, side: u32 }{ .rows = @intCast(rows), .width = d.c.hidden, .block = d.c.block, .groups = d.c.hidden / d.c.group, .side = side };
            enc.setPipeline(d.pipes.conv);
            enc.setBuffer(x, 0, 0);
            enc.setBuffer(d.w_dyn, 0, 1);
            enc.setBuffer(base, 0, 2);
            enc.setBuffer(y, 0, 3);
            enc.setBytes(std.mem.asBytes(&args), 4);
            enc.dispatchThreads(M.Size.of(d.c.hidden, rows, 1), M.Size.of(256, 1, 1));
            enc.barrier();
        }

        fn absorbFn(p: *anyopaque, items: []const dr.Absorb) !void {
            const d = self(p);
            const c = &d.c;
            const tap_row_bytes: usize = c.tap_count * c.hidden * 2;
            const kvw: usize = c.kv_heads * 128;
            for (items) |it| {
                if (!it.stream.drafts) continue;
                if (it.rows != null) return error.Qwen4TreeUnsupported;
                const x = try d.laneOf(it.stream);
                const n: usize = it.features.rows;
                if (n == 0) continue;
                if (it.start > x.lane.end) x.lane.from = it.start;
                const keep_from: u64 = if (it.prompt) @max(it.start, it.stream.prompt_len -| (c.window + c.block)) else it.start;
                var at: u64 = keep_from;
                const end = it.start + n;
                while (at < end) {
                    const take: usize = @intCast(@min(max_absorb, end - at));
                    try d.e.gpu.begin();
                    errdefer d.e.gpu.discard();
                    for (0..take) |r| {
                        const ring_idx = try d.e.tapRow(x.slot, @intCast(at + r));
                        try d.e.backend.copy(d.w_tap, r * tap_row_bytes, x.slot.tap_rows.?, ring_idx * tap_row_bytes, tap_row_bytes);
                    }
                    const enc = try d.e.backend.commands.?.encoder();
                    try d.proj(enc, d.fc, d.w_tap, 0, d.w_fcx, take, c.hidden, c.tap_count * c.hidden, true);
                    d.normOp(enc, d.w_fcx, d.w_fcx, d.hidden_norm, d.w_hctx, take, false);
                    for (0..c.layers) |i| {
                        const lw = &d.layers[i];
                        try d.proj(enc, lw.k, d.w_hctx, 0, d.w_k_in, take, kvw, c.hidden, false);
                        try d.proj(enc, lw.v, d.w_hctx, 0, d.w_v_in, take, kvw, c.hidden, false);
                        enc.barrier();
                        const pa = extern struct { rows: u32, heads: u32, kv_heads: u32, pos0: u32, ring: u32, eps: f32, theta: f32 }{
                            .rows = @intCast(take),
                            .heads = 0,
                            .kv_heads = c.kv_heads,
                            .pos0 = @intCast(at),
                            .ring = c.ring(),
                            .eps = c.eps,
                            .theta = c.theta,
                        };
                        enc.setPipeline(d.pipes.prep);
                        enc.setBuffer(d.w_q_in, 0, 0);
                        enc.setBuffer(d.w_k_in, 0, 1);
                        enc.setBuffer(d.w_v_in, 0, 2);
                        enc.setBuffer(lw.q_norm, 0, 3);
                        enc.setBuffer(lw.k_norm, 0, 4);
                        enc.setBuffer(d.w_q, 0, 5);
                        enc.setBuffer(x.lane.k[i], 0, 6);
                        enc.setBuffer(x.lane.v[i], 0, 7);
                        enc.setBytes(std.mem.asBytes(&pa), 8);
                        enc.dispatchGroups(M.Size.of(c.kv_heads, take, 1), M.Size.of(32, 1, 1));
                        enc.barrier();
                    }
                    try d.e.gpu.submit();
                    at += take;
                }
                x.lane.end = end;
                x.lane.count = 0;
            }
        }

        fn runBlock(d: *Self, lane: *Lane, pending: u32, anchor: u64, embed_row: []u16) !void {
            const c = &d.c;
            const rows: usize = c.block;
            const slots: usize = c.block - 1;
            const h: usize = c.hidden;
            const qw: usize = c.heads * 128;
            const kvw: usize = c.kv_heads * 128;
            const groups: usize = h / c.group;
            const chunks: usize = (c.vocab + 2047) / 2048;
            try d.e.model.weights.lookup(d.e.model.embedding, pending, embed_row, &d.problem);
            const dst = d.w_resid.contents();
            @memcpy(dst[0 .. h * 2], std.mem.sliceAsBytes(embed_row));
            for (1..rows) |r| @memcpy(dst[r * h * 2 ..][0 .. h * 2], std.mem.sliceAsBytes(d.mask_embed));
            std.mem.writeInt(u32, d.w_seq.contents()[0..4], pending, .little);

            try d.e.gpu.begin();
            errdefer d.e.gpu.discard();
            const enc = try d.e.backend.commands.?.encoder();
            for (0..c.layers) |i| {
                const lw = &d.layers[i];
                d.normOp(enc, d.w_resid, d.w_yc, lw.in_norm, d.w_x, rows, i > 0);
                try d.proj(enc, lw.attn_conv.proj, d.w_x, 0, d.w_dyn, rows, 4 * groups, h, true);
                d.convOp(enc, d.w_x, lw.attn_conv.base, d.w_xc, rows, 0);
                try d.proj(enc, lw.q, d.w_xc, 0, d.w_q_in, rows, qw, h, false);
                try d.proj(enc, lw.k, d.w_xc, 0, d.w_k_in, rows, kvw, h, false);
                try d.proj(enc, lw.v, d.w_xc, 0, d.w_v_in, rows, kvw, h, false);
                enc.barrier();
                const pa = extern struct { rows: u32, heads: u32, kv_heads: u32, pos0: u32, ring: u32, eps: f32, theta: f32 }{
                    .rows = @intCast(rows),
                    .heads = c.heads,
                    .kv_heads = c.kv_heads,
                    .pos0 = @intCast(anchor),
                    .ring = c.ring(),
                    .eps = c.eps,
                    .theta = c.theta,
                };
                enc.setPipeline(d.pipes.prep);
                enc.setBuffer(d.w_q_in, 0, 0);
                enc.setBuffer(d.w_k_in, 0, 1);
                enc.setBuffer(d.w_v_in, 0, 2);
                enc.setBuffer(lw.q_norm, 0, 3);
                enc.setBuffer(lw.k_norm, 0, 4);
                enc.setBuffer(d.w_q, 0, 5);
                enc.setBuffer(lane.k[i], 0, 6);
                enc.setBuffer(lane.v[i], 0, 7);
                enc.setBytes(std.mem.asBytes(&pa), 8);
                enc.dispatchGroups(M.Size.of(c.heads + c.kv_heads, rows, 1), M.Size.of(32, 1, 1));
                enc.barrier();
                const aa = extern struct { rows: u32, heads: u32, kv_heads: u32, pos0: u32, from_pos: u32, window: u32, ring: u32, causal: u32, scale: f32 }{
                    .rows = @intCast(rows),
                    .heads = c.heads,
                    .kv_heads = c.kv_heads,
                    .pos0 = @intCast(anchor),
                    .from_pos = @intCast(lane.from),
                    .window = c.window,
                    .ring = c.ring(),
                    .causal = @intFromBool(c.causal),
                    .scale = 1.0 / @sqrt(128.0),
                };
                enc.setPipeline(d.pipes.attn);
                enc.setBuffer(d.w_q, 0, 0);
                enc.setBuffer(lane.k[i], 0, 1);
                enc.setBuffer(lane.v[i], 0, 2);
                enc.setBuffer(d.w_attn, 0, 3);
                enc.setBytes(std.mem.asBytes(&aa), 4);
                enc.dispatchGroups(M.Size.of(c.heads, rows, 1), M.Size.of(128, 1, 1));
                enc.barrier();
                try d.proj(enc, lw.o, d.w_attn, 0, d.w_y, rows, h, qw, true);
                d.convOp(enc, d.w_y, lw.attn_conv.base, d.w_yc, rows, 1);
                d.normOp(enc, d.w_resid, d.w_yc, lw.post_norm, d.w_x, rows, true);
                try d.proj(enc, lw.mlp_conv.proj, d.w_x, 0, d.w_dyn, rows, 4 * groups, h, true);
                d.convOp(enc, d.w_x, lw.mlp_conv.base, d.w_xc, rows, 0);
                try d.proj(enc, lw.gate, d.w_xc, 0, d.w_gate, rows, c.inter, h, false);
                try d.proj(enc, lw.up, d.w_xc, 0, d.w_up, rows, c.inter, h, false);
                enc.barrier();
                const sa = extern struct { rows: u32, width: u32 }{ .rows = @intCast(rows), .width = c.inter };
                enc.setPipeline(d.pipes.silu);
                enc.setBuffer(d.w_gate, 0, 0);
                enc.setBuffer(d.w_up, 0, 1);
                enc.setBuffer(d.w_act, 0, 2);
                enc.setBytes(std.mem.asBytes(&sa), 3);
                enc.dispatchThreads(M.Size.of(c.inter, rows, 1), M.Size.of(256, 1, 1));
                enc.barrier();
                try d.proj(enc, lw.down, d.w_act, 0, d.w_y, rows, h, c.inter, true);
                d.convOp(enc, d.w_y, lw.mlp_conv.base, d.w_yc, rows, 1);
            }
            d.normOp(enc, d.w_resid, d.w_yc, d.norm, d.w_x, rows, true);
            try d.proj(enc, d.e.model.head.weight, d.w_x, h * 2, d.w_logits, slots, c.vocab, h, false);
            try d.proj(enc, d.hproj, d.w_x, h * 2, d.w_hid, slots, c.rank, h, false);
            enc.barrier();
            const t1 = extern struct { n: u32, stride: u32, chunks: u32, top_k: u32, from_ids: u32 }{ .n = c.vocab, .stride = c.vocab, .chunks = @intCast(chunks), .top_k = c.top_k, .from_ids = 0 };
            enc.setPipeline(d.pipes.topk);
            enc.setBuffer(d.w_logits, 0, 0);
            enc.setBuffer(d.w_tv, 0, 1);
            enc.setBuffer(d.w_ti, 0, 2);
            enc.setBuffer(d.w_tv, 0, 3);
            enc.setBuffer(d.w_ti, 0, 4);
            enc.setBytes(std.mem.asBytes(&t1), 5);
            enc.dispatchGroups(M.Size.of(chunks, slots, 1), M.Size.of(256, 1, 1));
            enc.barrier();
            const t2 = extern struct { n: u32, stride: u32, chunks: u32, top_k: u32, from_ids: u32 }{ .n = @intCast(chunks * c.top_k), .stride = @intCast(chunks * c.top_k), .chunks = 1, .top_k = c.top_k, .from_ids = 1 };
            enc.setPipeline(d.pipes.topk);
            enc.setBuffer(d.w_logits, 0, 0);
            enc.setBuffer(d.w_tv, 0, 1);
            enc.setBuffer(d.w_ti, 0, 2);
            enc.setBuffer(d.w_uv, 0, 3);
            enc.setBuffer(d.w_ui, 0, 4);
            enc.setBytes(std.mem.asBytes(&t2), 5);
            enc.dispatchGroups(M.Size.of(1, slots, 1), M.Size.of(256, 1, 1));
            enc.barrier();
            const wa = extern struct { slots: u32, rank: u32, top_k: u32, vocab: u32 }{ .slots = @intCast(slots), .rank = c.rank, .top_k = c.top_k, .vocab = c.vocab };
            enc.setPipeline(d.pipes.walk);
            enc.setBuffer(d.w_uv, 0, 0);
            enc.setBuffer(d.w_ui, 0, 1);
            enc.setBuffer(d.w_hid, 0, 2);
            enc.setBuffer(d.pred, 0, 3);
            enc.setBuffer(d.succ, 0, 4);
            enc.setBuffer(d.w_seq, 0, 5);
            enc.setBytes(std.mem.asBytes(&wa), 6);
            enc.dispatchGroups(M.Size.of(1, 1, 1), M.Size.of(c.rank, 1, 1));
            enc.barrier();
            try d.e.gpu.submit();
            try d.e.backend.drain();
        }

        fn holdFn(p: *anyopaque, items: []const dr.Hold) !void {
            const d = self(p);
            const c = &d.c;
            const embed_row = try d.a.alloc(u16, c.hidden);
            defer d.a.free(embed_row);
            for (items) |it| {
                const x = try d.laneOf(it.stream);
                const depth = @min(it.depth, c.block - 1);
                if (depth == 0 or it.position == 0) return error.Qwen4DraftDepth;
                const anchor = it.position - 1;
                if (x.lane.end != anchor) return error.Qwen4DraftRowGap;
                try d.runBlock(x.lane, it.pending, anchor, embed_row);
                const seq_raw = d.w_seq.contents();
                for (0..depth) |j| {
                    const tok = std.mem.readInt(u32, seq_raw[(1 + j) * 4 ..][0..4], .little);
                    if (tok >= c.vocab) return error.Qwen4DraftNonfinite;
                    x.lane.held[j] = tok;
                }
                x.lane.count = depth;
            }
        }

        fn heldFn(p: *anyopaque, streams: []const *L.Stream, out: []const []u32) !void {
            const d = self(p);
            for (streams, out) |s, o| {
                const x = try d.laneOf(s);
                if (o.len > x.lane.count) return error.Qwen4FewerDrafts;
                @memcpy(o, x.lane.held[0..o.len]);
            }
        }
    };
}
