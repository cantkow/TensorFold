//! Qwen4 external DFlash2 drafter on Metal (sliding GQA + fused conv/norm + parallel radix top-k + selector).
const std = @import("std");
const cfg = @import("config.zig");
const dc = @import("dflash2_config.zig");
const dw = @import("dflash2_weights.zig");
const core = @import("core");
const wo = core.weight_only;
const ck = core.checkpoint;

pub const source: []const u8 = @embedFile("../../../kernels/metal/qwen4/dflash2.metal");

const absorb_rows: usize = 16;
const q8_head_chunks: u32 = 240;
const nax_head_chunks: u32 = 320;
const max_head_chunks: u32 = 320;

const kernel_names = [_][:0]const u8{
    "qwen4_df_tap",  "qwen4_df_norm", "qwen4_df_conv_norm", "qwen4_df_norm16",  "qwen4_df_prep",
    "qwen4_df_conv", "qwen4_df_attn", "qwen4_df_attn_2h2r", "qwen4_df_topk_p2", "qwen4_df_walk",
};
const Kernel = enum { tap, norm, conv_norm, norm16, prep, conv, attn, attn_2h2r, topk_p2, walk };

const fields = [_][]const u8{
    "tap_in", "fcx",  "hctx", "kv",  "resid", "x",  "xc", "dyn", "qkv",
    "q",      "attn", "y",    "act", "hid",   "tv", "ti", "uv",  "ui",
    "seq",    "xh",
};

const NormArgs = extern struct { rows: u32, width: u32, eps: f32, add: u32 };
const ConvNormArgs = extern struct { rows: u32, width: u32, block: u32, groups: u32, taps: u32, eps: f32 };
const PrepArgs = extern struct { rows: u32, heads: u32, kv_heads: u32, pos0: u32, stride: u32, q_off: u32, k_off: u32, v_off: u32, ring: u32, eps: f32 };
const ConvArgs = extern struct { rows: u32, width: u32, block: u32, groups: u32, side: u32, taps: u32 };
const AttnArgs = extern struct { rows: u32, pos0: u32, heads: u32, kv_heads: u32, hi: u32, window: u32, ring: u32, floor: u32, causal: u32, scale: f32 };
const TopkP2Args = extern struct { rows: u32, n: u32, k: u32 };
const WalkArgs = extern struct { slots: u32, rank: u32, top: u32, stride: u32, vocab: u32 };
const default_prior = [_]f64{ 0.85, 0.80, 0.74, 0.68, 0.62, 0.56, 0.50, 0.44, 0.38, 0.32, 0.26, 0.22, 0.18, 0.14, 0.10 };

pub fn Drafter(comptime E: type, comptime A: type, comptime L: type) type {
    const dr = L.drafter;
    const M = E.Gpu.Metal;
    const Weights = dw.Weights(E.Storage, M);
    const Lane = struct {
        k: [dc.max_layers]M.Buffer = undefined,
        v: [dc.max_layers]M.Buffer = undefined,
        from: u64 = 0,
        end: u64 = 0,
        held: [dc.max_block]u32 = @splat(0),
        probs: [dc.max_block]f32 = @splat(0),
        held_len: u32 = 0,
    };
    return struct {
        const Self = @This();
        a: std.mem.Allocator,
        e: *E,
        adapter: *A,
        c: dc.Config,
        w: Weights = undefined,
        w_ready: bool = false,
        mask_embed_f32: []f32,
        tmp_embed: []u16,
        pipes: [kernel_names.len]M.Pipeline = undefined,
        pipes_made: usize = 0,
        s: [fields.len]M.Buffer = undefined,
        s_made: usize = 0,
        lanes: []Lane = &.{},
        lanes_made: usize = 0,
        step_ms: f64 = 0.5,
        window_costs: [dc.max_block]L.config.Cost = undefined,
        window_costs_len: usize = 0,
        problem: cfg.Problem = .{},

        pub fn load(a: std.mem.Allocator, io: std.Io, e: *E, adapter: *A, dir: []const u8, budget: u64, why: *cfg.Problem) !*Self {
            if (e.gpu.bf16 == null) return why.reject("Qwen4 DFlash2 requires Metal BF16 kernels");
            const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
            defer a.free(cfg_path);
            const cfg_text = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(1 << 20)) catch
                return why.reject("DFlash2 config.json could not be read");
            defer a.free(cfg_text);
            const c = dc.parse(a, cfg_text, &e.c) catch |err|
                return why.reject(switch (err) {
                    error.DraftForAnotherTarget => "DFlash2 checkpoint targets another model geometry",
                    else => "DFlash2 config.json is unsupported for Qwen4",
                });

            if (c.depth() > 7 or c.topk > 16) return why.reject("DFlash2 fused head+topk requires depth <= 7 and topk <= 16");
            var model_ck = ck.Checkpoint.openModel(a, io, dir) catch return why.reject("DFlash2 safetensors failed to open");
            defer model_ck.close();
            if (try estimateBytes(&c, e.slots.len) > budget) return error.Qwen4PathDoesNotFit;

            const d = try a.create(Self);
            d.* = .{
                .a = a,
                .e = e,
                .adapter = adapter,
                .c = c,
                .mask_embed_f32 = &.{},
                .tmp_embed = &.{},
            };
            errdefer d.deinitDrained();
            d.mask_embed_f32 = try a.alloc(f32, c.hidden);
            d.tmp_embed = try a.alloc(u16, c.hidden);

            try e.model.weights.lookup(e.model.embedding, c.mask, d.tmp_embed, why);
            for (d.tmp_embed, d.mask_embed_f32) |bf, *dst| dst.* = @bitCast(@as(u32, bf) << 16);
            d.w = try Weights.load(a, e.backend, &e.gpu, &model_ck, e.model.head.weight, &c, why);
            d.w_ready = true;
            {
                const pool = M.objc.Pool.push();
                defer pool.pop();
                const lib = try M.Library.fromSource(e.backend.device, source, .{ .language = M.CompileOptions.mlx().language, .math_functions = .precise });
                defer lib.deinit();
                for (kernel_names, 0..) |name, i| {
                    d.pipes[i] = try M.Pipeline.init(e.backend.device, lib, name, false);
                    d.pipes_made += 1;
                }
            }
            for (scratchSizes(&c), 0..) |sz, i| {
                d.s[i] = try e.backend.allocate(sz);
                d.s_made += 1;
            }
            d.lanes = try a.alloc(Lane, e.slots.len);
            const kv_bytes: usize = @as(usize, c.ring()) * c.kvWidth() * 2;
            for (d.lanes) |*l| {
                l.* = .{};
                var made: usize = 0;
                errdefer for (0..made) |i| {
                    e.backend.release(l.k[i]);
                    e.backend.release(l.v[i]);
                };
                for (0..c.layers) |i| {
                    l.k[i] = try e.backend.allocate(kv_bytes);
                    l.v[i] = e.backend.allocate(kv_bytes) catch |err| {
                        e.backend.release(l.k[i]);
                        return err;
                    };
                    made += 1;
                }
                d.lanes_made += 1;
            }

            e.gpu.setTapPipe(d.pipes[@backingInt(Kernel.tap)], 0);
            adapter.dflash_attached = true;
            try d.warm();
            std.log.info("Qwen4 DFlash2: loaded {d} layers, block={d}, taps={any}, step_ms={d:.3}", .{
                d.c.layers, d.c.block, d.c.tapIds(), d.step_ms,
            });
            return d;
        }

        pub fn deinitDrained(d: *Self) void {
            d.adapter.dflash_attached = false;
            d.e.gpu.setTapPipe(null, 0);
            for (d.lanes[0..d.lanes_made]) |*l| {
                for (0..d.c.layers) |i| {
                    d.e.backend.release(l.k[i]);
                    d.e.backend.release(l.v[i]);
                }
            }
            if (d.lanes.len > 0) d.a.free(d.lanes);
            for (d.s[0..d.s_made]) |b| d.e.backend.release(b);
            for (d.pipes[0..d.pipes_made]) |p| p.deinit();
            if (d.w_ready) d.w.deinit(d.a, d.e.backend);
            if (d.mask_embed_f32.len > 0) d.a.free(d.mask_embed_f32);
            if (d.tmp_embed.len > 0) d.a.free(d.tmp_embed);
            d.a.destroy(d);
        }

        fn scratchSizes(c: *const dc.Config) [fields.len]usize {
            const h: usize = c.hidden;
            const r: usize = c.block;
            const slots: usize = r - 1;
            const qw: usize = c.qWidth();
            const kvw: usize = c.kvWidth();
            return .{
                absorb_rows * c.tapWidth() * 2,                   absorb_rows * h * 2,  absorb_rows * h * 2,
                @as(usize, c.layers) * absorb_rows * 2 * kvw * 2, r * h * 4,            r * h * 2,
                r * h * 2,                                        r * c.dynWidth() * 2, r * (qw + 2 * kvw) * 2,
                r * qw * 2,                                       r * qw * 2,           r * h * 2,
                r * c.intermediate * 2,                           slots * c.rank * 2,   slots * max_head_chunks * c.topk * 4,
                slots * max_head_chunks * c.topk * 4,             slots * c.topk * 4,   slots * c.topk * 4,
                dc.max_block * 8,                                 slots * h * 2,
            };
        }

        fn laneBytes(c: *const dc.Config) usize {
            return @as(usize, c.layers) * @as(usize, c.ring()) * c.kvWidth() * 2 * 2;
        }

        fn estimateBytes(c: *const dc.Config, streams: usize) !u64 {
            const h: u64 = c.hidden;
            const qw: u64 = c.qWidth();
            const kvw: u64 = c.kvWidth();
            const ffn: u64 = c.intermediate;
            const dyn: u64 = c.dynWidth();
            const per_layer_q8: u64 = dw.q8Bytes(qw, h) + 2 * dw.q8Bytes(kvw, h) + dw.q8Bytes(h, qw) + 2 * dw.q8Bytes(ffn, h) + dw.q8Bytes(h, ffn);
            const per_layer: u64 = per_layer_q8 + (2 * h + 2 * c.head_dim + 2 * (4 * h + dyn * h)) * 2;
            const global_w: u64 = dw.q8Bytes(h, c.tapWidth()) + dw.q8Bytes(c.vocab, h) + (2 * h + @as(u64, c.rank) * h + 2 * @as(u64, c.vocab) * c.rank) * 2;
            var scratch: u64 = 0;
            for (scratchSizes(c)) |sz| scratch += sz;
            return global_w + per_layer * c.layers + scratch + @as(u64, laneBytes(c)) * streams;
        }

        fn buf(d: *const Self, comptime name: []const u8) M.Buffer {
            inline for (fields, 0..) |f, i| if (comptime std.mem.eql(u8, f, name)) return d.s[i];
            @compileError("no dflash2 scratch buffer " ++ name);
        }
        fn pipe(d: *const Self, k: Kernel) M.Pipeline {
            return d.pipes[@backingInt(k)];
        }
        pub fn drafter(d: *Self) dr.Drafter {
            return .{ .kind = "DFlash2", .ptr = d, .vtable = &vtable };
        }

        const vtable: dr.Drafter.VTable = .{
            .taps = tapsFn,
            .facts = factsFn,
            .open = openFn,
            .absorb = absorbFn,
            .hold = holdFn,
            .draft_round = draftRoundFn,
            .held = heldFn,
            .chances = chancesFn,
            .release = releaseFn,
        };

        fn cast(ptr: *anyopaque) *Self {
            return @ptrCast(@alignCast(ptr));
        }
        fn tapsFn(ptr: *anyopaque) []const u32 {
            return cast(ptr).c.tapIds();
        }
        fn factsFn(ptr: *anyopaque) dr.Facts {
            const d = cast(ptr);
            return .{
                .depth = d.c.depth(),
                .step_ms = d.step_ms,
                .prior = default_prior[0..d.c.depth()],
                .fixed_block = true,
                .plain_guard = false,
                .chances = true,
                .slack = d.c.depth(),
                .copy_first = true,
                .prefill_warm_last_row = true,
                .window_costs = d.window_costs[0..d.window_costs_len],
                .stream_bytes = laneBytes(&d.c),
            };
        }

        fn laneOf(d: *Self, s: *L.Stream) !struct { lane: *Lane, slot: *E.Slot } {
            const slot = (try d.adapter.find(s)).slot orelse return error.Qwen4ForeignStream;
            const i = (@intFromPtr(slot) - @intFromPtr(d.e.slots.ptr)) / @sizeOf(E.Slot);
            return .{ .lane = &d.lanes[i], .slot = slot };
        }
        fn openFn(ptr: *anyopaque, s: *L.Stream) !void {
            const x = try cast(ptr).laneOf(s);
            x.lane.from = 0;
            x.lane.end = 0;
            x.lane.held_len = 0;
        }
        fn releaseFn(_: *anyopaque, _: *L.Stream) void {}
        fn heldFn(ptr: *anyopaque, streams: []const *L.Stream, out: []const []u32) !void {
            const d = cast(ptr);
            for (streams, out) |s, o| {
                const x = try d.laneOf(s);
                if (o.len > x.lane.held_len) return error.Qwen4FewerDrafts;
                @memcpy(o, x.lane.held[0..o.len]);
            }
        }
        fn chancesFn(ptr: *anyopaque, s: *L.Stream, out: []f64) !bool {
            const d = cast(ptr);
            const x = try d.laneOf(s);
            if (x.lane.held_len == 0 or out.len > x.lane.held_len) return false;
            var reach: f64 = 1.0;
            for (out, x.lane.probs[0..out.len]) |*o, p| {
                reach *= @as(f64, p);
                o.* = reach;
            }
            return true;
        }

        fn dispatch(enc: M.ComputeEncoder, p: M.Pipeline, bufs: []const ?M.Buffer, args_idx: usize, args: anytype, grid: [3]usize, tg: [3]usize, barrier: bool) void {
            enc.setPipeline(p);
            for (bufs, 0..) |mb, i| if (mb) |b| enc.setBuffer(b, 0, i);
            enc.setBytes(std.mem.asBytes(&args), args_idx);
            enc.dispatchGroups(M.Size.of(grid[0], grid[1], grid[2]), M.Size.of(tg[0], tg[1], tg[2]));
            if (barrier) enc.barrier();
        }

        fn project(d: *const Self, enc: M.ComputeEncoder, w: M.Buffer, n: u32, k: u32, x: M.Buffer, x_off: usize, y: M.Buffer, y_off: usize, rows: usize, ldy: usize, col_off: usize, barrier: bool) void {
            const p: wo.Params = .{ .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k), .format = .bf16, .group = 64, .scale_kind = .bf16 };
            d.e.gpu.bf16.?.encode(enc, p, x, x_off, w, y, y_off, ldy, col_off, barrier);
        }

        /// Absorb context rows concurrently across all drafter layers (2 barriers instead of 2 * layers).
        fn encodeAbsorbChunk(d: *Self, lane: *const Lane, src: M.Buffer, src_off: usize, p0: u64, rows: usize) !void {
            const c = &d.c;
            const kvw = c.kvWidth();
            const layer_kv_bytes: usize = absorb_rows * 2 * @as(usize, kvw) * 2;
            const enc = try d.e.backend.commands.?.encoder();
            d.w.projectQ8(enc, d.w.fc, c.hidden, c.tapWidth(), src, src_off, d.buf("fcx"), 0, rows, c.hidden, 0, true);
            const na: NormArgs = .{ .rows = @intCast(rows), .width = c.hidden, .eps = c.eps, .add = 0 };
            dispatch(enc, d.pipe(.norm16), &.{ d.buf("fcx"), d.w.hidden_norm, null, d.buf("hctx") }, 2, na, .{ rows, 1, 1 }, .{ 256, 1, 1 }, true);
            for (0..c.layers) |i| {
                const Lyr = &d.w.layers[i];
                const kv_off = i * layer_kv_bytes;
                d.w.projectQ8(enc, Lyr.k, kvw, c.hidden, d.buf("hctx"), 0, d.buf("kv"), kv_off, rows, 2 * kvw, 0, false);
                d.w.projectQ8(enc, Lyr.v, kvw, c.hidden, d.buf("hctx"), 0, d.buf("kv"), kv_off, rows, 2 * kvw, kvw, false);
            }
            enc.barrier();
            for (0..c.layers) |i| {
                const Lyr = &d.w.layers[i];
                const pa: PrepArgs = .{ .rows = @intCast(rows), .heads = 0, .kv_heads = c.kv_heads, .pos0 = @intCast(p0), .stride = 2 * kvw, .q_off = 0, .k_off = 0, .v_off = kvw, .ring = c.ring(), .eps = c.eps };
                enc.setPipeline(d.pipe(.prep));
                enc.setBuffer(d.buf("kv"), i * layer_kv_bytes, 0);
                enc.setBuffer(Lyr.q_norm, 0, 1);
                enc.setBuffer(Lyr.k_norm, 0, 2);
                enc.setBuffer(d.w.inv_freq, 0, 3);
                enc.setBytes(std.mem.asBytes(&pa), 4);
                enc.setBuffer(d.buf("q"), 0, 5);
                enc.setBuffer(lane.k[i], 0, 6);
                enc.setBuffer(lane.v[i], 0, 7);
                enc.dispatchGroups(M.Size.of(c.kv_heads, rows, 1), M.Size.of(32, 1, 1));
            }
            enc.barrier();
        }

        fn encodeAbsorbItem(d: *Self, it: dr.Absorb) !void {
            if (!it.stream.drafts) return;
            if (it.rows != null) return error.Qwen4TreeUnsupported;
            const c = &d.c;
            const x = try d.laneOf(it.stream);
            const n: usize = it.features.rows;
            if (n == 0) return;
            if (it.start > x.lane.end or x.lane.end == 0) x.lane.from = it.start;
            const end = it.start + n;
            const span: u64 = @as(u64, c.window) + c.block;
            const keep_from = if (it.prompt) @max(it.start, it.stream.prompt_len -| span) else it.start;
            if (keep_from > it.start) x.lane.from = @max(x.lane.from, keep_from);
            const row_bytes: usize = @as(usize, c.tapWidth()) * 2;
            const ring = d.e.featureRows();
            const taps_buf = x.slot.taps orelse return error.Qwen4FeatureRows;
            var at: u64 = keep_from;
            while (at < end) {
                const take: usize = @intCast(@min(absorb_rows, end - at));
                const r0 = try d.e.tapRow(x.slot, @intCast(at));
                if (r0 + take <= ring) {
                    try d.encodeAbsorbChunk(x.lane, taps_buf, r0 * row_bytes, at, take);
                } else {
                    const first = ring - r0;
                    try d.e.backend.copy(d.buf("tap_in"), 0, taps_buf, r0 * row_bytes, first * row_bytes);
                    try d.e.backend.copy(d.buf("tap_in"), first * row_bytes, taps_buf, 0, (take - first) * row_bytes);
                    try d.encodeAbsorbChunk(x.lane, d.buf("tap_in"), 0, at, take);
                }
                at += take;
            }
            x.lane.end = end;
            x.lane.held_len = 0;
        }

        fn prepareBlockInputs(d: *Self, pending: u32) !void {
            const c = &d.c;
            const h: usize = c.hidden;
            const n: usize = c.block;
            try d.e.model.weights.lookup(d.e.model.embedding, pending, d.tmp_embed, &d.problem);
            const resid = std.mem.bytesAsSlice(f32, d.buf("resid").contents()[0 .. n * h * 4]);
            for (0..h) |j| resid[j] = @bitCast(@as(u32, d.tmp_embed[j]) << 16);
            for (1..n) |r| @memcpy(resid[r * h ..][0..h], d.mask_embed_f32);
            const seq = std.mem.bytesAsSlice(u32, d.buf("seq").contents()[0 .. dc.max_block * 4]);
            seq[0] = pending;
        }

        fn encodeConvNorm(d: *const Self, enc: M.ComputeEncoder, cv: Weights.Conv, norm_w: M.Buffer) void {
            const c = &d.c;
            const a: ConvNormArgs = .{ .rows = c.block, .width = c.hidden, .block = c.block, .groups = c.hidden / c.group, .taps = c.conv, .eps = c.eps };
            dispatch(enc, d.pipe(.conv_norm), &.{ d.buf("y"), d.buf("dyn"), cv.base, d.buf("resid"), norm_w, null, d.buf("x") }, 5, a, .{ c.block, 1, 1 }, .{ 256, 1, 1 }, true);
        }

        fn encodeBlock(d: *Self, lane: *const Lane, anchor: u64) !void {
            const c = &d.c;
            const n: usize = c.block;
            const h: u32 = c.hidden;
            const qw: u32 = c.qWidth();
            const kvw: u32 = c.kvWidth();
            const stride: u32 = qw + 2 * kvw;
            const hi = anchor + n;
            const enc = try d.e.backend.commands.?.encoder();
            // Layer 0 input norm (add=0); subsequent sublayers fuse post-conv + residual add + norm.
            dispatch(enc, d.pipe(.norm), &.{ d.buf("resid"), d.buf("y"), d.w.layers[0].in_norm, null, d.buf("x") }, 3, NormArgs{ .rows = c.block, .width = h, .eps = c.eps, .add = 0 }, .{ c.block, 1, 1 }, .{ 256, 1, 1 }, true);
            for (0..c.layers) |i| {
                const Lyr = &d.w.layers[i];
                d.w.projectQ8(enc, Lyr.attn_conv.proj, c.dynWidth(), h, d.buf("x"), 0, d.buf("dyn"), 0, n, c.dynWidth(), 0, true);
                const ca: ConvArgs = .{ .rows = c.block, .width = h, .block = c.block, .groups = h / c.group, .side = 0, .taps = c.conv };
                dispatch(enc, d.pipe(.conv), &.{ d.buf("x"), d.buf("dyn"), Lyr.attn_conv.base, null, d.buf("xc") }, 3, ca, .{ (h + 255) / 256, n, 1 }, .{ 256, 1, 1 }, true);
                d.w.projectQ8(enc, Lyr.q, qw, h, d.buf("xc"), 0, d.buf("qkv"), 0, n, stride, 0, false);
                d.w.projectQ8(enc, Lyr.k, kvw, h, d.buf("xc"), 0, d.buf("qkv"), 0, n, stride, qw, false);
                d.w.projectQ8(enc, Lyr.v, kvw, h, d.buf("xc"), 0, d.buf("qkv"), 0, n, stride, qw + kvw, true);
                const pa: PrepArgs = .{ .rows = c.block, .heads = c.heads, .kv_heads = c.kv_heads, .pos0 = @intCast(anchor), .stride = stride, .q_off = 0, .k_off = qw, .v_off = qw + kvw, .ring = c.ring(), .eps = c.eps };
                dispatch(enc, d.pipe(.prep), &.{ d.buf("qkv"), Lyr.q_norm, Lyr.k_norm, d.w.inv_freq, null, d.buf("q"), lane.k[i], lane.v[i] }, 4, pa, .{ c.heads + c.kv_heads, n, 1 }, .{ 32, 1, 1 }, true);

                // DFlash2 block attention is bidirectional across the draft block (causal = 0).
                const aa: AttnArgs = .{
                    .rows = c.block,
                    .pos0 = @intCast(anchor),
                    .heads = c.heads,
                    .kv_heads = c.kv_heads,
                    .hi = @intCast(hi),
                    .window = c.window,
                    .ring = c.ring(),
                    .floor = @intCast(lane.from),
                    .causal = 0,
                    .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dc.head_dim))),
                };
                if ((c.block & 1) == 0 and (c.heads & 1) == 0 and c.heads >= 2 * c.kv_heads) {
                    dispatch(enc, d.pipe(.attn_2h2r), &.{ d.buf("q"), lane.k[i], lane.v[i], null, d.buf("attn") }, 3, aa, .{ c.heads / 2, n / 2, 1 }, .{ 32, 8, 1 }, true);
                } else {
                    dispatch(enc, d.pipe(.attn), &.{ d.buf("q"), lane.k[i], lane.v[i], null, d.buf("attn") }, 3, aa, .{ c.heads, n, 1 }, .{ 32, 4, 1 }, true);
                }

                d.w.projectQ8(enc, Lyr.o, h, qw, d.buf("attn"), 0, d.buf("y"), 0, n, h, 0, true);
                d.encodeConvNorm(enc, Lyr.attn_conv, Lyr.post_norm);
                d.w.projectQ8(enc, Lyr.mlp_conv.proj, c.dynWidth(), h, d.buf("x"), 0, d.buf("dyn"), 0, n, c.dynWidth(), 0, true);
                dispatch(enc, d.pipe(.conv), &.{ d.buf("x"), d.buf("dyn"), Lyr.mlp_conv.base, null, d.buf("xc") }, 3, ca, .{ (h + 255) / 256, n, 1 }, .{ 256, 1, 1 }, true);
                d.w.guSiluQ8(enc, Lyr.gate, Lyr.up, c.intermediate, h, d.buf("xc"), d.buf("act"), n, true);
                d.w.projectQ8(enc, Lyr.down, h, c.intermediate, d.buf("act"), 0, d.buf("y"), 0, n, h, 0, true);
                const next_norm = if (i + 1 < c.layers) d.w.layers[i + 1].in_norm else d.w.norm;
                d.encodeConvNorm(enc, Lyr.mlp_conv, next_norm);
            }

            // Rows 1..block-1: fused Q6 NAX (or Q8) draft lm_head + per-TG top-k || selector projection, merge, walk.
            const slots: u32 = c.depth();
            const x_off: usize = @as(usize, h) * 2;
            const chunks: u32 = if (d.w.usesNax()) nax_head_chunks else q8_head_chunks;
            if (d.w.usesNax()) d.w.bf16ToF16(enc, d.buf("x"), x_off, d.buf("xh"), slots * h, true);
            d.w.headTopkQ(enc, c.vocab, h, d.buf("x"), x_off, d.buf("xh"), d.buf("tv"), d.buf("ti"), slots, chunks, c.topk, false);
            d.project(enc, d.w.hproj, c.rank, h, d.buf("x"), x_off, d.buf("hid"), 0, slots, c.rank, 0, true);

            const p2: TopkP2Args = .{ .rows = slots, .n = chunks * c.topk, .k = c.topk };
            dispatch(enc, d.pipe(.topk_p2), &.{ d.buf("tv"), d.buf("ti"), null, d.buf("uv"), d.buf("ui") }, 2, p2, .{ slots, 1, 1 }, .{ 256, 1, 1 }, true);
            const wa: WalkArgs = .{ .slots = slots, .rank = c.rank, .top = c.topk, .stride = c.topk, .vocab = c.vocab };
            dispatch(enc, d.pipe(.walk), &.{ d.buf("uv"), d.buf("ui"), d.buf("hid"), d.w.pred, d.w.succ, null, d.buf("seq") }, 5, wa, .{ 1, 1, 1 }, .{ c.rank, 1, 1 }, true);
        }

        fn readHeld(d: *const Self, lane: *Lane, depth: u32) !void {
            const seq = std.mem.bytesAsSlice(u32, d.buf("seq").contents()[0 .. dc.max_block * 8]);
            for (seq[1..][0..depth], seq[dc.max_block..][0..depth], lane.held[0..depth], lane.probs[0..depth]) |tok, pb, *dst, *pdst| {
                if (tok >= d.c.vocab) return error.Qwen4DraftNonfinite;
                dst.* = tok;
                pdst.* = @bitCast(pb);
            }
            lane.held_len = depth;
        }

        fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) !void {
            const d = cast(ptr);
            if (items.len == 0) return;
            try d.e.gpu.begin();
            errdefer d.e.gpu.discard();
            for (items) |it| try d.encodeAbsorbItem(it);
            try d.e.gpu.submit();
            try d.e.backend.drain();
        }

        fn holdFn(ptr: *anyopaque, items: []const dr.Hold) !void {
            const d = cast(ptr);
            for (items) |it| {
                const x = try d.laneOf(it.stream);
                if (it.depth == 0 or it.depth > d.c.depth() or it.position == 0) return error.Qwen4DraftDepth;
                const anchor = it.position - 1;
                if (x.lane.end != anchor) return error.Qwen4DraftRowGap;
                try d.prepareBlockInputs(it.pending);
                try d.e.gpu.begin();
                errdefer d.e.gpu.discard();
                try d.encodeBlock(x.lane, anchor);
                try d.e.gpu.submit();
                try d.e.backend.drain();
                try d.readHeld(x.lane, it.depth);
            }
        }

        /// Fuses absorb and single-stream hold into one Metal command buffer to eliminate a sync roundtrip.
        fn draftRoundFn(ptr: *anyopaque, absorbs: []const dr.Absorb, holds: []const dr.Hold) !void {
            const d = cast(ptr);
            if (holds.len == 1) {
                const it = holds[0];
                const hx = try d.laneOf(it.stream);
                if (it.depth == 0 or it.depth > d.c.depth() or it.position == 0) return error.Qwen4DraftDepth;
                const anchor = it.position - 1;
                try d.prepareBlockInputs(it.pending);
                try d.e.gpu.begin();
                errdefer d.e.gpu.discard();
                for (absorbs) |ab| try d.encodeAbsorbItem(ab);
                if (hx.lane.end != anchor) return error.Qwen4DraftRowGap;
                try d.encodeBlock(hx.lane, anchor);
                try d.e.gpu.submit();
                try d.e.backend.drain();
                try d.readHeld(hx.lane, it.depth);
                return;
            }
            if (absorbs.len > 0) try absorbFn(ptr, absorbs);
            if (holds.len > 0) try holdFn(ptr, holds);
        }

        fn warm(d: *Self) !void {
            var lane = &d.lanes[0];
            lane.from = 0;
            lane.end = 0;
            var ms: f64 = std.math.inf(f64);
            for (0..12) |run| {
                const t0 = msNow();
                try d.prepareBlockInputs(0);
                try d.e.gpu.begin();
                errdefer d.e.gpu.discard();
                try d.encodeBlock(lane, 0);
                try d.e.gpu.submit();
                try d.e.backend.drain();
                const dt = msNow() - t0;
                if (run >= 6 and dt < ms) ms = dt;
            }
            lane.from = 0;
            lane.end = 0;
            lane.held_len = 0;
            d.step_ms = ms / @as(f64, @floatFromInt(d.c.depth()));

            // Time warm target forwards back-to-back with distinct tokens so GPU clocks stay at decode P-state.
            const slot = &d.e.slots[0];
            slot.leased = true;
            defer {
                slot.state.reset() catch {};
                d.e.backend.drain() catch {};
                slot.leased = false;
                slot.has_logits = false;
                slot.rows_end = 0;
                slot.taps_end = 0;
            }
            var toks: [dc.max_block]u32 = undefined;
            for (&toks, 0..) |*tk, idx| tk.* = @intCast((idx * 1021 + 17) % d.c.vocab);
            const limit: usize = @min(d.c.block, d.e.plan.rows);
            try slot.state.reset();
            try d.e.backend.drain();
            for ([_]usize{ limit, 1, @min(4, limit), limit }) |wrows| {
                try d.e.forward(&.{.{ .state = &slot.state, .tokens = toks[0..wrows] }}, E.NoDraw{}, &d.problem);
                try d.e.keep(slot, wrows);
                try d.e.backend.drain();
            }
            for (1..limit + 1) |rows| {
                var best: f64 = std.math.inf(f64);
                for (0..5) |_| {
                    const t0 = msNow();
                    try d.e.forward(&.{.{ .state = &slot.state, .tokens = toks[0..rows] }}, E.NoDraw{}, &d.problem);
                    try d.e.backend.drain();
                    const dt = msNow() - t0;
                    if (dt < best) best = dt;
                    try d.e.keep(slot, rows);
                }
                d.window_costs[rows - 1] = .{ .width = @intCast(rows), .ms = best };
            }
            d.window_costs_len = limit;
            std.log.info("Qwen4 DFlash2: block={d:.2}ms target(1={d:.2}ms, 4={d:.2}ms, {d}={d:.2}ms)", .{
                ms, d.window_costs[0].ms, d.window_costs[@min(3, limit - 1)].ms, limit, d.window_costs[limit - 1].ms,
            });
        }
    };
}

fn msNow() f64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1e3 + @as(f64, @floatFromInt(ts.nsec)) / 1e6;
}
