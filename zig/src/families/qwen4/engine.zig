//! The native forward owner borrows one backend; the shared lane core decides scheduling and accepted prefixes.
const std = @import("std");
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");
const graph = @import("graph.zig");
pub fn Engine(comptime G: type) type {
    const B = G.Storage;
    const Placed = @import("device_weights.zig").Placed(B);
    const Model = @import("model.zig").Model(B);
    const Scratch = @import("arena.zig").Arena(B);
    const State_ = @import("state.zig").State(B);
    const Batch = @import("batch_state.zig").Batch(State_);
    return struct {
        const Self = @This();
        pub const Storage = B;
        pub const Gpu = G;
        pub const State = State_;
        pub const Segment = Batch.Segment;
        pub const Tensor = Scratch.Tensor;
        pub const Slot = struct { state: State_, last: B.Buffer, leased: bool = false, has_logits: bool = false, rows: ?B.Buffer = null, rows_end: usize = 0, tap_rows: ?B.Buffer = null, tap_end: usize = 0 };
        const Stage = enum { empty, text, config, reader, weights, model, gpu, scratch, slots };
        a: std.mem.Allocator,
        backend: *B,
        o: admission.Options,
        stage: Stage = .empty,
        config_text: []u8 = undefined,
        c: cfg.Config = undefined,
        reader: @import("reader.zig").Reader = undefined,
        weights: Placed = undefined,
        model: Model = undefined,
        gpu: G = undefined,
        trace: ?@import("node_trace.zig").Sink(B) = null,
        scratch: Scratch = undefined,
        plan: admission.Plan = undefined,
        slots: []Slot = undefined,
        created: usize = 0,
        features: bool = false,
        taps: [5]u32 = @splat(0),
        tap_count: usize = 0,
        tap_stage: ?B.Buffer = null,
        absorb_rows: usize = 0, // a drafter's longest pass over kept rows (0: a window); the ring holds it and a window
        failed: std.atomic.Value(bool) = .init(false),
        pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, b: *B, o: admission.Options, p: *cfg.Problem, loader: anytype) !*Self {
            // A supplied backend may not transfer pending work into a new engine's cold teardown path.
            try b.drain();
            const e = try a.create(Self);
            e.* = .{ .a = a, .backend = b, .o = o };
            errdefer {
                e.drop();
                a.destroy(e);
            }
            const path = try std.fs.path.join(a, &.{ dir, "config.json" });
            defer a.free(path);
            e.config_text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 24));
            e.stage = .text;
            if (o.config_digest) |expected| {
                var actual: [32]u8 = undefined;
                std.crypto.hash.sha2.Sha256.hash(e.config_text, &actual, .{});
                if (!std.mem.eql(u8, &expected, &actual)) return p.reject("config.json changed during admission");
            }
            e.c = try cfg.parse(a, e.config_text, p);
            e.stage = .config;
            _ = try admission.check(&e.c, G.kind, p);
            const use_tfp6 = if (@hasDecl(G, "usesTfp6")) e.c.experts > 0 and G.usesTfp6(a, io, dir) else false;
            // A named packed shard must fail before opening the dense checkpoint.
            const packed_expert_bytes: ?usize = if (use_tfp6) blk: {
                if (!@hasDecl(G, "tfp6Bytes")) return error.Qwen4RoutedLayer;
                break :blk try G.tfp6Bytes(a, io, dir, &e.c, try admission.maxBatchRows(o), p);
            } else null;
            e.reader = try @import("reader.zig").Reader.openLayout(a, io, dir, &e.c, if (use_tfp6) .tfp6 else .safetensors, p);
            e.stage = .reader;
            if (o.embedding_residency != .auto and G.kind != .cuda) return p.reject("--embedding-residency: explicit Qwen4 placement requires CUDA");
            const placement = try Placed.measureFor(a, &e.reader, &e.c, o.embedding_residency, p);
            const bytes = placement.device;
            const use_st_moe = !use_tfp6 and e.c.experts > 0 and @hasDecl(G, "usesSafetensorsMoe") and G.usesSafetensorsMoe(&e.reader, &e.c);
            const expert_bytes = packed_expert_bytes orelse if (use_st_moe)
                try G.safetensorsMoeBytes(&e.reader, &e.c, try admission.maxBatchRows(o), p)
            else
                try @import("moe_quant.zig").bytes(a, io, dir, &e.c, p);
            const total = try std.math.add(usize, bytes, expert_bytes);
            var placed_options = o;
            placed_options.embedding = placement.embedding;
            e.plan = if (@hasDecl(G, "planFor"))
                try G.planFor(b, &e.c, total, placed_options, p)
            else
                try admission.Plan.make(&e.c, G.kind, total, placed_options, p);
            e.weights = Placed.openFor(a, b, &e.reader, &e.c, e.plan.weights, o.embedding_residency, p) catch |err| {
                if (o.embedding_residency != .auto) @import("input_embedding.zig").refusal(p, placement.embedding, e.plan.device, o.budget, o.pinned_budget);
                return err;
            };
            e.stage = .weights;
            e.model = try Model.init(a, &e.weights, p);
            e.stage = .model;
            if (G.kind == .cuda) @import("load_cache.zig").release(&e.reader.checkpoint, &e.model);
            e.gpu = try loader.load(a, b, &e.c, p);
            e.stage = .gpu;
            if (e.c.experts > 0) {
                if (use_tfp6) {
                    if (!@hasDecl(G, "loadTfp6")) return error.Qwen4RoutedLayer;
                    try e.gpu.loadTfp6(a, io, dir, e.plan.rows, expert_bytes, p);
                } else if (use_st_moe) {
                    try e.gpu.loadSafetensorsMoe(a, &e.reader, e.plan.rows, p);
                } else if (@hasDecl(G, "loadExperts")) {
                    try e.gpu.loadExperts(a, io, dir, e.plan.rows, p);
                } else return error.Qwen4RoutedLayer;
            }
            // A backend may round an allocation up to its word (Vulkan: 4 bytes); the budget allows that, nothing more.
            e.scratch = try Scratch.open(b, e.plan.scratch, std.mem.alignForward(u64, e.plan.scratch, 16));
            e.stage = .scratch;
            e.slots = try a.alloc(Slot, o.streams);
            e.stage = .slots;
            for (e.slots) |*slot| {
                var state = try State.open(a, b, &e.c, o.capacity, o.window, e.plan.state);
                const last = b.allocate(e.plan.last_logits) catch |err| {
                    state.deinitDrained();
                    return err;
                };
                slot.* = .{ .state = state, .last = last };
                e.created += 1;
            }
            return e;
        }
        fn atLeast(e: *const Self, stage: Stage) bool {
            return @backingInt(e.stage) >= @backingInt(stage);
        }
        /// Cold construction queues no inference; normal teardown proves completion before entering here.
        fn drop(e: *Self) void {
            if (e.stage == .slots) {
                for (e.slots[0..e.created]) |*slot| {
                    if (slot.tap_rows) |r| e.backend.release(r);
                    if (slot.rows) |r| e.backend.release(r);
                    e.backend.release(slot.last);
                    slot.state.deinitDrained();
                }
                e.a.free(e.slots);
            }
            if (e.tap_stage) |b| e.backend.release(b);
            if (e.atLeast(.scratch)) e.backend.release(e.scratch.buffer);
            if (e.atLeast(.gpu)) e.gpu.deinitDrained();
            if (e.atLeast(.model)) e.model.deinit();
            if (e.atLeast(.weights)) e.weights.deinitDrained();
            if (e.atLeast(.reader)) e.reader.close();
            if (e.atLeast(.config)) e.c.deinit();
            if (e.atLeast(.text)) e.a.free(e.config_text);
        }
        pub fn healthy(e: *const Self) bool {
            return !e.failed.load(.acquire);
        }
        pub fn fail(e: *Self) void {
            e.failed.store(true, .release);
        }
        pub fn close(e: *Self) !void {
            try e.backend.drain();
            const a = e.a;
            e.drop();
            a.destroy(e);
        }
        pub fn lease(e: *Self) !*Slot {
            if (!e.healthy()) return error.Qwen4EngineFailed;
            for (e.slots) |*slot| if (!slot.leased) {
                slot.leased = true;
                slot.has_logits = false;
                slot.rows_end = 0;
                slot.tap_end = 0;
                slot.state.reset() catch |err| {
                    e.fail();
                    return err;
                };
                return slot;
            };
            return error.Qwen4NoStreamSlot;
        }
        pub const slotOf = own;
        fn own(e: *Self, state: *State) !*Slot {
            for (e.slots) |*slot| if (&slot.state == state and slot.leased) return slot;
            return error.Qwen4ForeignStream;
        }
        /// The callback queues draws of all verification rows before scratch can serve another shared round.
        pub fn forward(e: *Self, items: []const Segment, after: anytype, p: *cfg.Problem) !void {
            if (!e.healthy()) return error.Qwen4EngineFailed;
            var batch: Batch = .{ .items = items };
            const count = try batch.count();
            if (count > e.plan.rows) return error.Qwen4BatchRows;
            for (items) |item| {
                _ = try e.own(item.state);
                try item.state.canBegin(item.tokens.len);
                for (item.tokens) |token| if (token >= e.c.vocab) return error.TokenOutOfRange;
            }
            const tokens = try e.a.alloc(u32, count);
            defer e.a.free(tokens);
            var off: usize = 0;
            for (items) |item| {
                @memcpy(tokens[off..][0..item.tokens.len], item.tokens);
                off += item.tokens.len;
            }
            var ls: [cfg.max_layers]graph.Layer = undefined;
            const geometry = try graph.geometry(&e.c, try graph.layers(&e.c, &ls));
            const profile = e.profiled(count);
            e.gpu.begin() catch |err| {
                e.fail();
                return err;
            };
            errdefer {
                if (profile) |q| q.drop();
                e.fail();
                batch.poison();
                for (items) |item| item.state.base_valid = false;
                e.gpu.discard();
            }
            try e.scratch.rewind(0);
            try batch.begin();
            const Ops = @import("gpu_ops.zig").Ops(G);
            var patches: [64]Ops.EmbedPatch = undefined;
            var patch_count: usize = 0;
            var patch_off: usize = 0;
            for (items) |item| {
                if (item.state.vision) |vis| {
                    const p0 = item.state.base_pos;
                    const n = item.tokens.len;
                    for (vis.spans) |sp| {
                        const lo = @max(p0, sp.at);
                        const hi = @min(p0 + n, @as(usize, sp.at) + sp.n);
                        if (lo < hi) {
                            if (patch_count >= patches.len) return error.Qwen4BatchRows;
                            patches[patch_count] = .{ .dst_row = patch_off + (lo - p0), .src = vis.rows, .src_row = sp.row + (lo - sp.at), .count = hi - lo };
                            patch_count += 1;
                        }
                    }
                }
                patch_off += item.tokens.len;
            }
            var ops: Ops = .{ .gpu = &e.gpu, .model = &e.model, .scratch = &e.scratch, .host = e.a, .problem = p, .trace = e.trace, .profile = profile, .tap_stage = e.tap_stage, .taps = e.taps[0..e.tap_count], .embed_patches = patches[0..patch_count] };
            const logits = try graph.forward(&ops, geometry, &batch, tokens);
            if (e.features) try e.keepRows(items, ops.hidden orelse return error.Qwen4ResidualMissing);
            if (e.tap_count > 0) try e.keepTapRows(items);
            try ops.at(.draw);
            off = 0;
            for (items) |item| {
                const slot = try e.own(item.state);
                const row = off + item.tokens.len - 1;
                try e.backend.copy(slot.last, 0, logits.buffer, logits.offset + row * e.c.vocab * 2, e.plan.last_logits);
                off += item.tokens.len;
            }
            try after.encode(&e.gpu, logits, items);
            if (comptime @hasDecl(G, "profileCut")) if (profile) |q| try q.token(&e.gpu);
            try e.gpu.submit();
            for (items) |item| (try e.own(item.state)).has_logits = true;
        }
        /// TF_QWEN4_PROFILE times decode tokens only: one-row forwards on a backend that can split its command buffer.
        fn profiled(e: *Self, rows: usize) ?*@import("profile.zig").Profile {
            if (comptime !@hasDecl(G, "profileCut")) return null;
            if (rows != 1) return null;
            return if (e.gpu.profile) |*q| q else null;
        }
        /// Final hyper-connection rows (the residual before the readout) of a stream's last `featureRows()` positions.
        pub fn featureRows(e: *const Self) usize {
            return @max(2 * e.o.window, e.absorb_rows + e.o.window);
        }
        /// A drafter reads final rows from here on; each forward then copies its rows in, reading the residual only.
        pub fn keepFeatures(e: *Self) !void {
            if (e.features) return;
            const bytes = try std.math.mul(usize, e.featureRows(), e.c.wide() * 2);
            for (e.slots) |*slot| if (slot.rows == null) {
                slot.rows = try e.backend.allocate(bytes);
            };
            e.features = true;
        }
        fn keepRows(e: *Self, items: []const Segment, h: Tensor) !void {
            const width = e.c.wide() * 2;
            const ring = e.featureRows();
            var off: usize = 0;
            for (items) |item| {
                const slot = try e.own(item.state);
                const base = item.state.base_pos;
                const n = item.tokens.len;
                // At most two contiguous pieces: up to the ring's end, then from its start.
                const first = @min(n, ring - base % ring);
                try e.backend.copy(slot.rows.?, (base % ring) * width, h.buffer, h.offset + off * width, first * width);
                if (n > first) try e.backend.copy(slot.rows.?, 0, h.buffer, h.offset + (off + first) * width, (n - first) * width);
                slot.rows_end = base + n;
                off += item.tokens.len;
            }
        }
        /// Ring row of position `pos`, if the last forwards still hold it (the drafter copies rows out in order).
        pub fn featureRow(e: *const Self, slot: *const Slot, pos: usize) !usize {
            if (!e.features or pos >= slot.rows_end or slot.rows_end - pos > e.featureRows()) return error.Qwen4FeatureRows;
            return pos % e.featureRows();
        }
        pub fn keepTaps(e: *Self, tap_ids: []const u32) !void {
            if (tap_ids.len == 0 or tap_ids.len > e.taps.len) return error.Qwen4FeatureTaps;
            if (e.tap_count != 0) {
                if (e.tap_count != tap_ids.len or !std.mem.eql(u32, e.taps[0..e.tap_count], tap_ids)) return error.Qwen4FeatureTaps;
                return;
            }
            @memcpy(e.taps[0..tap_ids.len], tap_ids);
            e.tap_count = tap_ids.len;
            const row_bytes = try std.math.mul(usize, tap_ids.len, e.c.hidden * 2);
            e.tap_stage = try e.backend.allocate(try std.math.mul(usize, e.plan.rows, row_bytes));
            const ring_bytes = try std.math.mul(usize, e.featureRows(), row_bytes);
            for (e.slots) |*slot| if (slot.tap_rows == null) {
                slot.tap_rows = try e.backend.allocate(ring_bytes);
            };
        }
        fn keepTapRows(e: *Self, items: []const Segment) !void {
            const stage = e.tap_stage orelse return;
            const width = e.tap_count * e.c.hidden * 2;
            const ring = e.featureRows();
            var off: usize = 0;
            for (items) |item| {
                const slot = try e.own(item.state);
                const base = item.state.base_pos;
                const n = item.tokens.len;
                const first = @min(n, ring - base % ring);
                try e.backend.copy(slot.tap_rows.?, (base % ring) * width, stage, off * width, first * width);
                if (n > first) try e.backend.copy(slot.tap_rows.?, 0, stage, (off + first) * width, (n - first) * width);
                slot.tap_end = base + n;
                off += item.tokens.len;
            }
        }
        pub fn tapRow(e: *const Self, slot: *const Slot, pos: usize) !usize {
            if (e.tap_count == 0 or pos >= slot.tap_end or slot.tap_end - pos > e.featureRows()) return error.Qwen4FeatureRows;
            return pos % e.featureRows();
        }
        pub fn keep(e: *Self, slot: *Slot, count: usize) !void {
            if (!e.healthy()) return error.Qwen4EngineFailed;
            _ = try e.own(&slot.state);
            const all = count == slot.state.rows;
            slot.state.keep(count) catch |err| {
                e.fail();
                return err;
            };
            if (!all) slot.has_logits = false;
        }
        /// Releasing a stream retains its stable allocation for another request; teardown alone frees device storage.
        pub fn release(e: *Self, slot: *Slot) !void {
            _ = try e.own(&slot.state);
            if (slot.state.rows != 0) try e.keep(slot, 0);
            slot.state.vision = null;
            slot.leased = false;
            slot.has_logits = false;
        }
        pub const NoDraw = struct {
            pub fn encode(_: @This(), _: *G, _: Tensor, _: []const Segment) !void {}
        };
    };
}
