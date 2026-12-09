//! One dense forward adapter owns tensor layout on both native backends; no host arithmetic substitutes a layer.
const std = @import("std");
const graph = @import("hybrid_graph");
const cfg = @import("config.zig");
const arena_ = @import("arena.zig");
const Profile = @import("profile.zig").Profile;
const Group = @import("profile.zig").Group;
pub fn Ops(comptime G: type) type {
    const B = G.Storage;
    const Model = @import("model.zig").Model(B);
    const Scratch = arena_.Arena(B);
    return struct {
        const Self = @This();
        pub const Tensor = Scratch.Tensor;
        pub const EmbedPatch = struct { dst_row: usize, src: B.Buffer, src_row: usize, count: usize };
        gpu: *G,
        model: *Model,
        scratch: *Scratch,
        host: std.mem.Allocator,
        problem: *cfg.Problem,
        hidden: ?Tensor = null,
        layer_mark: usize = 0,
        head_rows: arena_.HeadRows = .all,
        trace: ?@import("node_trace.zig").Sink(B) = null,
        trace_layer: ?usize = null,
        trace_scope: []const u8 = "",
        profile: ?*Profile = null,
        part: Group = .hc_attention,
        pre_norm: ?struct { layer: usize, boundary: graph.Boundary, rows: usize } = null,
        layers_done: usize = 0,
        tap_layers: []const u32 = &.{},
        tap_buf: ?B.Buffer = null,
        embed_patches: []const EmbedPatch = &.{},
        fn note(o: *Self, layer: ?usize, scope: []const u8, node: []const u8, x: Tensor) !void {
            const sink = o.trace orelse return;
            var buffer: [192]u8 = undefined;
            try sink.tensor(try @import("node_trace.zig").label(&buffer, layer, scope, node), x);
        }
        fn hcScope(b: graph.Boundary) []const u8 {
            return switch (b) {
                .readout => "model.hyper_connection_mixer",
                .attention => "attn_hyper_connection",
                .mlp => "mlp_hyper_connection",
            };
        }
        /// TF_QWEN4_PROFILE's part boundary; off, it does nothing.
        pub fn at(o: *Self, group: Group) !void {
            if (comptime !@hasDecl(G, "profileCut")) return;
            if (o.profile) |p| try p.enter(o.gpu, group);
        }
        fn take(o: *Self, rows: usize, width: usize) !Tensor {
            return o.scratch.take(rows, width, .bf16);
        }
        /// Past `G.projection_rows` rows, row slices: each row has its own kernel blocks (grid y), so slices are exact.
        pub fn project(o: *Self, matrix: Model.Matrix, x: Tensor) !Tensor {
            if (x.rows == 0 or x.width != matrix.params.k or x.kind != .bf16) return o.refuse(matrix, x);
            const y = try o.take(x.rows, @intCast(matrix.params.n));
            const most: usize = if (@hasDecl(G, "projection_rows")) G.projection_rows else x.rows;
            if (x.rows <= most) {
                try o.gpu.project(matrix, x, y);
                return y;
            }
            var from: usize = 0;
            while (from < x.rows) : (from += most) {
                const rows = @min(most, x.rows - from);
                try o.gpu.project(matrix, try x.subRows(from, rows), try y.subRows(from, rows));
            }
            return y;
        }
        /// A shape no projection takes, named in the problem and the log instead of a bare kernel error.
        fn refuse(o: *Self, matrix: Model.Matrix, x: Tensor) error{Qwen4ProjectionShape} {
            var w: std.Io.Writer = .fixed(&o.problem.bytes);
            w.print("projection of {d} rows x {d} ({s}) into weight {d}x{d}", .{ x.rows, x.width, @tagName(x.kind), matrix.params.n, matrix.params.k }) catch {};
            o.problem.len = w.end;
            std.log.warn("Qwen4: refused a {s}", .{o.problem.name()});
            return error.Qwen4ProjectionShape;
        }
        pub fn embed(o: *Self, tokens: []const u32, hidden: usize, streams: usize) !Tensor {
            try o.at(.embed);
            const h = try o.take(tokens.len, hidden * streams);
            const bytes = try std.math.mul(usize, hidden, 2);
            if (o.model.weights.input.buffer) |table| {
                for (tokens, 0..) |token, r| {
                    if (token >= o.model.c.vocab) return error.TokenOutOfRange;
                    for (0..streams) |s| try o.scratch.backend.copy(h.buffer, h.offset + (r * streams + s) * bytes, table, token * bytes, bytes);
                }
            } else if (comptime @hasDecl(B, "beginStage")) {
                var done = false;
                if (comptime @hasDecl(G, "embedBroadcast")) {
                    if (tokens.len >= 32 and streams > 1 and (hidden & 7) == 0) {
                        const mark = o.scratch.used;
                        if (o.take(tokens.len, hidden)) |tmp| {
                            const count1 = tokens.len * hidden;
                            const stage = try o.scratch.backend.beginStage(count1 * 2);
                            errdefer o.scratch.backend.release(stage);
                            const dst: [*]u16 = @ptrCast(@alignCast(stage.contents()));
                            try o.model.weights.lookupEmbedBatch(o.model.embedding, tokens, hidden, 1, dst[0..count1], o.problem);
                            try o.scratch.backend.commitStage(tmp.buffer, tmp.offset, stage, count1 * 2);
                            done = try o.gpu.embedBroadcast(tmp, h, hidden, streams);
                            try o.scratch.rewind(mark);
                        } else |_| {}
                    }
                }
                if (!done) {
                    const count = tokens.len * streams * hidden;
                    const stage = try o.scratch.backend.beginStage(count * 2);
                    errdefer o.scratch.backend.release(stage);
                    const dst: [*]u16 = @ptrCast(@alignCast(stage.contents()));
                    try o.model.weights.lookupEmbedBatch(o.model.embedding, tokens, hidden, streams, dst[0..count], o.problem);
                    try o.scratch.backend.commitStage(h.buffer, h.offset, stage, count * 2);
                }
            } else {
                // Every stream's copy of every row goes up in one staged write.
                const rows = try o.host.alloc(u16, tokens.len * streams * hidden);
                defer o.host.free(rows);
                try o.model.weights.lookupEmbedBatch(o.model.embedding, tokens, hidden, streams, rows, o.problem);
                try o.scratch.backend.write(h.buffer, h.offset, std.mem.sliceAsBytes(rows));
            }
            for (o.embed_patches) |pt| {
                for (0..pt.count) |k| {
                    const dst_r = pt.dst_row + k;
                    const src_off = (pt.src_row + k) * bytes;
                    for (0..streams) |s| try o.scratch.backend.copy(h.buffer, h.offset + (dst_r * streams + s) * bytes, pt.src, src_off, bytes);
                }
            }
            try o.note(null, "", "embed", h);
            o.hidden = h;
            o.layer_mark = o.scratch.used;
            return h;
        }
        fn hc(o: *Self, layer: usize, b: graph.Boundary) Model.Hc {
            return switch (b) {
                .readout => o.model.readout,
                .attention => o.model.layers[layer].attention,
                .mlp => o.model.layers[layer].mlp,
            };
        }
        pub const HyperOut = struct { mixed: Tensor, injection: ?Tensor };
        pub fn hyper(o: *Self, layer: usize, b: graph.Boundary, h: Tensor, inject: bool) !?HyperOut {
            if (comptime !@hasDecl(G, "hcFused")) return null;
            if (o.trace != null) return null;
            o.part = switch (b) {
                .attention => .hc_attention,
                .mlp => .hc_mlp,
                .readout => .readout,
            };
            try o.at(o.part);
            const c = o.model.c;
            const mark = o.scratch.used;
            const pn_match = if (o.pre_norm) |pn| pn.layer == layer and pn.boundary == b and pn.rows == h.rows else false;
            o.pre_norm = null;
            if (comptime @hasDecl(G, "hcFusedPreNormed")) {
                if (pn_match) {
                    const low = try o.take(h.rows, c.lowrank);
                    const mixed = try o.take(h.rows, c.hidden);
                    const inj_t: ?Tensor = if (inject) try o.take(h.rows, c.streams) else null;
                    const up_t: ?Tensor = if (h.rows >= 5) try o.take(@min(h.rows, 128), c.wide()) else null;
                    if (try o.gpu.hcFusedPreNormed(o.hc(layer, b), h.rows, low, mixed, inj_t, up_t)) {
                        try o.maybeTapMixed(layer, b, mixed);
                        return .{ .mixed = mixed, .injection = inj_t };
                    }
                    try o.scratch.rewind(mark);
                }
            }
            const normed = try o.take(h.rows, c.wide());
            const low = try o.take(h.rows, c.lowrank);
            const mixed = try o.take(h.rows, c.hidden);
            const inj_t: ?Tensor = if (inject) try o.take(h.rows, c.streams) else null;
            const up_t: ?Tensor = if (h.rows >= 5) try o.take(@min(h.rows, 128), c.wide()) else null;
            if (try o.gpu.hcFused(o.hc(layer, b), h, normed, low, mixed, inj_t, up_t, c.eps)) {
                try o.maybeTapMixed(layer, b, mixed);
                return .{ .mixed = mixed, .injection = inj_t };
            }
            try o.scratch.rewind(mark);
            return null;
        }
        pub fn hcNorm(o: *Self, layer: usize, b: graph.Boundary, h: Tensor, hidden: usize, eps: f32) !Tensor {
            if (hidden != o.model.c.hidden or h.width != o.model.c.wide()) return error.Qwen4HcGeometry;
            o.part = switch (b) {
                .attention => .hc_attention,
                .mlp => .hc_mlp,
                .readout => .readout,
            };
            try o.at(o.part);
            const sums = try o.scratch.take(h.rows, h.width / 256, .f32);
            const out = try o.take(h.rows, h.width);
            try o.gpu.hcNorm(o.hc(layer, b).norm, h, sums, out, eps);
            o.trace_layer = if (b == .readout) null else layer;
            o.trace_scope = hcScope(b);
            try o.note(o.trace_layer, o.trace_scope, "sums", sums);
            try o.note(o.trace_layer, o.trace_scope, "norm", out);
            return out;
        }
        pub fn hcProject(o: *Self, layer: usize, b: graph.Boundary, p: graph.Projection, x: Tensor) !Tensor {
            const h = o.hc(layer, b);
            const out = try o.project(switch (p) {
                .down => h.down,
                .up => h.up,
                .inject => h.inject orelse return error.Qwen4InjectionMissing,
                else => return error.Qwen4ProjectionRole,
            }, x);
            try o.note(if (b == .readout) null else layer, hcScope(b), if (p == .inject) "raw_inject" else @tagName(p), out);
            return out;
        }
        pub fn hcActivate(o: *Self, x: Tensor, streams: usize) !Tensor {
            return o.activate(x, streams, false);
        }
        pub fn hcInjection(o: *Self, x: Tensor, streams: usize) !Tensor {
            return o.activate(x, streams, true);
        }
        fn activate(o: *Self, x: Tensor, streams: usize, injection: bool) !Tensor {
            if (streams != o.model.c.streams) return error.Qwen4HcGeometry;
            const out = try o.take(x.rows, x.width);
            try o.gpu.hcActivation(x, out, streams, injection);
            try o.note(o.trace_layer, o.trace_scope, if (injection) "injection" else "low", out);
            return out;
        }
        pub fn hcMix(o: *Self, up: Tensor, normed: Tensor, streams: usize) !Tensor {
            if (streams != o.model.c.streams or up.rows != normed.rows or up.width != normed.width) return error.Qwen4HcGeometry;
            const out = try o.take(up.rows, o.model.c.hidden);
            const sums = try o.scratch.take(up.rows, o.model.c.hidden / 32, .f32);
            try o.gpu.hcMix(up, normed, out, sums);
            try o.note(o.trace_layer, o.trace_scope, "mix", out);
            const boundary: graph.Boundary = if (o.trace_layer == null) .readout else if (std.mem.eql(u8, o.trace_scope, "mlp_hyper_connection")) .mlp else .attention;
            try o.maybeTapMixed(o.trace_layer orelse 0, boundary, out);
            return out;
        }
        pub fn writeback(o: *Self, h: Tensor, branch: Tensor, injection: Tensor) !Tensor {
            // The residual is the only live input after its boundary, so this is the declared exact in-place view.
            o.pre_norm = null;
            try o.at(o.part);
            try o.gpu.writeback(h, branch, injection, h);
            try o.note(o.trace_layer, o.trace_scope, "residual", h);
            return h;
        }
        pub fn writebackNext(o: *Self, h: Tensor, branch: Tensor, injection: Tensor, next_layer: usize, next_b: graph.Boundary) !Tensor {
            if (comptime @hasDecl(G, "hcWritebackNorm")) {
                if (o.trace == null) {
                    try o.at(o.part);
                    if (try o.gpu.hcWritebackNorm(h, branch, injection, o.hc(next_layer, next_b).norm, o.model.c.eps)) {
                        o.pre_norm = .{ .layer = next_layer, .boundary = next_b, .rows = h.rows };
                        return h;
                    }
                }
            }
            return o.writeback(h, branch, injection);
        }
        pub fn denseProject(o: *Self, layer: usize, p: graph.Projection, x: Tensor) !Tensor {
            const d = o.model.layers[layer].dense orelse return error.Qwen4ProjectionRole;
            const out = try o.project(switch (p) {
                .gate => d.gate,
                .value => d.up,
                .output => d.down,
                else => return error.Qwen4ProjectionRole,
            }, x);
            try o.note(layer, "mlp", if (p == .value) "up" else @tagName(p), out);
            return out;
        }
        pub fn swiglu(o: *Self, gate: Tensor, up: Tensor) !Tensor {
            if (gate.rows != up.rows or gate.width != up.width) return error.Qwen4DenseShape;
            const out = try o.take(gate.rows, gate.width);
            try o.gpu.swiglu(gate, up, out);
            try o.note(o.trace_layer, "mlp", "act", out);
            return out;
        }
        /// Different quantization recipes project separately; queue-ordered row copies form the kernel's input pack.
        pub fn pack(o: *Self, x: Tensor, matrices: []const Model.Matrix) !Tensor {
            var width: usize = 0;
            for (matrices) |m| width = try std.math.add(usize, width, @intCast(m.params.n));
            const out = try o.take(x.rows, width);
            if (comptime @hasDecl(G, "projectPacked")) {
                if (try o.gpu.projectPacked(matrices, x, out)) return out;
            }
            // One row's columns are contiguous, so on Metal and CUDA each product is written into its own slice.
            if (x.rows == 1 and G.kind != .vulkan) {
                var col: usize = 0;
                for (matrices) |m| {
                    if (x.width != m.params.k or x.kind != .bf16) return error.Qwen4ProjectionShape;
                    const n: usize = @intCast(m.params.n);
                    try o.gpu.project(m, x, .{ .buffer = out.buffer, .offset = out.offset + col * 2, .rows = 1, .width = n, .kind = .bf16 });
                    col += n;
                }
                return out;
            }
            const mark = o.scratch.used;
            var col: usize = 0;
            for (matrices) |m| {
                const y = try o.project(m, x);
                for (0..x.rows) |r| try o.scratch.backend.copy(out.buffer, out.offset + (r * width + col) * 2, y.buffer, y.offset + r * y.width * 2, y.width * 2);
                col += y.width;
                try o.scratch.rewind(mark);
            }
            return out;
        }
        pub fn delta(o: *Self, layer: usize, state: anytype, x: Tensor) !Tensor {
            const w = switch (o.model.layers[layer].mixer) {
                .linear => |w| w,
                else => return error.Qwen4LayerKind,
            };
            try o.at(.gdn);
            const input = try o.pack(x, &.{ w.qkv, w.z, w.b, w.a });
            try o.note(layer, "linear_attn", "projections", input);
            const out = try o.take(x.rows, o.model.c.valueWidth());
            const sums = try o.scratch.take(x.rows, o.model.c.valueWidth() / 32, .f32);
            if (@hasDecl(@TypeOf(state.*), "segments")) {
                var off: usize = 0;
                for (state.segments()) |seg| {
                    const n = seg.tokens.len;
                    try o.gpu.delta(w, seg.state, layer, try input.subRows(off, n), try out.subRows(off, n), try sums.subRows(off, n));
                    off += n;
                }
            } else try o.gpu.delta(w, state, layer, input, out, sums);
            try state.captured(layer);
            try o.note(layer, "linear_attn", "gated", out);
            const y = try o.project(w.out, out);
            try o.note(layer, "linear_attn", "output", y);
            return y;
        }
        pub fn indexed(o: *Self, layer: usize, state: anytype, x: Tensor) !Tensor {
            const w = switch (o.model.layers[layer].mixer) {
                .indexed => |w| w,
                else => return error.Qwen4LayerKind,
            };
            try o.at(.qsa);
            const input = try o.pack(x, &.{ w.q, w.k, w.v, w.index });
            try o.note(layer, "self_attn", "projections", input);
            const out = try o.take(x.rows, o.model.c.heads * o.model.c.head_dim);
            if (@hasDecl(@TypeOf(state.*), "segments")) {
                var off: usize = 0;
                for (state.segments()) |seg| {
                    const n = seg.tokens.len;
                    try o.gpu.indexed(o.scratch, w, seg.state, layer, try input.subRows(off, n), try out.subRows(off, n));
                    off += n;
                }
            } else try o.gpu.indexed(o.scratch, w, state, layer, input, out);
            try state.captured(layer);
            try o.note(layer, "self_attn", "gated", out);
            const y = try o.project(w.out, out);
            try o.note(layer, "self_attn", "output", y);
            return y;
        }
        pub fn ple(o: *Self, layer: usize, state: anytype, tokens: []const u32, h: Tensor) !Tensor {
            const w = o.model.layers[layer].ple orelse return error.Qwen4PleMissing;
            try o.at(.ple);
            const c = o.model.c;
            const embedding = try o.take(tokens.len, c.ple_dim);
            if (@hasDecl(@TypeOf(state.*), "segments")) {
                var off: usize = 0;
                for (state.segments()) |seg| {
                    try o.lexicalRows(w, seg.state.history(), seg.tokens, embedding, off);
                    off += seg.tokens.len;
                }
            } else try o.lexicalRows(w, state.history(), tokens, embedding, 0);
            try o.note(layer, "ple", "embedding", embedding);
            const projections = try o.pack(embedding, &.{ w.key, w.value });
            try o.note(layer, "ple", "projections", projections);
            const gated = try o.take(h.rows, h.width);
            const normed = try o.take(h.rows, h.width);
            const tail_rows = (c.ple_conv - 1) * c.ngram;
            if (@hasDecl(@TypeOf(state.*), "segments")) {
                var off: usize = 0;
                for (state.segments()) |seg| {
                    const n = seg.tokens.len;
                    const cin = try o.take(tail_rows + n, h.width);
                    try o.gpu.ple(o.scratch, w, seg.state, layer, try projections.subRows(off, n), try h.subRows(off, n), try gated.subRows(off, n), try normed.subRows(off, n), cin);
                    off += n;
                }
            } else {
                const cin = try o.take(tail_rows + h.rows, h.width);
                try o.gpu.ple(o.scratch, w, state, layer, projections, h, gated, normed, cin);
            }
            try o.note(layer, "ple", "gated", gated);
            try o.note(layer, "ple", "normed", normed);
            try o.note(layer, "ple", "residual", h);
            return h;
        }
        fn lexicalRows(o: *Self, w: Model.Ple, history: []const u32, tokens: []const u32, embedding: Tensor, offset: usize) !void {
            const c = o.model.c;
            const heads = (c.ngram - 1) * c.ngram_heads;
            const width = c.ple_dim / heads;
            const ids_all = try o.host.alloc(usize, try std.math.mul(usize, tokens.len, heads));
            defer o.host.free(ids_all);
            const tail = try o.host.alloc(u32, c.ngram - 1);
            defer o.host.free(tail);
            @memset(tail, @intCast(c.ple_eos));
            const kept = @min(tail.len, history.len);
            @memcpy(tail[tail.len - kept ..], history[history.len - kept ..]);
            for (tokens, 0..) |token, r| {
                try w.policy.step(tail, token, ids_all[r * heads ..][0..heads]);
            }
            if (comptime @hasDecl(B, "beginStage")) {
                const count = try std.math.mul(usize, tokens.len, c.ple_dim);
                const stage = try o.scratch.backend.beginStage(count * 2);
                errdefer o.scratch.backend.release(stage);
                const dst: [*]u16 = @ptrCast(@alignCast(stage.contents()));
                try o.model.weights.lookupPleBatch(w.table, ids_all, tokens.len, heads, width, dst[0..count], o.problem);
                try o.scratch.backend.commitStage(embedding.buffer, embedding.offset + offset * c.ple_dim * 2, stage, count * 2);
            } else {
                const row = try o.host.alloc(u16, try std.math.mul(usize, tokens.len, c.ple_dim));
                defer o.host.free(row);
                try o.model.weights.lookupPleBatch(w.table, ids_all, tokens.len, heads, width, row, o.problem);
                try o.scratch.backend.write(embedding.buffer, embedding.offset + offset * c.ple_dim * 2, std.mem.sliceAsBytes(row));
            }
        }
        pub fn head(o: *Self, x: Tensor) !Tensor {
            try o.at(.head);
            const rows = try o.head_rows.range(x.rows);
            if (rows.count == 0) return .{ .buffer = x.buffer, .offset = x.offset, .rows = 0, .width = o.model.c.vocab, .kind = .bf16 };
            const y = try o.project(o.model.head, try x.subRows(rows.start, rows.count));
            try o.note(null, "", "head", y);
            return y;
        }
        pub fn routed(o: *Self, layer: usize, x: Tensor) !Tensor {
            if (!@hasDecl(G, "expertsForward")) return error.Qwen4RoutedLayer;
            const l = o.model.layers[layer];
            const router_w = l.router orelse return error.Qwen4RoutedLayer;
            const shared_router_w = l.shared_router orelse return error.Qwen4RoutedLayer;
            if (comptime @hasDecl(G, "routedFused")) {
                if (l.dense) |dense| {
                    try o.at(.experts);
                    const mark = o.scratch.used;
                    const logits = try o.take(x.rows, @intCast(router_w.params.n));
                    const shared_gate = try o.take(x.rows, @intCast(shared_router_w.params.n));
                    const shared_g = try o.take(x.rows, @intCast(dense.gate.params.n));
                    const shared_u = try o.take(x.rows, @intCast(dense.up.params.n));
                    const shared_act = try o.take(x.rows, @intCast(dense.gate.params.n));
                    const shared = try o.take(x.rows, x.width);
                    const top = o.model.c.top_k;
                    const picks = try o.scratch.take(x.rows, top, .i32);
                    const weights = try o.take(x.rows, top);
                    const y = try o.take(x.rows, x.width);
                    if (try o.gpu.routedFused(layer, router_w, shared_router_w, dense, x, logits, shared_gate, shared_g, shared_u, shared_act, shared, picks, weights, y)) {
                        return y;
                    }
                    try o.scratch.rewind(mark);
                }
            }
            try o.at(.router);
            const router_pair = blk: {
                if (comptime @hasDecl(G, "projectPair")) {
                    const mark = o.scratch.used;
                    const l0 = try o.take(x.rows, @intCast(router_w.params.n));
                    const l1 = try o.take(x.rows, @intCast(shared_router_w.params.n));
                    if (try o.gpu.projectPair(router_w, shared_router_w, x, l0, l1)) break :blk .{ l0, l1 };
                    try o.scratch.rewind(mark);
                }
                break :blk .{ try o.project(router_w, x), try o.project(shared_router_w, x) };
            };
            const logits = router_pair[0];
            const shared_gate = router_pair[1];
            try o.at(.shared_expert);
            const shared = if (l.dense) |dense| blk: {
                const gu = act_blk: {
                    if (comptime @hasDecl(G, "sharedGuSwiglu")) {
                        const mark = o.scratch.used;
                        const act_t = try o.take(x.rows, @intCast(dense.gate.params.n));
                        if (try o.gpu.sharedGuSwiglu(dense.gate, dense.up, x, act_t)) break :act_blk act_t;
                        try o.scratch.rewind(mark);
                    }
                    const gu_pair = gu: {
                        if (comptime @hasDecl(G, "projectPair")) {
                            const mark = o.scratch.used;
                            const gate_t = try o.take(x.rows, @intCast(dense.gate.params.n));
                            const up_t = try o.take(x.rows, @intCast(dense.up.params.n));
                            if (try o.gpu.projectPair(dense.gate, dense.up, x, gate_t, up_t)) break :gu .{ gate_t, up_t };
                            try o.scratch.rewind(mark);
                        }
                        break :gu .{ try o.project(dense.gate, x), try o.project(dense.up, x) };
                    };
                    break :act_blk try o.swiglu(gu_pair[0], gu_pair[1]);
                };
                break :blk try o.project(dense.down, gu);
            } else blk: {
                if (!@hasDecl(G, "sharedExpertForward")) return error.Qwen4RoutedLayer;
                const out = try o.take(x.rows, x.width);
                const act = try o.take(x.rows, o.model.c.intermediate);
                try o.gpu.sharedExpertForward(layer, x, act, out);
                break :blk out;
            };
            const y = try o.take(x.rows, x.width);
            const top = o.model.c.top_k;
            const picks = try o.scratch.take(x.rows, top, .i32);
            const weights = try o.take(x.rows, top);
            const expert_out = try o.take(x.rows, top * x.width);
            const acts = try o.take(x.rows, top * o.model.c.intermediate);
            const moe = @import("moe_quant.zig");
            try moe.geometry(o.model.c);
            try moe.shape(x, x.rows, o.model.c.hidden, .bf16);
            try moe.shape(logits, x.rows, moe.experts, .bf16);
            try moe.shape(shared_gate, x.rows, 1, .bf16);
            try moe.shape(shared, x.rows, x.width, .bf16);
            try o.at(.experts);
            try o.gpu.expertsForward(layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
            return y;
        }
        fn maybeTapMixed(o: *Self, layer: usize, b: graph.Boundary, mixed: Tensor) !void {
            if (comptime !@hasDecl(G, "recordTap")) return;
            const dst = o.tap_buf orelse return;
            const tap_layer: u32 = if (b == .attention and layer > 0)
                @intCast(layer - 1)
            else if (b == .readout)
                @intCast(o.model.c.layers - 1)
            else
                return;
            for (o.tap_layers, 0..) |t, tap_idx| if (t == tap_layer) {
                try o.gpu.recordTap(mixed, dst, o.tap_layers.len, tap_idx);
                break;
            };
        }
        /// Every boundary writes the persistent residual in place before temporary ranges can be reused.
        pub fn finishLayer(o: *Self, h: Tensor) !void {
            const live = o.hidden orelse return error.Qwen4ResidualMissing;
            if (h.offset != live.offset or h.width != live.width or h.rows != live.rows) return error.Qwen4ResidualMoved;
            try o.scratch.rewind(o.layer_mark);
            o.layers_done += 1;
            if (comptime @hasDecl(G, "flush")) {
                const streaming = if (comptime @hasDecl(G, "isStreamingExl3")) o.gpu.isStreamingExl3() else false;
                if (!streaming and o.profile == null and o.trace == null and (o.layers_done == 1 or o.layers_done == 8 or o.layers_done == 20)) try o.gpu.flush();
            }
        }
    };
}
