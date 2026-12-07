//! The shared lane core schedules native forwards; this adapter owns only stable stream slots and draw handles.
const std = @import("std");
const cfg = @import("config.zig");
pub fn Adapter(comptime E: type, comptime D: type, comptime L: type) type {
    const be = L.backend;
    const B = E.Storage;
    const has_mtp = E.Gpu.kind == .metal and @hasDecl(B, "Metal");
    const MtpHead = if (has_mtp) @import("mtp_metal.zig").Head(B.Metal) else struct {
        pub const LaneBuf = struct {};
    };
    return struct {
        const Self = @This();
        pub const Stream = L.Stream;
        pub const Snap = @import("snapshot.zig").Snapshot(B);
        pub const Lane = struct {
            stream: ?*L.Stream = null,
            slot: ?*E.Slot = null,
            filled: usize = 0,
            handle: u64 = 0,
            value: ?u32 = null,
            mtp: ?MtpHead.LaneBuf = null,
        };
        a: std.mem.Allocator,
        e: *E,
        d: *D,
        lanes: []Lane,
        next_handle: u64 = 1,
        key: [32]u8,
        mtp: ?MtpHead = null,
        mtp_depth: u32 = 0,
        mtp_conf: f32 = 0.25,
        mtp_catch: ?B.Buffer = null,
        pub fn init(a: std.mem.Allocator, e: *E, d: *D) !Self {
            const lanes = try a.alloc(Lane, e.o.streams);
            @memset(lanes, .{});
            var h: std.crypto.hash.sha2.Sha256 = .init(.{});
            h.update("qwen4-bf16-hf-v1\x00");
            h.update(e.config_text);
            return .{ .a = a, .e = e, .d = d, .lanes = lanes, .key = h.finalResult() };
        }
        pub fn enableMtp(l: *Self, depth: u32, conf: f32) !bool {
            if (comptime !has_mtp) return false;
            if (depth == 0 or l.e.c.mtp_layers == 0) return false;
            var head = (try MtpHead.tryLoad(l.a, l.e.backend, &l.e.reader, &l.e.c, l.e.o.capacity, l.e.plan.rows)) orelse return false;
            errdefer head.deinitDrained();
            const catch_buf = try l.e.backend.allocate(l.e.o.window * l.e.c.wide() * 2);
            errdefer l.e.backend.release(catch_buf);
            var allocated: usize = 0;
            errdefer for (l.lanes[0..allocated]) |*lane| if (lane.mtp) |*lb| {
                head.freeLane(lb);
                lane.mtp = null;
            };
            for (l.lanes) |*lane| {
                lane.mtp = try head.allocLane();
                allocated += 1;
            }
            l.mtp = head;
            l.mtp_depth = @min(depth, @as(u32, @intCast(l.e.o.window - 1)));
            l.mtp_conf = conf;
            l.mtp_catch = catch_buf;
            l.e.hidden_capture = head.mtp_in;
            return true;
        }
        pub fn deinitDrained(l: *Self) void {
            if (comptime has_mtp) {
                l.e.hidden_capture = null;
                if (l.mtp) |*head| {
                    for (l.lanes) |*lane| if (lane.mtp) |*lb| {
                        head.freeLane(lb);
                        lane.mtp = null;
                    };
                    if (l.mtp_catch) |cb| l.e.backend.release(cb);
                    l.mtp_catch = null;
                    head.deinitDrained();
                    l.mtp = null;
                }
            }
            l.a.free(l.lanes);
            l.* = undefined;
        }
        pub fn facts(l: *const Self) L.Model {
            const has = l.mtp != null and l.mtp_depth > 0;
            return .{
                .exact_width = @intCast(l.e.o.window),
                .mtp = has,
                .speculate = has,
                .speculate_early = false,
                .drafts = if (has) l.mtp_depth else 0,
                .draft_probabilities = has,
                .hidden_rows = true,
                .batch_rows = @intCast(l.e.plan.rows),
                .max_streams = @intCast(l.lanes.len),
                .streams_exact = true,
                .copy_drafts = true,
            };
        }
        pub fn backend(l: *Self) be.Backend {
            return .{ .ptr = l, .vtable = &.{
                .prefill = prefill,
                .prefill_step = step,
                .cancel_prefill = cancelPrefill,
                .first = first,
                .first_masked = firstMasked,
                .queue = queue,
                .read = read,
                .verify = verify,
                .keep = keep,
                .draft = draft,
                .held = if (has_mtp) held else null,
                .probabilities = if (has_mtp) probabilities else null,
                .release = release,
                .reports_fill = true,
            } };
        }
        fn self(p: *anyopaque) *Self {
            return @ptrCast(@alignCast(p));
        }
        pub fn find(l: *Self, s: *L.Stream) !*Lane {
            for (l.lanes) |*lane| if (lane.stream == s) return lane;
            return error.Qwen4ForeignStream;
        }
        pub fn last(l: *Self, lane: *Lane) E.Tensor {
            return .{ .buffer = lane.slot.?.last, .offset = 0, .rows = 1, .width = l.e.c.vocab, .kind = .bf16 };
        }
        pub fn acquire(l: *Self, s: *L.Stream) !*Lane {
            if (!l.e.healthy()) return error.Qwen4EngineFailed;
            if (s.prompt_len == 0 or s.prompt_len > l.e.o.capacity or s.max_new > l.e.o.capacity - s.prompt_len) return error.Qwen4Context;
            if (s.images.len > 0 or s.embedding != null) return error.Qwen4TextOnly;
            if (s.logprobs != null or s.prompt_logprobs != null) return error.Qwen4LogprobsUnsupported;
            for (s.prompt()) |token| if (token >= l.e.c.vocab) return error.TokenOutOfRange;
            for (l.lanes) |*lane| if (lane.stream == null) {
                const slot = try l.e.lease();
                const saved_mtp = lane.mtp;
                lane.* = .{ .stream = s, .slot = slot, .mtp = saved_mtp };
                if (comptime has_mtp) {
                    if (l.mtp) |*head| if (lane.mtp) |*lb| try head.resetLane(lb);
                }
                if (s.reuse.saved) |ptr| {
                    const snap: *Snap = @ptrCast(@alignCast(ptr));
                    l.restore(lane, snap) catch |err| {
                        if (!l.e.healthy()) return err;
                        s.reuse_failed = true;
                        s.reuse_error = err;
                        try slot.state.reset();
                        slot.has_logits = false;
                    };
                }
                lane.filled = slot.state.pos;
                s.cached = @intCast(lane.filled);
                s.fill_at.store(@intCast(lane.filled), .release);
                return lane;
            };
            return error.Qwen4NoStreamSlot;
        }
        pub fn restore(l: *Self, lane: *Lane, snap: *Snap) !void {
            const slot = lane.slot.?;
            const s = lane.stream.?;
            try snap.admitRestore(&slot.state, l.key);
            if (!snap.last_valid or snap.at != s.reuse.at or snap.at > s.prompt_len or !std.mem.eql(u32, snap.tokens, s.prompt()[0..snap.at])) return error.Qwen4SnapshotPrefix;
            try l.e.gpu.begin();
            errdefer {
                l.e.fail();
                slot.state.poison();
                l.e.gpu.discard();
            }
            try snap.restoreWithLogits(&slot.state, l.key, l.last(lane));
            try l.e.gpu.submit();
            slot.has_logits = true;
            if (comptime has_mtp) {
                if (lane.mtp) |*lb| {
                    lb.valid = false;
                    lb.held_n = 0;
                }
            }
        }
        fn prefill(p: *anyopaque, s: *L.Stream) !void {
            while (!try step(p, s, 0)) {}
        }
        /// One prompt-pass chunk of the engine's own window. `_: u32` keeps that window's grid.
        fn step(p: *anyopaque, s: *L.Stream, _: u32) !bool {
            const l = self(p);
            const lane = l.find(s) catch try l.acquire(s);
            if (s.isCancelled()) {
                s.keepInterruptedPrefill(@intCast(lane.filled));
                return error.Cancelled;
            }
            if (lane.filled == s.prompt_len) return true;
            var end = @min(s.prompt_len, lane.filled + l.e.o.window);
            for (s.chunks) |cut| if (cut > lane.filled) {
                end = @min(end, cut);
                break;
            };
            for (s.reuse.marks) |cut| if (cut > lane.filled) {
                end = @min(end, cut);
                break;
            };
            var problem: cfg.Problem = .{};
            const n = end - lane.filled;
            try l.e.forward(&.{.{ .state = &lane.slot.?.state, .tokens = s.prompt()[lane.filled..end] }}, E.NoDraw{}, &problem);
            try l.e.keep(lane.slot.?, n);
            if (comptime has_mtp) {
                if (l.mtp) |*head| if (lane.mtp) |*lb| {
                    const wide_bytes = l.e.c.wide() * 2;
                    if (lane.filled == 0) {
                        if (n > 1) {
                            try head.stepWithKv(lb.kv, &l.e.gpu, &l.e.model, &l.e.scratch, l.a, &problem, head.mtp_in, 0, s.prompt()[1..end], 0, false, false);
                        }
                        try l.e.backend.copy(lb.prev_h, 0, head.mtp_in, (n - 1) * wide_bytes, wide_bytes);
                        lb.valid = true;
                        lb.mtp_pos = end - 1;
                    } else if (lb.valid) {
                        const cb = l.mtp_catch.?;
                        try l.e.backend.copy(cb, 0, lb.prev_h, 0, wide_bytes);
                        if (n > 1) {
                            try l.e.backend.copy(cb, wide_bytes, head.mtp_in, 0, (n - 1) * wide_bytes);
                        }
                        try head.stepWithKv(lb.kv, &l.e.gpu, &l.e.model, &l.e.scratch, l.a, &problem, cb, 0, s.prompt()[lane.filled..end], lane.filled - 1, false, false);
                        try l.e.backend.copy(lb.prev_h, 0, head.mtp_in, (n - 1) * wide_bytes, wide_bytes);
                        lb.mtp_pos = end - 1;
                    }
                };
            }
            l.e.backend.drain() catch |err| {
                l.e.fail();
                return err;
            };
            if (comptime E.Gpu.kind == .metal) L.prefill_widths.completed(l.a, s, end - lane.filled);
            lane.filled = end;
            s.fill_at.store(@intCast(end), .release);
            for (s.reuse.marks) |cut| if (cut == end) {
                if (s.reuse.hook) |hook| hook.at(hook.ptr, s, @intCast(end));
                break;
            };
            return end == s.prompt_len;
        }
        fn cancelPrefill(p: *anyopaque, s: *L.Stream) !void {
            const l = self(p);
            const lane = try l.find(s);
            s.keepInterruptedPrefill(@intCast(lane.filled));
        }
        fn allocateHandle(l: *Self, lane: *Lane) !u64 {
            if (l.next_handle == std.math.maxInt(u64)) return error.Qwen4DrawHandleExhausted;
            lane.handle = l.next_handle;
            l.next_handle += 1;
            lane.value = null;
            return lane.handle;
        }
        fn outputOffset(l: *Self, lane: *Lane) usize {
            return (l.d.rows + (@intFromPtr(lane) - @intFromPtr(l.lanes.ptr)) / @sizeOf(Lane)) * 4;
        }
        fn first(p: *anyopaque, s: *L.Stream, pos: u64) !u64 {
            return firstMasked(p, s, pos, &.{});
        }
        fn firstMasked(p: *anyopaque, s: *L.Stream, pos: u64, bits: []const u32) !u64 {
            const l = self(p);
            const lane = try l.find(s);
            const slot = lane.slot.?;
            if (!l.e.healthy()) return error.Qwen4EngineFailed;
            if (!slot.has_logits or slot.state.pos != s.prompt_len or pos != s.prompt_len) return error.Qwen4FirstPosition;
            try @import("draw_inputs.zig").check(l.e.c.vocab, &.{pos}, s.sampling, bits);
            const handle = try l.allocateHandle(lane);
            try l.e.gpu.begin();
            errdefer {
                l.e.fail();
                l.e.gpu.discard();
            }
            try l.e.scratch.rewind(0);
            const x = try l.e.scratch.take(1, l.e.c.vocab, .bf16);
            try l.e.backend.copy(x.buffer, x.offset, slot.last, 0, try x.bytes());
            try l.d.draw(x, l.outputOffset(lane), &.{pos}, s.sampling, bits);
            try l.e.gpu.submit();
            return handle;
        }
        fn queue(p: *anyopaque, s: *L.Stream, feed: be.Feed, pos: u64) !u64 {
            const l = self(p);
            const lane = try l.find(s);
            const value = switch (feed) {
                .value => |v| v,
                .handle => |h| try read(p, h),
            };
            const tokens = [_]u32{value};
            var problem: cfg.Problem = .{};
            if (pos != lane.slot.?.state.pos + 1) return error.Qwen4DrawPosition;
            const handle = try l.allocateHandle(lane);
            const Draw = struct {
                l: *Self,
                lane: *Lane,
                position: u64,
                pub fn encode(c: @This(), _: *E.Gpu, x: E.Tensor, _: []const E.Segment) !void {
                    try c.l.d.draw(x, c.l.outputOffset(c.lane), &.{c.position}, c.lane.stream.?.sampling, &.{});
                }
            };
            try l.e.forward(&.{.{ .state = &lane.slot.?.state, .tokens = &tokens }}, Draw{ .l = l, .lane = lane, .position = pos }, &problem);
            try l.e.keep(lane.slot.?, 1);
            return handle;
        }
        fn read(p: *anyopaque, h: u64) !u32 {
            const l = self(p);
            if (!l.e.healthy()) return error.Qwen4EngineFailed;
            for (l.lanes) |*lane| if (lane.stream != null and lane.handle == h and h != 0) {
                if (lane.value) |v| return v;
                var out: [1]u32 = undefined;
                l.d.read(l.outputOffset(lane), &out) catch |err| {
                    l.e.fail();
                    return err;
                };
                lane.value = out[0];
                return out[0];
            };
            return error.Qwen4StaleDrawHandle;
        }
        fn verify(p: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
            const l = self(p);
            if (windows.len == 0 or windows.len != out.len or windows.len > l.lanes.len) return error.Qwen4VerifyShape;
            var segments: [128]E.Segment = undefined;
            var tokens: [128]u32 = undefined;
            var count: usize = 0;
            for (windows, out, 0..) |w, result, i| {
                const lane = try l.find(w.stream);
                const n = w.rows();
                for (windows[0..i]) |prior| if (prior.stream == w.stream) return error.Qwen4DuplicateStream;
                const state = &lane.slot.?.state;
                if (state.phase != .ready and state.phase != .verified) return error.Qwen4StatePhase;
                if (n > state.layout.capacity - state.pos) return error.Qwen4StateCapacity;
                if (w.pending >= l.e.c.vocab) return error.TokenOutOfRange;
                for (w.tokens) |token| if (token >= l.e.c.vocab) return error.TokenOutOfRange;
                if (w.early) return error.Qwen4NoDraftHead;
                if (w.held > 0) {
                    if (comptime !has_mtp) return error.Qwen4NoDraftHead;
                    if (l.mtp == null or lane.mtp == null or w.held > lane.mtp.?.held_n or w.tokens.len != 0) return error.Qwen4NoDraftHead;
                }
                const draft_len = @as(usize, w.held) + w.tokens.len;
                if (n > l.e.o.window or n > tokens.len - count or w.positions.len != n or result.sampled.len != n or result.drafts.len != draft_len or result.rows.len != 0) return error.Qwen4VerifyShape;
                if (w.parents) |parents| {
                    if (parents.len != n) return error.Qwen4VerifyShape;
                    for (parents, 0..) |parent, r| if (parent != @as(i32, @intCast(r)) - 1) return error.Qwen4TreeUnsupported;
                }
                for (w.positions, 0..) |pos, r| if (pos != lane.slot.?.state.pos + r + 1) return error.Qwen4DrawPosition;
                try @import("draw_inputs.zig").check(l.e.c.vocab, w.positions, w.stream.sampling, w.masks);
                tokens[count] = w.pending;
                if (comptime has_mtp) {
                    if (w.held > 0) @memcpy(tokens[count + 1 ..][0..w.held], lane.mtp.?.held[0..w.held]);
                }
                if (w.tokens.len > 0) @memcpy(tokens[count + 1 + w.held ..][0..w.tokens.len], w.tokens);
                segments[i] = .{ .state = &lane.slot.?.state, .tokens = tokens[count..][0..n] };
                count += n;
            }
            const Draw = struct {
                l: *Self,
                windows: []const be.Window,
                pub fn encode(c: @This(), _: *E.Gpu, x: E.Tensor, _: []const E.Segment) !void {
                    var off: usize = 0;
                    for (c.windows) |w| {
                        try c.l.d.draw(try x.subRows(off, w.rows()), off * 4, w.positions, w.stream.sampling, w.masks);
                        off += w.rows();
                    }
                }
            };
            // A lone fully accepted window needs no keep callback; settle it before reusing its saved row frames.
            for (segments[0..windows.len]) |seg| if (seg.state.phase == .verified) try l.e.keep((try l.e.slotOf(seg.state)), seg.state.rows);
            var problem: cfg.Problem = .{};
            try l.e.forward(segments[0..windows.len], Draw{ .l = l, .windows = windows }, &problem);
            if (comptime has_mtp) {
                if (l.mtp) |*head| {
                    const wide_bytes = l.e.c.wide() * 2;
                    var hoff: usize = 0;
                    for (windows) |w| {
                        const lane = try l.find(w.stream);
                        if (lane.mtp) |*lb| {
                            try l.e.backend.copy(lb.verify_h, 0, head.mtp_in, hoff * wide_bytes, w.rows() * wide_bytes);
                        }
                        hoff += w.rows();
                    }
                }
            }
            var sampled: [128]u32 = undefined;
            l.d.read(0, sampled[0..count]) catch |err| {
                l.e.fail();
                return err;
            };
            var off: usize = 0;
            for (windows, out) |w, result| {
                @memcpy(result.sampled, sampled[off..][0..w.rows()]);
                @memcpy(result.drafts, tokens[off + 1 ..][0..result.drafts.len]);
                off += w.rows();
            }
        }
        fn keep(p: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
            const l = self(p);
            if (windows.len != paths.len) return error.Qwen4VerifyShape;
            for (windows, paths) |w, path| {
                if (path.len > w.rows()) return error.Qwen4KeepPath;
                for (path, 0..) |row, i| if (row != i) return error.Qwen4KeepPath;
                _ = try l.find(w.stream);
            }
            for (windows, paths) |w, path| try l.e.keep((try l.find(w.stream)).slot.?, path.len);
        }
        fn draft(p: *anyopaque, requests: []const be.DraftRequest) !void {
            const l = self(p);
            if (comptime !has_mtp) {
                for (requests) |r| if (r.depth != 0 or r.lanes != null or r.early) return error.Qwen4NoDraftHead;
                return;
            }
            const head = &(l.mtp orelse {
                for (requests) |r| if (r.depth != 0 or r.lanes != null or r.early) return error.Qwen4NoDraftHead;
                return;
            });
            const wide_bytes = l.e.c.wide() * 2;
            var problem: cfg.Problem = .{};
            for (requests) |r| {
                if (r.lanes != null or r.early) return error.Qwen4NoDraftHead;
                const lane = try l.find(r.stream);
                const lb = &(lane.mtp orelse return error.Qwen4NoDraftHead);
                lb.held_n = 0;
                if (!lb.valid) continue;
                var seed_tok: u32 = 0;
                if (r.rows) |rows| {
                    if (rows.len == 0 or r.follow.len < rows.len) return error.Qwen4VerifyShape;
                    const acc_drafts = rows.len - 1;
                    if (acc_drafts > 0) {
                        try head.stepWithKv(lb.kv, &l.e.gpu, &l.e.model, &l.e.scratch, l.a, &problem, lb.verify_h, 0, r.follow[0..acc_drafts], lb.mtp_pos + 1, false, false);
                    }
                    try l.e.backend.copy(lb.prev_h, 0, lb.verify_h, acc_drafts * wide_bytes, wide_bytes);
                    lb.mtp_pos += rows.len;
                    seed_tok = r.follow[acc_drafts];
                } else {
                    if (r.follow.len > 0) {
                        seed_tok = r.follow[r.follow.len - 1];
                    } else if (r.first) |feed| {
                        seed_tok = switch (feed) {
                            .value => |v| v,
                            .handle => |h| try read(p, h),
                        };
                    } else return error.Qwen4VerifyShape;
                }
                const lim = @min(r.depth, l.mtp_depth);
                if (lim == 0) continue;
                const stop_p: f32 = if (r.rows != null) l.mtp_conf else 0.0;
                var d: u32 = 0;
                while (d < lim) : (d += 1) {
                    const tok_arr = [_]u32{if (d == 0) seed_tok else lb.held[d - 1]};
                    const in_buf = if (d == 0) lb.prev_h else head.mtp_out;
                    try head.stepWithKv(lb.kv, &l.e.gpu, &l.e.model, &l.e.scratch, l.a, &problem, in_buf, 0, &tok_arr, lb.mtp_pos + d, true, true);
                    try l.e.backend.drain();
                    const prop = head.readProposal();
                    if (prop.prob < stop_p and d > 0) break;
                    lb.held[d] = prop.token;
                    lb.held_probs[d] = @floatCast(prop.prob);
                    lb.held_n = d + 1;
                    if (prop.prob < stop_p) break;
                }
            }
        }
        fn held(p: *anyopaque, s: *L.Stream, out: []u32) !void {
            const l = self(p);
            const lane = try l.find(s);
            const lb = lane.mtp orelse return error.Qwen4NoDraftHead;
            if (out.len > lb.held_n) return error.Qwen4VerifyShape;
            @memcpy(out, lb.held[0..out.len]);
        }
        fn probabilities(p: *anyopaque, s: *L.Stream, out: []f64) !bool {
            const l = self(p);
            if (l.mtp == null) return false;
            const lane = try l.find(s);
            const lb = lane.mtp orelse return false;
            if (!lb.valid or lb.held_n == 0) return false;
            const n = @min(out.len, @as(usize, lb.held_n));
            @memcpy(out[0..n], lb.held_probs[0..n]);
            if (n < out.len) {
                @memset(out[n..], 0.0);
                s.draft_chances_cut = n;
            }
            return true;
        }
        fn release(p: *anyopaque, s: *L.Stream) void {
            const l = self(p);
            const lane = l.find(s) catch return;
            l.e.release(lane.slot.?) catch {
                l.e.fail();
            };
            const saved_mtp = lane.mtp;
            lane.* = .{ .mtp = saved_mtp };
        }
    };
}
