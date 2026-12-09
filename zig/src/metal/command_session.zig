//! One queue's compute/blit order and retained command buffers, with nonblocking retirement and sticky device faults.
const std = @import("std");
pub fn Session(comptime M: type) type {
    return struct {
        const Self = @This();
        a: std.mem.Allocator,
        queue: M.Queue,
        active: ?M.CommandBuffer = null,
        encoding: ?M.ComputeEncoder = null,
        blitting: ?M.BlitEncoder = null,
        pool: ?M.objc.Pool = null,
        pending: std.ArrayList(M.CommandBuffer) = .empty,
        failed: bool = false,
        round_open: bool = false,
        pub fn init(a: std.mem.Allocator, queue: M.Queue) Self {
            return .{ .a = a, .queue = queue };
        }
        pub fn roundBegin(s: *Self, name: []const u8) void {
            if (comptime @hasDecl(M.Queue, "roundBegin")) {
                if (!s.round_open) {
                    s.queue.roundBegin(name);
                    s.round_open = true;
                }
            }
        }
        pub fn begin(s: *Self) !void {
            if (s.active != null) return error.MetalCommandActive;
            try s.poll();
            if (s.failed) return error.MetalDeviceFailed;
            s.pool = M.objc.Pool.push();
            s.active = s.queue.commandBuffer().retain();
        }
        fn endCompute(s: *Self) void {
            if (s.encoding) |e| {
                e.end();
                s.encoding = null;
            }
        }
        fn endBlit(s: *Self) void {
            if (s.blitting) |e| {
                e.end();
                s.blitting = null;
            }
        }
        pub fn encoder(s: *Self) !M.ComputeEncoder {
            if (s.failed) return error.MetalDeviceFailed;
            const cb = s.active orelse return error.MetalCommandMissing;
            s.endBlit();
            if (s.encoding == null) s.encoding = cb.compute(.concurrent);
            return s.encoding.?;
        }
        fn blitEncoder(s: *Self) M.BlitEncoder {
            s.endCompute();
            if (s.blitting == null) s.blitting = s.active.?.blit();
            return s.blitting.?;
        }
        /// Non-blocking mid-pass split: commits work encoded so far and opens the next buffer so CPU/GPU overlap.
        pub fn flush(s: *Self) !void {
            try s.submit();
            try s.begin();
        }
        /// Wait for a specific previously-submitted command buffer without waiting for later queued buffers.
        pub fn waitOnly(s: *Self, target: M.CommandBuffer) !void {
            if (s.failed) return error.MetalDeviceFailed;
            try target.waitWithin(@import("command.zig").wait_ms);
        }
        /// Transfer the retained command buffer after list admission; failures remain owned.
        pub fn submit(s: *Self) !void {
            if (s.failed) return error.MetalDeviceFailed;
            const cb = s.active orelse return error.MetalCommandMissing;
            s.endCompute();
            s.endBlit();
            try s.pending.ensureUnusedCapacity(s.a, 1);
            s.pending.appendAssumeCapacity(cb);
            cb.commit();
            s.active = null;
            s.pool.?.pop();
            s.pool = null;
        }
        /// Diagnostic split: commit the open buffer, wait for every pending one, reopen, and return its GPU seconds.
        pub fn cut(s: *Self) !f64 {
            const cb = (s.active orelse return error.MetalCommandMissing).retain();
            defer cb.release();
            try s.submit();
            try s.drain();
            const seconds = cb.gpuSeconds();
            try s.begin();
            return seconds;
        }
        pub fn discard(s: *Self) void {
            s.endCompute();
            s.endBlit();
            if (s.active) |cb| cb.release();
            s.active = null;
            if (s.pool) |pool| pool.pop();
            s.pool = null;
        }
        pub fn copy(s: *Self, to: M.Buffer, to_offset: usize, from: M.Buffer, from_offset: usize, n: usize) !void {
            if (s.failed) return error.MetalDeviceFailed;
            if (n == 0) return;
            const own = s.active == null;
            if (own) try s.begin();
            errdefer if (own) s.discard();
            const e = s.blitEncoder();
            e.copy(from, from_offset, to, to_offset, n);
            if (own) try s.submit();
        }
        pub fn zero(s: *Self, b: M.Buffer, offset: usize, n: usize) !void {
            if (s.failed) return error.MetalDeviceFailed;
            if (n == 0) return;
            const own = s.active == null;
            if (own) try s.begin();
            errdefer if (own) s.discard();
            const e = s.blitEncoder();
            e.fill(b, offset, n, 0);
            if (own) try s.submit();
        }
        fn retire(s: *Self, wait: bool) !void {
            var bad = false;
            while (s.pending.items.len > 0) {
                const cb = s.pending.items[0];
                if (wait) try cb.waitWithin(@import("command.zig").wait_ms); // a GPU that never signals fails the drain by name
                const status = cb.status();
                if (status != .completed and status != .@"error") break;
                bad = bad or cb.failure() != null;
                cb.release();
                _ = s.pending.orderedRemove(0);
            }
            s.failed = s.failed or bad;
            if (bad) return error.MetalDeviceFailed;
        }
        /// A failed completion poisons later submissions. Poll never waits.
        pub fn poll(s: *Self) !void {
            return s.retire(false);
        }
        pub fn drain(s: *Self) !void {
            if (s.active != null) return error.MetalCommandUnsubmitted;
            try s.retire(true);
            if (s.pending.items.len != 0) return error.MetalCommandIncomplete;
            if (comptime @hasDecl(M.Queue, "roundEnd")) {
                if (s.round_open) {
                    s.queue.roundEnd();
                    s.round_open = false;
                }
            }
        }
        /// A reported completed fault permits teardown on retry; failed completion retains every owner.
        pub fn deinit(s: *Self) !void {
            try s.drain();
            s.pending.deinit(s.a);
            s.* = undefined;
        }
    };
}
