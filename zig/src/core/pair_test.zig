//! Host unit tests for core/pair.zig layout offsets, solo mode, heartbeat loss, and wait spinning.
const std = @import("std");
const pair = @import("pair.zig");
const Pair = pair.Pair;
const Layout = pair.Layout;
const PAGE = pair.PAGE;
const CMD_BYTES = pair.CMD_BYTES;
const command_words = pair.command_words;
const READY = pair.READY;
const BEAT = pair.BEAT;
const pages = pair.pages;
const reached = pair.reached;

test "the window's regions do not overlap and its words sit on their pages" {
    const l: Layout = .{ .slot = pages(256 * 6144 * 4) };
    try std.testing.expect(l.send(1) >= l.recv(1) + l.slot and l.send(0) >= 2 * l.slot + PAGE and l.send(0) + l.slot <= l.send(1));
    try std.testing.expect(l.cmdIn() >= l.send(1) + l.slot and l.cmdOut() >= l.cmdIn() + CMD_BYTES + 64);
    try std.testing.expect(l.flags() >= l.cmdOut() + 8 + 4 * command_words and BEAT + 8 <= PAGE and l.window() % PAGE == 0);
    try std.testing.expect(reached(1, 0xFFFFFFFF) and !reached(5, 6));
}

/// A Pair over a plain window: its wait paths only, with no link, device or sending thread.
fn bare(win: []u8, silent_ms: u64) Pair {
    return .{ .rank = 1, .peer = 0, .l = .{ .slot = PAGE }, .ep = undefined, .rd = undefined, .win = win, .wbuf = undefined, .add_rms = undefined, .argmax_pipe = undefined, .pick_pipe = undefined, .bytes = undefined, .silent_ms = silent_ms };
}

test "pair failure: a solo pair is a one-Mac world: rank 0, no give-ups, ready without a peer, no link calls reach the window" {
    var win: [64]u8 = @splat(0);
    var p = bare(&win, 200);
    p.solo = true;
    p.rank = 0;
    try std.testing.expectEqual(@as(u32, 1), p.ranks());
    try std.testing.expectEqual(@as(u32, 0), p.gaveUp());
    if (@import("builtin").os.tag == .macos) {
        try p.ready();
        try std.testing.expectError(error.FollowsPeer, p.send(1, &.{}));
        var out: std.ArrayList(u32) = .empty;
        defer out.deinit(std.testing.allocator);
        try std.testing.expectError(error.FollowsPeer, p.next(std.testing.allocator, &out));
    }
}

const Beater = struct {
    p: *Pair,
    beating: bool,
    /// For `ms`, beats every 5 ms (or stays silent), then stops the wait as a close would.
    fn run(b: Beater, ms: u64) void {
        var n: u64 = 1;
        while (n * 5 < ms) : (n += 1) {
            if (b.beating) @atomicStore(u64, b.p.word64(b.p.l.flags() + BEAT), n, .release);
            std.Io.sleep(std.testing.io, .fromMilliseconds(5), .awake) catch {};
        }
        b.p.stopFollowing();
    }
};

test "a peer whose beat stops ends the command and ready waits by name; a beating or older peer is waited for" {
    const a = std.testing.allocator;
    const l: Layout = .{ .slot = PAGE };
    const words = try a.alloc(u64, l.window() / 8);
    defer a.free(words);
    const win = std.mem.sliceAsBytes(words);
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(a);
    // the peer beat once and went quiet: rank 1's command wait and the ready wait end, and the pair is failed
    @memset(words, 0);
    @atomicStore(u64, @as(*u64, @ptrCast(@alignCast(win.ptr + l.flags() + BEAT))), 7, .release);
    var silent = bare(win, 200);
    try std.testing.expectError(error.PairPeerSilent, silent.next(a, &out)); // main: waits forever
    try std.testing.expect(silent.failed.load(.acquire));
    var loading = bare(win, 200);
    try std.testing.expectError(error.PairPeerSilent, loading.reach(l.flags() + READY, 1, .peer_alive));
    // a peer that beats through an idle stretch five times the bound is never failed; the close ends the wait
    @memset(words, 0);
    var idle = bare(win, 200);
    const t = try std.Thread.spawn(.{}, Beater.run, .{ Beater{ .p = &idle, .beating = true }, 1000 });
    try std.testing.expectEqual(@as(?u32, null), try idle.next(a, &out));
    t.join();
    try std.testing.expect(!idle.failed.load(.acquire));
    // a peer that never beat (a build without beats) keeps the old unbounded wait: silent five times the bound
    @memset(words, 0);
    var older = bare(win, 200);
    const s = try std.Thread.spawn(.{}, Beater.run, .{ Beater{ .p = &older, .beating = false }, 1000 });
    try std.testing.expectEqual(@as(?u32, null), try older.next(a, &out));
    s.join();
}

const FrozenClock = struct {
    var polls: usize = 0;
    var first: usize = 0;
    var p: *Pair = undefined;
    pub fn now() error{ClockUnavailable}!u64 {
        polls += 1;
        return 0;
    }
    pub fn pause(_: u64) void {
        if (first == 0) first = polls;
        p.stop.store(true, .release);
    }
};

test "pair failure: the GLM pair's waits spin the short handoffs' poll count, then sleep" {
    const a = std.testing.allocator;
    const l: Layout = .{ .slot = PAGE };
    const words = try a.alloc(u64, l.window() / 8);
    defer a.free(words);
    @memset(words, 0);
    var p = bare(std.mem.sliceAsBytes(words), 200);
    FrozenClock.polls = 0;
    FrozenClock.first = 0;
    FrozenClock.p = &p;
    try std.testing.expectError(error.PairStopped, p.reachWith(FrozenClock, l.flags() + READY, 1, .peer_alive));
    const spin = @import("../families/flashnext/tp_poll.zig").spin_polls;
    try std.testing.expect(FrozenClock.first > spin and FrozenClock.first <= spin + 2);
}
