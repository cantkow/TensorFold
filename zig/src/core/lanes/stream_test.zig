//! The stream's commit, loop guard and answer limits.
const std = @import("std");
const stream = @import("stream.zig");
const Stream = stream.Stream;
const Reason = stream.Reason;
const Row = @import("logprob.zig").Row;
const loop_warm_in = stream.loop_warm_in;

test "commit stops at eos and length" {
    const gpa = std.testing.allocator;
    var s = try Stream.init(gpa, .{ .id = "a", .prompt = &.{ 1, 2 }, .max_new = 3, .eos = &.{9} });
    defer s.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), try s.commit(gpa, &.{ 5, 9, 7 }, &.{}));
    try std.testing.expectEqualSlices(u32, &.{ 5, 9 }, s.emitted());
    try std.testing.expect(s.finished and s.reason == .stop);
}

test "a logprob stream lands a row with each token it lands, and refuses tokens without rows" {
    const gpa = std.testing.allocator;
    var s = try Stream.init(gpa, .{ .id = "a", .prompt = &.{ 1, 2 }, .max_new = 3, .eos = &.{9}, .logprobs = 0 });
    defer s.deinit(gpa);
    try std.testing.expectError(error.LogprobRowsMismatch, s.commit(gpa, &.{5}, &.{}));
    const rows = [_]Row{ .{ .token = 5, .logprob = -0.5 }, .{ .token = 9, .logprob = -1 }, .{ .token = 7, .logprob = -2 } };
    try std.testing.expectEqual(@as(usize, 2), try s.commit(gpa, &.{ 5, 9, 7 }, &rows));
    try std.testing.expectEqual(@as(usize, 2), s.rows.items.len);
    try std.testing.expectEqual(@as(u32, 9), s.rows.items[1].token);
}

test "answer_max limits the reply after the think block, not the reasoning" {
    const gpa = std.testing.allocator;
    var s = try Stream.init(gpa, .{ .id = "answer", .prompt = &.{1}, .max_new = 12, .think_end = 91, .answer_max = 2 });
    defer s.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 5), try s.commit(gpa, &.{ 5, 6, 7, 8, 91 }, &.{}));
    try std.testing.expect(!s.finished);
    try std.testing.expectEqual(@as(i64, 2), s.budgetLeft());
    try std.testing.expectEqual(@as(usize, 2), try s.commit(gpa, &.{ 10, 11, 12 }, &.{}));
    try std.testing.expect(s.finished);
    try std.testing.expectEqual(Reason.length, s.reason);
    var long = try Stream.init(gpa, .{ .id = "long", .prompt = &.{1}, .max_new = 4, .think_end = 91, .answer_max = 2 });
    defer long.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 4), try long.commit(gpa, &.{ 5, 6, 7, 8, 9 }, &.{}));
    try std.testing.expectEqual(Reason.length, long.reason);
}

test "optional think_start gates think_budget to replies opening with think_start" {
    const a = std.testing.allocator;
    const close = [_]u32{ 90, 91, 92 };
    // Direct answer (no opener at token 0): budget never activates, even if opener appears later.
    var direct = try Stream.init(a, .{ .id = "direct", .prompt = &.{1}, .max_new = 16, .think_budget = 2, .think_close = &close, .think_start = 88, .think_end = 91 });
    defer direct.deinit(a);
    try std.testing.expect(!direct.think_open);
    try std.testing.expectEqual(@as(?usize, null), direct.thinkCut(&[_]u32{ 5, 6, 7 }));
    try std.testing.expectEqual(@as(usize, 2), try direct.commit(a, &.{ 5, 88 }, &.{}));
    try std.testing.expect(!direct.think_open);
    try std.testing.expectEqual(@as(?usize, null), direct.thinkCut(&[_]u32{ 9, 10, 11 }));
    // Thinking reply (opener at token 0): budget counts tokens after opener, including inside the first verify batch.
    var think = try Stream.init(a, .{ .id = "think", .prompt = &.{1}, .max_new = 16, .think_budget = 2, .think_close = &close, .think_start = 88, .think_end = 91 });
    defer think.deinit(a);
    try std.testing.expectEqual(@as(?usize, 2), think.thinkCut(&[_]u32{ 88, 10, 11, 12 }));
    try std.testing.expectEqual(@as(u32, 90), try think.startClose(a));
    try std.testing.expectEqual(@as(usize, 3), try think.commit(a, &.{ 88, 10, 90 }, &.{}));
    try std.testing.expect(!think.think_open);
    try std.testing.expectEqualSlices(u32, &.{ 91, 92 }, think.force.items);
    // Natural close before budget: thinkCut returns null and does not cut after think_end.
    var natural = try Stream.init(a, .{ .id = "natural", .prompt = &.{1}, .max_new = 16, .think_budget = 4, .think_close = &close, .think_start = 88, .think_end = 91 });
    defer natural.deinit(a);
    try std.testing.expectEqual(@as(usize, 1), try natural.commit(a, &.{88}, &.{}));
    try std.testing.expect(natural.think_open);
    try std.testing.expectEqual(@as(i64, 4), natural.draftRoom());
    try std.testing.expectEqual(@as(?usize, null), natural.thinkCut(&[_]u32{ 10, 91, 12, 13 }));
    try std.testing.expectEqual(@as(usize, 2), try natural.commit(a, &.{ 10, 91 }, &.{}));
    try std.testing.expect(!natural.think_open);
}
