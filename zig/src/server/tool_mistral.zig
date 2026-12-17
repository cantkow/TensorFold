//! Mistral v15 tool calls (`[TOOL_CALLS]name[ARGS]{...}`) rewritten as `<tool_call>` JSON envelopes.
const std = @import("std");
const json = @import("json");
const reply_text = @import("reply_text.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;

const open = "[TOOL_CALLS]";
const args_tag = "[ARGS]";

/// Rewrites Mistral v15 tool calls only when `srv.text.native_mistral` is enabled and tools are offered.
pub fn rewriteFor(srv: anytype, a: Allocator, text: []const u8, tools: []const Value, finished: bool) Allocator.Error![]const u8 {
    return if (srv.text.native_mistral) rewrite(a, text, tools, finished) else text;
}

/// Complete `[TOOL_CALLS]name[ARGS]{...}` calls as `<tool_call>{"name":...,"arguments":...}</tool_call>`.
/// While streaming (`!finished`), holds back an incomplete call or trailing partial `[TOOL_CALLS]` prefix.
pub fn rewrite(a: Allocator, text: []const u8, tools: []const Value, finished: bool) Allocator.Error![]const u8 {
    if (tools.len == 0 or text.len == 0) return text;
    var at = std.mem.indexOf(u8, text, open) orelse {
        if (!finished) {
            const hold = reply_text.partialTag(text, open);
            if (hold > 0) return text[0 .. text.len - hold];
        }
        return text;
    };

    var out: std.ArrayList(u8) = .empty;
    var pos: usize = 0;
    var end = text.len;
    var rewrote = false;

    while (true) {
        const after_open = at + open.len;
        const args_at = std.mem.indexOfPos(u8, text, after_open, args_tag) orelse {
            if (!finished) end = at;
            break;
        };
        // If another `[TOOL_CALLS]` appears before `[ARGS]`, treat the earlier opener as plain text.
        if (std.mem.indexOfPos(u8, text[0..args_at], after_open, open)) |next_open| {
            at = next_open;
            continue;
        }
        const name = std.mem.trim(u8, text[after_open..args_at], " \t\r\n");
        var arg_start = args_at + args_tag.len;
        while (arg_start < text.len and (text[arg_start] == ' ' or text[arg_start] == '\t' or text[arg_start] == '\r' or text[arg_start] == '\n')) : (arg_start += 1) {}
        if (arg_start >= text.len) {
            if (!finished) end = at;
            break;
        }
        const first = text[arg_start];
        if (name.len == 0 or (first != '{' and first != '[')) {
            at = std.mem.indexOfPos(u8, text, after_open, open) orelse break;
            continue;
        }
        const arg_end = scanJsonContainer(text, arg_start) orelse {
            if (!finished) end = at;
            break;
        };
        try out.appendSlice(a, text[pos..at]);
        try out.appendSlice(a, "<tool_call>{\"name\":");
        try out.appendSlice(a, try json.stringify(a, .{ .string = name }, .{ .ascii = false }));
        try out.appendSlice(a, ",\"arguments\":");
        try out.appendSlice(a, text[arg_start..arg_end]);
        try out.appendSlice(a, "}</tool_call>");
        pos = arg_end;
        rewrote = true;
        at = std.mem.indexOfPos(u8, text, pos, open) orelse break;
    }

    if (!finished and end == text.len and pos < text.len) {
        const hold = reply_text.partialTag(text[pos..], open);
        end = text.len - hold;
    }
    if (!rewrote) return text[0..end];
    try out.appendSlice(a, text[pos..end]);
    return out.items;
}

fn scanJsonContainer(s: []const u8, start: usize) ?usize {
    var depth: usize = 0;
    var in_str = false;
    var escaped = false;
    var i = start;
    while (i < s.len) : (i += 1) {
        const ch = s[i];
        if (in_str) {
            if (escaped) {
                escaped = false;
            } else if (ch == '\\') {
                escaped = true;
            } else if (ch == '"') {
                in_str = false;
            }
            continue;
        }
        switch (ch) {
            '"' => in_str = true,
            '{', '[' => depth += 1,
            '}', ']' => {
                if (depth == 0) return null;
                depth -= 1;
                if (depth == 0) return i + 1;
            },
            else => {},
        }
    }
    return null;
}

test "tool_mistral rewrites single, multiple, and streaming calls" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const dummy = [_]Value{.null};
    try std.testing.expectEqualStrings(
        "hi <tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>",
        try rewrite(a, "hi [TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}", &dummy, true),
    );
    try std.testing.expectEqualStrings(
        "<tool_call>{\"name\":\"a\",\"arguments\":{\"x\":\"}\"}}</tool_call><tool_call>{\"name\":\"b\",\"arguments\":{}}</tool_call>",
        try rewrite(a, "[TOOL_CALLS]a[ARGS]{\"x\":\"}\"}[TOOL_CALLS]b[ARGS]{}", &dummy, true),
    );
    try std.testing.expectEqualStrings(
        "ok ",
        try rewrite(a, "ok [TOOL_CALLS]a[ARGS]{\"x\":", &dummy, false),
    );
    try std.testing.expectEqualStrings(
        "ok ",
        try rewrite(a, "ok [TOOL_", &dummy, false),
    );
    try std.testing.expectEqualStrings(
        "no tools [TOOL_CALLS]a[ARGS]{}",
        try rewrite(a, "no tools [TOOL_CALLS]a[ARGS]{}", &.{}, true),
    );
}
