//! Lane engine backend vtable callbacks for Hy4-flash on Metal.
const lanes = @import("lanes");
const serve = @import("serve_metal.zig");
const Metal = serve.Metal;
const snapshot = serve.snapshot;
const max_window = serve.max_window;
const be = lanes.backend;

pub fn backend(self: *Metal) be.Backend {
    return .{ .ptr = self, .vtable = &.{ .prefill = prefillFn, .first = firstFn, .first_masked = firstMaskedFn, .queue = queueFn, .read = readFn, .verify = verifyFn, .keep = keepFn, .draft = draftFn, .release = releaseFn, .first_row = firstRowFn, .held = heldFn } };
}

fn cast(ptr: *anyopaque) *Metal {
    return @ptrCast(@alignCast(ptr));
}

fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) !void {
    return snapshot.prefill(cast(ptr), s);
}

fn firstFn(ptr: *anyopaque, s: *lanes.Stream, position: u64) !u64 {
    const self = cast(ptr);
    const c = try self.cacheOf(s);
    if (position != c.len) return error.InvalidHy4Position;
    return try lanes.sampling_row.draw(self.gpa, c.logits, s.sampling, position, &.{});
}

fn firstMaskedFn(ptr: *anyopaque, s: *lanes.Stream, position: u64, mask: []const u32) !u64 {
    const self = cast(ptr);
    const c = try self.cacheOf(s);
    if (position != c.len) return error.InvalidHy4Position;
    return try lanes.sampling_row.draw(self.gpa, c.logits, s.sampling, position, mask);
}

fn queueFn(ptr: *anyopaque, s: *lanes.Stream, f: be.Feed, position: u64) !u64 {
    const self = cast(ptr);
    const c = try self.cacheOf(s);
    if (position != c.len + 1) return error.InvalidHy4Position;
    const token: u32 = switch (f) {
        .value => |v| v,
        .handle => |h| @intCast(h),
    };
    c.nheld = 0;
    try self.pass(c, &.{token}, false);
    return try lanes.sampling_row.draw(self.gpa, c.logits, s.sampling, position, &.{});
}

fn readFn(ptr: *anyopaque, handle: u64) !u32 {
    if (handle >= cast(ptr).vocab) return error.InvalidHy4Token;
    return @intCast(handle);
}

fn firstRowFn(ptr: *anyopaque, s: *lanes.Stream) !lanes.LogprobRow {
    const self = cast(ptr);
    const l = (try self.cacheOf(s)).logits;
    return row(l, @intCast(argmax(l)), s.logprobs orelse 0);
}

/// The window's pending token and drafts in one pass, every row drawn; `keep` rolls the rest back.
fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
    const self = cast(ptr);
    const words = (self.vocab + 31) / 32;
    if (windows.len != out.len) return error.InvalidHy4Windows;
    for (windows, out) |w, o| {
        const rows = w.rows();
        if (rows > max_window or w.parents != null or o.sampled.len != rows or o.drafts.len != rows - 1) return error.UnsupportedHy4Window;
        const c = try self.cacheOf(w.stream);
        if (w.held > c.nheld) return error.Hy4DraftsNotHeld;
        for (w.positions, 0..) |p, r| if (p != c.len + r + 1) return error.InvalidHy4Position;
        var ids: [max_window]u32 = undefined;
        ids[0] = w.pending;
        @memcpy(ids[1..][0..w.held], c.held[0..w.held]);
        @memcpy(ids[1 + w.held ..][0..w.tokens.len], w.tokens);
        c.nheld = 0;
        try self.pass(c, ids[0..rows], true);
        @memcpy(o.drafts, ids[1..rows]);
        for (0..rows) |r| {
            const l = self.logitsRow(r);
            const mask = if (w.masks.len >= (r + 1) * words) w.masks[r * words ..][0..words] else &.{};
            o.sampled[r] = try lanes.sampling_row.draw(self.gpa, l, w.stream.sampling, w.positions[r], mask);
            if (o.rows.len == rows) o.rows[r] = row(l, o.sampled[r], w.stream.logprobs orelse 0);
        }
    }
}

fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
    const self = cast(ptr);
    for (windows, paths) |w, path| {
        const c = try self.cacheOf(w.stream);
        for (path, 0..) |r, i| if (r != i) return error.UnsupportedHy4Tree;
        const rows: u32 = @intCast(w.rows());
        if (path.len == 0 or path.len > rows or rows > c.len) return error.UnsupportedHy4Window;
        c.len = c.len - rows + @as(u32, @intCast(path.len));
        c.hist.items.len = c.len;
        c.anchor = @intCast(path.len - 1);
    }
}

fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) !void {
    const self = cast(ptr);
    for (requests) |r| {
        const c = try self.cacheOf(r.stream);
        c.nheld = 0;
        var anchor_row = c.anchor;
        if (r.rows) |rows| {
            if (rows.len == 0) return error.UnsupportedHy4Window;
            for (rows, 0..) |x, i| if (x != i) return error.UnsupportedHy4Tree;
            anchor_row = rows[rows.len - 1];
        }
        const bonus: u32 = if (r.follow.len > 0) r.follow[r.follow.len - 1] else switch (r.first orelse return error.NoFirstToken) {
            .value => |v| v,
            .handle => |hd| @intCast(hd),
        };
        if (r.position != @as(u64, c.len) + 1) return error.InvalidHy4Position;
        try self.runDraft(c, anchor_row, bonus, r.depth);
    }
}

fn heldFn(ptr: *anyopaque, s: *lanes.Stream, out: []u32) !void {
    const c = try cast(ptr).cacheOf(s);
    if (out.len > c.nheld) return error.Hy4DraftsNotHeld;
    @memcpy(out, c.held[0..out.len]);
}

fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
    const self = cast(ptr);
    const cache = (self.caches.fetchRemove(s) orelse return).value;
    defer {
        if (self.kept) |k| {
            k.deinit(self.gpa);
            self.gpa.destroy(k);
        }
        cache.clearMedia();
        cache.nheld = 0;
        self.kept = cache;
    }
    if (self.release_hook) |hook| {
        if (s.finished and s.reason != .cancelled and s.reason != .@"error") {
            self.releasing = .{ .stream = s, .cache = cache };
            defer self.releasing = null;
            hook.kept(hook.ctx, s, cache.len);
        }
    }
}

fn argmax(l: []const u16) usize {
    var best: usize = 0;
    for (l, 0..) |w, i| if (@as(f32, @bitCast(@as(u32, w) << 16)) > @as(f32, @bitCast(@as(u32, l[best]) << 16))) {
        best = i;
    };
    return best;
}

const row = lanes.logprob.bf16Row;
