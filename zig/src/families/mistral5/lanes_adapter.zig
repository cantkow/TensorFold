//! lanes.backend.Backend vtable adapter for Mistral 5 Metal engine.
const std = @import("std");
const lanes = @import("lanes");
const be = lanes.backend;
const scr = @import("scratch.zig");
const vis = @import("vision.zig");
const be_mod = @import("backend.zig");
const Metal = be_mod.Metal;
const gpu_rows = scr.gpu_rows;
const max_verify_rows = scr.max_verify_rows;

pub fn backend(m: *Metal) be.Backend {
    return .{ .ptr = m, .chunk_invariant = false, .vtable = &.{
        .prefill = prefill,
        .prefill_step = step,
        .cancel_prefill = cancelPrefill,
        .reports_fill = true,
        .first = first,
        .first_masked = firstMasked,
        .queue = queueOne,
        .read = read,
        .verify = verify,
        .keep = keep,
        .draft = draft,
        .held = held,
        .probabilities = probabilities,
        .release = release,
    } };
}

fn self(ptr: *anyopaque) *Metal {
    return @ptrCast(@alignCast(ptr));
}

fn acquire(m: *Metal, s: *lanes.Stream) !u32 {
    if (!m.healthy.load(.acquire)) return error.Mistral5EngineFailed;
    if (s.prompt_len == 0 or s.prompt_len > m.max_ctx or s.max_new > m.max_ctx - s.prompt_len) return error.Mistral5ContextLimit;
    if (s.embedding != null) return error.Mistral5TextOnly;
    if (s.images.len > 0 and (m.model.vision == null or m.vis_scratch == null)) return error.Mistral5TextOnly;
    if (s.logprobs != null or s.prompt_logprobs != null) return error.Mistral5LogprobsUnsupported;
    for (s.prompt()) |id| if (id >= m.model.c.vocab_size) return error.Mistral5TokenOutOfRange;
    for (m.slots, 0..) |*sl, i| if (sl.stream == null) {
        const slot: u32 = @intCast(i);
        m.resetSlot(slot);
        errdefer m.resetSlot(slot);
        if (s.reuse.saved) |saved| {
            const snap_mod = @import("snapshot.zig");
            const snap: *const snap_mod.Snap = @ptrCast(@alignCast(saved));
            if (snap_mod.restore(m, slot, snap, s)) {
                s.cached = snap.at;
                s.fill_at.store(snap.at, .release);
            } else |err| {
                m.resetSlot(slot);
                s.cached = 0;
                s.fill_at.store(0, .release);
                s.reuse_failed = true;
                s.reuse_error = err;
            }
        } else {
            s.cached = 0;
            s.fill_at.store(0, .release);
        }
        if (s.images.len > 0) try vis.encodeSlotImages(m, slot, s.images, s.prompt_len, s.cached);
        sl.stream = s;
        return slot;
    };
    return error.Mistral5NoStreamSlot;
}

fn prefill(ptr: *anyopaque, s: *lanes.Stream) !void {
    while (!try step(ptr, s, 0)) {}
}

fn step(ptr: *anyopaque, s: *lanes.Stream, max_rows: u32) !bool {
    const m = self(ptr);
    const slot = m.find(s) catch try acquire(m, s);
    const pos = m.slots[slot].pos;
    if (s.isCancelled()) {
        s.keepInterruptedPrefill(pos);
        return error.Cancelled;
    }
    if (s.yields()) {
        s.keepInterruptedPrefill(pos);
        return error.Yielded;
    }
    if (pos == s.prompt_len) return true;
    const limit = if (max_rows == 0) gpu_rows else @min(gpu_rows, max_rows);
    var end = @min(s.prompt_len, pos + limit);
    for (s.chunks) |cut| if (cut > pos) {
        end = @min(end, cut);
        break;
    };
    for (s.reuse.marks) |cut| if (cut > pos) {
        end = @min(end, cut);
        break;
    };
    const rows: u32 = @intCast(end - pos);
    const is_last = (end == s.prompt_len);
    const want_mtp = m.mtp_depth > 0 and s.drafts and m.model.mtp != null;
    const mtp_end = if (want_mtp) @min(end, s.prompt_len - 1) else pos;
    const mtp_follow: []const u32 = if (want_mtp and mtp_end > pos) s.prompt()[pos + 1 .. mtp_end + 1] else &.{};
    const first_pos = [1]u64{@intCast(end)};
    try m.forwardSlotEx(slot, s.prompt()[pos..end], .{
        .need_logits = is_last and s.max_new > 0,
        .save_last_h = want_mtp and is_last and s.max_new > 0,
        .allow_q8 = false,
        .mtp_follow = mtp_follow,
        .sampling = if (is_last and s.max_new > 0) s.sampling else null,
        .positions = if (is_last and s.max_new > 0) &first_pos else &.{},
    });
    lanes.prefill_widths.completed(m.a, s, rows);
    s.fill_at.store(@intCast(end), .release);
    if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(end)) != null) {
        if (s.reuse.hook) |hook| hook.at(hook.ptr, s, @intCast(end));
    }
    return is_last;
}

fn cancelPrefill(ptr: *anyopaque, s: *lanes.Stream) !void {
    const m = self(ptr);
    const slot = m.find(s) catch return;
    s.keepInterruptedPrefill(m.slots[slot].pos);
}

fn drawRow(m: *Metal, s: *lanes.Stream, slot: u32, row: u32, pos: u64, mask: []const u32) !u32 {
    const need_sample = if (s.sampling) |samp| samp.temperature > 0 else false;
    if (!need_sample and mask.len == 0) return m.slotArgmaxRow(slot, row);
    const raw = m.slotLogitsRow(slot, row);
    @memcpy(m.sample_buf, raw);
    if (mask.len > 0) {
        for (m.sample_buf, 0..) |*v, i| {
            if (!lanes.grammar.allows(mask, i)) v.* = -std.math.inf(f32);
        }
    }
    if (need_sample) return lanes.gpu_full.sample(m.a, m.sample_buf, s.sampling.?, @intCast(pos), null);
    return be_mod.greedy(m.sample_buf);
}

fn answer(m: *Metal, token: u32) !u64 {
    m.next = try std.math.add(u64, m.next, 1);
    m.answers[m.next % m.answers.len] = .{ .handle = m.next, .token = token };
    return m.next;
}

fn first(ptr: *anyopaque, s: *lanes.Stream, pos: u64) !u64 {
    return firstMasked(ptr, s, pos, &.{});
}

fn firstMasked(ptr: *anyopaque, s: *lanes.Stream, pos: u64, mask: []const u32) !u64 {
    const m = self(ptr);
    const slot = try m.find(s);
    const sl = &m.slots[slot];
    if (pos != sl.pos) return error.Mistral5Position;
    if (mask.len == 0 and sl.gpu_drawn_pos == pos) return answer(m, sl.gpu_drawn_tok);
    return answer(m, try drawRow(m, s, slot, 0, pos, mask));
}

fn queueOne(ptr: *anyopaque, s: *lanes.Stream, feed: be.Feed, pos: u64) !u64 {
    const m = self(ptr);
    const slot = try m.find(s);
    const sl = &m.slots[slot];
    if (pos != @as(u64, sl.pos) + 1) return error.Mistral5Position;
    const tok = switch (feed) {
        .value => |id| id,
        .handle => |h| try read(ptr, h),
    };
    const pos_arr = [1]u64{pos};
    try m.forwardSlotEx(slot, &.{tok}, .{ .need_logits = true, .sampling = s.sampling, .positions = &pos_arr });
    if (sl.gpu_drawn_pos == pos) return answer(m, sl.gpu_drawn_tok);
    return answer(m, try drawRow(m, s, slot, 0, pos, &.{}));
}

fn read(ptr: *anyopaque, handle: u64) !u32 {
    const m = self(ptr);
    const v = m.answers[handle % m.answers.len];
    if (handle == 0 or v.handle != handle) return error.Mistral5StaleDraw;
    return v.token;
}

fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
    const m = self(ptr);
    if (windows.len != out.len) return error.Mistral5Window;
    const vocab = m.model.c.vocab_size;
    const words = (vocab + 31) / 32;
    for (windows, out) |w, o| {
        if (w.parents != null) return error.Mistral5Window;
        const rows_u = w.rows();
        if (rows_u == 0 or rows_u > max_verify_rows or o.sampled.len != rows_u or o.drafts.len < w.held) return error.Mistral5Window;
        if (w.held > 0 and w.tokens.len > 0) return error.Mistral5Window;
        const rows: u32 = @intCast(rows_u);
        const slot = try m.find(w.stream);
        const sl = &m.slots[slot];
        if (w.held > sl.held_count) return error.Mistral5Window;
        for (0..rows) |r| {
            if (w.positions[r] != @as(u64, sl.pos) + 1 + r) return error.Mistral5Position;
        }
        var toks: [max_verify_rows]u32 = undefined;
        toks[0] = w.pending;
        if (w.held > 0) {
            @memcpy(toks[1..rows], sl.held_drafts[0..w.held]);
            @memcpy(o.drafts[0..w.held], sl.held_drafts[0..w.held]);
        } else if (w.tokens.len > 0) {
            @memcpy(toks[1..rows], w.tokens);
        }
        sl.last_verify_start = sl.pos;
        sl.last_verify_rows = rows;
        const want_h = m.mtp_depth > 0 and w.stream.drafts and m.model.mtp != null;
        const need_sample = if (w.stream.sampling) |samp| samp.temperature > 0 else false;
        const gpu_ok = !need_sample or w.positions[rows - 1] <= std.math.maxInt(u32);
        try m.forwardSlotEx(slot, toks[0..rows], .{
            .need_logits = true,
            .all_logits = true,
            .save_hist = rows > 1,
            .save_last_h = want_h,
            .sampling = if (gpu_ok) w.stream.sampling else null,
            .positions = if (gpu_ok) w.positions[0..rows] else &.{},
            .masks = if (gpu_ok and w.masks.len >= words) w.masks else &.{},
        });
        if (gpu_ok) {
            @memcpy(o.sampled[0..rows], sl.argmax.slice(u32, rows));
        } else {
            for (0..rows) |r| {
                const ru: u32 = @intCast(r);
                const mask = if (w.masks.len >= (r + 1) * words) w.masks[r * words .. (r + 1) * words] else &.{};
                o.sampled[r] = try drawRow(m, w.stream, slot, ru, w.positions[r], mask);
                if (r + 1 < rows and o.sampled[r] != toks[r + 1]) break;
            }
        }
    }
}

fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
    const m = self(ptr);
    if (windows.len != paths.len) return error.Mistral5Window;
    for (windows, paths) |w, p| {
        if (p.len == 0) return error.Mistral5Window;
        for (p, 0..) |idx, i| if (idx != i) return error.Mistral5Window;
        const slot = try m.find(w.stream);
        try m.keepSlot(slot, @intCast(p.len));
    }
}

fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) !void {
    const m = self(ptr);
    for (requests) |r| {
        if (r.lanes != null or r.early) return error.Mistral5Window;
        if (m.mtp_depth == 0) {
            if (r.depth != 0) return error.Mistral5NoDraftHead;
            continue;
        }
        const slot = try m.find(r.stream);
        var buf: [max_verify_rows]u32 = undefined;
        var k_rows: usize = 0;
        if (r.rows) |path| {
            if (path.len == 0 or path.len > max_verify_rows or r.follow.len != path.len) return error.Mistral5Window;
            for (path, 0..) |idx, i| if (idx != i) return error.Mistral5Window;
            @memcpy(buf[0..path.len], r.follow);
            k_rows = path.len;
        } else {
            const tok: u32 = if (r.first) |fd| switch (fd) {
                .value => |v| v,
                .handle => |h| try read(ptr, h),
            } else if (r.follow.len > 0) r.follow[0] else return error.Mistral5Window;
            buf[0] = tok;
            k_rows = 1;
        }
        _ = try m.draftSlotEx(slot, buf[0..k_rows], r.depth, r.stream.sampling);
    }
}

fn probabilities(ptr: *anyopaque, s: *lanes.Stream, out: []f64) !bool {
    const m = self(ptr);
    const slot = try m.find(s);
    const sl = &m.slots[slot];
    if (out.len == 0 or out.len > sl.held_count) return false;
    try lanes.mtp_policy.cumulative(sl.held_probs[0..out.len], out);
    return true;
}

fn held(ptr: *anyopaque, s: *lanes.Stream, out: []u32) !void {
    if (out.len == 0) return;
    const m = self(ptr);
    const slot = try m.find(s);
    const sl = &m.slots[slot];
    if (out.len > sl.held_count) return error.Mistral5NoDraftHead;
    @memcpy(out, sl.held_drafts[0..out.len]);
}

fn release(ptr: *anyopaque, s: *lanes.Stream) void {
    const m = self(ptr);
    const slot = m.find(s) catch return;
    m.slots[slot].stream = null;
    m.slots[slot].pos = 0;
    m.slots[slot].mtp_pos = 0;
    m.slots[slot].held_count = 0;
    m.slots[slot].pending_rollback = null;
    m.slots[slot].vis_spans.clearRetainingCapacity();
}
