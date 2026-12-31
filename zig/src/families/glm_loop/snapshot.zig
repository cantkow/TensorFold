//! Exact in-memory GLM-5.4 (glm_loop) prompt states: full MLA KV, Cycle-1 SWA rings,
//! full-indexer keys, optional MTP KV + last hidden state, last logits, and optional DFlash2 KV rings.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const st = @import("state.zig");

const A = std.mem.Allocator;

pub const DraftKvSnap = struct {
    buf: mtl.Buffer,
    data_len: usize,
    from: u64,
    end: u64,
    layers: u32,
    kvw: u32,
};

pub const Snap = struct {
    owner: *anyopaque,
    position: st.StreamState,
    buf: mtl.Buffer,
    data_len: usize,
    tokens: []u32,
    logits: []f32,
    last_argmax: u32 = 0,
    has_logits: bool = false,
    last_h: []u16 = &.{},
    swa_lo: u32 = 0,
    swa_hi: u32 = 0,
    kv_mode: st.KvMode = .bf16,
    draft_kv: ?DraftKvSnap = null,

    pub fn deinit(s: *Snap, a: A) void {
        if (s.draft_kv) |dk| dk.buf.deinit();
        s.buf.deinit();
        a.free(s.tokens);
        a.free(s.logits);
        if (s.last_h.len > 0) a.free(s.last_h);
        a.destroy(s);
    }

    pub fn charge(s: *const Snap) u64 {
        const extra: u64 = if (s.draft_kv) |dk| dk.data_len else 0;
        return @sizeOf(Snap) + s.data_len + s.tokens.len * 4 + s.logits.len * 4 + s.last_h.len * 2 + extra;
    }
};

pub const SwaPlan = struct {
    lo: u32,
    hi: u32,
    keep: usize,
    r0: usize,
    first: usize,
    tail: usize,
    row_bytes: usize,
};

pub fn swaPlan(c: cfg.Config, limits: st.Limits, at: u32) !SwaPlan {
    if (at > limits.max_ctx) return error.GlmLoopSnapshotPosition;
    const cap: usize = st.State.swaCap(c, limits);
    if (cap == 0) return error.GlmLoopSnapshotShape;
    const keep_u32: u32 = @min(at, c.loop_swa_window);
    const keep: usize = keep_u32;
    if (keep > cap) return error.GlmLoopSnapshotShape;
    const lo: u32 = at - keep_u32;
    const r0: usize = @as(usize, lo) % cap;
    const first: usize = @min(keep, cap - r0);
    return .{
        .lo = lo,
        .hi = at,
        .keep = keep,
        .r0 = r0,
        .first = first,
        .tail = keep - first,
        .row_bytes = (@as(usize, c.kv_lora) + c.rope) * 2,
    };
}

pub fn bound(c: cfg.Config, limits: st.Limits, at: u32) u64 {
    const full_row = limits.kv_mode.fullRowBytes(c);
    const idx_row = limits.kv_mode.indexRowBytes(c);
    const kv_w: u64 = @as(u64, c.kv_lora) + c.rope;
    const swa_keep: u64 = @min(at, c.loop_swa_window);
    const full_bytes = @as(u64, c.layers) * at * full_row;
    const swa_bytes = @as(u64, c.laterCycleCount()) * swa_keep * kv_w * 2;
    const idx_bytes = @as(u64, c.fullIndexerCount()) * at * idx_row;
    const mtp_bytes: u64 = if (c.mtp > 0) @as(u64, at) * (full_row + idx_row) + @as(u64, c.hidden) * 2 else 0;
    return @sizeOf(Snap) + @as(u64, at) * 4 + @as(u64, c.vocab) * 4 + full_bytes + swa_bytes + idx_bytes + mtp_bytes;
}

const CopySpan = struct {
    buf: mtl.Buffer,
    buf_off: usize,
    data_off: usize,
    len: usize,
};

fn buildSpans(a: A, m: anytype, slot: u32, position: st.StreamState, swa: SwaPlan) !struct { spans: []CopySpan, total: usize } {
    const c = m.model.c;
    const limits = m.state.limits;
    if (position.pos > limits.max_ctx or position.mtp_pos > limits.max_ctx) return error.GlmLoopSnapshotPosition;
    const full_row: usize = @intCast(limits.kv_mode.fullRowBytes(c));
    const idx_row: usize = @intCast(limits.kv_mode.indexRowBytes(c));
    const full_stride: usize = @as(usize, limits.max_ctx) * full_row;
    const idx_stride: usize = @as(usize, limits.max_ctx) * idx_row;
    const swa_cap: usize = st.State.swaCap(c, limits);
    const swa_stride: usize = swa_cap * swa.row_bytes;

    var out: std.ArrayList(CopySpan) = .empty;
    errdefer out.deinit(a);
    var size: usize = 0;

    const full_len: usize = @as(usize, position.pos) * full_row;
    for (m.state.full_kv) |buf| {
        try out.append(a, .{ .buf = buf, .buf_off = @as(usize, slot) * full_stride, .data_off = size, .len = full_len });
        size += full_len;
    }

    if (swa.keep > 0) {
        const first_bytes = swa.first * swa.row_bytes;
        const tail_bytes = swa.tail * swa.row_bytes;
        const ring_off = swa.r0 * swa.row_bytes;
        for (m.state.swa_kv) |buf| {
            const base = @as(usize, slot) * swa_stride;
            try out.append(a, .{ .buf = buf, .buf_off = base + ring_off, .data_off = size, .len = first_bytes });
            size += first_bytes;
            if (tail_bytes > 0) {
                try out.append(a, .{ .buf = buf, .buf_off = base, .data_off = size, .len = tail_bytes });
                size += tail_bytes;
            }
        }
    }

    const idx_len: usize = @as(usize, position.pos) * idx_row;
    for (m.state.index_kv) |buf| {
        try out.append(a, .{ .buf = buf, .buf_off = @as(usize, slot) * idx_stride, .data_off = size, .len = idx_len });
        size += idx_len;
    }

    if (!m.external_drafter and m.state.mtp_kv != null and m.state.mtp_index_kv != null and position.mtp_pos > 0) {
        const mtp_full_len: usize = @as(usize, position.mtp_pos) * full_row;
        const mtp_idx_len: usize = @as(usize, position.mtp_pos) * idx_row;
        try out.append(a, .{ .buf = m.state.mtp_kv.?, .buf_off = @as(usize, slot) * full_stride, .data_off = size, .len = mtp_full_len });
        size += mtp_full_len;
        try out.append(a, .{ .buf = m.state.mtp_index_kv.?, .buf_off = @as(usize, slot) * idx_stride, .data_off = size, .len = mtp_idx_len });
        size += mtp_idx_len;
    }

    return .{ .spans = try out.toOwnedSlice(a), .total = size };
}

fn blitCopy(queue: mtl.Queue, spans: []const CopySpan, buf: mtl.Buffer, comptime to_snap: bool) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const bl = cb.blit();
    for (spans) |sp| {
        if (sp.len == 0) continue;
        if (to_snap) bl.copy(sp.buf, sp.buf_off, buf, sp.data_off, sp.len) else bl.copy(buf, sp.data_off, sp.buf, sp.buf_off, sp.len);
    }
    bl.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("glm_loop prompt state copy: {s}", .{msg});
        return error.GlmLoopGpuFailed;
    }
}

pub fn save(m: anytype, slot: u32, tokens: []const u32, has_logits: bool) !*Snap {
    const a = m.a;
    const position = m.state.streams[slot];
    if (!m.healthy.load(.acquire) or tokens.len != position.pos) return error.GlmLoopSnapshotPosition;
    if (m.slots[slot].stream) |stream| {
        for (stream.images) |img| {
            if (img.at < position.pos and position.pos < img.at + img.tokens) return error.GlmLoopSnapshotImageSplit;
        }
    }
    const swa = try swaPlan(m.model.c, m.state.limits, position.pos);
    const built = try buildSpans(a, m, slot, position, swa);
    defer a.free(built.spans);

    const s = try a.create(Snap);
    errdefer a.destroy(s);
    const buf = try m.device.buffer(@max(built.total, 16), mtl.ResourceOptions.private);
    errdefer buf.deinit();
    const ids = try a.dupe(u32, tokens);
    errdefer a.free(ids);
    const logits = try a.dupe(f32, m.logits(slot));
    errdefer a.free(logits);

    var last_h: []u16 = &.{};
    if (!m.external_drafter and m.model.mtp != null) {
        const h: usize = m.model.c.hidden;
        const src_h = m.last_h.slice(u16, m.slots.len * h)[@as(usize, slot) * h ..][0..h];
        last_h = try a.dupe(u16, src_h);
    }
    errdefer if (last_h.len > 0) a.free(last_h);

    if (built.total > 0) try blitCopy(m.queue, built.spans, buf, true);
    const draft_kv: ?DraftKvSnap = if (m.draft_snap) |ds| try ds.save(ds.ptr, slot, position.pos) else null;
    errdefer if (draft_kv) |dk| dk.buf.deinit();

    s.* = .{
        .owner = m,
        .position = position,
        .buf = buf,
        .data_len = built.total,
        .tokens = ids,
        .logits = logits,
        .last_argmax = m.slots[slot].last_argmax,
        .has_logits = has_logits,
        .last_h = last_h,
        .swa_lo = swa.lo,
        .swa_hi = swa.hi,
        .kv_mode = m.state.limits.kv_mode,
        .draft_kv = draft_kv,
    };
    return s;
}

pub fn restore(m: anytype, slot: u32, s: *const Snap, prompt: []const u32, at: u32) !void {
    if (!m.healthy.load(.acquire)) return error.GlmLoopEngineFailed;
    if (at > m.state.limits.max_ctx or s.position.pos > m.state.limits.max_ctx) return error.GlmLoopSnapshotCapacity;
    if (s.owner != @as(*anyopaque, @ptrCast(m)) or at != s.position.pos or at > prompt.len or
        !std.mem.eql(u32, prompt[0..at], s.tokens) or s.logits.len != m.model.c.vocab or s.kv_mode != m.state.limits.kv_mode)
    {
        return error.GlmLoopSnapshotPrefix;
    }
    if (at == prompt.len and !s.has_logits) return error.GlmLoopSnapshotPrefix;

    const swa = try swaPlan(m.model.c, m.state.limits, s.position.pos);
    if (swa.lo != s.swa_lo or swa.hi != s.swa_hi) return error.GlmLoopSnapshotShape;
    const built = try buildSpans(m.a, m, slot, s.position, swa);
    defer m.a.free(built.spans);
    if (built.total != s.data_len) return error.GlmLoopSnapshotShape;

    if (built.total > 0) try blitCopy(m.queue, built.spans, s.buf, false);
    @memcpy(m.logits(slot), s.logits);
    m.slots[slot].last_argmax = s.last_argmax;
    if (!m.external_drafter and m.model.mtp != null and s.last_h.len == m.model.c.hidden) {
        const h: usize = m.model.c.hidden;
        const dst_h = m.last_h.slice(u16, m.slots.len * h)[@as(usize, slot) * h ..][0..h];
        @memcpy(dst_h, s.last_h);
    }
    m.state.streams[slot] = s.position;
    if (m.taps) |*ts| ts.clearSlot(slot);
    if (s.draft_kv) |dk| if (m.draft_snap) |ds| if (m.slots[slot].stream) |stream| {
        try ds.restore(ds.ptr, slot, stream, dk);
    };
}

test "glm_loop snapshot swaPlan handles contiguous and wrap-around rings and refuses bad positions" {
    const t = std.testing;
    const c: cfg.Config = .{ .layers = 4, .loop_start = 2, .loop_end = 4, .loop_cycles = 2, .loop_swa_window = 128, .kv_lora = 512, .rope = 64, .i_dim = 128, .vocab = 1024, .hidden = 256, .mtp = 0 };
    const limits: st.Limits = .{ .slots = 1, .max_ctx = 16384, .max_rows = 2048, .kv_mode = .bf16 };
    const cap = st.State.swaCap(c, limits);

    // Early position: no wrap.
    const p0 = try swaPlan(c, limits, 64);
    try t.expectEqual(@as(u32, 0), p0.lo);
    try t.expectEqual(@as(u32, 64), p0.hi);
    try t.expectEqual(@as(usize, 64), p0.first);
    try t.expectEqual(@as(usize, 0), p0.tail);

    // Wrap-around position straddling cap boundary.
    const at_wrap: u32 = cap + 37;
    const p1 = try swaPlan(c, limits, at_wrap);
    try t.expectEqual(at_wrap - 128, p1.lo);
    try t.expectEqual(at_wrap, p1.hi);
    try t.expectEqual(@as(usize, 128), p1.keep);
    try t.expectEqual(@as(usize, 91), p1.first);
    try t.expectEqual(@as(usize, 37), p1.tail);

    // Out-of-bounds position fails closed.
    try t.expectError(error.GlmLoopSnapshotPosition, swaPlan(c, limits, limits.max_ctx + 1));
    try t.expect(bound(c, limits, 1024) > bound(c, limits, 512));
}
