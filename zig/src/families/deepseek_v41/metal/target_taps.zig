//! DeepSeek-V4.1 Metal target tap-ring storage, prompt tap export, and history views.
const mtl = @import("metal");
const host = @import("dsv41");
const target_ = @import("target.zig");
const Target = target_.Target;
const Slot = @import("target_slot.zig").Slot;
const iface = host.iface;
const Config = host.config.Config;

pub const BufferRef = struct { buf: mtl.Buffer, off: usize };

/// The taps ring's rows: the drafter's context window.
pub fn ringRows(c: *const Config) u32 {
    return c.window;
}

/// Values in a taps row: every target layer's hidden.
pub fn tapWidth(c: *const Config) usize {
    return c.dspark_targets.len * c.hidden;
}

/// The device buffer and offset of an address a `taps` named (the pass's ingest reads it there).
pub fn bufferOf(t: *const Target, address: u64) ?BufferRef {
    for (t.slots) |s| {
        const bufs = [_]?mtl.Buffer{ s.ptaps, s.kv.taps };
        for (bufs) |ob| if (ob) |b| {
            const lo = @intFromPtr(b.contents());
            if (address >= lo and address < lo + b.length()) return .{ .buf = b, .off = @intCast(address - lo) };
        };
    }
    return null;
}

fn ringPut(t: *const Target, s: *Slot, pos: u64, row: []const u16) void {
    const w = tapWidth(t.env.c);
    if (w == 0) return;
    const at: usize = @intCast(pos % ringRows(t.env.c));
    @memcpy(s.ring[at * w ..][0..w], row);
}

/// The taps rows the last prompt run wrote, its rows before `end`, into the ring.
pub fn ringTaps(t: *const Target, s: *Slot, end: u32) void {
    const c = t.env.c;
    const p = &t.pr.?;
    const tr = p.tapRows(c);
    for (0..p.taps) |i| ringPut(t, s, end - p.taps + i, tr[i * tapWidth(c) ..][0..tapWidth(c)]);
}

/// The taps of the prompt's last rows (the ring's, up to `ring rows`) in order, for `taps` after a prefill.
pub fn fillPromptTaps(t: *const Target, s: *Slot, n: u32) void {
    const c = t.env.c;
    const w = tapWidth(c);
    s.after_prompt = true;
    s.ptaps_rows = if (w == 0) 0 else @min(n, ringRows(c));
    const out = s.ptaps.slice(u16, @as(usize, s.ptaps_rows) * w);
    for (0..s.ptaps_rows) |i| {
        const pos = n - s.ptaps_rows + i;
        @memcpy(out[i * w ..][0..w], s.ring[(pos % ringRows(c)) * w ..][0..w]);
    }
}

/// The ring takes the first `m` rows of the slot's last window (its kept rows); rows not kept never land in it.
pub fn commitTaps(t: *const Target, s: *Slot, m: u32) void {
    const tb = s.kv.taps orelse return;
    const w = tapWidth(t.env.c);
    for (0..m) |r| ringPut(t, s, s.base + r, tb.slice(u16, @as(usize, s.rows) * w)[r * w ..][0..w]);
}

/// Committed rows' taps [start, start + rows) from the ring, in order, in the prompt-taps buffer.
pub fn history(ptr: *anyopaque, slot: u32, start: u64, rows: u32) ?iface.Taps {
    const t = Target.self(ptr);
    if (slot >= t.slots.len) return null;
    // the rows land in the prompt-taps buffer a queued ingest may still read
    t.drainBehind() catch return null;
    const s = &t.slots[slot];
    const c = t.env.c;
    const w = tapWidth(c);
    const end: u64 = if (s.open) s.base else s.hist.items.len;
    if (w == 0 or s.after_prompt or rows == 0 or start + rows > end or start + ringRows(c) < end) return null;
    const out = s.ptaps.slice(u16, @as(usize, rows) * w);
    for (0..rows) |i| @memcpy(out[i * w ..][0..w], s.ring[((start + i) % ringRows(c)) * w ..][0..w]);
    t.stats.history_rows += rows;
    return .{ .address = @intFromPtr(s.ptaps.contents()), .rows = rows, .stride = @intCast(w) };
}

pub fn taps(ptr: *anyopaque, slot: u32) iface.Taps {
    const t = Target.self(ptr);
    const s = &t.slots[slot];
    const w: u32 = @intCast(tapWidth(t.env.c));
    if (s.after_prompt) return .{ .address = @intFromPtr(s.ptaps.contents()), .rows = s.ptaps_rows, .stride = w };
    const tb = s.kv.taps orelse return .{ .address = 0, .rows = 0, .stride = w };
    return .{ .address = @intFromPtr(tb.contents()), .rows = s.rows, .stride = w, .map = t.tree.map(slot) };
}
