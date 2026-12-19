//! Exact Mistral 5 prompt-cache snapshots: GDP state, full-attention KV/indexer prefixes, and MTP KV/indexer prefixes.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const be = @import("backend.zig");
const Metal = be.Metal;

const kv_row_bytes: usize = 256 * 2; // [1, 256] bf16
const shared_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

fn ikRowBytes(ik_q8: bool) usize {
    return if (ik_q8) 128 else 256;
}

fn iksRowBytes(ik_q8: bool) usize {
    return if (ik_q8) 4 else 0;
}

fn layerRowBytes(ik_q8: bool) usize {
    return kv_row_bytes * 2 + ikRowBytes(ik_q8) + iksRowBytes(ik_q8);
}

/// One immutable saved prefix state owned by the prompt-cache store.
pub const Snap = struct {
    buf: mtl.Buffer,
    at: u32,
    raw_bytes: usize,
    bytes: u64,
    has_mtp: bool,
    mtp_next_tok: u32,
};

fn rawBytes(m: *const Metal, at: u32, has_mtp: bool) usize {
    const fixed: usize = m.ssm_bytes + m.conv_bytes;
    const layers: usize = @as(usize, m.model.c.n_full_attn) + @as(usize, @intFromBool(has_mtp));
    return fixed + @as(usize, at) * layers * layerRowBytes(m.ik_q8);
}

/// Worst-case snapshot byte size at `at` tokens (includes MTP caches whenever MTP is loaded).
pub fn bytes(m: *const Metal, at: u32) u64 {
    return @max(64, @as(u64, rawBytes(m, at, m.mtp_depth > 0 and m.model.mtp != null)));
}

fn copy(m: *Metal, slot: u32, snap: *const Snap, into_snap: bool, copy_mtp: bool) !void {
    const sl = &m.slots[slot];
    const c = &m.model.c;
    const at: usize = snap.at;
    const ik_rb = ikRowBytes(m.ik_q8);
    const iks_rb = iksRowBytes(m.ik_q8);
    const kv_len = at * kv_row_bytes;
    const ik_len = at * ik_rb;
    const iks_len = at * iks_rb;
    const kv_stride = @as(usize, m.max_ctx) * kv_row_bytes;
    const ik_stride = @as(usize, m.max_ctx) * ik_rb;
    const iks_stride = @as(usize, m.max_ctx) * iks_rb;

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = m.queue.commandBuffer();
    const e = cb.blit();
    var off: usize = 0;

    if (m.ssm_bytes > 0) {
        if (into_snap) e.copy(sl.ssm, 0, snap.buf, off, m.ssm_bytes) else e.copy(snap.buf, off, sl.ssm, 0, m.ssm_bytes);
        off += m.ssm_bytes;
    }
    if (m.conv_bytes > 0) {
        if (into_snap) e.copy(sl.conv, 0, snap.buf, off, m.conv_bytes) else e.copy(snap.buf, off, sl.conv, 0, m.conv_bytes);
        off += m.conv_bytes;
    }
    for (0..c.n_full_attn) |l| {
        const kv_off = l * kv_stride;
        const ik_off = l * ik_stride;
        const iks_off = l * iks_stride;
        if (kv_len > 0) {
            if (into_snap) e.copy(sl.k_cache, kv_off, snap.buf, off, kv_len) else e.copy(snap.buf, off, sl.k_cache, kv_off, kv_len);
            off += kv_len;
            if (into_snap) e.copy(sl.v_cache, kv_off, snap.buf, off, kv_len) else e.copy(snap.buf, off, sl.v_cache, kv_off, kv_len);
            off += kv_len;
        }
        if (ik_len > 0) {
            if (into_snap) e.copy(sl.ik_cache, ik_off, snap.buf, off, ik_len) else e.copy(snap.buf, off, sl.ik_cache, ik_off, ik_len);
            off += ik_len;
        }
        if (iks_len > 0) {
            const sc = sl.ik_scale orelse return error.Mistral5SnapshotSize;
            if (into_snap) e.copy(sc, iks_off, snap.buf, off, iks_len) else e.copy(snap.buf, off, sc, iks_off, iks_len);
            off += iks_len;
        }
    }
    if (snap.has_mtp) {
        if (copy_mtp) {
            const mk = sl.mtp_k_cache orelse return error.Mistral5SnapshotNoMtp;
            const mv = sl.mtp_v_cache orelse return error.Mistral5SnapshotNoMtp;
            const mik = sl.mtp_ik_cache orelse return error.Mistral5SnapshotNoMtp;
            if (kv_len > 0) {
                if (into_snap) e.copy(mk, 0, snap.buf, off, kv_len) else e.copy(snap.buf, off, mk, 0, kv_len);
                off += kv_len;
                if (into_snap) e.copy(mv, 0, snap.buf, off, kv_len) else e.copy(snap.buf, off, mv, 0, kv_len);
                off += kv_len;
            }
            if (ik_len > 0) {
                if (into_snap) e.copy(mik, 0, snap.buf, off, ik_len) else e.copy(snap.buf, off, mik, 0, ik_len);
                off += ik_len;
            }
            if (iks_len > 0) {
                const msc = sl.mtp_ik_scale orelse return error.Mistral5SnapshotNoMtp;
                if (into_snap) e.copy(msc, 0, snap.buf, off, iks_len) else e.copy(snap.buf, off, msc, 0, iks_len);
                off += iks_len;
            }
        } else {
            off += at * layerRowBytes(m.ik_q8);
        }
    }
    e.end();
    if (off != snap.raw_bytes) return error.Mistral5SnapshotSize;
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("mistral5: prompt snapshot copy failed: {s}", .{msg});
        return error.Mistral5SnapshotGpuFailed;
    }
}

/// Copy `stream`'s live slot state at `at` tokens into a newly allocated snapshot.
pub fn save(m: *Metal, stream: *const lanes.Stream, at: u32) !*Snap {
    if (!m.healthy.load(.acquire)) return error.Mistral5EngineFailed;
    const slot = try m.find(stream);
    const sl = &m.slots[slot];
    if (at == 0 or at >= stream.prompt_len or at > m.max_ctx or sl.pos != at or sl.pending_rollback != null) {
        return error.Mistral5SnapshotPosition;
    }
    const want_mtp = m.mtp_depth > 0 and stream.drafts and m.model.mtp != null;
    if (want_mtp) {
        if (sl.mtp_pos != at) return error.Mistral5SnapshotMtpPosition;
    } else if (sl.mtp_pos != 0) {
        return error.Mistral5SnapshotMtpPosition;
    }
    const raw = rawBytes(m, at, want_mtp);
    const alloc_bytes: usize = @max(64, raw);
    const snap = try m.a.create(Snap);
    errdefer m.a.destroy(snap);
    const buf = try m.device.buffer(alloc_bytes, shared_opts);
    errdefer buf.deinit();
    m.snap_resident.add(buf);
    m.snap_resident.commit();
    errdefer {
        m.snap_resident.remove(buf);
        m.snap_resident.commit();
    }
    snap.* = .{
        .buf = buf,
        .at = at,
        .raw_bytes = raw,
        .bytes = @intCast(alloc_bytes),
        .has_mtp = want_mtp,
        .mtp_next_tok = if (want_mtp) stream.prompt()[at] else 0,
    };
    try copy(m, slot, snap, true, want_mtp);
    return snap;
}

/// Restore `snap` into a freshly reset `slot` for `stream`. Caller resets `slot` on error.
pub fn restore(m: *Metal, slot: u32, snap: *const Snap, stream: *const lanes.Stream) !void {
    if (!m.healthy.load(.acquire)) return error.Mistral5EngineFailed;
    if (snap.at == 0 or snap.at >= stream.prompt_len or snap.at > m.max_ctx) {
        return error.Mistral5SnapshotPosition;
    }
    if (stream.reuse.at != 0 and snap.at != stream.reuse.at) {
        return error.Mistral5SnapshotPosition;
    }
    const want_mtp = m.mtp_depth > 0 and stream.drafts and m.model.mtp != null;
    if (want_mtp) {
        if (!snap.has_mtp) return error.Mistral5SnapshotNoMtp;
        if (snap.mtp_next_tok != stream.prompt()[snap.at]) return error.Mistral5SnapshotLookaheadMismatch;
    }
    try copy(m, slot, snap, false, want_mtp);
    const sl = &m.slots[slot];
    sl.pos = snap.at;
    sl.mtp_pos = if (want_mtp) snap.at else 0;
    sl.last_verify_start = 0;
    sl.last_verify_rows = 0;
    sl.pending_rollback = null;
    sl.held_count = 0;
}

pub fn drop(m: *Metal, snap: *Snap) void {
    m.snap_resident.remove(snap.buf);
    m.snap_resident.commit();
    snap.buf.deinit();
    m.a.destroy(snap);
}

pub fn snapBytes(ptr: *anyopaque, at: u32) u64 {
    const m: *const Metal = @ptrCast(@alignCast(ptr));
    return bytes(m, at);
}

pub fn snapSave(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
    const m: *Metal = @ptrCast(@alignCast(ptr));
    const stream: *const lanes.Stream = @ptrCast(@alignCast(owner orelse return error.Mistral5SnapshotOwner));
    return @ptrCast(try save(m, stream, at));
}

pub fn snapRestore(_: *anyopaque, _: ?*anyopaque, _: *anyopaque) anyerror!void {
    return error.BackendRestores; // acquire() restores stream.reuse.saved before the first prompt chunk
}

pub fn snapDrop(ptr: *anyopaque, saved: *anyopaque) void {
    const m: *Metal = @ptrCast(@alignCast(ptr));
    drop(m, @ptrCast(@alignCast(saved)));
}

pub fn snapCharged(_: *anyopaque, saved: *anyopaque) u64 {
    const snap: *const Snap = @ptrCast(@alignCast(saved));
    return snap.bytes;
}
