//! Resident EXL3 dense projection loader (TP=1/TP=2 K/N tile slicing) and encoder for Amazon-FMR/Ergo.
const std = @import("std");
const mtl = @import("metal");
const exl3 = @import("../../core/exl3_projection.zig");
const cfg = @import("config.zig");
const sr = @import("shard_reader.zig");

pub const Exl3Dense = struct {
    buf: mtl.Buffer,
    matrix: exl3.Matrix,

    pub fn bytes(m: *const Exl3Dense) u64 {
        return m.buf.length();
    }

    pub fn deinit(m: *Exl3Dense) void {
        m.buf.deinit();
    }
};

pub const SliceRange = struct {
    lo: usize,
    len: usize,
};

fn align64(n: usize) usize {
    return (n + 63) & ~@as(usize, 63);
}

pub fn validateSliceRanges(total_k: usize, total_n: usize, k_range: SliceRange, n_ranges: []const SliceRange) !struct { k: usize, n: usize } {
    if (total_k == 0 or total_n == 0 or total_k % 128 != 0 or total_n % 128 != 0) return error.UnsupportedExl3Shape;
    if (k_range.len == 0 or k_range.lo % 128 != 0 or k_range.len % 128 != 0) return error.UnsupportedExl3Shape;
    if (k_range.lo + k_range.len > total_k) return error.UnsupportedExl3Shape;
    if (n_ranges.len == 0) return error.UnsupportedExl3Shape;
    var out_n: usize = 0;
    for (n_ranges) |nr| {
        if (nr.len == 0 or nr.lo % 128 != 0 or nr.len % 128 != 0) return error.UnsupportedExl3Shape;
        if (nr.lo + nr.len > total_n) return error.UnsupportedExl3Shape;
        out_n += nr.len;
    }
    return .{ .k = k_range.len, .n = out_n };
}

pub fn hasTensor(ck: *const sr.ShardReader, kbuf: *[224]u8, prefix: []const u8, li: usize, base: []const u8) bool {
    const key = std.fmt.bufPrint(kbuf, "{s}layers.{d}.{s}.trellis", .{ prefix, li, base }) catch return false;
    return ck.getOptional(key) != null;
}

pub fn loadSliced(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    ck: *const sr.ShardReader,
    prefix: []const u8,
    li: usize,
    base: []const u8,
    total_k: usize,
    total_n: usize,
    k_range: SliceRange,
    n_ranges: []const SliceRange,
) !Exl3Dense {
    const dims = try validateSliceRanges(total_k, total_n, k_range, n_ranges);
    var kbuf: [224]u8 = undefined;
    const t_loc = try ck.get(try std.fmt.bufPrint(&kbuf, "{s}layers.{d}.{s}.trellis", .{ prefix, li, base }));
    const su_loc = try ck.get(try std.fmt.bufPrint(&kbuf, "{s}layers.{d}.{s}.suh", .{ prefix, li, base }));
    const sv_loc = try ck.get(try std.fmt.bufPrint(&kbuf, "{s}layers.{d}.{s}.svh", .{ prefix, li, base }));
    const cb: exl3.format.Codebook = if (ck.getOptional(try std.fmt.bufPrint(&kbuf, "{s}layers.{d}.{s}.mul1", .{ prefix, li, base })) != null)
        .mul1
    else if (ck.getOptional(try std.fmt.bufPrint(&kbuf, "{s}layers.{d}.{s}.mcg", .{ prefix, li, base })) != null)
        .mcg
    else
        .inst3;

    const full_kt = total_k / 16;
    const full_nt = total_n / 16;
    if (t_loc.dtype != .i16 or t_loc.rank != 3 or t_loc.shape[0] != full_kt or t_loc.shape[1] != full_nt) return error.UnexpectedTensor;
    if (t_loc.shape[2] == 0 or (t_loc.shape[2] % 8) != 0) return error.UnexpectedTensor;
    if (su_loc.dtype != .f16 or su_loc.len < total_k * 2) return error.UnexpectedTensor;
    if (sv_loc.dtype != .f16 or sv_loc.len < total_n * 2) return error.UnexpectedTensor;

    const halves: u16 = @intCast(t_loc.shape[2] / 8);
    const tile_b: usize = @as(usize, halves) * 16;
    const out_kt = dims.k / 16;
    const out_nt = dims.n / 16;
    const trellis_bytes = out_kt * out_nt * tile_b;
    const su_off = align64(trellis_bytes);
    const sv_off = align64(su_off + dims.k * 2);
    const total_bytes = align64(sv_off + dims.n * 2);

    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const buf = try device.buffer(total_bytes, opts);
    errdefer buf.deinit();

    const k_tile_lo = k_range.lo / 16;
    const full_row_b = full_nt * tile_b;
    const contiguous_n = n_ranges.len == 1 and n_ranges[0].lo == 0 and n_ranges[0].len == total_n;
    if (contiguous_n) {
        try ck.readSlice(t_loc, @as(u64, k_tile_lo) * full_row_b, buf.contents()[0..trellis_bytes]);
    } else {
        const row_tmp = try gpa.alloc(u8, full_row_b);
        defer gpa.free(row_tmp);
        const out_row_b = out_nt * tile_b;
        for (0..out_kt) |ki| {
            try ck.readSlice(t_loc, @as(u64, k_tile_lo + ki) * full_row_b, row_tmp);
            const dst_row = buf.contents()[ki * out_row_b ..][0..out_row_b];
            var dst_nt: usize = 0;
            for (n_ranges) |nr| {
                const nt_lo = nr.lo / 16;
                const nt_len = nr.len / 16;
                @memcpy(
                    dst_row[dst_nt * tile_b ..][0 .. nt_len * tile_b],
                    row_tmp[nt_lo * tile_b ..][0 .. nt_len * tile_b],
                );
                dst_nt += nt_len;
            }
        }
    }

    try ck.readSlice(su_loc, @as(u64, k_range.lo) * 2, buf.contents()[su_off..][0 .. dims.k * 2]);
    var sv_dst: usize = 0;
    for (n_ranges) |nr| {
        try ck.readSlice(sv_loc, @as(u64, nr.lo) * 2, buf.contents()[sv_off + sv_dst ..][0 .. nr.len * 2]);
        sv_dst += nr.len * 2;
    }

    const mat: exl3.Matrix = .{
        .trellis = .{ .buffer = buf, .offset = 0 },
        .suh = .{ .buffer = buf, .offset = su_off },
        .svh = .{ .buffer = buf, .offset = sv_off },
        .k = dims.k,
        .n = dims.n,
        .width = .{ .halves = halves },
        .codebook = cb,
    };
    try mat.validate();
    return .{ .buf = buf, .matrix = mat };
}

pub fn tryLoadWqkv(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    ck: *const sr.ShardReader,
    c: *const cfg.Config,
    prefix: []const u8,
    li: usize,
    qh: cfg.Part,
    kvh: cfg.Part,
) !?Exl3Dense {
    var kbuf: [224]u8 = undefined;
    if (!hasTensor(ck, &kbuf, prefix, li, "attention.wqkv")) return null;
    const hd: usize = c.head_dim;
    const q_tot = @as(usize, c.num_attention_heads) * hd;
    const kv_tot = @as(usize, c.num_key_value_heads) * hd;
    const total_n = q_tot + 2 * kv_tot;
    const ranges = [_]SliceRange{
        .{ .lo = @as(usize, qh.lo) * hd, .len = @as(usize, qh.len()) * hd },
        .{ .lo = q_tot + @as(usize, kvh.lo) * hd, .len = @as(usize, kvh.len()) * hd },
        .{ .lo = q_tot + kv_tot + @as(usize, kvh.lo) * hd, .len = @as(usize, kvh.len()) * hd },
    };
    const is_full = qh.lo == 0 and qh.len() == c.num_attention_heads and kvh.lo == 0 and kvh.len() == c.num_key_value_heads;
    const full_slice = [_]SliceRange{.{ .lo = 0, .len = total_n }};
    return try loadSliced(gpa, device, ck, prefix, li, "attention.wqkv", c.hidden_size, total_n, .{ .lo = 0, .len = c.hidden_size }, if (is_full) &full_slice else &ranges);
}

pub fn tryLoadWo(gpa: std.mem.Allocator, device: mtl.Device, ck: *const sr.ShardReader, c: *const cfg.Config, prefix: []const u8, li: usize, qh: cfg.Part) !?Exl3Dense {
    var kbuf: [224]u8 = undefined;
    if (!hasTensor(ck, &kbuf, prefix, li, "attention.wo")) return null;
    const hd: usize = c.head_dim;
    const total_k = @as(usize, c.num_attention_heads) * hd;
    const full_n = [_]SliceRange{.{ .lo = 0, .len = c.hidden_size }};
    return try loadSliced(gpa, device, ck, prefix, li, "attention.wo", total_k, c.hidden_size, .{ .lo = @as(usize, qh.lo) * hd, .len = @as(usize, qh.len()) * hd }, &full_n);
}

pub fn tryLoadDenseUp(gpa: std.mem.Allocator, device: mtl.Device, ck: *const sr.ShardReader, c: *const cfg.Config, prefix: []const u8, li: usize, dp: cfg.Part) !?Exl3Dense {
    var kbuf: [224]u8 = undefined;
    const base: []const u8 = if (hasTensor(ck, &kbuf, prefix, li, "feed_forward.up")) "feed_forward.up" else if (hasTensor(ck, &kbuf, prefix, li, "feed_forward.up_proj")) "feed_forward.up_proj" else return null;
    const n_r = [_]SliceRange{.{ .lo = dp.lo, .len = dp.len() }};
    return try loadSliced(gpa, device, ck, prefix, li, base, c.hidden_size, c.first_dense_intermediate_size, .{ .lo = 0, .len = c.hidden_size }, &n_r);
}

pub fn tryLoadDenseDown(gpa: std.mem.Allocator, device: mtl.Device, ck: *const sr.ShardReader, c: *const cfg.Config, prefix: []const u8, li: usize, dp: cfg.Part) !?Exl3Dense {
    var kbuf: [224]u8 = undefined;
    const base: []const u8 = if (hasTensor(ck, &kbuf, prefix, li, "feed_forward.down")) "feed_forward.down" else if (hasTensor(ck, &kbuf, prefix, li, "feed_forward.down_proj")) "feed_forward.down_proj" else return null;
    const n_r = [_]SliceRange{.{ .lo = 0, .len = c.hidden_size }};
    return try loadSliced(gpa, device, ck, prefix, li, base, c.first_dense_intermediate_size, c.hidden_size, .{ .lo = dp.lo, .len = dp.len() }, &n_r);
}

pub fn tryLoadSharedUp(gpa: std.mem.Allocator, device: mtl.Device, ck: *const sr.ShardReader, c: *const cfg.Config, prefix: []const u8, li: usize, sp: cfg.Part) !?Exl3Dense {
    var kbuf: [224]u8 = undefined;
    if (!hasTensor(ck, &kbuf, prefix, li, "feed_forward.shared_up_proj")) return null;
    const n_r = [_]SliceRange{.{ .lo = sp.lo, .len = sp.len() }};
    return try loadSliced(gpa, device, ck, prefix, li, "feed_forward.shared_up_proj", c.hidden_size, c.shared_intermediate_size, .{ .lo = 0, .len = c.hidden_size }, &n_r);
}

pub fn tryLoadSharedDown(gpa: std.mem.Allocator, device: mtl.Device, ck: *const sr.ShardReader, c: *const cfg.Config, prefix: []const u8, li: usize, sp: cfg.Part) !?Exl3Dense {
    var kbuf: [224]u8 = undefined;
    if (!hasTensor(ck, &kbuf, prefix, li, "feed_forward.shared_down_proj")) return null;
    const n_r = [_]SliceRange{.{ .lo = 0, .len = c.hidden_size }};
    return try loadSliced(gpa, device, ck, prefix, li, "feed_forward.shared_down_proj", c.shared_intermediate_size, c.hidden_size, .{ .lo = sp.lo, .len = sp.len() }, &n_r);
}

pub fn encode(
    pipes: *const exl3.Pipelines,
    enc: mtl.ComputeEncoder,
    m: Exl3Dense,
    x: mtl.Buffer,
    x_off: usize,
    y: mtl.Buffer,
    y_off: usize,
    scratch: mtl.Buffer,
    rows: u32,
    in_k: u32,
    out_n: u32,
    out_f32: bool,
) void {
    exl3.encode(
        pipes,
        enc,
        m.matrix,
        .{ .buffer = x, .offset = x_off },
        .{ .buffer = y, .offset = y_off },
        .{ .buffer = scratch, .offset = 0 },
        .{
            .count = rows,
            .x_stride = in_k,
            .y_stride = out_n,
            .output = if (out_f32) .f32 else .bf16,
        },
    ) catch @panic("ergo exl3 dense encode failed");
}

pub fn maxScratchBytes(c: *const cfg.Config, world: u32, rank: u32, rows: usize) !usize {
    const H: usize = c.hidden_size;
    const q_rows = @as(usize, c.qHeads(world, rank).len()) * c.head_dim;
    const kv_rows = @as(usize, c.kvHeads(world, rank).len()) * c.head_dim;
    const qkv_dim = q_rows + 2 * kv_rows;
    const dense_w: usize = c.denseCols(world, rank).len();
    const sh_w: usize = c.sharedCols(world, rank).len();
    var best = try exl3.scratchBytes(H, qkv_dim, rows);
    best = @max(best, try exl3.scratchBytes(q_rows, H, rows));
    best = @max(best, try exl3.scratchBytes(H, dense_w, rows));
    best = @max(best, try exl3.scratchBytes(dense_w, H, rows));
    best = @max(best, try exl3.scratchBytes(H, sh_w, rows));
    best = @max(best, try exl3.scratchBytes(sh_w, H, rows));
    return best;
}

test "validateSliceRanges accepts TP=1 and TP=2 Ergo geometries and rejects unaligned slices" {
    const tp2_qkv = [_]SliceRange{
        .{ .lo = 4096, .len = 4096 },
        .{ .lo = 8704, .len = 512 },
        .{ .lo = 9728, .len = 512 },
    };
    const d = try validateSliceRanges(8192, 10240, .{ .lo = 0, .len = 8192 }, &tp2_qkv);
    try std.testing.expectEqual(@as(usize, 8192), d.k);
    try std.testing.expectEqual(@as(usize, 5120), d.n);

    const tp2_wo = [_]SliceRange{.{ .lo = 0, .len = 8192 }};
    const dw = try validateSliceRanges(8192, 8192, .{ .lo = 4096, .len = 4096 }, &tp2_wo);
    try std.testing.expectEqual(@as(usize, 4096), dw.k);
    try std.testing.expectEqual(@as(usize, 8192), dw.n);

    try std.testing.expectError(error.UnsupportedExl3Shape, validateSliceRanges(8192, 8192, .{ .lo = 64, .len = 4096 }, &tp2_wo));
    try std.testing.expectError(error.UnsupportedExl3Shape, validateSliceRanges(8192, 8192, .{ .lo = 4096, .len = 4224 }, &tp2_wo));
}

test "maxScratchBytes covers Ergo TP=1 and TP=2 dense shapes" {
    const c: cfg.Config = .{};
    const sc1 = try maxScratchBytes(&c, 1, 0, 16);
    const sc2 = try maxScratchBytes(&c, 2, 1, 16);
    try std.testing.expect(sc1 > sc2);
    try std.testing.expectEqual(try exl3.scratchBytes(8192, 32768, 16), sc1);
}
