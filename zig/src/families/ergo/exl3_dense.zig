//! Resident EXL3 dense projection loader (TP=1/TP=2 K/N tile slicing) and Metal 4 NAX encoder for Amazon-FMR/Ergo.
const std = @import("std");
const mtl = @import("metal");
const exl3 = @import("../../core/exl3_projection.zig");
const cfg = @import("config.zig");
const exl3_coop = @import("exl3_coop.zig");
const sr = @import("shard_reader.zig");

pub const Exl3FastKind = enum(u8) {
    none = 0,
    mul1_4 = 1,
    mul1_5,
    mul1_6,
    mul1_7,
    mul1_8,
    mul1_9,
    mul1_10,
    mul1_11,
    mul1_12,
    mul1_13,
    mul1_14,
    mul1_15,
    mul1_16,
    mcg_4,
    mcg_6,
    mcg_8,
    mcg_10,
    mcg_12,
    mcg_14,
    mcg_16,

    pub fn from(halves: u16, cb: exl3.format.Codebook) Exl3FastKind {
        return switch (cb) {
            .mul1 => if (halves >= 4 and halves <= 16) @fromBackingInt(@intCast(1 + (halves - 4))) else .none,
            .mcg => if (halves >= 4 and halves <= 16 and (halves & 1) == 0) @fromBackingInt(@intCast(14 + ((halves - 4) >> 1))) else .none,
            else => .none,
        };
    }

    pub fn bit(k: Exl3FastKind) u32 {
        return if (k == .none) 0 else @as(u32, 1) << @intCast(@backingInt(k) - 1);
    }
};

pub const Exl3FastSet = struct {
    m1: ?mtl.Pipeline = null,
    m4: ?mtl.Pipeline = null,
    m8: ?mtl.Pipeline = null,
    m16: ?mtl.Pipeline = null,
    s4_m1: ?mtl.Pipeline = null,
    s4_m4: ?mtl.Pipeline = null,
    s4_m8: ?mtl.Pipeline = null,
    s4_m16: ?mtl.Pipeline = null,
    prefill: ?mtl.Pipeline = null,

    pub fn deinit(s: *Exl3FastSet) void {
        if (s.m1) |p| p.deinit();
        if (s.m4) |p| p.deinit();
        if (s.m8) |p| p.deinit();
        if (s.m16) |p| p.deinit();
        if (s.s4_m1) |p| p.deinit();
        if (s.s4_m4) |p| p.deinit();
        if (s.s4_m8) |p| p.deinit();
        if (s.s4_m16) |p| p.deinit();
        if (s.prefill) |p| p.deinit();
    }
};

pub const fast_names = [_][]const u8{
    "mul1_4",  "mul1_5",  "mul1_6",  "mul1_7",  "mul1_8",  "mul1_9",  "mul1_10",
    "mul1_11", "mul1_12", "mul1_13", "mul1_14", "mul1_15", "mul1_16", "mcg_4",
    "mcg_6",   "mcg_8",   "mcg_10",  "mcg_12",  "mcg_14",  "mcg_16",
};

pub const DenseFastTable = struct {
    sets: [fast_names.len]Exl3FastSet = @splat(.{}),

    pub fn deinit(t: *DenseFastTable) void {
        for (&t.sets) |*s| s.deinit();
    }

    pub fn prepare(t: *DenseFastTable, device: mtl.Device, lib: mtl.Library, mask: u32) void {
        inline for (fast_names, 0..) |nm, i| {
            if ((mask & (@as(u32, 1) << @intCast(i))) != 0 and t.sets[i].m8 == null) {
                t.sets[i] = .{
                    .m1 = mtl.Pipeline.init(device, lib, "ergo_exl3_dense_" ++ nm ++ "_m1", false) catch null,
                    .m4 = mtl.Pipeline.init(device, lib, "ergo_exl3_dense_" ++ nm ++ "_m4", false) catch null,
                    .m8 = mtl.Pipeline.init(device, lib, "ergo_exl3_dense_" ++ nm ++ "_m8", false) catch null,
                    .m16 = mtl.Pipeline.init(device, lib, "ergo_exl3_dense_" ++ nm ++ "_m16", false) catch null,
                    .s4_m1 = mtl.Pipeline.init(device, lib, "ergo_exl3_dense_" ++ nm ++ "_s4_m1", false) catch null,
                    .s4_m4 = mtl.Pipeline.init(device, lib, "ergo_exl3_dense_" ++ nm ++ "_s4_m4", false) catch null,
                    .s4_m8 = mtl.Pipeline.init(device, lib, "ergo_exl3_dense_" ++ nm ++ "_s4_m8", false) catch null,
                    .s4_m16 = mtl.Pipeline.init(device, lib, "ergo_exl3_dense_" ++ nm ++ "_s4_m16", false) catch null,
                    .prefill = mtl.Pipeline.init(device, lib, "ergo_exl3_dense_" ++ nm ++ "_prefill", false) catch null,
                };
            }
        }
    }

    pub const Selection = struct { pipe: mtl.Pipeline, tg: usize, prefill: bool };

    pub fn select(t: *const DenseFastTable, kind: Exl3FastKind, rows: u32) ?Selection {
        return t.selectForN(kind, rows, 0);
    }

    pub fn selectForN(t: *const DenseFastTable, kind: Exl3FastKind, rows: u32, out_n: u32) ?Selection {
        if (kind == .none) return null;
        const set = t.sets[@backingInt(kind) - 1];
        // SK=4 (128 th/TG) saturates DRAM on wide dense projections (N >= 8192) uniformly across m1..m16 for 0-ULP parity.
        if (out_n >= 8192) {
            if (rows == 1) if (set.s4_m1) |p| return .{ .pipe = p, .tg = 128, .prefill = false };
            if (rows <= 4) if (set.s4_m4) |p| return .{ .pipe = p, .tg = 128, .prefill = false };
            if (rows <= 8) if (set.s4_m8) |p| return .{ .pipe = p, .tg = 128, .prefill = false };
            if (rows <= 16) if (set.s4_m16) |p| return .{ .pipe = p, .tg = 128, .prefill = false };
        }
        if (rows == 1) if (set.m1) |p| return .{ .pipe = p, .tg = 256, .prefill = false };
        if (rows <= 4) if (set.m4) |p| return .{ .pipe = p, .tg = 256, .prefill = false };
        if (rows <= 8) if (set.m8) |p| return .{ .pipe = p, .tg = 256, .prefill = false };
        if (rows <= 16) if (set.m16) |p| return .{ .pipe = p, .tg = 256, .prefill = false };
        if (set.prefill) |p| return .{ .pipe = p, .tg = 128, .prefill = true };
        return null;
    }
};

pub const DenseMatArgs = extern struct { k: u32, n: u32, rows: u32, pad1: u32 = 0 };
pub const DenseFuseArgs = extern struct { rows: u32, inter: u32, sv_signs: u32, su_signs: u32 };

pub const Exl3Dense = struct {
    buf: mtl.Buffer,
    matrix: exl3.Matrix,
    fast_kind: Exl3FastKind = .none,

    pub fn bytes(m: *const Exl3Dense) u64 {
        return m.buf.length();
    }

    pub fn deinit(m: *const Exl3Dense) void {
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

pub fn sumsOffset(rows: u32, in_k: u32) usize {
    return ((@as(usize, rows) * in_k * 2) + 15) & ~@as(usize, 15);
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
    use_fast: bool,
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
    const fk: Exl3FastKind = if (use_fast and (dims.k % 256) == 0 and (out_nt & 1) == 0) Exl3FastKind.from(halves, cb) else .none;
    const trellis_bytes = out_kt * out_nt * tile_b;
    const su_off = align64(trellis_bytes);
    const sv_off = align64(su_off + dims.k * 2);
    const total_bytes = align64(sv_off + dims.n * 2);

    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const buf = try device.buffer(total_bytes, opts);
    errdefer buf.deinit();

    const k_tile_lo = k_range.lo / 16;
    const full_row_b = full_nt * tile_b;
    const out_row_b = out_nt * tile_b;
    const pair_b = tile_b * 2;
    const contiguous_n = n_ranges.len == 1 and n_ranges[0].lo == 0 and n_ranges[0].len == total_n;
    const dst_all = buf.contents()[0..trellis_bytes];

    if (fk != .none) {
        // Repack [out_kt, out_nt, tile_b] -> K-contiguous [out_nt/2, out_kt, pair_b] for Metal 4 NAX streaming.
        if (contiguous_n) {
            const raw_tmp = try gpa.alloc(u8, trellis_bytes);
            defer gpa.free(raw_tmp);
            try ck.readSlice(t_loc, @as(u64, k_tile_lo) * full_row_b, raw_tmp);
            for (0..out_kt) |ki| {
                const src_k = raw_tmp[ki * out_row_b ..][0..out_row_b];
                for (0..out_nt / 2) |np| {
                    @memcpy(dst_all[(np * out_kt + ki) * pair_b ..][0..pair_b], src_k[np * pair_b ..][0..pair_b]);
                }
            }
        } else {
            const row_tmp = try gpa.alloc(u8, full_row_b);
            defer gpa.free(row_tmp);
            const out_row = try gpa.alloc(u8, out_row_b);
            defer gpa.free(out_row);
            for (0..out_kt) |ki| {
                try ck.readSlice(t_loc, @as(u64, k_tile_lo + ki) * full_row_b, row_tmp);
                var dst_nt: usize = 0;
                for (n_ranges) |nr| {
                    const nt_lo = nr.lo / 16;
                    const nt_len = nr.len / 16;
                    @memcpy(out_row[dst_nt * tile_b ..][0 .. nt_len * tile_b], row_tmp[nt_lo * tile_b ..][0 .. nt_len * tile_b]);
                    dst_nt += nt_len;
                }
                for (0..out_nt / 2) |np| {
                    @memcpy(dst_all[(np * out_kt + ki) * pair_b ..][0..pair_b], out_row[np * pair_b ..][0..pair_b]);
                }
            }
        }
    } else if (contiguous_n) {
        try ck.readSlice(t_loc, @as(u64, k_tile_lo) * full_row_b, dst_all);
    } else {
        const row_tmp = try gpa.alloc(u8, full_row_b);
        defer gpa.free(row_tmp);
        for (0..out_kt) |ki| {
            try ck.readSlice(t_loc, @as(u64, k_tile_lo + ki) * full_row_b, row_tmp);
            const dst_row = dst_all[ki * out_row_b ..][0..out_row_b];
            var dst_nt: usize = 0;
            for (n_ranges) |nr| {
                const nt_lo = nr.lo / 16;
                const nt_len = nr.len / 16;
                @memcpy(dst_row[dst_nt * tile_b ..][0 .. nt_len * tile_b], row_tmp[nt_lo * tile_b ..][0 .. nt_len * tile_b]);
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
    return .{ .buf = buf, .matrix = mat, .fast_kind = fk };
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
    use_fast: bool,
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
    return try loadSliced(gpa, device, ck, prefix, li, "attention.wqkv", c.hidden_size, total_n, .{ .lo = 0, .len = c.hidden_size }, if (is_full) &full_slice else &ranges, use_fast);
}

pub fn tryLoadWo(gpa: std.mem.Allocator, device: mtl.Device, ck: *const sr.ShardReader, c: *const cfg.Config, prefix: []const u8, li: usize, qh: cfg.Part, use_fast: bool) !?Exl3Dense {
    var kbuf: [224]u8 = undefined;
    if (!hasTensor(ck, &kbuf, prefix, li, "attention.wo")) return null;
    const hd: usize = c.head_dim;
    const total_k = @as(usize, c.num_attention_heads) * hd;
    const full_n = [_]SliceRange{.{ .lo = 0, .len = c.hidden_size }};
    return try loadSliced(gpa, device, ck, prefix, li, "attention.wo", total_k, c.hidden_size, .{ .lo = @as(usize, qh.lo) * hd, .len = @as(usize, qh.len()) * hd }, &full_n, use_fast);
}

pub fn tryLoadDenseUp(gpa: std.mem.Allocator, device: mtl.Device, ck: *const sr.ShardReader, c: *const cfg.Config, prefix: []const u8, li: usize, dp: cfg.Part, use_fast: bool) !?Exl3Dense {
    var kbuf: [224]u8 = undefined;
    const base: []const u8 = if (hasTensor(ck, &kbuf, prefix, li, "feed_forward.up")) "feed_forward.up" else if (hasTensor(ck, &kbuf, prefix, li, "feed_forward.up_proj")) "feed_forward.up_proj" else return null;
    const n_r = [_]SliceRange{.{ .lo = dp.lo, .len = dp.len() }};
    return try loadSliced(gpa, device, ck, prefix, li, base, c.hidden_size, c.first_dense_intermediate_size, .{ .lo = 0, .len = c.hidden_size }, &n_r, use_fast);
}

pub fn tryLoadDenseDown(gpa: std.mem.Allocator, device: mtl.Device, ck: *const sr.ShardReader, c: *const cfg.Config, prefix: []const u8, li: usize, dp: cfg.Part, use_fast: bool) !?Exl3Dense {
    var kbuf: [224]u8 = undefined;
    const base: []const u8 = if (hasTensor(ck, &kbuf, prefix, li, "feed_forward.down")) "feed_forward.down" else if (hasTensor(ck, &kbuf, prefix, li, "feed_forward.down_proj")) "feed_forward.down_proj" else return null;
    const n_r = [_]SliceRange{.{ .lo = 0, .len = c.hidden_size }};
    return try loadSliced(gpa, device, ck, prefix, li, base, c.first_dense_intermediate_size, c.hidden_size, .{ .lo = dp.lo, .len = dp.len() }, &n_r, use_fast);
}

pub fn tryLoadSharedUp(gpa: std.mem.Allocator, device: mtl.Device, ck: *const sr.ShardReader, c: *const cfg.Config, prefix: []const u8, li: usize, sp: cfg.Part, use_fast: bool) !?Exl3Dense {
    var kbuf: [224]u8 = undefined;
    if (!hasTensor(ck, &kbuf, prefix, li, "feed_forward.shared_up_proj")) return null;
    const n_r = [_]SliceRange{.{ .lo = sp.lo, .len = sp.len() }};
    return try loadSliced(gpa, device, ck, prefix, li, "feed_forward.shared_up_proj", c.hidden_size, c.shared_intermediate_size, .{ .lo = 0, .len = c.hidden_size }, &n_r, use_fast);
}

pub fn tryLoadSharedDown(gpa: std.mem.Allocator, device: mtl.Device, ck: *const sr.ShardReader, c: *const cfg.Config, prefix: []const u8, li: usize, sp: cfg.Part, use_fast: bool) !?Exl3Dense {
    var kbuf: [224]u8 = undefined;
    if (!hasTensor(ck, &kbuf, prefix, li, "feed_forward.shared_down_proj")) return null;
    const n_r = [_]SliceRange{.{ .lo = 0, .len = c.hidden_size }};
    return try loadSliced(gpa, device, ck, prefix, li, "feed_forward.shared_down_proj", c.shared_intermediate_size, c.hidden_size, .{ .lo = sp.lo, .len = sp.len() }, &n_r, use_fast);
}

fn denseArgs(m: exl3.Matrix, rows: u32, in_k: u32, out_n: u32, out_f32: bool) exl3.Args {
    return .{
        .k = in_k,
        .n = out_n,
        .rows = rows,
        .halves = m.width.halves,
        .codebook = @intCast(@backingInt(m.codebook)),
        .su_signs = @intFromBool(m.suh_format == .packed_signs),
        .sv_signs = @intFromBool(m.svh_format == .packed_signs),
        .has_bias = @intFromBool(m.bias != null),
        .output_f32 = @intFromBool(out_f32),
        .input_ids = 0,
        .output_ids = 0,
        .routed = 0,
        .expert_id = 0,
        .repeat = 1,
        .indexed = 0,
        .experts = 0,
        .x_stride = in_k,
        .y_stride = out_n,
        .tile_k_stride = 0,
        .tile_n_stride = 0,
    };
}

pub fn encodeRotateIn(pipes: *const exl3.Pipelines, enc: mtl.ComputeEncoder, m: Exl3Dense, x: mtl.Buffer, x_off: usize, scratch: mtl.Buffer, rows: u32, in_k: u32) void {
    const a = denseArgs(m.matrix, rows, in_k, @intCast(m.matrix.n), false);
    enc.setPipeline(pipes.rotate_in);
    enc.setBuffer(x, x_off, 0);
    enc.setBuffer(m.matrix.suh.buffer, m.matrix.suh.offset, 1);
    enc.setBuffer(scratch, 0, 2);
    enc.setValue(a, 3);
    enc.setBuffer(scratch, 0, 4);
    enc.setBuffer(scratch, 0, 5);
    enc.setBuffer(scratch, 0, 6);
    enc.dispatchGroups(.{ .width = in_k / 128, .height = rows }, .{ .width = 32 });
}

pub fn encodeMatmulFast(dense_fast: *const DenseFastTable, enc: mtl.ComputeEncoder, m: Exl3Dense, scratch: mtl.Buffer, sums_off: usize, rows: u32, in_k: u32, out_n: u32) bool {
    const sel = dense_fast.selectForN(m.fast_kind, rows, out_n) orelse return false;
    enc.setPipeline(sel.pipe);
    enc.setBuffer(scratch, 0, 0);
    enc.setBuffer(m.matrix.trellis.buffer, m.matrix.trellis.offset, 1);
    enc.setBuffer(scratch, sums_off, 2);
    enc.setValue(DenseMatArgs{ .k = in_k, .n = out_n, .rows = rows }, 3);
    if (sel.prefill) {
        enc.dispatchGroups(.{ .width = (rows + 31) / 32, .height = out_n / 32 }, .{ .width = sel.tg });
    } else {
        enc.dispatchGroups(.{ .width = out_n / 32, .height = 1 }, .{ .width = sel.tg });
    }
    return true;
}

pub fn encodeRotateOut(pipes: *const exl3.Pipelines, enc: mtl.ComputeEncoder, m: Exl3Dense, scratch: mtl.Buffer, sums_off: usize, y: mtl.Buffer, y_off: usize, rows: u32, in_k: u32, out_n: u32, out_f32: bool) void {
    const a = denseArgs(m.matrix, rows, in_k, out_n, out_f32);
    const bias = m.matrix.bias orelse m.matrix.svh;
    enc.setPipeline(pipes.rotate_out);
    enc.setBuffer(scratch, sums_off, 0);
    enc.setBuffer(m.matrix.svh.buffer, m.matrix.svh.offset, 1);
    enc.setBuffer(bias.buffer, bias.offset, 2);
    enc.setBuffer(y, y_off, 3);
    enc.setValue(a, 4);
    enc.setBuffer(scratch, 0, 5);
    enc.setBuffer(scratch, 0, 6);
    enc.setBuffer(scratch, 0, 7);
    enc.dispatchGroups(.{ .width = out_n / 128, .height = rows }, .{ .width = 32 });
}

pub fn encodeFusedUpRelu2DnRot(pipe: mtl.Pipeline, enc: mtl.ComputeEncoder, up: Exl3Dense, dn: Exl3Dense, scratch: mtl.Buffer, up_sums_off: usize, rows: u32, inter: u32, allow_rescale: bool) void {
    enc.setPipeline(pipe);
    enc.setBuffer(scratch, up_sums_off, 0);
    enc.setBuffer(up.matrix.svh.buffer, up.matrix.svh.offset, 1);
    enc.setBuffer(dn.matrix.suh.buffer, dn.matrix.suh.offset, 2);
    enc.setBuffer(scratch, 0, 3);
    enc.setValue(DenseFuseArgs{
        .rows = rows,
        .inter = inter,
        .sv_signs = @intFromBool(up.matrix.svh_format == .packed_signs),
        .su_signs = @as(u32, @intFromBool(dn.matrix.suh_format == .packed_signs)) | (@as(u32, @intFromBool(allow_rescale)) << 1),
    }, 4);
    enc.dispatchGroups(.{ .width = 1, .height = rows }, .{ .width = @min(@as(u32, 256), (inter / 128) * 32) });
}

pub fn encodeFast(
    pipes: *const exl3.Pipelines,
    dense_fast: *const DenseFastTable,
    coop: ?*const exl3_coop.Pipelines,
    enc: mtl.ComputeEncoder,
    m: Exl3Dense,
    x: mtl.Buffer,
    x_off: usize,
    y: mtl.Buffer,
    y_off: usize,
    scratch: mtl.Buffer,
    w_fp16: ?mtl.Buffer,
    rows: u32,
    in_k: u32,
    out_n: u32,
    out_f32: bool,
    skip_rot_in: bool,
    skip_rot_out: bool,
) ?usize {
    if (m.fast_kind == .none or dense_fast.select(m.fast_kind, rows) == null) return null;
    const s_off = sumsOffset(rows, in_k);
    if (!skip_rot_in) {
        encodeRotateIn(pipes, enc, m, x, x_off, scratch, rows, in_k);
        enc.barrier();
    }
    const used_coop = if (coop) |cp| cp.encodeDensePrefill(enc, m, scratch, s_off, w_fp16, rows, in_k, out_n) else false;
    if (!used_coop) _ = encodeMatmulFast(dense_fast, enc, m, scratch, s_off, rows, in_k, out_n);
    if (!skip_rot_out) {
        enc.barrier();
        encodeRotateOut(pipes, enc, m, scratch, s_off, y, y_off, rows, in_k, out_n, out_f32);
    }
    return s_off;
}

pub fn encode(
    pipes: *const exl3.Pipelines,
    dense_fast: *const DenseFastTable,
    coop: ?*const exl3_coop.Pipelines,
    enc: mtl.ComputeEncoder,
    m: Exl3Dense,
    x: mtl.Buffer,
    x_off: usize,
    y: mtl.Buffer,
    y_off: usize,
    scratch: mtl.Buffer,
    w_fp16: ?mtl.Buffer,
    rows: u32,
    in_k: u32,
    out_n: u32,
    out_f32: bool,
) void {
    if (encodeFast(pipes, dense_fast, coop, enc, m, x, x_off, y, y_off, scratch, w_fp16, rows, in_k, out_n, out_f32, false, false) != null) return;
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
