//! FITQ 2.0 dense linear Metal 3.2 and Metal 4 NAX pipelines, scratch sizing, and fail-closed dispatch.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("ling_sources");
const fitq = @import("safetensors").fitq;
const types = @import("native_kernels_types.zig");
const fitq2_store = @import("native_fitq2.zig");

const Ref = types.Ref;

pub const RotArgs = extern struct { rows: u32, K: u32, rot_in: u32, x_stride: u32 };
pub const DenseArgs = extern struct {
    rows: u32,
    K: u32,
    N: u32,
    x_stride: u32,
    y_stride: u32,
    code: u32,
    rot_in: u32,
    rot_out: u32,
    unit: f32,
    k_splits: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(RotArgs) == 16);
    std.debug.assert(@sizeOf(DenseArgs) == 48);
}

pub const Part = struct {
    w: Ref,
    s_row: Ref,
    sign_in: ?Ref = null,
    sign_out: ?Ref = null,
    code: u8,
    unit: f32,
    rot_in: u16,
    rot_out: u16,
    k: u32,
    n: u32,
};

pub const DenseLinear = struct {
    parts: [3]Part = undefined,
    n: u32 = 0,
};

/// Map any verified FITQ 2.0 dense record to its kernel code id (0..14 trellis, 15 plain8).
pub fn recordCode(r: *const fitq.Record) ?u8 {
    return switch (r.kind) {
        .plain8 => 15,
        .@"packed" => if (r.code2) |c| @backingInt(c) else null,
        else => null,
    };
}

/// True if the verified FITQ 2.0 container holds any non-expert quantized dense projection.
pub fn hasAnyDense(store: *const fitq2_store.Store) bool {
    for (store.container.records()) |rec| {
        if ((rec.kind == .@"packed" or rec.kind == .plain8) and
            std.mem.indexOf(u8, rec.name, ".experts.") == null)
        {
            return true;
        }
    }
    return false;
}

pub fn hasDenseLinear(store: *const fitq2_store.Store, module: []const u8) bool {
    var nb: [256]u8 = undefined;
    const key = std.fmt.bufPrint(&nb, "{s}.weight", .{module}) catch return false;
    const rec = store.container.record(key) orelse return false;
    return rec.kind == .@"packed" or rec.kind == .plain8;
}

/// Load one zero-copy mmap FITQ 2.0 dense linear projection from the verified container.
pub fn loadDenseLinear(store: *fitq2_store.Store, device: mtl.Device, module: []const u8, N: u32, K: u32) !Part {
    var nb: [256]u8 = undefined;
    const key = try std.fmt.bufPrint(&nb, "{s}.weight", .{module});
    const rec = store.container.record(key) orelse return error.MissingTensor;
    try fitq2_store.Store.checkMatrixShape(rec, N, K);
    const code = recordCode(rec) orelse return error.UnsupportedFitqCode;
    const unit = try fitq2_store.Store.unitOf(rec);
    const ri = std.math.cast(u16, rec.rot_in) orelse return error.BadFitqManifest;
    const ro = std.math.cast(u16, rec.rot_out) orelse return error.BadFitqManifest;
    if (!fitq2_store.validRotIn(ri, K) or !fitq2_store.validRotOut(ro)) return error.BadFitqManifest;

    const w_want = expectedPayloadBytes(code, N, K) orelse return error.UnsupportedFitqCode;
    const s_want: u64 = @as(u64, N) * 4;
    const os_want: u64 = (@as(u64, N) + 31) / 32 * 4;

    const w_loc = try store.locateSlice(fitq2_store.Store.payloadOf(rec), w_want);
    const s_loc = try store.locateSlice(rec.parts.s_row, s_want);
    const w_buf = try store.ensureMapped(device, w_loc.file_idx);
    const s_buf = try store.ensureMapped(device, s_loc.file_idx);

    const si_ref: ?Ref = if (ri > 1) blk: {
        const sn = rec.sign_in orelse return error.BadFitqManifest;
        break :blk try store.lookupSignBits(device, sn, K);
    } else blk: {
        if (rec.sign_in != null) return error.BadFitqManifest;
        break :blk null;
    };
    const so_ref: ?Ref = if (ro > 1) blk: {
        const os_loc = try store.locateSlice(rec.parts.out_signs, os_want);
        const os_buf = try store.ensureMapped(device, os_loc.file_idx);
        break :blk .{ .buf = os_buf, .off = @intCast(os_loc.file_offset) };
    } else null;

    return .{
        .w = .{ .buf = w_buf, .off = @intCast(w_loc.file_offset) },
        .s_row = .{ .buf = s_buf, .off = @intCast(s_loc.file_offset) },
        .sign_in = si_ref,
        .sign_out = so_ref,
        .code = code,
        .unit = unit,
        .rot_in = ri,
        .rot_out = ro,
        .k = K,
        .n = N,
    };
}

/// Exact payload byte size for all FITQ 2.0 codes (0..14 trellis, 15 plain8).
pub fn expectedPayloadBytes(code: u8, n: u32, k: u32) ?u64 {
    if (n == 0 or k == 0 or (n % 128) != 0 or (k % 128) != 0) return null;
    if (code == 15) return @as(u64, n) * k;
    const words_table = [15]u64{ 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48 };
    if (code >= words_table.len) return null;
    return (@as(u64, k) / 16) * (@as(u64, n) / 16) * words_table[code] * 4;
}

pub fn validPartDispatch(rows_n: u32, part: *const Part, x_stride: u32, y_stride: u32) bool {
    if (rows_n == 0 or part.k == 0 or part.n == 0) return false;
    if (part.code > 15 or (part.k % 128) != 0 or (part.n % 128) != 0) return false;
    if (x_stride < part.k or y_stride < part.n) return false;
    if (part.rot_in != 1 and part.rot_in != 128 and part.rot_in != 256 and part.rot_in != 512) return false;
    if (part.rot_out != 1 and part.rot_out != 128) return false;
    if ((part.k % part.rot_in) != 0) return false;
    if (part.rot_in > 1 and part.sign_in == null) return false;
    if (part.rot_out > 1 and part.sign_out == null) return false;
    return true;
}

pub fn splitK(rows_n: u32, k: u32) u32 {
    if (rows_n > 16) return 1;
    const k_tiles = k / 16;
    if (k_tiles >= 256) return 4;
    if (k_tiles >= 128) return 2;
    return 1;
}

fn align16(v: usize) usize {
    return std.mem.alignForward(usize, v, 16);
}

/// Scratch bytes for one FITQ 2.0 dense projection (`x_rot` FP16 + `partials` FP32).
pub fn scratchBytes(k: usize, n: usize, rows_pad: usize) usize {
    if (k == 0 or n == 0 or rows_pad == 0) return 0;
    const rot_b = align16(rows_pad * k * 2);
    const max_part_rows = @max(rows_pad, @as(usize, 16) * 4);
    const part_b = align16(max_part_rows * n * 4);
    return rot_b + part_b + 64;
}

pub const Pipes = struct {
    rot_in: mtl.Pipeline,
    fused_fq6_bf16: mtl.Pipeline,
    fused_plain8_bf16: mtl.Pipeline,
    splitk: mtl.Pipeline,
    splitk_fq6: mtl.Pipeline,
    reduce_bf16: mtl.Pipeline,
    nax_part_16: ?mtl.Pipeline = null,
    nax_part_16_fq6: ?mtl.Pipeline = null,
    nax_part_64: ?mtl.Pipeline = null,
    nax_part_64_fq6: ?mtl.Pipeline = null,

    pub fn load(device: mtl.Device, metal4_kernels: bool) !Pipes {
        const use_m4 = metal4_kernels and device.tensorUnits();
        const lib = try mtl.Library.fromSource(device, sources.dense_fitq2, mtl.CompileOptions.mlx());
        defer lib.deinit();

        const rot_in = try mtl.Pipeline.init(device, lib, "tf_ling_fitq2_dense_rot_in_bf16", false);
        errdefer rot_in.deinit();
        const fused_fq6_bf16 = try mtl.Pipeline.init(device, lib, "tf_ling_fitq2_dense_fused_fq6_bf16", false);
        errdefer fused_fq6_bf16.deinit();
        const fused_plain8_bf16 = try mtl.Pipeline.init(device, lib, "tf_ling_fitq2_dense_fused_plain8_bf16", false);
        errdefer fused_plain8_bf16.deinit();
        const splitk = try mtl.Pipeline.init(device, lib, "tf_ling_fitq2_dense_splitk", false);
        errdefer splitk.deinit();
        const splitk_fq6 = try mtl.Pipeline.init(device, lib, "tf_ling_fitq2_dense_splitk_fq6", false);
        errdefer splitk_fq6.deinit();
        const reduce_bf16 = try mtl.Pipeline.init(device, lib, "tf_ling_fitq2_dense_reduce_bf16", false);
        errdefer reduce_bf16.deinit();

        return .{
            .rot_in = rot_in,
            .fused_fq6_bf16 = fused_fq6_bf16,
            .fused_plain8_bf16 = fused_plain8_bf16,
            .splitk = splitk,
            .splitk_fq6 = splitk_fq6,
            .reduce_bf16 = reduce_bf16,
            .nax_part_16 = if (use_m4) mtl.Pipeline.initOptional(device, lib, "tf_ling_nax_fitq2_dense_part_16", false) catch null else null,
            .nax_part_16_fq6 = if (use_m4) mtl.Pipeline.initOptional(device, lib, "tf_ling_nax_fitq2_dense_part_16_fq6", false) catch null else null,
            .nax_part_64 = if (use_m4) mtl.Pipeline.initOptional(device, lib, "tf_ling_nax_fitq2_dense_part_64", false) catch null else null,
            .nax_part_64_fq6 = if (use_m4) mtl.Pipeline.initOptional(device, lib, "tf_ling_nax_fitq2_dense_part_64_fq6", false) catch null else null,
        };
    }

    pub fn deinit(p: *Pipes) void {
        if (p.nax_part_64_fq6) |*x| x.deinit();
        if (p.nax_part_64) |*x| x.deinit();
        if (p.nax_part_16_fq6) |*x| x.deinit();
        if (p.nax_part_16) |*x| x.deinit();
        inline for (.{
            "reduce_bf16",       "splitk_fq6",     "splitk",
            "fused_plain8_bf16", "fused_fq6_bf16", "rot_in",
        }) |f| @field(p, f).deinit();
    }

    /// Encode one FITQ 2.0 dense part into `y` (row-invariant across rows 1..16 on both Metal 3 and Metal 4 NAX).
    pub fn encodePart(
        p: *const Pipes,
        e: anytype,
        part: *const Part,
        x: Ref,
        y: Ref,
        scratch: Ref,
        rows_n: u32,
        x_stride: u32,
        y_stride: u32,
        f32_out: bool,
    ) void {
        if (!validPartDispatch(rows_n, part, x_stride, y_stride)) return;
        std.debug.assert(!f32_out);
        const si = part.sign_in orelse scratch;
        const so = part.sign_out orelse scratch;
        const has_nax16 = p.nax_part_16 != null and p.nax_part_16_fq6 != null;
        const has_nax64 = p.nax_part_64 != null and p.nax_part_64_fq6 != null;

        // Metal 3 fast path: single-launch zero-scratch fused fq6 or plain8 decode for all verify windows (rows 1..16).
        if (!has_nax16 and part.code == 14 and part.rot_in == 128 and part.rot_out == 128 and rows_n <= 16) {
            const args = DenseArgs{
                .rows = rows_n,
                .K = part.k,
                .N = part.n,
                .x_stride = x_stride,
                .y_stride = y_stride,
                .code = 14,
                .rot_in = 128,
                .rot_out = 128,
                .unit = part.unit,
                .k_splits = 1,
            };
            e.setPipeline(p.fused_fq6_bf16);
            bind(e, .{ part.w, part.s_row, si, so, x, y });
            e.setValue(args, 6);
            e.dispatchGroups(mtl.Size.of(part.n / 128, (rows_n + 5) / 6, 1), mtl.Size.of(256, 1, 1));
            return;
        }
        if (!has_nax16 and part.code == 15 and part.rot_in == 128 and part.rot_out == 1 and rows_n <= 16) {
            const args = DenseArgs{
                .rows = rows_n,
                .K = part.k,
                .N = part.n,
                .x_stride = x_stride,
                .y_stride = y_stride,
                .code = 15,
                .rot_in = 128,
                .rot_out = 1,
                .unit = 1.0,
                .k_splits = 1,
            };
            e.setPipeline(p.fused_plain8_bf16);
            bind(e, .{ part.w, part.s_row, si, x, y });
            e.setValue(args, 5);
            e.dispatchGroups(mtl.Size.of(part.n / 32, (rows_n + 5) / 6, 1), mtl.Size.of(256, 1, 1));
            return;
        }

        const rot_b = align16(@as(usize, rows_n) * part.k * 2);
        const use_nax16 = rows_n <= 16 and has_nax16;
        const use_nax64 = rows_n > 16 and has_nax64;
        const ks: u32 = if (use_nax64) 1 else splitK(rows_n, part.k);
        const part_b = align16(@as(usize, rows_n) * ks * part.n * 4);
        if (scratch.off + rot_b + part_b > scratch.buf.length()) @panic("ling: FITQ2 dense scratch too small");

        const x_rot = scratch;
        const partials = scratch.at(rot_b);

        e.setPipeline(p.rot_in);
        bind(e, .{ x, si, x_rot });
        e.setValue(RotArgs{ .rows = rows_n, .K = part.k, .rot_in = part.rot_in, .x_stride = x_stride }, 3);
        e.dispatchGroups(mtl.Size.of(part.k / part.rot_in, rows_n, 1), mtl.Size.of(128, 1, 1));
        e.barrier();

        const args = DenseArgs{
            .rows = rows_n,
            .K = part.k,
            .N = part.n,
            .x_stride = part.k,
            .y_stride = y_stride,
            .code = part.code,
            .rot_in = part.rot_in,
            .rot_out = part.rot_out,
            .unit = part.unit,
            .k_splits = ks,
        };
        if (use_nax16) {
            e.setPipeline(if (part.code == 14) p.nax_part_16_fq6.? else p.nax_part_16.?);
            bind(e, .{ part.w, x_rot, partials });
            e.setValue(args, 3);
            e.dispatchGroups(mtl.Size.of((part.n + 63) / 64, (rows_n + 15) / 16, ks), mtl.Size.of(128, 1, 1));
        } else if (use_nax64) {
            e.setPipeline(if (part.code == 14) p.nax_part_64_fq6.? else p.nax_part_64.?);
            bind(e, .{ part.w, x_rot, partials });
            e.setValue(args, 3);
            e.dispatchGroups(mtl.Size.of((part.n + 63) / 64, (rows_n + 63) / 64, 1), mtl.Size.of(128, 1, 1));
        } else {
            e.setPipeline(if (part.code == 14) p.splitk_fq6 else p.splitk);
            bind(e, .{ part.w, x_rot, partials });
            e.setValue(args, 3);
            e.dispatchGroups(mtl.Size.of(part.n / 32, ks, (rows_n + 5) / 6), mtl.Size.of(256, 1, 1));
        }
        e.barrier();

        e.setPipeline(p.reduce_bf16);
        bind(e, .{ partials, part.s_row, so, y });
        e.setValue(args, 4);
        e.dispatchGroups(mtl.Size.of(part.n / 128, rows_n, 1), mtl.Size.of(128, 1, 1));
        e.barrier();
    }
};

fn bind(e: anytype, refs: anytype) void {
    inline for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
}

test "FITQ2 dense host validation, payload sizing, and zero-dispatch refusal" {
    const t = std.testing;
    // fq6 (code 14): 48 u32 words = 192 bytes per 16x16 tile.
    try t.expectEqual(@as(?u64, 256 * 512 * 192), expectedPayloadBytes(14, 8192, 4096));
    // fq5 (code 12): 40 u32 words = 160 bytes per 16x16 tile.
    try t.expectEqual(@as(?u64, 256 * 512 * 160), expectedPayloadBytes(12, 8192, 4096));
    try t.expectEqual(@as(?u64, 8192 * 4096), expectedPayloadBytes(15, 8192, 4096));
    try t.expectEqual(@as(?u64, null), expectedPayloadBytes(16, 8192, 4096));
    try t.expectEqual(@as(?u64, null), expectedPayloadBytes(14, 576, 4096));

    const dummy_buf: mtl.Buffer = undefined;
    const dummy_ref = Ref{ .buf = dummy_buf, .off = 0 };
    const good = Part{
        .w = dummy_ref,
        .s_row = dummy_ref,
        .sign_in = dummy_ref,
        .sign_out = dummy_ref,
        .code = 14,
        .unit = 0.03,
        .rot_in = 128,
        .rot_out = 128,
        .k = 4096,
        .n = 8192,
    };
    try t.expect(validPartDispatch(1, &good, 4096, 24576));
    try t.expect(!validPartDispatch(0, &good, 4096, 8192));
    try t.expect(!validPartDispatch(1, &good, 2048, 8192));
    try t.expect(!validPartDispatch(1, &good, 4096, 4096));

    var no_sign = good;
    no_sign.sign_in = null;
    try t.expect(!validPartDispatch(1, &no_sign, 4096, 8192));

    var bad_code = good;
    bad_code.code = 16;
    try t.expect(!validPartDispatch(1, &bad_code, 4096, 8192));

    const MockEnc = struct {
        dispatches: usize = 0,
        pub fn setPipeline(_: *@This(), _: mtl.Pipeline) void {}
        pub fn setBuffer(_: *@This(), _: mtl.Buffer, _: usize, _: usize) void {}
        pub fn setValue(_: *@This(), _: anytype, _: usize) void {}
        pub fn barrier(_: *@This()) void {}
        pub fn dispatchGroups(self: *@This(), _: mtl.Size, _: mtl.Size) void {
            self.dispatches += 1;
        }
    };
    const dummy_pipes: Pipes = undefined;
    var enc = MockEnc{};
    dummy_pipes.encodePart(&enc, &bad_code, dummy_ref, dummy_ref, dummy_ref, 1, 4096, 8192, false);
    dummy_pipes.encodePart(&enc, &no_sign, dummy_ref, dummy_ref, dummy_ref, 1, 4096, 8192, false);
    try t.expectEqual(@as(usize, 0), enc.dispatches);
}
