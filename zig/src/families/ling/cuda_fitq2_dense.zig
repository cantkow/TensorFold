//! Ling-3.3 FITQ 2.0 dense linear loader, TP slicing, sizing, and fail-closed CUDA dispatch (codes 0..15).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const graph = @import("graph.zig");
const proj = @import("weights_proj.zig");
const cuts = @import("weights_cut.zig");
const cuda_fitq2 = @import("cuda_fitq2.zig");

const fitq2 = core.fitq.v2;
const codes = fitq2.codes;
const Index = core.fitq.Index;
const Span = cuts.Span;
const Cut = cuts.Cut;

const tile_words = [15]usize{ 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48 };

pub const Weight = struct {
    w: u64 = 0,
    s_row: u64 = 0,
    sign_in: u64 = 0,
    out_signs: u64 = 0,
    unit: f32 = 1.0,
    code: u8 = 14,
    rot_in: u32 = 128,
    rot_out: u32 = 128,
    n: usize = 0,
    k: usize = 0,
};

pub const Scratch = struct {
    xrot: u64 = 0,
    part: u64 = 0,
    max_rows: usize = 0,
    max_k: usize = 0,
    max_n: usize = 0,
};

fn align16(n: usize) usize {
    return std.mem.alignForward(usize, n, 16);
}

fn cdiv(a: usize, b: usize) u32 {
    return @intCast((a + b - 1) / b);
}

fn payloadBytes(code: u8, n: usize, k: usize) !usize {
    if (code == 15) return n * k;
    if (code >= tile_words.len) return error.BadFitqShape;
    return (k / 16) * (n / 16) * tile_words[code] * 4;
}

fn checkSpan(s: Span, limit: usize, rot: u32) !void {
    if (s.hi > limit or s.lo % 128 != 0 or s.hi % 128 != 0 or s.hi <= s.lo) return error.TpCut;
    if (rot > 1 and ((s.lo % rot) != 0 or (s.len() % rot) != 0)) return error.TpCut;
}

pub fn hasLinear(idx: Index, module: []const u8) bool {
    var nb: [256]u8 = undefined;
    const key = std.fmt.bufPrint(&nb, "{s}.weight", .{module}) catch return false;
    const rec = idx.find(key) orelse return false;
    return rec.kind == .@"packed" or rec.kind == .plain8;
}

pub fn linearBytes(idx: Index, module: []const u8, n: usize, k: usize) !?struct { blob: usize, sign_in: usize } {
    var nb: [256]u8 = undefined;
    const key = try std.fmt.bufPrint(&nb, "{s}.weight", .{module});
    const rec = idx.find(key) orelse return null;
    if (rec.kind != .@"packed" and rec.kind != .plain8) return null;
    const vr = try cuda_fitq2.validateRec(rec, n, k);
    var blob: usize = align16(vr.w_bytes.len) + align16(vr.s_bytes.len);
    if (vr.os_bytes.len > 0) blob += align16(vr.os_bytes.len);
    const si: usize = if (vr.rot_in > 1) ((k + 31) / 32) * 4 else 0;
    return .{ .blob = @max(blob, 16), .sign_in = si };
}

pub fn cutLinearBytes(idx: Index, module: []const u8, n: usize, k: usize, out: []const Span, in: ?Span) !?usize {
    var nb: [256]u8 = undefined;
    const key = try std.fmt.bufPrint(&nb, "{s}.weight", .{module});
    const rec = idx.find(key) orelse return null;
    if (rec.kind != .@"packed" and rec.kind != .plain8) return null;
    const vr = try cuda_fitq2.validateRec(rec, n, k);
    var nn = n;
    var kk = k;
    var embed_si = false;
    if (in) |s| {
        if (out.len != 0) return error.TpCut;
        try checkSpan(s, k, vr.rot_in);
        kk = s.len();
        embed_si = vr.rot_in > 1;
    } else {
        if (out.len == 0) return error.TpCut;
        nn = 0;
        for (out) |s| {
            try checkSpan(s, n, vr.rot_out);
            nn += s.len();
        }
    }
    var blob: usize = align16(try payloadBytes(vr.code, nn, kk)) + align16(nn * 4);
    if (vr.os_bytes.len > 0) blob += align16(((nn + 31) / 32) * 4);
    if (embed_si) blob += align16(((kk + 31) / 32) * 4);
    return @max(blob, 16);
}

fn sliceWeightHost(
    gpa: std.mem.Allocator,
    w_bytes: []const u8,
    code: u8,
    n: usize,
    k: usize,
    out_spans: []const Span,
    in_span: ?Span,
) ![]u8 {
    if (in_span) |s| {
        const kk = s.len();
        if (code == 15) {
            const dst = try gpa.alloc(u8, n * kk);
            for (0..n) |row| @memcpy(dst[row * kk ..][0..kk], w_bytes[row * k + s.lo ..][0..kk]);
            return dst;
        }
        const tile_b = tile_words[code] * 4;
        const nt = n / 16;
        const src = w_bytes[(s.lo / 16) * nt * tile_b .. (s.hi / 16) * nt * tile_b];
        return gpa.dupe(u8, src);
    }
    var nn: usize = 0;
    for (out_spans) |s| nn += s.len();
    if (code == 15) {
        const dst = try gpa.alloc(u8, nn * k);
        var at: usize = 0;
        for (out_spans) |s| {
            const len = s.len() * k;
            @memcpy(dst[at..][0..len], w_bytes[s.lo * k .. s.hi * k]);
            at += len;
        }
        return dst;
    }
    const tile_b = tile_words[code] * 4;
    const nt = n / 16;
    const dst = try gpa.alloc(u8, (k / 16) * (nn / 16) * tile_b);
    var at: usize = 0;
    for (0..k / 16) |tk| {
        const row_off = tk * nt * tile_b;
        for (out_spans) |s| {
            const len = (s.len() / 16) * tile_b;
            @memcpy(dst[at..][0..len], w_bytes[row_off + (s.lo / 16) * tile_b ..][0..len]);
            at += len;
        }
    }
    return dst;
}

/// Load one FITQ 2.0 dense projection [n, k] into contiguous 16-byte-aligned GPU storage.
pub fn loadLinear(r: *proj.Reader, module: []const u8, n: usize, k: usize) !Weight {
    const idx = r.ck.fitq orelse return error.MissingFitq;
    if (n % 128 != 0 or k % 128 != 0) return error.BadFitqShape;
    var nb: [256]u8 = undefined;
    const key = try std.fmt.bufPrint(&nb, "{s}.weight", .{module});
    const rec = idx.find(key) orelse return error.MissingTensor;
    const vr = try cuda_fitq2.validateRec(rec, n, k);

    var si: usize = 0;
    while (si < vr.s_bytes.len) : (si += 4) {
        const bits = std.mem.readInt(u32, vr.s_bytes[si..][0..4], .little);
        if (!codes.isNormalPositiveF32(bits)) return error.BadFitqShape;
    }

    var lb: [256]u8 = undefined;
    const sign_ptr: u64 = if (vr.sign_in_name) |sn| blk: {
        if (r.store.find(sn)) |found| break :blk found.ptr;
        break :blk try r.store.keep(try cuda_fitq2.signBitsLen(idx, sn, k), sn);
    } else 0;

    var blob_bytes: usize = align16(vr.w_bytes.len) + align16(vr.s_bytes.len);
    if (vr.os_bytes.len > 0) blob_bytes += align16(vr.os_bytes.len);
    const base_ptr = try r.store.alloc(@max(blob_bytes, 16), try std.fmt.bufPrint(&lb, "{s}.fq2", .{module}));
    const blob_buf = &r.store.buffers.items[r.store.buffers.items.len - 1];

    var at: usize = 0;
    try blob_buf.upload(at, vr.w_bytes);
    const w_ptr = base_ptr + at;
    at = align16(at + vr.w_bytes.len);

    try blob_buf.upload(at, vr.s_bytes);
    const s_ptr = base_ptr + at;
    at = align16(at + vr.s_bytes.len);

    var os_ptr: u64 = 0;
    if (vr.os_bytes.len > 0) {
        try blob_buf.upload(at, vr.os_bytes);
        os_ptr = base_ptr + at;
    }

    return .{
        .w = w_ptr,
        .s_row = s_ptr,
        .sign_in = sign_ptr,
        .out_signs = os_ptr,
        .unit = vr.unit,
        .code = vr.code,
        .rot_in = vr.rot_in,
        .rot_out = vr.rot_out,
        .n = n,
        .k = k,
    };
}

/// Load a 128-aligned TP cut of one FITQ 2.0 dense projection [n, k] (block-diagonal FWHT commutes with cut).
pub fn loadLinearCut(r: *proj.Reader, module: []const u8, n: usize, k: usize, cut: Cut) !Weight {
    if (cut.out.len == 0 and cut.in == null) return loadLinear(r, module, n, k);
    const idx = r.ck.fitq orelse return error.MissingFitq;
    if (n % 128 != 0 or k % 128 != 0) return error.BadFitqShape;
    var nb: [256]u8 = undefined;
    const key = try std.fmt.bufPrint(&nb, "{s}.weight", .{module});
    const rec = idx.find(key) orelse return error.MissingTensor;
    const vr = try cuda_fitq2.validateRec(rec, n, k);

    var si: usize = 0;
    while (si < vr.s_bytes.len) : (si += 4) {
        const bits = std.mem.readInt(u32, vr.s_bytes[si..][0..4], .little);
        if (!codes.isNormalPositiveF32(bits)) return error.BadFitqShape;
    }

    var nn = n;
    var kk = k;
    var s_host: std.ArrayList(u8) = .empty;
    defer s_host.deinit(r.gpa);
    var os_host: std.ArrayList(u8) = .empty;
    defer os_host.deinit(r.gpa);
    var si_embed: []const u8 = &.{};

    if (cut.in) |s| {
        if (cut.out.len != 0) return error.TpCut;
        try checkSpan(s, k, vr.rot_in);
        kk = s.len();
        if (vr.sign_in_name) |sn| {
            const full_si = try cuda_fitq2.signBitsLen(idx, sn, k);
            si_embed = full_si[(s.lo / 32) * 4 .. (s.hi / 32) * 4];
        }
    } else {
        if (cut.out.len == 0) return error.TpCut;
        nn = 0;
        for (cut.out) |s| {
            try checkSpan(s, n, vr.rot_out);
            nn += s.len();
            try s_host.appendSlice(r.gpa, vr.s_bytes[s.lo * 4 .. s.hi * 4]);
            if (vr.os_bytes.len > 0) {
                try os_host.appendSlice(r.gpa, vr.os_bytes[(s.lo / 32) * 4 .. (s.hi / 32) * 4]);
            }
        }
    }

    const w_cut = try sliceWeightHost(r.gpa, vr.w_bytes, vr.code, n, k, cut.out, cut.in);
    defer r.gpa.free(w_cut);
    const s_slice: []const u8 = if (cut.in != null) vr.s_bytes else s_host.items;
    const os_slice: []const u8 = if (cut.in != null) vr.os_bytes else os_host.items;

    var sign_ptr: u64 = 0;
    if (cut.in == null) {
        if (vr.sign_in_name) |sn| {
            sign_ptr = if (r.store.find(sn)) |found| found.ptr else try r.store.keep(try cuda_fitq2.signBitsLen(idx, sn, k), sn);
        }
    }

    var blob_bytes: usize = align16(w_cut.len) + align16(s_slice.len);
    if (os_slice.len > 0) blob_bytes += align16(os_slice.len);
    if (si_embed.len > 0) blob_bytes += align16(si_embed.len);

    var lb: [256]u8 = undefined;
    const base_ptr = try r.store.alloc(@max(blob_bytes, 16), try std.fmt.bufPrint(&lb, "{s}.fq2", .{module}));
    const blob_buf = &r.store.buffers.items[r.store.buffers.items.len - 1];

    var at: usize = 0;
    try blob_buf.upload(at, w_cut);
    const w_ptr = base_ptr + at;
    at = align16(at + w_cut.len);

    try blob_buf.upload(at, s_slice);
    const s_ptr = base_ptr + at;
    at = align16(at + s_slice.len);

    var os_ptr: u64 = 0;
    if (os_slice.len > 0) {
        try blob_buf.upload(at, os_slice);
        os_ptr = base_ptr + at;
        at = align16(at + os_slice.len);
    }
    if (si_embed.len > 0) {
        try blob_buf.upload(at, si_embed);
        sign_ptr = base_ptr + at;
    }

    return .{
        .w = w_ptr,
        .s_row = s_ptr,
        .sign_in = sign_ptr,
        .out_signs = os_ptr,
        .unit = vr.unit,
        .code = vr.code,
        .rot_in = vr.rot_in,
        .rot_out = vr.rot_out,
        .n = nn,
        .k = kk,
    };
}

pub fn validateCall(w: Weight, sc: Scratch, x: u64, ldx: usize, rows: usize, out: u64) !void {
    if (rows == 0 or w.n == 0 or w.k == 0 or w.n % 128 != 0 or w.k % 128 != 0) return error.BadFitqShape;
    if (w.code > 15 or ldx < w.k) return error.BadFitqShape;
    if (w.rot_in == 0 or w.rot_in > cuda_fitq2.max_rot or (w.k % w.rot_in) != 0) return error.BadFitqShape;
    if (w.rot_out == 0 or w.rot_out > cuda_fitq2.max_rot or (w.n % w.rot_out) != 0) return error.BadFitqShape;
    if ((w.rot_in > 1 and w.sign_in == 0) or (w.rot_out > 1 and w.out_signs == 0)) return error.BadFitqShape;
    if (w.w == 0 or w.s_row == 0 or x == 0 or out == 0) return error.BadFitqShape;
    if (rows > sc.max_rows or w.k > sc.max_k or w.n > sc.max_n or sc.xrot == 0 or sc.part == 0) return error.BadFitqShape;
}

/// Execute one dense FITQ 2.0 projection on CUDA stream `o.s`.
pub fn forward(o: graph.Ops, w: Weight, sc: Scratch, x: u64, ldx: usize, rows: usize, out: u64) !void {
    try validateCall(w, sc, x, ldx, rows, out);
    // 1. Input rotation: BF16 x -> FP32 xrot.
    {
        var a: cuda.Args = .{};
        inline for (.{ x, w.sign_in, sc.xrot }) |v| a.add(v);
        inline for (.{ rows, w.k, ldx, @as(usize, w.rot_in) }) |v| a.add(@as(c_int, @intCast(v)));
        const gx = if (w.rot_in > 1) cdiv(w.k, w.rot_in) else cdiv(w.k, 128);
        try cuda.launch.launch(o.m.fq2_dense_rot_in, .{ .grid = .{ .x = gx, .y = @intCast(rows) }, .block = .{ .x = 128 } }, o.s, &a);
    }
    // 2. Stage 1 matmul -> FP32 part[rows][N] (MMA Tensor Core on prompt chunks for exact-BF16 codes).
    {
        var a: cuda.Args = .{};
        inline for (.{ w.w, sc.xrot, sc.part }) |v| a.add(v);
        inline for (.{ rows, w.n, w.k, @as(usize, w.code) }) |v| a.add(@as(c_int, @intCast(v)));
        const exact_bf16 = w.code == 10 or w.code == 14 or w.code == 15;
        if (o.prompt and exact_bf16 and w.n % 64 == 0 and w.k % 32 == 0) {
            try cuda.launch.launch(o.m.fq2_dense_mma, .{ .grid = .{ .x = @intCast(w.n / 64), .y = cdiv(rows, 32) }, .block = .{ .x = 128 } }, o.s, &a);
        } else {
            const f = switch (w.code) {
                10 => o.m.fq2_dense_fq4,
                14 => o.m.fq2_dense_fq6,
                else => o.m.fq2_dense_any,
            };
            try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(w.n / 32), .y = cdiv(rows, 6) }, .block = .{ .x = 256 } }, o.s, &a);
        }
    }
    // 3. Epilogue: scale + rot_out FWHT + out_signs -> BF16 out[rows][N].
    {
        const blk_n: usize = @max(@as(u32, 128), w.rot_out);
        var a: cuda.Args = .{};
        inline for (.{ sc.part, w.s_row, w.out_signs, out }) |v| a.add(v);
        inline for (.{ rows, w.n, @as(usize, w.code) }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(w.unit);
        inline for (.{ @as(usize, w.rot_out), blk_n }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(o.m.fq2_dense_epi, .{ .grid = .{ .x = @intCast(w.n / blk_n), .y = @intCast(rows) }, .block = .{ .x = 128 } }, o.s, &a);
    }
}

test "FITQ2 dense CUDA fail-closed validation refuses malformed calls with zero GPU launches" {
    const fake = @import("fake_driver.zig");
    fake.reset(null, 0);
    const d = fake.driver();
    var m: graph.Modules = undefined;
    const o: graph.Ops = .{ .m = &m, .s = .{ .d = &d, .handle = null }, .prompt = false, .part = 0 };
    const good: Weight = .{ .w = 0x1000, .s_row = 0x2000, .sign_in = 0x3000, .out_signs = 0x4000, .unit = 0.03, .code = 10, .rot_in = 128, .rot_out = 128, .n = 8192, .k = 4096 };
    const sc: Scratch = .{ .xrot = 0x5000, .part = 0x6000, .max_rows = 16, .max_k = 10240, .max_n = 12288 };
    try std.testing.expectError(error.BadFitqShape, forward(o, good, sc, 0x7000, 4096, 0, 0x8000));
    try std.testing.expectError(error.BadFitqShape, forward(o, good, sc, 0x7000, 2048, 1, 0x8000));
    try std.testing.expectError(error.BadFitqShape, forward(o, good, sc, 0x7000, 4096, 17, 0x8000));
    var bad = good;
    bad.sign_in = 0;
    try std.testing.expectError(error.BadFitqShape, forward(o, bad, sc, 0x7000, 4096, 1, 0x8000));
    bad = good;
    bad.code = 16;
    try std.testing.expectError(error.BadFitqShape, forward(o, bad, sc, 0x7000, 4096, 1, 0x8000));
    try std.testing.expectEqual(@as(u64, 0), fake.count());
}

test "FITQ2 dense TP payload slicing exactness for fq4 trellis and plain8" {
    const a = std.testing.allocator;
    // fq4 (code 10): n=256 (16 tiles), k=256 (16 tiles), 128 bytes/tile.
    const tile_b = tile_words[10] * 4;
    const fq4 = try a.alloc(u8, 16 * 16 * tile_b);
    defer a.free(fq4);
    for (0..16) |tk| for (0..16) |tn| {
        const off = (tk * 16 + tn) * tile_b;
        @memset(fq4[off..][0..tile_b], @truncate(tk * 16 + tn));
    };
    const out_lo = try sliceWeightHost(a, fq4, 10, 256, 256, &.{.{ .lo = 128, .hi = 256 }}, null);
    defer a.free(out_lo);
    try std.testing.expectEqual(@as(usize, 16 * 8 * tile_b), out_lo.len);
    for (0..16) |tk| for (0..8) |tn| {
        const off = (tk * 8 + tn) * tile_b;
        try std.testing.expectEqual(@as(u8, @truncate(tk * 16 + (8 + tn))), out_lo[off]);
    };
    const in_hi = try sliceWeightHost(a, fq4, 10, 256, 256, &.{}, .{ .lo = 128, .hi = 256 });
    defer a.free(in_hi);
    try std.testing.expectEqual(@as(usize, 8 * 16 * tile_b), in_hi.len);
    for (0..8) |tk| for (0..16) |tn| {
        const off = (tk * 16 + tn) * tile_b;
        try std.testing.expectEqual(@as(u8, @truncate((8 + tk) * 16 + tn)), in_hi[off]);
    };

    // plain8 (code 15): row-major [256][256].
    const p8 = try a.alloc(u8, 256 * 256);
    defer a.free(p8);
    for (0..256) |r| for (0..256) |c| {
        p8[r * 256 + c] = @truncate(r ^ (c >> 1));
    };
    const p8_in = try sliceWeightHost(a, p8, 15, 256, 256, &.{}, .{ .lo = 128, .hi = 256 });
    defer a.free(p8_in);
    try std.testing.expectEqual(@as(usize, 256 * 128), p8_in.len);
    try std.testing.expectEqual(p8[7 * 256 + 131], p8_in[7 * 128 + 3]);

    try std.testing.expectError(error.TpCut, checkSpan(.{ .lo = 64, .hi = 192 }, 256, 128));
    try std.testing.expectError(error.TpCut, checkSpan(.{ .lo = 128, .hi = 256 }, 256, 256));
}
