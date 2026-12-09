//! Contract suite for vectorized MLX4 group-64 Metal decode/prefill and Metal 4 NAX16 kernels + red controls.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const ct = @import("contract");
const rig = @import("rig.zig");
const wo = tf.weight_only;
const mwo = @import("metal_weight_only.zig");

const g = ct.gates;
const spec = ct.spec;
const rows_mod = ct.rows;

const Variant = enum { r1, fast, wide, nax16 };
const Control = enum { production, bad_r1_nibble, bad_nax16_bias };

fn depthK(s: spec.Shape) usize {
    return s.k;
}

const r1_shapes = [_]spec.Shape{ .{ .rows = 1, .n = 128, .k = 256 }, .{ .rows = 1, .n = 64, .k = 512 } };
const fast_shapes = [_]spec.Shape{ .{ .rows = 4, .n = 128, .k = 256 }, .{ .rows = 3, .n = 68, .k = 256 } };
const wide_shapes = [_]spec.Shape{ .{ .rows = 1, .n = 64, .k = 256 }, .{ .rows = 3, .n = 48, .k = 256 } };
const nax_shapes = [_]spec.Shape{ .{ .rows = 32, .n = 128, .k = 256 }, .{ .rows = 20, .n = 136, .k = 512 } };

const Mlx4Case = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    pipe: mtl.Pipeline,
    variant: Variant,
    control: Control,
    shape: spec.Shape = r1_shapes[0],
    x_bf: std.ArrayList(u16) = .empty,
    w_q4: std.ArrayList(u8) = .empty,
    s_bf: std.ArrayList(u16) = .empty,
    b_bf: std.ArrayList(u16) = .empty,
    x_r: rig.Ref = undefined,
    w_r: rig.Ref = undefined,
    s_r: rig.Ref = undefined,
    b_r: rig.Ref = undefined,
    o_r: rig.Ref = undefined,

    fn deinit(c: *Mlx4Case) void {
        c.b_bf.deinit(c.a);
        c.s_bf.deinit(c.a);
        c.w_q4.deinit(c.a);
        c.x_bf.deinit(c.a);
        c.rig.deinit();
        c.pipe.deinit();
    }

    pub fn prepare(c: *Mlx4Case, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        c.rig.reset();
        c.shape = s;
        const rows = s.rows;
        const n = s.n;
        const k = s.k;
        const ng = k / 64;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();

        c.w_q4.clearRetainingCapacity();
        try c.w_q4.resize(c.a, n * (k / 2));
        c.s_bf.clearRetainingCapacity();
        try c.s_bf.resize(c.a, n * ng);
        c.b_bf.clearRetainingCapacity();
        try c.b_bf.resize(c.a, n * ng);
        if (fill == .stress) {
            @memset(c.w_q4.items, 0x11);
            for (c.s_bf.items) |*sv| sv.* = spec.toBf16(1.0);
            for (c.b_bf.items) |*bv| bv.* = spec.toBf16(0.0);
        } else if (fill == .nonfinite) {
            @memset(c.w_q4.items, 0x35);
            for (c.s_bf.items) |*sv| sv.* = spec.toBf16(0.125);
            for (c.b_bf.items) |*bv| bv.* = spec.toBf16(0.0625);
        } else {
            for (c.w_q4.items, 0..) |*byte, bi| byte.* = @truncate((bi * 37 + 13) & 255);
            for (c.s_bf.items, 0..) |*sv, gi| sv.* = spec.toBf16((@as(f32, @floatFromInt(gi % 7)) + 1.0) * 0.03125);
            for (c.b_bf.items, 0..) |*bv, gi| bv.* = spec.toBf16((@as(f32, @floatFromInt(gi % 9)) - 4.0) * 0.0625);
        }

        c.x_bf.clearRetainingCapacity();
        try c.x_bf.resize(c.a, rows * k);
        if (fill == .stress) {
            @memset(c.x_bf.items, spec.toBf16(0.0));
            for (0..rows) |r| {
                c.x_bf.items[r * k + 0] = spec.toBf16(65536.0);
                c.x_bf.items[r * k + 32] = spec.toBf16(0.5);
                c.x_bf.items[r * k + 64] = spec.toBf16(-65536.0);
            }
        } else {
            for (c.x_bf.items) |*xv| xv.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
            if (fill == .nonfinite) {
                c.x_bf.items[0] = 0x7fc0; // NaN
                if (rows >= 2) c.x_bf.items[1 * k + 0] = 0x7f80; // +Inf
                if (rows >= 3) c.x_bf.items[2 * k + 0] = 0xff80; // -Inf
            }
        }

        c.x_r = try c.rig.input(std.mem.sliceAsBytes(c.x_bf.items));
        c.w_r = try c.rig.input(c.w_q4.items);
        c.s_r = try c.rig.input(std.mem.sliceAsBytes(c.s_bf.items));
        c.b_r = try c.rig.input(std.mem.sliceAsBytes(c.b_bf.items));
        c.o_r = try c.rig.output(rows * n * 2);
        return true;
    }

    pub fn run(c: *Mlx4Case) !void {
        const pass = c.rig.begin();
        const e = pass.e;
        const p: wo.Params = .{
            .rows = @intCast(c.shape.rows),
            .n = @intCast(c.shape.n),
            .k = @intCast(c.shape.k),
            .format = .mlx4,
            .group = 64,
            .scale_kind = .bf16,
        };
        const layout = [4]u32{ @intCast(c.shape.n), 0, 0, 1 };
        e.setPipeline(c.pipe);
        e.setBuffer(c.x_r.buf, c.x_r.off, 0);
        e.setBuffer(c.w_r.buf, c.w_r.off, 1);
        e.setBuffer(c.s_r.buf, c.s_r.off, 2);
        e.setBuffer(c.b_r.buf, c.b_r.off, 3);
        e.setBuffer(c.o_r.buf, c.o_r.off, 4);
        e.setBytes(std.mem.asBytes(&p), 5);
        e.setBytes(std.mem.asBytes(&layout), 6);
        const n = c.shape.n;
        const rows = c.shape.rows;
        switch (c.variant) {
            .r1 => {
                var p1 = p;
                p1.rows = 1;
                e.setBytes(std.mem.asBytes(&p1), 5);
                for (0..rows) |r| {
                    e.setBuffer(c.x_r.buf, c.x_r.off + r * c.shape.k * 2, 0);
                    e.setBuffer(c.o_r.buf, c.o_r.off + r * n * 2, 4);
                    e.dispatchGroups(.{ .width = (n + 15) / 16, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                }
            },
            .fast => e.dispatchGroups(.{ .width = (n + 3) / 4, .height = (rows + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 }),
            .wide => e.dispatchGroups(.{ .width = n, .height = (rows + 3) / 4, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 }),
            .nax16 => e.dispatchGroups(.{ .width = (n + 63) / 64, .height = (rows + 15) / 16, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 }),
        }
        try c.rig.finish(pass);
    }

    pub fn count(c: *Mlx4Case) usize {
        return c.shape.rows * c.shape.n;
    }

    fn dequant(c: *const Mlx4Case, col: usize, kk: usize) f64 {
        const ng = c.shape.k / 64;
        const byte = c.w_q4.items[col * (c.shape.k / 2) + (kk >> 1)];
        const q: f64 = @floatFromInt(if ((kk & 1) == 0) (byte & 15) else (byte >> 4));
        const gi = col * ng + (kk >> 6);
        const sc: f64 = spec.fromBf16(c.s_bf.items[gi]);
        const bi: f64 = spec.fromBf16(c.b_bf.items[gi]);
        return q * sc + bi;
    }

    pub fn reference(c: *Mlx4Case, want: []f64, mag: []f64) !void {
        for (0..c.shape.rows) |r| for (0..c.shape.n) |col| {
            var sum: f64 = 0;
            var mg: f64 = 0;
            for (0..c.shape.k) |kk| {
                const xv: f64 = spec.fromBf16(c.x_bf.items[r * c.shape.k + kk]);
                const wv = c.dequant(col, kk);
                const prod = xv * wv;
                sum += prod;
                mg += @abs(prod);
            }
            want[r * c.shape.n + col] = sum;
            mag[r * c.shape.n + col] = mg;
        };
    }

    pub fn simulate(c: *Mlx4Case, acc: spec.Accum, order: rows_mod.Order, out: []f64) !void {
        const terms = try c.a.alloc(f64, c.shape.k);
        defer c.a.free(terms);
        for (0..c.shape.rows) |r| for (0..c.shape.n) |col| {
            for (0..c.shape.k) |kk| {
                terms[kk] = @as(f64, spec.fromBf16(c.x_bf.items[r * c.shape.k + kk])) * c.dequant(col, kk);
            }
            out[r * c.shape.n + col] = rows_mod.sumIn(acc, order, terms);
        };
    }

    fn kernel(c: *Mlx4Case, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(Mlx4Case);
        }.v;
        const served: []const spec.Shape = switch (c.variant) {
            .r1 => &r1_shapes,
            .fast => &fast_shapes,
            .wide => &wide_shapes,
            .nax16 => &nax_shapes,
        };
        return .{
            .spec = .{
                .name = name,
                .accum = .f32,
                .depth = depthK,
                .ops = 4,
                .out = .bf16,
                .served = served,
                .sums = .{ .f16 = 50, .bf16 = 50, .exact = true },
            },
            .ctx = c,
            .vt = vt,
            .control = switch (c.control) {
                .production => null,
                .bad_r1_nibble, .bad_nax16_bias => .shapes,
            },
        };
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    cases: [6]Mlx4Case = undefined,
    made: usize = 0,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        const Entry = struct { label: []const u8, fn_name: []const u8, variant: Variant, control: Control, needs_nax: bool };
        const entries = [_]Entry{
            .{ .label = "metal weight-only mlx4 r1 production", .fn_name = "tf_weight_only_mlx4_g64_r1", .variant = .r1, .control = .production, .needs_nax = false },
            .{ .label = "metal weight-only mlx4 fast production", .fn_name = "tf_weight_only_mlx4_g64_fast", .variant = .fast, .control = .production, .needs_nax = false },
            .{ .label = "metal weight-only mlx4 wide production", .fn_name = "tf_weight_only_mlx4_g64_wide", .variant = .wide, .control = .production, .needs_nax = false },
            .{ .label = "metal weight-only mlx4 nax16 production", .fn_name = "tf_weight_only_mlx4_g64_nax16", .variant = .nax16, .control = .production, .needs_nax = true },
            .{ .label = "metal weight-only mlx4 r1 bad_r1_nibble", .fn_name = "tf_weight_only_mlx4_g64_r1", .variant = .r1, .control = .bad_r1_nibble, .needs_nax = false },
            .{ .label = "metal weight-only mlx4 nax16 bad_nax16_bias", .fn_name = "tf_weight_only_mlx4_g64_nax16", .variant = .nax16, .control = .bad_nax16_bias, .needs_nax = true },
        };
        const base = try mwo.text(a);
        defer a.free(base);
        for (entries) |item| {
            if (item.needs_nax and !device.tensorUnits()) continue;
            if (only) |needle| if (std.mem.indexOf(u8, item.label, needle) == null) continue;
            const src = switch (item.control) {
                .production => try a.dupe(u8, base),
                .bad_r1_nibble => blk: {
                    const needle = "fma(x1, float((q >> 4) & 15u),";
                    if (std.mem.indexOf(u8, base, needle) == null) return error.WeightOnlyContractSourceChanged;
                    break :blk try std.mem.replaceOwned(u8, a, base, needle, "fma(x1, 0.0f,");
                },
                .bad_nax16_bias => blk: {
                    const needle = "acc[i] = fma(P[i], sc, fma(xsum_cur[lr], bi, acc[i]));";
                    if (std.mem.indexOf(u8, base, needle) == null) return error.WeightOnlyContractSourceChanged;
                    break :blk try std.mem.replaceOwned(u8, a, base, needle, "acc[i] = fma(P[i], sc, acc[i]);");
                },
            };
            defer a.free(src);
            const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
            defer lib.deinit();
            const pipe = try mtl.Pipeline.init(device, lib, item.fn_name, false);
            const c = &s.cases[s.made];
            c.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = pipe, .variant = item.variant, .control = item.control };
            s.made += 1;
            try out.append(a, c.kernel(item.label));
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.cases[0..s.made]) |*c| c.deinit();
        s.a.destroy(s);
    }
};
