//! Shared launch adapter instantiated in its owning core or native family module.
const std = @import("std");
pub fn Adapter(comptime wo: type, comptime mtl: type) type {
    return struct {
        pub const Control = enum(u3) { production, nan, repeat, tail, sums };
        pub const names = [_][]const u8{
            "tf_weight_only_projection",          "tf_weight_only_projection_bad_nan",  "tf_weight_only_projection_bad_repeat",
            "tf_weight_only_projection_bad_tail", "tf_weight_only_projection_bad_sums",
        };
        pub const View = struct {
            buffer: mtl.Buffer,
            offset: usize = 0,
            len: usize,
            fn range(v: View, device: mtl.Device) !wo.Range {
                if (v.buffer.deviceId() != device.id) return error.WeightOnlyContext;
                if (v.offset > v.buffer.length() or v.len > v.buffer.length() - v.offset) return error.WeightOnlyBuffer;
                return .{ .address = try std.math.add(usize, @intCast(v.buffer.gpuAddress()), v.offset), .len = v.len };
            }
        };
        pub fn source(a: std.mem.Allocator, header: []const u8, wrapper: []const u8, controls: bool) ![]u8 {
            const marker = "// TF_WEIGHT_ONLY_HEADER";
            if (std.mem.count(u8, wrapper, marker) != 1) return error.WeightOnlySource;
            const defined = try std.mem.concat(a, u8, &.{ if (controls) "#define TF_KERNEL_CONTRACT 1\n" else "", header });
            defer a.free(defined);
            return std.mem.replaceOwned(u8, a, wrapper, marker, defined);
        }
        pub const Kernels = struct {
            device: mtl.Device,
            pipes: [names.len]mtl.Pipeline = undefined,
            count: usize = 0,
            bf16_fast: ?mtl.Pipeline = null,
            bf16_wide: ?mtl.Pipeline = null,
            mlx4_r1: ?mtl.Pipeline = null,
            mlx4_fast: ?mtl.Pipeline = null,
            mlx4_wide: ?mtl.Pipeline = null,
            mlx4_nax32: ?mtl.Pipeline = null,
            mlx4_nax64: ?mtl.Pipeline = null,
            pub fn load(device: mtl.Device, text: []const u8, controls: bool) !Kernels {
                const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
                defer lib.deinit();
                var out: Kernels = .{ .device = device };
                errdefer out.deinit();
                for (names[0..if (controls) names.len else 1]) |name| {
                    const pipe = try mtl.Pipeline.init(device, lib, name, false);
                    out.pipes[out.count] = pipe;
                    out.count += 1;
                    if (pipe.maxThreads() < 128 or pipe.simdWidth() != 32) return error.WeightOnlyThreads;
                }
                const fast = try mtl.Pipeline.init(device, lib, "tf_weight_only_bf16_fast", false);
                if (fast.maxThreads() < 128 or fast.simdWidth() != 32) {
                    fast.deinit();
                    return error.WeightOnlyThreads;
                }
                out.bf16_fast = fast;
                const wide = try mtl.Pipeline.init(device, lib, "tf_weight_only_bf16_wide", false);
                if (wide.maxThreads() < 256 or wide.simdWidth() != 32) {
                    wide.deinit();
                    return error.WeightOnlyThreads;
                }
                out.bf16_wide = wide;
                const m4_r1 = try mtl.Pipeline.init(device, lib, "tf_weight_only_mlx4_g64_r1", false);
                if (m4_r1.maxThreads() < 128 or m4_r1.simdWidth() != 32) {
                    m4_r1.deinit();
                    return error.WeightOnlyThreads;
                }
                out.mlx4_r1 = m4_r1;
                const m4_fast = try mtl.Pipeline.init(device, lib, "tf_weight_only_mlx4_g64_fast", false);
                if (m4_fast.maxThreads() < 128 or m4_fast.simdWidth() != 32) {
                    m4_fast.deinit();
                    return error.WeightOnlyThreads;
                }
                out.mlx4_fast = m4_fast;
                const m4_wide = try mtl.Pipeline.init(device, lib, "tf_weight_only_mlx4_g64_wide", false);
                if (m4_wide.maxThreads() < 128 or m4_wide.simdWidth() != 32) {
                    m4_wide.deinit();
                    return error.WeightOnlyThreads;
                }
                out.mlx4_wide = m4_wide;
                if (device.tensorUnits()) {
                    if (mtl.Pipeline.initOptional(device, lib, "tf_weight_only_mlx4_g64_nax32", false)) |p32| {
                        if (p32.maxThreads() >= 128 and p32.simdWidth() == 32) out.mlx4_nax32 = p32 else p32.deinit();
                    } else |_| {}
                    if (mtl.Pipeline.initOptional(device, lib, "tf_weight_only_mlx4_g64_nax64", false)) |p64| {
                        if (p64.maxThreads() >= 128 and p64.simdWidth() == 32) out.mlx4_nax64 = p64 else p64.deinit();
                    } else |_| {}
                }
                return out;
            }
            /// The owner must drain its command buffers before releasing these pipelines.
            pub fn deinit(k: *Kernels) void {
                if (k.mlx4_nax64) |p| p.deinit();
                if (k.mlx4_nax32) |p| p.deinit();
                if (k.mlx4_wide) |p| p.deinit();
                if (k.mlx4_fast) |p| p.deinit();
                if (k.mlx4_r1) |p| p.deinit();
                if (k.bf16_wide) |p| p.deinit();
                if (k.bf16_fast) |p| p.deinit();
                for (k.pipes[0..k.count]) |pipe| pipe.deinit();
                k.* = undefined;
            }
            pub fn canFastBf16(p: wo.Params, x: View, w: View) bool {
                return p.format == .bf16 and (@as(usize, @intCast(p.k)) & 3) == 0 and (x.offset & 7) == 0 and (w.offset & 7) == 0;
            }
            pub fn canFastMlx4(p: wo.Params, x: View, w: View, s: View, b: View) bool {
                if (p.format != .mlx4 or p.group != 64 or p.k <= 0 or (@as(usize, @intCast(p.k)) & 63) != 0) return false;
                const sb_mask: usize = if (p.scale_kind == .f32) 3 else 1;
                return (x.offset & 7) == 0 and (w.offset & 3) == 0 and (s.offset & sb_mask) == 0 and (b.offset & sb_mask) == 0;
            }
            pub fn encode(k: *const Kernels, enc: mtl.ComputeEncoder, p: wo.Params, x: View, w: View, s: View, b: View, out: View) !void {
                return k.encodeOpt(enc, p, x, w, s, b, out, 0, 0, true);
            }
            pub fn encodeOpt(k: *const Kernels, enc: mtl.ComputeEncoder, p: wo.Params, x: View, w: View, s: View, b: View, out: View, out_stride: u32, out_col: u32, barrier: bool) !void {
                if (canFastMlx4(p, x, w, s, b) and (out_stride == 0 or out_stride >= @as(u32, @intCast(p.n)) + out_col)) {
                    if (enc.deviceId() != k.device.id) return error.WeightOnlyContext;
                    const ranges = [_]wo.Range{ try x.range(k.device), try w.range(k.device), try s.range(k.device), try b.range(k.device), try out.range(k.device) };
                    if (out_stride == 0) {
                        try wo.buffers(p, ranges[0], ranges[1], ranges[2], ranges[3], ranges[4]);
                    }
                    const n_u: usize = @intCast(p.n);
                    const k_u: usize = @intCast(p.k);
                    const rows_u: usize = @intCast(p.rows);
                    const layout = [2]u32{ out_stride, out_col };
                    const views = [_]View{ x, w, s, b, out };
                    if (rows_u >= 8 and n_u >= 32) {
                        if (rows_u > 48 and n_u > 512) if (k.mlx4_nax64) |p64| {
                            enc.setPipeline(p64);
                            for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                            enc.setBytes(std.mem.asBytes(&p), 5);
                            enc.setBytes(std.mem.asBytes(&layout), 6);
                            enc.dispatchGroups(mtl.Size.of((n_u + 63) / 64, (rows_u + 63) / 64, 1), mtl.Size.of(128, 1, 1));
                            if (barrier) enc.barrier();
                            return;
                        };
                        if (k.mlx4_nax32) |p32| {
                            enc.setPipeline(p32);
                            for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                            enc.setBytes(std.mem.asBytes(&p), 5);
                            enc.setBytes(std.mem.asBytes(&layout), 6);
                            enc.dispatchGroups(mtl.Size.of((n_u + 63) / 64, (rows_u + 31) / 32, 1), mtl.Size.of(128, 1, 1));
                            if (barrier) enc.barrier();
                            return;
                        }
                    }
                    const row_groups = (rows_u + 3) / 4;
                    if (n_u <= 640 and k_u >= 1024) {
                        enc.setPipeline(k.mlx4_wide.?);
                        for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                        enc.setBytes(std.mem.asBytes(&p), 5);
                        enc.setBytes(std.mem.asBytes(&layout), 6);
                        enc.dispatchGroups(mtl.Size.of(n_u, row_groups, 1), mtl.Size.of(128, 1, 1));
                    } else if (rows_u == 1) {
                        enc.setPipeline(k.mlx4_r1.?);
                        for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                        enc.setBytes(std.mem.asBytes(&p), 5);
                        enc.setBytes(std.mem.asBytes(&layout), 6);
                        enc.dispatchGroups(mtl.Size.of((n_u + 7) / 8, 1, 1), mtl.Size.of(128, 1, 1));
                    } else {
                        enc.setPipeline(k.mlx4_fast.?);
                        for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                        enc.setBytes(std.mem.asBytes(&p), 5);
                        enc.setBytes(std.mem.asBytes(&layout), 6);
                        enc.dispatchGroups(mtl.Size.of((n_u + 3) / 4, row_groups, 1), mtl.Size.of(128, 1, 1));
                    }
                    if (barrier) enc.barrier();
                    return;
                }
                if (canFastBf16(p, x, w) and (out_stride == 0 or out_stride >= @as(u32, @intCast(p.n)) + out_col)) {
                    if (enc.deviceId() != k.device.id) return error.WeightOnlyContext;
                    _ = try x.range(k.device);
                    _ = try w.range(k.device);
                    _ = try out.range(k.device);
                    if (out_stride == 0) {
                        const ranges = [_]wo.Range{ try x.range(k.device), try w.range(k.device), try s.range(k.device), try b.range(k.device), try out.range(k.device) };
                        try wo.buffers(p, ranges[0], ranges[1], ranges[2], ranges[3], ranges[4]);
                    }
                    const n_u: usize = @intCast(p.n);
                    const k_u: usize = @intCast(p.k);
                    const rows_u: usize = @intCast(p.rows);
                    const row_groups = (rows_u + 3) / 4;
                    const layout = [2]u32{ out_stride, out_col };
                    const use_wide = n_u <= 512 and k_u >= 1024;
                    enc.setPipeline(if (use_wide) k.bf16_wide.? else k.bf16_fast.?);
                    enc.setBuffer(x.buffer, x.offset, 0);
                    enc.setBuffer(w.buffer, w.offset, 1);
                    enc.setBuffer(out.buffer, out.offset, 2);
                    enc.setBytes(std.mem.asBytes(&p), 3);
                    enc.setBytes(std.mem.asBytes(&layout), 4);
                    if (use_wide) {
                        enc.dispatchGroups(mtl.Size.of(n_u, row_groups, 1), mtl.Size.of(256, 1, 1));
                    } else {
                        enc.dispatchGroups(mtl.Size.of((n_u + 3) / 4, row_groups, 1), mtl.Size.of(128, 1, 1));
                    }
                    if (barrier) enc.barrier();
                    return;
                }
                if (out_stride != 0) return error.WeightOnlyShape;
                return k.testEncode(enc, p, x, w, s, b, out, .production, 0);
            }
            pub fn testEncode(k: *const Kernels, enc: mtl.ComputeEncoder, p: wo.Params, x: View, w: View, s: View, b: View, out: View, control: Control, repetition: c_int) !void {
                if (@backingInt(control) >= k.count) return error.WeightOnlyControl;
                if (enc.deviceId() != k.device.id) return error.WeightOnlyContext;
                const views = [_]View{ x, w, s, b, out };
                const ranges = [_]wo.Range{ try x.range(k.device), try w.range(k.device), try s.range(k.device), try b.range(k.device), try out.range(k.device) };
                try wo.buffers(p, ranges[0], ranges[1], ranges[2], ranges[3], ranges[4]);
                enc.setPipeline(k.pipes[@backingInt(control)]);
                for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                enc.setBytes(std.mem.asBytes(&p), 5);
                enc.setBytes(std.mem.asBytes(&repetition), 6);
                enc.dispatchGroups(mtl.Size.of((@as(usize, @intCast(p.n)) + 3) / 4, @intCast(p.rows), 1), mtl.Size.of(128, 1, 1));
                enc.barrier();
            }
        };
    };
}
