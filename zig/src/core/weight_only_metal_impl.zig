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
            mlx4_nax16: ?mtl.Pipeline = null,
            mlx4_nax16_act: ?mtl.Pipeline = null,
            mlx4_hc_up_r1: ?mtl.Pipeline = null,
            mlx4_hc_up_fast: ?mtl.Pipeline = null,
            mlx4_gu_swiglu_wide: ?mtl.Pipeline = null,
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
                const m4_hcu_r1 = try mtl.Pipeline.init(device, lib, "tf_weight_only_mlx4_g64_hc_up_mix_r1", false);
                if (m4_hcu_r1.maxThreads() < 128 or m4_hcu_r1.simdWidth() != 32) { m4_hcu_r1.deinit(); return error.WeightOnlyThreads; }
                out.mlx4_hc_up_r1 = m4_hcu_r1;
                const m4_hcu_fast = try mtl.Pipeline.init(device, lib, "tf_weight_only_mlx4_g64_hc_up_mix_fast", false);
                if (m4_hcu_fast.maxThreads() < 128 or m4_hcu_fast.simdWidth() != 32) { m4_hcu_fast.deinit(); return error.WeightOnlyThreads; }
                out.mlx4_hc_up_fast = m4_hcu_fast;
                const m4_gu_sw = try mtl.Pipeline.init(device, lib, "tf_weight_only_mlx4_g64_gu_swiglu_wide", false);
                if (m4_gu_sw.maxThreads() < 128 or m4_gu_sw.simdWidth() != 32) { m4_gu_sw.deinit(); return error.WeightOnlyThreads; }
                out.mlx4_gu_swiglu_wide = m4_gu_sw;
                if (device.tensorUnits()) {
                    if (mtl.Pipeline.initOptional(device, lib, "tf_weight_only_mlx4_g64_nax16", false)) |p16| {
                        if (p16.maxThreads() >= 128 and p16.simdWidth() == 32) out.mlx4_nax16 = p16 else p16.deinit();
                    } else |_| {}
                    if (mtl.Pipeline.initOptional(device, lib, "tf_weight_only_mlx4_g64_nax16_act", false)) |p16a| {
                        if (p16a.maxThreads() >= 128 and p16a.simdWidth() == 32) out.mlx4_nax16_act = p16a else p16a.deinit();
                    } else |_| {}
                }
                return out;
            }
            /// The owner must drain its command buffers before releasing these pipelines.
            pub fn deinit(k: *Kernels) void {
                if (k.mlx4_gu_swiglu_wide) |p| p.deinit();
                if (k.mlx4_hc_up_fast) |p| p.deinit();
                if (k.mlx4_hc_up_r1) |p| p.deinit();
                if (k.mlx4_nax16_act) |p| p.deinit();
                if (k.mlx4_nax16) |p| p.deinit();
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
                return k.encodeActOpt(enc, p, x, w, s, b, out, 0, 0, 0, 1, true);
            }
            pub fn encodeOpt(k: *const Kernels, enc: mtl.ComputeEncoder, p: wo.Params, x: View, w: View, s: View, b: View, out: View, out_stride: u32, out_col: u32, barrier: bool) !void {
                return k.encodeActOpt(enc, p, x, w, s, b, out, out_stride, out_col, 0, 1, barrier);
            }
            fn validateFastMlx4(p: wo.Params, ranges: [5]wo.Range, out_stride: u32, out_col: u32) !void {
                if (p.rows < 1 or p.rows > 8192 or p.n < 1 or p.k < 1 or p.reserved0 != 0 or p.reserved1 != 0) return error.WeightOnlyShape;
                const rows_u: usize = @intCast(p.rows);
                const n_u: usize = @intCast(p.n);
                const k_u: usize = @intCast(p.k);
                const stride_u: usize = if (out_stride > 0) @intCast(out_stride) else n_u;
                if (stride_u < n_u + @as(usize, out_col)) return error.WeightOnlyShape;
                const x_bytes = try std.math.mul(usize, try std.math.mul(usize, rows_u, k_u), 2);
                const nk = try std.math.mul(usize, n_u, k_u);
                const w_bytes = nk / 2;
                const scale_bytes: usize = if (p.scale_kind == .f32) 4 else 2;
                const sb_bytes = try std.math.mul(usize, nk / 64, scale_bytes);
                const out_elems = try std.math.add(usize, try std.math.mul(usize, rows_u - 1, stride_u), try std.math.add(usize, @as(usize, out_col), n_u));
                const out_bytes = try std.math.mul(usize, out_elems, 2);
                const needed = [_]usize{ x_bytes, w_bytes, sb_bytes, sb_bytes, out_bytes };
                for (ranges, needed) |r, need| {
                    if (r.len < need or (need > 0 and r.address == 0)) return error.WeightOnlyBuffer;
                }
            }
            pub fn encodeActOpt(k: *const Kernels, enc: mtl.ComputeEncoder, p: wo.Params, x: View, w: View, s: View, b: View, out: View, out_stride: u32, out_col: u32, act_mode: u32, streams: u32, barrier: bool) !void {
                if (canFastMlx4(p, x, w, s, b) and (out_stride == 0 or out_stride >= @as(u32, @intCast(p.n)) + out_col)) {
                    if (enc.deviceId() != k.device.id) return error.WeightOnlyContext;
                    const ranges = [_]wo.Range{ try x.range(k.device), try w.range(k.device), try s.range(k.device), try b.range(k.device), try out.range(k.device) };
                    if (out_stride == 0 and p.rows <= wo.max_rows) {
                        try wo.buffers(p, ranges[0], ranges[1], ranges[2], ranges[3], ranges[4]);
                    } else {
                        try validateFastMlx4(p, ranges, out_stride, out_col);
                    }
                    const n_u: usize = @intCast(p.n);
                    const k_u: usize = @intCast(p.k);
                    const rows_u: usize = @intCast(p.rows);
                    const layout = [4]u32{ out_stride, out_col, act_mode, streams };
                    const views = [_]View{ x, w, s, b, out };
                    const row_groups = (rows_u + 3) / 4;
                    if (n_u <= 640 and k_u >= 1024 and (n_u < 64 or rows_u <= 256)) {
                        // Small-N / large-K projections (hc.down, router, shared_expert) at small batches: wide K-split has 16-64x more TGs than NAX.
                        enc.setPipeline(k.mlx4_wide.?);
                        for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                        enc.setBytes(std.mem.asBytes(&p), 5);
                        enc.setBytes(std.mem.asBytes(&layout), 6);
                        enc.dispatchGroups(mtl.Size.of(n_u, row_groups, 1), mtl.Size.of(128, 1, 1));
                        if (barrier) enc.barrier();
                        return;
                    }
                    const use_nax16 = (rows_u >= 9 and n_u > 640) or
                        (rows_u > 256 and n_u >= 64) or
                        (rows_u >= 3 and n_u > 16384) or
                        (rows_u >= 4 and n_u >= 2048 and k_u <= 512);
                    if (use_nax16) {
                        const nax16_p = if (act_mode != 0) k.mlx4_nax16_act else k.mlx4_nax16;
                        if (nax16_p) |p16| {
                            enc.setPipeline(p16);
                            for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                            enc.setBytes(std.mem.asBytes(&p), 5);
                            enc.setBytes(std.mem.asBytes(&layout), 6);
                            enc.dispatchGroups(mtl.Size.of((n_u + 63) / 64, (rows_u + 15) / 16, 1), mtl.Size.of(128, 1, 1));
                            if (barrier) enc.barrier();
                            return;
                        }
                    }
                    if (rows_u == 1) {
                        enc.setPipeline(k.mlx4_r1.?);
                        for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                        enc.setBytes(std.mem.asBytes(&p), 5);
                        enc.setBytes(std.mem.asBytes(&layout), 6);
                        enc.dispatchGroups(mtl.Size.of((n_u + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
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
                if (act_mode != 0) return error.WeightOnlyShape;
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
            pub fn encodeMlx4HcUpMix(
                k: *const Kernels,
                enc: mtl.ComputeEncoder,
                p: wo.Params,
                low: View,
                w: View,
                s: View,
                b: View,
                normed: View,
                mixed: View,
                hidden: u32,
                streams: u32,
                barrier: bool,
            ) !void {
                if (enc.deviceId() != k.device.id) return error.WeightOnlyContext;
                _ = try low.range(k.device);
                _ = try w.range(k.device);
                _ = try s.range(k.device);
                _ = try b.range(k.device);
                _ = try normed.range(k.device);
                _ = try mixed.range(k.device);
                const rows_u: usize = @intCast(p.rows);
                const hidden_u: usize = @intCast(hidden);
                const cfg_v = [4]u32{ hidden, streams, 0, 0 };
                const views = [_]View{ low, w, s, b, normed, mixed };
                if (rows_u == 1) {
                    enc.setPipeline(k.mlx4_hc_up_r1.?);
                    for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                    enc.setBytes(std.mem.asBytes(&p), 6);
                    enc.setBytes(std.mem.asBytes(&cfg_v), 7);
                    enc.dispatchGroups(mtl.Size.of((hidden_u + 7) / 8, 1, 1), mtl.Size.of(128, 1, 1));
                } else {
                    enc.setPipeline(k.mlx4_hc_up_fast.?);
                    for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                    enc.setBytes(std.mem.asBytes(&p), 6);
                    enc.setBytes(std.mem.asBytes(&cfg_v), 7);
                    enc.dispatchGroups(mtl.Size.of((hidden_u + 3) / 4, (rows_u + 3) / 4, 1), mtl.Size.of(128, 1, 1));
                }
                if (barrier) enc.barrier();
            }
            pub fn encodeMlx4GuSwiglu(
                k: *const Kernels,
                enc: mtl.ComputeEncoder,
                p: wo.Params,
                x: View,
                wg: View,
                sg: View,
                bg: View,
                wu: View,
                su: View,
                bu: View,
                act: View,
                barrier: bool,
            ) !void {
                if (enc.deviceId() != k.device.id) return error.WeightOnlyContext;
                _ = try x.range(k.device);
                _ = try wg.range(k.device);
                _ = try sg.range(k.device);
                _ = try bg.range(k.device);
                _ = try wu.range(k.device);
                _ = try su.range(k.device);
                _ = try bu.range(k.device);
                _ = try act.range(k.device);
                const rows_u: usize = @intCast(p.rows);
                const n_u: usize = @intCast(p.n);
                const views = [_]View{ x, wg, sg, bg, wu, su, bu, act };
                enc.setPipeline(k.mlx4_gu_swiglu_wide.?);
                for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                enc.setBytes(std.mem.asBytes(&p), 8);
                enc.dispatchGroups(mtl.Size.of(n_u, (rows_u + 3) / 4, 1), mtl.Size.of(128, 1, 1));
                if (barrier) enc.barrier();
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
