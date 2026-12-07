//! Fused Qwen4 EXL3 routed expert Metal kernel wrapper (5 dispatches/layer, zero-LUT ALU decode).
const std = @import("std");
const Moe = @import("moe_metal.zig");

pub const Args = Moe.Args;
pub const source: []const u8 = @embedFile("../../../kernels/metal/qwen4/moe_exl3.metal");

pub fn Kernels(comptime M: type) type {
    return struct {
        const Self = @This();
        pub const View = struct { buffer: M.Buffer, offset: usize = 0, len: usize = 0 };
        route: M.Pipeline,
        rot_gu_in: M.Pipeline,
        gu_matmul: M.Pipeline,
        swiglu_rot_in: M.Pipeline,
        down_matmul: M.Pipeline,
        rot_out_combine: M.Pipeline,

        pub fn load(device: M.Device) !Self {
            const pool = M.objc.Pool.push();
            defer pool.pop();
            const lib = try M.Library.fromSource(device, source, M.CompileOptions.mlx());
            defer lib.deinit();
            const route = try M.Pipeline.init(device, lib, "qwen4_moe_exl3_route", false);
            errdefer route.deinit();
            const rot_gu_in = try M.Pipeline.init(device, lib, "qwen4_moe_exl3_rot_gu_in", false);
            errdefer rot_gu_in.deinit();
            const gu_matmul = try M.Pipeline.init(device, lib, "qwen4_moe_exl3_gu_matmul", false);
            errdefer gu_matmul.deinit();
            const swiglu_rot_in = try M.Pipeline.init(device, lib, "qwen4_moe_exl3_swiglu_rot_in", false);
            errdefer swiglu_rot_in.deinit();
            const down_matmul = try M.Pipeline.init(device, lib, "qwen4_moe_exl3_down_matmul", false);
            errdefer down_matmul.deinit();
            const rot_out_combine = try M.Pipeline.init(device, lib, "qwen4_moe_exl3_rot_out_combine", false);
            errdefer rot_out_combine.deinit();
            for ([_]M.Pipeline{ gu_matmul, down_matmul }) |p| {
                if (p.simdWidth() != 32 or p.maxThreads() < 128) return error.Qwen4MoeThreads;
            }
            for ([_]M.Pipeline{ rot_gu_in, swiglu_rot_in }) |p| {
                if (p.simdWidth() != 32 or p.maxThreads() < 64) return error.Qwen4MoeThreads;
            }
            for ([_]M.Pipeline{ route, rot_out_combine }) |p| {
                if (p.simdWidth() != 32 or p.maxThreads() < 32) return error.Qwen4MoeThreads;
            }
            return .{
                .route = route,
                .rot_gu_in = rot_gu_in,
                .gu_matmul = gu_matmul,
                .swiglu_rot_in = swiglu_rot_in,
                .down_matmul = down_matmul,
                .rot_out_combine = rot_out_combine,
            };
        }

        pub fn deinit(k: *Self) void {
            k.rot_out_combine.deinit();
            k.down_matmul.deinit();
            k.swiglu_rot_in.deinit();
            k.gu_matmul.deinit();
            k.rot_gu_in.deinit();
            k.route.deinit();
            k.* = undefined;
        }

        fn bind(e: M.ComputeEncoder, v: View, slot: usize) void {
            e.setBuffer(v.buffer, v.offset, slot);
        }

        pub fn encodeRoute(k: *const Self, e: M.ComputeEncoder, a: Args, logits: View, picks: View, weights: View) void {
            e.setPipeline(k.route);
            bind(e, logits, 0);
            bind(e, picks, 1);
            bind(e, weights, 2);
            e.setBytes(std.mem.asBytes(&a), 3);
            e.dispatchGroups(.{ .width = a.rows, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            e.barrier();
        }

        pub fn encodeRotGuIn(
            k: *const Self,
            e: M.ComputeEncoder,
            a: Args,
            x: View,
            desc_g: View,
            desc_u: View,
            picks: View,
            x_rot_g: View,
            x_rot_u: View,
        ) void {
            e.setPipeline(k.rot_gu_in);
            bind(e, x, 0);
            bind(e, desc_g, 1);
            bind(e, desc_u, 2);
            bind(e, picks, 3);
            bind(e, x_rot_g, 4);
            bind(e, x_rot_u, 5);
            e.setBytes(std.mem.asBytes(&a), 6);
            e.dispatchGroups(.{ .width = a.hidden / 128, .height = a.rows * a.top_k, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
            e.barrier();
        }

        pub fn encodeGuMatmul(
            k: *const Self,
            e: M.ComputeEncoder,
            a: Args,
            x_rot_g: View,
            x_rot_u: View,
            desc_g: View,
            desc_u: View,
            picks: View,
            sums_g: View,
            sums_u: View,
        ) void {
            e.setPipeline(k.gu_matmul);
            bind(e, x_rot_g, 0);
            bind(e, x_rot_u, 1);
            bind(e, desc_g, 2);
            bind(e, desc_u, 3);
            bind(e, picks, 4);
            bind(e, sums_g, 5);
            bind(e, sums_u, 6);
            e.setBytes(std.mem.asBytes(&a), 7);
            e.dispatchGroups(.{ .width = a.moe_inter / 32, .height = a.rows * a.top_k, .depth = 2 }, .{ .width = 128, .height = 1, .depth = 1 });
            e.barrier();
        }

        pub fn encodeSwigluRotIn(
            k: *const Self,
            e: M.ComputeEncoder,
            a: Args,
            sums_g: View,
            sums_u: View,
            desc_g: View,
            desc_u: View,
            desc_d: View,
            picks: View,
            act_rot: View,
        ) void {
            e.setPipeline(k.swiglu_rot_in);
            bind(e, sums_g, 0);
            bind(e, sums_u, 1);
            bind(e, desc_g, 2);
            bind(e, desc_u, 3);
            bind(e, desc_d, 4);
            bind(e, picks, 5);
            bind(e, act_rot, 6);
            e.setBytes(std.mem.asBytes(&a), 7);
            e.dispatchGroups(.{ .width = a.moe_inter / 128, .height = a.rows * a.top_k, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
            e.barrier();
        }

        pub fn encodeDownMatmul(
            k: *const Self,
            e: M.ComputeEncoder,
            a: Args,
            act_rot: View,
            desc_d: View,
            picks: View,
            sums_d: View,
        ) void {
            e.setPipeline(k.down_matmul);
            bind(e, act_rot, 0);
            bind(e, desc_d, 1);
            bind(e, picks, 2);
            bind(e, sums_d, 3);
            e.setBytes(std.mem.asBytes(&a), 4);
            e.dispatchGroups(.{ .width = a.hidden / 32, .height = a.rows * a.top_k, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            e.barrier();
        }

        pub fn encodeRotOutCombine(
            k: *const Self,
            e: M.ComputeEncoder,
            a: Args,
            sums_d: View,
            desc_d: View,
            picks: View,
            weights: View,
            shared_out: View,
            shared_scales: View,
            out: View,
        ) void {
            e.setPipeline(k.rot_out_combine);
            bind(e, sums_d, 0);
            bind(e, desc_d, 1);
            bind(e, picks, 2);
            bind(e, weights, 3);
            bind(e, shared_out, 4);
            bind(e, shared_scales, 5);
            bind(e, out, 6);
            e.setBytes(std.mem.asBytes(&a), 7);
            e.dispatchGroups(.{ .width = a.hidden / 128, .height = a.rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            e.barrier();
        }
    };
}
