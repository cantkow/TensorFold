//! Parity verification for fused Qwen4 EXL3 MoE kernels against reference EXL3 route32.
const std = @import("std");
const M = @import("metal");
const tf = @import("tensorfold");
const F = @import("qwen4").family;

const B = F.metal_storage.Backend(M);

pub fn verifyMoeExl3Parity(a: std.mem.Allocator) !void {
    try verifyMoeExl3ParityWidth(a, 8);
    try verifyMoeExl3ParityWidth(a, 16);
}

fn verifyMoeExl3ParityWidth(a: std.mem.Allocator, halves: u16) !void {
    const Exl3 = tf.exl3_projection;
    const Moe = F.moe_metal;
    const MoeExl3 = F.moe_exl3_metal;
    const Hc = F.metal_hc.Kernels(M);
    const pool = M.objc.Pool.push();
    defer pool.pop();
    const device = try M.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var commands = M.CommandSession.init(a, queue);
    defer commands.deinit() catch {};
    var storage: B = .{ .device = device, .queue = queue, .commands = &commands };

    var pipes = try Exl3.Pipelines.load(device);
    defer pipes.deinit();
    const route_lib = try M.Library.fromSource(device, F.limits_sources.moe_source, M.CompileOptions.mlx());
    defer route_lib.deinit();
    var mix_pipe = try M.Pipeline.init(device, route_lib, "q4_mix", false);
    defer mix_pipe.deinit();
    var me = try MoeExl3.Kernels(M).load(device);
    defer me.deinit();
    var hc = try Hc.load(a, device, .{ .hidden = 2048, .streams = 4 });
    defer hc.deinit();

    const rows: usize = 16;
    const h: usize = 2048;
    const ne: usize = 16;
    const topk: usize = 8;
    const inter: usize = 512;
    const pairs = rows * topk;

    const Mk = struct {
        fn randBytes(alloc: std.mem.Allocator, n: usize, seed: u64) ![]u8 {
            const buf = try alloc.alloc(u8, n);
            var s = seed +% 0x9E3779B97F4A7C15;
            for (0..n / 2) |i| {
                s = (s ^ (s >> 30)) *% 0xBF58476D1CE4E5B9;
                std.mem.writeInt(u16, buf[2 * i ..][0..2], @truncate(s >> 48), .little);
            }
            return buf;
        }
        fn randBf16(alloc: std.mem.Allocator, n: usize, seed: u64, scale: f32) ![]u8 {
            const buf = try alloc.alloc(u8, n * 2);
            var s = seed +% 0x517CC1B727220A95;
            for (0..n) |i| {
                s = (s ^ (s >> 30)) *% 0xBF58476D1CE4E5B9;
                const u: f32 = @as(f32, @floatFromInt((s >> 40) & 0xFFFFFF)) / @as(f32, 1 << 24) - 0.5;
                std.mem.writeInt(u16, buf[2 * i ..][0..2], tf.quant.convert.bf16(u * scale), .little);
            }
            return buf;
        }
        fn randF16(alloc: std.mem.Allocator, n: usize, seed: u64, scale: f32) ![]u8 {
            const buf = try alloc.alloc(u8, n * 2);
            var s = seed +% 0x123456789ABCDEF;
            for (0..n) |i| {
                s = (s ^ (s >> 30)) *% 0x94D049BB133111EB;
                const u: f32 = @as(f32, @floatFromInt((s >> 40) & 0xFFFFFF)) / @as(f32, 1 << 24) - 0.5;
                const v: f16 = @floatCast(u * scale);
                std.mem.writeInt(u16, buf[2 * i ..][0..2], @bitCast(v), .little);
            }
            return buf;
        }
    };

    const t_gu = (h / 16) * (inter / 16) * halves * 16;
    const t_dn = (inter / 16) * (h / 16) * halves * 16;
    const one_gu = t_gu + h * 2 + inter * 2;
    const one_dn = t_dn + inter * 2 + h * 2;
    const slab_bytes = try a.alloc(u8, ne * (2 * one_gu + one_dn));
    defer a.free(slab_bytes);
    @memset(slab_bytes, 0);
    var off: usize = 0;
    var g_meta: [ne]Exl3.Matrix = undefined;
    var u_meta: [ne]Exl3.Matrix = undefined;
    var d_meta: [ne]Exl3.Matrix = undefined;
    const slab = try storage.allocate(slab_bytes.len);
    defer storage.release(slab);
    for (0..ne) |e| {
        inline for (.{ .{ &g_meta, h, inter, t_gu, 100 }, .{ &u_meta, h, inter, t_gu, 200 }, .{ &d_meta, inter, h, t_dn, 300 } }) |spec| {
            const arr = spec[0];
            const kk: usize = spec[1];
            const nn: usize = spec[2];
            const tb: usize = spec[3];
            const base_seed: u64 = spec[4] + e * 13;
            const t_b = try Mk.randBytes(a, tb, base_seed);
            defer a.free(t_b);
            const su_b = try Mk.randF16(a, kk, base_seed + 1, 0.25);
            defer a.free(su_b);
            const sv_b = try Mk.randF16(a, nn, base_seed + 2, 0.25);
            defer a.free(sv_b);
            const t_off = off;
            @memcpy(slab_bytes[off..][0..tb], t_b);
            off += tb;
            const su_off = off;
            @memcpy(slab_bytes[off..][0 .. kk * 2], su_b);
            off += kk * 2;
            const sv_off = off;
            @memcpy(slab_bytes[off..][0 .. nn * 2], sv_b);
            off += nn * 2;
            arr[e] = .{
                .trellis = .{ .buffer = slab, .offset = t_off },
                .suh = .{ .buffer = slab, .offset = su_off },
                .svh = .{ .buffer = slab, .offset = sv_off },
                .k = kk,
                .n = nn,
                .width = .{ .halves = halves },
                .codebook = .mul1,
                .suh_format = .f16,
                .svh_format = .f16,
            };
        }
    }
    try storage.write(slab, 0, slab_bytes);
    var g_descs: [ne]Exl3.ExpertDescriptor = undefined;
    var u_descs: [ne]Exl3.ExpertDescriptor = undefined;
    var d_descs: [ne]Exl3.ExpertDescriptor = undefined;
    for (0..ne) |e| {
        g_descs[e] = try Exl3.descriptor(g_meta[e]);
        u_descs[e] = try Exl3.descriptor(u_meta[e]);
        d_descs[e] = try Exl3.descriptor(d_meta[e]);
    }
    const dg_buf = try storage.upload(std.mem.sliceAsBytes(&g_descs));
    defer storage.release(dg_buf);
    const du_buf = try storage.upload(std.mem.sliceAsBytes(&u_descs));
    defer storage.release(du_buf);
    const dd_buf = try storage.upload(std.mem.sliceAsBytes(&d_descs));
    defer storage.release(dd_buf);

    const x_b = try Mk.randBf16(a, rows * h, 77, 1.5);
    defer a.free(x_b);
    const sh_b = try Mk.randBf16(a, rows * h, 88, 0.5);
    defer a.free(sh_b);
    var picks_h: [pairs]u32 = undefined;
    var weights_h: [pairs]u16 = undefined;
    var sgate_h: [rows]u16 = undefined;
    for (0..rows) |r| {
        sgate_h[r] = tf.quant.convert.bf16(-1.0 + 0.15 * @as(f32, @floatFromInt(r)));
        for (0..topk) |s| {
            picks_h[r * topk + s] = @intCast((r * 3 + s * 2) % ne);
            weights_h[r * topk + s] = tf.quant.convert.bf16(1.0 / @as(f32, @floatFromInt(topk)));
        }
    }
    const x_buf = try storage.upload(x_b);
    defer storage.release(x_buf);
    const sh_buf = try storage.upload(sh_b);
    defer storage.release(sh_buf);
    const pk_buf = try storage.upload(std.mem.sliceAsBytes(&picks_h));
    defer storage.release(pk_buf);
    const wt_buf = try storage.upload(std.mem.sliceAsBytes(&weights_h));
    defer storage.release(wt_buf);
    const ss_buf = try storage.upload(std.mem.sliceAsBytes(&sgate_h));
    defer storage.release(ss_buf);

    const ref_out = try storage.allocate(rows * h * 2);
    defer storage.release(ref_out);
    const got_out = try storage.allocate(rows * h * 2);
    defer storage.release(got_out);
    const gate_o = try storage.allocate(pairs * inter * 2);
    defer storage.release(gate_o);
    const up_o = try storage.allocate(pairs * inter * 2);
    defer storage.release(up_o);
    const act_o = try storage.allocate(pairs * inter * 2);
    defer storage.release(act_o);
    const dn_o = try storage.allocate(pairs * h * 2);
    defer storage.release(dn_o);
    const need_sc = @max(try Exl3.scratchBytes(h, inter, pairs), try Exl3.scratchBytes(inter, h, pairs));
    const sc_buf = try storage.allocate(need_sc);
    defer storage.release(sc_buf);

    const x_rg = try storage.allocate(pairs * h * 2);
    defer storage.release(x_rg);
    const x_ru = try storage.allocate(pairs * h * 2);
    defer storage.release(x_ru);
    const sg_buf = try storage.allocate(pairs * inter * 4);
    defer storage.release(sg_buf);
    const su_buf = try storage.allocate(pairs * inter * 4);
    defer storage.release(su_buf);
    const ar_buf = try storage.allocate(pairs * inter * 2);
    defer storage.release(ar_buf);
    const sd_buf = try storage.allocate(pairs * h * 4);
    defer storage.release(sd_buf);

    const args: Moe.Args = .{ .rows = rows, .hidden = h, .num_experts = ne, .top_k = topk, .moe_inter = inter, .has_shared = 1 };
    const mix_args: F.metal_experts.Mix = .{
        .width = h,
        .rows = rows,
        .experts = pairs * h,
        .weights = pairs,
        .shared = rows * h,
        .gate = rows,
        .out = rows * h,
    };
    const MeV = MoeExl3.Kernels(M).View;
    try commands.begin();
    const enc = try commands.encoder();
    enc.useResource(slab, M.ResourceUsage.read);
    try Exl3.encodeIndexedRoute32(&pipes, enc, .{ .descriptors = .{ .buffer = dg_buf }, .count = ne, .k = h, .n = inter }, .{ .buffer = x_buf }, .{ .buffer = gate_o }, .{ .buffer = sc_buf }, .{ .count = pairs, .x_stride = h, .y_stride = inter, .output = .bf16, .routes = .{ .ids = .{ .buffer = pk_buf }, .repeat = topk } });
    try Exl3.encodeIndexedRoute32(&pipes, enc, .{ .descriptors = .{ .buffer = du_buf }, .count = ne, .k = h, .n = inter }, .{ .buffer = x_buf }, .{ .buffer = up_o }, .{ .buffer = sc_buf }, .{ .count = pairs, .x_stride = h, .y_stride = inter, .output = .bf16, .routes = .{ .ids = .{ .buffer = pk_buf }, .repeat = topk } });
    try hc.encode(enc, .act, .{ .rows = rows, .width = topk * inter }, &.{ .{ .buffer = gate_o, .len = gate_o.length() }, .{ .buffer = up_o, .len = up_o.length() }, .{ .buffer = act_o, .len = act_o.length() } });
    try Exl3.encodeIndexedRoute32(&pipes, enc, .{ .descriptors = .{ .buffer = dd_buf }, .count = ne, .k = inter, .n = h }, .{ .buffer = act_o }, .{ .buffer = dn_o }, .{ .buffer = sc_buf }, .{ .count = pairs, .x_stride = inter, .y_stride = h, .output = .bf16, .routes = .{ .ids = .{ .buffer = pk_buf }, .repeat = 1 } });
    enc.setPipeline(mix_pipe);
    enc.setBuffer(dn_o, 0, 0);
    enc.setBuffer(wt_buf, 0, 1);
    enc.setBuffer(sh_buf, 0, 2);
    enc.setBuffer(ss_buf, 0, 3);
    enc.setBuffer(ref_out, 0, 4);
    enc.setBytes(std.mem.asBytes(&mix_args), 5);
    enc.dispatchThreads(.{ .width = h, .height = rows }, .{ .width = 128 });
    enc.barrier();

    me.encodeRotGuIn(enc, args, MeV{ .buffer = x_buf }, MeV{ .buffer = dg_buf }, MeV{ .buffer = du_buf }, MeV{ .buffer = pk_buf }, MeV{ .buffer = x_rg }, MeV{ .buffer = x_ru });
    me.encodeGuMatmul(enc, args, MeV{ .buffer = x_rg }, MeV{ .buffer = x_ru }, MeV{ .buffer = dg_buf }, MeV{ .buffer = du_buf }, MeV{ .buffer = pk_buf }, MeV{ .buffer = sg_buf }, MeV{ .buffer = su_buf });
    me.encodeSwigluRotIn(enc, args, MeV{ .buffer = sg_buf }, MeV{ .buffer = su_buf }, MeV{ .buffer = dg_buf }, MeV{ .buffer = du_buf }, MeV{ .buffer = dd_buf }, MeV{ .buffer = pk_buf }, MeV{ .buffer = ar_buf });
    me.encodeDownMatmul(enc, args, MeV{ .buffer = ar_buf }, MeV{ .buffer = dd_buf }, MeV{ .buffer = pk_buf }, MeV{ .buffer = sd_buf });
    me.encodeRotOutCombine(enc, args, MeV{ .buffer = sd_buf }, MeV{ .buffer = dd_buf }, MeV{ .buffer = pk_buf }, MeV{ .buffer = wt_buf }, MeV{ .buffer = sh_buf }, MeV{ .buffer = ss_buf }, MeV{ .buffer = got_out });
    try commands.submit();
    try storage.drain();

    var max_diff: f32 = 0.0;
    var max_mag: f32 = 0.0;
    const rb = ref_out.contents()[0 .. rows * h * 2];
    const gb = got_out.contents()[0 .. rows * h * 2];
    for (0..rows * h) |i| {
        const rv: f32 = @bitCast(@as(u32, std.mem.readInt(u16, rb[2 * i ..][0..2], .little)) << 16);
        const gv: f32 = @bitCast(@as(u32, std.mem.readInt(u16, gb[2 * i ..][0..2], .little)) << 16);
        max_mag = @max(max_mag, @abs(rv));
        max_diff = @max(max_diff, @abs(rv - gv));
    }
    std.debug.print("selftest[moe-exl3-fused-vs-route32 halves={d}]: max_mag={d:.4} max_abs_diff={d:.6}\n", .{ halves, max_mag, max_diff });
    if (max_diff > 0.02) return error.MoeExl3ParityFailed;
}
