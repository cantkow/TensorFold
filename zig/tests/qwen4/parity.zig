//! Parity verification for fused Qwen4 EXL3 MoE (TG fallback and Metal 4 NAX) against reference EXL3 route32.
const std = @import("std");
const M = @import("metal");
const tf = @import("tensorfold");
const F = @import("qwen4").family;

const B = F.metal_storage.Backend(M);

const Exl3Args = extern struct {
    rows: u32,
    hidden: u32,
    num_experts: u32,
    top_k: u32,
    moe_inter: u32,
    has_shared: u32,
};

const NaxArgs = extern struct {
    rows: u32,
    hidden: u32,
    num_experts: u32,
    top_k: u32,
    moe_inter: u32,
    use_buckets: u32,
};

pub fn verifyMoeExl3Parity(a: std.mem.Allocator) !void {
    try verifyMoeExl3ParityWidth(a, 8, false);
    try verifyMoeExl3ParityWidth(a, 16, false);
    try verifyMoeExl3ParityWidth(a, 8, true);
    try verifyMoeExl3ParityWidth(a, 16, true);
}

fn verifyMoeExl3ParityWidth(a: std.mem.Allocator, halves: u16, use_nax: bool) !void {
    const Exl3 = tf.exl3_projection;
    const Hc = F.metal_hc.Kernels(M);
    const pool = M.objc.Pool.push();
    defer pool.pop();
    const device = try M.Device.init();
    defer device.deinit();
    if (use_nax and !device.tensorUnits()) return;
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
    const me_lib = try M.Library.fromSource(device, F.metal_exl3.source, M.CompileOptions.mlx());
    defer me_lib.deinit();
    var rot_gu_in = try M.Pipeline.init(device, me_lib, "qwen4_moe_exl3_rot_gu_in", false);
    defer rot_gu_in.deinit();
    var gu_matmul = try M.Pipeline.init(device, me_lib, "qwen4_moe_exl3_gu_matmul", false);
    defer gu_matmul.deinit();
    var swiglu_rot_in = try M.Pipeline.init(device, me_lib, "qwen4_moe_exl3_swiglu_rot_in", false);
    defer swiglu_rot_in.deinit();
    var down_matmul = try M.Pipeline.init(device, me_lib, "qwen4_moe_exl3_down_matmul", false);
    defer down_matmul.deinit();
    var rot_out_combine = try M.Pipeline.init(device, me_lib, "qwen4_moe_exl3_rot_out_combine", false);
    defer rot_out_combine.deinit();

    var nax_bucket: ?M.Pipeline = null;
    var nax_gu: ?M.Pipeline = null;
    var nax_dn: ?M.Pipeline = null;
    defer {
        if (nax_dn) |p| p.deinit();
        if (nax_gu) |p| p.deinit();
        if (nax_bucket) |p| p.deinit();
    }
    if (use_nax) {
        const nlib = try M.Library.fromSource(device, F.metal_exl3.nax_source, M.CompileOptions.mlx());
        defer nlib.deinit();
        nax_bucket = try M.Pipeline.init(device, nlib, "qwen4_moe_exl3_bucket", false);
        nax_gu = try M.Pipeline.init(device, nlib, if (halves == 16) "qwen4_moe_exl3_nax_gu_m8_mul1_8bpw" else "qwen4_moe_exl3_nax_gu_m8_mul1", false);
        nax_dn = try M.Pipeline.init(device, nlib, if (halves == 16) "qwen4_moe_exl3_nax_down_m8_mul1_8bpw" else "qwen4_moe_exl3_nax_down_m8_mul1", false);
    }

    var hc = try Hc.load(a, device, .{ .hidden = 2048, .streams = 4 });
    defer hc.deinit();

    const rows: usize = 8;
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

    const tile_b: usize = @as(usize, halves) * 16;
    const t_gu = (h / 16) * (inter / 16) * tile_b;
    const t_dn = (inter / 16) * (h / 16) * tile_b;
    const one_gu = t_gu + h * 2 + inter * 2;
    const one_dn = t_dn + inter * 2 + h * 2;
    const slab_ref_bytes = try a.alloc(u8, ne * (2 * one_gu + one_dn));
    defer a.free(slab_ref_bytes);
    const slab_repack_bytes = try a.alloc(u8, ne * (2 * one_gu + one_dn));
    defer a.free(slab_repack_bytes);
    @memset(slab_ref_bytes, 0);
    @memset(slab_repack_bytes, 0);
    var off: usize = 0;
    var g_meta: [ne]Exl3.Matrix = undefined;
    var u_meta: [ne]Exl3.Matrix = undefined;
    var d_meta: [ne]Exl3.Matrix = undefined;
    const slab_ref = try storage.allocate(slab_ref_bytes.len);
    defer storage.release(slab_ref);
    const slab_repack = try storage.allocate(slab_repack_bytes.len);
    defer storage.release(slab_repack);

    var g_descs_repack: [ne]Exl3.ExpertDescriptor = undefined;
    var u_descs_repack: [ne]Exl3.ExpertDescriptor = undefined;
    var d_descs_repack: [ne]Exl3.ExpertDescriptor = undefined;

    for (0..ne) |e| {
        inline for (.{
            .{ &g_meta, &g_descs_repack, h, inter, t_gu, 100 },
            .{ &u_meta, &u_descs_repack, h, inter, t_gu, 200 },
            .{ &d_meta, &d_descs_repack, inter, h, t_dn, 300 },
        }) |spec| {
            const arr = spec[0];
            const darr = spec[1];
            const kk: usize = spec[2];
            const nn: usize = spec[3];
            const tb: usize = spec[4];
            const base_seed: u64 = spec[5] + e * 13;
            const t_b = try Mk.randBytes(a, tb, base_seed);
            defer a.free(t_b);
            const su_b = try Mk.randF16(a, kk, base_seed + 1, 0.25);
            defer a.free(su_b);
            const sv_b = try Mk.randF16(a, nn, base_seed + 2, 0.25);
            defer a.free(sv_b);
            const t_off = off;
            @memcpy(slab_ref_bytes[off..][0..tb], t_b);
            const k_tiles = kk / 16;
            const n_tiles = nn / 16;
            const pair_b = tile_b * 2;
            const n_pairs = n_tiles / 2;
            const src_ks = n_tiles * tile_b;
            const dst_ns = k_tiles * pair_b;
            for (0..k_tiles) |kt| {
                const src_row = kt * src_ks;
                for (0..n_pairs) |np| {
                    @memcpy(slab_repack_bytes[t_off + np * dst_ns + kt * pair_b ..][0..pair_b], t_b[src_row + np * pair_b ..][0..pair_b]);
                }
            }
            off += tb;
            const su_off = off;
            @memcpy(slab_ref_bytes[off..][0 .. kk * 2], su_b);
            @memcpy(slab_repack_bytes[off..][0 .. kk * 2], su_b);
            off += kk * 2;
            const sv_off = off;
            @memcpy(slab_ref_bytes[off..][0 .. nn * 2], sv_b);
            @memcpy(slab_repack_bytes[off..][0 .. nn * 2], sv_b);
            off += nn * 2;
            arr[e] = .{
                .trellis = .{ .buffer = slab_ref, .offset = t_off },
                .suh = .{ .buffer = slab_ref, .offset = su_off },
                .svh = .{ .buffer = slab_ref, .offset = sv_off },
                .k = kk,
                .n = nn,
                .width = .{ .halves = halves },
                .codebook = .mul1,
                .suh_format = .f16,
                .svh_format = .f16,
            };
            var rep_m = arr[e];
            rep_m.trellis = .{ .buffer = slab_repack, .offset = t_off };
            rep_m.suh = .{ .buffer = slab_repack, .offset = su_off };
            rep_m.svh = .{ .buffer = slab_repack, .offset = sv_off };
            var desc = try Exl3.descriptor(rep_m);
            desc.tile_k_stride = @intCast(pair_b);
            desc.tile_n_stride = @intCast(dst_ns);
            desc.reserved = 1;
            darr[e] = desc;
        }
    }
    try storage.write(slab_ref, 0, slab_ref_bytes);
    try storage.write(slab_repack, 0, slab_repack_bytes);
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

    const dg_rep_buf = try storage.upload(std.mem.sliceAsBytes(&g_descs_repack));
    defer storage.release(dg_rep_buf);
    const du_rep_buf = try storage.upload(std.mem.sliceAsBytes(&u_descs_repack));
    defer storage.release(du_rep_buf);
    const dd_rep_buf = try storage.upload(std.mem.sliceAsBytes(&d_descs_repack));
    defer storage.release(dd_rep_buf);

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
    const buckets_buf = try storage.allocate(pairs * 16);
    defer storage.release(buckets_buf);
    const bpairs_buf = try storage.allocate(pairs * 4);
    defer storage.release(bpairs_buf);
    const bcount_buf = try storage.allocate(16);
    defer storage.release(bcount_buf);

    const args: Exl3Args = .{ .rows = rows, .hidden = h, .num_experts = ne, .top_k = topk, .moe_inter = inter, .has_shared = 1 };
    const nargs: NaxArgs = .{ .rows = rows, .hidden = h, .num_experts = ne, .top_k = topk, .moe_inter = inter, .use_buckets = 1 };
    const mix_args: F.metal_experts.Mix = .{
        .width = h,
        .rows = rows,
        .experts = pairs * h,
        .weights = pairs,
        .shared = rows * h,
        .gate = rows,
        .out = rows * h,
    };

    try commands.begin();
    const enc = try commands.encoder();
    enc.useResource(slab_ref, M.ResourceUsage.read);
    enc.useResource(slab_repack, M.ResourceUsage.read);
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

    const dg_use = if (use_nax) dg_rep_buf else dg_buf;
    const du_use = if (use_nax) du_rep_buf else du_buf;
    const dd_use = if (use_nax) dd_rep_buf else dd_buf;
    enc.setPipeline(rot_gu_in);
    enc.setBuffer(x_buf, 0, 0);
    enc.setBuffer(dg_use, 0, 1);
    enc.setBuffer(du_use, 0, 2);
    enc.setBuffer(pk_buf, 0, 3);
    enc.setBuffer(x_rg, 0, 4);
    enc.setBuffer(x_ru, 0, 5);
    enc.setBytes(std.mem.asBytes(&args), 6);
    enc.dispatchGroups(.{ .width = h / 128, .height = pairs, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
    if (use_nax) {
        enc.setPipeline(nax_bucket.?);
        enc.setBuffer(pk_buf, 0, 0);
        enc.setBuffer(buckets_buf, 0, 1);
        enc.setBuffer(bpairs_buf, 0, 2);
        enc.setBuffer(bcount_buf, 0, 3);
        enc.setBytes(std.mem.asBytes(&nargs), 4);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }
    enc.barrier();

    if (use_nax) {
        enc.setPipeline(nax_gu.?);
        enc.setBuffer(x_rg, 0, 0);
        enc.setBuffer(x_ru, 0, 1);
        enc.setBuffer(dg_use, 0, 2);
        enc.setBuffer(du_use, 0, 3);
        enc.setBuffer(pk_buf, 0, 4);
        enc.setBuffer(buckets_buf, 0, 5);
        enc.setBuffer(bpairs_buf, 0, 6);
        enc.setBuffer(bcount_buf, 0, 7);
        enc.setBuffer(sg_buf, 0, 8);
        enc.setBuffer(su_buf, 0, 9);
        enc.setBytes(std.mem.asBytes(&nargs), 10);
        enc.dispatchGroups(.{ .width = inter / 32, .height = pairs, .depth = 2 }, .{ .width = 256, .height = 1, .depth = 1 });
    } else {
        enc.setPipeline(gu_matmul);
        enc.setBuffer(x_rg, 0, 0);
        enc.setBuffer(x_ru, 0, 1);
        enc.setBuffer(dg_use, 0, 2);
        enc.setBuffer(du_use, 0, 3);
        enc.setBuffer(pk_buf, 0, 4);
        enc.setBuffer(sg_buf, 0, 5);
        enc.setBuffer(su_buf, 0, 6);
        enc.setBytes(std.mem.asBytes(&args), 7);
        enc.dispatchGroups(.{ .width = inter / 32, .height = pairs, .depth = 2 }, .{ .width = 256, .height = 1, .depth = 1 });
    }
    enc.barrier();

    enc.setPipeline(swiglu_rot_in);
    enc.setBuffer(sg_buf, 0, 0);
    enc.setBuffer(su_buf, 0, 1);
    enc.setBuffer(dg_use, 0, 2);
    enc.setBuffer(du_use, 0, 3);
    enc.setBuffer(dd_use, 0, 4);
    enc.setBuffer(pk_buf, 0, 5);
    enc.setBuffer(ar_buf, 0, 6);
    enc.setBytes(std.mem.asBytes(&args), 7);
    enc.dispatchGroups(.{ .width = inter / 128, .height = pairs, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
    enc.barrier();

    if (use_nax) {
        enc.setPipeline(nax_dn.?);
        enc.setBuffer(ar_buf, 0, 0);
        enc.setBuffer(dd_use, 0, 1);
        enc.setBuffer(pk_buf, 0, 2);
        enc.setBuffer(buckets_buf, 0, 3);
        enc.setBuffer(bpairs_buf, 0, 4);
        enc.setBuffer(bcount_buf, 0, 5);
        enc.setBuffer(sd_buf, 0, 6);
        enc.setBytes(std.mem.asBytes(&nargs), 7);
        enc.dispatchGroups(.{ .width = h / 32, .height = pairs, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    } else {
        enc.setPipeline(down_matmul);
        enc.setBuffer(ar_buf, 0, 0);
        enc.setBuffer(dd_use, 0, 1);
        enc.setBuffer(pk_buf, 0, 2);
        enc.setBuffer(sd_buf, 0, 3);
        enc.setBytes(std.mem.asBytes(&args), 4);
        enc.dispatchGroups(.{ .width = h / 32, .height = pairs, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    }
    enc.barrier();

    enc.setPipeline(rot_out_combine);
    enc.setBuffer(sd_buf, 0, 0);
    enc.setBuffer(dd_use, 0, 1);
    enc.setBuffer(pk_buf, 0, 2);
    enc.setBuffer(wt_buf, 0, 3);
    enc.setBuffer(sh_buf, 0, 4);
    enc.setBuffer(ss_buf, 0, 5);
    enc.setBuffer(got_out, 0, 6);
    enc.setBytes(std.mem.asBytes(&args), 7);
    enc.dispatchGroups(.{ .width = h / 128, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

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
    const mode_s: []const u8 = if (use_nax) "nax-m8" else "tg-fallback";
    std.debug.print("selftest[moe-exl3-{s}-vs-route32 halves={d}]: max_mag={d:.4} max_abs_diff={d:.6}\n", .{ mode_s, halves, max_mag, max_diff });
    if (max_diff > 0.02) return error.MoeExl3ParityFailed;
}
