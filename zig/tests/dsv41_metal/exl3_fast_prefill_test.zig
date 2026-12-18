//! DeepSeek-V4.1 EXL3 prompt_layer deq+NAX prefill parity against the exact TwoSum layer.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const fixture = @import("fixture.zig");
const fast = @import("exl3_fast_test.zig");

const testing = std.testing;
const maxRelBf16 = fast.maxRelBf16;
const maxRelF32 = fast.maxRelF32;

test "dsv41 metal exl3 fast: prompt_layer deq+NAX prefill (rows=600) matches exact TwoSum" {
    const a = testing.allocator;
    var c = fixture.config();
    c.format = .exl3;
    const rows: u32 = 600;
    const limit: u32 = 2048;
    const p0: u32 = 1024;
    const r = try fixture.Rig.initWith(a, testing.io, c, limit, 73);
    defer r.deinit();

    var p_nax = try pkg.pipelines.Pipelines.loadWith(a, r.device, &r.c, .{ .exl3_fast = true });
    defer p_nax.deinit();

    const w = &r.layers[1];
    const m = &w.x3.?.m;
    var mats: std.ArrayList(pkg.exl3_lane.Matrix) = .empty;
    defer mats.deinit(a);
    try mats.appendSlice(a, &.{ m.wq_a, m.wkv, m.wq_b, m.wo_b, m.shared[0], m.shared[1], m.shared[2] });
    for (m.wo_a) |o| if (o) |x| try mats.append(a, x);
    if (m.comp_wkv) |x| try mats.append(a, x);
    if (m.comp_wgate) |x| try mats.append(a, x);
    if (m.ix_wk) |x| try mats.append(a, x);
    if (m.ix_wq_b) |x| try mats.append(a, x);
    try p_nax.x3.?.prepareNaxMatrices(a, testing.io, r.device, r.queue, mats.items);

    var s = try pkg.prompt_scratch.Scratch.init(r.device, &r.c, rows, 64, limit);
    defer s.deinit();
    try s.writeRows(&r.c, p0, rows, limit);
    const H = r.c.hidden;
    var io_bufs: [4]mtl.Buffer = undefined;
    const sizes = [4]usize{ rows * 8 * H, rows * 8 * H, rows * 16, rows * 16 };
    for (&io_bufs, sizes) |*b, n| b.* = try r.device.buffer(n, mtl.ResourceOptions.shared);
    defer for (&io_bufs) |*b| b.deinit();

    var rng = std.Random.DefaultPrng.init(0xD541_DE01);
    for (io_bufs[0].slice(u16, rows * 4 * H)) |*v| {
        const f: f32 = (rng.random().float(f32) - 0.5) * 2.0;
        v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
    }
    for (io_bufs[2].slice(f32, rows * 4)) |*v| v.* = 0.25;
    const x_in = try a.dupe(u16, io_bufs[0].slice(u16, rows * 4 * H));
    defer a.free(x_in);
    const pre_in = try a.dupe(f32, io_bufs[2].slice(f32, rows * 4));
    defer a.free(pre_in);
    const io_ref: pkg.prompt_layer.Io = .{
        .x = .{ .buf = io_bufs[0] },
        .pre = .{ .buf = io_bufs[2] },
        .x_out = .{ .buf = io_bufs[1] },
        .pre_out = .{ .buf = io_bufs[3] },
    };

    // Direct per-kernel parity checks against exact TwoSum (isolated from discrete router/top-k tie flips).
    const test_x = try r.device.buffer(rows * 2048 * 2, mtl.ResourceOptions.shared);
    defer test_x.deinit();
    const out_a = try r.device.buffer(rows * 2048 * 4, mtl.ResourceOptions.shared);
    defer out_a.deinit();
    const out_b = try r.device.buffer(rows * 2048 * 4, mtl.ResourceOptions.shared);
    defer out_b.deinit();
    for (test_x.slice(u16, rows * 2048)) |*v| {
        const f: f32 = (rng.random().float(f32) - 0.5) * 2.0;
        v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
    }
    const np = &p_nax.x3.?.nax.?;
    for ([_]struct { name: []const u8, mat: pkg.exl3_lane.Matrix, f32o: bool }{
        .{ .name = "wq_a", .mat = m.wq_a, .f32o = false },
        .{ .name = "wkv", .mat = m.wkv, .f32o = false },
        .{ .name = "wq_b", .mat = m.wq_b, .f32o = false },
        .{ .name = "wo_b", .mat = m.wo_b, .f32o = false },
        .{ .name = "comp_wkv_f32", .mat = m.comp_wkv.?, .f32o = true },
    }) |tc| {
        const kind = pkg.exl3_lane.x3_nax.FastKind.from(tc.mat.codebook, tc.mat.width.halves) orelse continue;
        {
            const pass = fixture.Pass.begin(r.queue);
            try pkg.exl3_lane.proj(&r.p.x3.?, pass.e, tc.mat, .{ .buf = test_x }, .{ .buf = out_a }, rows, tc.f32o, s.x3);
            try pass.finish();
        }
        {
            const pass = fixture.Pass.begin(r.queue);
            try np.encodeDeqProj(pass.e, tc.mat, kind, .{ .buffer = test_x }, .{ .buffer = out_b }, .{ .buffer = s.x3.buf, .offset = s.x3.off }, rows, tc.f32o);
            try pass.finish();
        }
        const n_el = rows * tc.mat.n;
        const rel = if (tc.f32o) maxRelF32(out_b.slice(f32, n_el), out_a.slice(f32, n_el)) else maxRelBf16(out_b.slice(u16, n_el), out_a.slice(u16, n_el));
        std.debug.print("PASS dsv41 metal deq+NAX {s} ({s}, rows={d}): rel={e:.2}\n", .{ tc.name, @tagName(kind), rows, rel });
        try testing.expect(rel < 2e-2);
    }

    // Direct test on ALL FastKinds (mul1 & mcg, halves 6,7,8,10,12,16) + proj_rope + woa_actq + gateUp!
    const all_deq = [_]struct { book: pkg.exl3_fixture.Book, halves: u16 }{
        .{ .book = .mul1, .halves = 6 }, .{ .book = .mcg, .halves = 6 },
        .{ .book = .mul1, .halves = 7 }, .{ .book = .mul1, .halves = 8 },
        .{ .book = .mcg, .halves = 8 },  .{ .book = .mul1, .halves = 10 },
        .{ .book = .mcg, .halves = 10 }, .{ .book = .mul1, .halves = 12 },
        .{ .book = .mcg, .halves = 12 }, .{ .book = .mul1, .halves = 16 },
        .{ .book = .mcg, .halves = 16 },
    };
    for (all_deq) |dk| {
        const g_k: usize = 256;
        const g_n: usize = 256;
        const tr_bytes = (g_k / 16) * (g_n / 16) * 16 * @as(usize, dk.halves);
        const tr_b = try r.device.buffer(tr_bytes, mtl.ResourceOptions.shared);
        defer tr_b.deinit();
        const su_b = try r.device.buffer(g_k * 2, mtl.ResourceOptions.shared);
        defer su_b.deinit();
        const sv_b = try r.device.buffer(g_n * 2, mtl.ResourceOptions.shared);
        defer sv_b.deinit();
        pkg.exl3_fixture.draw(.words, g_k, tr_b.contents()[0..tr_bytes], rng.random());
        pkg.exl3_fixture.draw(.su, g_k, su_b.contents()[0 .. g_k * 2], rng.random());
        pkg.exl3_fixture.draw(.sv, g_k, sv_b.contents()[0 .. g_n * 2], rng.random());
        const mat: pkg.exl3_lane.Matrix = .{
            .trellis = .{ .buffer = tr_b },
            .suh = .{ .buffer = su_b },
            .svh = .{ .buffer = sv_b },
            .k = g_k,
            .n = g_n,
            .width = .{ .halves = dk.halves },
            .codebook = dk.book,
        };
        const kind = pkg.exl3_lane.x3_nax.FastKind.from(dk.book, dk.halves).?;
        {
            const pass = fixture.Pass.begin(r.queue);
            try pkg.exl3_lane.proj(&r.p.x3.?, pass.e, mat, .{ .buf = test_x }, .{ .buf = out_a }, rows, false, s.x3);
            try pass.finish();
        }
        {
            const pass = fixture.Pass.begin(r.queue);
            try np.encodeDeqProj(pass.e, mat, kind, .{ .buffer = test_x }, .{ .buffer = out_b }, .{ .buffer = s.x3.buf, .offset = s.x3.off }, rows, false);
            try pass.finish();
        }
        const rel = maxRelBf16(out_b.slice(u16, rows * g_n), out_a.slice(u16, rows * g_n));
        std.debug.print("PASS dsv41 metal deq+NAX kind={s} (rows={d}): rel={e:.2}\n", .{ @tagName(kind), rows, rel });
        try testing.expect(rel < 2e-2);
    }

    // Direct parity check of bf_gemm_rope, tryOutputDeqNax, tryGateUpDeqNax, and hc_mix_sgmm!
    {
        const mat_r = m.wq_b; // mul1_8 in fixture
        const pass1 = fixture.Pass.begin(r.queue);
        try pkg.exl3_lane.proj(&r.p.x3.?, pass1.e, mat_r, .{ .buf = test_x }, .{ .buf = out_a }, rows, false, s.x3);
        try pkg.pipelines.glue.rope(&r.p.glue, pass1.e, .{ .buf = out_a }, .{ .buf = out_a }, s.metaAt(s.rec.pos), .{ .buf = r.tables.of(.compressed) }, rows, r.c.heads, r.c.head_dim, @intCast(r.tables.positions));
        try pass1.finish();
        const pass2 = fixture.Pass.begin(r.queue);
        const ran = try pkg.exl3_lane.tryProjRopeNax(&p_nax.x3.?.fast.?, np, &p_nax.x3.?.nax_map, pass2.e, mat_r, .{ .buf = test_x }, .{ .buf = out_b }, s.metaAt(s.rec.pos), .{ .buf = r.tables.of(.compressed) }, rows, r.c.head_dim, @intCast(r.tables.positions), s.x3);
        try testing.expect(ran);
        try pass2.finish();
        const rel = maxRelBf16(out_b.slice(u16, rows * mat_r.n), out_a.slice(u16, rows * mat_r.n));
        std.debug.print("PASS dsv41 metal deq+NAX proj_rope (rows={d}): rel={e:.2}\n", .{ rows, rel });
        try testing.expect(rel < 2e-2);
    }
    {
        const pass1 = fixture.Pass.begin(r.queue);
        try pkg.exl3_lane.gateUp(&r.p.x3.?, pass1.e, m.shared[0], m.shared[2], .{ .buf = test_x }, .{ .buf = out_a }, .{ .buf = out_b }, rows, r.c.swiglu_limit, s.x3);
        try pass1.finish();
        const ref_gu = try a.dupe(u16, out_b.slice(u16, rows * m.shared[0].n));
        defer a.free(ref_gu);
        const pass2 = fixture.Pass.begin(r.queue);
        try pkg.exl3_lane.gateUp(&p_nax.x3.?, pass2.e, m.shared[0], m.shared[2], .{ .buf = test_x }, .{ .buf = out_a }, .{ .buf = out_b }, rows, r.c.swiglu_limit, s.x3);
        try pass2.finish();
        const rel = maxRelBf16(out_b.slice(u16, rows * m.shared[0].n), ref_gu);
        std.debug.print("PASS dsv41 metal deq+NAX gateUp (rows={d}): rel={e:.2}\n", .{ rows, rel });
        try testing.expect(rel < 2e-2);
    }
    // Check prompt_layer stages up to .out (attention output, before discrete MoE router top-k flip)!
    const w0 = &r.layers[0];
    {
        fixture.fillPast(&r.c, &r.slot, p0, 11);
        const px: pkg.prompt_layer.Px = .{ .c = &r.c, .p = &r.p, .s = &s, .slot = &r.slot, .tables = &r.tables, .a = p0, .b = p0 + rows, .stop = .out };
        const pass = fixture.Pass.begin(r.queue);
        pkg.prompt_layer.encode(&px, pass.e, w0, io_ref, .{ .k = p0, .o = p0 }) catch |e| if (e != error.Stopped) return e;
        try pass.finish();
    }
    const ref_aout = try a.dupe(u16, s.buf.slice(u16, s.aout.off / 2 + rows * H)[s.aout.off / 2 ..]);
    defer a.free(ref_aout);
    const ref_q = try a.dupe(u16, s.buf.slice(u16, s.qrope.off / 2 + rows * r.c.heads * r.c.head_dim)[s.qrope.off / 2 ..]);
    defer a.free(ref_q);
    {
        fixture.fillPast(&r.c, &r.slot, p0, 11);
        @memcpy(io_bufs[0].slice(u16, rows * 4 * H), x_in);
        @memcpy(io_bufs[2].slice(f32, rows * 4), pre_in);
        const px: pkg.prompt_layer.Px = .{ .c = &r.c, .p = &p_nax, .s = &s, .slot = &r.slot, .tables = &r.tables, .a = p0, .b = p0 + rows, .stop = .out };
        const pass = fixture.Pass.begin(r.queue);
        pkg.prompt_layer.encode(&px, pass.e, w0, io_ref, .{ .k = p0, .o = p0 }) catch |e| if (e != error.Stopped) return e;
        try pass.finish();
    }
    const got_aout = s.buf.slice(u16, s.aout.off / 2 + rows * H)[s.aout.off / 2 ..];
    const got_q = s.buf.slice(u16, s.qrope.off / 2 + rows * r.c.heads * r.c.head_dim)[s.qrope.off / 2 ..];
    const err_q = maxRelBf16(got_q, ref_q);
    const err_out = maxRelBf16(got_aout, ref_aout);
    std.debug.print("PASS dsv41 metal exl3 fast prompt_layer deq+NAX (rows={d}): q rel={e:.2}, aout rel={e:.2}\n", .{ rows, err_q, err_out });
    try testing.expect(err_q < 2e-2);
    try testing.expect(err_out < 2e-2);
}
