//! Host refusal, Metal 3.2 vs Metal 4 NAX parity, boundary tap capture, and DFlash2 GPU tests.
const std = @import("std");
const mtl = @import("metal");
const gl = @import("glm_loop");
const metallib_mod = @import("glm_loop_metallib");

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((bits >> 16) | 0x0040);
    return @truncate((bits +% (0x7FFF + ((bits >> 16) & 1))) >> 16);
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn fillBf16(buf: mtl.Buffer, count: usize, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const s = buf.slice(u16, count);
    for (s) |*dst| dst.* = f32ToBf16((rng.float(f32) - 0.5) * 2.0 * scale);
}

fn fillConstBf16(buf: mtl.Buffer, count: usize, val: f32) void {
    @memset(buf.slice(u16, count), f32ToBf16(val));
}

test "glm_loop dflash2: host refusal rejects malformed dims, modes, and OOB buffers with zero dispatches" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const os = mtl.objc.osVersion();
    const lib = try mtl.Library.fromBytes(device, mtl.selectMetallib(metallib_mod, os.major, os.minor, device.tensorUnits()));
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    var p = try gl.dflash2_kernels.Pipelines.load(device, lib);
    defer p.deinit();

    const queue = try device.queue();
    defer queue.deinit();
    const tiny = try device.buffer(256, mtl.ResourceOptions.shared);
    defer tiny.deinit();
    const ref = gl.weights.Ref{ .buf = tiny, .off = 0 };

    // TapStore boundary validation refusals.
    try t.expectError(error.UnsupportedGlmLoopDFlash2, gl.dflash2_taps.TapStore.init(device, 106, 64, 16, 1, &.{}));
    try t.expectError(error.UnsupportedGlmLoopDFlash2, gl.dflash2_taps.TapStore.init(device, 106, 64, 16, 1, &.{ 82, 82 }));
    try t.expectError(error.UnsupportedGlmLoopDFlash2, gl.dflash2_taps.TapStore.init(device, 106, 64, 16, 1, &.{ 88, 82 }));
    try t.expectError(error.UnsupportedGlmLoopDFlash2, gl.dflash2_taps.TapStore.init(device, 106, 64, 16, 1, &.{107}));

    const cb = queue.commandBufferUnretained();
    const enc = cb.compute(.serial);
    defer enc.end();

    // Rms & Conv refusals.
    try t.expectError(error.InvalidDispatchDims, p.encodeRms(enc, ref, ref, ref, 0, 64, 1e-5));
    try t.expectError(error.InvalidDispatchDims, p.encodeRms(enc, ref, ref, ref, 1, 64, 0.0));
    try t.expectError(error.BufferOutOfBounds, p.encodeRms(enc, ref, ref, ref, 8, 64, 1e-5));
    try t.expectError(error.InvalidDispatchDims, p.encodeConv(enc, ref, ref, ref, ref, .{ .rows = 0, .width = 64, .block = 8, .groups = 4, .side = 0, .taps = 2, .add_res = 0 }));
    try t.expectError(error.InvalidDispatchDims, p.encodeConv(enc, ref, ref, ref, ref, .{ .rows = 8, .width = 64, .block = 8, .groups = 4, .side = 2, .taps = 2, .add_res = 0 }));
    try t.expectError(error.InvalidDispatchDims, p.encodeConv(enc, ref, ref, ref, ref, .{ .rows = 8, .width = 64, .block = 8, .groups = 4, .side = 0, .taps = 5, .add_res = 0 }));
    try t.expectError(error.BufferOutOfBounds, p.encodeConv(enc, ref, ref, ref, ref, .{ .rows = 8, .width = 64, .block = 8, .groups = 4, .side = 0, .taps = 2, .add_res = 0 }));
    try t.expectError(error.InvalidDispatchDims, p.encodeConvAddRms(enc, ref, ref, ref, ref, ref, ref, .{ .rows = 1, .width = 64, .block = 8, .groups = 4, .side = 1, .taps = 2, .skip_row0 = 1, .eps = 1e-5 }));
    try t.expectError(error.InvalidDispatchDims, p.encodeConvAddRms(enc, ref, ref, ref, ref, ref, ref, .{ .rows = 8, .width = 64, .block = 8, .groups = 4, .side = 1, .taps = 2, .skip_row0 = 0, .eps = 0.0 }));
    try t.expectError(error.BufferOutOfBounds, p.encodeConvAddRms(enc, ref, ref, ref, ref, ref, ref, .{ .rows = 8, .width = 64, .block = 8, .groups = 4, .side = 1, .taps = 2, .skip_row0 = 0, .eps = 1e-5 }));

    // QK-RoPE refusals.
    try t.expectError(error.InvalidDispatchDims, p.encodeQkRopeKv(enc, ref, ref, ref, ref, ref, tiny, tiny, tiny, .{ .rows = 1, .heads = 4, .kv_heads = 2, .head_dim = 96, .pos0 = 0, .ring = 16, .mode = 1, .eps = 1e-5 }));
    try t.expectError(error.InvalidDispatchDims, p.encodeQkRopeKv(enc, ref, ref, ref, ref, ref, tiny, tiny, tiny, .{ .rows = 1, .heads = 4, .kv_heads = 2, .head_dim = 64, .pos0 = 0, .ring = 16, .mode = 2, .eps = 1e-5 }));
    try t.expectError(error.InvalidDispatchDims, p.encodeQkRopeKv(enc, ref, ref, ref, ref, ref, tiny, tiny, tiny, .{ .rows = 1, .heads = 4, .kv_heads = 2, .head_dim = 64, .pos0 = 0, .ring = 16, .mode = 1, .eps = 0.0 }));
    try t.expectError(error.BufferOutOfBounds, p.encodeQkRopeKv(enc, ref, ref, ref, ref, ref, tiny, tiny, tiny, .{ .rows = 8, .heads = 4, .kv_heads = 2, .head_dim = 64, .pos0 = 0, .ring = 16, .mode = 1, .eps = 1e-5 }));

    // Attention refusals.
    try t.expectError(error.InvalidDispatchDims, p.encodeAttn(enc, ref, tiny, tiny, tiny, tiny, tiny, ref, .{ .rows = 8, .heads = 7, .kv_heads = 2, .head_dim = 64, .pos0 = 0, .hi = 8, .window = 16, .ring = 16, .floor = 0, .blocks = 1, .chunk = 256, .first = 0, .scale = 0.125 }));
    try t.expectError(error.InvalidDispatchDims, p.encodeAttn(enc, ref, tiny, tiny, tiny, tiny, tiny, ref, .{ .rows = 8, .heads = 4, .kv_heads = 2, .head_dim = 64, .pos0 = 0, .hi = 8, .window = 16, .ring = 16, .floor = 0, .blocks = 1, .chunk = 256, .first = 0, .scale = std.math.nan(f32) }));
    try t.expectError(error.BufferOutOfBounds, p.encodeAttn(enc, ref, tiny, tiny, tiny, tiny, tiny, ref, .{ .rows = 8, .heads = 4, .kv_heads = 2, .head_dim = 64, .pos0 = 0, .hi = 8, .window = 16, .ring = 16, .floor = 0, .blocks = 1, .chunk = 256, .first = 0, .scale = 0.125 }));

    // Linear / TopK / Walk refusals.
    try t.expectError(error.InvalidDispatchDims, p.encodeLinear(&k, enc, ref, ref, ref, 0, 64, 64, false));
    try t.expectError(error.BufferOutOfBounds, p.encodeLinear(&k, enc, ref, ref, ref, 8, 64, 64, false));
    try t.expectError(error.BufferOutOfBounds, p.encodeLinearF32(enc, ref, ref, ref, 8, 64, 64, false));
    try t.expectError(error.InvalidDispatchDims, p.encodeTopk(enc, tiny, tiny, tiny, tiny, tiny, .{ .rows = 1, .vocab = 64, .k = 0, .stride = 64, .chunks = 1 }));
    try t.expectError(error.InvalidDispatchDims, p.encodeTopk(enc, tiny, tiny, tiny, tiny, tiny, .{ .rows = 1, .vocab = 64, .k = 16, .stride = 32, .chunks = 1 }));
    try t.expectError(error.InvalidDispatchDims, p.encodeWalk(enc, tiny, tiny, tiny, ref, ref, tiny, tiny, .{ .slots = 7, .rank = 256, .top = 16, .vocab = 64, .anchor_tok = 0, .inv_t = 0.0 }));
    try t.expectError(error.BufferOutOfBounds, p.encodeWalk(enc, tiny, tiny, tiny, ref, ref, tiny, tiny, .{ .slots = 7, .rank = 256, .top = 16, .vocab = 64, .anchor_tok = 0, .inv_t = 1.0 }));
}

test "glm_loop dflash2: Metal 3.2 vs Metal 4 NAX linear parity and fused round vs separate absorb+block" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const os = mtl.objc.osVersion();
    const lib = try mtl.Library.fromBytes(device, mtl.selectMetallib(metallib_mod, os.major, os.minor, device.tensorUnits()));
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    var p = try gl.dflash2_kernels.Pipelines.load(device, lib);
    defer p.deinit();

    // 1) Metal 3.2 vs Metal 4 NAX BF16->BF16 and BF16->FP32 linear parity at block=8 and slots=7.
    const opt = mtl.ResourceOptions.shared;
    const rows: u32 = 8;
    const K: u32 = 256;
    const N: u32 = 2048;
    const x = try device.buffer(@as(usize, rows) * K * 2, opt);
    defer x.deinit();
    const w = try device.buffer(@as(usize, N) * K * 2, opt);
    defer w.deinit();
    const y_m3 = try device.buffer(@as(usize, rows) * N * 2, opt);
    defer y_m3.deinit();
    const y_m4 = try device.buffer(@as(usize, rows) * N * 2, opt);
    defer y_m4.deinit();
    const f_m3 = try device.buffer(@as(usize, rows) * N * 4, opt);
    defer f_m3.deinit();
    const f_m4 = try device.buffer(@as(usize, rows) * N * 4, opt);
    defer f_m4.deinit();
    fillBf16(x, @as(usize, rows) * K, 0xDF201, 0.5);
    fillBf16(w, @as(usize, N) * K, 0xDF202, 0.5);

    {
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        try p.encodeLinear(&k, enc, .{ .buf = x }, .{ .buf = w }, .{ .buf = y_m3 }, rows, K, N, false);
        try p.encodeLinear(&k, enc, .{ .buf = x }, .{ .buf = w }, .{ .buf = y_m4 }, rows, K, N, true);
        try p.encodeLinearF32(enc, .{ .buf = x }, .{ .buf = w }, .{ .buf = f_m3 }, rows, K, N, false);
        try p.encodeLinearF32(enc, .{ .buf = x }, .{ .buf = w }, .{ .buf = f_m4 }, rows, K, N, true);
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }

    var dot: f64 = 0;
    var n3: f64 = 0;
    var n4: f64 = 0;
    for (f_m3.slice(f32, @as(usize, rows) * N), f_m4.slice(f32, @as(usize, rows) * N)) |a, b| {
        dot += @as(f64, a) * @as(f64, b);
        n3 += @as(f64, a) * @as(f64, a);
        n4 += @as(f64, b) * @as(f64, b);
    }
    const cos = dot / (@sqrt(n3) * @sqrt(n4) + 1e-30);
    try t.expect(cos >= 0.99999);
    for (y_m3.slice(u16, @as(usize, rows) * N), y_m4.slice(u16, @as(usize, rows) * N)) |a, b| {
        try t.expect(@abs(bf16ToF32(a) - bf16ToF32(b)) <= 0.05);
    }

    // 1b) Fused gl_df2_conv_add_rms 0-byte bit-exact parity vs separate gl_df2_conv + gl_df2_rms_norm (skip_row0=0 and skip_row0=1).
    {
        const cr: u32 = 8;
        const cw: u32 = 512;
        const cg: u32 = 16;
        const ct: u32 = 2;
        const c_in = try device.buffer(@as(usize, cr) * cw * 2, opt);
        defer c_in.deinit();
        const c_dyn = try device.buffer(@as(usize, cr) * 2 * ct * cg * 2, opt);
        defer c_dyn.deinit();
        const c_base = try device.buffer(2 * @as(usize, ct) * cw * 2, opt);
        defer c_base.deinit();
        const c_nw = try device.buffer(@as(usize, cw) * 2, opt);
        defer c_nw.deinit();
        const c_res_ref = try device.buffer(@as(usize, cr) * cw * 2, opt);
        defer c_res_ref.deinit();
        const c_res_fus = try device.buffer(@as(usize, cr) * cw * 2, opt);
        defer c_res_fus.deinit();
        const c_xn_ref = try device.buffer(@as(usize, cr) * cw * 2, opt);
        defer c_xn_ref.deinit();
        const c_xn_fus = try device.buffer(@as(usize, cr) * cw * 2, opt);
        defer c_xn_fus.deinit();
        fillBf16(c_in, @as(usize, cr) * cw, 0xDF210, 0.4);
        fillBf16(c_dyn, @as(usize, cr) * 2 * ct * cg, 0xDF211, 0.3);
        fillBf16(c_base, 2 * @as(usize, ct) * cw, 0xDF212, 0.2);
        fillBf16(c_nw, cw, 0xDF213, 1.0);
        for ([_]u32{ 0, 1 }) |sk0| {
            fillBf16(c_res_ref, @as(usize, cr) * cw, 0xDF214 + sk0, 0.5);
            @memcpy(c_res_fus.contents()[0..c_res_fus.length()], c_res_ref.contents()[0..c_res_ref.length()]);
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.serial);
            try p.encodeConv(enc, .{ .buf = c_in }, .{ .buf = c_dyn }, .{ .buf = c_base }, .{ .buf = c_res_ref }, .{
                .rows = cr,
                .width = cw,
                .block = cr,
                .groups = cg,
                .side = 1,
                .taps = ct,
                .add_res = 1,
            });
            try p.encodeRms(enc, .{ .buf = c_res_ref, .off = @as(usize, sk0) * cw * 2 }, .{ .buf = c_nw }, .{ .buf = c_xn_ref }, cr - sk0, cw, 1e-5);
            try p.encodeConvAddRms(enc, .{ .buf = c_in }, .{ .buf = c_dyn }, .{ .buf = c_base }, .{ .buf = c_res_fus }, .{ .buf = c_nw }, .{ .buf = c_xn_fus }, .{
                .rows = cr,
                .width = cw,
                .block = cr,
                .groups = cg,
                .side = 1,
                .taps = ct,
                .skip_row0 = sk0,
                .eps = 1e-5,
            });
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            try t.expectEqualSlices(u8, c_res_ref.contents()[0..c_res_ref.length()], c_res_fus.contents()[0..c_res_fus.length()]);
            const xn_b = @as(usize, cr - sk0) * cw * 2;
            try t.expectEqualSlices(u8, c_xn_ref.contents()[0..xn_b], c_xn_fus.contents()[0..xn_b]);
        }
    }

    // 2) Synthetic 2-layer DFlash2 fused encodeRound vs separate absorbRows + encodeBlock bit-parity.
    const c = gl.dflash2_config.Config{
        .layers = 2,
        .heads = 4,
        .kv_heads = 2,
        .head_dim = 64,
        .hidden = 128,
        .intermediate = 256,
        .vocab = 512,
        .window = 16,
        .block = 8,
        .mask = 511,
        .rank = 64,
        .topk = 16,
        .group = 16,
        .conv = 2,
        .tap_count = 2,
        .boundaries = .{ 1, 2, 0, 0, 0, 0, 0, 0 },
        .full = .{ false, true, false, false, false, false, false, false },
        .theta = 10000.0,
        .eps = 1e-5,
    };

    const allocBuf = struct {
        fn make(dev: mtl.Device, elems: usize, seed: u64, scale: f32) !mtl.Buffer {
            const b = try dev.buffer(@max(elems * 2, 256), mtl.ResourceOptions.shared);
            fillBf16(b, elems, seed, scale);
            return b;
        }
        fn ones(dev: mtl.Device, elems: usize) !mtl.Buffer {
            const b = try dev.buffer(@max(elems * 2, 256), mtl.ResourceOptions.shared);
            fillConstBf16(b, elems, 1.0);
            return b;
        }
    };

    var owned: std.ArrayList(mtl.Buffer) = .empty;
    defer {
        for (owned.items) |b| b.deinit();
        owned.deinit(t.allocator);
    }
    const push = struct {
        fn f(a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer), b: mtl.Buffer) !gl.weights.Ref {
            try list.append(a, b);
            return .{ .buf = b, .off = 0 };
        }
        fn lin(a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer), b: mtl.Buffer) !gl.dflash2_weights.LinearW {
            return gl.dflash2_weights.LinearW.bf16(try f(a, list, b));
        }
    };

    const embed_ref = try push.f(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.vocab) * c.hidden, 10, 0.2));
    const lmh_ref = try push.f(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.vocab) * c.hidden, 11, 0.2));
    var dw: gl.dflash2_weights.Weights = .{
        .fc = try push.lin(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.hidden) * c.tapWidth(), 12, 0.1)),
        .hidden_norm = try push.f(t.allocator, &owned, try allocBuf.ones(device, c.hidden)),
        .norm = try push.f(t.allocator, &owned, try allocBuf.ones(device, c.hidden)),
        .hproj = try push.lin(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.rank) * c.hidden, 13, 0.1)),
        .pred_cb = try push.f(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.vocab) * c.rank, 14, 0.1)),
        .succ_cb = try push.f(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.vocab) * c.rank, 15, 0.1)),
    };
    for (0..c.layers) |li| {
        const s0: u64 = 100 + li * 20;
        dw.layers[li] = .{
            .in_norm = try push.f(t.allocator, &owned, try allocBuf.ones(device, c.hidden)),
            .post_norm = try push.f(t.allocator, &owned, try allocBuf.ones(device, c.hidden)),
            .q_norm = try push.f(t.allocator, &owned, try allocBuf.ones(device, c.head_dim)),
            .k_norm = try push.f(t.allocator, &owned, try allocBuf.ones(device, c.head_dim)),
            .q_proj = try push.lin(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.qWidth()) * c.hidden, s0 + 1, 0.1)),
            .k_proj = try push.lin(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.kvWidth()) * c.hidden, s0 + 2, 0.1)),
            .v_proj = try push.lin(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.kvWidth()) * c.hidden, s0 + 3, 0.1)),
            .o_proj = try push.lin(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.hidden) * c.qWidth(), s0 + 4, 0.1)),
            .gate_proj = try push.lin(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.intermediate) * c.hidden, s0 + 5, 0.1)),
            .up_proj = try push.lin(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.intermediate) * c.hidden, s0 + 6, 0.1)),
            .down_proj = try push.lin(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.hidden) * c.intermediate, s0 + 7, 0.1)),
            .attn_conv = .{
                .base = try push.f(t.allocator, &owned, try allocBuf.make(device, 2 * @as(usize, c.conv) * c.hidden, s0 + 8, 0.2)),
                .proj = try push.lin(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.dynWidth()) * c.hidden, s0 + 9, 0.1)),
            },
            .mlp_conv = .{
                .base = try push.f(t.allocator, &owned, try allocBuf.make(device, 2 * @as(usize, c.conv) * c.hidden, s0 + 10, 0.2)),
                .proj = try push.lin(t.allocator, &owned, try allocBuf.make(device, @as(usize, c.dynWidth()) * c.hidden, s0 + 11, 0.1)),
            },
        };
    }

    const inv_freq = try gl.dflash2_weights.buildInvFreqBuf(device, c.head_dim, c.theta);
    defer inv_freq.deinit();
    var sc = try gl.dflash2_forward.Scratch.init(device, &c, 64);
    defer sc.deinit();
    var lane_sep: gl.dflash2_forward.Lane = .{};
    defer lane_sep.deinit();
    try lane_sep.makeRings(device, &c, 64);
    var lane_fused: gl.dflash2_forward.Lane = .{};
    defer lane_fused.deinit();
    try lane_fused.makeRings(device, &c, 64);

    const taps_buf = try device.buffer(@as(usize, 6) * c.tapWidth() * 2, opt);
    defer taps_buf.deinit();
    fillBf16(taps_buf, @as(usize, 6) * c.tapWidth(), 0x7777, 0.3);

    const ctx = gl.dflash2_forward.RunCtx{
        .k = &k,
        .embed = embed_ref,
        .lm_head = .{ .w = lmh_ref, .out_dim = c.vocab, .in_dim = c.hidden },
        .config = &c,
        .weights = &dw,
        .inv_freq = inv_freq,
        .pipes = &p,
        .scratch = &sc,
        .max_ctx = 64,
        .allow_nax = false,
    };

    var seq_sep: [8]u32 = undefined;
    var seq_fused: [8]u32 = undefined;
    {
        const cb1 = queue.commandBufferUnretained();
        const e1 = cb1.compute(.serial);
        try gl.dflash2_forward.absorbRows(ctx, e1, &lane_sep, .{ .buf = taps_buf }, 0, 6);
        e1.end();
        cb1.commit();
        cb1.wait();
        try t.expect(cb1.failure() == null);
        const cb2 = queue.commandBufferUnretained();
        const e2 = cb2.compute(.serial);
        try gl.dflash2_forward.encodeBlock(ctx, e2, &lane_sep, 42, 6, 1.0);
        e2.end();
        cb2.commit();
        cb2.wait();
        try t.expect(cb2.failure() == null);
        @memcpy(&seq_sep, sc.seq.slice(u32, 8));
    }
    {
        const cb = queue.commandBufferUnretained();
        const e = cb.compute(.serial);
        try gl.dflash2_forward.encodeRound(ctx, e, &lane_fused, .{ .taps = .{ .buf = taps_buf }, .start = 0, .rows = 6 }, 42, 6, 1.0);
        e.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
        @memcpy(&seq_fused, sc.seq.slice(u32, 8));
    }
    try t.expectEqualSlices(u32, &seq_sep, &seq_fused);

    // 3) Coupled Gumbel-max sampling walk produces finite probabilities and valid tokens.
    var s_toks: [7]u32 = undefined;
    var s_probs: [7]f32 = undefined;
    try gl.dflash2_forward.sampleCoupledWalk(&c, &dw, &sc, 42, 7, 7, .{ .temperature = 0.8, .seed = 12345 }, &s_toks, &s_probs);
    for (s_toks, s_probs) |tok, pr| {
        try t.expect(tok < c.vocab);
        try t.expect(std.math.isFinite(pr) and pr >= 0.0 and pr <= 1.0);
    }
}

test "glm_loop dflash2: forward.runWithTaps captures post-enterRegion coda boundary and pre-final-norm residual" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const lib = try mtl.Library.fromBytes(device, metallib_mod.bytes);
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();

    // Scaled glm_loop geometry: prelude=1, loop=2, cycles=2, coda=1 -> eff=6 (regions at 1, 3, 5; final at 6).
    var c = gl.config.Config{
        .hidden = 64,
        .layers = 4,
        .vocab = 64,
        .eps = 1e-5,
        .dense_layers = 4,
        .dense_inter = 128,
        .experts = 4,
        .shared_experts = 0,
        .topk = 2,
        .moe_inter = 64,
        .heads = 4,
        .nope = 64,
        .rope = 64,
        .v_dim = 64,
        .q_lora = 64,
        .kv_lora = 64,
        .i_heads = 4,
        .i_dim = 64,
        .i_topk = 16,
        .loop_prelude_layers = 1,
        .loop_layers = 2,
        .loop_cycles = 2,
        .loop_coda_layers = 1,
        .loop_swa_window = 16,
        .mtp = 0,
        .quant = .bf16,
        .multimodal = false,
    };
    c.full_indexer.set(0);
    c.full_indexer.set(1);
    c.full_indexer.set(3);

    var owned: std.ArrayList(mtl.Buffer) = .empty;
    defer {
        for (owned.items) |b| b.deinit();
        owned.deinit(t.allocator);
    }
    const mk = struct {
        fn bf(a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer), dev: mtl.Device, n: usize, seed: u64, scale: f32) !gl.weights.Ref {
            const b = try dev.buffer(@max(n * 2, 256), mtl.ResourceOptions.shared);
            errdefer b.deinit();
            fillBf16(b, n, seed, scale);
            try list.append(a, b);
            return .{ .buf = b, .off = 0 };
        }
        fn cst(a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer), dev: mtl.Device, n: usize, v: f32) !gl.weights.Ref {
            const b = try dev.buffer(@max(n * 2, 256), mtl.ResourceOptions.shared);
            errdefer b.deinit();
            fillConstBf16(b, n, v);
            try list.append(a, b);
            return .{ .buf = b, .off = 0 };
        }
        fn lin(a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer), dev: mtl.Device, out_d: u32, in_d: u32, seed: u64) !gl.weights.LinearW {
            return .{ .w = try bf(a, list, dev, @as(usize, out_d) * in_d, seed, 0.08), .out_dim = out_d, .in_dim = in_d };
        }
    };

    const layers = try t.allocator.alloc(gl.weights.LayerW, c.layers);
    defer t.allocator.free(layers);
    for (0..c.layers) |li| {
        const s0: u64 = 500 + li * 30;
        const ix: ?gl.weights.IndexerW = if (c.full_indexer.isSet(li)) .{
            .wq_b = try mk.lin(t.allocator, &owned, device, c.i_heads * c.i_dim, c.q_lora, s0 + 1),
            .wk = try mk.lin(t.allocator, &owned, device, c.i_dim, c.hidden, s0 + 2),
            .k_norm_w = try mk.cst(t.allocator, &owned, device, c.i_dim, 1.0),
            .k_norm_b = try mk.cst(t.allocator, &owned, device, c.i_dim, 0.0),
            .weights_proj = try mk.bf(t.allocator, &owned, device, @as(usize, c.i_heads) * c.hidden, s0 + 3, 0.08),
        } else null;
        layers[li] = .{
            .in_norm = try mk.cst(t.allocator, &owned, device, c.hidden, 1.0),
            .post_norm = try mk.cst(t.allocator, &owned, device, c.hidden, 1.0),
            .q_a = try mk.lin(t.allocator, &owned, device, c.q_lora, c.hidden, s0 + 4),
            .q_a_norm = try mk.cst(t.allocator, &owned, device, c.q_lora, 1.0),
            .q_b = try mk.lin(t.allocator, &owned, device, c.heads * (c.nope + c.rope), c.q_lora, s0 + 5),
            .kv_a = try mk.lin(t.allocator, &owned, device, c.kv_lora + c.rope, c.hidden, s0 + 6),
            .kv_a_norm = try mk.cst(t.allocator, &owned, device, c.kv_lora, 1.0),
            .kv_b = try mk.lin(t.allocator, &owned, device, c.heads * (c.nope + c.v_dim), c.kv_lora, s0 + 7),
            .o_proj = try mk.lin(t.allocator, &owned, device, c.hidden, c.heads * c.v_dim, s0 + 8),
            .indexer = ix,
            .mlp = .{ .dense = .{
                .gate = try mk.lin(t.allocator, &owned, device, c.dense_inter, c.hidden, s0 + 9),
                .up = try mk.lin(t.allocator, &owned, device, c.dense_inter, c.hidden, s0 + 10),
                .down = try mk.lin(t.allocator, &owned, device, c.hidden, c.dense_inter, s0 + 11),
            } },
        };
    }

    const gate1_bias = try mk.cst(t.allocator, &owned, device, 1, -12.0);
    const inv_buf = try gl.dflash2_weights.buildInvFreqBuf(device, c.rope, c.rope_theta);
    defer inv_buf.deinit();
    const axis_buf = try device.buffer(256, mtl.ResourceOptions.shared);
    defer axis_buf.deinit();
    @memset(axis_buf.slice(u32, c.rope / 2), 0);

    var model = gl.weights.Model{
        .gpa = t.allocator,
        .c = c,
        .arena = undefined,
        .embed = try mk.bf(t.allocator, &owned, device, @as(usize, c.vocab) * c.hidden, 700, 0.5),
        .lm_head = .{ .w = try mk.bf(t.allocator, &owned, device, @as(usize, c.vocab) * c.hidden, 701, 0.2), .out_dim = c.vocab, .in_dim = c.hidden },
        .norm = try mk.cst(t.allocator, &owned, device, c.hidden, 2.5), // != 1.0 to distinguish pre vs post norm
        .layers = layers,
        .experts = undefined,
        .inv_freq_buf = inv_buf,
        .axis_map_buf = axis_buf,
    };
    model.loop_gates[0] = .{ .weight = try mk.cst(t.allocator, &owned, device, c.hidden, 0.0), .bias = try mk.cst(t.allocator, &owned, device, 1, 0.0) };
    model.loop_gates[1] = .{ .weight = try mk.cst(t.allocator, &owned, device, c.hidden, 0.0), .bias = gate1_bias };

    var state = try gl.state.State.init(t.allocator, device, c, .{ .slots = 1, .max_ctx = 32, .max_rows = 8 });
    defer state.deinit();
    var sc = try gl.round.Scratch.init(t.allocator, device, &c, 8, 32);
    defer sc.deinit();

    const ids = [_]u32{ 3, 11, 29 };
    const metas = [_]gl.kernels.RowMeta{
        .{ .slot = 0, .seq_pos = 0, .pos_t = 0, .pos_h = 0, .pos_w = 0 },
        .{ .slot = 0, .seq_pos = 1, .pos_t = 1, .pos_h = 1, .pos_w = 1 },
        .{ .slot = 0, .seq_pos = 2, .pos_t = 2, .pos_h = 2, .pos_w = 2 },
    };

    // Baseline run without taps.
    try gl.forward.runWithTaps(&model, &k, queue, &state, &sc, &metas, &ids, .all_rows, null, .decode, null);
    const logit_bytes = @as(usize, ids.len) * c.vocab * 4;
    const ref_logits = try t.allocator.dupe(u8, sc.logits.contents()[0..logit_bytes]);
    defer t.allocator.free(ref_logits);
    const ref_res = try t.allocator.dupe(u16, sc.residual.slice(u16, ids.len * c.hidden));
    defer t.allocator.free(ref_res);
    const ref_xnorm = try t.allocator.dupe(u16, sc.x_norm.slice(u16, ids.len * c.hidden));
    defer t.allocator.free(ref_xnorm);

    // Run with boundary taps [1, 3, 5, 6] (loop0 entry, loop1 entry, coda entry, final pre-norm).
    var taps = try gl.dflash2_taps.TapStore.init(device, c.effectiveLayers(), c.hidden, 8, 1, &.{ 1, 3, 5, 6 });
    defer taps.deinit();
    state.reset(0);
    try gl.forward.runWithTaps(&model, &k, queue, &state, &sc, &metas, &ids, .all_rows, null, .decode, taps.capture(k.df2_tap));

    // 1) Bit-exact target logits parity with vs without tap capture.
    try t.expectEqualSlices(u8, ref_logits, sc.logits.contents()[0..logit_bytes]);

    // 2) Boundary 6 (eff) is bit-identical to pre-final-norm sc.residual and differs from post-norm sc.x_norm.
    const row_w: usize = taps.row_bytes / 2;
    const tap_u16 = taps.scratch_buf.slice(u16, ids.len * row_w);
    for (0..ids.len) |r| {
        const b6 = tap_u16[r * row_w + 3 * c.hidden ..][0..c.hidden];
        try t.expectEqualSlices(u16, ref_res[r * c.hidden ..][0..c.hidden], b6);
        try t.expect(!std.mem.eql(u16, ref_xnorm[r * c.hidden ..][0..c.hidden], b6));
    }

    // 3) With gate1_bias=-12 (beta ~ 6e-6), post-enterRegion coda entry (b5) equals cycle_input (b3).
    for (0..ids.len) |r| {
        const b3 = tap_u16[r * row_w + 1 * c.hidden ..][0..c.hidden];
        const b5 = tap_u16[r * row_w + 2 * c.hidden ..][0..c.hidden];
        var max_diff: f32 = 0;
        for (b3, b5) |a, b| max_diff = @max(max_diff, @abs(bf16ToF32(a) - bf16ToF32(b)));
        try t.expect(max_diff < 1e-2);
    }

    // 4) Flipping gate1_bias=+12 (beta ~ 1.0) shifts coda entry b5 away from b3 (post-enterRegion capture).
    fillConstBf16(gate1_bias.buf, 1, 12.0);
    state.reset(0);
    try gl.forward.runWithTaps(&model, &k, queue, &state, &sc, &metas, &ids, .all_rows, null, .decode, taps.capture(k.df2_tap));
    var max_delta: f32 = 0;
    for (0..ids.len) |r| {
        const b3 = tap_u16[r * row_w + 1 * c.hidden ..][0..c.hidden];
        const b5 = tap_u16[r * row_w + 2 * c.hidden ..][0..c.hidden];
        for (b3, b5) |a, b| max_delta = @max(max_delta, @abs(bf16ToF32(a) - bf16ToF32(b)));
    }
    try t.expect(max_delta > 0.1);
}

fn makeSyntheticExl3(
    device: mtl.Device,
    owned: *std.ArrayList(mtl.Buffer),
    a: std.mem.Allocator,
    k: usize,
    n: usize,
    halves: u16,
    book: gl.exl3.x3_fmt.Codebook,
    seed: u64,
) !gl.exl3.Matrix {
    const opt = mtl.ResourceOptions.shared;
    const w = gl.exl3.x3_fmt.Width{ .halves = halves };
    const tw: usize = (k / 16) * (n / 16) * w.tileWords();
    const trellis = try device.buffer(tw * 2, opt);
    errdefer trellis.deinit();
    const suh = try device.buffer(k * 2, opt);
    errdefer suh.deinit();
    const svh = try device.buffer(n * 2, opt);
    errdefer svh.deinit();
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (trellis.slice(u16, tw)) |*v| v.* = rng.int(u16);
    for (suh.slice(f16, k)) |*v| v.* = @floatCast((rng.float(f32) - 0.5) * 0.2);
    for (svh.slice(f16, n)) |*v| v.* = @floatCast((rng.float(f32) - 0.5) * 0.2);
    try owned.append(a, trellis);
    try owned.append(a, suh);
    try owned.append(a, svh);
    const m = gl.exl3.Matrix{
        .trellis = .{ .buffer = trellis, .offset = 0 },
        .suh = .{ .buffer = suh, .offset = 0 },
        .svh = .{ .buffer = svh, .offset = 0 },
        .k = k,
        .n = n,
        .width = w,
        .codebook = book,
    };
    try m.validate();
    return m;
}

fn cosineF32Slice(a: []const f32, b: []const f32) f64 {
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (a, b) |x, y| {
        dot += @as(f64, x) * @as(f64, y);
        na += @as(f64, x) * @as(f64, x);
        nb += @as(f64, y) * @as(f64, y);
    }
    return dot / (@sqrt(na) * @sqrt(nb) + 1e-30);
}

test "glm_loop dflash2: EXL3 6.0 bpw lm_head + CandidateSelector parity and end-to-end EXL3 forward taps" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const os = mtl.objc.osVersion();
    const lib = try mtl.Library.fromBytes(device, mtl.selectMetallib(metallib_mod, os.major, os.minor, device.tensorUnits()));
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    try k.initExl3(device, lib);
    var p = try gl.dflash2_kernels.Pipelines.load(device, lib);
    defer p.deinit();

    // 1) DFlash2 with EXL3 6.0 bpw (h=12 mul1) target.lm_head + CandidateSelector.
    {
        const c = gl.dflash2_config.Config{
            .layers = 2,
            .heads = 4,
            .kv_heads = 2,
            .head_dim = 64,
            .hidden = 128,
            .intermediate = 256,
            .vocab = 512,
            .window = 16,
            .block = 8,
            .mask = 511,
            .rank = 64,
            .topk = 16,
            .group = 16,
            .conv = 2,
            .tap_count = 2,
            .boundaries = .{ 1, 2, 0, 0, 0, 0, 0, 0 },
            .full = .{ false, true, false, false, false, false, false, false },
            .theta = 10000.0,
            .eps = 1e-5,
        };
        var owned: std.ArrayList(mtl.Buffer) = .empty;
        defer {
            for (owned.items) |b| b.deinit();
            owned.deinit(t.allocator);
        }
        const mk = struct {
            fn bf(a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer), dev: mtl.Device, n: usize, seed: u64, scale: f32) !gl.weights.Ref {
                const b = try dev.buffer(@max(n * 2, 256), mtl.ResourceOptions.shared);
                errdefer b.deinit();
                fillBf16(b, n, seed, scale);
                try list.append(a, b);
                return .{ .buf = b, .off = 0 };
            }
            fn ones(a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer), dev: mtl.Device, n: usize) !gl.weights.Ref {
                const b = try dev.buffer(@max(n * 2, 256), mtl.ResourceOptions.shared);
                errdefer b.deinit();
                fillConstBf16(b, n, 1.0);
                try list.append(a, b);
                return .{ .buf = b, .off = 0 };
            }
            fn lin(a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer), dev: mtl.Device, n: usize, seed: u64, scale: f32) !gl.dflash2_weights.LinearW {
                return gl.dflash2_weights.LinearW.bf16(try bf(a, list, dev, n, seed, scale));
            }
        };

        const embed_ref = try mk.bf(t.allocator, &owned, device, @as(usize, c.vocab) * c.hidden, 0xDF300, 0.2);
        const ex_lmh = try makeSyntheticExl3(device, &owned, t.allocator, c.hidden, c.vocab, 12, .mul1, 0xDF301);
        const lmh_w = gl.weights.LinearW{ .w = .{ .buf = ex_lmh.trellis.buffer }, .exl3 = ex_lmh, .out_dim = c.vocab, .in_dim = c.hidden };
        const x3_sc_need = @max(
            try gl.exl3.x3_fast.partialsOffset(c.hidden, c.vocab, c.block),
            try gl.exl3.x3.scratchBytes(c.hidden, c.vocab, c.block),
        ) + 4 * @as(usize, c.block) * c.vocab * 4;
        const x3_sc = try device.buffer(x3_sc_need, mtl.ResourceOptions.shared);
        defer x3_sc.deinit();

        var dw: gl.dflash2_weights.Weights = .{
            .fc = try mk.lin(t.allocator, &owned, device, @as(usize, c.hidden) * c.tapWidth(), 0xDF302, 0.1),
            .hidden_norm = try mk.ones(t.allocator, &owned, device, c.hidden),
            .norm = try mk.ones(t.allocator, &owned, device, c.hidden),
            .hproj = try mk.lin(t.allocator, &owned, device, @as(usize, c.rank) * c.hidden, 0xDF303, 0.1),
            .pred_cb = try mk.bf(t.allocator, &owned, device, @as(usize, c.vocab) * c.rank, 0xDF304, 0.1),
            .succ_cb = try mk.bf(t.allocator, &owned, device, @as(usize, c.vocab) * c.rank, 0xDF305, 0.1),
        };
        for (0..c.layers) |li| {
            const s0: u64 = 0xDF310 + li * 20;
            dw.layers[li] = .{
                .in_norm = try mk.ones(t.allocator, &owned, device, c.hidden),
                .post_norm = try mk.ones(t.allocator, &owned, device, c.hidden),
                .q_norm = try mk.ones(t.allocator, &owned, device, c.head_dim),
                .k_norm = try mk.ones(t.allocator, &owned, device, c.head_dim),
                .q_proj = try mk.lin(t.allocator, &owned, device, @as(usize, c.qWidth()) * c.hidden, s0 + 1, 0.1),
                .k_proj = try mk.lin(t.allocator, &owned, device, @as(usize, c.kvWidth()) * c.hidden, s0 + 2, 0.1),
                .v_proj = try mk.lin(t.allocator, &owned, device, @as(usize, c.kvWidth()) * c.hidden, s0 + 3, 0.1),
                .o_proj = try mk.lin(t.allocator, &owned, device, @as(usize, c.hidden) * c.qWidth(), s0 + 4, 0.1),
                .gate_proj = try mk.lin(t.allocator, &owned, device, @as(usize, c.intermediate) * c.hidden, s0 + 5, 0.1),
                .up_proj = try mk.lin(t.allocator, &owned, device, @as(usize, c.intermediate) * c.hidden, s0 + 6, 0.1),
                .down_proj = try mk.lin(t.allocator, &owned, device, @as(usize, c.hidden) * c.intermediate, s0 + 7, 0.1),
                .attn_conv = .{
                    .base = try mk.bf(t.allocator, &owned, device, 2 * @as(usize, c.conv) * c.hidden, s0 + 8, 0.2),
                    .proj = try mk.lin(t.allocator, &owned, device, @as(usize, c.dynWidth()) * c.hidden, s0 + 9, 0.1),
                },
                .mlp_conv = .{
                    .base = try mk.bf(t.allocator, &owned, device, 2 * @as(usize, c.conv) * c.hidden, s0 + 10, 0.2),
                    .proj = try mk.lin(t.allocator, &owned, device, @as(usize, c.dynWidth()) * c.hidden, s0 + 11, 0.1),
                },
            };
        }

        const inv_freq = try gl.dflash2_weights.buildInvFreqBuf(device, c.head_dim, c.theta);
        defer inv_freq.deinit();
        var sc = try gl.dflash2_forward.Scratch.init(device, &c, 64);
        defer sc.deinit();
        var lane_sep: gl.dflash2_forward.Lane = .{};
        defer lane_sep.deinit();
        try lane_sep.makeRings(device, &c, 64);
        var lane_fused: gl.dflash2_forward.Lane = .{};
        defer lane_fused.deinit();
        try lane_fused.makeRings(device, &c, 64);

        const taps_buf = try device.buffer(@as(usize, 6) * c.tapWidth() * 2, mtl.ResourceOptions.shared);
        defer taps_buf.deinit();
        fillBf16(taps_buf, @as(usize, 6) * c.tapWidth(), 0xDF399, 0.3);

        const ctx = gl.dflash2_forward.RunCtx{
            .k = &k,
            .embed = embed_ref,
            .lm_head = lmh_w,
            .exl3_scratch = x3_sc,
            .config = &c,
            .weights = &dw,
            .inv_freq = inv_freq,
            .pipes = &p,
            .scratch = &sc,
            .max_ctx = 64,
            .allow_nax = true,
        };

        var seq_sep: [8]u32 = undefined;
        var seq_fused: [8]u32 = undefined;
        {
            const cb1 = queue.commandBufferUnretained();
            const e1 = cb1.compute(.serial);
            try gl.dflash2_forward.absorbRows(ctx, e1, &lane_sep, .{ .buf = taps_buf }, 0, 6);
            e1.end();
            cb1.commit();
            cb1.wait();
            try t.expect(cb1.failure() == null);
            const cb2 = queue.commandBufferUnretained();
            const e2 = cb2.compute(.serial);
            try gl.dflash2_forward.encodeBlock(ctx, e2, &lane_sep, 42, 6, 1.0);
            e2.end();
            cb2.commit();
            cb2.wait();
            try t.expect(cb2.failure() == null);
            @memcpy(&seq_sep, sc.seq.slice(u32, 8));
        }
        {
            const cb = queue.commandBufferUnretained();
            const e = cb.compute(.serial);
            try gl.dflash2_forward.encodeRound(ctx, e, &lane_fused, .{ .taps = .{ .buf = taps_buf }, .start = 0, .rows = 6 }, 42, 6, 1.0);
            e.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            @memcpy(&seq_fused, sc.seq.slice(u32, 8));
        }
        try t.expectEqualSlices(u32, &seq_sep, &seq_fused);

        // Verify EXL3 lm_head logits inside DFlash2 match standalone x3_gl.encodeLinear bit-for-bit.
        const slots = c.block - 1;
        const ref_logits = try device.buffer(@as(usize, slots) * c.vocab * 4, mtl.ResourceOptions.shared);
        defer ref_logits.deinit();
        {
            const cb = queue.commandBufferUnretained();
            const e = cb.compute(.serial);
            try gl.exl3.encodeLinear(&k.exl3.?, e, ex_lmh, sc.xn, 0, ref_logits, x3_sc, slots, true, false);
            e.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
        }
        try t.expectEqualSlices(u8, ref_logits.contents()[0 .. @as(usize, slots) * c.vocab * 4], sc.logits.contents()[0 .. @as(usize, slots) * c.vocab * 4]);
        for (sc.logits.slice(f32, @as(usize, slots) * c.vocab)) |v| try t.expect(std.math.isFinite(v));

        // Verify CandidateSelector walk produced valid tokens and finite probabilities.
        var s_toks: [7]u32 = undefined;
        var s_probs: [7]f32 = undefined;
        try gl.dflash2_forward.sampleCoupledWalk(&c, &dw, &sc, 42, 7, 7, .{ .temperature = 0.7, .seed = 999 }, &s_toks, &s_probs);
        for (s_toks, s_probs) |tok, pr| {
            try t.expect(tok < c.vocab);
            try t.expect(std.math.isFinite(pr) and pr >= 0.0 and pr <= 1.0);
        }
    }

    // 2) End-to-end EXL3 glm_loop forward.runWithTaps: rows=1 vs rows=8 0-ULP logits AND taps parity!
    {
        var c = gl.config.Config{
            .hidden = 128,
            .layers = 4,
            .vocab = 256,
            .eps = 1e-5,
            .dense_layers = 1,
            .dense_inter = 256,
            .experts = 8,
            .shared_experts = 1,
            .topk = 4,
            .moe_inter = 128,
            .heads = 2,
            .nope = 64,
            .rope = 64,
            .v_dim = 64,
            .q_lora = 128,
            .kv_lora = 128,
            .i_heads = 4,
            .i_dim = 128,
            .i_topk = 16,
            .loop_prelude_layers = 1,
            .loop_layers = 2,
            .loop_cycles = 2,
            .loop_coda_layers = 1,
            .loop_swa_window = 16,
            .mtp = 0,
            .quant = .exl3,
            .multimodal = false,
        };
        c.full_indexer.set(0);
        c.full_indexer.set(1);
        c.full_indexer.set(3);

        var owned: std.ArrayList(mtl.Buffer) = .empty;
        defer {
            for (owned.items) |b| b.deinit();
            owned.deinit(t.allocator);
        }
        const mk = struct {
            fn bf(a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer), dev: mtl.Device, n: usize, seed: u64, scale: f32) !gl.weights.Ref {
                const b = try dev.buffer(@max(n * 2, 256), mtl.ResourceOptions.shared);
                errdefer b.deinit();
                fillBf16(b, n, seed, scale);
                try list.append(a, b);
                return .{ .buf = b, .off = 0 };
            }
            fn cst(a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer), dev: mtl.Device, n: usize, v: f32) !gl.weights.Ref {
                const b = try dev.buffer(@max(n * 2, 256), mtl.ResourceOptions.shared);
                errdefer b.deinit();
                fillConstBf16(b, n, v);
                try list.append(a, b);
                return .{ .buf = b, .off = 0 };
            }
            fn bfLin(a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer), dev: mtl.Device, out_d: u32, in_d: u32, seed: u64) !gl.weights.LinearW {
                return .{ .w = try bf(a, list, dev, @as(usize, out_d) * in_d, seed, 0.08), .out_dim = out_d, .in_dim = in_d };
            }
            fn x3Lin(a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer), dev: mtl.Device, out_d: u32, in_d: u32, h: u16, seed: u64) !gl.weights.LinearW {
                const m = try makeSyntheticExl3(dev, list, a, in_d, out_d, h, .mul1, seed);
                return .{ .w = .{ .buf = m.trellis.buffer }, .exl3 = m, .out_dim = out_d, .in_dim = in_d };
            }
        };

        const layers = try t.allocator.alloc(gl.weights.LayerW, c.layers);
        defer t.allocator.free(layers);
        const moe_layers = try t.allocator.alloc(gl.exl3.MoeLayer, c.layers);
        defer t.allocator.free(moe_layers);
        @memset(moe_layers, .{});

        for (0..c.layers) |li| {
            const s0: u64 = 0xE500 + li * 100;
            const ix: ?gl.weights.IndexerW = if (c.full_indexer.isSet(li)) .{
                .wq_b = try mk.bfLin(t.allocator, &owned, device, c.i_heads * c.i_dim, c.q_lora, s0 + 1),
                .wk = try mk.bfLin(t.allocator, &owned, device, c.i_dim, c.hidden, s0 + 2),
                .k_norm_w = try mk.cst(t.allocator, &owned, device, c.i_dim, 1.0),
                .k_norm_b = try mk.cst(t.allocator, &owned, device, c.i_dim, 0.0),
                .weights_proj = try mk.bf(t.allocator, &owned, device, @as(usize, c.i_heads) * c.hidden, s0 + 3, 0.08),
            } else null;

            const mlp: gl.weights.MlpW = if (li < c.dense_layers) .{ .dense = .{
                .gate = try mk.x3Lin(t.allocator, &owned, device, c.dense_inter, c.hidden, 8, s0 + 10),
                .up = try mk.x3Lin(t.allocator, &owned, device, c.dense_inter, c.hidden, 8, s0 + 11),
                .down = try mk.x3Lin(t.allocator, &owned, device, c.hidden, c.dense_inter, 8, s0 + 12),
            } } else blk: {
                const table = try device.buffer(3 * c.experts * @sizeOf(gl.exl3.Descriptor), mtl.ResourceOptions.shared);
                try owned.append(t.allocator, table);
                const descs = table.slice(gl.exl3.Descriptor, 3 * c.experts);
                for (0..c.experts) |e| {
                    const gm = try makeSyntheticExl3(device, &owned, t.allocator, c.hidden, c.moe_inter, 5, .mul1, s0 + 20 + e * 3);
                    const um = try makeSyntheticExl3(device, &owned, t.allocator, c.hidden, c.moe_inter, 5, .mul1, s0 + 21 + e * 3);
                    const dm = try makeSyntheticExl3(device, &owned, t.allocator, c.moe_inter, c.hidden, 5, .mul1, s0 + 22 + e * 3);
                    descs[e] = try gl.exl3.x3.descriptor(gm);
                    descs[c.experts + e] = try gl.exl3.x3.descriptor(um);
                    descs[2 * c.experts + e] = try gl.exl3.x3.descriptor(dm);
                }
                moe_layers[li] = .{ .table = table, .count = c.experts, .no_mul1 = false, .all_h5_mcg = false };
                const rb = try device.buffer(@as(usize, c.experts) * 4, mtl.ResourceOptions.shared);
                try owned.append(t.allocator, rb);
                @memset(rb.slice(f32, c.experts), 0.0);
                break :blk .{ .moe = .{
                    .router_w = try mk.bf(t.allocator, &owned, device, @as(usize, c.experts) * c.hidden, s0 + 13, 0.08),
                    .router_bias = .{ .buf = rb },
                    .shared = .{
                        .gate = try mk.x3Lin(t.allocator, &owned, device, c.moe_inter, c.hidden, 8, s0 + 14),
                        .up = try mk.x3Lin(t.allocator, &owned, device, c.moe_inter, c.hidden, 8, s0 + 15),
                        .down = try mk.x3Lin(t.allocator, &owned, device, c.hidden, c.moe_inter, 8, s0 + 16),
                    },
                } };
            };

            layers[li] = .{
                .in_norm = try mk.cst(t.allocator, &owned, device, c.hidden, 1.0),
                .post_norm = try mk.cst(t.allocator, &owned, device, c.hidden, 1.0),
                .q_a = try mk.x3Lin(t.allocator, &owned, device, c.q_lora, c.hidden, 8, s0 + 4),
                .q_a_norm = try mk.cst(t.allocator, &owned, device, c.q_lora, 1.0),
                .q_b = try mk.x3Lin(t.allocator, &owned, device, c.heads * (c.nope + c.rope), c.q_lora, 8, s0 + 5),
                .kv_a = try mk.bfLin(t.allocator, &owned, device, c.kv_lora + c.rope, c.hidden, s0 + 6),
                .kv_a_norm = try mk.cst(t.allocator, &owned, device, c.kv_lora, 1.0),
                .kv_b = try mk.bfLin(t.allocator, &owned, device, c.heads * (c.nope + c.v_dim), c.kv_lora, s0 + 7),
                .o_proj = try mk.x3Lin(t.allocator, &owned, device, c.hidden, c.heads * c.v_dim, 8, s0 + 8),
                .indexer = ix,
                .mlp = mlp,
            };
        }

        const inv_buf = try gl.dflash2_weights.buildInvFreqBuf(device, c.rope, c.rope_theta);
        defer inv_buf.deinit();
        const axis_buf = try device.buffer(256, mtl.ResourceOptions.shared);
        defer axis_buf.deinit();
        @memset(axis_buf.slice(u32, c.rope / 2), 0);

        var model = gl.weights.Model{
            .gpa = t.allocator,
            .c = c,
            .arena = undefined,
            .embed = try mk.bf(t.allocator, &owned, device, @as(usize, c.vocab) * c.hidden, 0xE900, 0.3),
            .lm_head = try mk.x3Lin(t.allocator, &owned, device, c.vocab, c.hidden, 12, 0xE901),
            .norm = try mk.cst(t.allocator, &owned, device, c.hidden, 1.0),
            .layers = layers,
            .experts = undefined,
            .exl3_experts = .{ .gpa = t.allocator, .layers = moe_layers },
            .inv_freq_buf = inv_buf,
            .axis_map_buf = axis_buf,
        };
        model.loop_gates[0] = .{ .weight = try mk.cst(t.allocator, &owned, device, c.hidden, 0.0), .bias = try mk.cst(t.allocator, &owned, device, 1, 0.0) };
        model.loop_gates[1] = .{ .weight = try mk.cst(t.allocator, &owned, device, c.hidden, 0.0), .bias = try mk.cst(t.allocator, &owned, device, 1, 0.0) };

        var state = try gl.state.State.init(t.allocator, device, c, .{ .slots = 1, .max_ctx = 32, .max_rows = 8 });
        defer state.deinit();
        var sc = try gl.round.Scratch.init(t.allocator, device, &c, 8, 32);
        defer sc.deinit();
        var taps = try gl.dflash2_taps.TapStore.init(device, c.effectiveLayers(), c.hidden, 8, 1, &.{ 1, 3, 5, 6 });
        defer taps.deinit();

        const ids = [_]u32{ 5, 17, 42, 88, 101, 13, 77, 200 };
        var metas: [8]gl.kernels.RowMeta = undefined;
        for (&metas, 0..) |*m, r| {
            m.* = .{ .slot = 0, .seq_pos = @intCast(r), .pos_t = @intCast(r), .pos_h = @intCast(r), .pos_w = @intCast(r) };
        }

        // Run 8 sequential 1-row steps (exact decode reference)
        const logit_row_b: usize = @as(usize, c.vocab) * 4;
        const tap_row_b: usize = taps.row_bytes;
        const ref_logits = try t.allocator.alloc(u8, 8 * logit_row_b);
        defer t.allocator.free(ref_logits);
        const ref_taps = try t.allocator.alloc(u8, 8 * tap_row_b);
        defer t.allocator.free(ref_taps);
        for (0..8) |r| {
            try gl.forward.runWithTaps(&model, &k, queue, &state, &sc, metas[r..][0..1], ids[r..][0..1], .all_rows, null, .decode, taps.capture(k.df2_tap));
            @memcpy(ref_logits[r * logit_row_b ..][0..logit_row_b], sc.logits.contents()[0..logit_row_b]);
            @memcpy(ref_taps[r * tap_row_b ..][0..tap_row_b], taps.scratch_buf.contents()[0..tap_row_b]);
        }

        // Reset KV state and run all 8 rows in one .decode verify batch (zero-copy fast dense)
        state.reset(0);
        try gl.forward.runWithTaps(&model, &k, queue, &state, &sc, &metas, &ids, .all_rows, null, .decode, taps.capture(k.df2_tap));
        try t.expectEqualSlices(u8, ref_logits, sc.logits.contents()[0 .. 8 * logit_row_b]);
        try t.expectEqualSlices(u8, ref_taps, taps.scratch_buf.contents()[0 .. 8 * tap_row_b]);

        // Now GPU K-repack dense/shared/lm_head for Metal 4 NAX m8..m64 and verify 0-ULP rows=1 vs rows=8 parity!
        if (device.tensorUnits()) {
            const rep_b = try model.repackExl3Dense(device, queue, &k.exl3.?);
            defer if (model.nax_slab) |b| b.deinit();
            try t.expect(rep_b > 0);
            try t.expect(model.lm_head.nax != null);
            state.reset(0);
            for (0..8) |r| {
                try gl.forward.runWithTaps(&model, &k, queue, &state, &sc, metas[r..][0..1], ids[r..][0..1], .all_rows, null, .decode, taps.capture(k.df2_tap));
                @memcpy(ref_logits[r * logit_row_b ..][0..logit_row_b], sc.logits.contents()[0..logit_row_b]);
                @memcpy(ref_taps[r * tap_row_b ..][0..tap_row_b], taps.scratch_buf.contents()[0..tap_row_b]);
            }
            state.reset(0);
            try gl.forward.runWithTaps(&model, &k, queue, &state, &sc, &metas, &ids, .all_rows, null, .decode, taps.capture(k.df2_tap));
            try t.expectEqualSlices(u8, ref_logits, sc.logits.contents()[0 .. 8 * logit_row_b]);
            try t.expectEqualSlices(u8, ref_taps, taps.scratch_buf.contents()[0 .. 8 * tap_row_b]);
        }
    }
}

test "glm_loop dflash2: q8/q4 host refusals, GPU quantizeWeights parity, and M5 Ultra shape microbenchmark" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const os = mtl.objc.osVersion();
    const lib = try mtl.Library.fromBytes(device, mtl.selectMetallib(metallib_mod, os.major, os.minor, device.tensorUnits()));
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    var p = try gl.dflash2_kernels.Pipelines.load(device, lib);
    defer p.deinit();

    // 1) Host refusals for Q8/Q4 quantize and linear encoders.
    {
        const tiny = try device.buffer(256, mtl.ResourceOptions.shared);
        defer tiny.deinit();
        const ref = gl.weights.Ref{ .buf = tiny, .off = 0 };
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        defer enc.end();
        try t.expectError(error.InvalidDispatchDims, p.encodeQuantQ8(enc, ref, ref, ref, 0, 64));
        try t.expectError(error.InvalidDispatchDims, p.encodeQuantQ8(enc, ref, ref, ref, 4, 48));
        try t.expectError(error.BufferOutOfBounds, p.encodeQuantQ8(enc, ref, ref, ref, 16, 64));
        try t.expectError(error.InvalidDispatchDims, p.encodeQuantQ4(enc, ref, ref, ref, 0, 64));
        try t.expectError(error.InvalidDispatchDims, p.encodeQuantQ4(enc, ref, ref, ref, 4, 48));
        try t.expectError(error.BufferOutOfBounds, p.encodeQuantQ4(enc, ref, ref, ref, 16, 64));
        try t.expectError(error.InvalidDispatchDims, p.encodeLinearQ8(enc, ref, ref, ref, ref, 0, 64, 64, true));
        try t.expectError(error.InvalidDispatchDims, p.encodeLinearQ8(enc, ref, ref, ref, ref, 8, 48, 64, true));
        try t.expectError(error.BufferOutOfBounds, p.encodeLinearQ8(enc, ref, ref, ref, ref, 8, 64, 64, true));
        try t.expectError(error.InvalidDispatchDims, p.encodeLinearQ4(enc, ref, ref, ref, ref, 0, 64, 64, true));
        try t.expectError(error.InvalidDispatchDims, p.encodeLinearQ4(enc, ref, ref, ref, ref, 8, 48, 64, true));
        try t.expectError(error.BufferOutOfBounds, p.encodeLinearQ4(enc, ref, ref, ref, ref, 8, 64, 64, true));
    }

    // 2) Full 2-layer DFlash2 GPU quantizeWeights parity: bf16 vs q8 vs q4 (both M3 and NAX).
    {
        const c = gl.dflash2_config.Config{
            .layers = 2,
            .heads = 4,
            .kv_heads = 2,
            .head_dim = 64,
            .hidden = 128,
            .intermediate = 256,
            .vocab = 512,
            .window = 16,
            .block = 8,
            .mask = 511,
            .rank = 64,
            .topk = 16,
            .group = 16,
            .conv = 2,
            .tap_count = 2,
            .boundaries = .{ 1, 2, 0, 0, 0, 0, 0, 0 },
            .full = .{ false, true, false, false, false, false, false, false },
            .theta = 10000.0,
            .eps = 1e-5,
        };
        var owned: std.ArrayList(mtl.Buffer) = .empty;
        defer {
            for (owned.items) |b| b.deinit();
            owned.deinit(t.allocator);
        }
        const mk = struct {
            fn bf(a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer), dev: mtl.Device, n: usize, seed: u64, scale: f32) !gl.weights.Ref {
                const b = try dev.buffer(@max(n * 2, 256), mtl.ResourceOptions.shared);
                errdefer b.deinit();
                fillBf16(b, n, seed, scale);
                try list.append(a, b);
                return .{ .buf = b, .off = 0 };
            }
            fn ones(a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer), dev: mtl.Device, n: usize) !gl.weights.Ref {
                const b = try dev.buffer(@max(n * 2, 256), mtl.ResourceOptions.shared);
                errdefer b.deinit();
                fillConstBf16(b, n, 1.0);
                try list.append(a, b);
                return .{ .buf = b, .off = 0 };
            }
            fn lin(a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer), dev: mtl.Device, n: usize, seed: u64, scale: f32) !gl.dflash2_weights.LinearW {
                return gl.dflash2_weights.LinearW.bf16(try bf(a, list, dev, n, seed, scale));
            }
        };

        const embed_ref = try mk.bf(t.allocator, &owned, device, @as(usize, c.vocab) * c.hidden, 0xDF400, 0.2);
        const lmh_ref = try mk.bf(t.allocator, &owned, device, @as(usize, c.vocab) * c.hidden, 0xDF401, 0.2);
        const buildDw = struct {
            fn run(a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer), dev: mtl.Device, cfg: gl.dflash2_config.Config) !gl.dflash2_weights.Weights {
                var dw: gl.dflash2_weights.Weights = .{
                    .fc = try mk.lin(a, list, dev, @as(usize, cfg.hidden) * cfg.tapWidth(), 0xDF402, 0.1),
                    .hidden_norm = try mk.ones(a, list, dev, cfg.hidden),
                    .norm = try mk.ones(a, list, dev, cfg.hidden),
                    .hproj = try mk.lin(a, list, dev, @as(usize, cfg.rank) * cfg.hidden, 0xDF403, 0.1),
                    .pred_cb = try mk.bf(a, list, dev, @as(usize, cfg.vocab) * cfg.rank, 0xDF404, 0.1),
                    .succ_cb = try mk.bf(a, list, dev, @as(usize, cfg.vocab) * cfg.rank, 0xDF405, 0.1),
                };
                for (0..cfg.layers) |li| {
                    const s0: u64 = 0xDF410 + li * 20;
                    dw.layers[li] = .{
                        .in_norm = try mk.ones(a, list, dev, cfg.hidden),
                        .post_norm = try mk.ones(a, list, dev, cfg.hidden),
                        .q_norm = try mk.ones(a, list, dev, cfg.head_dim),
                        .k_norm = try mk.ones(a, list, dev, cfg.head_dim),
                        .q_proj = try mk.lin(a, list, dev, @as(usize, cfg.qWidth()) * cfg.hidden, s0 + 1, 0.1),
                        .k_proj = try mk.lin(a, list, dev, @as(usize, cfg.kvWidth()) * cfg.hidden, s0 + 2, 0.1),
                        .v_proj = try mk.lin(a, list, dev, @as(usize, cfg.kvWidth()) * cfg.hidden, s0 + 3, 0.1),
                        .o_proj = try mk.lin(a, list, dev, @as(usize, cfg.hidden) * cfg.qWidth(), s0 + 4, 0.1),
                        .gate_proj = try mk.lin(a, list, dev, @as(usize, cfg.intermediate) * cfg.hidden, s0 + 5, 0.1),
                        .up_proj = try mk.lin(a, list, dev, @as(usize, cfg.intermediate) * cfg.hidden, s0 + 6, 0.1),
                        .down_proj = try mk.lin(a, list, dev, @as(usize, cfg.hidden) * cfg.intermediate, s0 + 7, 0.1),
                        .attn_conv = .{
                            .base = try mk.bf(a, list, dev, 2 * @as(usize, cfg.conv) * cfg.hidden, s0 + 8, 0.2),
                            .proj = try mk.lin(a, list, dev, @as(usize, cfg.dynWidth()) * cfg.hidden, s0 + 9, 0.1),
                        },
                        .mlp_conv = .{
                            .base = try mk.bf(a, list, dev, 2 * @as(usize, cfg.conv) * cfg.hidden, s0 + 10, 0.2),
                            .proj = try mk.lin(a, list, dev, @as(usize, cfg.dynWidth()) * cfg.hidden, s0 + 11, 0.1),
                        },
                    };
                }
                return dw;
            }
        }.run;

        const dw_bf = try buildDw(t.allocator, &owned, device, c);
        var pack_q8 = try gl.dflash2_weights.quantizeWeights(device, queue, &p, &c, dw_bf, .q8);
        defer pack_q8.deinit();
        var pack_q4 = try gl.dflash2_weights.quantizeWeights(device, queue, &p, &c, dw_bf, .q4);
        defer pack_q4.deinit();

        const inv_freq = try gl.dflash2_weights.buildInvFreqBuf(device, c.head_dim, c.theta);
        defer inv_freq.deinit();
        var sc = try gl.dflash2_forward.Scratch.init(device, &c, 64);
        defer sc.deinit();
        const taps_buf = try device.buffer(@as(usize, 6) * c.tapWidth() * 2, mtl.ResourceOptions.shared);
        defer taps_buf.deinit();
        fillBf16(taps_buf, @as(usize, 6) * c.tapWidth(), 0xDF499, 0.3);

        const n_logits: usize = @as(usize, c.block - 1) * c.vocab;
        const runOne = struct {
            fn f(
                a: std.mem.Allocator,
                dev: mtl.Device,
                q: mtl.Queue,
                kn: *const gl.kernels.Kernels,
                pp: *const gl.dflash2_kernels.Pipelines,
                cfg: *const gl.dflash2_config.Config,
                w: *const gl.dflash2_weights.Weights,
                emb: gl.weights.Ref,
                lmh: gl.weights.Ref,
                invf: mtl.Buffer,
                scr: *gl.dflash2_forward.Scratch,
                taps_b: mtl.Buffer,
                allow_nax: bool,
            ) ![]f32 {
                var ln: gl.dflash2_forward.Lane = .{};
                defer ln.deinit();
                try ln.makeRings(dev, cfg, 64);
                const ctx = gl.dflash2_forward.RunCtx{
                    .k = kn,
                    .embed = emb,
                    .lm_head = .{ .w = lmh, .out_dim = cfg.vocab, .in_dim = cfg.hidden },
                    .config = cfg,
                    .weights = w,
                    .inv_freq = invf,
                    .pipes = pp,
                    .scratch = scr,
                    .max_ctx = 64,
                    .allow_nax = allow_nax,
                };
                const cb = q.commandBufferUnretained();
                const e = cb.compute(.serial);
                try gl.dflash2_forward.encodeRound(ctx, e, &ln, .{ .taps = .{ .buf = taps_b }, .start = 0, .rows = 6 }, 42, 6, 1.0);
                e.end();
                cb.commit();
                cb.wait();
                try std.testing.expect(cb.failure() == null);
                const out = try a.alloc(f32, @as(usize, cfg.block - 1) * cfg.vocab);
                @memcpy(out, scr.logits.slice(f32, out.len));
                for (out) |v| try std.testing.expect(std.math.isFinite(v));
                return out;
            }
        }.f;

        const lg_bf = try runOne(t.allocator, device, queue, &k, &p, &c, &dw_bf, embed_ref, lmh_ref, inv_freq, &sc, taps_buf, false);
        defer t.allocator.free(lg_bf);
        const lg_q8_m3 = try runOne(t.allocator, device, queue, &k, &p, &c, &pack_q8.weights, embed_ref, lmh_ref, inv_freq, &sc, taps_buf, false);
        defer t.allocator.free(lg_q8_m3);
        const lg_q8_m4 = try runOne(t.allocator, device, queue, &k, &p, &c, &pack_q8.weights, embed_ref, lmh_ref, inv_freq, &sc, taps_buf, true);
        defer t.allocator.free(lg_q8_m4);
        const lg_q4_m3 = try runOne(t.allocator, device, queue, &k, &p, &c, &pack_q4.weights, embed_ref, lmh_ref, inv_freq, &sc, taps_buf, false);
        defer t.allocator.free(lg_q4_m3);
        const lg_q4_m4 = try runOne(t.allocator, device, queue, &k, &p, &c, &pack_q4.weights, embed_ref, lmh_ref, inv_freq, &sc, taps_buf, true);
        defer t.allocator.free(lg_q4_m4);

        const c_q8 = cosineF32Slice(lg_bf, lg_q8_m3);
        const c_q4 = cosineF32Slice(lg_bf, lg_q4_m3);
        const c_q8_nax = cosineF32Slice(lg_q8_m3, lg_q8_m4);
        const c_q4_nax = cosineF32Slice(lg_q4_m3, lg_q4_m4);
        _ = n_logits;
        std.debug.print("DF2_QUANT_PARITY q8_cos={d:.6} q4_cos={d:.6} q8_m3_nax={d:.6} q4_m3_nax={d:.6}\n", .{ c_q8, c_q4, c_q8_nax, c_q4_nax });
        try t.expect(c_q8 > 0.999);
        try t.expect(c_q4 > 0.94);
        try t.expect(c_q8_nax > 0.9995);
        try t.expect(c_q4_nax > 0.9995);
    }

    // 3) M5 Ultra microbenchmark of real GLM-5.4 DFlash2 shapes (rows=8): bf16 vs q8 vs q4 (M3 vs NAX m8).
    if (device.tensorUnits()) {
        const opt = mtl.ResourceOptions.shared;
        const Shape = struct { name: []const u8, k: u32, n: u32, reps: u32 };
        const shapes = [_]Shape{
            .{ .name = "fc", .k = 30720, .n = 6144, .reps = 1 },
            .{ .name = "q_proj", .k = 6144, .n = 8192, .reps = 5 },
            .{ .name = "kv_proj", .k = 6144, .n = 1024, .reps = 20 }, // 5L x (absorb k,v + block k,v)
            .{ .name = "o_proj", .k = 8192, .n = 6144, .reps = 5 },
            .{ .name = "gate_up", .k = 6144, .n = 16384, .reps = 10 },
            .{ .name = "down_proj", .k = 16384, .n = 6144, .reps = 5 },
            .{ .name = "conv_dyn", .k = 6144, .n = 1536, .reps = 10 },
            .{ .name = "hproj", .k = 6144, .n = 256, .reps = 1 },
        };
        const rows: u32 = 8;
        const iters: usize = 8;
        var tot_bf_m3: f64 = 0;
        var tot_bf_nax: f64 = 0;
        var tot_bf_hyb: f64 = 0;
        var tot_q8_m3: f64 = 0;
        var tot_q8_nax: f64 = 0;
        var tot_q8_hyb: f64 = 0;
        var tot_q4_m3: f64 = 0;
        var tot_q4_nax: f64 = 0;
        var tot_q4_hyb: f64 = 0;

        for (shapes) |sh| {
            const x = try device.buffer(@as(usize, rows) * sh.k * 2, opt);
            defer x.deinit();
            const w_bf = try device.buffer(@as(usize, sh.n) * sh.k * 2, opt);
            defer w_bf.deinit();
            const w_q8 = try device.buffer(@as(usize, sh.n) * sh.k, opt);
            defer w_q8.deinit();
            const s_q8 = try device.buffer(@as(usize, sh.n) * (sh.k / 32) * 2, opt);
            defer s_q8.deinit();
            const w_q4 = try device.buffer(@as(usize, sh.n) * (sh.k / 2), opt);
            defer w_q4.deinit();
            const s_q4 = try device.buffer(@as(usize, sh.n) * (sh.k / 32) * 4, opt);
            defer s_q4.deinit();
            const y = try device.buffer(@as(usize, rows) * sh.n * 2, opt);
            defer y.deinit();
            fillBf16(x, @as(usize, rows) * sh.k, 0xDF500, 0.3);
            fillBf16(w_bf, @as(usize, sh.n) * sh.k, 0xDF501 + sh.n, 0.2);

            {
                const cb = queue.commandBufferUnretained();
                const e = cb.compute(.serial);
                try p.encodeQuantQ8(e, .{ .buf = w_bf }, .{ .buf = w_q8 }, .{ .buf = s_q8 }, sh.n, sh.k);
                try p.encodeQuantQ4(e, .{ .buf = w_bf }, .{ .buf = w_q4 }, .{ .buf = s_q4 }, sh.n, sh.k);
                e.end();
                cb.commit();
                cb.wait();
                try t.expect(cb.failure() == null);
            }

            const la = gl.dflash2_kernels.LinearArgs{ .rows = rows, .K = sh.k, .N = sh.n, .x_stride = sh.k, .y_stride = sh.n };
            const bench = struct {
                fn run(q: mtl.Queue, pl: mtl.Pipeline, b0: mtl.Buffer, b1: mtl.Buffer, b2: ?mtl.Buffer, out: mtl.Buffer, args: gl.dflash2_kernels.LinearArgs, gx: usize, gy: usize, tw: usize, n_it: usize) f64 {
                    const ops: usize = 16;
                    for (0..2) |_| {
                        const cb = q.commandBufferUnretained();
                        const e = cb.compute(.serial);
                        for (0..ops) |_| {
                            e.setPipeline(pl);
                            e.setBuffer(b0, 0, 0);
                            e.setBuffer(b1, 0, 1);
                            if (b2) |s| {
                                e.setBuffer(s, 0, 2);
                                e.setBuffer(out, 0, 3);
                                e.setValue(args, 4);
                            } else {
                                e.setBuffer(out, 0, 2);
                                e.setValue(args, 3);
                            }
                            e.dispatchGroups(.{ .width = gx, .height = gy, .depth = 1 }, .{ .width = tw, .height = 1, .depth = 1 });
                        }
                        e.end();
                        cb.commit();
                        cb.wait();
                    }
                    const t0 = std.Io.Clock.awake.now(std.testing.io).toNanoseconds();
                    for (0..n_it) |_| {
                        const cb = q.commandBufferUnretained();
                        const e = cb.compute(.serial);
                        for (0..ops) |_| {
                            e.setPipeline(pl);
                            e.setBuffer(b0, 0, 0);
                            e.setBuffer(b1, 0, 1);
                            if (b2) |s| {
                                e.setBuffer(s, 0, 2);
                                e.setBuffer(out, 0, 3);
                                e.setValue(args, 4);
                            } else {
                                e.setBuffer(out, 0, 2);
                                e.setValue(args, 3);
                            }
                            e.dispatchGroups(.{ .width = gx, .height = gy, .depth = 1 }, .{ .width = tw, .height = 1, .depth = 1 });
                        }
                        e.end();
                        cb.commit();
                        cb.wait();
                    }
                    return @as(f64, @floatFromInt(std.Io.Clock.awake.now(std.testing.io).toNanoseconds() - t0)) / (@as(f64, @floatFromInt(n_it * ops)) * 1e6);
                }
            }.run;

            const m_bf_m3 = bench(queue, p.lin_bf16, x, w_bf, null, y, la, (sh.n + 3) / 4, 1, 128, iters);
            const m_bf_nax = bench(queue, p.nax_lin_bf16.?, x, w_bf, null, y, la, (sh.n + 31) / 32, 1, 64, iters);
            const m_q8_m3 = bench(queue, p.lin_q8, x, w_q8, s_q8, y, la, (sh.n + 3) / 4, 1, 128, iters);
            const m_q8_sk2 = bench(queue, p.nax_lin_q8_m8.?, x, w_q8, s_q8, y, la, (sh.n + 15) / 16, 1, 64, iters);
            const m_q8_sk4 = bench(queue, p.nax_lin_q8_m8_sk4.?, x, w_q8, s_q8, y, la, (sh.n + 15) / 16, 1, 128, iters);
            const m_q8_k32 = bench(queue, p.nax_lin_q8_m8_sk4_k32.?, x, w_q8, s_q8, y, la, (sh.n + 15) / 16, 1, 128, iters);
            const m_q8_sk8 = bench(queue, p.nax_lin_q8_m8_sk8_k32.?, x, w_q8, s_q8, y, la, (sh.n + 15) / 16, 1, 256, iters);
            const m_q8_n32 = bench(queue, p.nax_lin_q8_m8_n32_sk4_k32.?, x, w_q8, s_q8, y, la, (sh.n + 31) / 32, 1, 128, iters);
            const m_q4_m3 = bench(queue, p.lin_q4, x, w_q4, s_q4, y, la, (sh.n + 3) / 4, 1, 128, iters);
            const m_q4_nax = bench(queue, p.nax_lin_q4_m8.?, x, w_q4, s_q4, y, la, (sh.n + 31) / 32, 1, 64, iters);

            const rf: f64 = @floatFromInt(sh.reps);
            tot_bf_m3 += m_bf_m3 * rf;
            tot_bf_nax += m_bf_nax * rf;
            tot_bf_hyb += (if (sh.n >= 2048) m_bf_nax else m_bf_m3) * rf;
            tot_q8_m3 += m_q8_m3 * rf;
            tot_q8_nax += m_q8_sk4 * rf;
            tot_q8_hyb += @min(@min(@min(m_q8_m3, m_q8_sk4), @min(m_q8_k32, m_q8_sk8)), m_q8_n32) * rf;
            tot_q4_m3 += m_q4_m3 * rf;
            tot_q4_nax += m_q4_nax * rf;
            tot_q4_hyb += (if (sh.n >= 4096) m_q4_nax else m_q4_m3) * rf;
            std.debug.print("DF2_BENCH {s} [{d}->{d} r=8]: q8(sk4_k64={d:.3} sk4_k32={d:.3} sk8_k32={d:.3} n32_sk4={d:.3}) ms\n", .{
                sh.name, sh.k, sh.n, m_q8_sk4, m_q8_k32, m_q8_sk8, m_q8_n32,
            });
            _ = m_q8_sk2;
        }
        std.debug.print("DF2_BENCH_5L_LINEARS: bf16(hyb={d:.2}) | q8(m3={d:.2} sk4_k64={d:.2} best={d:.2}) | q4(hyb={d:.2}) ms\n", .{
            tot_bf_hyb, tot_q8_m3, tot_q8_nax, tot_q8_hyb, tot_q4_hyb,
        });
    }
}

test "glm_loop dflash2: ringPlan and encodeRingCopy wrap-around and fail-closed shape refusals" {
    const t = std.testing;
    const c = gl.dflash2_config.Config{
        .layers = 2,
        .heads = 4,
        .kv_heads = 2,
        .head_dim = 8,
        .hidden = 32,
        .intermediate = 64,
        .vocab = 64,
        .window = 16,
        .block = 8,
        .mask = 63,
        .rank = 16,
        .topk = 8,
        .group = 8,
        .conv = 2,
        .tap_count = 2,
        .boundaries = .{ 1, 2, 0, 0, 0, 0, 0, 0 },
        .full = .{ false, true, false, false, false, false, false, false },
        .theta = 10000.0,
        .eps = 1e-5,
    };
    const max_ctx: u32 = 200;
    const kvw = c.kvWidth();
    const row_b: usize = @as(usize, kvw) * 2;
    const ring0: usize = c.ring(0, max_ctx); // SWA: alignForward(16 + 8, 128) = 128
    const ring1: usize = c.ring(1, max_ctx); // full: alignForward(200 + 8, 128) = 256
    try t.expectEqual(@as(usize, 128), ring0);
    try t.expectEqual(@as(usize, 256), ring1);

    // Fail-closed shape refusals.
    try t.expectError(error.GlmLoopSnapshotShape, gl.dflash2.Drafter.ringPlan(&c, max_ctx, 0, 8, 1, kvw, null));
    try t.expectError(error.GlmLoopSnapshotShape, gl.dflash2.Drafter.ringPlan(&c, max_ctx, 0, 8, 2, kvw + 1, null));
    try t.expectError(error.GlmLoopSnapshotShape, gl.dflash2.Drafter.ringPlan(&c, max_ctx, 8, 8, 2, kvw, null));
    try t.expectError(error.GlmLoopSnapshotShape, gl.dflash2.Drafter.ringPlan(&c, max_ctx, 9, 8, 2, kvw, null));
    try t.expectError(error.GlmLoopSnapshotShape, gl.dflash2.Drafter.ringPlan(&c, max_ctx, 0, 17, 2, kvw, null));
    const ok_p = try gl.dflash2.Drafter.ringPlan(&c, max_ctx, 2, 10, 2, kvw, null);
    try t.expectError(error.GlmLoopSnapshotShape, gl.dflash2.Drafter.ringPlan(&c, max_ctx, 2, 10, 2, kvw, ok_p.data_len - 1));
    try t.expectError(error.GlmLoopSnapshotShape, gl.dflash2.Drafter.ringPlan(&c, max_ctx, 2, 10, 2, kvw, ok_p.data_len + 1));

    const SliceBlit = struct {
        copies: usize = 0,
        pub fn copy(self: *@This(), src: []u8, src_off: usize, dst: []u8, dst_off: usize, len: usize) void {
            @memcpy(dst[dst_off .. dst_off + len], src[src_off .. src_off + len]);
            self.copies += 1;
        }
    };

    const Case = struct { from: u64, end: u64, expect_copies: usize };
    const cases = [_]Case{
        // Contiguous in both ring0 (128) and ring1 (256): 4 copies (2 layers * K/V).
        .{ .from = 2, .end = 10, .expect_copies = 4 },
        // Wraps ring0 (122..128 + 0..8) while contiguous in ring1 (122..136): 6 copies.
        .{ .from = 122, .end = 136, .expect_copies = 6 },
        // Wraps both ring0 (122..128 + 0..8) and ring1 (250..256 + 0..8): 8 copies.
        .{ .from = 250, .end = 264, .expect_copies = 8 },
    };

    for (cases) |cs| {
        const plan = try gl.dflash2.Drafter.ringPlan(&c, max_ctx, cs.from, cs.end, c.layers, kvw, null);
        var src_k = [2][]u8{
            try t.allocator.alloc(u8, ring0 * row_b),
            try t.allocator.alloc(u8, ring1 * row_b),
        };
        defer for (src_k) |b| t.allocator.free(b);
        var src_v = [2][]u8{
            try t.allocator.alloc(u8, ring0 * row_b),
            try t.allocator.alloc(u8, ring1 * row_b),
        };
        defer for (src_v) |b| t.allocator.free(b);
        var dst_k = [2][]u8{
            try t.allocator.alloc(u8, ring0 * row_b),
            try t.allocator.alloc(u8, ring1 * row_b),
        };
        defer for (dst_k) |b| t.allocator.free(b);
        var dst_v = [2][]u8{
            try t.allocator.alloc(u8, ring0 * row_b),
            try t.allocator.alloc(u8, ring1 * row_b),
        };
        defer for (dst_v) |b| t.allocator.free(b);
        const snap_buf = try t.allocator.alloc(u8, plan.data_len);
        defer t.allocator.free(snap_buf);

        for (0..2) |li| {
            @memset(src_k[li], 0xAA);
            @memset(src_v[li], 0xBB);
            @memset(dst_k[li], 0x00);
            @memset(dst_v[li], 0x00);
            const rcap: usize = c.ring(li, max_ctx);
            for (cs.from..cs.end) |pos| {
                const slot: usize = @intCast(pos % rcap);
                for (0..row_b) |bi| {
                    src_k[li][slot * row_b + bi] = @truncate((pos * 7 + li * 31 + bi) & 0xFF);
                    src_v[li][slot * row_b + bi] = @truncate((pos * 13 + li * 53 + bi + 9) & 0xFF);
                }
            }
        }

        var bl_save: SliceBlit = .{};
        gl.dflash2.Drafter.encodeRingCopy(&c, max_ctx, cs.from, plan, &src_k, &src_v, snap_buf, &bl_save, true);
        try t.expectEqual(cs.expect_copies, bl_save.copies);

        var bl_rest: SliceBlit = .{};
        gl.dflash2.Drafter.encodeRingCopy(&c, max_ctx, cs.from, plan, &dst_k, &dst_v, snap_buf, &bl_rest, false);
        try t.expectEqual(cs.expect_copies, bl_rest.copies);

        for (0..2) |li| {
            const rcap: usize = c.ring(li, max_ctx);
            for (cs.from..cs.end) |pos| {
                const slot: usize = @intCast(pos % rcap);
                try t.expectEqualSlices(u8, src_k[li][slot * row_b ..][0..row_b], dst_k[li][slot * row_b ..][0..row_b]);
                try t.expectEqualSlices(u8, src_v[li][slot * row_b ..][0..row_b], dst_v[li][slot * row_b ..][0..row_b]);
            }
        }
    }
}

test "glm_loop dflash2: confidence-gated 2-step chained drafting ring bounds, reach gate, and 15-row absorb" {
    const t = std.testing;
    const c = gl.dflash2_config.Config{
        .layers = 2,
        .heads = 4,
        .kv_heads = 2,
        .head_dim = 64,
        .hidden = 128,
        .intermediate = 256,
        .vocab = 512,
        .window = 16,
        .block = 8,
        .mask = 511,
        .rank = 64,
        .topk = 16,
        .group = 16,
        .conv = 2,
        .tap_count = 2,
        .boundaries = .{ 1, 2, 0, 0, 0, 0, 0, 0 },
        .full = .{ false, true, false, false, false, false, false, false },
        .theta = 10000.0,
        .eps = 1e-5,
    };

    try t.expectEqual(@as(u32, 14), c.chainedDepth());
    try t.expect(c.ring(0, 2048) >= c.span(0, 2048) + 2 * c.block);
    try t.expect(c.ring(1, 2048) >= c.span(1, 2048) + 2 * c.block);
    const szs = gl.dflash2_forward.Scratch.sizes(&c, 2048);
    try t.expectEqual(@as(usize, gl.dflash2_config.max_block) * c.tapWidth() * 2, szs[28]);

    // Confidence gate: confident 7-slot run triggers Pass 2; uncertain run skips with zero overhead.
    const hi_probs = [_]f32{ 0.98, 0.97, 0.96, 0.97, 0.96, 0.97, 0.98 };
    const lo_probs = [_]f32{ 0.80, 0.72, 0.65, 0.70, 0.68, 0.75, 0.70 };
    try t.expect(gl.dflash2.pass1Reach(&hi_probs, true) >= gl.dflash2.chain_min_reach);
    try t.expect(gl.dflash2.pass1Reach(&lo_probs, true) < gl.dflash2.chain_min_reach);
    try t.expect(gl.dflash2.pass1Reach(&hi_probs, false) >= gl.dflash2.chain_min_reach);
    try t.expect(gl.dflash2.pass1Reach(&lo_probs, false) < gl.dflash2.chain_min_reach);

    // GPU smoke: chained Pass 1 (anchor=6) + Pass 2 (anchor=13) + 15-row absorb (rows 6..21).
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const os = mtl.objc.osVersion();
    const lib = try mtl.Library.fromBytes(device, mtl.selectMetallib(metallib_mod, os.major, os.minor, device.tensorUnits()));
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    var p = try gl.dflash2_kernels.Pipelines.load(device, lib);
    defer p.deinit();

    var owned: std.ArrayList(mtl.Buffer) = .empty;
    defer {
        for (owned.items) |b| b.deinit();
        owned.deinit(t.allocator);
    }
    const mk = struct {
        fn bf(a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer), dev: mtl.Device, n: usize, seed: u64, scale: f32) !gl.weights.Ref {
            const b = try dev.buffer(@max(n * 2, 256), mtl.ResourceOptions.shared);
            errdefer b.deinit();
            fillBf16(b, n, seed, scale);
            try list.append(a, b);
            return .{ .buf = b, .off = 0 };
        }
        fn ones(a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer), dev: mtl.Device, n: usize) !gl.weights.Ref {
            const b = try dev.buffer(@max(n * 2, 256), mtl.ResourceOptions.shared);
            errdefer b.deinit();
            fillConstBf16(b, n, 1.0);
            try list.append(a, b);
            return .{ .buf = b, .off = 0 };
        }
        fn lin(a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer), dev: mtl.Device, n: usize, seed: u64, scale: f32) !gl.dflash2_weights.LinearW {
            return gl.dflash2_weights.LinearW.bf16(try bf(a, list, dev, n, seed, scale));
        }
    };
    const embed_ref = try mk.bf(t.allocator, &owned, device, @as(usize, c.vocab) * c.hidden, 0xDF800, 0.2);
    const lmh_ref = try mk.bf(t.allocator, &owned, device, @as(usize, c.vocab) * c.hidden, 0xDF801, 0.2);
    var dw: gl.dflash2_weights.Weights = .{
        .fc = try mk.lin(t.allocator, &owned, device, @as(usize, c.hidden) * c.tapWidth(), 0xDF802, 0.1),
        .hidden_norm = try mk.ones(t.allocator, &owned, device, c.hidden),
        .norm = try mk.ones(t.allocator, &owned, device, c.hidden),
        .hproj = try mk.lin(t.allocator, &owned, device, @as(usize, c.rank) * c.hidden, 0xDF803, 0.1),
        .pred_cb = try mk.bf(t.allocator, &owned, device, @as(usize, c.vocab) * c.rank, 0xDF804, 0.1),
        .succ_cb = try mk.bf(t.allocator, &owned, device, @as(usize, c.vocab) * c.rank, 0xDF805, 0.1),
    };
    for (0..c.layers) |li| {
        const s0: u64 = 0xDF810 + li * 20;
        dw.layers[li] = .{
            .in_norm = try mk.ones(t.allocator, &owned, device, c.hidden),
            .post_norm = try mk.ones(t.allocator, &owned, device, c.hidden),
            .q_norm = try mk.ones(t.allocator, &owned, device, c.head_dim),
            .k_norm = try mk.ones(t.allocator, &owned, device, c.head_dim),
            .q_proj = try mk.lin(t.allocator, &owned, device, @as(usize, c.qWidth()) * c.hidden, s0 + 1, 0.1),
            .k_proj = try mk.lin(t.allocator, &owned, device, @as(usize, c.kvWidth()) * c.hidden, s0 + 2, 0.1),
            .v_proj = try mk.lin(t.allocator, &owned, device, @as(usize, c.kvWidth()) * c.hidden, s0 + 3, 0.1),
            .o_proj = try mk.lin(t.allocator, &owned, device, @as(usize, c.hidden) * c.qWidth(), s0 + 4, 0.1),
            .gate_proj = try mk.lin(t.allocator, &owned, device, @as(usize, c.intermediate) * c.hidden, s0 + 5, 0.1),
            .up_proj = try mk.lin(t.allocator, &owned, device, @as(usize, c.intermediate) * c.hidden, s0 + 6, 0.1),
            .down_proj = try mk.lin(t.allocator, &owned, device, @as(usize, c.hidden) * c.intermediate, s0 + 7, 0.1),
            .attn_conv = .{
                .base = try mk.bf(t.allocator, &owned, device, 2 * @as(usize, c.conv) * c.hidden, s0 + 8, 0.2),
                .proj = try mk.lin(t.allocator, &owned, device, @as(usize, c.dynWidth()) * c.hidden, s0 + 9, 0.1),
            },
            .mlp_conv = .{
                .base = try mk.bf(t.allocator, &owned, device, 2 * @as(usize, c.conv) * c.hidden, s0 + 10, 0.2),
                .proj = try mk.lin(t.allocator, &owned, device, @as(usize, c.dynWidth()) * c.hidden, s0 + 11, 0.1),
            },
        };
    }
    const inv_freq = try gl.dflash2_weights.buildInvFreqBuf(device, c.head_dim, c.theta);
    defer inv_freq.deinit();
    var sc = try gl.dflash2_forward.Scratch.init(device, &c, 64);
    defer sc.deinit();
    var lane: gl.dflash2_forward.Lane = .{};
    defer lane.deinit();
    try lane.makeRings(device, &c, 64);

    const taps_buf = try device.buffer(@as(usize, 15) * c.tapWidth() * 2, mtl.ResourceOptions.shared);
    defer taps_buf.deinit();
    fillBf16(taps_buf, @as(usize, 15) * c.tapWidth(), 0xDF899, 0.3);

    const ctx = gl.dflash2_forward.RunCtx{
        .k = &k,
        .embed = embed_ref,
        .lm_head = .{ .w = lmh_ref, .out_dim = c.vocab, .in_dim = c.hidden },
        .config = &c,
        .weights = &dw,
        .inv_freq = inv_freq,
        .pipes = &p,
        .scratch = &sc,
        .max_ctx = 64,
        .allow_nax = true,
    };

    // Absorb 6 prompt rows, run Pass 1 at anchor=6, chained Pass 2 at anchor=13, then 15-row absorb at start=6.
    var p1_toks: [7]u32 = undefined;
    {
        const cb = queue.commandBufferUnretained();
        const e = cb.compute(.serial);
        try gl.dflash2_forward.encodeRound(ctx, e, &lane, .{ .taps = .{ .buf = taps_buf }, .start = 0, .rows = 6 }, 17, 6, 1.0);
        e.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
        lane.end = 6;
        @memcpy(&p1_toks, sc.seq.slice(u32, 8)[1..8]);
        for (p1_toks) |tok| try t.expect(tok < c.vocab);
    }
    {
        const cb = queue.commandBufferUnretained();
        const e = cb.compute(.serial);
        try gl.dflash2_forward.encodeBlock(ctx, e, &lane, p1_toks[6], 13, 1.0);
        e.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
        for (sc.seq.slice(u32, 8)[1..8]) |tok| try t.expect(tok < c.vocab);
        for (sc.probs.slice(f32, 7)) |pr| try t.expect(std.math.isFinite(pr) and pr >= 0.0 and pr <= 1.0);
    }
    {
        const cb = queue.commandBufferUnretained();
        const e = cb.compute(.serial);
        try gl.dflash2_forward.absorbRows(ctx, e, &lane, .{ .buf = taps_buf }, 6, 15);
        e.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }
}
