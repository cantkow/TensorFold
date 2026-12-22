//! Host refusal tests (0 GPU dispatches) and Metal GPU parity tests (NAX vs M3 vs FP64) for Ideogram 4.6 dev.
const std = @import("std");
const mtl = @import("metal");
const id46 = @import("ideogram46_metal");
const id46_metallib = @import("ideogram46_metallib");

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded = bits +% (0x7FFF + lsb);
    return @truncate(rounded >> 16);
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn bfRound(x: f32) f32 {
    return bf16ToF32(f32ToBf16(x));
}

fn fillDeterministicBf16(buf: []u16, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (buf) |*v| {
        const r = (rng.float(f32) * 2.0 - 1.0) * scale;
        v.* = f32ToBf16(r);
    }
}

test "ideogram46 NAX loader skips NAX pipelines on M1-M4 (tensorUnits=false) and loads on M5+" {
    const FakeDevice = struct {
        has_nax: bool,
        pub fn tensorUnits(self: @This()) bool {
            return self.has_nax;
        }
    };
    const Counter = struct { calls: usize = 0 };
    const FakePipe = struct {
        pub fn initOptional(_: FakeDevice, c: *Counter, _: []const u8, _: bool) !@This() {
            c.calls += 1;
            return .{};
        }
    };
    var m3_calls: Counter = .{};
    try std.testing.expect(id46.kernels.loadOptionalNax(FakePipe, FakeDevice{ .has_nax = false }, &m3_calls, "id46_gemm_bf16_nax") == null);
    try std.testing.expectEqual(@as(usize, 0), m3_calls.calls);

    var m5_calls: Counter = .{};
    try std.testing.expect(id46.kernels.loadOptionalNax(FakePipe, FakeDevice{ .has_nax = true }, &m5_calls, "id46_gemm_bf16_nax") != null);
    try std.testing.expectEqual(@as(usize, 1), m5_calls.calls);

    // Static guard: no unguarded mtl.Pipeline.init for any _nax kernel.
    const src = @embedFile("metal_kernels.zig");
    var it = std.mem.splitScalar(u8, src, '\n');
    while (it.next()) |line| {
        const trimmed = std.mem.trimStart(u8, line, " \t");
        if (std.mem.startsWith(u8, trimmed, "//")) continue;
        if (std.mem.indexOf(u8, trimmed, "mtl.Pipeline.init(") != null and std.mem.indexOf(u8, trimmed, "_nax") != null) {
            return error.UnguardedNaxPipelineLoad;
        }
    }
}

test "ideogram46 host bounds validation refuses invalid GEMM, Attention, and GroupNorm shapes fail-closed" {
    const K = id46.Kernels;
    const VK = id46.VaeKernels;
    // GEMM refusals
    try std.testing.expectError(error.InvalidShape, K.validateGemm(1024, 0, 1024, 0, 1024, 0, 0, 16, 16, 16, 2));
    try std.testing.expectError(error.InvalidShape, K.validateGemm(1024, 0, 1024, 0, 1024, 0, 16, 0, 16, 16, 2));
    try std.testing.expectError(error.InvalidShape, K.validateGemm(1024, 0, 1024, 0, 1024, 0, 16, 16, 0, 16, 2));
    try std.testing.expectError(error.InvalidShape, K.validateGemm(1024, 0, 1024, 0, 1024, 0, 16, 16, 16, 8, 2));
    try std.testing.expectError(error.BufferOutOfBounds, K.validateGemm(100, 0, 1024, 0, 1024, 0, 16, 16, 16, 16, 2));
    try std.testing.expectError(error.Overflow, K.validateGemm(1024, std.math.maxInt(usize) - 4, 1024, 0, 1024, 0, 4, 4, 4, 4, 2));

    // Attention refusals
    try std.testing.expectError(error.InvalidShape, K.validateAttn(1 << 20, 1 << 20, 1 << 20, 1 << 20, 0, 8, 2, 128, 0.1));
    try std.testing.expectError(error.InvalidShape, K.validateAttn(1 << 20, 1 << 20, 1 << 20, 1 << 20, 16, 7, 2, 128, 0.1));
    try std.testing.expectError(error.InvalidShape, K.validateAttn(1 << 20, 1 << 20, 1 << 20, 1 << 20, 16, 8, 2, 128, std.math.nan(f32)));
    try std.testing.expectError(error.BufferOutOfBounds, K.validateAttn(16, 1 << 20, 1 << 20, 1 << 20, 16, 8, 2, 128, 0.1));

    // GroupNorm(32) refusals
    const stats_ok = (32 * id46.vae_kernels.gn_max_stripes * 2 + 32) * 4;
    try std.testing.expectError(error.InvalidShape, VK.validateGroupNorm(1 << 20, 1 << 20, 1024, 1024, stats_ok, 0, 128));
    try std.testing.expectError(error.InvalidShape, VK.validateGroupNorm(1 << 20, 1 << 20, 1024, 1024, stats_ok, 16, 64));
    try std.testing.expectError(error.InvalidShape, VK.validateGroupNorm(1 << 20, 1 << 20, 1024, 1024, stats_ok, 16, 640));
    try std.testing.expectError(error.InvalidShape, VK.validateGroupNorm(1 << 20, 1 << 20, 1024, 1024, stats_ok, 16, 160));
    try std.testing.expectError(error.BufferOutOfBounds, VK.validateGroupNorm(1 << 20, 1 << 20, 1024, 1024, 16, 16, 128));
}

const GpuCtx = struct {
    device: mtl.Device,
    queue: mtl.Queue,
    lib: mtl.Library,
    k: id46.Kernels,
    vk: id46.VaeKernels,

    fn open() !?GpuCtx {
        if (id46_metallib.bytes.len == 0) return null;
        const device = mtl.Device.init() catch return null;
        errdefer device.deinit();
        const queue = device.queue4() catch try device.queue();
        errdefer queue.deinit();
        const lib = try mtl.Library.fromBytes(device, id46_metallib.bytes);
        errdefer lib.deinit();
        const k = try id46.Kernels.init(device, lib);
        errdefer {
            var owned = k;
            owned.deinit();
        }
        const vk = try id46.VaeKernels.init(device, lib);
        return .{ .device = device, .queue = queue, .lib = lib, .k = k, .vk = vk };
    }

    fn deinit(g: *GpuCtx) void {
        g.vk.deinit();
        g.k.deinit();
        g.lib.deinit();
        g.queue.deinit();
        g.device.deinit();
    }
};

test "ideogram46 Metal GPU parity: GEMM BF16 and F32 (NAX vs M3 vs CPU FP64) including unaligned VAE shapes" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var g = (try GpuCtx.open()) orelse return error.SkipZigTest;
    defer g.deinit();
    const a = std.testing.allocator;

    const shapes = [_][3]usize{
        .{ 1, 128, 256 }, // M=1 GEMV
        .{ 7, 3, 27 }, // VAE conv_out/conv_in edge shape (M3 fallback)
        .{ 33, 72, 128 }, // exercises 64x64x64 NAX partial tiles
        .{ 130, 264, 256 }, // exercises 128x128x64 NAX interior + partial tiles
    };
    for (shapes, 0..) |sh, si| {
        const m = sh[0];
        const n = sh[1];
        const k_dim = sh[2];
        const xb = try g.device.buffer(m * k_dim * 2, mtl.ResourceOptions.shared);
        defer xb.deinit();
        const wb = try g.device.buffer(n * k_dim * 2, mtl.ResourceOptions.shared);
        defer wb.deinit();
        const yb_nax = try g.device.buffer(m * n * 2, mtl.ResourceOptions.shared);
        defer yb_nax.deinit();
        const yb_m3 = try g.device.buffer(m * n * 2, mtl.ResourceOptions.shared);
        defer yb_m3.deinit();
        const yf_nax = try g.device.buffer(m * n * 4, mtl.ResourceOptions.shared);
        defer yf_nax.deinit();

        fillDeterministicBf16(xb.slice(u16, m * k_dim), 100 + si, 0.5);
        fillDeterministicBf16(wb.slice(u16, n * k_dim), 200 + si, 0.5);

        const cb = g.queue.commandBuffer();
        const enc = cb.compute(.serial);
        g.k.force_m3 = false;
        try g.k.gemmBf16(enc, xb, 0, wb, 0, yb_nax, 0, m, n, k_dim);
        try g.k.gemmF32(enc, xb, 0, wb, 0, yf_nax, 0, m, n, k_dim);
        g.k.force_m3 = true;
        try g.k.gemmBf16(enc, xb, 0, wb, 0, yb_m3, 0, m, n, k_dim);
        g.k.force_m3 = false;
        enc.end();
        cb.commit();
        cb.wait();
        try std.testing.expect(cb.failure() == null);

        const xs = xb.slice(u16, m * k_dim);
        const ws = wb.slice(u16, n * k_dim);
        const out_nax = yb_nax.slice(u16, m * n);
        const out_m3 = yb_m3.slice(u16, m * n);
        const out_f32 = yf_nax.slice(f32, m * n);
        const ref = try a.alloc(f64, m * n);
        defer a.free(ref);

        var max_err_nax: f64 = 0.0;
        var max_err_m3: f64 = 0.0;
        var max_err_f32: f64 = 0.0;
        for (0..m) |r| {
            for (0..n) |c| {
                var acc: f64 = 0.0;
                for (0..k_dim) |kk| acc += @as(f64, bf16ToF32(xs[r * k_dim + kk])) * @as(f64, bf16ToF32(ws[c * k_dim + kk]));
                ref[r * n + c] = acc;
                max_err_nax = @max(max_err_nax, @abs(@as(f64, bf16ToF32(out_nax[r * n + c])) - acc));
                max_err_m3 = @max(max_err_m3, @abs(@as(f64, bf16ToF32(out_m3[r * n + c])) - acc));
                max_err_f32 = @max(max_err_f32, @abs(@as(f64, out_f32[r * n + c]) - acc));
            }
        }
        try std.testing.expect(max_err_nax < 0.08);
        try std.testing.expect(max_err_m3 < 0.08);
        try std.testing.expect(max_err_f32 < 1e-3);
    }
}

test "ideogram46 Metal GPU parity: causal GQA D=128 (TE) and bidirectional D=256 (DiT) NAX vs M3 vs CPU FP64" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var g = (try GpuCtx.open()) orelse return error.SkipZigTest;
    defer g.deinit();
    const a = std.testing.allocator;

    // 1. Causal GQA D=128
    {
        const l: usize = 71;
        const h_q: usize = 8;
        const h_kv: usize = 2;
        const d: usize = 128;
        const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, d)));
        const qb = try g.device.buffer(h_q * l * d * 2, mtl.ResourceOptions.shared);
        defer qb.deinit();
        const kb = try g.device.buffer(h_kv * l * d * 2, mtl.ResourceOptions.shared);
        defer kb.deinit();
        const vb = try g.device.buffer(h_kv * l * d * 2, mtl.ResourceOptions.shared);
        defer vb.deinit();
        const onax = try g.device.buffer(l * h_q * d * 2, mtl.ResourceOptions.shared);
        defer onax.deinit();
        const om3 = try g.device.buffer(l * h_q * d * 2, mtl.ResourceOptions.shared);
        defer om3.deinit();
        fillDeterministicBf16(qb.slice(u16, h_q * l * d), 301, 0.4);
        fillDeterministicBf16(kb.slice(u16, h_kv * l * d), 302, 0.4);
        fillDeterministicBf16(vb.slice(u16, h_kv * l * d), 303, 0.4);

        const cb = g.queue.commandBuffer();
        const enc = cb.compute(.serial);
        g.k.force_m3 = false;
        try g.k.attnGqa128(enc, qb, kb, vb, onax, l, h_q, h_kv, scale);
        g.k.force_m3 = true;
        try g.k.attnGqa128(enc, qb, kb, vb, om3, l, h_q, h_kv, scale);
        g.k.force_m3 = false;
        enc.end();
        cb.commit();
        cb.wait();
        try std.testing.expect(cb.failure() == null);

        const qs = qb.slice(u16, h_q * l * d);
        const ks = kb.slice(u16, h_kv * l * d);
        const vs = vb.slice(u16, h_kv * l * d);
        const yn = onax.slice(u16, l * h_q * d);
        const ym = om3.slice(u16, l * h_q * d);
        const probs = try a.alloc(f64, l);
        defer a.free(probs);
        var max_nax: f64 = 0.0;
        var max_m3: f64 = 0.0;
        for (0..h_q) |h| {
            const kvh = h / (h_q / h_kv);
            for (0..l) |r| {
                var mx: f64 = -std.math.inf(f64);
                for (0..r + 1) |j| {
                    var dot: f64 = 0.0;
                    for (0..d) |di| dot += @as(f64, bf16ToF32(qs[(h * l + r) * d + di])) * @as(f64, bf16ToF32(ks[(kvh * l + j) * d + di]));
                    probs[j] = dot * scale;
                    mx = @max(mx, probs[j]);
                }
                var sum: f64 = 0.0;
                for (0..r + 1) |j| {
                    probs[j] = @exp(probs[j] - mx);
                    sum += probs[j];
                }
                for (0..d) |di| {
                    var acc: f64 = 0.0;
                    for (0..r + 1) |j| acc += (probs[j] / sum) * @as(f64, bf16ToF32(vs[(kvh * l + j) * d + di]));
                    const idx = (r * h_q + h) * d + di;
                    max_nax = @max(max_nax, @abs(@as(f64, bf16ToF32(yn[idx])) - acc));
                    max_m3 = @max(max_m3, @abs(@as(f64, bf16ToF32(ym[idx])) - acc));
                }
            }
        }
        try std.testing.expect(max_nax < 0.015);
        try std.testing.expect(max_m3 < 0.015);
    }

    // 2. Bidirectional D=256 (DiT)
    {
        const l: usize = 73;
        const heads: usize = 4;
        const d: usize = 256;
        const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, d)));
        const qb = try g.device.buffer(heads * l * d * 2, mtl.ResourceOptions.shared);
        defer qb.deinit();
        const kb = try g.device.buffer(heads * l * d * 2, mtl.ResourceOptions.shared);
        defer kb.deinit();
        const vb = try g.device.buffer(heads * l * d * 2, mtl.ResourceOptions.shared);
        defer vb.deinit();
        const onax = try g.device.buffer(l * heads * d * 2, mtl.ResourceOptions.shared);
        defer onax.deinit();
        const om3 = try g.device.buffer(l * heads * d * 2, mtl.ResourceOptions.shared);
        defer om3.deinit();
        fillDeterministicBf16(qb.slice(u16, heads * l * d), 401, 0.35);
        fillDeterministicBf16(kb.slice(u16, heads * l * d), 402, 0.35);
        fillDeterministicBf16(vb.slice(u16, heads * l * d), 403, 0.35);

        const cb = g.queue.commandBuffer();
        const enc = cb.compute(.serial);
        g.k.force_m3 = false;
        try g.k.attnD256(enc, qb, kb, vb, onax, l, heads, scale);
        g.k.force_m3 = true;
        try g.k.attnD256(enc, qb, kb, vb, om3, l, heads, scale);
        g.k.force_m3 = false;
        enc.end();
        cb.commit();
        cb.wait();
        try std.testing.expect(cb.failure() == null);

        const qs = qb.slice(u16, heads * l * d);
        const ks = kb.slice(u16, heads * l * d);
        const vs = vb.slice(u16, heads * l * d);
        const yn = onax.slice(u16, l * heads * d);
        const ym = om3.slice(u16, l * heads * d);
        const probs = try a.alloc(f64, l);
        defer a.free(probs);
        var max_nax: f64 = 0.0;
        var max_m3: f64 = 0.0;
        for (0..heads) |h| {
            for (0..l) |r| {
                var mx: f64 = -std.math.inf(f64);
                for (0..l) |j| {
                    var dot: f64 = 0.0;
                    for (0..d) |di| dot += @as(f64, bf16ToF32(qs[(h * l + r) * d + di])) * @as(f64, bf16ToF32(ks[(h * l + j) * d + di]));
                    probs[j] = dot * scale;
                    mx = @max(mx, probs[j]);
                }
                var sum: f64 = 0.0;
                for (0..l) |j| {
                    probs[j] = @exp(probs[j] - mx);
                    sum += probs[j];
                }
                for (0..d) |di| {
                    var acc: f64 = 0.0;
                    for (0..l) |j| acc += (probs[j] / sum) * @as(f64, bf16ToF32(vs[(h * l + j) * d + di]));
                    const idx = (r * heads + h) * d + di;
                    max_nax = @max(max_nax, @abs(@as(f64, bf16ToF32(yn[idx])) - acc));
                    max_m3 = @max(max_m3, @abs(@as(f64, bf16ToF32(ym[idx])) - acc));
                }
            }
        }
        try std.testing.expect(max_nax < 0.015);
        try std.testing.expect(max_m3 < 0.015);
    }
}

test "ideogram46 Metal GPU parity: DiT sandwich norm, final norm, and VAE deterministic GroupNorm32" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var g = (try GpuCtx.open()) orelse return error.SkipZigTest;
    defer g.deinit();

    // 1. DiT sandwich_add_mod_rmsnorm (H=4608, rows=3)
    {
        const rows: usize = 3;
        const h: usize = 4608;
        const xb = try g.device.buffer(rows * h * 2, mtl.ResourceOptions.shared);
        defer xb.deinit();
        const yb = try g.device.buffer(rows * h * 2, mtl.ResourceOptions.shared);
        defer yb.deinit();
        const w2b = try g.device.buffer(h * 2, mtl.ResourceOptions.shared);
        defer w2b.deinit();
        const gb = try g.device.buffer(h * 2, mtl.ResourceOptions.shared);
        defer gb.deinit();
        const wnb = try g.device.buffer(h * 2, mtl.ResourceOptions.shared);
        defer wnb.deinit();
        const snb = try g.device.buffer(h * 2, mtl.ResourceOptions.shared);
        defer snb.deinit();
        const outb = try g.device.buffer(rows * h * 2, mtl.ResourceOptions.shared);
        defer outb.deinit();

        fillDeterministicBf16(xb.slice(u16, rows * h), 501, 0.8);
        fillDeterministicBf16(yb.slice(u16, rows * h), 502, 0.8);
        fillDeterministicBf16(w2b.slice(u16, h), 503, 1.0);
        fillDeterministicBf16(gb.slice(u16, h), 504, 0.5);
        fillDeterministicBf16(wnb.slice(u16, h), 505, 1.0);
        fillDeterministicBf16(snb.slice(u16, h), 506, 0.4);

        const x_orig = try std.testing.allocator.dupe(u16, xb.slice(u16, rows * h));
        defer std.testing.allocator.free(x_orig);

        const cb = g.queue.commandBuffer();
        const enc = cb.compute(.serial);
        try g.k.sandwichAddModRmsnorm(enc, xb, yb, w2b, gb, 0, wnb, snb, 0, outb, rows, 1e-5);
        enc.end();
        cb.commit();
        cb.wait();
        try std.testing.expect(cb.failure() == null);

        const ys = yb.slice(u16, rows * h);
        const w2s = w2b.slice(u16, h);
        const gs = gb.slice(u16, h);
        const wns = wnb.slice(u16, h);
        const sns = snb.slice(u16, h);
        const xs_got = xb.slice(u16, rows * h);
        const os_got = outb.slice(u16, rows * h);

        var max_x: f64 = 0.0;
        var max_o: f64 = 0.0;
        for (0..rows) |r| {
            var yss: f64 = 0.0;
            for (0..h) |c| {
                const fv = @as(f64, bf16ToF32(ys[r * h + c]));
                yss += fv * fv;
            }
            const yinv: f32 = @floatCast(1.0 / @sqrt(yss / @as(f64, h) + 1e-5));
            var xss: f64 = 0.0;
            var x_new: [4608]f32 = undefined;
            for (0..h) |c| {
                const n0 = bfRound(bfRound(bf16ToF32(ys[r * h + c]) * yinv) * bf16ToF32(w2s[c]));
                const val = bfRound(bf16ToF32(x_orig[r * h + c]) + bfRound(bf16ToF32(gs[c]) * n0));
                x_new[c] = val;
                xss += @as(f64, val) * @as(f64, val);
                max_x = @max(max_x, @abs(@as(f64, bf16ToF32(xs_got[r * h + c])) - @as(f64, val)));
            }
            const xinv: f32 = @floatCast(1.0 / @sqrt(xss / @as(f64, h) + 1e-5));
            for (0..h) |c| {
                const nn = bfRound(x_new[c] * xinv) * bf16ToF32(wns[c]);
                const ov = bfRound(bfRound(nn) * (1.0 + bf16ToF32(sns[c])));
                max_o = @max(max_o, @abs(@as(f64, bf16ToF32(os_got[r * h + c])) - @as(f64, ov)));
            }
        }
        try std.testing.expect(max_x < 0.02);
        try std.testing.expect(max_o < 0.02);
    }

    // 2. VAE 3-pass deterministic GroupNorm(32) + Swish (n_pix=600, C=128)
    {
        const n_pix: usize = 600;
        const c: usize = 128;
        const gs: usize = c / 32;
        const stats_bytes = (32 * id46.vae_kernels.gn_max_stripes * 2 + 32) * 4;
        const xb = try g.device.buffer(n_pix * c * 2, mtl.ResourceOptions.shared);
        defer xb.deinit();
        const yb = try g.device.buffer(n_pix * c * 2, mtl.ResourceOptions.shared);
        defer yb.deinit();
        const gamb = try g.device.buffer(c * 2, mtl.ResourceOptions.shared);
        defer gamb.deinit();
        const betb = try g.device.buffer(c * 2, mtl.ResourceOptions.shared);
        defer betb.deinit();
        const statsb = try g.device.buffer(stats_bytes, mtl.ResourceOptions.shared);
        defer statsb.deinit();

        fillDeterministicBf16(xb.slice(u16, n_pix * c), 601, 1.5);
        fillDeterministicBf16(gamb.slice(u16, c), 602, 1.0);
        fillDeterministicBf16(betb.slice(u16, c), 603, 0.3);

        const cb = g.queue.commandBuffer();
        const enc = cb.compute(.serial);
        try g.vk.groupNorm(enc, xb, gamb, betb, yb, statsb, n_pix, c, 1e-6, true);
        enc.end();
        cb.commit();
        cb.wait();
        try std.testing.expect(cb.failure() == null);

        const xs = xb.slice(u16, n_pix * c);
        const ys = yb.slice(u16, n_pix * c);
        const gams = gamb.slice(u16, c);
        const bets = betb.slice(u16, c);

        var max_err: f64 = 0.0;
        for (0..32) |grp| {
            var sum: f64 = 0.0;
            for (0..n_pix) |p| for (0..gs) |j| {
                sum += @as(f64, bf16ToF32(xs[p * c + grp * gs + j]));
            };
            const mean = sum / @as(f64, @floatFromInt(n_pix * gs));
            var vsum: f64 = 0.0;
            for (0..n_pix) |p| for (0..gs) |j| {
                const dv = @as(f64, bf16ToF32(xs[p * c + grp * gs + j])) - mean;
                vsum += dv * dv;
            };
            const inv = 1.0 / @sqrt(vsum / @as(f64, @floatFromInt(n_pix * gs)) + 1e-6);
            for (0..n_pix) |p| for (0..gs) |j| {
                const ch = grp * gs + j;
                const v = (@as(f64, bf16ToF32(xs[p * c + ch])) - mean) * inv * @as(f64, bf16ToF32(gams[ch])) + @as(f64, bf16ToF32(bets[ch]));
                const sw = v / (1.0 + @exp(-v));
                max_err = @max(max_err, @abs(@as(f64, bf16ToF32(ys[p * c + ch])) - sw));
            };
        }
        try std.testing.expect(max_err < 0.02);
    }
}

test "ideogram46 Metal GPU determinism: NAX 128x128 GEMM and PNG encoding are bit-identical across repeats" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var g = (try GpuCtx.open()) orelse return error.SkipZigTest;
    defer g.deinit();

    const m: usize = 192;
    const n: usize = 256;
    const k_dim: usize = 512;
    const xb = try g.device.buffer(m * k_dim * 2, mtl.ResourceOptions.shared);
    defer xb.deinit();
    const wb = try g.device.buffer(n * k_dim * 2, mtl.ResourceOptions.shared);
    defer wb.deinit();
    const y1 = try g.device.buffer(m * n * 2, mtl.ResourceOptions.shared);
    defer y1.deinit();
    const y2 = try g.device.buffer(m * n * 2, mtl.ResourceOptions.shared);
    defer y2.deinit();
    fillDeterministicBf16(xb.slice(u16, m * k_dim), 701, 0.7);
    fillDeterministicBf16(wb.slice(u16, n * k_dim), 702, 0.7);

    const cb = g.queue.commandBuffer();
    const enc = cb.compute(.serial);
    try g.k.gemmBf16(enc, xb, 0, wb, 0, y1, 0, m, n, k_dim);
    try g.k.gemmBf16(enc, xb, 0, wb, 0, y2, 0, m, n, k_dim);
    enc.end();
    cb.commit();
    cb.wait();
    try std.testing.expect(cb.failure() == null);
    try std.testing.expectEqualSlices(u16, y1.slice(u16, m * n), y2.slice(u16, m * n));

    var rgb: [16 * 16 * 3]u8 = undefined;
    for (&rgb, 0..) |*v, i| v.* = @truncate(i * 29 + 7);
    const p1 = try id46.png.encode(std.testing.allocator, &rgb, 16, 16);
    defer std.testing.allocator.free(p1);
    const p2 = try id46.png.encode(std.testing.allocator, &rgb, 16, 16);
    defer std.testing.allocator.free(p2);
    try std.testing.expectEqualSlices(u8, p1, p2);
}
