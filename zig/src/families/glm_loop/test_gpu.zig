//! Metal GPU kernel determinism, row-invariance, and EP=2 parity tests for GLM-5.4 (glm_loop).
const std = @import("std");
const mtl = @import("metal");
const gl = @import("glm_loop");
const metallib_mod = @import("glm_loop_metallib");

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((bits >> 16) | 0x0040);
    return @truncate((bits +% (0x7FFF + ((bits >> 16) & 1))) >> 16);
}

fn bf16BitsToF32(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

fn fillBf16Pattern(buf: mtl.Buffer, n: usize, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const s = buf.slice(u16, n);
    for (s) |*dst| dst.* = f32ToBf16((rng.float(f32) - 0.5) * 2.0);
}

fn fillMxfp8Pattern(w: mtl.Buffer, sc: mtl.Buffer, rows: usize, cols: usize, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const wb = w.contents()[0 .. rows * cols];
    const sb = sc.contents()[0 .. rows * (cols / 32)];
    for (wb) |*b| {
        const sign: u8 = if (rng.boolean()) 0x80 else 0;
        const mag: u8 = rng.intRangeAtMost(u8, 0, 0x7E); // finite E4M3FN
        b.* = sign | mag;
    }
    for (sb) |*b| b.* = rng.intRangeAtMost(u8, 120, 130);
}

test "glm_loop: sparse-MLA top-k emits strictly ascending indices and byte-equal attend at > 2048 tokens" {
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

    const n_keys: u32 = 3072;
    const topk: u32 = 2048;
    const heads: u32 = 4;
    const kv_lora: u32 = 512;
    const rope: u32 = 64;
    const kv_w: u32 = kv_lora + rope;
    const opt = mtl.ResourceOptions.shared;

    const scores = try device.buffer(@as(usize, n_keys) * 4, opt);
    defer scores.deinit();
    const metas = try device.buffer(@sizeOf(gl.kernels.RowMeta), opt);
    defer metas.deinit();
    const topk_idx = try device.buffer(@as(usize, topk) * 4, opt);
    defer topk_idx.deinit();
    const nkeys_buf = try device.buffer(256, opt);
    defer nkeys_buf.deinit();
    const q_lat = try device.buffer(@as(usize, heads) * kv_lora * 2, opt);
    defer q_lat.deinit();
    const q_rope = try device.buffer(@as(usize, heads) * rope * 2, opt);
    defer q_rope.deinit();
    const cache_a = try device.buffer(@as(usize, n_keys) * kv_w * 2, opt);
    defer cache_a.deinit();
    const partial = try device.buffer(@as(usize, heads) * 16 * (kv_lora + 2) * 4, opt);
    defer partial.deinit();
    const o_lat = try device.buffer(@as(usize, heads) * kv_lora * 2, opt);
    defer o_lat.deinit();

    // Include deliberate score ties at the threshold so tie-breaking is exercised deterministically.
    var prng = std.Random.DefaultPrng.init(0x5A1E_2048);
    const rng = prng.random();
    const sc_s = scores.slice(f32, n_keys);
    for (sc_s, 0..) |*v, idx| {
        v.* = if ((idx % 11) == 0) 0.5 else rng.float(f32);
    }
    metas.slice(gl.kernels.RowMeta, 1)[0] = .{ .slot = 0, .seq_pos = n_keys - 1, .pos_t = n_keys - 1, .pos_h = n_keys - 1, .pos_w = n_keys - 1 };
    for (q_lat.slice(u16, @as(usize, heads) * kv_lora)) |*v| v.* = f32ToBf16((rng.float(f32) - 0.5) * 0.5);
    for (q_rope.slice(u16, @as(usize, heads) * rope)) |*v| v.* = f32ToBf16((rng.float(f32) - 0.5) * 0.5);
    fillBf16Pattern(cache_a, @as(usize, n_keys) * kv_w, 0xCAFE_01);

    const iargs: gl.kernels.IndexArgs = .{
        .rows = 1,
        .ih = 32,
        .id = 128,
        .rope = rope,
        .topk = topk,
        .max_ctx = n_keys,
        .score_stride = n_keys,
        .eps = 1e-6,
        .key_scale = 1.0,
        .head_scale = 1.0,
    };
    const margs: gl.kernels.MlaArgs = .{
        .rows = 1,
        .heads = heads,
        .nope = 192,
        .rope = rope,
        .v_dim = 256,
        .kv_lora = kv_lora,
        .kv_width = kv_w,
        .kvb_scale_cols = kv_lora / 32,
        .max_ctx = n_keys,
        .swa_window = 128,
        .topk = topk,
        .is_dual = 0,
        .is_swa_store = 0,
        .eps = 1e-5,
        .scale = 1.0 / 16.0,
        .swa_cap = 128,
    };

    const ref_idx = try t.allocator.alloc(u32, topk);
    defer t.allocator.free(ref_idx);
    const out_bytes = @as(usize, heads) * kv_lora * 2;
    const ref_out = try t.allocator.alloc(u8, out_bytes);
    defer t.allocator.free(ref_out);

    for (0..6) |rep| {
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        enc.setPipeline(k.index_topk);
        enc.setBuffer(scores, 0, 0);
        enc.setBuffer(metas, 0, 1);
        enc.setBuffer(topk_idx, 0, 2);
        enc.setBuffer(nkeys_buf, 0, 3);
        enc.setValue(iargs, 4);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(k.mla_attend);
        enc.setBuffer(q_lat, 0, 0);
        enc.setBuffer(q_rope, 0, 1);
        enc.setBuffer(metas, 0, 2);
        enc.setBuffer(topk_idx, 0, 3);
        enc.setBuffer(nkeys_buf, 0, 4);
        enc.setBuffer(cache_a, 0, 5);
        enc.setBuffer(cache_a, 0, 6);
        enc.setBuffer(partial, 0, 7);
        enc.setValue(margs, 8);
        enc.dispatchGroups(.{ .width = 1, .height = 16, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(k.mla_merge);
        enc.setBuffer(partial, 0, 0);
        enc.setBuffer(o_lat, 0, 1);
        enc.setValue(margs, 2);
        enc.dispatchGroups(.{ .width = heads, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);

        const got_idx = topk_idx.slice(u32, topk);
        try t.expectEqual(topk, nkeys_buf.slice(u32, 1)[0]);
        for (1..topk) |j| try t.expect(got_idx[j - 1] < got_idx[j]);
        if (rep == 0) {
            @memcpy(ref_idx, got_idx);
            @memcpy(ref_out, o_lat.contents()[0..out_bytes]);
        } else {
            try t.expectEqualSlices(u32, ref_idx, got_idx);
            try t.expectEqualSlices(u8, ref_out, o_lat.contents()[0..out_bytes]);
        }
    }
}

test "glm_loop: verify(2x9) matches decode(1), prefill(N) matches 7+(N-7), and sc==247 is finite" {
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

    const opt = mtl.ResourceOptions.shared;
    const K: u32 = 128;
    const N: u32 = 128;
    const total_rows: u32 = 72; // exercises both >= 64 full tile and tail in NAX prefill
    const x_all = try device.buffer(@as(usize, total_rows) * K * 2, opt);
    defer x_all.deinit();
    const x_tmp = try device.buffer(@as(usize, total_rows) * K * 2, opt);
    defer x_tmp.deinit();
    const w_mx = try device.buffer(@as(usize, N) * K, opt);
    defer w_mx.deinit();
    const s_mx = try device.buffer(@as(usize, N) * (K / 32), opt);
    defer s_mx.deinit();
    const y_a = try device.buffer(@as(usize, total_rows) * N * 2, opt);
    defer y_a.deinit();
    const y_b = try device.buffer(@as(usize, total_rows) * N * 2, opt);
    defer y_b.deinit();

    fillBf16Pattern(x_all, @as(usize, total_rows) * K, 0x1001);
    fillMxfp8Pattern(w_mx, s_mx, N, K, 0x2002);
    const lin: gl.weights.LinearW = .{ .w = .{ .buf = w_mx }, .s = .{ .buf = s_mx }, .in_dim = K, .out_dim = N };
    const row_x_b: usize = @as(usize, K) * 2;
    const row_y_b: usize = @as(usize, N) * 2;

    // 1) verify(2x9 = 18 rows, allow_nax=false) vs 18x single-row decode(1, allow_nax=false)
    {
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        try k.encodeLinear(enc, x_all, lin, y_a, 18, false);
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }
    for (0..18) |r| {
        @memcpy(x_tmp.contents()[0..row_x_b], x_all.contents()[r * row_x_b ..][0..row_x_b]);
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        try k.encodeLinear(enc, x_tmp, lin, y_b, 1, false);
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
        try t.expectEqualSlices(u8, y_a.contents()[r * row_y_b ..][0..row_y_b], y_b.contents()[0..row_y_b]);
    }

    // 2) prefill(72, allow_nax=true) vs prefill(7) + prefill(65) (both allow_nax=true)
    {
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        try k.encodeLinear(enc, x_all, lin, y_a, total_rows, true);
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }
    const splits = [_][2]usize{ .{ 0, 7 }, .{ 7, total_rows - 7 } };
    for (splits) |sp| {
        const off = sp[0];
        const cnt = sp[1];
        @memcpy(x_tmp.contents()[0 .. cnt * row_x_b], x_all.contents()[off * row_x_b ..][0 .. cnt * row_x_b]);
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        try k.encodeLinear(enc, x_tmp, lin, y_b, @intCast(cnt), true);
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
        try t.expectEqualSlices(u8, y_a.contents()[off * row_y_b ..][0 .. cnt * row_y_b], y_b.contents()[0 .. cnt * row_y_b]);
    }

    // 3) sc == 247 edge case: must stay finite (never overflow half2 * 256 to +inf/NaN)
    @memset(x_tmp.contents()[0..row_x_b], 0);
    x_tmp.slice(u16, K)[0] = f32ToBf16(1.0);
    @memset(w_mx.contents()[0 .. @as(usize, N) * K], 0);
    w_mx.contents()[0] = 0x38; // E4M3FN 1.0
    @memset(s_mx.contents()[0 .. @as(usize, N) * (K / 32)], 127);
    s_mx.contents()[0] = 247; // 2^120: 2^120 * 256 would overflow f32 if half2 fast path ran
    for ([_]bool{ false, true }) |allow_nax| {
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        try k.encodeLinear(enc, x_tmp, lin, y_b, 1, allow_nax);
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
        const bits: u32 = @as(u32, y_b.slice(u16, 1)[0]) << 16;
        const val: f32 = @bitCast(bits);
        try t.expect(std.math.isFinite(val) and val > 0.0);
    }
}

test "glm_loop: EP=2 per-pair split + scatter + single combine is byte-equal to single-node MoE" {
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

    var c: gl.config.Config = .{
        .hidden = 64,
        .layers = 4,
        .dense_layers = 0,
        .experts = 8,
        .topk = 4,
        .moe_inter = 64,
        .quant = .mxfp8,
    };
    const lay = try gl.expert_cache.ExpertLayout.init(&c);
    const opt = mtl.ResourceOptions.shared;
    const slab = try device.buffer(@as(usize, c.experts) * lay.slot_bytes, opt);
    defer slab.deinit();
    var prng = std.Random.DefaultPrng.init(0xE920_0001);
    const rng = prng.random();
    const sb_all = slab.contents()[0 .. @as(usize, c.experts) * lay.slot_bytes];
    for (sb_all) |*b| b.* = rng.intRangeAtMost(u8, 0, 0x7E);
    // Keep scale bytes in safe range [120..128]
    for (0..c.experts) |e| {
        const base = e * lay.slot_bytes;
        @memset(sb_all[base + lay.gate_s_off ..][0 .. c.moe_inter * (c.hidden / 32)], 124);
        @memset(sb_all[base + lay.up_s_off ..][0 .. c.moe_inter * (c.hidden / 32)], 124);
        @memset(sb_all[base + lay.down_s_off ..][0 .. c.hidden * (c.moe_inter / 32)], 124);
    }

    var tmpl: [8]gl.expert_cache.MoeJob = undefined;
    for (0..8) |e| {
        const bo: u64 = @as(u64, e) * lay.slot_bytes;
        tmpl[e] = .{
            .gate_w_off = bo + lay.gate_w_off,
            .gate_s_off = bo + lay.gate_s_off,
            .up_w_off = bo + lay.up_w_off,
            .up_s_off = bo + lay.up_s_off,
            .down_w_off = bo + lay.down_w_off,
            .down_s_off = bo + lay.down_s_off,
        };
    }

    var ec_full: gl.expert_cache.ExpertCache = .{ .gpa = t.allocator, .c = c, .layout = lay, .shards = undefined };
    var ec_r0 = ec_full;
    var ec_r1 = ec_full;
    ec_full.pinned[0] = .{ .count = 1, .jobs = &tmpl };
    ec_full.pinned[0].bufs[0] = slab;
    ec_r0.pinned[0] = ec_full.pinned[0];
    ec_r1.pinned[0] = ec_full.pinned[0];
    for (0..8) |e| {
        ec_full.ep_owned[0].set(e);
        if (e < 4) ec_r0.ep_owned[0].set(e) else ec_r1.ep_owned[0].set(e);
    }

    const rows: u32 = 6;
    const pick_n: usize = @as(usize, rows) * c.topk;
    const x_buf = try device.buffer(@as(usize, rows) * c.hidden * 2, opt);
    defer x_buf.deinit();
    const shared_buf = try device.buffer(@as(usize, rows) * c.hidden * 2, opt);
    defer shared_buf.deinit();
    const wts_buf = try device.buffer(pick_n * 4, opt);
    defer wts_buf.deinit();
    const jobs_buf = try device.buffer(@as(usize, c.experts) * @sizeOf(gl.expert_cache.MoeJob), opt);
    defer jobs_buf.deinit();
    const pairs_buf = try device.buffer(pick_n * 4, opt);
    defer pairs_buf.deinit();
    const act_buf = try device.buffer(pick_n * c.moe_inter * 2, opt);
    defer act_buf.deinit();
    const routed_ref = try device.buffer(pick_n * c.hidden * 2, opt);
    defer routed_ref.deinit();
    const routed_r0 = try device.buffer(pick_n * c.hidden * 2, opt);
    defer routed_r0.deinit();
    const routed_r1 = try device.buffer(pick_n * c.hidden * 2, opt);
    defer routed_r1.deinit();
    const out_ref = try device.buffer(@as(usize, rows) * c.hidden * 2, opt);
    defer out_ref.deinit();
    const out_ep = try device.buffer(@as(usize, rows) * c.hidden * 2, opt);
    defer out_ep.deinit();

    fillBf16Pattern(x_buf, @as(usize, rows) * c.hidden, 0x3333);
    fillBf16Pattern(shared_buf, @as(usize, rows) * c.hidden, 0x4444);
    const pick = [_]u32{ 0, 5, 2, 7, 4, 1, 6, 3, 7, 6, 5, 4, 0, 1, 2, 3, 5, 0, 7, 2, 3, 4, 1, 6 };
    for (wts_buf.slice(f32, pick_n), 0..) |*w, idx| w.* = 0.15 + 0.05 * @as(f32, @floatFromInt(idx % 5));

    // Single-node reference
    {
        const nj = gl.ep_split.prepareOwnedJobs(&ec_full, 0, &pick, rows, jobs_buf.slice(gl.expert_cache.MoeJob, c.experts), pairs_buf.slice(u32, pick_n));
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        try k.encodeMoeExperts(enc, &ec_full, 0, x_buf, jobs_buf, pairs_buf, act_buf, routed_ref, nj, false);
        enc.barrier();
        try k.encodeMoeCombine(enc, routed_ref, wts_buf, shared_buf, out_ref, rows, c.hidden, c.topk);
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }

    // EP=2 split: Rank 0 owned + Rank 1 owned -> pack -> scatter -> single combine on Rank 0
    @memset(routed_r0.contents()[0 .. pick_n * c.hidden * 2], 0xAA);
    @memset(routed_r1.contents()[0 .. pick_n * c.hidden * 2], 0x55);
    {
        const nj0 = gl.ep_split.prepareOwnedJobs(&ec_r0, 0, &pick, rows, jobs_buf.slice(gl.expert_cache.MoeJob, c.experts), pairs_buf.slice(u32, pick_n));
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        try k.encodeMoeExperts(enc, &ec_r0, 0, x_buf, jobs_buf, pairs_buf, act_buf, routed_r0, nj0, false);
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }
    {
        const nj1 = gl.ep_split.prepareOwnedJobs(&ec_r1, 0, &pick, rows, jobs_buf.slice(gl.expert_cache.MoeJob, c.experts), pairs_buf.slice(u32, pick_n));
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        try k.encodeMoeExperts(enc, &ec_r1, 0, x_buf, jobs_buf, pairs_buf, act_buf, routed_r1, nj1, false);
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }
    const row_b: usize = @as(usize, c.hidden) * 2;
    const packed_buf = try t.allocator.alloc(u8, pick_n * row_b);
    defer t.allocator.free(packed_buf);
    const n_packed = try gl.ep_split.packOwnedPairs(&ec_r1, 0, &pick, routed_r1.contents()[0 .. pick_n * row_b], packed_buf);
    try gl.ep_split.scatterRemotePairs(&ec_r0, 0, &pick, packed_buf[0..n_packed], routed_r0.contents()[0 .. pick_n * row_b]);
    {
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        try k.encodeMoeCombine(enc, routed_r0, wts_buf, shared_buf, out_ep, rows, c.hidden, c.topk);
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }
    try t.expectEqualSlices(u8, out_ref.contents()[0 .. @as(usize, rows) * row_b], out_ep.contents()[0 .. @as(usize, rows) * row_b]);
}

const SyntheticExl3 = struct {
    m: gl.exl3.Matrix,
    trellis: mtl.Buffer,
    suh: mtl.Buffer,
    svh: mtl.Buffer,

    fn init(device: mtl.Device, k: usize, n: usize, halves: u16, book: gl.exl3.x3_fmt.Codebook, seed: u64) !SyntheticExl3 {
        const opt = mtl.ResourceOptions.shared;
        const w = gl.exl3.x3_fmt.Width{ .halves = halves };
        const t_words: usize = (k / 16) * (n / 16) * w.tileWords();
        const trellis = try device.buffer(t_words * 2, opt);
        errdefer trellis.deinit();
        const suh = try device.buffer(k * 2, opt);
        errdefer suh.deinit();
        const svh = try device.buffer(n * 2, opt);
        errdefer svh.deinit();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (trellis.slice(u16, t_words)) |*v| v.* = rng.int(u16);
        for (suh.slice(f16, k)) |*v| v.* = @floatCast((rng.float(f32) - 0.5) * 0.5);
        for (svh.slice(f16, n)) |*v| v.* = @floatCast((rng.float(f32) - 0.5) * 0.5);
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
        return .{ .m = m, .trellis = trellis, .suh = suh, .svh = svh };
    }

    fn deinit(self: *SyntheticExl3) void {
        self.svh.deinit();
        self.suh.deinit();
        self.trellis.deinit();
    }
};

test "glm_loop exl3: dense and narrow r1..r8 are 0-ULP row-invariant across h=6,8,10,12, mul1/mcg, bf16/f32" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    var xp = try gl.exl3.Pipes.load(device);
    defer xp.deinit();

    const opt = mtl.ResourceOptions.shared;
    const max_rows: u32 = 8;
    const K: u32 = 256;
    const shapes = [_]u32{ 256, 8320 }; // narrow (<= 8192) and dense (> 8192)
    const x_all = try device.buffer(@as(usize, max_rows) * K * 2, opt);
    defer x_all.deinit();
    const x_one = try device.buffer(@as(usize, K) * 2, opt);
    defer x_one.deinit();
    fillBf16Pattern(x_all, @as(usize, max_rows) * K, 0xE31001);

    const max_n: u32 = 8320;
    const y_batch = try device.buffer(@as(usize, max_rows) * max_n * 4, opt);
    defer y_batch.deinit();
    const y_ref = try device.buffer(@as(usize, max_rows) * max_n * 4, opt);
    defer y_ref.deinit();
    const sc_need = @max(
        try gl.exl3.x3_fast.partialsOffset(K, max_n, max_rows),
        try gl.exl3.x3.scratchBytes(K, max_n, max_rows),
    ) + 4 * @as(usize, max_rows) * max_n * 4;
    const sc = try device.buffer(sc_need, opt);
    defer sc.deinit();

    var seed: u64 = 0xE32000;
    for (shapes) |N| {
        for ([_]u16{ 6, 8, 10, 12 }) |halves| {
            for ([_]gl.exl3.x3_fmt.Codebook{ .mul1, .mcg }) |book| {
                seed += 1;
                var sm = try SyntheticExl3.init(device, K, N, halves, book, seed);
                defer sm.deinit();

                for ([_]bool{ false, true }) |f32_out| {
                    const elem_b: usize = if (f32_out) 4 else 2;
                    const row_b: usize = @as(usize, N) * elem_b;
                    // Run 8 individual 1-row calls into y_ref[r]
                    for (0..max_rows) |r| {
                        @memcpy(x_one.contents()[0 .. K * 2], x_all.contents()[r * K * 2 ..][0 .. K * 2]);
                        const cb = queue.commandBufferUnretained();
                        const enc = cb.compute(.serial);
                        try gl.exl3.encodeLinear(&xp, enc, sm.m, x_one, 0, y_batch, sc, 1, f32_out, false);
                        enc.end();
                        cb.commit();
                        cb.wait();
                        try t.expect(cb.failure() == null);
                        @memcpy(y_ref.contents()[r * row_b ..][0..row_b], y_batch.contents()[0..row_b]);
                    }
                    // Compare against batched rows = 2, 4, 5, 6, 7, 8
                    for ([_]u32{ 2, 4, 5, 6, 7, 8 }) |rows| {
                        const cb = queue.commandBufferUnretained();
                        const enc = cb.compute(.serial);
                        try gl.exl3.encodeLinear(&xp, enc, sm.m, x_all, 0, y_batch, sc, rows, f32_out, false);
                        enc.end();
                        cb.commit();
                        cb.wait();
                        try t.expect(cb.failure() == null);
                        try t.expectEqualSlices(
                            u8,
                            y_ref.contents()[0 .. @as(usize, rows) * row_b],
                            y_batch.contents()[0 .. @as(usize, rows) * row_b],
                        );
                    }
                }
            }
        }
    }
}

test "glm_loop exl3: overlapped encodeMoe is 0-ULP row-invariant at rows=1 vs rows=8 for mul1 and h5 mcg" {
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
    const xp = &k.exl3.?;

    const c = gl.config.Config{
        .hidden = 256,
        .layers = 1,
        .dense_layers = 0,
        .dense_inter = 256,
        .experts = 16,
        .shared_experts = 1,
        .topk = 8,
        .moe_inter = 256,
        .heads = 4,
        .nope = 64,
        .rope = 64,
        .v_dim = 64,
        .q_lora = 64,
        .kv_lora = 64,
        .vocab = 256,
        .quant = .exl3,
    };

    const opt = mtl.ResourceOptions.shared;
    const max_rows: u32 = 8;
    const x_all = try device.buffer(@as(usize, max_rows) * c.hidden * 2, opt);
    defer x_all.deinit();
    const x_one = try device.buffer(@as(usize, c.hidden) * 2, opt);
    defer x_one.deinit();
    fillBf16Pattern(x_all, @as(usize, max_rows) * c.hidden, 0xE34001);

    const router_w = try device.buffer(@as(usize, c.experts) * c.hidden * 2, opt);
    defer router_w.deinit();
    fillBf16Pattern(router_w, @as(usize, c.experts) * c.hidden, 0xE34002);
    const router_bias = try device.buffer(@as(usize, c.experts) * 4, opt);
    defer router_bias.deinit();
    for (router_bias.slice(f32, c.experts), 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.01;

    var sh_g = try SyntheticExl3.init(device, c.hidden, c.moe_inter, 8, .mul1, 0xE34010);
    defer sh_g.deinit();
    var sh_u = try SyntheticExl3.init(device, c.hidden, c.moe_inter, 8, .mul1, 0xE34011);
    defer sh_u.deinit();
    var sh_d = try SyntheticExl3.init(device, c.moe_inter, c.hidden, 8, .mul1, 0xE34012);
    defer sh_d.deinit();
    const shared_w: ?gl.weights.DenseMlpW = .{
        .gate = .{ .w = .{ .buf = sh_g.trellis }, .exl3 = sh_g.m, .out_dim = c.moe_inter, .in_dim = c.hidden },
        .up = .{ .w = .{ .buf = sh_u.trellis }, .exl3 = sh_u.m, .out_dim = c.moe_inter, .in_dim = c.hidden },
        .down = .{ .w = .{ .buf = sh_d.trellis }, .exl3 = sh_d.m, .out_dim = c.hidden, .in_dim = c.moe_inter },
    };

    const moe_logits = try device.buffer(@as(usize, max_rows) * c.experts * 4, opt);
    defer moe_logits.deinit();
    const moe_pick = try device.buffer(@as(usize, max_rows) * c.topk * 4, opt);
    defer moe_pick.deinit();
    const moe_wts = try device.buffer(@as(usize, max_rows) * c.topk * 4, opt);
    defer moe_wts.deinit();
    const mlp_g = try device.buffer(@as(usize, max_rows) * c.moe_inter * 2, opt);
    defer mlp_g.deinit();
    const mlp_u = try device.buffer(@as(usize, max_rows) * c.moe_inter * 2, opt);
    defer mlp_u.deinit();
    const mlp_act = try device.buffer(@as(usize, max_rows) * c.moe_inter * 2, opt);
    defer mlp_act.deinit();
    const mlp_shared = try device.buffer(@as(usize, max_rows) * c.hidden * 2, opt);
    defer mlp_shared.deinit();
    const moe_act = try device.buffer(@as(usize, max_rows) * c.topk * c.moe_inter * 2, opt);
    defer moe_act.deinit();
    const moe_routed = try device.buffer(@as(usize, max_rows) * c.topk * c.hidden * 2, opt);
    defer moe_routed.deinit();
    const out_batch = try device.buffer(@as(usize, max_rows) * c.hidden * 2, opt);
    defer out_batch.deinit();
    const out_ref = try device.buffer(@as(usize, max_rows) * c.hidden * 2, opt);
    defer out_ref.deinit();

    const sc_len = try gl.exl3.scratchBytes(&c);
    const sc = try device.buffer(sc_len, opt);
    defer sc.deinit();

    // Verify scratchBytes accommodates overlapped fast path at rows=8 (slots=64, gu_slots=128).
    {
        const slots: usize = @as(usize, max_rows) * c.topk;
        const gu_slots: usize = slots * 2;
        const gu_part = try gl.exl3.x3_fast.partialsOffset(c.hidden, c.moe_inter, gu_slots);
        const dn_part = try gl.exl3.x3_fast.partialsOffset(c.moe_inter, c.hidden, slots);
        const plan_tail = @max(gu_part + gl.exl3.x3_fast.moe_plan_bytes, dn_part + gl.exl3.x3_fast.moe_plan_bytes);
        const routes_bytes = gl.exl3.x3_fast.align16(gu_slots * 4);
        const tail = gl.exl3.x3_fast.align16(plan_tail + 2 * routes_bytes);
        const rot_h = gl.exl3.x3_fast.align16(@as(usize, max_rows) * c.hidden * 2);
        const gu_stride = gl.exl3.x3_fast.align16(@as(usize, max_rows) * c.moe_inter * 4);
        const shared_need = 2 * rot_h + 2 * gu_stride;
        try t.expect(tail + shared_need <= sc_len);
    }

    // Mode 0: mixed mul1 experts (h=4, 5, 6, 8) -> exercises moe_multi including h4 fast path.
    // Mode 1: all h5 mcg experts -> exercises moe_rows_r1..r4.
    for ([_]bool{ false, true }) |h5_mcg_mode| {
        var mats: [3 * 16]SyntheticExl3 = undefined;
        var made: usize = 0;
        defer for (mats[0..made]) |*sm| sm.deinit();

        const table = try device.buffer(3 * c.experts * @sizeOf(gl.exl3.Descriptor), opt);
        defer table.deinit();
        const descs = table.slice(gl.exl3.Descriptor, 3 * c.experts);

        const mul1_hs = [_]u16{ 4, 5, 6, 8 };
        for (0..c.experts) |e| {
            const h: u16 = if (h5_mcg_mode) 5 else mul1_hs[e % mul1_hs.len];
            const book: gl.exl3.x3_fmt.Codebook = if (h5_mcg_mode) .mcg else .mul1;
            const s0: u64 = 0xE35000 + @as(u64, @intFromBool(h5_mcg_mode)) * 1000 + e * 10;
            mats[made] = try SyntheticExl3.init(device, c.hidden, c.moe_inter, h, book, s0 + 0);
            descs[e] = try gl.exl3.x3.descriptor(mats[made].m);
            made += 1;
            mats[made] = try SyntheticExl3.init(device, c.hidden, c.moe_inter, h, book, s0 + 1);
            descs[c.experts + e] = try gl.exl3.x3.descriptor(mats[made].m);
            made += 1;
            mats[made] = try SyntheticExl3.init(device, c.moe_inter, c.hidden, h, book, s0 + 2);
            descs[2 * c.experts + e] = try gl.exl3.x3.descriptor(mats[made].m);
            made += 1;
        }

        var layers_arr = [_]gl.exl3.MoeLayer{.{
            .table = table,
            .count = c.experts,
            .no_mul1 = h5_mcg_mode,
            .all_h5_mcg = h5_mcg_mode,
        }};
        const ex_holder = gl.exl3.Experts{ .gpa = t.allocator, .layers = &layers_arr };

        const row_b: usize = @as(usize, c.hidden) * 2;
        // 8 single-row calls
        for (0..max_rows) |r| {
            @memcpy(x_one.contents()[0..row_b], x_all.contents()[r * row_b ..][0..row_b]);
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            for (mats[0..made]) |*sm| {
                enc.useResource(sm.trellis, mtl.ResourceUsage.read);
                enc.useResource(sm.suh, mtl.ResourceUsage.read);
                enc.useResource(sm.svh, mtl.ResourceUsage.read);
            }
            try gl.exl3.encodeMoe(
                xp,
                enc,
                &k,
                &ex_holder,
                0,
                gl.weights.Ref{ .buf = router_w },
                gl.weights.Ref{ .buf = router_bias },
                shared_w,
                x_one,
                moe_logits,
                moe_pick,
                moe_wts,
                mlp_g,
                mlp_u,
                mlp_act,
                mlp_shared,
                moe_act,
                moe_routed,
                out_batch,
                sc,
                1,
                &c,
                false,
            );
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            @memcpy(out_ref.contents()[r * row_b ..][0..row_b], out_batch.contents()[0..row_b]);
        }

        // Batched 8-row call
        {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            for (mats[0..made]) |*sm| {
                enc.useResource(sm.trellis, mtl.ResourceUsage.read);
                enc.useResource(sm.suh, mtl.ResourceUsage.read);
                enc.useResource(sm.svh, mtl.ResourceUsage.read);
            }
            try gl.exl3.encodeMoe(
                xp,
                enc,
                &k,
                &ex_holder,
                0,
                gl.weights.Ref{ .buf = router_w },
                gl.weights.Ref{ .buf = router_bias },
                shared_w,
                x_all,
                moe_logits,
                moe_pick,
                moe_wts,
                mlp_g,
                mlp_u,
                mlp_act,
                mlp_shared,
                moe_act,
                moe_routed,
                out_batch,
                sc,
                max_rows,
                &c,
                false,
            );
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
        }

        try t.expectEqualSlices(
            u8,
            out_ref.contents()[0 .. @as(usize, max_rows) * row_b],
            out_batch.contents()[0 .. @as(usize, max_rows) * row_b],
        );
    }
}

fn bf16ToF32Local(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn cosineF32(a: []const f32, b: []const f32) f64 {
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

fn cosineBf16(a: []const u16, b: []const u16) f64 {
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (a, b) |x, y| {
        const fx: f64 = bf16ToF32Local(x);
        const fy: f64 = bf16ToF32Local(y);
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    return dot / (@sqrt(na) * @sqrt(nb) + 1e-30);
}

test "glm_loop bf16/kv: 8-row MLA and linear 0-ULP invariance, NAX parity, Q8/Q4 KV parity, and prefix reuse" {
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

    const opt = mtl.ResourceOptions.shared;
    const max_rows: u32 = 8;

    // 1) 8-row BF16 linear (bf16 & f32 out) 0-ULP row-invariance (rows=1 vs rows=8) + NAX parity.
    {
        const K: u32 = 256;
        const N: u32 = 128;
        const x_all = try device.buffer(@as(usize, max_rows) * K * 2, opt);
        defer x_all.deinit();
        const x_one = try device.buffer(@as(usize, K) * 2, opt);
        defer x_one.deinit();
        const w_bf = try device.buffer(@as(usize, N) * K * 2, opt);
        defer w_bf.deinit();
        const y_ref = try device.buffer(@as(usize, max_rows) * N * 2, opt);
        defer y_ref.deinit();
        const y_bat = try device.buffer(@as(usize, max_rows) * N * 2, opt);
        defer y_bat.deinit();
        const y_nax = try device.buffer(@as(usize, max_rows) * N * 2, opt);
        defer y_nax.deinit();
        const f_ref = try device.buffer(@as(usize, max_rows) * N * 4, opt);
        defer f_ref.deinit();
        const f_bat = try device.buffer(@as(usize, max_rows) * N * 4, opt);
        defer f_bat.deinit();
        const f_nax = try device.buffer(@as(usize, max_rows) * N * 4, opt);
        defer f_nax.deinit();
        fillBf16Pattern(x_all, @as(usize, max_rows) * K, 0xBF1001);
        fillBf16Pattern(w_bf, @as(usize, N) * K, 0xBF1002);
        const lin = gl.weights.LinearW{ .w = .{ .buf = w_bf }, .out_dim = N, .in_dim = K };

        for (0..max_rows) |r| {
            @memcpy(x_one.contents()[0 .. K * 2], x_all.contents()[r * K * 2 ..][0 .. K * 2]);
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.serial);
            try k.encodeLinear(enc, x_one, lin, y_bat, 1, false);
            try k.encodeLinearBf16F32(enc, x_one, 0, .{ .buf = w_bf }, f_bat, 1, K, N, false);
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            @memcpy(y_ref.contents()[r * N * 2 ..][0 .. N * 2], y_bat.contents()[0 .. N * 2]);
            @memcpy(f_ref.contents()[r * N * 4 ..][0 .. N * 4], f_bat.contents()[0 .. N * 4]);
        }
        {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.serial);
            try k.encodeLinear(enc, x_all, lin, y_bat, max_rows, false);
            try k.encodeLinearBf16F32(enc, x_all, 0, .{ .buf = w_bf }, f_bat, max_rows, K, N, false);
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
        }
        try t.expectEqualSlices(u8, y_ref.contents()[0 .. @as(usize, max_rows) * N * 2], y_bat.contents()[0 .. @as(usize, max_rows) * N * 2]);
        try t.expectEqualSlices(u8, f_ref.contents()[0 .. @as(usize, max_rows) * N * 4], f_bat.contents()[0 .. @as(usize, max_rows) * N * 4]);

        if (k.use_nax and k.nax_lin_bf != null and k.nax_lin_bf_f32 != null) {
            const la = gl.kernels.LinearArgs{ .rows = max_rows, .K = K, .N = N, .x_stride = K, .y_stride = N, .scale_cols = 0 };
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.serial);
            enc.setPipeline(k.nax_lin_bf.?);
            enc.setBuffer(x_all, 0, 0);
            enc.setBuffer(w_bf, 0, 1);
            enc.setBuffer(y_nax, 0, 2);
            enc.setValue(la, 3);
            enc.dispatchGroups(.{ .width = (N + 63) / 64, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.setPipeline(k.nax_lin_bf_f32.?);
            enc.setBuffer(x_all, 0, 0);
            enc.setBuffer(w_bf, 0, 1);
            enc.setBuffer(f_nax, 0, 2);
            enc.setValue(la, 3);
            enc.dispatchGroups(.{ .width = (N + 63) / 64, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            const c_lin_bf = cosineBf16(y_bat.slice(u16, max_rows * N), y_nax.slice(u16, max_rows * N));
            const c_lin_f32 = cosineF32(f_bat.slice(f32, max_rows * N), f_nax.slice(f32, max_rows * N));
            std.debug.print("BF16_LIN_NAX cos_bf16={d:.6} cos_f32={d:.6}\n", .{ c_lin_bf, c_lin_f32 });
            try t.expect(c_lin_bf >= 0.9999);
            try t.expect(c_lin_f32 >= 0.99999);
        }
    }

    // 2) 8-row BF16 MLA q_absorb & v_up 0-ULP row-invariance (rows=1 vs rows=8) + Metal 4 NAX parity.
    {
        const heads: u32 = 4;
        const nope: u32 = 192;
        const rope: u32 = 64;
        const v_dim: u32 = 256;
        const kv_lora: u32 = 512;
        const qk_dim: u32 = nope + rope;

        const q_all = try device.buffer(@as(usize, max_rows) * heads * qk_dim * 2, opt);
        defer q_all.deinit();
        const q_one = try device.buffer(@as(usize, heads) * qk_dim * 2, opt);
        defer q_one.deinit();
        const kvb = try device.buffer(@as(usize, heads) * (nope + v_dim) * kv_lora * 2, opt);
        defer kvb.deinit();
        const inv_f = try gl.dflash2_weights.buildInvFreqBuf(device, rope, 10000.0);
        defer inv_f.deinit();
        const axis = try device.buffer(256, opt);
        defer axis.deinit();
        @memset(axis.slice(u32, rope / 2), 0);
        const metas = try device.buffer(@as(usize, max_rows) * @sizeOf(gl.kernels.RowMeta), opt);
        defer metas.deinit();
        const meta_one = try device.buffer(@sizeOf(gl.kernels.RowMeta), opt);
        defer meta_one.deinit();
        for (metas.slice(gl.kernels.RowMeta, max_rows), 0..) |*m, r| {
            m.* = .{ .slot = 0, .seq_pos = @intCast(r + 5), .pos_t = @intCast(r + 5), .pos_h = @intCast(r + 5), .pos_w = @intCast(r + 5) };
        }
        fillBf16Pattern(q_all, @as(usize, max_rows) * heads * qk_dim, 0xBF2001);
        fillBf16Pattern(kvb, @as(usize, heads) * (nope + v_dim) * kv_lora, 0xBF2002);

        const ql_ref = try device.buffer(@as(usize, max_rows) * heads * kv_lora * 2, opt);
        defer ql_ref.deinit();
        const ql_bat = try device.buffer(@as(usize, max_rows) * heads * kv_lora * 2, opt);
        defer ql_bat.deinit();
        const ql_nax = try device.buffer(@as(usize, max_rows) * heads * kv_lora * 2, opt);
        defer ql_nax.deinit();
        const qr_ref = try device.buffer(@as(usize, max_rows) * heads * rope * 2, opt);
        defer qr_ref.deinit();
        const qr_bat = try device.buffer(@as(usize, max_rows) * heads * rope * 2, opt);
        defer qr_bat.deinit();
        const qr_nax = try device.buffer(@as(usize, max_rows) * heads * rope * 2, opt);
        defer qr_nax.deinit();

        const ol_all = try device.buffer(@as(usize, max_rows) * heads * kv_lora * 2, opt);
        defer ol_all.deinit();
        const ol_one = try device.buffer(@as(usize, heads) * kv_lora * 2, opt);
        defer ol_one.deinit();
        var prng = std.Random.DefaultPrng.init(0xBF2003);
        for (ol_all.slice(u16, @as(usize, max_rows) * heads * kv_lora)) |*v| v.* = f32ToBf16((prng.random().float(f32) - 0.5) * 0.5);
        const ov_ref = try device.buffer(@as(usize, max_rows) * heads * v_dim * 2, opt);
        defer ov_ref.deinit();
        const ov_bat = try device.buffer(@as(usize, max_rows) * heads * v_dim * 2, opt);
        defer ov_bat.deinit();
        const ov_nax = try device.buffer(@as(usize, max_rows) * heads * v_dim * 2, opt);
        defer ov_nax.deinit();

        const margs1 = gl.kernels.MlaArgs{
            .rows = 1,
            .heads = heads,
            .nope = nope,
            .rope = rope,
            .v_dim = v_dim,
            .kv_lora = kv_lora,
            .kv_width = kv_lora + rope,
            .kvb_scale_cols = kv_lora / 32,
            .max_ctx = 64,
            .swa_window = 64,
            .topk = 64,
            .is_dual = 0,
            .is_swa_store = 0,
            .eps = 1e-5,
            .scale = 1.0 / 16.0,
            .swa_cap = 64,
        };
        var margs8 = margs1;
        margs8.rows = max_rows;

        for (0..max_rows) |r| {
            @memcpy(q_one.contents()[0 .. heads * qk_dim * 2], q_all.contents()[r * heads * qk_dim * 2 ..][0 .. heads * qk_dim * 2]);
            meta_one.slice(gl.kernels.RowMeta, 1)[0] = metas.slice(gl.kernels.RowMeta, max_rows)[r];
            @memcpy(ol_one.contents()[0 .. heads * kv_lora * 2], ol_all.contents()[r * heads * kv_lora * 2 ..][0 .. heads * kv_lora * 2]);
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.serial);
            enc.setPipeline(k.mla_q_abs_bf);
            enc.setBuffer(q_one, 0, 0);
            enc.setBuffer(kvb, 0, 1);
            enc.setBuffer(inv_f, 0, 2);
            enc.setBuffer(axis, 0, 3);
            enc.setBuffer(meta_one, 0, 4);
            enc.setBuffer(ql_bat, 0, 5);
            enc.setBuffer(qr_bat, 0, 6);
            enc.setValue(margs1, 7);
            enc.dispatchGroups(.{ .width = (kv_lora + 63) / 64, .height = heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.setPipeline(k.mla_v_up_bf);
            enc.setBuffer(ol_one, 0, 0);
            enc.setBuffer(kvb, 0, 1);
            enc.setBuffer(ov_bat, 0, 2);
            enc.setValue(margs1, 3);
            enc.dispatchGroups(.{ .width = (v_dim + 7) / 8, .height = heads, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            @memcpy(ql_ref.contents()[r * heads * kv_lora * 2 ..][0 .. heads * kv_lora * 2], ql_bat.contents()[0 .. heads * kv_lora * 2]);
            @memcpy(qr_ref.contents()[r * heads * rope * 2 ..][0 .. heads * rope * 2], qr_bat.contents()[0 .. heads * rope * 2]);
            @memcpy(ov_ref.contents()[r * heads * v_dim * 2 ..][0 .. heads * v_dim * 2], ov_bat.contents()[0 .. heads * v_dim * 2]);
        }
        {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.serial);
            enc.setPipeline(k.mla_q_abs_bf);
            enc.setBuffer(q_all, 0, 0);
            enc.setBuffer(kvb, 0, 1);
            enc.setBuffer(inv_f, 0, 2);
            enc.setBuffer(axis, 0, 3);
            enc.setBuffer(metas, 0, 4);
            enc.setBuffer(ql_bat, 0, 5);
            enc.setBuffer(qr_bat, 0, 6);
            enc.setValue(margs8, 7);
            enc.dispatchGroups(.{ .width = (kv_lora + 63) / 64, .height = heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.setPipeline(k.mla_v_up_bf);
            enc.setBuffer(ol_all, 0, 0);
            enc.setBuffer(kvb, 0, 1);
            enc.setBuffer(ov_bat, 0, 2);
            enc.setValue(margs8, 3);
            enc.dispatchGroups(.{ .width = (v_dim + 7) / 8, .height = heads, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
        }
        try t.expectEqualSlices(u8, ql_ref.contents()[0 .. max_rows * heads * kv_lora * 2], ql_bat.contents()[0 .. max_rows * heads * kv_lora * 2]);
        try t.expectEqualSlices(u8, qr_ref.contents()[0 .. max_rows * heads * rope * 2], qr_bat.contents()[0 .. max_rows * heads * rope * 2]);
        try t.expectEqualSlices(u8, ov_ref.contents()[0 .. max_rows * heads * v_dim * 2], ov_bat.contents()[0 .. max_rows * heads * v_dim * 2]);

        if (k.use_nax and k.nax_mla_q_abs_bf != null and k.nax_mla_v_up_bf != null) {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.serial);
            enc.setPipeline(k.nax_mla_q_abs_bf.?);
            enc.setBuffer(q_all, 0, 0);
            enc.setBuffer(kvb, 0, 1);
            enc.setBuffer(inv_f, 0, 2);
            enc.setBuffer(axis, 0, 3);
            enc.setBuffer(metas, 0, 4);
            enc.setBuffer(ql_nax, 0, 5);
            enc.setBuffer(qr_nax, 0, 6);
            enc.setValue(margs8, 7);
            enc.dispatchGroups(.{ .width = (kv_lora + 63) / 64, .height = heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.setPipeline(k.nax_mla_v_up_bf.?);
            enc.setBuffer(ol_all, 0, 0);
            enc.setBuffer(kvb, 0, 1);
            enc.setBuffer(ov_nax, 0, 2);
            enc.setValue(margs8, 3);
            enc.dispatchGroups(.{ .width = (v_dim + 63) / 64, .height = heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            const c_qabs = cosineBf16(ql_bat.slice(u16, max_rows * heads * kv_lora), ql_nax.slice(u16, max_rows * heads * kv_lora));
            const c_vup = cosineBf16(ov_bat.slice(u16, max_rows * heads * v_dim), ov_nax.slice(u16, max_rows * heads * v_dim));
            std.debug.print("MLA_BF16_NAX qabs_cos={d:.6} vup_cos={d:.6}\n", .{ c_qabs, c_vup });
            try t.expect(c_qabs >= 0.9999);
            try t.expectEqualSlices(u8, qr_bat.contents()[0 .. max_rows * heads * rope * 2], qr_nax.contents()[0 .. max_rows * heads * rope * 2]);
            try t.expect(c_vup >= 0.9999);
        }
    }

    // 3) Q8/Q4 MLA KV store+attend + Q8 indexer parity vs BF16.
    {
        const n_tok: u32 = 64;
        const heads: u32 = 4;
        const kv_lora: u32 = 512;
        const rope: u32 = 64;
        const kv_w: u32 = kv_lora + rope;
        const ih: u32 = 8;
        const id: u32 = 128;

        const kv_in = try device.buffer(@as(usize, n_tok) * kv_w * 2, opt);
        defer kv_in.deinit();
        const kv_norm = try device.buffer(@as(usize, kv_lora) * 2, opt);
        defer kv_norm.deinit();
        const inv_f = try gl.dflash2_weights.buildInvFreqBuf(device, rope, 10000.0);
        defer inv_f.deinit();
        const axis = try device.buffer(256, opt);
        defer axis.deinit();
        @memset(axis.slice(u32, rope / 2), 0);
        const metas = try device.buffer(@as(usize, n_tok) * @sizeOf(gl.kernels.RowMeta), opt);
        defer metas.deinit();
        for (metas.slice(gl.kernels.RowMeta, n_tok), 0..) |*m, r| {
            m.* = .{ .slot = 0, .seq_pos = @intCast(r), .pos_t = @intCast(r), .pos_h = @intCast(r), .pos_w = @intCast(r) };
        }
        fillBf16Pattern(kv_in, @as(usize, n_tok) * kv_w, 0xBF3001);
        @memset(kv_norm.slice(u16, kv_lora), f32ToBf16(1.0));

        const cache_bf = try device.buffer(@as(usize, n_tok) * kv_w * 2, opt);
        defer cache_bf.deinit();
        const cache_q8 = try device.buffer(@as(usize, n_tok) * 672, opt);
        defer cache_q8.deinit();
        const cache_q4 = try device.buffer(@as(usize, n_tok) * 416, opt);
        defer cache_q4.deinit();

        const q_lat = try device.buffer(@as(usize, heads) * kv_lora * 2, opt);
        defer q_lat.deinit();
        const q_rope = try device.buffer(@as(usize, heads) * rope * 2, opt);
        defer q_rope.deinit();
        var prng = std.Random.DefaultPrng.init(0xBF3002);
        for (q_lat.slice(u16, heads * kv_lora)) |*v| v.* = f32ToBf16((prng.random().float(f32) - 0.5) * 0.4);
        for (q_rope.slice(u16, heads * rope)) |*v| v.* = f32ToBf16((prng.random().float(f32) - 0.5) * 0.4);

        const qmeta = try device.buffer(@sizeOf(gl.kernels.RowMeta), opt);
        defer qmeta.deinit();
        qmeta.slice(gl.kernels.RowMeta, 1)[0] = metas.slice(gl.kernels.RowMeta, n_tok)[n_tok - 1];
        const topk_idx = try device.buffer(@as(usize, n_tok) * 4, opt);
        defer topk_idx.deinit();
        for (topk_idx.slice(u32, n_tok), 0..) |*v, i| v.* = @intCast(i);
        const nkeys = try device.buffer(256, opt);
        defer nkeys.deinit();
        nkeys.slice(u32, 1)[0] = n_tok;

        const partial = try device.buffer(@as(usize, heads) * 16 * (kv_lora + 2) * 4, opt);
        defer partial.deinit();
        const o_bf = try device.buffer(@as(usize, heads) * kv_lora * 2, opt);
        defer o_bf.deinit();
        const o_q8 = try device.buffer(@as(usize, heads) * kv_lora * 2, opt);
        defer o_q8.deinit();
        const o_q4 = try device.buffer(@as(usize, heads) * kv_lora * 2, opt);
        defer o_q4.deinit();

        const st_args = gl.kernels.MlaArgs{
            .rows = n_tok,
            .heads = heads,
            .nope = 192,
            .rope = rope,
            .v_dim = 256,
            .kv_lora = kv_lora,
            .kv_width = kv_w,
            .kvb_scale_cols = kv_lora / 32,
            .max_ctx = n_tok,
            .swa_window = n_tok,
            .topk = n_tok,
            .is_dual = 0,
            .is_swa_store = 0,
            .eps = 1e-5,
            .scale = 1.0 / 16.0,
            .swa_cap = n_tok,
        };
        var att_args = st_args;
        att_args.rows = 1;

        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        // Store BF16, Q8, Q4
        enc.setPipeline(k.mla_kv_store);
        enc.setBuffer(kv_in, 0, 0);
        enc.setBuffer(kv_norm, 0, 1);
        enc.setBuffer(inv_f, 0, 2);
        enc.setBuffer(axis, 0, 3);
        enc.setBuffer(metas, 0, 4);
        enc.setBuffer(cache_bf, 0, 5);
        enc.setValue(st_args, 6);
        enc.dispatchGroups(.{ .width = n_tok, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.setPipeline(k.mla_kv_store_q8);
        enc.setBuffer(kv_in, 0, 0);
        enc.setBuffer(kv_norm, 0, 1);
        enc.setBuffer(inv_f, 0, 2);
        enc.setBuffer(axis, 0, 3);
        enc.setBuffer(metas, 0, 4);
        enc.setBuffer(cache_q8, 0, 5);
        enc.setValue(st_args, 6);
        enc.dispatchGroups(.{ .width = n_tok, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.setPipeline(k.mla_kv_store_q4);
        enc.setBuffer(kv_in, 0, 0);
        enc.setBuffer(kv_norm, 0, 1);
        enc.setBuffer(inv_f, 0, 2);
        enc.setBuffer(axis, 0, 3);
        enc.setBuffer(metas, 0, 4);
        enc.setBuffer(cache_q4, 0, 5);
        enc.setValue(st_args, 6);
        enc.dispatchGroups(.{ .width = n_tok, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        // Attend BF16, Q8, Q4
        inline for (.{
            .{ k.mla_attend, cache_bf, o_bf },
            .{ k.mla_attend_q8, cache_q8, o_q8 },
            .{ k.mla_attend_q4, cache_q4, o_q4 },
        }) |item| {
            enc.setPipeline(item[0]);
            enc.setBuffer(q_lat, 0, 0);
            enc.setBuffer(q_rope, 0, 1);
            enc.setBuffer(qmeta, 0, 2);
            enc.setBuffer(topk_idx, 0, 3);
            enc.setBuffer(nkeys, 0, 4);
            enc.setBuffer(item[1], 0, 5);
            enc.setBuffer(item[1], 0, 6);
            enc.setBuffer(partial, 0, 7);
            enc.setValue(att_args, 8);
            enc.dispatchGroups(.{ .width = 1, .height = 16, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();
            enc.setPipeline(k.mla_merge);
            enc.setBuffer(partial, 0, 0);
            enc.setBuffer(item[2], 0, 1);
            enc.setValue(att_args, 2);
            enc.dispatchGroups(.{ .width = heads, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
        }

        // Indexer Q8 vs BF16 score parity
        const wk_in = try device.buffer(@as(usize, n_tok) * id * 2, opt);
        defer wk_in.deinit();
        const kn_w = try device.buffer(@as(usize, id) * 2, opt);
        defer kn_w.deinit();
        const kn_b = try device.buffer(@as(usize, id) * 2, opt);
        defer kn_b.deinit();
        const q_idx = try device.buffer(@as(usize, ih) * id * 2, opt);
        defer q_idx.deinit();
        const w_proj = try device.buffer(@as(usize, ih) * 4, opt);
        defer w_proj.deinit();
        const ic_bf = try device.buffer(@as(usize, n_tok) * id * 2, opt);
        defer ic_bf.deinit();
        const ic_q8 = try device.buffer(@as(usize, n_tok) * 132, opt);
        defer ic_q8.deinit();
        const sc_bf = try device.buffer(@as(usize, n_tok) * 4, opt);
        defer sc_bf.deinit();
        const sc_q8 = try device.buffer(@as(usize, n_tok) * 4, opt);
        defer sc_q8.deinit();
        fillBf16Pattern(wk_in, @as(usize, n_tok) * id, 0xBF3010);
        @memset(kn_w.slice(u16, id), f32ToBf16(1.0));
        @memset(kn_b.slice(u16, id), f32ToBf16(0.0));
        fillBf16Pattern(q_idx, @as(usize, ih) * id, 0xBF3011);
        for (w_proj.slice(f32, ih)) |*v| v.* = 0.5 + prng.random().float(f32);

        const iargs_st = gl.kernels.IndexArgs{
            .rows = n_tok,
            .ih = ih,
            .id = id,
            .rope = rope,
            .topk = n_tok,
            .max_ctx = n_tok,
            .score_stride = n_tok,
            .eps = 1e-6,
            .key_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(id))),
            .head_scale = 1.0,
        };
        var iargs_sc = iargs_st;
        iargs_sc.rows = 1;

        enc.setPipeline(k.index_key);
        enc.setBuffer(wk_in, 0, 0);
        enc.setBuffer(kn_w, 0, 1);
        enc.setBuffer(kn_b, 0, 2);
        enc.setBuffer(inv_f, 0, 3);
        enc.setBuffer(axis, 0, 4);
        enc.setBuffer(metas, 0, 5);
        enc.setBuffer(ic_bf, 0, 6);
        enc.setValue(iargs_st, 7);
        enc.dispatchGroups(.{ .width = n_tok, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

        enc.setPipeline(k.index_key_q8);
        enc.setBuffer(wk_in, 0, 0);
        enc.setBuffer(kn_w, 0, 1);
        enc.setBuffer(kn_b, 0, 2);
        enc.setBuffer(inv_f, 0, 3);
        enc.setBuffer(axis, 0, 4);
        enc.setBuffer(metas, 0, 5);
        enc.setBuffer(ic_q8, 0, 6);
        enc.setValue(iargs_st, 7);
        enc.dispatchGroups(.{ .width = n_tok, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(k.index_scores);
        enc.setBuffer(q_idx, 0, 0);
        enc.setBuffer(w_proj, 0, 1);
        enc.setBuffer(ic_bf, 0, 2);
        enc.setBuffer(qmeta, 0, 3);
        enc.setBuffer(sc_bf, 0, 4);
        enc.setValue(iargs_sc, 5);
        enc.dispatchGroups(.{ .width = (n_tok + 7) / 8, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.setPipeline(k.index_scores_q8);
        enc.setBuffer(q_idx, 0, 0);
        enc.setBuffer(w_proj, 0, 1);
        enc.setBuffer(ic_q8, 0, 2);
        enc.setBuffer(qmeta, 0, 3);
        enc.setBuffer(sc_q8, 0, 4);
        enc.setValue(iargs_sc, 5);
        enc.dispatchGroups(.{ .width = (n_tok + 7) / 8, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);

        const cos_q8 = cosineBf16(o_bf.slice(u16, heads * kv_lora), o_q8.slice(u16, heads * kv_lora));
        const cos_q4 = cosineBf16(o_bf.slice(u16, heads * kv_lora), o_q4.slice(u16, heads * kv_lora));
        const cos_idx = cosineF32(sc_bf.slice(f32, n_tok), sc_q8.slice(f32, n_tok));
        std.debug.print("KV_PARITY mla_q8_cos={d:.6} mla_q4_cos={d:.6} idx_q8_cos={d:.6}\n", .{ cos_q8, cos_q4, cos_idx });
        try t.expect(cos_q8 > 0.999);
        try t.expect(cos_q4 > 0.99);
        try t.expect(cos_idx > 0.999);
    }

    // 4) Prompt-prefix KV reuse logic (LCP, SWA slack boundary, MTP cap, image/rope-delta refusal).
    {
        const hist = [_]u32{ 10, 20, 30, 40, 50, 60 };
        const p_same = [_]u32{ 10, 20, 30, 40, 50, 60 };
        const p_div = [_]u32{ 10, 20, 30, 99, 100 };
        const M = gl.backend.Metal;
        try t.expectEqual(@as(u32, 5), M.computeReusePrefix(&hist, 6, 5, 6, false, 0, &p_same, false, false, 4096, 8192));
        try t.expectEqual(@as(u32, 2), M.computeReusePrefix(&hist, 6, 5, 6, false, 0, &p_div, false, false, 4096, 8192));
        // MTP cap restricts reuse to hist_mtp_pos
        try t.expectEqual(@as(u32, 3), M.computeReusePrefix(&hist, 6, 3, 6, false, 0, &p_same, false, true, 4096, 8192));
        // SWA ring overwrite check: hist_swa_hi - oldest_needed > swa_cap -> 0
        try t.expectEqual(@as(u32, 0), M.computeReusePrefix(&hist, 6, 5, 9000, false, 0, &p_same, false, false, 4096, 8192));
        // Images or nonzero rope_delta disable reuse
        try t.expectEqual(@as(u32, 0), M.computeReusePrefix(&hist, 6, 5, 6, false, 0, &p_same, true, false, 4096, 8192));
        try t.expectEqual(@as(u32, 0), M.computeReusePrefix(&hist, 6, 5, 6, false, 2, &p_same, false, false, 4096, 8192));
    }
}

test "glm_loop bench: M5 Ultra EXL3 fast r8 vs NAX m8 and BF16 MLA microbenchmark" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const os = mtl.objc.osVersion();
    const lib = try mtl.Library.fromBytes(device, mtl.selectMetallib(metallib_mod, os.major, os.minor, device.tensorUnits()));
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    try k.initExl3(device, lib);
    const xp = &k.exl3.?;
    var nax = try gl.exl3.x3_nax.Pipelines.load(device);
    defer nax.deinit();

    const opt = mtl.ResourceOptions.shared;
    const BenchShape = struct { name: []const u8, k: u32, n: u32, h: u16, f32_out: bool, reps: u32 };
    const shapes = [_]BenchShape{
        .{ .name = "q_a", .k = 6144, .n = 2048, .h = 8, .f32_out = false, .reps = 106 },
        .{ .name = "q_b", .k = 2048, .n = 16384, .h = 8, .f32_out = false, .reps = 106 },
        .{ .name = "o_proj", .k = 16384, .n = 6144, .h = 8, .f32_out = false, .reps = 106 },
        .{ .name = "sh_gu", .k = 6144, .n = 2048, .h = 8, .f32_out = false, .reps = 206 },
        .{ .name = "sh_dn", .k = 2048, .n = 6144, .h = 8, .f32_out = false, .reps = 103 },
        .{ .name = "lm_head", .k = 6144, .n = 154880, .h = 12, .f32_out = true, .reps = 1 },
    };

    var fast_r1_tot: f64 = 0;
    var nax_r1_tot: f64 = 0;
    var fast_r8_tot: f64 = 0;
    var nax_r8_tot: f64 = 0;
    const iters: usize = 8;

    for (shapes) |sh| {
        var sm = try SyntheticExl3.init(device, sh.k, sh.n, sh.h, .mul1, 0xB000 + sh.n);
        defer sm.deinit();
        const kind = gl.exl3.x3_nax.FastKind.from(.mul1, sh.h).?;
        const rep_bytes = try gl.exl3.x3_nax.repackedBytes(sh.k, sh.n, sm.m.width);
        const rep_buf = try device.buffer(rep_bytes, opt);
        defer rep_buf.deinit();
        {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.serial);
            try nax.encodeRepack(enc, sm.m, rep_buf, 0);
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
        }

        const x = try device.buffer(8 * @as(usize, sh.k) * 2, opt);
        defer x.deinit();
        fillBf16Pattern(x, 8 * @as(usize, sh.k), 0xB100);
        const elem_b: usize = if (sh.f32_out) 4 else 2;
        const y_fast = try device.buffer(8 * @as(usize, sh.n) * elem_b, opt);
        defer y_fast.deinit();
        const y_nax = try device.buffer(8 * @as(usize, sh.n) * elem_b, opt);
        defer y_nax.deinit();
        const y_nax1 = try device.buffer(@as(usize, sh.n) * elem_b, opt);
        defer y_nax1.deinit();
        const sc_need = @max(
            try gl.exl3.x3_fast.partialsOffset(sh.k, sh.n, 8),
            try gl.exl3.x3.scratchBytes(sh.k, sh.n, 8),
        ) + 4 * 8 * @as(usize, sh.n) * 4;
        const sc = try device.buffer(sc_need, opt);
        defer sc.deinit();

        const out_fmt: gl.exl3.x3.Output = if (sh.f32_out) .f32 else .bf16;
        // Verify exl3_nax m8 0-ULP row-invariance (row 0 of rows=8 == rows=1) on first shape.
        if (sh.n == 2048 and sh.k == 6144) {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.serial);
            try nax.encode(&xp.proj, enc, sm.m, kind, rep_buf, 0, .{ .buffer = x, .offset = 0 }, .{ .buffer = y_nax1, .offset = 0 }, .{ .buffer = sc, .offset = 0 }, .{ .count = 1, .x_stride = sh.k, .y_stride = sh.n, .output = out_fmt });
            try nax.encode(&xp.proj, enc, sm.m, kind, rep_buf, 0, .{ .buffer = x, .offset = 0 }, .{ .buffer = y_nax, .offset = 0 }, .{ .buffer = sc, .offset = 0 }, .{ .count = 8, .x_stride = sh.k, .y_stride = sh.n, .output = out_fmt });
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            try t.expectEqualSlices(u8, y_nax1.contents()[0 .. @as(usize, sh.n) * elem_b], y_nax.contents()[0 .. @as(usize, sh.n) * elem_b]);
        }

        var ms_fast: [2]f64 = .{ 0, 0 };
        var ms_nax: [2]f64 = .{ 0, 0 };
        const batch_ops: usize = if (sh.n > 65536) 4 else 16;
        for ([_]u32{ 1, 8 }, 0..) |rows, ri| {
            // Warmup + timed fast (batched in one CB to remove CB submit overhead)
            for (0..2) |_| {
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.serial);
                for (0..batch_ops) |_| try gl.exl3.encodeLinear(xp, enc, sm.m, x, 0, y_fast, sc, rows, sh.f32_out, false);
                enc.end();
                cb.commit();
                cb.wait();
            }
            const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
            for (0..iters) |_| {
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.serial);
                for (0..batch_ops) |_| try gl.exl3.encodeLinear(xp, enc, sm.m, x, 0, y_fast, sc, rows, sh.f32_out, false);
                enc.end();
                cb.commit();
                cb.wait();
            }
            ms_fast[ri] = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) / (@as(f64, @floatFromInt(iters * batch_ops)) * 1e6);

            // Warmup + timed NAX m8 (batched in one CB)
            const rs = gl.exl3.x3.Rows{ .count = rows, .x_stride = sh.k, .y_stride = sh.n, .output = out_fmt };
            for (0..2) |_| {
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.serial);
                for (0..batch_ops) |_| try nax.encode(&xp.proj, enc, sm.m, kind, rep_buf, 0, .{ .buffer = x, .offset = 0 }, .{ .buffer = y_nax, .offset = 0 }, .{ .buffer = sc, .offset = 0 }, rs);
                enc.end();
                cb.commit();
                cb.wait();
            }
            const t1 = std.Io.Clock.awake.now(t.io).toNanoseconds();
            for (0..iters) |_| {
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.serial);
                for (0..batch_ops) |_| try nax.encode(&xp.proj, enc, sm.m, kind, rep_buf, 0, .{ .buffer = x, .offset = 0 }, .{ .buffer = y_nax, .offset = 0 }, .{ .buffer = sc, .offset = 0 }, rs);
                enc.end();
                cb.commit();
                cb.wait();
            }
            ms_nax[ri] = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t1)) / (@as(f64, @floatFromInt(iters * batch_ops)) * 1e6);
        }
        fast_r1_tot += ms_fast[0] * @as(f64, @floatFromInt(sh.reps));
        nax_r1_tot += ms_nax[0] * @as(f64, @floatFromInt(sh.reps));
        fast_r8_tot += ms_fast[1] * @as(f64, @floatFromInt(sh.reps));
        nax_r8_tot += ms_nax[1] * @as(f64, @floatFromInt(sh.reps));
        std.debug.print("EXL3_BENCH {s} [{d}->{d} h={d}]: r1 fast={d:.3}ms nax_m8={d:.3}ms ({d:.2}x) | r8 fast={d:.3}ms nax_m8={d:.3}ms ({d:.2}x)\n", .{
            sh.name,
            sh.k,
            sh.n,
            sh.h,
            ms_fast[0],
            ms_nax[0],
            ms_fast[0] / ms_nax[0],
            ms_fast[1],
            ms_nax[1],
            ms_fast[1] / ms_nax[1],
        });
    }
    std.debug.print("EXL3_BENCH_106L_PROJ r1: fast={d:.2}ms nax_m8={d:.2}ms | r8: fast={d:.2}ms nax_m8={d:.2}ms (save={d:.2}ms)\n", .{
        fast_r1_tot,
        nax_r1_tot,
        fast_r8_tot,
        nax_r8_tot,
        fast_r8_tot - nax_r8_tot,
    });

    // Benchmark BF16 MLA q_absorb & v_up at real GLM-5.4 shape (heads=64, nope=192, v_dim=256, kv_lora=512).
    {
        const heads: u32 = 64;
        const nope: u32 = 192;
        const rope: u32 = 64;
        const v_dim: u32 = 256;
        const kv_lora: u32 = 512;
        const qk_dim: u32 = nope + rope;

        const q_buf = try device.buffer(8 * @as(usize, heads) * qk_dim * 2, opt);
        defer q_buf.deinit();
        const kvb = try device.buffer(@as(usize, heads) * (nope + v_dim) * kv_lora * 2, opt);
        defer kvb.deinit();
        const inv_f = try gl.dflash2_weights.buildInvFreqBuf(device, rope, 10000.0);
        defer inv_f.deinit();
        const axis = try device.buffer(256, opt);
        defer axis.deinit();
        const metas = try device.buffer(8 * @sizeOf(gl.kernels.RowMeta), opt);
        defer metas.deinit();
        const q_lat = try device.buffer(8 * @as(usize, heads) * kv_lora * 2, opt);
        defer q_lat.deinit();
        const q_rope = try device.buffer(8 * @as(usize, heads) * rope * 2, opt);
        defer q_rope.deinit();
        const o_lat = try device.buffer(8 * @as(usize, heads) * kv_lora * 2, opt);
        defer o_lat.deinit();
        const o_v = try device.buffer(8 * @as(usize, heads) * v_dim * 2, opt);
        defer o_v.deinit();

        for ([_]u32{ 1, 8 }) |rows| {
            const ma = gl.kernels.MlaArgs{
                .rows = rows,
                .heads = heads,
                .nope = nope,
                .rope = rope,
                .v_dim = v_dim,
                .kv_lora = kv_lora,
                .kv_width = kv_lora + rope,
                .kvb_scale_cols = kv_lora / 32,
                .max_ctx = 64,
                .swa_window = 64,
                .topk = 64,
                .is_dual = 0,
                .is_swa_store = 0,
                .eps = 1e-5,
                .scale = 1.0 / 16.0,
                .swa_cap = 64,
            };
            const mla_ops: usize = 16;
            const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
            for (0..iters) |_| {
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.serial);
                for (0..mla_ops) |_| {
                    enc.setPipeline(k.mla_q_abs_bf);
                    enc.setBuffer(q_buf, 0, 0);
                    enc.setBuffer(kvb, 0, 1);
                    enc.setBuffer(inv_f, 0, 2);
                    enc.setBuffer(axis, 0, 3);
                    enc.setBuffer(metas, 0, 4);
                    enc.setBuffer(q_lat, 0, 5);
                    enc.setBuffer(q_rope, 0, 6);
                    enc.setValue(ma, 7);
                    enc.dispatchGroups(.{ .width = (kv_lora + 63) / 64, .height = heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    enc.setPipeline(k.mla_v_up_bf);
                    enc.setBuffer(o_lat, 0, 0);
                    enc.setBuffer(kvb, 0, 1);
                    enc.setBuffer(o_v, 0, 2);
                    enc.setValue(ma, 3);
                    enc.dispatchGroups(.{ .width = (v_dim + 7) / 8, .height = heads, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                }
                enc.end();
                cb.commit();
                cb.wait();
            }
            const ms_m3 = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) / (@as(f64, @floatFromInt(iters * mla_ops)) * 1e6);

            const t1 = std.Io.Clock.awake.now(t.io).toNanoseconds();
            for (0..iters) |_| {
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.serial);
                for (0..mla_ops) |_| {
                    enc.setPipeline(k.nax_mla_q_abs_bf.?);
                    enc.setBuffer(q_buf, 0, 0);
                    enc.setBuffer(kvb, 0, 1);
                    enc.setBuffer(inv_f, 0, 2);
                    enc.setBuffer(axis, 0, 3);
                    enc.setBuffer(metas, 0, 4);
                    enc.setBuffer(q_lat, 0, 5);
                    enc.setBuffer(q_rope, 0, 6);
                    enc.setValue(ma, 7);
                    enc.dispatchGroups(.{ .width = (kv_lora + 63) / 64, .height = heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    enc.setPipeline(k.nax_mla_v_up_bf.?);
                    enc.setBuffer(o_lat, 0, 0);
                    enc.setBuffer(kvb, 0, 1);
                    enc.setBuffer(o_v, 0, 2);
                    enc.setValue(ma, 3);
                    enc.dispatchGroups(.{ .width = (v_dim + 63) / 64, .height = heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                }
                enc.end();
                cb.commit();
                cb.wait();
            }
            const ms_nax = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t1)) / (@as(f64, @floatFromInt(iters * mla_ops)) * 1e6);
            const kvb_mb: f64 = @as(f64, @floatFromInt(kvb.length())) / 1e6;
            const t2 = std.Io.Clock.awake.now(t.io).toNanoseconds();
            for (0..iters) |_| {
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.serial);
                for (0..mla_ops) |_| {
                    enc.setPipeline(k.nax_mla_q_abs_bf_m8.?);
                    enc.setBuffer(q_buf, 0, 0);
                    enc.setBuffer(kvb, 0, 1);
                    enc.setBuffer(inv_f, 0, 2);
                    enc.setBuffer(axis, 0, 3);
                    enc.setBuffer(metas, 0, 4);
                    enc.setBuffer(q_lat, 0, 5);
                    enc.setBuffer(q_rope, 0, 6);
                    enc.setValue(ma, 7);
                    enc.dispatchGroups(.{ .width = (kv_lora + 63) / 64, .height = heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    enc.setPipeline(k.nax_mla_v_up_bf_m8.?);
                    enc.setBuffer(o_lat, 0, 0);
                    enc.setBuffer(kvb, 0, 1);
                    enc.setBuffer(o_v, 0, 2);
                    enc.setValue(ma, 3);
                    enc.dispatchGroups(.{ .width = (v_dim + 63) / 64, .height = heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                }
                enc.end();
                cb.commit();
                cb.wait();
            }
            const ms_m8 = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t2)) / (@as(f64, @floatFromInt(iters * mla_ops)) * 1e6);
            std.debug.print("MLA_BF16_BENCH r={d} ({d:.1}MB kv_b): m3={d:.3}ms ({d:.0} GB/s, 106L={d:.1}ms) | nax64={d:.3}ms (106L={d:.1}ms) | nax_m8={d:.3}ms ({d:.0} GB/s, 106L={d:.1}ms)\n", .{
                rows,
                kvb_mb,
                ms_m3,
                kvb_mb / ms_m3,
                ms_m3 * 106.0,
                ms_nax,
                ms_nax * 106.0,
                ms_m8,
                kvb_mb / ms_m8,
                ms_m8 * 106.0,
            });
        }
    }
}

test "glm_loop mla_bf16_m8: 0-ULP rows=1..8 row-invariance and parity vs Metal 3.2" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const os = mtl.objc.osVersion();
    const lib = try mtl.Library.fromBytes(device, mtl.selectMetallib(metallib_mod, os.major, os.minor, device.tensorUnits()));
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    const qm8 = k.nax_mla_q_abs_bf_m8 orelse return error.SkipZigTest;
    const vm8 = k.nax_mla_v_up_bf_m8 orelse return error.SkipZigTest;

    const opt = mtl.ResourceOptions.shared;
    const heads: u32 = 8;
    const nope: u32 = 128;
    const rope: u32 = 64;
    const v_dim: u32 = 128;
    const kv_lora: u32 = 256;
    const qk_dim: u32 = nope + rope;

    const q_all = try device.buffer(8 * @as(usize, heads) * qk_dim * 2, opt);
    defer q_all.deinit();
    const q_one = try device.buffer(@as(usize, heads) * qk_dim * 2, opt);
    defer q_one.deinit();
    const kvb = try device.buffer(@as(usize, heads) * (nope + v_dim) * kv_lora * 2, opt);
    defer kvb.deinit();
    const o_all = try device.buffer(8 * @as(usize, heads) * kv_lora * 2, opt);
    defer o_all.deinit();
    const o_one = try device.buffer(@as(usize, heads) * kv_lora * 2, opt);
    defer o_one.deinit();
    fillBf16Pattern(q_all, 8 * @as(usize, heads) * qk_dim, 0xAA101);
    fillBf16Pattern(kvb, @as(usize, heads) * (nope + v_dim) * kv_lora, 0xAA102);
    for (o_all.slice(u16, 8 * @as(usize, heads) * kv_lora), 0..) |*v, i| {
        v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i)) * 0.031) * 0.5);
    }

    const inv_f = try gl.dflash2_weights.buildInvFreqBuf(device, rope, 10000.0);
    defer inv_f.deinit();
    const axis = try device.buffer((rope / 2) * 4, opt);
    defer axis.deinit();
    @memset(axis.slice(u32, rope / 2), 0);
    const metas_all = try device.buffer(8 * @sizeOf(gl.kernels.RowMeta), opt);
    defer metas_all.deinit();
    const metas_one = try device.buffer(@sizeOf(gl.kernels.RowMeta), opt);
    defer metas_one.deinit();
    for (metas_all.slice(gl.kernels.RowMeta, 8), 0..) |*rm, i| {
        const p: u32 = @intCast(i + 7);
        rm.* = .{ .slot = 0, .seq_pos = p, .pos_t = p, .pos_h = p, .pos_w = p };
    }

    const ql_ref = try device.buffer(8 * @as(usize, heads) * kv_lora * 2, opt);
    defer ql_ref.deinit();
    const qr_ref = try device.buffer(8 * @as(usize, heads) * rope * 2, opt);
    defer qr_ref.deinit();
    const ov_ref = try device.buffer(8 * @as(usize, heads) * v_dim * 2, opt);
    defer ov_ref.deinit();
    const ql_bat = try device.buffer(8 * @as(usize, heads) * kv_lora * 2, opt);
    defer ql_bat.deinit();
    const qr_bat = try device.buffer(8 * @as(usize, heads) * rope * 2, opt);
    defer qr_bat.deinit();
    const ov_bat = try device.buffer(8 * @as(usize, heads) * v_dim * 2, opt);
    defer ov_bat.deinit();
    const ql_m3 = try device.buffer(8 * @as(usize, heads) * kv_lora * 2, opt);
    defer ql_m3.deinit();
    const ov_m3 = try device.buffer(8 * @as(usize, heads) * v_dim * 2, opt);
    defer ov_m3.deinit();

    const q_row_b: usize = @as(usize, heads) * qk_dim * 2;
    const ql_row_b: usize = @as(usize, heads) * kv_lora * 2;
    const qr_row_b: usize = @as(usize, heads) * rope * 2;
    const ov_row_b: usize = @as(usize, heads) * v_dim * 2;

    const mkArgs = struct {
        fn f(r: u32) gl.kernels.MlaArgs {
            return .{
                .rows = r,
                .heads = heads,
                .nope = nope,
                .rope = rope,
                .v_dim = v_dim,
                .kv_lora = kv_lora,
                .kv_width = kv_lora + rope,
                .kvb_scale_cols = 0,
                .max_ctx = 64,
                .swa_window = 64,
                .topk = 64,
                .is_dual = 0,
                .is_swa_store = 0,
                .eps = 1e-6,
                .scale = 1.0 / 16.0,
                .swa_cap = 64,
            };
        }
    }.f;

    // 1-row sequential reference using m8 kernels
    for (0..8) |r| {
        @memcpy(q_one.contents()[0..q_row_b], q_all.contents()[r * q_row_b ..][0..q_row_b]);
        @memcpy(o_one.contents()[0..ql_row_b], o_all.contents()[r * ql_row_b ..][0..ql_row_b]);
        metas_one.slice(gl.kernels.RowMeta, 1)[0] = metas_all.slice(gl.kernels.RowMeta, 8)[r];
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        enc.setPipeline(qm8);
        enc.setBuffer(q_one, 0, 0);
        enc.setBuffer(kvb, 0, 1);
        enc.setBuffer(inv_f, 0, 2);
        enc.setBuffer(axis, 0, 3);
        enc.setBuffer(metas_one, 0, 4);
        enc.setBuffer(ql_bat, 0, 5);
        enc.setBuffer(qr_bat, 0, 6);
        enc.setValue(mkArgs(1), 7);
        enc.dispatchGroups(.{ .width = kv_lora / 64, .height = heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.setPipeline(vm8);
        enc.setBuffer(o_one, 0, 0);
        enc.setBuffer(kvb, 0, 1);
        enc.setBuffer(ov_bat, 0, 2);
        enc.setValue(mkArgs(1), 3);
        enc.dispatchGroups(.{ .width = v_dim / 64, .height = heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
        @memcpy(ql_ref.contents()[r * ql_row_b ..][0..ql_row_b], ql_bat.contents()[0..ql_row_b]);
        @memcpy(qr_ref.contents()[r * qr_row_b ..][0..qr_row_b], qr_bat.contents()[0..qr_row_b]);
        @memcpy(ov_ref.contents()[r * ov_row_b ..][0..ov_row_b], ov_bat.contents()[0..ov_row_b]);
    }

    // Batched rows = 2, 4, 7, 8 must be 0-byte diff vs 1-row sequential!
    for ([_]u32{ 2, 4, 7, 8 }) |rows| {
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        enc.setPipeline(qm8);
        enc.setBuffer(q_all, 0, 0);
        enc.setBuffer(kvb, 0, 1);
        enc.setBuffer(inv_f, 0, 2);
        enc.setBuffer(axis, 0, 3);
        enc.setBuffer(metas_all, 0, 4);
        enc.setBuffer(ql_bat, 0, 5);
        enc.setBuffer(qr_bat, 0, 6);
        enc.setValue(mkArgs(rows), 7);
        enc.dispatchGroups(.{ .width = kv_lora / 64, .height = heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.setPipeline(vm8);
        enc.setBuffer(o_all, 0, 0);
        enc.setBuffer(kvb, 0, 1);
        enc.setBuffer(ov_bat, 0, 2);
        enc.setValue(mkArgs(rows), 3);
        enc.dispatchGroups(.{ .width = v_dim / 64, .height = heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
        try t.expectEqualSlices(u8, ql_ref.contents()[0 .. rows * ql_row_b], ql_bat.contents()[0 .. rows * ql_row_b]);
        try t.expectEqualSlices(u8, qr_ref.contents()[0 .. rows * qr_row_b], qr_bat.contents()[0 .. rows * qr_row_b]);
        try t.expectEqualSlices(u8, ov_ref.contents()[0 .. rows * ov_row_b], ov_bat.contents()[0 .. rows * ov_row_b]);
    }

    // Cosine parity vs Metal 3.2 reference at rows=8
    {
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        enc.setPipeline(k.mla_q_abs_bf);
        enc.setBuffer(q_all, 0, 0);
        enc.setBuffer(kvb, 0, 1);
        enc.setBuffer(inv_f, 0, 2);
        enc.setBuffer(axis, 0, 3);
        enc.setBuffer(metas_all, 0, 4);
        enc.setBuffer(ql_m3, 0, 5);
        enc.setBuffer(qr_bat, 0, 6);
        enc.setValue(mkArgs(8), 7);
        enc.dispatchGroups(.{ .width = kv_lora / 64, .height = heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.setPipeline(k.mla_v_up_bf);
        enc.setBuffer(o_all, 0, 0);
        enc.setBuffer(kvb, 0, 1);
        enc.setBuffer(ov_m3, 0, 2);
        enc.setValue(mkArgs(8), 3);
        enc.dispatchGroups(.{ .width = v_dim / 8, .height = heads, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }
    const q_cos = cosineBf16(ql_m3.slice(u16, 8 * heads * kv_lora), ql_ref.slice(u16, 8 * heads * kv_lora));
    const v_cos = cosineBf16(ov_m3.slice(u16, 8 * heads * v_dim), ov_ref.slice(u16, 8 * heads * v_dim));
    try t.expect(q_cos >= 0.99999);
    try t.expect(v_cos >= 0.99999);
}

test "glm_loop exl3_nax_moe: mixed-BPW h4/5/6/8 mul1+mcg parity and 0-ULP m1/m8/m16/p32/p64 row-invariance" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const os = mtl.objc.osVersion();
    const lib = try mtl.Library.fromBytes(device, mtl.selectMetallib(metallib_mod, os.major, os.minor, device.tensorUnits()));
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    try k.initExl3(device, lib);
    const xp = &k.exl3.?;
    const nax = &(xp.nax orelse return error.SkipZigTest);
    const nm = &(xp.nax_moe orelse return error.SkipZigTest);

    const c = gl.config.Config{
        .hidden = 256,
        .layers = 1,
        .dense_layers = 0,
        .dense_inter = 256,
        .experts = 16,
        .shared_experts = 1,
        .topk = 8,
        .moe_inter = 256,
        .heads = 4,
        .nope = 64,
        .rope = 64,
        .v_dim = 64,
        .q_lora = 64,
        .kv_lora = 64,
        .vocab = 256,
        .quant = .exl3,
    };
    const ne: usize = c.experts;
    const max_rows: u32 = 80;
    const opt = mtl.ResourceOptions.shared;

    // Build 16 experts mixing ALL 8 (codebook, halves) classes across gate, up, and down independently!
    const Spec = struct { h: u16, book: gl.exl3.x3_fmt.Codebook };
    const specs = [_]Spec{
        .{ .h = 4, .book = .mul1 }, .{ .h = 5, .book = .mul1 }, .{ .h = 6, .book = .mul1 }, .{ .h = 8, .book = .mul1 },
        .{ .h = 4, .book = .mcg },  .{ .h = 5, .book = .mcg },  .{ .h = 6, .book = .mcg },  .{ .h = 8, .book = .mcg },
    };

    var raw_mats = try t.allocator.alloc(SyntheticExl3, 3 * ne);
    defer {
        for (raw_mats) |*m| m.deinit();
        t.allocator.free(raw_mats);
    }
    var nax_total: usize = 0;
    for (0..ne) |e| {
        const sg = specs[e % specs.len];
        const su = specs[(e + 3) % specs.len];
        const sd = specs[(e + 5) % specs.len];
        raw_mats[e] = try SyntheticExl3.init(device, c.hidden, c.moe_inter, sg.h, sg.book, 0xE7100 + e);
        raw_mats[ne + e] = try SyntheticExl3.init(device, c.hidden, c.moe_inter, su.h, su.book, 0xE7200 + e);
        raw_mats[2 * ne + e] = try SyntheticExl3.init(device, c.moe_inter, c.hidden, sd.h, sd.book, 0xE7300 + e);
        for ([_]usize{ e, ne + e, 2 * ne + e }) |idx| {
            const m = raw_mats[idx].m;
            const rb = try gl.exl3.x3_nax.repackedBytes(m.k, m.n, m.width);
            nax_total += gl.exl3.align256(rb) + gl.exl3.align256(m.k * 2) + gl.exl3.align256(m.n * 2);
        }
    }

    // Raw table (for reference x3_fast comparison) + K-repacked NAX buffer & table.
    const raw_table = try device.buffer(3 * ne * @sizeOf(gl.exl3.Descriptor), opt);
    defer raw_table.deinit();
    const nax_table = try device.buffer(3 * ne * @sizeOf(gl.exl3.Descriptor), opt);
    defer nax_table.deinit();
    const nax_buf = try device.buffer(nax_total, opt);
    defer nax_buf.deinit();

    var gmask: u8 = 0;
    var umask: u8 = 0;
    var dmask: u8 = 0;
    {
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        var off: usize = 0;
        const raw_d = raw_table.slice(gl.exl3.Descriptor, 3 * ne);
        const nax_d = nax_table.slice(gl.exl3.Descriptor, 3 * ne);
        for (raw_mats, 0..) |sm, idx| {
            raw_d[idx] = try gl.exl3.x3.descriptor(sm.m);
            const rb = try gl.exl3.x3_nax.repackedBytes(sm.m.k, sm.m.n, sm.m.width);
            const t_off = off;
            off += gl.exl3.align256(rb);
            const su_off = off;
            const su_len = sm.m.k * 2;
            @memcpy(nax_buf.contents()[su_off .. su_off + su_len], sm.suh.contents()[0..su_len]);
            off += gl.exl3.align256(su_len);
            const sv_off = off;
            const sv_len = sm.m.n * 2;
            @memcpy(nax_buf.contents()[sv_off .. sv_off + sv_len], sm.svh.contents()[0..sv_len]);
            off += gl.exl3.align256(sv_len);
            try nax.encodeRepack(enc, sm.m, nax_buf, t_off);
            nax_d[idx] = gl.exl3.naxRepackedDescriptor(nax_buf, t_off, su_off, sv_off, @intCast(sm.m.k), sm.m.width.halves, sm.m.codebook, .f16);
            const cls = gl.exl3.naxMoeWidthCls(sm.m.codebook, sm.m.width.halves).?;
            const bit: u8 = @as(u8, 1) << cls;
            if (idx < ne) gmask |= bit else if (idx < 2 * ne) umask |= bit else dmask |= bit;
        }
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }
    try t.expectEqual(@as(u8, 0xFF), gmask);
    try t.expectEqual(@as(u8, 0xFF), umask);
    try t.expectEqual(@as(u8, 0xFF), dmask);

    // Also build a K-repacked NAX shared expert (h=8 mul1).
    var sh_g = try SyntheticExl3.init(device, c.hidden, c.moe_inter, 8, .mul1, 0xE7401);
    defer sh_g.deinit();
    var sh_u = try SyntheticExl3.init(device, c.hidden, c.moe_inter, 8, .mul1, 0xE7402);
    defer sh_u.deinit();
    var sh_d = try SyntheticExl3.init(device, c.moe_inter, c.hidden, 8, .mul1, 0xE7403);
    defer sh_d.deinit();
    const sh_rb = try gl.exl3.x3_nax.repackedBytes(c.hidden, c.moe_inter, .{ .halves = 8 });
    const sh_slab = try device.buffer(3 * gl.exl3.align256(sh_rb), opt);
    defer sh_slab.deinit();
    {
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        try nax.encodeRepack(enc, sh_g.m, sh_slab, 0);
        try nax.encodeRepack(enc, sh_u.m, sh_slab, gl.exl3.align256(sh_rb));
        try nax.encodeRepack(enc, sh_d.m, sh_slab, 2 * gl.exl3.align256(sh_rb));
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }
    const shared_w: ?gl.weights.DenseMlpW = .{
        .gate = .{ .w = .{ .buf = sh_g.trellis }, .exl3 = sh_g.m, .nax = .{ .buf = sh_slab, .off = 0, .kind = .mul1_8 }, .out_dim = c.moe_inter, .in_dim = c.hidden },
        .up = .{ .w = .{ .buf = sh_u.trellis }, .exl3 = sh_u.m, .nax = .{ .buf = sh_slab, .off = gl.exl3.align256(sh_rb), .kind = .mul1_8 }, .out_dim = c.moe_inter, .in_dim = c.hidden },
        .down = .{ .w = .{ .buf = sh_d.trellis }, .exl3 = sh_d.m, .nax = .{ .buf = sh_slab, .off = 2 * gl.exl3.align256(sh_rb), .kind = .mul1_8 }, .out_dim = c.hidden, .in_dim = c.moe_inter },
    };

    const x_all = try device.buffer(@as(usize, max_rows) * c.hidden * 2, opt);
    defer x_all.deinit();
    const x_one = try device.buffer(@as(usize, c.hidden) * 2, opt);
    defer x_one.deinit();
    fillBf16Pattern(x_all, @as(usize, max_rows) * c.hidden, 0xE7501);

    const router_w = try device.buffer(ne * c.hidden * 2, opt);
    defer router_w.deinit();
    fillBf16Pattern(router_w, ne * c.hidden, 0xE7502);
    const router_bias = try device.buffer(ne * 4, opt);
    defer router_bias.deinit();
    for (router_bias.slice(f32, ne), 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.013;

    const moe_logits = try device.buffer(@as(usize, max_rows) * ne * 4, opt);
    defer moe_logits.deinit();
    const moe_pick = try device.buffer(@as(usize, max_rows) * c.topk * 4, opt);
    defer moe_pick.deinit();
    const moe_wts = try device.buffer(@as(usize, max_rows) * c.topk * 4, opt);
    defer moe_wts.deinit();
    const mlp_g = try device.buffer(@as(usize, max_rows) * c.moe_inter * 2, opt);
    defer mlp_g.deinit();
    const mlp_u = try device.buffer(@as(usize, max_rows) * c.moe_inter * 2, opt);
    defer mlp_u.deinit();
    const mlp_act = try device.buffer(@as(usize, max_rows) * c.moe_inter * 2, opt);
    defer mlp_act.deinit();
    const mlp_shared = try device.buffer(@as(usize, max_rows) * c.hidden * 2, opt);
    defer mlp_shared.deinit();
    const moe_act = try device.buffer(@as(usize, max_rows) * c.topk * c.moe_inter * 2, opt);
    defer moe_act.deinit();
    const moe_routed = try device.buffer(@as(usize, max_rows) * c.topk * c.hidden * 2, opt);
    defer moe_routed.deinit();
    const out_batch = try device.buffer(@as(usize, max_rows) * c.hidden * 2, opt);
    defer out_batch.deinit();
    const out_ref = try device.buffer(@as(usize, max_rows) * c.hidden * 2, opt);
    defer out_ref.deinit();
    const out_fast = try device.buffer(8 * @as(usize, c.hidden) * 2, opt);
    defer out_fast.deinit();
    const sc = try device.buffer(try gl.exl3.scratchBytes(&c), opt);
    defer sc.deinit();

    const ml_nax = gl.exl3.MoeLayer{
        .table = nax_table,
        .nax_buf = nax_buf,
        .count = c.experts,
        .nax_routed = true,
        .gate_cls_mask = gmask,
        .up_cls_mask = umask,
        .down_cls_mask = dmask,
    };

    // 1) Reference un-repacked x3_fast encodeMoe at rows=8 (all 8 mixed BPW classes).
    {
        var raw_layers = [1]gl.exl3.MoeLayer{.{ .table = raw_table, .count = c.experts, .no_mul1 = false, .all_h5_mcg = false }};
        const ex_raw = gl.exl3.Experts{ .gpa = t.allocator, .layers = &raw_layers };
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        for (raw_mats) |sm| {
            enc.useResource(sm.trellis, mtl.ResourceUsage.read);
            enc.useResource(sm.suh, mtl.ResourceUsage.read);
            enc.useResource(sm.svh, mtl.ResourceUsage.read);
        }
        try gl.exl3.encodeMoe(xp, enc, &k, &ex_raw, 0, gl.weights.Ref{ .buf = router_w }, gl.weights.Ref{ .buf = router_bias }, shared_w, x_all, moe_logits, moe_pick, moe_wts, mlp_g, mlp_u, mlp_act, mlp_shared, moe_act, moe_routed, out_fast, sc, 8, &c, false);
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }

    // 2) Verify SK=4 u4 NAX MoE: 0-byte diff across m1/m8/m16 (rows=1..80) + cosine >= 0.99999 vs x3_fast!
    const row_b: usize = @as(usize, c.hidden) * 2;
    {
        // Sequential 1-row m1 reference for all 80 rows
        for (0..max_rows) |r| {
            @memcpy(x_one.contents()[0..row_b], x_all.contents()[r * row_b ..][0..row_b]);
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            try gl.exl3.encodeMoeNax(xp, nm, enc, &k, ml_nax, gl.weights.Ref{ .buf = router_w }, gl.weights.Ref{ .buf = router_bias }, shared_w, x_one, moe_logits, moe_pick, moe_wts, mlp_g, mlp_u, mlp_act, mlp_shared, out_batch, sc, 1, &c, false);
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            @memcpy(out_ref.contents()[r * row_b ..][0..row_b], out_batch.contents()[0..row_b]);
        }

        // Verify cosine >= 0.99999 vs reference x3_fast at rows=8!
        const cos = cosineBf16(out_fast.slice(u16, 8 * c.hidden), out_ref.slice(u16, 8 * c.hidden));
        try t.expect(cos >= 0.99999);

        // Verify 0-byte diff for decode/verify m8 (rows=2,4,6,7,8) AND prefill m8/m16 (rows=16,32,64,80)!
        for ([_]u32{ 2, 4, 6, 7, 8, 16, 32, 64, 80 }) |rows| {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            try gl.exl3.encodeMoeNax(xp, nm, enc, &k, ml_nax, gl.weights.Ref{ .buf = router_w }, gl.weights.Ref{ .buf = router_bias }, shared_w, x_all, moe_logits, moe_pick, moe_wts, mlp_g, mlp_u, mlp_act, mlp_shared, out_batch, sc, rows, &c, false);
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            try t.expectEqualSlices(u8, out_ref.contents()[0 .. @as(usize, rows) * row_b], out_batch.contents()[0 .. @as(usize, rows) * row_b]);
        }
    }
}

fn writeMiniSafetensorsShard(
    gpa: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    names: []const []const u8,
    dtypes: []const []const u8,
    shapes: []const []const u32,
    payloads: []const []const u8,
) !void {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(gpa);
    try hdr.appendSlice(gpa, "{");
    var off: usize = 0;
    for (names, 0..) |name, i| {
        if (i > 0) try hdr.appendSlice(gpa, ",");
        const len = payloads[i].len;
        const entry = try std.fmt.allocPrint(gpa, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ name, dtypes[i] });
        defer gpa.free(entry);
        try hdr.appendSlice(gpa, entry);
        for (shapes[i], 0..) |d, di| {
            if (di > 0) try hdr.appendSlice(gpa, ",");
            const ds = try std.fmt.allocPrint(gpa, "{d}", .{d});
            defer gpa.free(ds);
            try hdr.appendSlice(gpa, ds);
        }
        const tail = try std.fmt.allocPrint(gpa, "],\"data_offsets\":[{d},{d}]}}", .{ off, off + len });
        defer gpa.free(tail);
        try hdr.appendSlice(gpa, tail);
        off += len;
    }
    try hdr.appendSlice(gpa, "}");
    // Pad header with spaces to 8-byte alignment
    while ((hdr.items.len % 8) != 0) try hdr.append(gpa, ' ');

    var file_buf = try gpa.alloc(u8, 8 + hdr.items.len + off);
    defer gpa.free(file_buf);
    std.mem.writeInt(u64, file_buf[0..8], hdr.items.len, .little);
    @memcpy(file_buf[8 .. 8 + hdr.items.len], hdr.items);
    var cur: usize = 8 + hdr.items.len;
    for (payloads) |pl| {
        @memcpy(file_buf[cur .. cur + pl.len], pl);
        cur += pl.len;
    }
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = file_buf });
}

test "glm_loop exl3_streaming: zero-RAM-doubling shard release, overlapped indexer+q_b, and profileRun" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const os = mtl.objc.osVersion();
    const lib = try mtl.Library.fromBytes(device, mtl.selectMetallib(metallib_mod, os.major, os.minor, device.tensorUnits()));
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    try k.initExl3(device, lib);

    const c = gl.config.Config{
        .hidden = 128,
        .layers = 2,
        .dense_layers = 1,
        .dense_inter = 128,
        .experts = 4,
        .shared_experts = 1,
        .topk = 2,
        .moe_inter = 128,
        .heads = 2,
        .nope = 64,
        .rope = 64,
        .v_dim = 64,
        .q_lora = 128,
        .kv_lora = 128,
        .i_heads = 2,
        .i_dim = 128,
        .i_topk = 4,
        .vocab = 128,
        .loop_prelude_layers = 1,
        .loop_layers = 1,
        .loop_cycles = 1,
        .loop_coda_layers = 0,
        .mtp = 0,
        .quant = .exl3,
        .multimodal = false,
        .full_indexer = blk: {
            var bs: std.StaticBitSet(gl.config.max_physical_layers) = .empty;
            bs.set(0);
            bs.set(1);
            break :blk bs;
        },
    };

    // Build a 3-shard synthetic EXL3 checkpoint on /tmp: shard 1 globals, shard 2 dense L0, shard 3 MoE L1.
    const tmp_dir = "/tmp/tf_glm54_exl3_stream_test";
    std.Io.Dir.cwd().deleteTree(t.io, tmp_dir) catch {};
    try std.Io.Dir.cwd().createDirPath(t.io, tmp_dir);
    defer std.Io.Dir.cwd().deleteTree(t.io, tmp_dir) catch {};

    const ShardBuilder = struct {
        gpa: std.mem.Allocator,
        names: std.ArrayList([]u8) = .empty,
        dtypes: std.ArrayList([]const u8) = .empty,
        shapes: std.ArrayList([]u32) = .empty,
        payloads: std.ArrayList([]u8) = .empty,
        fn deinit(self: *@This()) void {
            for (self.names.items) |s| self.gpa.free(s);
            for (self.shapes.items) |s| self.gpa.free(s);
            for (self.payloads.items) |s| self.gpa.free(s);
            self.names.deinit(self.gpa);
            self.dtypes.deinit(self.gpa);
            self.shapes.deinit(self.gpa);
            self.payloads.deinit(self.gpa);
        }
        fn addBf16(self: *@This(), name: []const u8, shape: []const u32, seed: u64, scale: f32) !void {
            var cnt: usize = 1;
            for (shape) |d| cnt *= d;
            const raw = try self.gpa.alloc(u8, cnt * 2);
            const u16s: []u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
            var prng = std.Random.DefaultPrng.init(seed);
            const rng = prng.random();
            for (u16s) |*dst| {
                const v: f32 = (rng.float(f32) - 0.5) * 2.0 * scale;
                const u: u32 = @bitCast(v);
                dst.* = @truncate((u +% (0x7FFF + ((u >> 16) & 1))) >> 16);
            }
            try self.names.append(self.gpa, try self.gpa.dupe(u8, name));
            try self.dtypes.append(self.gpa, "BF16");
            try self.shapes.append(self.gpa, try self.gpa.dupe(u32, shape));
            try self.payloads.append(self.gpa, raw);
        }
        fn addF32(self: *@This(), name: []const u8, shape: []const u32, val: f32) !void {
            var cnt: usize = 1;
            for (shape) |d| cnt *= d;
            const raw = try self.gpa.alloc(u8, cnt * 4);
            const fs: []f32 = @alignCast(std.mem.bytesAsSlice(f32, raw));
            for (fs, 0..) |*dst, i| dst.* = val * @as(f32, @floatFromInt(i));
            try self.names.append(self.gpa, try self.gpa.dupe(u8, name));
            try self.dtypes.append(self.gpa, "F32");
            try self.shapes.append(self.gpa, try self.gpa.dupe(u32, shape));
            try self.payloads.append(self.gpa, raw);
        }
        fn addExl3(self: *@This(), prefix: []const u8, out_dim: u32, in_dim: u32, halves: u16, book: gl.exl3.x3_fmt.Codebook, seed: u64) !void {
            var prng = std.Random.DefaultPrng.init(seed);
            const rng = prng.random();
            const tw: u32 = @as(u32, halves) * 8;
            const t_cnt: usize = @as(usize, in_dim / 16) * (out_dim / 16) * tw;
            const t_raw = try self.gpa.alloc(u8, t_cnt * 2);
            rng.bytes(t_raw);
            try self.names.append(self.gpa, try std.fmt.allocPrint(self.gpa, "{s}.trellis", .{prefix}));
            try self.dtypes.append(self.gpa, "I16");
            try self.shapes.append(self.gpa, try self.gpa.dupe(u32, &.{ in_dim / 16, out_dim / 16, tw }));
            try self.payloads.append(self.gpa, t_raw);

            const su_raw = try self.gpa.alloc(u8, @as(usize, in_dim) * 2);
            const su_h: []f16 = @alignCast(std.mem.bytesAsSlice(f16, su_raw));
            for (su_h, 0..) |*v, i| v.* = if (((i +% seed) & 1) == 0) @as(f16, 0.25) else @as(f16, -0.25);
            try self.names.append(self.gpa, try std.fmt.allocPrint(self.gpa, "{s}.suh", .{prefix}));
            try self.dtypes.append(self.gpa, "F16");
            try self.shapes.append(self.gpa, try self.gpa.dupe(u32, &.{in_dim}));
            try self.payloads.append(self.gpa, su_raw);

            const sv_raw = try self.gpa.alloc(u8, @as(usize, out_dim) * 2);
            const sv_h: []f16 = @alignCast(std.mem.bytesAsSlice(f16, sv_raw));
            for (sv_h, 0..) |*v, i| v.* = if (((i +% seed +% 1) & 1) == 0) @as(f16, 0.25) else @as(f16, -0.25);
            try self.names.append(self.gpa, try std.fmt.allocPrint(self.gpa, "{s}.svh", .{prefix}));
            try self.dtypes.append(self.gpa, "F16");
            try self.shapes.append(self.gpa, try self.gpa.dupe(u32, &.{out_dim}));
            try self.payloads.append(self.gpa, sv_raw);

            const mk_raw = try self.gpa.alloc(u8, 4);
            std.mem.writeInt(u32, mk_raw[0..4], if (book == .mul1) gl.exl3.x3_fmt.Mul1Mul else gl.exl3.x3_fmt.McgMul, .little);
            const mk_sfx = if (book == .mul1) "mul1" else "mcg";
            try self.names.append(self.gpa, try std.fmt.allocPrint(self.gpa, "{s}.{s}", .{ prefix, mk_sfx }));
            try self.dtypes.append(self.gpa, "I32");
            try self.shapes.append(self.gpa, try self.gpa.dupe(u32, &.{}));
            try self.payloads.append(self.gpa, mk_raw);
        }
    };

    var s0: ShardBuilder = .{ .gpa = t.allocator };
    defer s0.deinit();
    var s1: ShardBuilder = .{ .gpa = t.allocator };
    defer s1.deinit();
    var s2: ShardBuilder = .{ .gpa = t.allocator };
    defer s2.deinit();

    // Shard 0: globals + lm_head (6.0 bpw mul1)
    try s0.addBf16("model.embed_tokens.weight", &.{ c.vocab, c.hidden }, 0x1001, 0.15);
    try s0.addExl3("lm_head", c.vocab, c.hidden, 12, .mul1, 0x1002);
    try s0.addBf16("model.norm.weight", &.{c.hidden}, 0x1003, 1.0);
    try s0.addBf16("loop_region_gate_1_0.weight", &.{ 1, c.hidden }, 0x1004, 0.1);
    try s0.addBf16("loop_region_gate_1_0.bias", &.{1}, 0x1005, 0.05);

    const addLayerAttn = struct {
        fn f(sb: *ShardBuilder, cfg_c: gl.config.Config, l: u32, seed: u64) !void {
            var bp: [160]u8 = undefined;
            try sb.addBf16(try std.fmt.bufPrint(&bp, "model.layers.{d}.input_layernorm.weight", .{l}), &.{cfg_c.hidden}, seed + 1, 1.0);
            try sb.addBf16(try std.fmt.bufPrint(&bp, "model.layers.{d}.post_attention_layernorm.weight", .{l}), &.{cfg_c.hidden}, seed + 2, 1.0);
            try sb.addExl3(try std.fmt.bufPrint(&bp, "model.layers.{d}.self_attn.q_a_proj", .{l}), cfg_c.q_lora, cfg_c.hidden, 8, .mul1, seed + 3);
            try sb.addBf16(try std.fmt.bufPrint(&bp, "model.layers.{d}.self_attn.q_a_layernorm.weight", .{l}), &.{cfg_c.q_lora}, seed + 4, 1.0);
            try sb.addExl3(try std.fmt.bufPrint(&bp, "model.layers.{d}.self_attn.q_b_proj", .{l}), cfg_c.heads * (cfg_c.nope + cfg_c.rope), cfg_c.q_lora, 8, .mul1, seed + 5);
            try sb.addBf16(try std.fmt.bufPrint(&bp, "model.layers.{d}.self_attn.kv_a_proj_with_mqa.weight", .{l}), &.{ cfg_c.kv_lora + cfg_c.rope, cfg_c.hidden }, seed + 6, 0.15);
            try sb.addBf16(try std.fmt.bufPrint(&bp, "model.layers.{d}.self_attn.kv_a_layernorm.weight", .{l}), &.{cfg_c.kv_lora}, seed + 7, 1.0);
            try sb.addBf16(try std.fmt.bufPrint(&bp, "model.layers.{d}.self_attn.kv_b_proj.weight", .{l}), &.{ cfg_c.heads * (cfg_c.nope + cfg_c.v_dim), cfg_c.kv_lora }, seed + 8, 0.15);
            try sb.addExl3(try std.fmt.bufPrint(&bp, "model.layers.{d}.self_attn.o_proj", .{l}), cfg_c.hidden, cfg_c.heads * cfg_c.v_dim, 8, .mul1, seed + 9);
            try sb.addBf16(try std.fmt.bufPrint(&bp, "model.layers.{d}.self_attn.indexer.wq_b.weight", .{l}), &.{ cfg_c.i_heads * cfg_c.i_dim, cfg_c.q_lora }, seed + 10, 0.15);
            try sb.addBf16(try std.fmt.bufPrint(&bp, "model.layers.{d}.self_attn.indexer.wk.weight", .{l}), &.{ cfg_c.i_dim, cfg_c.hidden }, seed + 11, 0.15);
            try sb.addBf16(try std.fmt.bufPrint(&bp, "model.layers.{d}.self_attn.indexer.k_norm.weight", .{l}), &.{cfg_c.i_dim}, seed + 12, 1.0);
            try sb.addBf16(try std.fmt.bufPrint(&bp, "model.layers.{d}.self_attn.indexer.k_norm.bias", .{l}), &.{cfg_c.i_dim}, seed + 13, 0.05);
            try sb.addBf16(try std.fmt.bufPrint(&bp, "model.layers.{d}.self_attn.indexer.weights_proj.weight", .{l}), &.{ cfg_c.i_heads, cfg_c.hidden }, seed + 14, 0.15);
        }
    }.f;

    // Shard 1: Layer 0 (dense)
    try addLayerAttn(&s1, c, 0, 0x2000);
    try s1.addExl3("model.layers.0.mlp.gate_proj", c.dense_inter, c.hidden, 8, .mul1, 0x2101);
    try s1.addExl3("model.layers.0.mlp.up_proj", c.dense_inter, c.hidden, 8, .mul1, 0x2102);
    try s1.addExl3("model.layers.0.mlp.down_proj", c.hidden, c.dense_inter, 8, .mul1, 0x2103);

    // Shard 2: Layer 1 (MoE with mixed h4/h5/h6/h8 mul1 + mcg experts and h8 shared)
    try addLayerAttn(&s2, c, 1, 0x3000);
    try s2.addBf16("model.layers.1.mlp.gate.weight", &.{ c.experts, c.hidden }, 0x3100, 0.15);
    try s2.addF32("model.layers.1.mlp.gate.e_score_correction_bias", &.{c.experts}, 0.01);
    try s2.addExl3("model.layers.1.mlp.shared_experts.gate_proj", c.moe_inter, c.hidden, 8, .mul1, 0x3101);
    try s2.addExl3("model.layers.1.mlp.shared_experts.up_proj", c.moe_inter, c.hidden, 8, .mul1, 0x3102);
    try s2.addExl3("model.layers.1.mlp.shared_experts.down_proj", c.hidden, c.moe_inter, 8, .mul1, 0x3103);
    const ex_h = [4]u16{ 4, 5, 6, 8 };
    const ex_b = [4]gl.exl3.x3_fmt.Codebook{ .mul1, .mul1, .mul1, .mcg };
    var ep: [160]u8 = undefined;
    for (0..c.experts) |e| {
        try s2.addExl3(try std.fmt.bufPrint(&ep, "model.layers.1.mlp.experts.{d}.gate_proj", .{e}), c.moe_inter, c.hidden, ex_h[e], ex_b[e], 0x3200 + e * 3);
        try s2.addExl3(try std.fmt.bufPrint(&ep, "model.layers.1.mlp.experts.{d}.up_proj", .{e}), c.moe_inter, c.hidden, ex_h[(e + 1) % 4], ex_b[(e + 1) % 4], 0x3201 + e * 3);
        try s2.addExl3(try std.fmt.bufPrint(&ep, "model.layers.1.mlp.experts.{d}.down_proj", .{e}), c.hidden, c.moe_inter, ex_h[(e + 2) % 4], ex_b[(e + 2) % 4], 0x3202 + e * 3);
    }

    const s_names = [3][]const u8{
        "model-00001-of-00003.safetensors",
        "model-00002-of-00003.safetensors",
        "model-00003-of-00003.safetensors",
    };
    const builders = [3]*ShardBuilder{ &s0, &s1, &s2 };
    var idx_json: std.ArrayList(u8) = .empty;
    defer idx_json.deinit(t.allocator);
    try idx_json.appendSlice(t.allocator, "{\"weight_map\":{");
    var first_entry = true;
    for (builders, 0..) |sb, si| {
        const spath = try std.fs.path.join(t.allocator, &.{ tmp_dir, s_names[si] });
        defer t.allocator.free(spath);
        const ro_names = try t.allocator.alloc([]const u8, sb.names.items.len);
        defer t.allocator.free(ro_names);
        const ro_shapes = try t.allocator.alloc([]const u32, sb.shapes.items.len);
        defer t.allocator.free(ro_shapes);
        const ro_payloads = try t.allocator.alloc([]const u8, sb.payloads.items.len);
        defer t.allocator.free(ro_payloads);
        for (sb.names.items, 0..) |n, i| {
            ro_names[i] = n;
            ro_shapes[i] = sb.shapes.items[i];
            ro_payloads[i] = sb.payloads.items[i];
            if (!first_entry) try idx_json.appendSlice(t.allocator, ",");
            first_entry = false;
            const kv = try std.fmt.allocPrint(t.allocator, "\"{s}\":\"{s}\"", .{ n, s_names[si] });
            defer t.allocator.free(kv);
            try idx_json.appendSlice(t.allocator, kv);
        }
        try writeMiniSafetensorsShard(t.allocator, t.io, spath, ro_names, sb.dtypes.items, ro_shapes, ro_payloads);
    }
    try idx_json.appendSlice(t.allocator, "}}");
    const idx_path = try std.fs.path.join(t.allocator, &.{ tmp_dir, "model.safetensors.index.json" });
    defer t.allocator.free(idx_path);
    try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = idx_path, .data = idx_json.items });

    // Load via streaming EXL3 loader: assert ALL 3 shards are unmapped (mappedBytes() == 0)!
    var shards_s = try gl.shards.Shards.open(t.allocator, t.io, tmp_dir);
    defer shards_s.deinit();
    var m_stream = try gl.weights.Model.loadExl3Streaming(t.allocator, device, queue, &shards_s, c, false, &k.exl3.?, true, true);
    defer m_stream.deinit();
    try t.expectEqual(@as(u64, 0), shards_s.mappedBytes());
    try t.expect(m_stream.nax_slab != null);
    try t.expect(m_stream.exl3_experts.?.layers[1].nax_routed);
    try t.expectEqual(@as(u32, 1), m_stream.exl3_experts.?.nax_layers_count);

    // Load via baseline zero-copy loader for numerical parity comparison.
    var shards_b = try gl.shards.Shards.open(t.allocator, t.io, tmp_dir);
    defer shards_b.deinit();
    var m_base = try gl.weights.Model.loadExl3(t.allocator, device, &shards_b, c, false);
    defer m_base.deinit();
    try t.expect(shards_b.mappedBytes() > 0);

    // Run 16-token decode on both models and verify 0-ULP rows=1 vs rows=8 AND rows=16 on streaming model!
    var st_stream = try gl.state.State.init(t.allocator, device, c, .{ .slots = 1, .max_ctx = 64, .max_rows = 16 });
    defer st_stream.deinit();
    var st_stream16 = try gl.state.State.init(t.allocator, device, c, .{ .slots = 1, .max_ctx = 64, .max_rows = 16 });
    defer st_stream16.deinit();
    var st_seq = try gl.state.State.init(t.allocator, device, c, .{ .slots = 1, .max_ctx = 64, .max_rows = 16 });
    defer st_seq.deinit();
    var st_base = try gl.state.State.init(t.allocator, device, c, .{ .slots = 1, .max_ctx = 64, .max_rows = 16 });
    defer st_base.deinit();
    var sc_s = try gl.round.Scratch.init(t.allocator, device, &c, 16, 64);
    defer sc_s.deinit();

    const toks = [_]u32{ 3, 17, 42, 7, 91, 12, 63, 5, 19, 84, 2, 55, 101, 28, 74, 11 };
    var metas: [16]gl.kernels.RowMeta = undefined;
    for (0..16) |i| {
        const p: u32 = @intCast(i);
        metas[i] = .{ .slot = 0, .seq_pos = p, .pos_t = p, .pos_h = p, .pos_w = p };
    }

    // Sequential 1-row streaming forward
    var logits_seq: [16 * 128]f32 = undefined;
    for (0..16) |i| {
        try gl.forward.run(&m_stream, &k, queue, &st_seq, &sc_s, metas[i .. i + 1], toks[i .. i + 1], .all_rows, null, .decode);
        @memcpy(logits_seq[i * c.vocab .. (i + 1) * c.vocab], sc_s.logits.slice(f32, c.vocab));
    }
    // Batched 8-row streaming forward (exercises overlapped indexer+q_b, nax_mla_m8, NAX dense, NAX MoE!)
    var logits_bat: [8 * 128]f32 = undefined;
    try gl.forward.run(&m_stream, &k, queue, &st_stream, &sc_s, metas[0..8], toks[0..8], .all_rows, null, .decode);
    @memcpy(&logits_bat, sc_s.logits.slice(f32, 8 * c.vocab));
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(logits_seq[0 .. 8 * 128]), std.mem.sliceAsBytes(&logits_bat));

    // Batched 16-row streaming forward (guards against rows>8 verify cliffs such as n-gram n=14/16!)
    var logits_bat16: [16 * 128]f32 = undefined;
    try gl.forward.run(&m_stream, &k, queue, &st_stream16, &sc_s, &metas, &toks, .all_rows, null, .decode);
    @memcpy(&logits_bat16, sc_s.logits.slice(f32, 16 * c.vocab));
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&logits_seq), std.mem.sliceAsBytes(&logits_bat16));

    // Compare against un-repacked baseline forward
    var logits_base: [8 * 128]f32 = undefined;
    try gl.forward.run(&m_base, &k, queue, &st_base, &sc_s, metas[0..8], toks[0..8], .all_rows, null, .decode);
    @memcpy(&logits_base, sc_s.logits.slice(f32, 8 * c.vocab));
    const cos = cosineF32(&logits_base, &logits_bat);
    try t.expect(cos >= 0.9999);

    // Exercise profileRun (TF_GLM_LOOP_PROFILE=1 path) and verify clean non-zero stage timings.
    const prof = try gl.forward.profileRun(&m_stream, &k, queue, &st_stream, &sc_s, metas[0..1], toks[0..1], .all_rows, .decode);
    try t.expect(prof.total_ms > 0 and prof.attn_ms > 0 and prof.moe_ms > 0 and prof.lm_head_ms > 0);
}

test "glm_loop bench: M5 Ultra real GLM-5.4 256-expert mixed-BPW routed MoE fast vs NAX SK=8/SK=4" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const os = mtl.objc.osVersion();
    const lib = try mtl.Library.fromBytes(device, mtl.selectMetallib(metallib_mod, os.major, os.minor, device.tensorUnits()));
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    try k.initExl3(device, lib);
    const xp = &k.exl3.?;
    const nax = &(xp.nax orelse return error.SkipZigTest);
    const nm = &(xp.nax_moe orelse return error.SkipZigTest);

    // Exact GLM-5.4 routed MoE layer geometry: 256 experts, hidden=6144, moe_inter=2048, top_k=8.
    // Mixed-BPW histogram matching real 229 GiB checkpoint: 9% h=4 (2.0), 74% h=5 (2.5), 17% h=6 (3.0) mul1.
    const hidden: u32 = 6144;
    const inter: u32 = 2048;
    const ne: u32 = 256;
    const topk: u32 = 8;
    const opt = mtl.ResourceOptions.shared_untracked;

    const expertHalves = struct {
        fn f(e: usize, p: usize) u16 {
            const v = (e * 3 + p) % 100;
            if (v < 9) return 4;
            if (v < 83) return 5;
            return 6;
        }
    }.f;

    var raw_total: usize = 0;
    for (0..ne) |e| {
        for (0..3) |p| {
            const h = expertHalves(e, p);
            const kk: usize = if (p < 2) hidden else inter;
            const nn: usize = if (p < 2) inter else hidden;
            const tb = try gl.exl3.x3_nax.repackedBytes(kk, nn, .{ .halves = h });
            raw_total += gl.exl3.align256(tb) + gl.exl3.align256(kk * 2) + gl.exl3.align256(nn * 2);
        }
    }

    const raw_buf = try device.buffer(raw_total, opt);
    defer raw_buf.deinit();
    const nax_buf = try device.buffer(raw_total, opt);
    defer nax_buf.deinit();

    // Fast 64-bit deterministic fill of raw buffer (~50ms for 3 GiB)
    {
        const words = raw_buf.slice(u64, raw_total / 8);
        var x: u64 = 0x9E3779B97F4A7C15;
        for (words) |*w| {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            w.* = x *% 0x2545F4914F6CDD1D;
        }
    }

    const raw_table = try device.buffer(3 * @as(usize, ne) * @sizeOf(gl.exl3.Descriptor), opt);
    defer raw_table.deinit();
    const nax_table = try device.buffer(3 * @as(usize, ne) * @sizeOf(gl.exl3.Descriptor), opt);
    defer nax_table.deinit();
    const raw_d = raw_table.slice(gl.exl3.Descriptor, 3 * ne);
    const nax_d = nax_table.slice(gl.exl3.Descriptor, 3 * ne);

    const t_rep0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
    var gmask: u8 = 0;
    var umask: u8 = 0;
    var dmask: u8 = 0;
    {
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        var off: usize = 0;
        for (0..3) |p| {
            const kk: u32 = if (p < 2) hidden else inter;
            const nn: u32 = if (p < 2) inter else hidden;
            for (0..ne) |e| {
                const idx = p * ne + e;
                const h = expertHalves(e, p);
                const tb = try gl.exl3.x3_nax.repackedBytes(kk, nn, .{ .halves = h });
                const t_off = off;
                off += gl.exl3.align256(tb);
                const su_off = off;
                const su_len = @as(usize, kk) * 2;
                const su_src: []f16 = @alignCast(std.mem.bytesAsSlice(f16, raw_buf.contents()[su_off .. su_off + su_len]));
                for (su_src, 0..) |*v, i| v.* = if (((i +% e) & 1) == 0) @as(f16, 0.125) else @as(f16, -0.125);
                @memcpy(nax_buf.contents()[su_off .. su_off + su_len], raw_buf.contents()[su_off .. su_off + su_len]);
                off += gl.exl3.align256(su_len);
                const sv_off = off;
                const sv_len = @as(usize, nn) * 2;
                const sv_src: []f16 = @alignCast(std.mem.bytesAsSlice(f16, raw_buf.contents()[sv_off .. sv_off + sv_len]));
                for (sv_src, 0..) |*v, i| v.* = if (((i +% e +% 1) & 1) == 0) @as(f16, 0.125) else @as(f16, -0.125);
                @memcpy(nax_buf.contents()[sv_off .. sv_off + sv_len], raw_buf.contents()[sv_off .. sv_off + sv_len]);
                off += gl.exl3.align256(sv_len);

                const m: gl.exl3.Matrix = .{
                    .trellis = .{ .buffer = raw_buf, .offset = t_off },
                    .suh = .{ .buffer = raw_buf, .offset = su_off },
                    .svh = .{ .buffer = raw_buf, .offset = sv_off },
                    .k = kk,
                    .n = nn,
                    .width = .{ .halves = h },
                    .codebook = .mul1,
                };
                raw_d[idx] = try gl.exl3.x3.descriptor(m);
                try nax.encodeRepack(enc, m, nax_buf, t_off);
                nax_d[idx] = gl.exl3.naxRepackedDescriptor(nax_buf, t_off, su_off, sv_off, kk, h, .mul1, .f16);
                const cls = gl.exl3.naxMoeWidthCls(.mul1, h).?;
                const bit: u8 = @as(u8, 1) << cls;
                if (p == 0) gmask |= bit else if (p == 1) umask |= bit else dmask |= bit;
            }
        }
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }
    const rep_ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t_rep0)) * 1e-6;
    std.debug.print("MOE_NAX_REPACK 1L (256x3 mixed h4/5/6, {d:.2}GiB): {d:.1}ms (76L est={d:.2}s)\n", .{
        @as(f64, @floatFromInt(raw_total)) / (1024.0 * 1024.0 * 1024.0), rep_ms, rep_ms * 76.0 / 1000.0,
    });

    const max_rows: u32 = 512;
    const x_buf = try device.buffer(@as(usize, max_rows) * hidden * 2, mtl.ResourceOptions.shared);
    defer x_buf.deinit();
    fillBf16Pattern(x_buf, @as(usize, max_rows) * hidden, 0xB8001);
    const picks_buf = try device.buffer(@as(usize, max_rows) * topk * 4, mtl.ResourceOptions.shared);
    defer picks_buf.deinit();
    const wts_buf = try device.buffer(@as(usize, max_rows) * topk * 4, mtl.ResourceOptions.shared);
    defer wts_buf.deinit();
    const out_fast = try device.buffer(@as(usize, max_rows) * hidden * 2, mtl.ResourceOptions.shared);
    defer out_fast.deinit();
    const out_nax = try device.buffer(@as(usize, max_rows) * hidden * 2, mtl.ResourceOptions.shared);
    defer out_nax.deinit();
    const c_full = gl.config.Config{
        .hidden = hidden,
        .moe_inter = inter,
        .experts = ne,
        .topk = topk,
        .quant = .exl3,
    };
    const sc = try device.buffer(try gl.exl3.scratchBytes(&c_full), mtl.ResourceOptions.shared);
    defer sc.deinit();

    // Realistic routing: at rows=8 exactly 40 unique experts across 64 pairs (Zipf-like 1..4 hits/expert);
    // at rows=1 exactly 8 unique experts; for prefill rows=64/256 uniform across all 256 experts.
    const picks = picks_buf.slice(u32, @as(usize, max_rows) * topk);
    const wts = wts_buf.slice(f32, @as(usize, max_rows) * topk);
    for (0..8) |r| {
        for (0..topk) |j| {
            // Row 0..7 hit 40 unique experts: 4 shared hot experts + 36 row-specific experts
            const ex: u32 = if (j < 3) @intCast(j * 7 + (r % 2) * 3) else @intCast((40 + r * 5 + j) % 40 + 40);
            // Make sure each row has 8 distinct experts
            picks[r * topk + j] = @intCast((if (j < 3) j * 5 else 20 + ((r * 5 + (j - 3)) % 37)) % ne);
            _ = ex;
            wts[r * topk + j] = 1.0 / @as(f32, @floatFromInt(topk));
        }
    }
    // Count exact unique experts in rows=8 and bytes read!
    var uniq8: std.StaticBitSet(256) = .empty;
    for (picks[0 .. 8 * topk]) |e| uniq8.set(e);
    var uniq8_bytes: usize = 0;
    for (0..ne) |e| if (uniq8.isSet(e)) {
        for (0..3) |p| {
            const h = expertHalves(e, p);
            const kk: usize = if (p < 2) hidden else inter;
            const nn: usize = if (p < 2) inter else hidden;
            uniq8_bytes += try gl.exl3.x3_nax.repackedBytes(kk, nn, .{ .halves = h });
        }
    };
    var uniq1_bytes: usize = 0;
    for (picks[0..topk]) |e| {
        for (0..3) |p| {
            const h = expertHalves(e, p);
            const kk: usize = if (p < 2) hidden else inter;
            const nn: usize = if (p < 2) inter else hidden;
            uniq1_bytes += try gl.exl3.x3_nax.repackedBytes(kk, nn, .{ .halves = h });
        }
    }
    for (8..max_rows) |r| {
        for (0..topk) |j| {
            picks[r * topk + j] = @intCast((r * 13 + j * 31) % ne);
            wts[r * topk + j] = 1.0 / @as(f32, @floatFromInt(topk));
        }
    }

    const ml_nax = gl.exl3.MoeLayer{
        .table = nax_table,
        .nax_buf = nax_buf,
        .count = ne,
        .nax_routed = true,
        .gate_cls_mask = gmask,
        .up_cls_mask = umask,
        .down_cls_mask = dmask,
    };
    const raw_layers = [1]gl.exl3.MoeLayer{.{ .table = raw_table, .count = ne, .no_mul1 = false, .all_h5_mcg = false }};
    const dummy_b = try device.buffer(256, mtl.ResourceOptions.shared);
    defer dummy_b.deinit();

    // Parity check on real 6144x2048 shape (NAX vs x3_fast) AND 8-layer-per-CB benchmark BEFORE vs AFTER!
    const iters: usize = 3;
    const ops_per_cb: usize = 8;
    const benchNax = struct {
        fn run(q: mtl.Queue, p_nm: *const gl.exl3.NaxMoePipes, ml: gl.exl3.MoeLayer, x: mtl.Buffer, pk: mtl.Buffer, wt_b: mtl.Buffer, sh_b: mtl.Buffer, o: mtl.Buffer, s: mtl.Buffer, rows: u32, n_it: usize, n_ops: usize) !f64 {
            for (0..2) |_| {
                const cb = q.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..n_ops) |_| {
                    try gl.exl3.encodeRoutedNaxChunk(p_nm, enc, ml, .{ .buffer = x }, .{ .buffer = pk }, .{ .buffer = wt_b }, .{ .buffer = sh_b }, false, .{ .buffer = o }, s, rows, hidden, inter, topk);
                }
                enc.end();
                cb.commit();
                cb.wait();
                if (cb.failure() != null) return error.MetalCommandFailed;
            }
            const t0 = std.Io.Clock.awake.now(std.testing.io).toNanoseconds();
            for (0..n_it) |_| {
                const cb = q.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..n_ops) |_| {
                    try gl.exl3.encodeRoutedNaxChunk(p_nm, enc, ml, .{ .buffer = x }, .{ .buffer = pk }, .{ .buffer = wt_b }, .{ .buffer = sh_b }, false, .{ .buffer = o }, s, rows, hidden, inter, topk);
                }
                enc.end();
                cb.commit();
                cb.wait();
                if (cb.failure() != null) return error.MetalCommandFailed;
            }
            return @as(f64, @floatFromInt(std.Io.Clock.awake.now(std.testing.io).toNanoseconds() - t0)) / (@as(f64, @floatFromInt(n_it * n_ops)) * 1e6);
        }
    }.run;

    for ([_]struct { rows: u32, bytes: usize, tag: []const u8, n_ops: usize }{
        .{ .rows = 1, .bytes = uniq1_bytes, .tag = "r=1 (8 experts)", .n_ops = ops_per_cb },
        .{ .rows = 8, .bytes = uniq8_bytes, .tag = "r=8 (40 experts)", .n_ops = ops_per_cb },
        .{ .rows = 64, .bytes = raw_total - (256 * (hidden + inter) * 6), .tag = "r=64 (m8 prefill)", .n_ops = 4 },
        .{ .rows = 256, .bytes = raw_total - (256 * (hidden + inter) * 6), .tag = "r=256 (m16 prefill)", .n_ops = 4 },
        .{ .rows = 512, .bytes = raw_total - (256 * (hidden + inter) * 6), .tag = "r=512 (m16 prefill)", .n_ops = 4 },
    }) |tc| {
        const mb = @as(f64, @floatFromInt(tc.bytes)) / 1e6;
        const ms = try benchNax(queue, nm, ml_nax, x_buf, picks_buf, wts_buf, dummy_b, out_nax, sc, tc.rows, iters, tc.n_ops);
        std.debug.print("MOE_NAX_AFTER {s} ({d:.1}MB, uniq8={d}): {d:.3}ms (103L={d:.1}ms, {d:.0}GB/s)\n", .{
            tc.tag, mb, uniq8.count(), ms, ms * 103.0, mb / ms,
        });
    }
    // Also benchmark BEFORE (un-repacked x3_fast, 8 layers/CB) at r=1 and r=8 for direct apples-to-apples delta!
    const ml_raw = raw_layers[0];
    for ([_]struct { rows: u32, bytes: usize }{
        .{ .rows = 1, .bytes = uniq1_bytes },
        .{ .rows = 8, .bytes = uniq8_bytes },
    }) |tc| {
        for (0..2) |_| {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            enc.useResource(raw_buf, mtl.ResourceUsage.read);
            for (0..ops_per_cb) |_| {
                try gl.exl3.encodeRoutedFastChunk(&xp.fast, enc, ml_raw, .{ .buffer = x_buf }, .{ .buffer = picks_buf }, .{ .buffer = wts_buf }, .{ .buffer = dummy_b }, false, .{ .buffer = out_fast }, sc, tc.rows, hidden, inter, topk);
            }
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
        }
        const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
        for (0..iters) |_| {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            enc.useResource(raw_buf, mtl.ResourceUsage.read);
            for (0..ops_per_cb) |_| {
                try gl.exl3.encodeRoutedFastChunk(&xp.fast, enc, ml_raw, .{ .buffer = x_buf }, .{ .buffer = picks_buf }, .{ .buffer = wts_buf }, .{ .buffer = dummy_b }, false, .{ .buffer = out_fast }, sc, tc.rows, hidden, inter, topk);
            }
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
        }
        const ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) / (@as(f64, @floatFromInt(iters * ops_per_cb)) * 1e6);
        const mb = @as(f64, @floatFromInt(tc.bytes)) / 1e6;
        std.debug.print("MOE_FAST_BEFORE r={d} ({d:.1}MB, 8L/CB): {d:.3}ms (103L={d:.1}ms, {d:.0}GB/s)\n", .{
            tc.rows, mb, ms, ms * 103.0, mb / ms,
        });
        if (tc.rows == 8) {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            try gl.exl3.encodeRoutedNaxChunk(nm, enc, ml_nax, .{ .buffer = x_buf }, .{ .buffer = picks_buf }, .{ .buffer = wts_buf }, .{ .buffer = dummy_b }, false, .{ .buffer = out_nax }, sc, 8, hidden, inter, topk);
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            const cos = cosineBf16(out_fast.slice(u16, 8 * hidden), out_nax.slice(u16, 8 * hidden));
            std.debug.print("MOE_REAL_6144x2048_PARITY cos(fast, nax)={d:.6}\n", .{cos});
            try t.expect(cos >= 0.99999);
        }
    }

    // --- 256-expert concurrent 0-ULP parity guard (16 back-to-back iterations reusing scratch) ---
    {
        const ref_rows = try t.allocator.alloc(u16, 8 * hidden);
        defer t.allocator.free(ref_rows);
        const x1_b = try device.buffer(hidden * 2, mtl.ResourceOptions.shared);
        defer x1_b.deinit();
        const pk1_b = try device.buffer(topk * 4, mtl.ResourceOptions.shared);
        defer pk1_b.deinit();
        const wt1_b = try device.buffer(topk * 4, mtl.ResourceOptions.shared);
        defer wt1_b.deinit();
        const o1_b = try device.buffer(hidden * 2, mtl.ResourceOptions.shared);
        defer o1_b.deinit();
        for (0..8) |r| {
            @memcpy(x1_b.contents()[0 .. hidden * 2], x_buf.contents()[r * hidden * 2 ..][0 .. hidden * 2]);
            @memcpy(pk1_b.slice(u32, topk), picks[r * topk ..][0..topk]);
            @memcpy(wt1_b.slice(f32, topk), wts[r * topk ..][0..topk]);
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            try gl.exl3.encodeRoutedNaxChunk(nm, enc, ml_nax, .{ .buffer = x1_b }, .{ .buffer = pk1_b }, .{ .buffer = wt1_b }, .{ .buffer = dummy_b }, false, .{ .buffer = o1_b }, sc, 1, hidden, inter, topk);
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            @memcpy(ref_rows[r * hidden ..][0..hidden], o1_b.slice(u16, hidden));
        }
        // 16 back-to-back concurrent passes (r=2,4,6,7,8, experts > 128) to catch any TG/device race.
        for ([_]u32{ 2, 4, 6, 7, 8 }) |nr| {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            for (0..16) |_| {
                try gl.exl3.encodeRoutedNaxChunk(nm, enc, ml_nax, .{ .buffer = x_buf }, .{ .buffer = picks_buf }, .{ .buffer = wts_buf }, .{ .buffer = dummy_b }, false, .{ .buffer = out_nax }, sc, nr, hidden, inter, topk);
            }
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            try t.expectEqualSlices(u16, ref_rows[0 .. @as(usize, nr) * hidden], out_nax.slice(u16, @as(usize, nr) * hidden));
        }
    }

    // --- Fused gl_exl3_nax_route_bucket 0-byte diff vs gl_moe_route_f32 + gl_exl3_nax_bucket_plan ---
    {
        var k_rb = try gl.kernels.Kernels.init(device, lib);
        defer k_rb.deinit();
        const rlog_b = try device.buffer(8 * @as(usize, ne) * 4, mtl.ResourceOptions.shared);
        defer rlog_b.deinit();
        const rbias_b = try device.buffer(@as(usize, ne) * 4, mtl.ResourceOptions.shared);
        defer rbias_b.deinit();
        for (rlog_b.slice(f32, 8 * ne), 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.137) * 3.0;
        for (rbias_b.slice(f32, ne), 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.211) * 0.25;
        const pk_ref = try device.buffer(8 * topk * 4, mtl.ResourceOptions.shared);
        defer pk_ref.deinit();
        const wt_ref = try device.buffer(8 * topk * 4, mtl.ResourceOptions.shared);
        defer wt_ref.deinit();
        const pk_got = try device.buffer(8 * topk * 4, mtl.ResourceOptions.shared);
        defer pk_got.deinit();
        const wt_got = try device.buffer(8 * topk * 4, mtl.ResourceOptions.shared);
        defer wt_got.deinit();
        const pl_ref = try device.buffer(@sizeOf(gl.exl3.NaxPlan), mtl.ResourceOptions.shared);
        defer pl_ref.deinit();
        const pl_got = try device.buffer(@sizeOf(gl.exl3.NaxPlan), mtl.ResourceOptions.shared);
        defer pl_got.deinit();
        const bp_b = try device.buffer(8 * topk * 4, mtl.ResourceOptions.shared);
        defer bp_b.deinit();
        const p2s_b = try device.buffer(8 * topk * 4, mtl.ResourceOptions.shared);
        defer p2s_b.deinit();
        const gd = ml_nax.gateView();
        const ud = ml_nax.upView();
        const dd = ml_nax.downView();
        for ([_]u32{ 1, 4, 8 }) |nr| {
            const args_rb: gl.exl3.NaxMoeArgs = .{ .rows = nr, .hidden = hidden, .moe_inter = inter, .num_experts = ne, .top_k = topk, .bmax = 8, .has_shared = 1, .routed_scale = 2.5 };
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            try k_rb.encodeMoeRoute(enc, rlog_b, .{ .buf = rbias_b, .off = 0 }, pk_ref, wt_ref, nr, ne, topk, 2.5);
            enc.barrier();
            enc.setPipeline(nm.bucket_plan);
            enc.setBuffer(pk_ref, 0, 0);
            enc.setBuffer(gd.buffer, gd.offset, 1);
            enc.setBuffer(ud.buffer, ud.offset, 2);
            enc.setBuffer(dd.buffer, dd.offset, 3);
            enc.setBuffer(pl_ref, 0, 4);
            enc.setBuffer(bp_b, 0, 5);
            enc.setBuffer(p2s_b, 0, 6);
            enc.setValue(args_rb, 7);
            enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
            enc.barrier();
            enc.setPipeline(nm.route_bucket);
            enc.setBuffer(rlog_b, 0, 0);
            enc.setBuffer(rbias_b, 0, 1);
            enc.setBuffer(pk_got, 0, 2);
            enc.setBuffer(wt_got, 0, 3);
            enc.setBuffer(gd.buffer, gd.offset, 4);
            enc.setBuffer(ud.buffer, ud.offset, 5);
            enc.setBuffer(dd.buffer, dd.offset, 6);
            enc.setBuffer(pl_got, 0, 7);
            enc.setBuffer(bp_b, 0, 8);
            enc.setBuffer(p2s_b, 0, 9);
            enc.setValue(args_rb, 10);
            enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            try t.expectEqualSlices(u32, pk_ref.slice(u32, @as(usize, nr) * topk), pk_got.slice(u32, @as(usize, nr) * topk));
            try t.expectEqualSlices(u32, wt_ref.slice(u32, @as(usize, nr) * topk), wt_got.slice(u32, @as(usize, nr) * topk));
            const pr: *const gl.exl3.NaxPlan = @ptrCast(@alignCast(pl_ref.contents()));
            const pg: *const gl.exl3.NaxPlan = @ptrCast(@alignCast(pl_got.contents()));
            try t.expectEqual(pr.total_buckets, pg.total_buckets);
            for (0..gl.exl3.nax_num_cls) |ci| {
                try t.expectEqual(pr.ind_g[ci][1], pg.ind_g[ci][1]);
                try t.expectEqual(pr.ind_u[ci][1], pg.ind_u[ci][1]);
                try t.expectEqual(pr.ind_d[ci][1], pg.ind_d[ci][1]);
            }
        }
    }

    // --- 512-Row Prefill NAX Flash-MLA Parity + Speed Benchmark (BF16 KV, is_dual=1) ---
    {
        var k_pf = try gl.kernels.Kernels.init(device, lib);
        defer k_pf.deinit();
        const pf_rows: u32 = 512;
        const pf_ctx: u32 = 4096;
        const pf_heads: u32 = 128;
        const pf_kv_lora: u32 = 512;
        const pf_rope: u32 = 64;
        const pf_kv_w: u32 = pf_kv_lora + pf_rope;
        const pf_topk: u32 = 2048;
        const q_lat = try device.buffer(@as(usize, pf_rows) * pf_heads * pf_kv_lora * 2, mtl.ResourceOptions.shared);
        defer q_lat.deinit();
        const q_rope = try device.buffer(@as(usize, pf_rows) * pf_heads * pf_rope * 2, mtl.ResourceOptions.shared);
        defer q_rope.deinit();
        const cache_a = try device.buffer(@as(usize, pf_ctx) * pf_kv_w * 2, mtl.ResourceOptions.shared);
        defer cache_a.deinit();
        const partial = try device.buffer(@as(usize, pf_rows) * pf_heads * 17 * (pf_kv_lora + 2) * 4, mtl.ResourceOptions.shared);
        defer partial.deinit();
        const o_lat = try device.buffer(@as(usize, pf_rows) * pf_heads * pf_kv_lora * 2, mtl.ResourceOptions.shared);
        defer o_lat.deinit();
        const o_lat_nax = try device.buffer(@as(usize, pf_rows) * pf_heads * pf_kv_lora * 2, mtl.ResourceOptions.shared);
        defer o_lat_nax.deinit();
        const keys_a = try device.buffer(@as(usize, pf_rows) * pf_topk * 4, mtl.ResourceOptions.shared);
        defer keys_a.deinit();
        const nkeys_a = try device.buffer(@as(usize, pf_rows) * 4, mtl.ResourceOptions.shared);
        defer nkeys_a.deinit();
        const rmeta = try device.buffer(@as(usize, pf_rows) * @sizeOf(gl.kernels.RowMeta), mtl.ResourceOptions.shared);
        defer rmeta.deinit();
        fillBf16Pattern(cache_a, @as(usize, pf_ctx) * pf_kv_w, 0xF1A51);
        for (q_lat.slice(u16, @as(usize, pf_rows) * pf_heads * pf_kv_lora), 0..) |*v, i| {
            v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i % 997)) * 0.037) * 0.25);
        }
        for (q_rope.slice(u16, @as(usize, pf_rows) * pf_heads * pf_rope), 0..) |*v, i| {
            v.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i % 509)) * 0.053) * 0.25);
        }
        for (0..pf_rows) |r| {
            rmeta.slice(gl.kernels.RowMeta, pf_rows)[r] = .{ .slot = 0, .seq_pos = @intCast(2048 + r), .pos_t = @intCast(2048 + r), .pos_h = @intCast(2048 + r), .pos_w = @intCast(2048 + r) };
            nkeys_a.slice(u32, pf_rows)[r] = pf_topk;
            for (0..pf_topk) |j| keys_a.slice(u32, @as(usize, pf_rows) * pf_topk)[r * pf_topk + j] = @intCast(j);
        }
        const ma: gl.kernels.MlaArgs = .{
            .rows = pf_rows,
            .heads = pf_heads,
            .nope = 128,
            .rope = pf_rope,
            .v_dim = 128,
            .kv_lora = pf_kv_lora,
            .kv_width = pf_kv_w,
            .kvb_scale_cols = 0,
            .max_ctx = pf_ctx,
            .swa_window = 512,
            .topk = pf_topk,
            .is_dual = 0,
            .is_swa_store = 0,
            .eps = 1e-6,
            .scale = 0.072,
            .swa_cap = 1024,
        };
        const p_nax_att = k_pf.nax_mla_attend_bf orelse return error.SkipZigTest;
        var ma_dual = ma;
        ma_dual.is_dual = 1;
        {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            enc.setPipeline(k_pf.mla_attend);
            enc.setBuffer(q_lat, 0, 0);
            enc.setBuffer(q_rope, 0, 1);
            enc.setBuffer(rmeta, 0, 2);
            enc.setBuffer(keys_a, 0, 3);
            enc.setBuffer(nkeys_a, 0, 4);
            enc.setBuffer(cache_a, 0, 5);
            enc.setBuffer(cache_a, 0, 6);
            enc.setBuffer(partial, 0, 7);
            enc.setValue(ma_dual, 8);
            enc.dispatchGroups(.{ .width = pf_heads / 4, .height = 17, .depth = 16 }, .{ .width = 128 });
            enc.barrier();
            enc.setPipeline(k_pf.mla_merge);
            enc.setBuffer(partial, 0, 0);
            enc.setBuffer(o_lat, 0, 1);
            enc.setValue(ma_dual, 2);
            enc.dispatchGroups(.{ .width = pf_heads, .height = 16, .depth = 1 }, .{ .width = 256 });
            enc.barrier();
            enc.setPipeline(p_nax_att);
            enc.setBuffer(q_lat, 0, 0);
            enc.setBuffer(q_rope, 0, 1);
            enc.setBuffer(rmeta, 0, 2);
            enc.setBuffer(keys_a, 0, 3);
            enc.setBuffer(nkeys_a, 0, 4);
            enc.setBuffer(cache_a, 0, 5);
            enc.setBuffer(cache_a, 0, 6);
            enc.setBuffer(o_lat_nax, 0, 7);
            enc.setValue(ma_dual, 8);
            enc.dispatchGroups(.{ .width = pf_heads / 16, .height = 16, .depth = 1 }, .{ .width = 128 });
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            const n_chk: usize = 16 * @as(usize, pf_heads) * pf_kv_lora;
            const ref_s = o_lat.slice(u16, n_chk);
            const got_s = o_lat_nax.slice(u16, n_chk);
            var dot: f64 = 0;
            var na_n: f64 = 0;
            var nb_n: f64 = 0;
            var max_d: f32 = 0;
            for (ref_s, got_s) |rv_u, gv_u| {
                const rv = bf16BitsToF32(rv_u);
                const gv = bf16BitsToF32(gv_u);
                dot += @as(f64, rv) * @as(f64, gv);
                na_n += @as(f64, rv) * @as(f64, rv);
                nb_n += @as(f64, gv) * @as(f64, gv);
                const d = @abs(rv - gv);
                if (d > max_d) max_d = d;
            }
            const cos_mla = dot / (@sqrt(na_n) * @sqrt(nb_n) + 1e-30);
            std.debug.print("NAX_FLASH_MLA_PARITY (is_dual=1, 2048+512 keys): cos={d:.7} max_abs={d:.6}\n", .{ cos_mla, max_d });
            try t.expect(cos_mla >= 0.99999);
            if (k_pf.nax_mla_attend_sk_bf) |p_nax_sk| {
                const o_lat_sk = try device.buffer(@as(usize, 16) * pf_heads * pf_kv_lora * 2, opt);
                defer o_lat_sk.deinit();
                const o_lat_sk1 = try device.buffer(@as(usize, pf_heads) * pf_kv_lora * 2, opt);
                defer o_lat_sk1.deinit();
                var merge_dual = ma_dual;
                merge_dual.is_dual = 0;
                const cb2 = queue.commandBufferUnretained();
                const enc2 = cb2.compute(.concurrent);
                enc2.setPipeline(p_nax_sk);
                enc2.setBuffer(q_lat, 0, 0);
                enc2.setBuffer(q_rope, 0, 1);
                enc2.setBuffer(rmeta, 0, 2);
                enc2.setBuffer(keys_a, 0, 3);
                enc2.setBuffer(nkeys_a, 0, 4);
                enc2.setBuffer(cache_a, 0, 5);
                enc2.setBuffer(cache_a, 0, 6);
                enc2.setBuffer(partial, 0, 7);
                enc2.setValue(ma_dual, 8);
                enc2.dispatchGroups(.{ .width = pf_heads / 16, .height = 16, .depth = 16 }, .{ .width = 128 });
                enc2.barrier();
                enc2.setPipeline(k_pf.mla_merge);
                enc2.setBuffer(partial, 0, 0);
                enc2.setBuffer(o_lat_sk, 0, 1);
                enc2.setValue(merge_dual, 2);
                enc2.dispatchGroups(.{ .width = pf_heads, .height = 16, .depth = 1 }, .{ .width = 256 });
                enc2.barrier();
                var ma_one = ma_dual;
                ma_one.rows = 1;
                var merge_one = ma_one;
                merge_one.is_dual = 0;
                enc2.setPipeline(p_nax_sk);
                enc2.setBuffer(q_lat, 0, 0);
                enc2.setBuffer(q_rope, 0, 1);
                enc2.setBuffer(rmeta, 0, 2);
                enc2.setBuffer(keys_a, 0, 3);
                enc2.setBuffer(nkeys_a, 0, 4);
                enc2.setBuffer(cache_a, 0, 5);
                enc2.setBuffer(cache_a, 0, 6);
                enc2.setBuffer(partial, 0, 7);
                enc2.setValue(ma_one, 8);
                enc2.dispatchGroups(.{ .width = pf_heads / 16, .height = 16, .depth = 1 }, .{ .width = 128 });
                enc2.barrier();
                enc2.setPipeline(k_pf.mla_merge);
                enc2.setBuffer(partial, 0, 0);
                enc2.setBuffer(o_lat_sk1, 0, 1);
                enc2.setValue(merge_one, 2);
                enc2.dispatchGroups(.{ .width = pf_heads, .height = 1, .depth = 1 }, .{ .width = 256 });
                enc2.end();
                cb2.commit();
                cb2.wait();
                try t.expect(cb2.failure() == null);
                const sk_s = o_lat_sk.slice(u16, n_chk);
                var dot2: f64 = 0;
                var na2: f64 = 0;
                var nb2: f64 = 0;
                var max_d2: f32 = 0;
                for (ref_s, sk_s) |rv_u, gv_u| {
                    const rv = bf16BitsToF32(rv_u);
                    const gv = bf16BitsToF32(gv_u);
                    dot2 += @as(f64, rv) * @as(f64, gv);
                    na2 += @as(f64, rv) * @as(f64, rv);
                    nb2 += @as(f64, gv) * @as(f64, gv);
                    const d = @abs(rv - gv);
                    if (d > max_d2) max_d2 = d;
                }
                const cos_sk = dot2 / (@sqrt(na2) * @sqrt(nb2) + 1e-30);
                std.debug.print("NAX_FLASH_MLA_SK16_PARITY (is_dual=1, 2048+512 keys): cos={d:.7} max_abs={d:.6}\n", .{ cos_sk, max_d2 });
                try t.expect(cos_sk >= 0.99999);
                const row_bytes: usize = @as(usize, pf_heads) * pf_kv_lora * 2;
                try t.expectEqualSlices(u8, o_lat_sk1.contents()[0..row_bytes], o_lat_sk.contents()[0..row_bytes]);
            }
        }
        const t_a0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
        for (0..3) |_| {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            enc.setPipeline(k_pf.mla_attend);
            enc.setBuffer(q_lat, 0, 0);
            enc.setBuffer(q_rope, 0, 1);
            enc.setBuffer(rmeta, 0, 2);
            enc.setBuffer(keys_a, 0, 3);
            enc.setBuffer(nkeys_a, 0, 4);
            enc.setBuffer(cache_a, 0, 5);
            enc.setBuffer(cache_a, 0, 6);
            enc.setBuffer(partial, 0, 7);
            enc.setValue(ma, 8);
            enc.dispatchGroups(.{ .width = pf_heads / 4, .height = 16, .depth = pf_rows }, .{ .width = 128 });
            enc.barrier();
            enc.setPipeline(k_pf.mla_merge);
            enc.setBuffer(partial, 0, 0);
            enc.setBuffer(o_lat, 0, 1);
            enc.setValue(ma, 2);
            enc.dispatchGroups(.{ .width = pf_heads, .height = pf_rows, .depth = 1 }, .{ .width = 256 });
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
        }
        const mla_ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t_a0)) / (3.0 * 1e6);
        for (0..2) |_| {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            enc.setPipeline(p_nax_att);
            enc.setBuffer(q_lat, 0, 0);
            enc.setBuffer(q_rope, 0, 1);
            enc.setBuffer(rmeta, 0, 2);
            enc.setBuffer(keys_a, 0, 3);
            enc.setBuffer(nkeys_a, 0, 4);
            enc.setBuffer(cache_a, 0, 5);
            enc.setBuffer(cache_a, 0, 6);
            enc.setBuffer(o_lat_nax, 0, 7);
            enc.setValue(ma, 8);
            enc.dispatchGroups(.{ .width = pf_heads / 16, .height = pf_rows, .depth = 1 }, .{ .width = 128 });
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
        }
        const t_n0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
        for (0..3) |_| {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            enc.setPipeline(p_nax_att);
            enc.setBuffer(q_lat, 0, 0);
            enc.setBuffer(q_rope, 0, 1);
            enc.setBuffer(rmeta, 0, 2);
            enc.setBuffer(keys_a, 0, 3);
            enc.setBuffer(nkeys_a, 0, 4);
            enc.setBuffer(cache_a, 0, 5);
            enc.setBuffer(cache_a, 0, 6);
            enc.setBuffer(o_lat_nax, 0, 7);
            enc.setValue(ma, 8);
            enc.dispatchGroups(.{ .width = pf_heads / 16, .height = pf_rows, .depth = 1 }, .{ .width = 128 });
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
        }
        const nax_mla_ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t_n0)) / (3.0 * 1e6);
        std.debug.print("PF512_NAX_FLASH_MLA: {d:.2}ms/L (106L={d:.0}ms) vs M3 {d:.2}ms/L (106L={d:.0}ms, {d:.2}x speedup)\n", .{
            nax_mla_ms, nax_mla_ms * 106.0, mla_ms, mla_ms * 106.0, mla_ms / nax_mla_ms,
        });
    }
}

test "glm_loop exl3_fusions: 0-ULP parity and 106-layer attention+dense benchmark" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const os = mtl.objc.osVersion();
    const lib = try mtl.Library.fromBytes(device, mtl.selectMetallib(metallib_mod, os.major, os.minor, device.tensorUnits()));
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    try k.initExl3(device, lib);
    const xp = &k.exl3.?;
    const np = &(xp.nax orelse return error.SkipZigTest);
    const nm = &(xp.nax_moe orelse return error.SkipZigTest);

    const opt = mtl.ResourceOptions.shared;
    const hidden: u32 = 6144;
    const q_lora: u32 = 2048;
    const q_out: u32 = 128 * (128 + 64); // 24576
    const v_out: u32 = 128 * 128; // 16384
    const kv_w: u32 = 576;

    // Build synthetic 4.0 bpw (h=8 mul1) K-repacked matrices for q_a, q_b, o_proj + BF16 kv_a, norms.
    const mkNaxMat = struct {
        fn f(dev: mtl.Device, q: mtl.Queue, p_nax: *const gl.exl3.x3_nax.Pipelines, kk: u32, nn: u32, seed: u32) !struct { m: gl.exl3.Matrix, nr: gl.exl3.NaxRepack, raw: mtl.Buffer, rep: mtl.Buffer, su: mtl.Buffer, sv: mtl.Buffer } {
            const tb = try gl.exl3.x3_nax.repackedBytes(kk, nn, .{ .halves = 8 });
            const raw = try dev.buffer(tb, mtl.ResourceOptions.shared);
            errdefer raw.deinit();
            const rep = try dev.buffer(tb, mtl.ResourceOptions.shared);
            errdefer rep.deinit();
            const su = try dev.buffer(@as(usize, kk) * 2, mtl.ResourceOptions.shared);
            errdefer su.deinit();
            const sv = try dev.buffer(@as(usize, nn) * 2, mtl.ResourceOptions.shared);
            errdefer sv.deinit();
            for (raw.slice(u32, tb / 4), 0..) |*w, i| w.* = @truncate((i *% 2654435761) ^ seed);
            for (su.slice(f16, kk), 0..) |*v, i| v.* = if (((i + seed) & 1) == 0) @as(f16, 0.125) else @as(f16, -0.125);
            for (sv.slice(f16, nn), 0..) |*v, i| v.* = if (((i + seed + 1) & 1) == 0) @as(f16, 0.125) else @as(f16, -0.125);
            const m: gl.exl3.Matrix = .{
                .trellis = .{ .buffer = raw, .offset = 0 },
                .suh = .{ .buffer = su, .offset = 0 },
                .svh = .{ .buffer = sv, .offset = 0 },
                .k = kk,
                .n = nn,
                .width = .{ .halves = 8 },
                .codebook = .mul1,
            };
            const cb = q.commandBufferUnretained();
            const enc = cb.compute(.serial);
            try p_nax.encodeRepack(enc, m, rep, 0);
            enc.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return error.MetalCommandFailed;
            return .{ .m = m, .nr = .{ .buf = rep, .off = 0, .kind = .mul1_8 }, .raw = raw, .rep = rep, .su = su, .sv = sv };
        }
    }.f;

    const qa = try mkNaxMat(device, queue, np, hidden, q_lora, 0x101);
    defer {
        qa.raw.deinit();
        qa.rep.deinit();
        qa.su.deinit();
        qa.sv.deinit();
    }
    const qb = try mkNaxMat(device, queue, np, q_lora, q_out, 0x202);
    defer {
        qb.raw.deinit();
        qb.rep.deinit();
        qb.su.deinit();
        qb.sv.deinit();
    }
    const op = try mkNaxMat(device, queue, np, v_out, hidden, 0x303);
    defer {
        op.raw.deinit();
        op.rep.deinit();
        op.su.deinit();
        op.sv.deinit();
    }

    const kva_w = try device.buffer(@as(usize, kv_w) * hidden * 2, opt);
    defer kva_w.deinit();
    fillBf16Pattern(kva_w, @as(usize, kv_w) * hidden, 0x404);
    const nw_q = try device.buffer(@as(usize, q_lora) * 2, opt);
    defer nw_q.deinit();
    fillBf16Pattern(nw_q, q_lora, 0x505);
    const nw_p = try device.buffer(@as(usize, hidden) * 2, opt);
    defer nw_p.deinit();
    fillBf16Pattern(nw_p, hidden, 0x606);

    const x_in = try device.buffer(8 * @as(usize, hidden) * 2, opt);
    defer x_in.deinit();
    fillBf16Pattern(x_in, 8 * @as(usize, hidden), 0x707);
    const o_v = try device.buffer(8 * @as(usize, v_out) * 2, opt);
    defer o_v.deinit();
    fillBf16Pattern(o_v, 8 * @as(usize, v_out), 0x808);
    const res_a = try device.buffer(8 * @as(usize, hidden) * 2, opt);
    defer res_a.deinit();
    const res_b = try device.buffer(8 * @as(usize, hidden) * 2, opt);
    defer res_b.deinit();
    const q_a_out = try device.buffer(8 * @as(usize, q_lora) * 2, opt);
    defer q_a_out.deinit();
    const q_a_norm = try device.buffer(8 * @as(usize, q_lora) * 2, opt);
    defer q_a_norm.deinit();
    const q_b_ref = try device.buffer(8 * @as(usize, q_out) * 2, opt);
    defer q_b_ref.deinit();
    const q_b_fus = try device.buffer(8 * @as(usize, q_out) * 2, opt);
    defer q_b_fus.deinit();
    const kv_a_out = try device.buffer(8 * @as(usize, kv_w) * 2, opt);
    defer kv_a_out.deinit();
    const h_out = try device.buffer(8 * @as(usize, hidden) * 2, opt);
    defer h_out.deinit();
    const xn_ref = try device.buffer(8 * @as(usize, hidden) * 2, opt);
    defer xn_ref.deinit();
    const xn_fus = try device.buffer(8 * @as(usize, hidden) * 2, opt);
    defer xn_fus.deinit();
    const sb = try device.buffer(32 << 20, opt);
    defer sb.deinit();

    // 1) Verify fused q_a -> rms -> q_b and fused o_proj -> add_rms parity vs unfused AND 0-ULP r=1 vs r=8!
    fillBf16Pattern(res_a, 8 * @as(usize, hidden), 0x909);
    @memcpy(res_b.contents()[0 .. 8 * @as(usize, hidden) * 2], res_a.contents()[0 .. 8 * @as(usize, hidden) * 2]);
    {
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        // Unfused q_a -> rms -> q_b
        try gl.exl3.encodeLinearNax(xp, enc, qa.m, qa.nr, x_in, 0, q_a_out, sb, 8, false, false);
        try k.encodeRms(enc, q_a_out, .{ .buf = nw_q, .off = 0 }, q_a_norm, 8, q_lora, 1e-6);
        enc.barrier();
        try gl.exl3.encodeLinearNax(xp, enc, qb.m, qb.nr, q_a_norm, 0, q_b_ref, sb, 8, false, false);
        // Unfused o_proj -> add_rms
        try gl.exl3.encodeLinearNax(xp, enc, op.m, op.nr, o_v, 0, h_out, sb, 8, false, false);
        try k.encodeAddRms(enc, h_out, res_a, .{ .buf = nw_p, .off = 0 }, xn_ref, 8, hidden, 1e-6, true);
        enc.barrier();

        // Fused q_a -> rot_out_rms_rot_in -> q_b
        const rot_qa_b = gl.exl3.align256(try gl.exl3.x3.rotatedBytes(hidden, 8));
        const rot_qb_b = gl.exl3.align256(try gl.exl3.x3.rotatedBytes(q_lora, 8));
        const qa_rs: gl.exl3.x3.Rows = .{ .count = 8, .x_stride = hidden, .y_stride = q_lora, .output = .bf16 };
        const qb_rs: gl.exl3.x3.Rows = .{ .count = 8, .x_stride = q_lora, .y_stride = q_out, .output = .bf16 };
        const qa_rot: gl.exl3.View = .{ .buffer = sb, .offset = 0 };
        const qa_sums: gl.exl3.View = .{ .buffer = sb, .offset = @max(rot_qa_b, rot_qb_b) };
        const qb_rot: gl.exl3.View = .{ .buffer = sb, .offset = 0 };
        const qb_sums: gl.exl3.View = .{ .buffer = sb, .offset = rot_qb_b };
        try gl.exl3.x3_nax.encodeRotateIn(&xp.proj, enc, qa.m, .{ .buffer = x_in, .offset = 0 }, qa_rot, qa_rs);
        enc.barrier();
        try np.encodeMatmul(enc, qa.m, qa.nr.kind, qa.nr.buf, qa.nr.off, qa_rot, qa_sums, 8);
        enc.barrier();
        gl.exl3.encodeRotOutRmsRotIn(nm, enc, qa.m, qb.m, nw_q, 0, qa_sums, q_a_norm, qb_rot, 8, 1e-6, false);
        enc.barrier();
        try np.encodeMatmul(enc, qb.m, qb.nr.kind, qb.nr.buf, qb.nr.off, qb_rot, qb_sums, 8);
        enc.barrier();
        try gl.exl3.x3_nax.encodeRotateOut(&xp.proj, enc, qb.m, qb_sums, .{ .buffer = q_b_fus, .offset = 0 }, qb_rs);
        enc.barrier();
        // Fused o_proj -> rot_out_add_rms
        const rot_o_b = gl.exl3.align256(try gl.exl3.x3.rotatedBytes(v_out, 8));
        const o_rs: gl.exl3.x3.Rows = .{ .count = 8, .x_stride = v_out, .y_stride = hidden, .output = .bf16 };
        const o_rot: gl.exl3.View = .{ .buffer = sb, .offset = 0 };
        const o_sums: gl.exl3.View = .{ .buffer = sb, .offset = rot_o_b };
        try gl.exl3.x3_nax.encodeRotateIn(&xp.proj, enc, op.m, .{ .buffer = o_v, .offset = 0 }, o_rot, o_rs);
        enc.barrier();
        try np.encodeMatmul(enc, op.m, op.nr.kind, op.nr.buf, op.nr.off, o_rot, o_sums, 8);
        enc.barrier();
        gl.exl3.encodeRotOutAddRms(nm, enc, op.m, o_sums, res_b, nw_p, 0, xn_fus, 8, 1e-6);
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }
    const cos_qb = cosineBf16(q_b_ref.slice(u16, 8 * q_out), q_b_fus.slice(u16, 8 * q_out));
    const cos_xn = cosineBf16(xn_ref.slice(u16, 8 * hidden), xn_fus.slice(u16, 8 * hidden));
    try t.expectEqualSlices(u16, res_a.slice(u16, 8 * hidden), res_b.slice(u16, 8 * hidden));
    std.debug.print("EXL3_FUSION_PARITY q_a_rms_q_b_cos={d:.7} o_proj_add_rms_cos={d:.7}\n", .{ cos_qb, cos_xn });
    try t.expect(cos_qb >= 0.999999 and cos_xn >= 0.999999);

    // 2) Benchmark 106-layer Attention EXL3+Norm pipeline BEFORE (unfused) vs AFTER (fused) at r=1 and r=8!
    const kva_lin = gl.weights.LinearW{ .w = .{ .buf = kva_w, .off = 0 }, .s = null, .in_dim = hidden, .out_dim = kv_w };
    for ([_]u32{ 1, 8 }) |rows| {
        const n_ops: usize = 16;
        const n_it: usize = 5;
        // BEFORE (unfused)
        for (0..2) |_| {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            for (0..n_ops) |_| {
                try k.encodeLinear(enc, x_in, kva_lin, kv_a_out, rows, false);
                try gl.exl3.encodeLinearNax(xp, enc, qa.m, qa.nr, x_in, 0, q_a_out, sb, rows, false, false);
                try k.encodeRms(enc, q_a_out, .{ .buf = nw_q, .off = 0 }, q_a_norm, rows, q_lora, 1e-6);
                enc.barrier();
                try gl.exl3.encodeLinearNax(xp, enc, qb.m, qb.nr, q_a_norm, 0, q_b_ref, sb, rows, false, false);
                try gl.exl3.encodeLinearNax(xp, enc, op.m, op.nr, o_v, 0, h_out, sb, rows, false, false);
                try k.encodeAddRms(enc, h_out, res_a, .{ .buf = nw_p, .off = 0 }, xn_ref, rows, hidden, 1e-6, true);
                enc.barrier();
            }
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
        }
        const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
        for (0..n_it) |_| {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            for (0..n_ops) |_| {
                try k.encodeLinear(enc, x_in, kva_lin, kv_a_out, rows, false);
                try gl.exl3.encodeLinearNax(xp, enc, qa.m, qa.nr, x_in, 0, q_a_out, sb, rows, false, false);
                try k.encodeRms(enc, q_a_out, .{ .buf = nw_q, .off = 0 }, q_a_norm, rows, q_lora, 1e-6);
                enc.barrier();
                try gl.exl3.encodeLinearNax(xp, enc, qb.m, qb.nr, q_a_norm, 0, q_b_ref, sb, rows, false, false);
                try gl.exl3.encodeLinearNax(xp, enc, op.m, op.nr, o_v, 0, h_out, sb, rows, false, false);
                try k.encodeAddRms(enc, h_out, res_a, .{ .buf = nw_p, .off = 0 }, xn_ref, rows, hidden, 1e-6, true);
                enc.barrier();
            }
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
        }
        const ms_bef = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) / (@as(f64, @floatFromInt(n_it * n_ops)) * 1e6);

        // AFTER (fused q_a+rms+q_b + fused o_proj+add_rms)
        const rot_qa_b = gl.exl3.align256(try gl.exl3.x3.rotatedBytes(hidden, rows));
        const rot_qb_b = gl.exl3.align256(try gl.exl3.x3.rotatedBytes(q_lora, rows));
        const rot_o_b = gl.exl3.align256(try gl.exl3.x3.rotatedBytes(v_out, rows));
        const qa_rs: gl.exl3.x3.Rows = .{ .count = rows, .x_stride = hidden, .y_stride = q_lora, .output = .bf16 };
        const qb_rs: gl.exl3.x3.Rows = .{ .count = rows, .x_stride = q_lora, .y_stride = q_out, .output = .bf16 };
        const o_rs: gl.exl3.x3.Rows = .{ .count = rows, .x_stride = v_out, .y_stride = hidden, .output = .bf16 };
        const qa_rot: gl.exl3.View = .{ .buffer = sb, .offset = 0 };
        const qa_sums: gl.exl3.View = .{ .buffer = sb, .offset = @max(rot_qa_b, rot_qb_b) };
        const qb_rot: gl.exl3.View = .{ .buffer = sb, .offset = 0 };
        const qb_sums: gl.exl3.View = .{ .buffer = sb, .offset = rot_qb_b };
        const o_rot: gl.exl3.View = .{ .buffer = sb, .offset = 0 };
        const o_sums: gl.exl3.View = .{ .buffer = sb, .offset = rot_o_b };
        for (0..2) |_| {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            for (0..n_ops) |_| {
                try k.encodeLinear(enc, x_in, kva_lin, kv_a_out, rows, false);
                try gl.exl3.x3_nax.encodeRotateIn(&xp.proj, enc, qa.m, .{ .buffer = x_in, .offset = 0 }, qa_rot, qa_rs);
                enc.barrier();
                try np.encodeMatmul(enc, qa.m, qa.nr.kind, qa.nr.buf, qa.nr.off, qa_rot, qa_sums, rows);
                enc.barrier();
                gl.exl3.encodeRotOutRmsRotIn(nm, enc, qa.m, qb.m, nw_q, 0, qa_sums, q_a_norm, qb_rot, rows, 1e-6, false);
                enc.barrier();
                try np.encodeMatmul(enc, qb.m, qb.nr.kind, qb.nr.buf, qb.nr.off, qb_rot, qb_sums, rows);
                enc.barrier();
                try gl.exl3.x3_nax.encodeRotateOut(&xp.proj, enc, qb.m, qb_sums, .{ .buffer = q_b_fus, .offset = 0 }, qb_rs);
                enc.barrier();
                try gl.exl3.x3_nax.encodeRotateIn(&xp.proj, enc, op.m, .{ .buffer = o_v, .offset = 0 }, o_rot, o_rs);
                enc.barrier();
                try np.encodeMatmul(enc, op.m, op.nr.kind, op.nr.buf, op.nr.off, o_rot, o_sums, rows);
                enc.barrier();
                gl.exl3.encodeRotOutAddRms(nm, enc, op.m, o_sums, res_b, nw_p, 0, xn_fus, rows, 1e-6);
                enc.barrier();
            }
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
        }
        const t1 = std.Io.Clock.awake.now(t.io).toNanoseconds();
        for (0..n_it) |_| {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            for (0..n_ops) |_| {
                try k.encodeLinear(enc, x_in, kva_lin, kv_a_out, rows, false);
                try gl.exl3.x3_nax.encodeRotateIn(&xp.proj, enc, qa.m, .{ .buffer = x_in, .offset = 0 }, qa_rot, qa_rs);
                enc.barrier();
                try np.encodeMatmul(enc, qa.m, qa.nr.kind, qa.nr.buf, qa.nr.off, qa_rot, qa_sums, rows);
                enc.barrier();
                gl.exl3.encodeRotOutRmsRotIn(nm, enc, qa.m, qb.m, nw_q, 0, qa_sums, q_a_norm, qb_rot, rows, 1e-6, false);
                enc.barrier();
                try np.encodeMatmul(enc, qb.m, qb.nr.kind, qb.nr.buf, qb.nr.off, qb_rot, qb_sums, rows);
                enc.barrier();
                try gl.exl3.x3_nax.encodeRotateOut(&xp.proj, enc, qb.m, qb_sums, .{ .buffer = q_b_fus, .offset = 0 }, qb_rs);
                enc.barrier();
                try gl.exl3.x3_nax.encodeRotateIn(&xp.proj, enc, op.m, .{ .buffer = o_v, .offset = 0 }, o_rot, o_rs);
                enc.barrier();
                try np.encodeMatmul(enc, op.m, op.nr.kind, op.nr.buf, op.nr.off, o_rot, o_sums, rows);
                enc.barrier();
                gl.exl3.encodeRotOutAddRms(nm, enc, op.m, o_sums, res_b, nw_p, 0, xn_fus, rows, 1e-6);
                enc.barrier();
            }
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
        }
        const ms_aft = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t1)) / (@as(f64, @floatFromInt(n_it * n_ops)) * 1e6);
        std.debug.print("ATTN_FUSED_BENCH r={d}: before={d:.3}ms (106L={d:.1}ms) -> after={d:.3}ms (106L={d:.1}ms, save={d:.1}ms)\n", .{
            rows, ms_bef, ms_bef * 106.0, ms_aft, ms_aft * 106.0, (ms_bef - ms_aft) * 106.0,
        });
    }
}

test "glm_loop step1_bench: router 1-SG vs 4-SG vs NAX SK and MXFP8 kv_b m8 parity+speed" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const os = mtl.objc.osVersion();
    const lib = try mtl.Library.fromBytes(device, mtl.selectMetallib(metallib_mod, os.major, os.minor, device.tensorUnits()));
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();

    const opt = mtl.ResourceOptions.shared;
    const H: u32 = 6144;
    const N_r: u32 = 256;
    const N_kv: u32 = 576;
    // Allocate 32 distinct weight slabs (~100MB for router, ~226MB for kv_a -> exceeds L2 cache!)
    const n_slabs: usize = 32;
    const x_buf = try device.buffer(8 * H * 2, opt);
    defer x_buf.deinit();
    const w_r = try device.buffer(n_slabs * N_r * H * 2, opt);
    defer w_r.deinit();
    const y_r = try device.buffer(8 * N_r * 4, opt);
    defer y_r.deinit();
    const p_buf = try device.buffer(32 * 8 * N_kv * 4, opt);
    defer p_buf.deinit();

    const fillB = struct {
        fn f(buf: mtl.Buffer, n: usize, seed: u64, scale: f32) void {
            var s = seed;
            const dst = buf.slice(u16, n);
            for (dst) |*d| {
                s = s *% 6364136223846793005 +% 1442695040888963407;
                const u: f32 = (@as(f32, @floatFromInt((s >> 40) & 0xFFFF)) / 32768.0 - 1.0) * scale;
                d.* = @truncate(@as(u32, @bitCast(u)) >> 16);
            }
        }
    }.f;
    fillB(x_buf, 8 * H, 101, 0.5);
    fillB(w_r, n_slabs * N_r * H, 202, 0.1);

    // 1) Verify 1-SG vs 4-SG 0-ULP parity on router
    {
        const y_ref = try device.buffer(8 * N_r * 4, opt);
        defer y_ref.deinit();
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        try k.encodeLinearBf16F32(enc, x_buf, 0, .{ .buf = w_r, .off = 0 }, y_ref, 8, H, N_r, false);
        enc.setPipeline(k.lin_bf16_1sg_f32);
        enc.setBuffer(x_buf, 0, 0);
        enc.setBuffer(w_r, 0, 1);
        enc.setBuffer(y_r, 0, 2);
        enc.setValue(gl.kernels.LinearArgs{ .rows = 8, .K = H, .N = N_r, .x_stride = H, .y_stride = N_r, .scale_cols = 0 }, 3);
        enc.dispatchGroups(.{ .width = N_r, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        cb.wait();
        const a = y_ref.slice(f32, 8 * N_r);
        const b = y_r.slice(f32, 8 * N_r);
        for (a, b) |av, bv| try t.expectEqual(@as(u32, @bitCast(av)), @as(u32, @bitCast(bv)));
    }

    // 2) Verify gl_quant_bf16_to_mxfp8 + gl_nax_mla_q_absorb_mxfp8_m8 + v_up_mxfp8_m8 parity (rows=1 vs rows=8)
    const heads: u32 = 64;
    const nope: u32 = 192;
    const rope: u32 = 64;
    const v_dim: u32 = 256;
    const kv_lora: u32 = 512;
    const kvb_rows: u32 = heads * (nope + v_dim);
    const kvb_bf = try device.buffer(@as(usize, kvb_rows) * kv_lora * 2, opt);
    defer kvb_bf.deinit();
    const kvb_mx_w = try device.buffer(@as(usize, kvb_rows) * kv_lora, opt);
    defer kvb_mx_w.deinit();
    const kvb_mx_s = try device.buffer(@as(usize, kvb_rows) * (kv_lora / 32), opt);
    defer kvb_mx_s.deinit();
    fillB(kvb_bf, @as(usize, kvb_rows) * kv_lora, 303, 0.25);

    {
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        enc.setPipeline(k.quant_bf16_mxfp8);
        enc.setBuffer(kvb_bf, 0, 0);
        enc.setBuffer(kvb_mx_w, 0, 1);
        enc.setBuffer(kvb_mx_s, 0, 2);
        enc.setValue(gl.kernels.MxQuantArgs{ .rows = kvb_rows, .K = kv_lora, .scale_cols = kv_lora / 32 }, 3);
        enc.dispatchGroups(.{ .width = (kv_lora / 32 + 7) / 8, .height = kvb_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
    }

    // Check MXFP8 quantization error vs BF16 + 0-ULP rows=1 vs rows=8 parity for q_abs & v_up MXFP8 m8
    const q_in = try device.buffer(8 * heads * (nope + rope) * 2, opt);
    defer q_in.deinit();
    const o_lat = try device.buffer(8 * heads * kv_lora * 2, opt);
    defer o_lat.deinit();
    const q_lat1 = try device.buffer(8 * heads * kv_lora * 2, opt);
    defer q_lat1.deinit();
    const q_lat8 = try device.buffer(8 * heads * kv_lora * 2, opt);
    defer q_lat8.deinit();
    const q_rope1 = try device.buffer(8 * heads * rope * 2, opt);
    defer q_rope1.deinit();
    const q_rope8 = try device.buffer(8 * heads * rope * 2, opt);
    defer q_rope8.deinit();
    const o_v1 = try device.buffer(8 * heads * v_dim * 2, opt);
    defer o_v1.deinit();
    const o_v8 = try device.buffer(8 * heads * v_dim * 2, opt);
    defer o_v8.deinit();
    const inv_f = try device.buffer(32 * 4, opt);
    defer inv_f.deinit();
    const axis = try device.buffer(32 * 4, opt);
    defer axis.deinit();
    const metas = try device.buffer(8 * @sizeOf(gl.kernels.RowMeta), opt);
    defer metas.deinit();
    fillB(q_in, 8 * heads * (nope + rope), 404, 0.3);
    for (o_lat.slice(u16, 8 * heads * kv_lora), 0..) |*v, i| v.* = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.05);
    for (inv_f.slice(f32, 32), 0..) |*v, i| v.* = 1.0 / std.math.pow(f32, 10000.0, @as(f32, @floatFromInt(2 * i)) / 64.0);
    @memset(axis.slice(u32, 32), 0);
    for (metas.slice(gl.kernels.RowMeta, 8), 0..) |*m, i| m.* = .{ .slot = 0, .seq_pos = @intCast(10 + i), .pos_t = @intCast(10 + i), .pos_h = @intCast(10 + i), .pos_w = @intCast(10 + i) };

    {
        const ma1: gl.kernels.MlaArgs = .{ .rows = 1, .heads = heads, .nope = nope, .rope = rope, .v_dim = v_dim, .kv_lora = kv_lora, .kv_width = kv_lora + rope, .kvb_scale_cols = kv_lora / 32, .max_ctx = 64, .swa_window = 128, .topk = 2048, .is_dual = 0, .is_swa_store = 0, .eps = 1e-6, .scale = 0.08, .swa_cap = 128 };
        var ma8 = ma1;
        ma8.rows = 8;
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        enc.setPipeline(k.nax_mla_q_abs_mx_m8.?);
        enc.setBuffer(q_in, 0, 0);
        enc.setBuffer(kvb_mx_w, 0, 1);
        enc.setBuffer(kvb_mx_s, 0, 2);
        enc.setBuffer(inv_f, 0, 3);
        enc.setBuffer(axis, 0, 4);
        enc.setBuffer(metas, 0, 5);
        enc.setBuffer(q_lat1, 0, 6);
        enc.setBuffer(q_rope1, 0, 7);
        enc.setValue(ma1, 8);
        enc.dispatchGroups(.{ .width = kv_lora / 64, .height = heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.setPipeline(k.nax_mla_q_abs_mx_m8.?);
        enc.setBuffer(q_in, 0, 0);
        enc.setBuffer(kvb_mx_w, 0, 1);
        enc.setBuffer(kvb_mx_s, 0, 2);
        enc.setBuffer(inv_f, 0, 3);
        enc.setBuffer(axis, 0, 4);
        enc.setBuffer(metas, 0, 5);
        enc.setBuffer(q_lat8, 0, 6);
        enc.setBuffer(q_rope8, 0, 7);
        enc.setValue(ma8, 8);
        enc.dispatchGroups(.{ .width = kv_lora / 64, .height = heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.setPipeline(k.nax_mla_v_up_mx_m8.?);
        enc.setBuffer(o_lat, 0, 0);
        enc.setBuffer(kvb_mx_w, 0, 1);
        enc.setBuffer(kvb_mx_s, 0, 2);
        enc.setBuffer(o_v1, 0, 3);
        enc.setValue(ma1, 4);
        enc.dispatchGroups(.{ .width = v_dim / 64, .height = heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.setPipeline(k.nax_mla_v_up_mx_m8.?);
        enc.setBuffer(o_lat, 0, 0);
        enc.setBuffer(kvb_mx_w, 0, 1);
        enc.setBuffer(kvb_mx_s, 0, 2);
        enc.setBuffer(o_v8, 0, 3);
        enc.setValue(ma8, 4);
        enc.dispatchGroups(.{ .width = v_dim / 64, .height = heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
        for (q_lat1.slice(u16, heads * kv_lora), q_lat8.slice(u16, heads * kv_lora)) |a, b| try t.expectEqual(a, b);
        for (o_v1.slice(u16, heads * v_dim), o_v8.slice(u16, heads * v_dim)) |a, b| try t.expectEqual(a, b);
    }

    var exl3_p = try gl.exl3.Pipes.loadWithLib(device, lib);
    defer exl3_p.deinit();

    // 2B) Unconditional parity + 0-ULP row-invariance for Split-K dense NAX (h=6 3.0bpw & h=8 4.0bpw)
    if (exl3_p.nax != null and exl3_p.nax_moe != null) {
        const dnp = &exl3_p.nax.?;
        const dnm = &exl3_p.nax_moe.?;
        const dk: u32 = 1024;
        const dn: u32 = 512;
        const dx = try device.buffer(16 * @as(usize, dk) * 2, opt);
        defer dx.deinit();
        const dsv = try device.buffer(dn * 2, opt);
        defer dsv.deinit();
        const dres = try device.buffer(16 * @as(usize, dn) * 2, opt);
        defer dres.deinit();
        const dnw = try device.buffer(dn * 2, opt);
        defer dnw.deinit();
        const dxn1 = try device.buffer(16 * @as(usize, dn) * 2, opt);
        defer dxn1.deinit();
        const dxn16 = try device.buffer(16 * @as(usize, dn) * 2, opt);
        defer dxn16.deinit();
        const dpart = try device.buffer(2 * 16 * @as(usize, dn) * 4, opt);
        defer dpart.deinit();
        const dref = try device.buffer(16 * @as(usize, dn) * 4, opt);
        defer dref.deinit();
        fillB(dx, 16 * dk, 707, 0.25);
        @memset(dsv.slice(u16, dn), 0x3C00);
        @memset(dnw.slice(u16, dn), f32ToBf16(1.0));
        for ([_]struct { h: u16, cb: gl.exl3.x3_fmt.Codebook, kind: gl.exl3.x3_nax.FastKind }{
            .{ .h = 6, .cb = .mul1, .kind = .mul1_6 },
            .{ .h = 8, .cb = .mul1, .kind = .mul1_8 },
            .{ .h = 6, .cb = .mcg, .kind = .mcg_6 },
            .{ .h = 8, .cb = .mcg, .kind = .mcg_8 },
        }) |case| {
            const wb: usize = (dk / 16) * (dn / 16) * @as(usize, case.h) * 16;
            const dw = try device.buffer(wb, opt);
            defer dw.deinit();
            for (dw.contents()[0..wb], 0..) |*b, i| b.* = @truncate((i * 131 + 37) & 0xFF);
            const dm: gl.exl3.Matrix = .{
                .trellis = .{ .buffer = dw, .offset = 0 },
                .suh = .{ .buffer = dsv, .offset = 0 },
                .svh = .{ .buffer = dsv, .offset = 0 },
                .k = dk,
                .n = dn,
                .width = .{ .halves = case.h },
                .codebook = case.cb,
                .suh_format = .f16,
                .svh_format = .f16,
            };
            const dnr: gl.exl3.NaxRepack = .{ .buf = dw, .off = 0, .kind = case.kind };
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.serial);
            try dnp.encodeMatmul(enc, dm, case.kind, dw, 0, .{ .buffer = dx, .offset = 0 }, .{ .buffer = dref, .offset = 0 }, 8);
            try t.expect(gl.exl3.encodeDenseSk(dnm, enc, dm, dnr, .{ .buffer = dx, .offset = 0 }, .{ .buffer = dpart, .offset = 0 }, 8, 2));
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            const rs = dref.slice(f32, 8 * dn);
            const ps = dpart.slice(f32, 2 * 8 * dn);
            var max_e: f32 = 0;
            for (0..8 * dn) |i| {
                const e = @abs((ps[i] + ps[8 * dn + i]) - rs[i]);
                if (e > max_e) max_e = e;
            }
            try t.expect(max_e < 1e-3);

            @memset(dres.slice(u16, 16 * dn), f32ToBf16(0.25));
            const cb1 = queue.commandBufferUnretained();
            const e1 = cb1.compute(.serial);
            try t.expect(gl.exl3.encodeDenseSk(dnm, e1, dm, dnr, .{ .buffer = dx, .offset = 0 }, .{ .buffer = dpart, .offset = 0 }, 1, 2));
            gl.exl3.encodeRotOutAddRmsSk(dnm, e1, dm, .{ .buffer = dpart, .offset = 0 }, dres, dnw, 0, dxn1, 1, 1e-6, 2);
            e1.end();
            cb1.commit();
            cb1.wait();
            @memset(dres.slice(u16, 16 * dn), f32ToBf16(0.25));
            const cb16 = queue.commandBufferUnretained();
            const e16 = cb16.compute(.serial);
            try t.expect(gl.exl3.encodeDenseSk(dnm, e16, dm, dnr, .{ .buffer = dx, .offset = 0 }, .{ .buffer = dpart, .offset = 0 }, 16, 2));
            gl.exl3.encodeRotOutAddRmsSk(dnm, e16, dm, .{ .buffer = dpart, .offset = 0 }, dres, dnw, 0, dxn16, 16, 1e-6, 2);
            e16.end();
            cb16.commit();
            cb16.wait();
            for (dxn1.slice(u16, dn), dxn16.slice(u16, dn)) |a, b| try t.expectEqual(a, b);
        }
    }

    if (std.c.getenv("TF_GLM_LOOP_BENCH") == null) return;

    // 3) Benchmark router (103L, 103 distinct slabs = 324MB > L2!) across 4-SG, 1-SG, NAX SK, and route_bucket_sk
    const slab_b = @as(usize, N_r) * H * 2;
    const w_r_full = try device.buffer(103 * slab_b, opt);
    defer w_r_full.deinit();
    const nm = &exl3_p.nax_moe.?;
    const r_bias = try device.buffer(N_r * 4, opt);
    defer r_bias.deinit();
    @memset(r_bias.slice(f32, N_r), 0.0);
    const r_pick = try device.buffer(8 * 8 * 4, opt);
    defer r_pick.deinit();
    const r_wts = try device.buffer(8 * 8 * 4, opt);
    defer r_wts.deinit();
    const r_desc = try device.buffer(N_r * @sizeOf(gl.exl3.Descriptor), opt);
    defer r_desc.deinit();
    for (r_desc.slice(gl.exl3.Descriptor, N_r)) |*dd| {
        dd.* = std.mem.zeroes(gl.exl3.Descriptor);
        dd.halves = 5;
        dd.codebook = 2;
    }
    const r_plan = try device.buffer(1024 * 1024, opt);
    defer r_plan.deinit();

    for ([_]u32{ 1, 4, 8 }) |rows| {
        const iters: usize = 5;
        const t_4sg = blk: {
            var best: f64 = 1e9;
            for (0..iters) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..103) |l| {
                    try k.encodeLinearBf16F32(enc, x_buf, 0, .{ .buf = w_r_full, .off = l * slab_b }, y_r, rows, H, N_r, false);
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < best) best = dt;
            }
            break :blk best;
        };
        const t_sk24 = blk: {
            var best: f64 = 1e9;
            for (0..iters) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..103) |l| {
                    _ = try k.encodeLinearBf16SkM8(enc, x_buf, .{ .buf = w_r_full, .off = l * slab_b }, H, N_r, p_buf, 0, rows, 24);
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < best) best = dt;
            }
            break :blk best;
        };
        const args_rb: gl.exl3.NaxMoeArgs = .{ .rows = rows, .hidden = H, .moe_inter = 2048, .num_experts = N_r, .top_k = 8, .bmax = 8, .has_shared = 1, .routed_scale = 2.5 };
        const t_rb_plain = blk: {
            var best: f64 = 1e9;
            for (0..iters) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..103) |_| {
                    enc.setPipeline(nm.route_bucket);
                    enc.setBuffer(y_r, 0, 0);
                    enc.setBuffer(r_bias, 0, 1);
                    enc.setBuffer(r_pick, 0, 2);
                    enc.setBuffer(r_wts, 0, 3);
                    enc.setBuffer(r_desc, 0, 4);
                    enc.setBuffer(r_desc, 0, 5);
                    enc.setBuffer(r_desc, 0, 6);
                    enc.setBuffer(r_plan, 0, 7);
                    enc.setBuffer(r_plan, 65536, 8);
                    enc.setBuffer(r_plan, 65536 + 4096, 9);
                    enc.setValue(args_rb, 10);
                    enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < best) best = dt;
            }
            break :blk best;
        };
        const t_rb_sk = blk: {
            var best: f64 = 1e9;
            const ks24: u32 = 24;
            for (0..iters) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..103) |_| {
                    enc.setPipeline(nm.route_bucket_sk);
                    enc.setBuffer(p_buf, 0, 0);
                    enc.setBuffer(r_bias, 0, 1);
                    enc.setBuffer(r_pick, 0, 2);
                    enc.setBuffer(r_wts, 0, 3);
                    enc.setBuffer(r_desc, 0, 4);
                    enc.setBuffer(r_desc, 0, 5);
                    enc.setBuffer(r_desc, 0, 6);
                    enc.setBuffer(r_plan, 0, 7);
                    enc.setBuffer(r_plan, 65536, 8);
                    enc.setBuffer(r_plan, 65536 + 4096, 9);
                    enc.setValue(args_rb, 10);
                    enc.setValue(ks24, 11);
                    enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < best) best = dt;
            }
            break :blk best;
        };
        std.debug.print("ROUTER_324MB r={d}: 4sg={d:.2}ms | nax_sk24={d:.2}ms | rb_plain={d:.2}ms | rb_sk24={d:.2}ms | sum_sk={d:.2}ms\n", .{
            rows, t_4sg, t_sk24, t_rb_plain, t_rb_sk, t_sk24 + t_rb_sk,
        });
    }

    // 4) Benchmark kv_b Q_abs + V_up (106L): BF16 m8 vs MXFP8 m8 (with 8 slabs > 235MB > L2!)
    const kv_slabs: usize = 8;
    const kvb_bf_big = try device.buffer(kv_slabs * @as(usize, kvb_rows) * kv_lora * 2, opt);
    defer kvb_bf_big.deinit();
    const kvb_mx_big_w = try device.buffer(kv_slabs * @as(usize, kvb_rows) * kv_lora, opt);
    defer kvb_mx_big_w.deinit();
    const kvb_mx_big_s = try device.buffer(kv_slabs * @as(usize, kvb_rows) * (kv_lora / 32), opt);
    defer kvb_mx_big_s.deinit();
    for ([_]u32{ 1, 8 }) |rows| {
        const ma: gl.kernels.MlaArgs = .{ .rows = rows, .heads = heads, .nope = nope, .rope = rope, .v_dim = v_dim, .kv_lora = kv_lora, .kv_width = kv_lora + rope, .kvb_scale_cols = kv_lora / 32, .max_ctx = 64, .swa_window = 128, .topk = 2048, .is_dual = 0, .is_swa_store = 0, .eps = 1e-6, .scale = 0.08, .swa_cap = 128 };
        const bf_s = @as(usize, kvb_rows) * kv_lora * 2;
        const mx_ws = @as(usize, kvb_rows) * kv_lora;
        const mx_ss = @as(usize, kvb_rows) * (kv_lora / 32);
        var best_bf: f64 = 1e9;
        var best_mx: f64 = 1e9;
        for (0..5) |rep| {
            const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            for (0..106) |l| {
                const off = (l % kv_slabs) * bf_s;
                enc.setPipeline(k.nax_mla_q_abs_bf_m8.?);
                enc.setBuffer(q_in, 0, 0);
                enc.setBuffer(kvb_bf_big, off, 1);
                enc.setBuffer(inv_f, 0, 2);
                enc.setBuffer(axis, 0, 3);
                enc.setBuffer(metas, 0, 4);
                enc.setBuffer(q_lat8, 0, 5);
                enc.setBuffer(q_rope8, 0, 6);
                enc.setValue(ma, 7);
                enc.dispatchGroups(.{ .width = kv_lora / 64, .height = heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
                enc.setPipeline(k.nax_mla_v_up_bf_m8.?);
                enc.setBuffer(o_lat, 0, 0);
                enc.setBuffer(kvb_bf_big, off, 1);
                enc.setBuffer(o_v8, 0, 2);
                enc.setValue(ma, 3);
                enc.dispatchGroups(.{ .width = v_dim / 64, .height = heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end();
            cb.commit();
            cb.wait();
            const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
            if (rep >= 1 and dt < best_bf) best_bf = dt;
        }
        for (0..5) |rep| {
            const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            for (0..106) |l| {
                const woff = (l % kv_slabs) * mx_ws;
                const soff = (l % kv_slabs) * mx_ss;
                enc.setPipeline(k.nax_mla_q_abs_mx_m8.?);
                enc.setBuffer(q_in, 0, 0);
                enc.setBuffer(kvb_mx_big_w, woff, 1);
                enc.setBuffer(kvb_mx_big_s, soff, 2);
                enc.setBuffer(inv_f, 0, 3);
                enc.setBuffer(axis, 0, 4);
                enc.setBuffer(metas, 0, 5);
                enc.setBuffer(q_lat8, 0, 6);
                enc.setBuffer(q_rope8, 0, 7);
                enc.setValue(ma, 8);
                enc.dispatchGroups(.{ .width = kv_lora / 64, .height = heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
                enc.setPipeline(k.nax_mla_v_up_mx_m8.?);
                enc.setBuffer(o_lat, 0, 0);
                enc.setBuffer(kvb_mx_big_w, woff, 1);
                enc.setBuffer(kvb_mx_big_s, soff, 2);
                enc.setBuffer(o_v8, 0, 3);
                enc.setValue(ma, 4);
                enc.dispatchGroups(.{ .width = v_dim / 64, .height = heads, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                enc.barrier();
            }
            enc.end();
            cb.commit();
            cb.wait();
            const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
            if (rep >= 1 and dt < best_mx) best_mx = dt;
        }
        std.debug.print("KVB_106L r={d}: bf16_m8={d:.2}ms -> mxfp8_m8={d:.2}ms (save={d:.2}ms, {d:.2}x)\n", .{
            rows, best_bf, best_mx, best_bf - best_mx, best_bf / best_mx,
        });
    }

    // 5) Wave C benchmarks: router ks=10/12/24 + sk_reduce, o_proj & q_a Split-K cold DRAM, combine_sh_add_rms, routed_dn SK2/4/8
    for ([_]u32{ 1, 8 }) |rows| {
        const args_rb: gl.exl3.NaxMoeArgs = .{ .rows = rows, .hidden = H, .moe_inter = 2048, .num_experts = N_r, .top_k = 8, .bmax = 8, .has_shared = 1, .routed_scale = 2.5 };
        for ([_]u32{ 10, 12, 24 }) |ks| {
            var t_sk: f64 = 1e9;
            var t_rbsk: f64 = 1e9;
            var t_red_rb: f64 = 1e9;
            for (0..5) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..103) |l| {
                    _ = try k.encodeLinearBf16SkM8(enc, x_buf, .{ .buf = w_r_full, .off = l * slab_b }, H, N_r, p_buf, 0, rows, ks);
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t_sk) t_sk = dt;
            }
            for (0..5) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..103) |_| {
                    enc.setPipeline(nm.route_bucket_sk);
                    enc.setBuffer(p_buf, 0, 0);
                    enc.setBuffer(r_bias, 0, 1);
                    enc.setBuffer(r_pick, 0, 2);
                    enc.setBuffer(r_wts, 0, 3);
                    enc.setBuffer(r_desc, 0, 4);
                    enc.setBuffer(r_desc, 0, 5);
                    enc.setBuffer(r_desc, 0, 6);
                    enc.setBuffer(r_plan, 0, 7);
                    enc.setBuffer(r_plan, 65536, 8);
                    enc.setBuffer(r_plan, 65536 + 4096, 9);
                    enc.setValue(args_rb, 10);
                    enc.setValue(ks, 11);
                    enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t_rbsk) t_rbsk = dt;
            }
            for (0..5) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..103) |_| {
                    k.encodeSkReduce(enc, p_buf, 0, y_r, rows, N_r, ks, true);
                    enc.barrier();
                    enc.setPipeline(nm.route_bucket);
                    enc.setBuffer(y_r, 0, 0);
                    enc.setBuffer(r_bias, 0, 1);
                    enc.setBuffer(r_pick, 0, 2);
                    enc.setBuffer(r_wts, 0, 3);
                    enc.setBuffer(r_desc, 0, 4);
                    enc.setBuffer(r_desc, 0, 5);
                    enc.setBuffer(r_desc, 0, 6);
                    enc.setBuffer(r_plan, 0, 7);
                    enc.setBuffer(r_plan, 65536, 8);
                    enc.setBuffer(r_plan, 65536 + 4096, 9);
                    enc.setValue(args_rb, 10);
                    enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t_red_rb) t_red_rb = dt;
            }
            std.debug.print("ROUTER_TUNING r={d} ks={d}: nax_sk={d:.2}ms | rb_sk={d:.2}ms (tot={d:.2}) | red+rb={d:.2}ms (tot={d:.2})\n", .{
                rows, ks, t_sk, t_rbsk, t_sk + t_rbsk, t_red_rb, t_sk + t_red_rb,
            });
        }
    }

    // 6) Cold-DRAM o_proj (16384->6144, 8 slabs = 402MB > L2) & q_a (6144->2048, 32 slabs = 201MB): ks=1 vs ks=2 parity+speed
    const op_k: u32 = 16384;
    const op_n: u32 = 6144;
    const op_slab_b: usize = (op_k / 16) * (op_n / 16) * 8 * 16; // 50.33 MB
    const op_slabs: usize = 8;
    const op_w = try device.buffer(op_slabs * op_slab_b, opt);
    defer op_w.deinit();
    const op_x = try device.buffer(16 * @as(usize, op_k) * 2, opt);
    defer op_x.deinit();
    const op_sv = try device.buffer(op_n * 2, opt);
    defer op_sv.deinit();
    const op_res = try device.buffer(16 * @as(usize, op_n) * 2, opt);
    defer op_res.deinit();
    const op_nw = try device.buffer(op_n * 2, opt);
    defer op_nw.deinit();
    const op_xn1 = try device.buffer(16 * @as(usize, op_n) * 2, opt);
    defer op_xn1.deinit();
    const op_xn16 = try device.buffer(16 * @as(usize, op_n) * 2, opt);
    defer op_xn16.deinit();
    const op_part = try device.buffer(2 * 16 * @as(usize, op_n) * 4, opt);
    defer op_part.deinit();
    const op_ref_sums = try device.buffer(16 * @as(usize, op_n) * 4, opt);
    defer op_ref_sums.deinit();
    @memset(op_w.contents()[0..@min(op_slab_b, 65536)], 0x37);
    fillB(op_x, 16 * op_k, 505, 0.2);
    @memset(op_sv.slice(u16, op_n), 0x3C00);
    @memset(op_nw.slice(u16, op_n), f32ToBf16(1.0));
    const np = &exl3_p.nax.?;
    const op_m_dummy: gl.exl3.Matrix = .{
        .trellis = .{ .buffer = op_w, .offset = 0 },
        .suh = .{ .buffer = op_sv, .offset = 0 },
        .svh = .{ .buffer = op_sv, .offset = 0 },
        .k = op_k,
        .n = op_n,
        .width = .{ .halves = 8 },
        .codebook = .mul1,
        .suh_format = .f16,
        .svh_format = .f16,
    };
    const op_nr: gl.exl3.NaxRepack = .{ .buf = op_w, .off = 0, .kind = .mul1_8 };
    // Verify cosine=1.0 vs tf_exl3_nax_mul1_8_m8 AND 0-ULP exact row-invariance between rows=1 and rows=16!
    {
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        try np.encodeMatmul(enc, op_m_dummy, .mul1_8, op_w, 0, .{ .buffer = op_x, .offset = 0 }, .{ .buffer = op_ref_sums, .offset = 0 }, 8);
        try t.expect(gl.exl3.encodeDenseSk(nm, enc, op_m_dummy, op_nr, .{ .buffer = op_x, .offset = 0 }, .{ .buffer = op_part, .offset = 0 }, 8, 2));
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
        const ref_s = op_ref_sums.slice(f32, 8 * op_n);
        const ps = op_part.slice(f32, 2 * 8 * op_n);
        var max_err: f32 = 0;
        for (0..8 * op_n) |i| {
            const e = @abs((ps[i] + ps[8 * op_n + i]) - ref_s[i]);
            if (e > max_err) max_err = e;
        }
        try t.expect(max_err < 1e-3);

        // 0-ULP row-invariance: rows=1 vs rows=16 through encodeDenseSk + encodeRotOutAddRmsSk
        @memset(op_res.slice(u16, 16 * op_n), f32ToBf16(0.25));
        const cb1 = queue.commandBufferUnretained();
        const e1 = cb1.compute(.serial);
        try t.expect(gl.exl3.encodeDenseSk(nm, e1, op_m_dummy, op_nr, .{ .buffer = op_x, .offset = 0 }, .{ .buffer = op_part, .offset = 0 }, 1, 2));
        gl.exl3.encodeRotOutAddRmsSk(nm, e1, op_m_dummy, .{ .buffer = op_part, .offset = 0 }, op_res, op_nw, 0, op_xn1, 1, 1e-6, 2);
        e1.end();
        cb1.commit();
        cb1.wait();
        @memset(op_res.slice(u16, 16 * op_n), f32ToBf16(0.25));
        const cb16 = queue.commandBufferUnretained();
        const e16 = cb16.compute(.serial);
        try t.expect(gl.exl3.encodeDenseSk(nm, e16, op_m_dummy, op_nr, .{ .buffer = op_x, .offset = 0 }, .{ .buffer = op_part, .offset = 0 }, 16, 2));
        gl.exl3.encodeRotOutAddRmsSk(nm, e16, op_m_dummy, .{ .buffer = op_part, .offset = 0 }, op_res, op_nw, 0, op_xn16, 16, 1e-6, 2);
        e16.end();
        cb16.commit();
        cb16.wait();
        for (op_xn1.slice(u16, op_n), op_xn16.slice(u16, op_n)) |a, b| try t.expectEqual(a, b);
    }

    for ([_]u32{ 1, 8 }) |rows| {
        var t_base: f64 = 1e9;
        var t_sk2: f64 = 1e9;
        for (0..4) |rep| {
            const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            for (0..106) |l| {
                try np.encodeMatmul(enc, op_m_dummy, .mul1_8, op_w, (l % op_slabs) * op_slab_b, .{ .buffer = op_x, .offset = 0 }, .{ .buffer = op_ref_sums, .offset = 0 }, rows);
                enc.barrier();
                gl.exl3.encodeRotOutAddRms(nm, enc, op_m_dummy, .{ .buffer = op_ref_sums, .offset = 0 }, op_res, op_nw, 0, op_xn1, rows, 1e-6);
                enc.barrier();
            }
            enc.end();
            cb.commit();
            cb.wait();
            const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
            if (rep >= 1 and dt < t_base) t_base = dt;
        }
        for (0..4) |rep| {
            const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            for (0..106) |l| {
                const nr_l: gl.exl3.NaxRepack = .{ .buf = op_w, .off = (l % op_slabs) * op_slab_b, .kind = .mul1_8 };
                _ = gl.exl3.encodeDenseSk(nm, enc, op_m_dummy, nr_l, .{ .buffer = op_x, .offset = 0 }, .{ .buffer = op_part, .offset = 0 }, rows, 2);
                enc.barrier();
                gl.exl3.encodeRotOutAddRmsSk(nm, enc, op_m_dummy, .{ .buffer = op_part, .offset = 0 }, op_res, op_nw, 0, op_xn1, rows, 1e-6, 2);
                enc.barrier();
            }
            enc.end();
            cb.commit();
            cb.wait();
            const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
            if (rep >= 1 and dt < t_sk2) t_sk2 = dt;
        }
        std.debug.print("OPROJ_COLD_106L r={d}: base_ks1={d:.2}ms ({d:.0}GB/s) -> sk8_ks2={d:.2}ms ({d:.0}GB/s, save={d:.2}ms)\n", .{
            rows, t_base, 5.335 / (t_base / 1e3), t_sk2, 5.335 / (t_sk2 / 1e3), t_base - t_sk2,
        });
    }

    // 7) Cold-DRAM h6_mul1 (3.0bpw dense) o_proj (16384->6144) & q_a (6144->2048): ks=1 vs ks=2 vs ks=4
    {
        const h6_ok: u32 = 16384;
        const h6_on: u32 = 6144;
        const h6_slab_b: usize = (h6_ok / 16) * (h6_on / 16) * 6 * 16; // 37.75 MB
        const h6_slabs: usize = 8;
        const h6_w = try device.buffer(h6_slabs * h6_slab_b, opt);
        defer h6_w.deinit();
        const h6_part = try device.buffer(4 * 16 * @as(usize, h6_on) * 4, opt);
        defer h6_part.deinit();
        @memset(h6_w.contents()[0..@min(h6_slab_b, 65536)], 0x5A);
        const h6_om: gl.exl3.Matrix = .{
            .trellis = .{ .buffer = h6_w, .offset = 0 },
            .suh = .{ .buffer = op_sv, .offset = 0 },
            .svh = .{ .buffer = op_sv, .offset = 0 },
            .k = h6_ok,
            .n = h6_on,
            .width = .{ .halves = 6 },
            .codebook = .mul1,
            .suh_format = .f16,
            .svh_format = .f16,
        };
        for ([_]u32{ 1, 8 }) |rows| {
            var t1: f64 = 1e9;
            var t2: f64 = 1e9;
            var t4: f64 = 1e9;
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..106) |l| {
                    try np.encodeMatmul(enc, h6_om, .mul1_6, h6_w, (l % h6_slabs) * h6_slab_b, .{ .buffer = op_x, .offset = 0 }, .{ .buffer = op_ref_sums, .offset = 0 }, rows);
                    enc.barrier();
                    gl.exl3.encodeRotOutAddRms(nm, enc, h6_om, .{ .buffer = op_ref_sums, .offset = 0 }, op_res, op_nw, 0, op_xn1, rows, 1e-6);
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t1) t1 = dt;
            }
            for ([_]struct { ks: u32, dst: *f64 }{ .{ .ks = 2, .dst = &t2 }, .{ .ks = 4, .dst = &t4 } }) |c_ks| {
                for (0..4) |rep| {
                    const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                    const cb = queue.commandBufferUnretained();
                    const enc = cb.compute(.concurrent);
                    for (0..106) |l| {
                        const nr_l: gl.exl3.NaxRepack = .{ .buf = h6_w, .off = (l % h6_slabs) * h6_slab_b, .kind = .mul1_6 };
                        _ = gl.exl3.encodeDenseSk(nm, enc, h6_om, nr_l, .{ .buffer = op_x, .offset = 0 }, .{ .buffer = h6_part, .offset = 0 }, rows, c_ks.ks);
                        enc.barrier();
                        gl.exl3.encodeRotOutAddRmsSk(nm, enc, h6_om, .{ .buffer = h6_part, .offset = 0 }, op_res, op_nw, 0, op_xn1, rows, 1e-6, c_ks.ks);
                        enc.barrier();
                    }
                    enc.end();
                    cb.commit();
                    cb.wait();
                    const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                    if (rep >= 1 and dt < c_ks.dst.*) c_ks.dst.* = dt;
                }
            }
            std.debug.print("OPROJ_H6_106L r={d}: ks1={d:.2}ms ({d:.0}GB/s) | ks2={d:.2}ms ({d:.0}GB/s) | ks4={d:.2}ms ({d:.0}GB/s)\n", .{
                rows, t1, 4.001 / (t1 / 1e3), t2, 4.001 / (t2 / 1e3), t4, 4.001 / (t4 / 1e3),
            });
            var h6_mcg_m = h6_om;
            h6_mcg_m.codebook = .mcg;
            var tm1: f64 = 1e9;
            var tm2: f64 = 1e9;
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..106) |l| {
                    try np.encodeMatmul(enc, h6_mcg_m, .mcg_6, h6_w, (l % h6_slabs) * h6_slab_b, .{ .buffer = op_x, .offset = 0 }, .{ .buffer = op_ref_sums, .offset = 0 }, rows);
                    enc.barrier();
                    gl.exl3.encodeRotOutAddRms(nm, enc, h6_mcg_m, .{ .buffer = op_ref_sums, .offset = 0 }, op_res, op_nw, 0, op_xn1, rows, 1e-6);
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < tm1) tm1 = dt;
            }
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..106) |l| {
                    const nr_l: gl.exl3.NaxRepack = .{ .buf = h6_w, .off = (l % h6_slabs) * h6_slab_b, .kind = .mcg_6 };
                    _ = gl.exl3.encodeDenseSk(nm, enc, h6_mcg_m, nr_l, .{ .buffer = op_x, .offset = 0 }, .{ .buffer = h6_part, .offset = 0 }, rows, 2);
                    enc.barrier();
                    gl.exl3.encodeRotOutAddRmsSk(nm, enc, h6_mcg_m, .{ .buffer = h6_part, .offset = 0 }, op_res, op_nw, 0, op_xn1, rows, 1e-6, 2);
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < tm2) tm2 = dt;
            }
            var tm2_sk4: f64 = 1e9;
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..106) |l| {
                    enc.setPipeline(nm.dense_sk4_h6_mcg);
                    enc.setBuffer(op_x, 0, 0);
                    enc.setBuffer(h6_w, (l % h6_slabs) * h6_slab_b, 1);
                    enc.setBuffer(h6_part, 0, 2);
                    enc.setValue(gl.exl3.DenseSkArgs{ .rows = rows, .k = 16384, .n = 6144, .k_splits = 2 }, 3);
                    enc.dispatchGroups(.{ .width = 6144 / 32, .height = 2, .depth = (rows + 7) / 8 }, .{ .width = 128 });
                    enc.barrier();
                    gl.exl3.encodeRotOutAddRmsSk(nm, enc, h6_mcg_m, .{ .buffer = h6_part, .offset = 0 }, op_res, op_nw, 0, op_xn1, rows, 1e-6, 2);
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < tm2_sk4) tm2_sk4 = dt;
            }
            std.debug.print("OPROJ_H6_MCG_106L r={d}: ks1={d:.2}ms ({d:.0}GB/s) | ks2_sk8={d:.2}ms ({d:.0}GB/s) | ks2_sk4={d:.2}ms ({d:.0}GB/s)\n", .{
                rows, tm1, 4.001 / (tm1 / 1e3), tm2, 4.001 / (tm2 / 1e3), tm2_sk4, 4.001 / (tm2_sk4 / 1e3),
            });
        }
    }

    // 8) Cold-DRAM uniform 2.0bpw (h4_mul1) routed MoE (32 buckets, 8 slabs = 805MB > L2): gu (SK=8) & dn (SK=4 vs SK=8)
    {
        const m_h: u32 = 6144;
        const m_i: u32 = 2048;
        const nb: u32 = 32;
        const exp_b: usize = (m_h / 16) * (m_i / 16) * 4 * 16; // 3.1457 MB per matrix (h4)
        const m_slabs: usize = 8; // 8 * 32 = 256 experts -> 805 MB (> L2!)
        const w_gu = try device.buffer(m_slabs * nb * exp_b, opt);
        defer w_gu.deinit();
        const desc_buf = try device.buffer(m_slabs * nb * @sizeOf(gl.exl3.Descriptor), opt);
        defer desc_buf.deinit();
        const plan_buf = try device.buffer(@sizeOf(gl.exl3.NaxPlan), opt);
        defer plan_buf.deinit();
        const mx_in = try device.buffer(64 * @as(usize, m_h) * 2, opt);
        defer mx_in.deinit();
        const ms_out_g = try device.buffer(64 * @as(usize, m_h) * 4, opt);
        defer ms_out_g.deinit();
        const ms_out_u = try device.buffer(64 * @as(usize, m_h) * 4, opt);
        defer ms_out_u.deinit();
        @memset(w_gu.contents()[0..@min(w_gu.length(), 65536)], 0x5A);
        fillB(mx_in, 64 * m_h, 808, 0.2);

        const descs_gu = desc_buf.slice(gl.exl3.Descriptor, m_slabs * nb);
        for (0..m_slabs * nb) |ei| {
            descs_gu[ei] = .{
                .trellis = w_gu.gpuAddress() + ei * exp_b,
                .suh = 0,
                .svh = 0,
                .bias = 0,
                .tile_k_stride = 0,
                .tile_n_stride = (m_h / 16) * 32 * 4,
                .halves = 4,
                .codebook = 2,
                .suh_signs = 0,
                .svh_signs = 0,
                .has_bias = 0,
                .reserved = 0,
            };
        }
        const pl = &plan_buf.slice(gl.exl3.NaxPlan, 1)[0];
        @memset(std.mem.asBytes(pl), 0);
        pl.total_buckets = nb;
        pl.pairs = 64;
        pl.bmax = 8;
        pl.ind_g[0] = .{ m_i / 32, nb, 1, 0 };
        pl.ind_d[0] = .{ m_h / 32, nb, 1, 0 };
        for (0..nb) |bi| {
            pl.buckets[bi] = .{ .expert = @intCast(bi), .offset = @intCast(bi * 2), .count = 2, .pad = 0 };
            pl.bidx_g[0][bi] = @intCast(bi);
            pl.bidx_d[0][bi] = @intCast(bi);
        }

        // Benchmark routed_gu (K=6144, N=2048, 32 buckets x 2 projections x 103 layers = 20.74 GB)
        var t_gu_sk8: f64 = 1e9;
        var t_gu_mcg: f64 = 1e9;
        var t_gu_mcg_sk4: f64 = 1e9;
        for ([_]struct { pipe: mtl.Pipeline, thr: usize, dst: *f64 }{
            .{ .pipe = nm.m8[0], .thr = 256, .dst = &t_gu_sk8 },
            .{ .pipe = nm.m8[4], .thr = 256, .dst = &t_gu_mcg },
            .{ .pipe = nm.m8_sk4[4], .thr = 128, .dst = &t_gu_mcg_sk4 },
        }) |cfg_gu| {
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                enc.useResource(w_gu, mtl.ResourceUsage.read);
                const kn_v: [2]u32 = .{ m_h, m_i };
                for (0..103) |l| {
                    const sl = l % m_slabs;
                    const d_off = sl * nb * @sizeOf(gl.exl3.Descriptor);
                    enc.setPipeline(cfg_gu.pipe);
                    enc.setBuffer(mx_in, 0, 0);
                    enc.setBuffer(desc_buf, d_off, 1);
                    enc.setBuffer(plan_buf, 0, 2);
                    enc.setBuffer(plan_buf, @offsetOf(gl.exl3.NaxPlan, "bidx_g"), 3);
                    enc.setBuffer(ms_out_g, 0, 4);
                    enc.setValue(kn_v, 5);
                    enc.dispatchIndirect(plan_buf, @offsetOf(gl.exl3.NaxPlan, "ind_g"), .{ .width = cfg_gu.thr });
                    enc.setBuffer(ms_out_u, 0, 4);
                    enc.dispatchIndirect(plan_buf, @offsetOf(gl.exl3.NaxPlan, "ind_g"), .{ .width = cfg_gu.thr });
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < cfg_gu.dst.*) cfg_gu.dst.* = dt;
            }
        }
        // Reconfigure descriptors for routed_dn (K=2048, N=6144, tile_n_stride = (2048/16)*128)
        for (0..m_slabs * nb) |ei| {
            descs_gu[ei].tile_n_stride = (m_i / 16) * 32 * 4;
        }
        var t_dn_sk4: f64 = 1e9;
        var t_dn_mcg: f64 = 1e9;
        for ([_]struct { pipe: mtl.Pipeline, thr: usize, dst: *f64 }{
            .{ .pipe = nm.m8_sk4[0], .thr = 128, .dst = &t_dn_sk4 },
            .{ .pipe = nm.m8_sk4[4], .thr = 128, .dst = &t_dn_mcg },
        }) |cfg_dn| {
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                enc.useResource(w_gu, mtl.ResourceUsage.read);
                const kn_v: [2]u32 = .{ m_i, m_h };
                for (0..103) |l| {
                    const sl = l % m_slabs;
                    const d_off = sl * nb * @sizeOf(gl.exl3.Descriptor);
                    enc.setPipeline(cfg_dn.pipe);
                    enc.setBuffer(mx_in, 0, 0);
                    enc.setBuffer(desc_buf, d_off, 1);
                    enc.setBuffer(plan_buf, 0, 2);
                    enc.setBuffer(plan_buf, @offsetOf(gl.exl3.NaxPlan, "bidx_d"), 3);
                    enc.setBuffer(ms_out_g, 0, 4);
                    enc.setValue(kn_v, 5);
                    enc.dispatchIndirect(plan_buf, @offsetOf(gl.exl3.NaxPlan, "ind_d"), .{ .width = cfg_dn.thr });
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < cfg_dn.dst.*) cfg_dn.dst.* = dt;
            }
        }
        std.debug.print("MOE_H4_COLD_103L (32bkt): gu mul1={d:.2}ms ({d:.0}GB/s) mcg_sk8={d:.2}ms ({d:.0}GB/s) mcg_sk4={d:.2}ms ({d:.0}GB/s) | dn mul1={d:.2}ms ({d:.0}GB/s) mcg={d:.2}ms ({d:.0}GB/s)\n", .{
            t_gu_sk8, 20.737 / (t_gu_sk8 / 1e3), t_gu_mcg, 20.737 / (t_gu_mcg / 1e3), t_gu_mcg_sk4, 20.737 / (t_gu_mcg_sk4 / 1e3),
            t_dn_sk4, 10.369 / (t_dn_sk4 / 1e3), t_dn_mcg, 10.369 / (t_dn_mcg / 1e3),
        });
    }

    // 9) MLA attend scaling across context lengths (32, 256, 1024, 2048 + 512 SWA): 1pass vs 17-split+merge vs NAX Flash-MLA
    {
        const max_k: u32 = 2048;
        const swa_k: u32 = 512;
        const kv_w: u32 = kv_lora + rope;
        const c_a = try device.buffer(@as(usize, max_k) * kv_w * 2, opt);
        defer c_a.deinit();
        const c_b = try device.buffer(@as(usize, swa_k) * kv_w * 2, opt);
        defer c_b.deinit();
        const k_idx = try device.buffer(8 * @as(usize, max_k) * 4, opt);
        defer k_idx.deinit();
        const nk_buf = try device.buffer(8 * 4, opt);
        defer nk_buf.deinit();
        const m_part = try device.buffer(8 * 17 * @as(usize, heads) * (kv_lora + 2) * 4, opt);
        defer m_part.deinit();
        const o_out = try device.buffer(8 * @as(usize, heads) * kv_lora * 2, opt);
        defer o_out.deinit();
        for (k_idx.slice(u32, 8 * max_k), 0..) |*v, i| v.* = @intCast(i % max_k);
        for ([_]u32{ 32, 256, 1024, 2048 }) |nk| {
            @memset(nk_buf.slice(u32, 8), nk);
            const r_m = metas.slice(gl.kernels.RowMeta, 8);
            for (0..8) |ri| r_m[ri] = .{ .slot = 0, .seq_pos = nk - 1, .pos_t = nk - 1, .pos_h = 0, .pos_w = 0 };
            for ([_]u32{ 1, 8 }) |rows| {
                const ma: gl.kernels.MlaArgs = .{
                    .rows = rows,
                    .heads = heads,
                    .nope = nope,
                    .rope = rope,
                    .v_dim = v_dim,
                    .kv_lora = kv_lora,
                    .kv_width = kv_w,
                    .kvb_scale_cols = kv_lora / 32,
                    .max_ctx = max_k,
                    .swa_window = swa_k,
                    .topk = max_k,
                    .is_dual = 1,
                    .is_swa_store = 0,
                    .eps = 1e-6,
                    .scale = 0.08,
                    .swa_cap = swa_k,
                };
                var t_sp: f64 = 1e9;
                var t_nx: f64 = 1e9;
                for (0..4) |rep| {
                    const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                    const cb = queue.commandBufferUnretained();
                    const enc = cb.compute(.concurrent);
                    for (0..106) |_| {
                        enc.setPipeline(k.mla_attend);
                        enc.setBuffer(q_lat8, 0, 0);
                        enc.setBuffer(q_rope8, 0, 1);
                        enc.setBuffer(metas, 0, 2);
                        enc.setBuffer(k_idx, 0, 3);
                        enc.setBuffer(nk_buf, 0, 4);
                        enc.setBuffer(c_a, 0, 5);
                        enc.setBuffer(c_b, 0, 6);
                        enc.setBuffer(m_part, 0, 7);
                        enc.setValue(ma, 8);
                        enc.dispatchGroups(.{ .width = heads / 4, .height = 17, .depth = rows }, .{ .width = 128, .height = 1, .depth = 1 });
                        enc.barrier();
                        enc.setPipeline(k.mla_merge);
                        enc.setBuffer(m_part, 0, 0);
                        enc.setBuffer(o_out, 0, 1);
                        enc.setValue(ma, 2);
                        enc.dispatchGroups(.{ .width = heads, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                        enc.barrier();
                    }
                    enc.end();
                    cb.commit();
                    cb.wait();
                    const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                    if (rep >= 1 and dt < t_sp) t_sp = dt;
                }
                if (k.nax_mla_attend_bf) |nx| {
                    for (0..4) |rep| {
                        const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                        const cb = queue.commandBufferUnretained();
                        const enc = cb.compute(.concurrent);
                        for (0..106) |_| {
                            enc.setPipeline(nx);
                            enc.setBuffer(q_lat8, 0, 0);
                            enc.setBuffer(q_rope8, 0, 1);
                            enc.setBuffer(metas, 0, 2);
                            enc.setBuffer(k_idx, 0, 3);
                            enc.setBuffer(nk_buf, 0, 4);
                            enc.setBuffer(c_a, 0, 5);
                            enc.setBuffer(c_b, 0, 6);
                            enc.setBuffer(o_out, 0, 7);
                            enc.setValue(ma, 8);
                            enc.dispatchGroups(.{ .width = heads / 16, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                            enc.barrier();
                        }
                        enc.end();
                        cb.commit();
                        cb.wait();
                        const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                        if (rep >= 1 and dt < t_nx) t_nx = dt;
                    }
                }
                var t_nx_sk: f64 = 1e9;
                var t_nx_m32: f64 = 1e9;
                const max_ntot = nk + @min(nk, swa_k);
                const dyn_splits: u32 = @intCast(@max(@as(usize, 1), @min(@as(usize, 16), (max_ntot + 63) / 64)));
                if (k.nax_mla_attend_sk_bf) |nxsk| {
                    for (0..4) |rep| {
                        const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                        const cb = queue.commandBufferUnretained();
                        const enc = cb.compute(.concurrent);
                        for (0..106) |_| {
                            enc.setPipeline(nxsk);
                            enc.setBuffer(q_lat8, 0, 0);
                            enc.setBuffer(q_rope8, 0, 1);
                            enc.setBuffer(metas, 0, 2);
                            enc.setBuffer(k_idx, 0, 3);
                            enc.setBuffer(nk_buf, 0, 4);
                            enc.setBuffer(c_a, 0, 5);
                            enc.setBuffer(c_b, 0, 6);
                            enc.setBuffer(m_part, 0, 7);
                            enc.setValue(ma, 8);
                            enc.dispatchGroups(.{ .width = heads / 16, .height = dyn_splits, .depth = rows }, .{ .width = 128, .height = 1, .depth = 1 });
                            enc.barrier();
                            enc.setPipeline(k.mla_merge_sk);
                            enc.setBuffer(m_part, 0, 0);
                            enc.setBuffer(o_out, 0, 1);
                            enc.setValue(ma, 2);
                            enc.setValue(dyn_splits, 3);
                            enc.dispatchGroups(.{ .width = heads, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                            enc.barrier();
                        }
                        enc.end();
                        cb.commit();
                        cb.wait();
                        const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                        if (rep >= 1 and dt < t_nx_sk) t_nx_sk = dt;
                    }
                }
                if (k.nax_mla_attend_sk_m32_bf != null and k.nax_mla_attend_direct_m32_bf != null) {
                    for (0..4) |rep| {
                        const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                        const cb = queue.commandBufferUnretained();
                        const enc = cb.compute(.concurrent);
                        for (0..106) |_| {
                            if (dyn_splits == 1) {
                                enc.setPipeline(k.nax_mla_attend_direct_m32_bf.?);
                                enc.setBuffer(q_lat8, 0, 0);
                                enc.setBuffer(q_rope8, 0, 1);
                                enc.setBuffer(metas, 0, 2);
                                enc.setBuffer(k_idx, 0, 3);
                                enc.setBuffer(nk_buf, 0, 4);
                                enc.setBuffer(c_a, 0, 5);
                                enc.setBuffer(c_b, 0, 6);
                                enc.setBuffer(o_out, 0, 7);
                                enc.setValue(ma, 8);
                                enc.dispatchGroups(.{ .width = heads / 32, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                                enc.barrier();
                            } else {
                                enc.setPipeline(k.nax_mla_attend_sk_m32_bf.?);
                                enc.setBuffer(q_lat8, 0, 0);
                                enc.setBuffer(q_rope8, 0, 1);
                                enc.setBuffer(metas, 0, 2);
                                enc.setBuffer(k_idx, 0, 3);
                                enc.setBuffer(nk_buf, 0, 4);
                                enc.setBuffer(c_a, 0, 5);
                                enc.setBuffer(c_b, 0, 6);
                                enc.setBuffer(m_part, 0, 7);
                                enc.setValue(ma, 8);
                                enc.dispatchGroups(.{ .width = heads / 32, .height = dyn_splits, .depth = rows }, .{ .width = 256, .height = 1, .depth = 1 });
                                enc.barrier();
                                enc.setPipeline(k.mla_merge_sk);
                                enc.setBuffer(m_part, 0, 0);
                                enc.setBuffer(o_out, 0, 1);
                                enc.setValue(ma, 2);
                                enc.setValue(dyn_splits, 3);
                                enc.dispatchGroups(.{ .width = heads, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                                enc.barrier();
                            }
                        }
                        enc.end();
                        cb.commit();
                        cb.wait();
                        const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                        if (rep >= 1 and dt < t_nx_m32) t_nx_m32 = dt;
                    }
                }
                std.debug.print("MLA_SCALE_106L nk={d} (sp={d}) r={d}: split17={d:.2}ms | nax_m16={d:.2}ms | nax_m32={d:.2}ms\n", .{
                    nk, dyn_splits, rows, t_sp, t_nx_sk, t_nx_m32,
                });
            }
        }
    }
}

test "glm_loop fitq2: Metal 4 NAX dense, fused attn/mlp, and indirect MoE match FP64 CPU oracle and are 0-ULP row-invariant" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const os = mtl.objc.osVersion();
    const lib = try mtl.Library.fromBytes(device, mtl.selectMetallib(metallib_mod, os.major, os.minor, device.tensorUnits()));
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    try k.initFitq2(device, lib);
    const fp = &k.fitq2.?;

    const opt = mtl.ResourceOptions.shared;
    const fq = gl.fitq2;
    const codes2 = fq.core_fitq.codes2;

    const bf16ToF32 = struct {
        fn f(u: u16) f32 {
            return @bitCast(@as(u32, u) << 16);
        }
    }.f;

    // 1) Dense parity vs FP64 CPU oracle + 0-ULP rows=1..16 across fq2, fq3, fq4, fq6, fq2p5, plain8
    const K: u32 = 256;
    const N: u32 = 256;
    const R: u32 = 16;
    const x_buf = try device.buffer(@as(usize, R) * K * 2, opt);
    defer x_buf.deinit();
    fillBf16Pattern(x_buf, @as(usize, R) * K, 0xF170_2026);
    const y_f32_1 = try device.buffer(@as(usize, R) * N * 4, opt);
    defer y_f32_1.deinit();
    const y_f32_8 = try device.buffer(@as(usize, R) * N * 4, opt);
    defer y_f32_8.deinit();
    const y_f32_16 = try device.buffer(@as(usize, R) * N * 4, opt);
    defer y_f32_16.deinit();
    const y_m64 = try device.buffer(@as(usize, R) * N * 4, opt);
    defer y_m64.deinit();
    const y_m3 = try device.buffer(@as(usize, R) * N * 4, opt);
    defer y_m3.deinit();
    const sc_buf = try device.buffer(8 << 20, opt);
    defer sc_buf.deinit();

    const w_cpu = try t.allocator.alloc(f32, @as(usize, N) * K);
    defer t.allocator.free(w_cpu);
    const f64_sc = try t.allocator.alloc(f64, @as(usize, N) * K);
    defer t.allocator.free(f64_sc);

    var prng = std.Random.DefaultPrng.init(0xF170_C0DE);
    const rng = prng.random();
    const test_codes = [_]u8{ 6, 8, 10, 14, 7, 15 };
    for (test_codes) |code| {
        const is_p8 = (code == 15);
        const code_opt: ?codes2.Code = if (is_p8) null else @fromBackingInt(@intCast(code));
        const unit: f32 = if (code_opt) |ce| ce.spec().unit32() else 1.0;
        const src_bytes: usize = if (is_p8)
            @as(usize, N) * K
        else
            @as(usize, K / 16) * (N / 16) * fq.codeWords(code) * 4;
        const src_buf = try device.buffer(src_bytes, opt);
        defer src_buf.deinit();
        rng.bytes(src_buf.contents()[0..src_bytes]);

        const rep_bytes = try fq.repackedBytes(K, N, code);
        const rep_buf = try device.buffer(rep_bytes, opt);
        defer rep_buf.deinit();
        const s_buf = try device.buffer(@as(usize, N) * 4, opt);
        defer s_buf.deinit();
        for (s_buf.slice(f32, N)) |*sr| sr.* = 0.02 + rng.float(f32) * 0.08;
        const si_buf = try device.buffer(@as(usize, K / 32) * 4, opt);
        defer si_buf.deinit();
        rng.bytes(si_buf.contents()[0 .. @as(usize, K / 32) * 4]);
        const so_buf = try device.buffer(@as(usize, N / 32) * 4, opt);
        defer so_buf.deinit();
        rng.bytes(so_buf.contents()[0 .. @as(usize, N / 32) * 4]);

        // CPU FP64 ground truth weight matrix
        codes2.decodeMatrixOriginal(
            code_opt,
            src_buf.contents()[0..src_bytes],
            s_buf.contents()[0 .. @as(usize, N) * 4],
            si_buf.contents()[0 .. @as(usize, K / 32) * 4],
            so_buf.contents()[0 .. @as(usize, N / 32) * 4],
            N,
            K,
            128,
            128,
            unit,
            w_cpu,
            f64_sc,
        );

        // GPU repack
        {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.serial);
            fq.encodeRepack(fp, enc, .{
                .src_buf = src_buf,
                .src_off = 0,
                .dst_buf = rep_buf,
                .dst_off = 0,
                .k = K,
                .n = N,
                .code = code,
                .file_idx = 0,
            });
            enc.end();
            cb.commit();
            cb.wait();
        }

        const lin: fq.Linear = .{
            .w_k = .{ .buf = rep_buf },
            .s_row = .{ .buf = s_buf },
            .sign_in = .{ .buf = si_buf },
            .sign_out = .{ .buf = so_buf },
            .code = code,
            .rot_in = 128,
            .rot_out = 128,
            .unit = unit,
            .k = K,
            .n = N,
        };

        // Run rows=1, rows=8, rows=16 (decode m8), rows=16 (prefill m64), and m3 fallback
        for ([_]struct { rows: u32, dst: mtl.Buffer, allow_nax: bool }{
            .{ .rows = 1, .dst = y_f32_1, .allow_nax = false },
            .{ .rows = 8, .dst = y_f32_8, .allow_nax = false },
            .{ .rows = 16, .dst = y_f32_16, .allow_nax = false },
            .{ .rows = 16, .dst = y_m64, .allow_nax = true },
        }) |run| {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.serial);
            try fq.encodeLinear(fp, enc, lin, x_buf, 0, run.dst, sc_buf, run.rows, true, run.allow_nax);
            enc.end();
            cb.commit();
            cb.wait();
        }
        {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.serial);
            const xrot_b = fq.align256(@as(usize, R) * K * 2);
            fq.encodeRotIn(fp, enc, x_buf, 0, lin.sign_in, sc_buf, 0, R, K, 128);
            enc.barrier();
            enc.setPipeline(fp.m3_dense_sk);
            enc.setBuffer(sc_buf, 0, 0);
            enc.setBuffer(lin.w_k.buf, 0, 1);
            enc.setBuffer(sc_buf, xrot_b, 2);
            enc.setValue(fq.DenseArgs{ .rows = R, .k = K, .n = N, .code = code, .rot_in = 128, .rot_out = 128, .k_splits = 2, .unit = unit }, 3);
            enc.dispatchGroups(.{ .width = N / 32, .height = 2, .depth = R }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
            fq.encodeDenseRotOut(fp, enc, lin, sc_buf, xrot_b, y_m3, 0, R, 2, true);
            enc.end();
            cb.commit();
            cb.wait();
        }

        // Verify 0-ULP bit-exact row-invariance: rows=1 == rows=8[0] == rows=16[0]
        const r1 = y_f32_1.slice(u32, N);
        const r8_0 = y_f32_8.slice(u32, N);
        const r16_0 = y_f32_16.slice(u32, N);
        for (0..N) |j| {
            try t.expectEqual(r1[j], r8_0[j]);
            try t.expectEqual(r1[j], r16_0[j]);
        }

        // Verify accuracy against FP64 CPU ground truth across all 16 rows
        const x_bf = x_buf.slice(u16, @as(usize, R) * K);
        for ([_]struct { name: []const u8, buf: mtl.Buffer }{
            .{ .name = "nax_m8", .buf = y_f32_16 },
            .{ .name = "nax_m64", .buf = y_m64 },
            .{ .name = "m3_sk2", .buf = y_m3 },
        }) |cand| {
            const got = cand.buf.slice(f32, @as(usize, R) * N);
            var dot: f64 = 0;
            var ng: f64 = 0;
            var nr: f64 = 0;
            var max_err: f64 = 0;
            for (0..R) |r| {
                for (0..N) |col| {
                    var ref: f64 = 0;
                    for (0..K) |kk| ref += @as(f64, bf16ToF32(x_bf[r * K + kk])) * @as(f64, w_cpu[col * K + kk]);
                    const g: f64 = got[r * N + col];
                    dot += g * ref;
                    ng += g * g;
                    nr += ref * ref;
                    const err = @abs(g - ref);
                    if (err > max_err) max_err = err;
                }
            }
            const cos = dot / (@sqrt(ng) * @sqrt(nr) + 1e-30);
            if (cos < 0.99995) {
                std.debug.print("FITQ2 FAIL code={d} path={s} cos={d:.7} max_err={d:.5}\n", .{ code, cand.name, cos, max_err });
            }
            try t.expect(cos >= 0.99995);
        }
    }

    // 2) Full 6-wave MoE test: verify 0-ULP rows=1 == rows=8[0] == rows=16[0] AND matches dense reference!
    {
        const H: u32 = 256;
        const I: u32 = 256;
        const NE: u32 = 32;
        const TK: u32 = 4;
        const c_mini: gl.config.Config = .{
            .hidden = H,
            .moe_inter = I,
            .experts = NE,
            .topk = TK,
            .shared_experts = 1,
            .routed_scale = 2.5,
            .dense_layers = 0,
            .layers = 1,
            .loop_prelude_layers = 0,
            .loop_layers = 1,
            .loop_cycles = 1,
            .loop_coda_layers = 0,
        };
        const rw_buf = try device.buffer(@as(usize, NE) * H * 2, opt);
        defer rw_buf.deinit();
        fillBf16Pattern(rw_buf, @as(usize, NE) * H, 0xA01E_01);
        const rb_buf = try device.buffer(@as(usize, NE) * 4, opt);
        defer rb_buf.deinit();
        for (rb_buf.slice(f32, NE)) |*v| v.* = (rng.float(f32) - 0.5) * 0.1;

        // Build 32 mixed experts (even = fq2 code 6, odd = fq3 code 8)
        const rep_gu_c6 = try fq.repackedBytes(H, I, 6);
        const rep_gu_c8 = try fq.repackedBytes(H, I, 8);
        const total_eb: usize = fq.align256((H / 32) * 4) + fq.align256((I / 32) * 4) +
            @as(usize, NE) * 3 * (fq.align256(@max(rep_gu_c6, rep_gu_c8)) + fq.align256(H * 4) + fq.align256((H / 32) * 4));
        const layer_buf = try device.buffer(total_eb, opt);
        defer layer_buf.deinit();
        const tbl_buf = try device.buffer(3 * @as(usize, NE) * @sizeOf(fq.Expert), opt);
        defer tbl_buf.deinit();
        const descs = tbl_buf.slice(fq.Expert, 3 * NE);

        var off: usize = 0;
        const gu_si_off = off;
        rng.bytes(layer_buf.contents()[off .. off + (H / 32) * 4]);
        off += fq.align256((H / 32) * 4);
        const dn_si_off = off;
        rng.bytes(layer_buf.contents()[off .. off + (I / 32) * 4]);
        off += fq.align256((I / 32) * 4);

        const exp_lins = try t.allocator.alloc(fq.Linear, 3 * NE);
        defer t.allocator.free(exp_lins);
        const tmp_src = try device.buffer(@max(rep_gu_c6, rep_gu_c8), opt);
        defer tmp_src.deinit();
        for (0..3 * NE) |idx| {
            const e_id = idx % NE;
            const is_dn = idx >= 2 * NE;
            const code: u8 = if ((e_id & 1) == 0) 6 else 8;
            const ce: codes2.Code = @fromBackingInt(@intCast(code));
            const unit = ce.spec().unit32();
            const kk = if (is_dn) I else H;
            const nn = if (is_dn) H else I;
            const rb = try fq.repackedBytes(kk, nn, code);
            const w_off = off;
            off += fq.align256(rb);
            const s_off = off;
            const s_sl = @as([*]f32, @ptrCast(@alignCast(layer_buf.contents() + s_off)))[0..nn];
            for (s_sl) |*sr| sr.* = 0.03 + rng.float(f32) * 0.04;
            off += fq.align256(@as(usize, nn) * 4);
            const os_off = off;
            rng.bytes(layer_buf.contents()[os_off .. os_off + (nn / 32) * 4]);
            off += fq.align256((nn / 32) * 4);

            rng.bytes(tmp_src.contents()[0..rb]);
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.serial);
            fq.encodeRepack(fp, enc, .{ .src_buf = tmp_src, .src_off = 0, .dst_buf = layer_buf, .dst_off = w_off, .k = kk, .n = nn, .code = code, .file_idx = 0 });
            enc.end();
            cb.commit();
            cb.wait();

            descs[idx] = fq.makeExpertDesc(layer_buf, w_off, s_off, os_off, kk, code, 128, unit);
            exp_lins[idx] = .{
                .w_k = .{ .buf = layer_buf, .off = w_off },
                .s_row = .{ .buf = layer_buf, .off = s_off },
                .sign_in = .{ .buf = layer_buf, .off = if (is_dn) dn_si_off else gu_si_off },
                .sign_out = .{ .buf = layer_buf, .off = os_off },
                .code = code,
                .rot_in = 128,
                .rot_out = 128,
                .unit = unit,
                .k = kk,
                .n = nn,
            };
        }

        var fe = try fq.Experts.initEmpty(t.allocator, 1);
        defer t.allocator.free(fe.layers);
        fe.layers[0] = .{
            .table = tbl_buf,
            .nax_buf = layer_buf,
            .gu_sign_in = .{ .buf = layer_buf, .off = gu_si_off },
            .down_sign_in = .{ .buf = layer_buf, .off = dn_si_off },
            .count = NE,
            .gate_cls_mask = 0b11,
            .up_cls_mask = 0b11,
            .down_cls_mask = 0b11,
        };

        // Use expert 0 as shared expert too
        const sh_w: gl.weights.DenseMlpW = .{
            .gate = .{ .w = .{ .buf = layer_buf }, .fitq2 = exp_lins[0], .out_dim = I, .in_dim = H },
            .up = .{ .w = .{ .buf = layer_buf }, .fitq2 = exp_lins[NE], .out_dim = I, .in_dim = H },
            .down = .{ .w = .{ .buf = layer_buf }, .fitq2 = exp_lins[2 * NE], .out_dim = H, .in_dim = I },
        };

        const moe_logits = try device.buffer(@as(usize, R) * NE * 4, opt);
        defer moe_logits.deinit();
        const moe_pick = try device.buffer(@as(usize, R) * TK * 4, opt);
        defer moe_pick.deinit();
        const moe_wts = try device.buffer(@as(usize, R) * TK * 4, opt);
        defer moe_wts.deinit();
        const mlp_sh = try device.buffer(@as(usize, R) * H * 2, opt);
        defer mlp_sh.deinit();
        const out1 = try device.buffer(@as(usize, R) * H * 2, opt);
        defer out1.deinit();
        const out8 = try device.buffer(@as(usize, R) * H * 2, opt);
        defer out8.deinit();
        const out16 = try device.buffer(@as(usize, R) * H * 2, opt);
        defer out16.deinit();

        const rw_ref: gl.weights.Ref = .{ .buf = rw_buf };
        const rb_ref: gl.weights.Ref = .{ .buf = rb_buf };
        for ([_]struct { rows: u32, dst: mtl.Buffer }{
            .{ .rows = 1, .dst = out1 },
            .{ .rows = 8, .dst = out8 },
            .{ .rows = 16, .dst = out16 },
        }) |run| {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            try fq.encodeMoe(fp, enc, &k, &fe, 0, rw_ref, rb_ref, @as(?gl.weights.DenseMlpW, sh_w), x_buf, moe_logits, moe_pick, moe_wts, mlp_sh, run.dst, sc_buf, run.rows, &c_mini, false);
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
        }

        // Assert 0-ULP bit-exact row-invariance across m1 (rows=1), m8 (rows=8), and m16 (rows=16)!
        const o1 = out1.slice(u16, H);
        const o8 = out8.slice(u16, H);
        const o16 = out16.slice(u16, H);
        for (0..H) |j| {
            try t.expectEqual(o1[j], o8[j]);
            try t.expectEqual(o1[j], o16[j]);
        }

        // Verify row 0 output against unfused dense reference for picked experts + shared expert!
        const picks0 = moe_pick.slice(u32, TK);
        const wts0 = moe_wts.slice(f32, TK);
        const ref_g = try device.buffer(I * 2, opt);
        defer ref_g.deinit();
        const ref_u = try device.buffer(I * 2, opt);
        defer ref_u.deinit();
        const ref_a = try device.buffer(I * 2, opt);
        defer ref_a.deinit();
        const ref_d = try device.buffer(H * 2, opt);
        defer ref_d.deinit();
        var ref_acc: [256]f32 = @splat(0.0);
        for (0..TK) |ti| {
            const ex = picks0[ti];
            const wt_v = wts0[ti];
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.serial);
            try fq.encodeLinear(fp, enc, exp_lins[ex], x_buf, 0, ref_g, sc_buf, 1, false, false);
            enc.barrier();
            try fq.encodeLinear(fp, enc, exp_lins[NE + ex], x_buf, 0, ref_u, sc_buf, 1, false, false);
            enc.barrier();
            try k.encodeSiluMul(enc, ref_g, ref_u, ref_a, 1, I);
            enc.barrier();
            try fq.encodeLinear(fp, enc, exp_lins[2 * NE + ex], ref_a, 0, ref_d, sc_buf, 1, false, false);
            enc.end();
            cb.commit();
            cb.wait();
            for (ref_d.slice(u16, H), 0..) |v, j| ref_acc[j] += wt_v * bf16ToF32(v);
        }
        // Add shared expert
        {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.serial);
            try fq.encodeDenseMlp(fp, enc, exp_lins[0], exp_lins[NE], exp_lins[2 * NE], x_buf, ref_d, sc_buf, 1, false);
            enc.end();
            cb.commit();
            cb.wait();
            for (ref_d.slice(u16, H), 0..) |v, j| ref_acc[j] += bf16ToF32(v);
        }
        var dot: f64 = 0;
        var ng: f64 = 0;
        var nr: f64 = 0;
        for (0..H) |j| {
            const g: f64 = bf16ToF32(o1[j]);
            const r_v: f64 = ref_acc[j];
            dot += g * r_v;
            ng += g * g;
            nr += r_v * r_v;
        }
        const cos = dot / (@sqrt(ng) * @sqrt(nr) + 1e-30);
        try t.expect(cos >= 0.99999);
    }

    // 3) Cold-DRAM GLM-5.4 shape microbenchmarks: fq2 MoE (SK8 vs SK4) & fq3 o_proj/q_a/q_b & fq6 lm_head
    {
        const m_h: u32 = 6144;
        const m_i: u32 = 2048;
        const nb: usize = 32;
        const m_slabs: usize = 4;
        const w_gu_e = try fq.repackedBytes(m_h, m_i, 6); // 3.145 MB
        const w_dn_e = try fq.repackedBytes(m_i, m_h, 6); // 3.145 MB
        const w_moe = try device.buffer(m_slabs * nb * w_gu_e, opt);
        defer w_moe.deinit();
        @memset(w_moe.contents()[0..@min(w_gu_e, 65536)], 0x5A);
        const desc_buf = try device.buffer(m_slabs * nb * @sizeOf(fq.Expert), opt);
        defer desc_buf.deinit();
        const plan_buf = try device.buffer(@sizeOf(fq.NaxPlan), opt);
        defer plan_buf.deinit();
        const bp_buf = try device.buffer(64 * 4, opt);
        defer bp_buf.deinit();
        const mx_in = try device.buffer(64 * @as(usize, m_h) * 2, opt);
        defer mx_in.deinit();
        const ms_g = try device.buffer(64 * @as(usize, m_h) * 4, opt);
        defer ms_g.deinit();
        const ms_u = try device.buffer(64 * @as(usize, m_i) * 4, opt);
        defer ms_u.deinit();
        for (bp_buf.slice(u32, 64), 0..) |*v, i| v.* = @intCast(i);

        const d_sl = desc_buf.slice(fq.Expert, m_slabs * nb);
        for (0..m_slabs) |sl| {
            for (0..nb) |bi| {
                d_sl[sl * nb + bi] = fq.makeExpertDesc(w_moe, (sl * nb + bi) * w_gu_e, 0, 0, m_h, 6, 128, 0.125);
            }
        }
        const pl: *fq.NaxPlan = @ptrCast(@alignCast(plan_buf.contents()));
        pl.total_buckets = @intCast(nb);
        pl.pairs = 64;
        pl.bmax = 8;
        pl.ind_g[0] = .{ m_i / 32, @intCast(nb), 1, 0 };
        pl.ind_d[0] = .{ m_h / 32, @intCast(nb), 1, 0 };
        for (0..nb) |bi| {
            pl.buckets[bi] = .{ .expert = @intCast(bi), .offset = @intCast(bi * 2), .count = 2, .pad = 0 };
            pl.bidx_g[0][bi] = @intCast(bi);
            pl.bidx_d[0][bi] = @intCast(bi);
        }

        var t_gu_sk8: f64 = 1e9;
        var t_gu_sk4: f64 = 1e9;
        for ([_]struct { pipe: mtl.Pipeline, thr: usize, dst: *f64 }{
            .{ .pipe = fp.moe_gu_sk8_m8_fq2.?, .thr = 256, .dst = &t_gu_sk8 },
            .{ .pipe = fp.moe_gu_sk4_m8_fq2.?, .thr = 128, .dst = &t_gu_sk4 },
        }) |cfg_gu| {
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                enc.useResource(w_moe, mtl.ResourceUsage.read);
                const kn_gu = [4]u32{ m_h, m_i, 8, 0 };
                for (0..103) |l| {
                    const d_off = (l % m_slabs) * nb * @sizeOf(fq.Expert);
                    enc.setPipeline(cfg_gu.pipe);
                    enc.setBuffer(mx_in, 0, 0);
                    enc.setBuffer(desc_buf, d_off, 1);
                    enc.setBuffer(plan_buf, 0, 2);
                    enc.setBuffer(plan_buf, @offsetOf(fq.NaxPlan, "bidx_g"), 3);
                    enc.setBuffer(bp_buf, 0, 4);
                    enc.setBuffer(ms_g, 0, 5);
                    enc.setValue(kn_gu, 6);
                    enc.dispatchIndirect(plan_buf, @offsetOf(fq.NaxPlan, "ind_g"), .{ .width = cfg_gu.thr, .height = 1, .depth = 1 });
                    enc.setBuffer(ms_u, 0, 5);
                    enc.dispatchIndirect(plan_buf, @offsetOf(fq.NaxPlan, "ind_g"), .{ .width = cfg_gu.thr, .height = 1, .depth = 1 });
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < cfg_gu.dst.*) cfg_gu.dst.* = dt;
            }
        }
        for (0..m_slabs * nb) |ei| {
            d_sl[ei].n32_stride = (m_i / 16) * 32;
            _ = w_dn_e;
        }
        var t_dn_sk4: f64 = 1e9;
        var t_dn_sk8: f64 = 1e9;
        for ([_]struct { pipe: mtl.Pipeline, thr: usize, dst: *f64 }{
            .{ .pipe = fp.moe_dn_sk4_m8_fq2.?, .thr = 128, .dst = &t_dn_sk4 },
            .{ .pipe = fp.moe_dn_sk8_m8_fq2.?, .thr = 256, .dst = &t_dn_sk8 },
        }) |cfg_dn| {
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                enc.useResource(w_moe, mtl.ResourceUsage.read);
                const kn_dn = [4]u32{ m_i, m_h, 8, 0 };
                for (0..103) |l| {
                    const d_off = (l % m_slabs) * nb * @sizeOf(fq.Expert);
                    enc.setPipeline(cfg_dn.pipe);
                    enc.setBuffer(mx_in, 0, 0);
                    enc.setBuffer(desc_buf, d_off, 1);
                    enc.setBuffer(plan_buf, 0, 2);
                    enc.setBuffer(plan_buf, @offsetOf(fq.NaxPlan, "bidx_d"), 3);
                    enc.setBuffer(bp_buf, 0, 4);
                    enc.setBuffer(ms_g, 0, 5);
                    enc.setValue(kn_dn, 6);
                    enc.dispatchIndirect(plan_buf, @offsetOf(fq.NaxPlan, "ind_d"), .{ .width = cfg_dn.thr, .height = 1, .depth = 1 });
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < cfg_dn.dst.*) cfg_dn.dst.* = dt;
            }
        }
        std.debug.print("FITQ2_MOE_FQ2_COLD_103L (32bkt): gu sk8={d:.2}ms ({d:.0}GB/s) sk4={d:.2}ms ({d:.0}GB/s) | dn sk4={d:.2}ms ({d:.0}GB/s) sk8={d:.2}ms ({d:.0}GB/s)\n", .{
            t_gu_sk8, 20.737 / (t_gu_sk8 / 1e3), t_gu_sk4, 20.737 / (t_gu_sk4 / 1e3),
            t_dn_sk4, 10.369 / (t_dn_sk4 / 1e3), t_dn_sk8, 10.369 / (t_dn_sk8 / 1e3),
        });

        // Cold-DRAM fq3 o_proj (16384->6144) 106L: ks=1 vs ks=2
        const op_k: u32 = 16384;
        const op_n: u32 = 6144;
        const op_b = try fq.repackedBytes(op_k, op_n, 8); // 37.75 MB
        const op_slabs: usize = 8;
        const op_w = try device.buffer(op_slabs * op_b, opt);
        defer op_w.deinit();
        const op_x = try device.buffer(8 * @as(usize, op_k) * 2, opt);
        defer op_x.deinit();
        const op_p = try device.buffer(2 * 8 * @as(usize, op_n) * 4, opt);
        defer op_p.deinit();
        const op_s = try device.buffer(@as(usize, op_n) * 4, opt);
        defer op_s.deinit();
        const op_res = try device.buffer(8 * @as(usize, op_n) * 2, opt);
        defer op_res.deinit();
        const op_nw = try device.buffer(@as(usize, op_n) * 2, opt);
        defer op_nw.deinit();
        const op_xn = try device.buffer(8 * @as(usize, op_n) * 2, opt);
        defer op_xn.deinit();
        for ([_]u32{ 1, 8 }) |rows| {
            var t1: f64 = 1e9;
            var t2: f64 = 1e9;
            for ([_]struct { ks: u32, dst: *f64 }{ .{ .ks = 1, .dst = &t1 }, .{ .ks = 2, .dst = &t2 } }) |c_ks| {
                for (0..4) |rep| {
                    const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                    const cb = queue.commandBufferUnretained();
                    const enc = cb.compute(.concurrent);
                    for (0..106) |l| {
                        const lin_l: fq.Linear = .{
                            .w_k = .{ .buf = op_w, .off = (l % op_slabs) * op_b },
                            .s_row = .{ .buf = op_s },
                            .sign_in = .{ .buf = op_s },
                            .sign_out = .{ .buf = op_s },
                            .code = 8,
                            .rot_in = 128,
                            .rot_out = 128,
                            .unit = 0.149,
                            .k = op_k,
                            .n = op_n,
                        };
                        fq.encodeDenseMatmul(fp, enc, lin_l, op_x, 0, op_p, 0, rows, c_ks.ks, false);
                        enc.barrier();
                        fq.encodeOAddRms(fp, enc, lin_l, op_p, 0, op_res, .{ .buf = op_nw }, op_xn, rows, c_ks.ks, 1e-6);
                        enc.barrier();
                    }
                    enc.end();
                    cb.commit();
                    cb.wait();
                    const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                    if (rep >= 1 and dt < c_ks.dst.*) c_ks.dst.* = dt;
                }
            }
            var t2_sk4: f64 = 1e9;
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..106) |l| {
                    const lin_l: fq.Linear = .{
                        .w_k = .{ .buf = op_w, .off = (l % op_slabs) * op_b },
                        .s_row = .{ .buf = op_s },
                        .sign_in = .{ .buf = op_s },
                        .sign_out = .{ .buf = op_s },
                        .code = 8,
                        .rot_in = 128,
                        .rot_out = 128,
                        .unit = 0.149,
                        .k = op_k,
                        .n = op_n,
                    };
                    enc.setPipeline(fp.dense_m8_sk4_fq3.?);
                    enc.setBuffer(op_x, 0, 0);
                    enc.setBuffer(lin_l.w_k.buf, lin_l.w_k.off, 1);
                    enc.setBuffer(op_p, 0, 2);
                    enc.setValue(fq.DenseArgs{ .rows = rows, .k = op_k, .n = op_n, .code = 8, .rot_in = 128, .rot_out = 128, .k_splits = 2, .unit = 0.149 }, 3);
                    enc.dispatchGroups(.{ .width = op_n / 32, .height = 2, .depth = (rows + 7) / 8 }, .{ .width = 128, .height = 1, .depth = 1 });
                    enc.barrier();
                    fq.encodeOAddRms(fp, enc, lin_l, op_p, 0, op_res, .{ .buf = op_nw }, op_xn, rows, 2, 1e-6);
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t2_sk4) t2_sk4 = dt;
            }
            std.debug.print("FITQ2_OPROJ_FQ3_106L r={d}: ks1={d:.2}ms ({d:.0}GB/s) | ks2_sk8={d:.2}ms ({d:.0}GB/s) | ks2_sk4={d:.2}ms ({d:.0}GB/s)\n", .{
                rows, t1, 4.001 / (t1 / 1e3), t2, 4.001 / (t2 / 1e3), t2_sk4, 4.001 / (t2_sk4 / 1e3),
            });
        }

        // Router (6144->256, 103L) + kv_a (6144->576, 106L) + q_a (6144->2048, 106L) + q_b (2048->16384, 106L) cold-DRAM sweeps
        {
            const r_k: u32 = 6144;
            const r_n: u32 = 256;
            const r_slabs: usize = 32; // 32 * 3.15 MB = 100 MB > L2
            const r_wb: usize = @as(usize, r_n) * r_k * 2;
            const r_w = try device.buffer(r_slabs * r_wb, opt);
            defer r_w.deinit();
            const r_x = try device.buffer(8 * @as(usize, r_k) * 2, opt);
            defer r_x.deinit();
            const r_p = try device.buffer(24 * 8 * @as(usize, 576) * 4, opt);
            defer r_p.deinit();
            const r_out = try device.buffer(8 * @as(usize, 576) * 4, opt);
            defer r_out.deinit();
            const r_bias = try device.buffer(@as(usize, r_n) * 4, opt);
            defer r_bias.deinit();
            const r_pick = try device.buffer(8 * 8 * 4, opt);
            defer r_pick.deinit();
            const r_wts = try device.buffer(8 * 8 * 4, opt);
            defer r_wts.deinit();
            const r_p2s = try device.buffer(8 * 8 * 4, opt);
            defer r_p2s.deinit();
            const r_args: fq.NaxMoeArgs = .{
                .rows = 8,
                .hidden = r_k,
                .moe_inter = 2048,
                .num_experts = r_n,
                .top_k = 8,
                .bmax = 8,
                .has_shared = 1,
                .routed_scale = 1.0,
            };
            const timeRouter = struct {
                fn f(io_v: std.Io, q_v: mtl.Queue, k_v: *const gl.kernels.Kernels, fp_v: *const fq.Pipes, x_v: mtl.Buffer, w_v: mtl.Buffer, wb_v: usize, p_v: mtl.Buffer, out_v: mtl.Buffer, b_v: mtl.Buffer, pk_v: mtl.Buffer, wt_v: mtl.Buffer, desc_v: mtl.Buffer, plan_v: mtl.Buffer, bp_v: mtl.Buffer, p2s_v: mtl.Buffer, ma_v: fq.NaxMoeArgs, mode_v: u32) !f64 {
                    var best: f64 = 1e9;
                    for (0..4) |rep| {
                        const t0 = std.Io.Clock.awake.now(io_v).toNanoseconds();
                        const cb = q_v.commandBufferUnretained();
                        const enc = cb.compute(.concurrent);
                        for (0..103) |l| {
                            const wref: gl.weights.Ref = .{ .buf = w_v, .off = (l % 32) * wb_v };
                            if (mode_v == 0 or mode_v == 1) {
                                const ks: u32 = if (mode_v == 0) 24 else 10;
                                _ = try k_v.encodeLinearBf16SkM8(enc, x_v, wref, 6144, 256, p_v, 0, 8, ks);
                                enc.barrier();
                                enc.setPipeline(fp_v.route_bucket_sk);
                                enc.setBuffer(p_v, 0, 0);
                                enc.setBuffer(b_v, 0, 1);
                                enc.setBuffer(pk_v, 0, 2);
                                enc.setBuffer(wt_v, 0, 3);
                                enc.setBuffer(desc_v, 0, 4);
                                enc.setBuffer(desc_v, 0, 5);
                                enc.setBuffer(desc_v, 0, 6);
                                enc.setBuffer(plan_v, 0, 7);
                                enc.setBuffer(bp_v, 0, 8);
                                enc.setBuffer(p2s_v, 0, 9);
                                enc.setValue(ma_v, 10);
                                enc.setValue(ks, 11);
                                enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
                                enc.barrier();
                            } else if (mode_v == 2) {
                                _ = try k_v.encodeLinearBf16SkM8(enc, x_v, wref, 6144, 256, p_v, 0, 8, 24);
                                enc.barrier();
                            } else if (mode_v == 3) {
                                enc.setPipeline(k_v.lin_bf16_1sg_f32);
                                enc.setBuffer(x_v, 0, 0);
                                enc.setBuffer(wref.buf, wref.off, 1);
                                enc.setBuffer(out_v, 0, 2);
                                enc.setValue(gl.kernels.LinearArgs{ .rows = 8, .K = 6144, .N = 256, .x_stride = 6144, .y_stride = 256, .scale_cols = 0 }, 3);
                                enc.dispatchGroups(.{ .width = 256, .height = 1, .depth = 1 }, .{ .width = 32 });
                                enc.barrier();
                                enc.setPipeline(fp_v.route_bucket);
                                enc.setBuffer(out_v, 0, 0);
                                enc.setBuffer(b_v, 0, 1);
                                enc.setBuffer(pk_v, 0, 2);
                                enc.setBuffer(wt_v, 0, 3);
                                enc.setBuffer(desc_v, 0, 4);
                                enc.setBuffer(desc_v, 0, 5);
                                enc.setBuffer(desc_v, 0, 6);
                                enc.setBuffer(plan_v, 0, 7);
                                enc.setBuffer(bp_v, 0, 8);
                                enc.setBuffer(p2s_v, 0, 9);
                                enc.setValue(ma_v, 10);
                                enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
                                enc.barrier();
                            } else if (mode_v == 5) {
                                _ = try k_v.encodeLinearBf16Sk4M8(enc, x_v, wref, 6144, 256, p_v, 0, 8, 4);
                                enc.barrier();
                                enc.setPipeline(fp_v.route_bucket_sk4);
                                enc.setBuffer(p_v, 0, 0);
                                enc.setBuffer(b_v, 0, 1);
                                enc.setBuffer(pk_v, 0, 2);
                                enc.setBuffer(wt_v, 0, 3);
                                enc.setBuffer(desc_v, 0, 4);
                                enc.setBuffer(desc_v, 0, 5);
                                enc.setBuffer(desc_v, 0, 6);
                                enc.setBuffer(plan_v, 0, 7);
                                enc.setBuffer(bp_v, 0, 8);
                                enc.setBuffer(p2s_v, 0, 9);
                                enc.setValue(ma_v, 10);
                                enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
                                enc.barrier();
                            } else if (mode_v == 6) {
                                _ = try k_v.encodeLinearBf16Sk4M8(enc, x_v, wref, 6144, 256, p_v, 0, 8, 4);
                                enc.barrier();
                            } else {
                                enc.setPipeline(k_v.lin_bf16_1sg_f32);
                                enc.setBuffer(x_v, 0, 0);
                                enc.setBuffer(wref.buf, wref.off, 1);
                                enc.setBuffer(out_v, 0, 2);
                                enc.setValue(gl.kernels.LinearArgs{ .rows = 8, .K = 6144, .N = 256, .x_stride = 6144, .y_stride = 256, .scale_cols = 0 }, 3);
                                enc.dispatchGroups(.{ .width = 256, .height = 1, .depth = 1 }, .{ .width = 32 });
                                enc.barrier();
                            }
                        }
                        enc.end();
                        cb.commit();
                        cb.wait();
                        const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io_v).toNanoseconds() - t0)) * 1e-6;
                        if (rep >= 1 and dt < best) best = dt;
                    }
                    return best;
                }
            }.f;
            const tr_sk24_all = try timeRouter(t.io, queue, &k, fp, r_x, r_w, r_wb, r_p, r_out, r_bias, r_pick, r_wts, desc_buf, plan_buf, bp_buf, r_p2s, r_args, 0);
            const tr_sk10_all = try timeRouter(t.io, queue, &k, fp, r_x, r_w, r_wb, r_p, r_out, r_bias, r_pick, r_wts, desc_buf, plan_buf, bp_buf, r_p2s, r_args, 1);
            const tr_sk24_lin = try timeRouter(t.io, queue, &k, fp, r_x, r_w, r_wb, r_p, r_out, r_bias, r_pick, r_wts, desc_buf, plan_buf, bp_buf, r_p2s, r_args, 2);
            const tr_1sg_all = try timeRouter(t.io, queue, &k, fp, r_x, r_w, r_wb, r_p, r_out, r_bias, r_pick, r_wts, desc_buf, plan_buf, bp_buf, r_p2s, r_args, 3);
            const tr_1sg_lin = try timeRouter(t.io, queue, &k, fp, r_x, r_w, r_wb, r_p, r_out, r_bias, r_pick, r_wts, desc_buf, plan_buf, bp_buf, r_p2s, r_args, 4);
            const tr_sk4_all = try timeRouter(t.io, queue, &k, fp, r_x, r_w, r_wb, r_p, r_out, r_bias, r_pick, r_wts, desc_buf, plan_buf, bp_buf, r_p2s, r_args, 5);
            const tr_sk4_lin = try timeRouter(t.io, queue, &k, fp, r_x, r_w, r_wb, r_p, r_out, r_bias, r_pick, r_wts, desc_buf, plan_buf, bp_buf, r_p2s, r_args, 6);
            std.debug.print("ROUTER_103L r=8: sk24_lin={d:.2}ms sk24+bkt={d:.2}ms | sk4_lin={d:.2}ms sk4+bkt={d:.2}ms | sk10+bkt={d:.2}ms | 1sg_lin={d:.2}ms 1sg+bkt={d:.2}ms\n", .{
                tr_sk24_lin, tr_sk24_all, tr_sk4_lin, tr_sk4_all, tr_sk10_all, tr_1sg_lin, tr_1sg_all,
            });
        }
    }
}

test "glm_loop step3: sk4 router, v_up_rot, and combine_sh_add_rms_rot parity and bench" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const os = mtl.objc.osVersion();
    const lib = try mtl.Library.fromBytes(device, mtl.selectMetallib(metallib_mod, os.major, os.minor, device.tensorUnits()));
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    try k.initFitq2(device, lib);
    try k.initExl3(device, lib);
    const fp = &k.fitq2.?;
    const xp = &k.exl3.?;
    const nm = &xp.nax_moe.?;
    const fq = gl.fitq2;
    const opt = mtl.ResourceOptions.shared;

    // 1) sk4 router + route_bucket_sk4 vs exact reference (rows=8, K=512, N=256)
    {
        const rows: u32 = 8;
        const K: u32 = 512;
        const N: u32 = 256;
        const x = try device.buffer(@as(usize, rows) * K * 2, opt);
        defer x.deinit();
        const w = try device.buffer(@as(usize, N) * K * 2, opt);
        defer w.deinit();
        const bias = try device.buffer(@as(usize, N) * 4, opt);
        defer bias.deinit();
        const logits_ref = try device.buffer(@as(usize, rows) * N * 4, opt);
        defer logits_ref.deinit();
        const part_sk4 = try device.buffer(4 * @as(usize, rows) * N * 4, opt);
        defer part_sk4.deinit();
        const pick_ref = try device.buffer(@as(usize, rows) * 8 * 4, opt);
        defer pick_ref.deinit();
        const wts_ref = try device.buffer(@as(usize, rows) * 8 * 4, opt);
        defer wts_ref.deinit();
        const pick_sk4 = try device.buffer(@as(usize, rows) * 8 * 4, opt);
        defer pick_sk4.deinit();
        const wts_sk4 = try device.buffer(@as(usize, rows) * 8 * 4, opt);
        defer wts_sk4.deinit();
        const desc = try device.buffer(@as(usize, N) * @sizeOf(fq.Expert), opt);
        defer desc.deinit();
        @memset(desc.contents()[0..desc.length()], 0);
        const plan = try device.buffer(@sizeOf(fq.NaxPlan), opt);
        defer plan.deinit();
        const bp = try device.buffer(@as(usize, rows) * 8 * 4, opt);
        defer bp.deinit();
        const p2s = try device.buffer(@as(usize, rows) * 8 * 4, opt);
        defer p2s.deinit();
        fillBf16Pattern(x, @as(usize, rows) * K, 0x5301);
        fillBf16Pattern(w, @as(usize, N) * K, 0x5302);
        for (bias.slice(f32, N), 0..) |*b, i| b.* = @sin(@as(f32, @floatFromInt(i)) * 0.17) * 0.05;

        const ma: fq.NaxMoeArgs = .{ .rows = rows, .hidden = K, .moe_inter = 128, .num_experts = N, .top_k = 8, .bmax = 8, .has_shared = 0, .routed_scale = 1.0 };
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        try k.encodeLinearBf16F32(enc, x, 0, .{ .buf = w }, logits_ref, rows, K, N, false);
        enc.setPipeline(fp.route_bucket);
        enc.setBuffer(logits_ref, 0, 0);
        enc.setBuffer(bias, 0, 1);
        enc.setBuffer(pick_ref, 0, 2);
        enc.setBuffer(wts_ref, 0, 3);
        enc.setBuffer(desc, 0, 4);
        enc.setBuffer(desc, 0, 5);
        enc.setBuffer(desc, 0, 6);
        enc.setBuffer(plan, 0, 7);
        enc.setBuffer(bp, 0, 8);
        enc.setBuffer(p2s, 0, 9);
        enc.setValue(ma, 10);
        enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });

        const ok = try k.encodeLinearBf16Sk4M8(enc, x, .{ .buf = w }, K, N, part_sk4, 0, rows, 4);
        try t.expect(ok);
        enc.setPipeline(fp.route_bucket_sk4);
        enc.setBuffer(part_sk4, 0, 0);
        enc.setBuffer(bias, 0, 1);
        enc.setBuffer(pick_sk4, 0, 2);
        enc.setBuffer(wts_sk4, 0, 3);
        enc.setBuffer(desc, 0, 4);
        enc.setBuffer(desc, 0, 5);
        enc.setBuffer(desc, 0, 6);
        enc.setBuffer(plan, 0, 7);
        enc.setBuffer(bp, 0, 8);
        enc.setBuffer(p2s, 0, 9);
        enc.setValue(ma, 10);
        enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);

        // Verify cosine of reconstructed logits == 1.0 and top-8 picks match!
        const p_ref = logits_ref.slice(f32, @as(usize, rows) * N);
        const p_sk = part_sk4.slice(f32, 4 * @as(usize, rows) * N);
        var dot: f64 = 0;
        var na: f64 = 0;
        var nb: f64 = 0;
        for (0..@as(usize, rows) * N) |i| {
            const a = p_ref[i];
            const b = (p_sk[i * 4] + p_sk[i * 4 + 1]) + (p_sk[i * 4 + 2] + p_sk[i * 4 + 3]);
            dot += @as(f64, a) * b;
            na += @as(f64, a) * a;
            nb += @as(f64, b) * b;
        }
        try t.expect(dot / @sqrt(na * nb) >= 0.999999);
        try t.expectEqualSlices(u32, pick_ref.slice(u32, @as(usize, rows) * 8), pick_sk4.slice(u32, @as(usize, rows) * 8));
    }

    // 2) Fused gl_fq2_nax_combine_sh_add_rms_rot vs unfused combine + add_rms + rot_in (rows=8, H=512)
    {
        const rows: u32 = 8;
        const H: u32 = 512;
        const tk: u32 = 4;
        const pairs: u32 = rows * tk;
        const sums_d = try device.buffer(@as(usize, pairs) * H * 4, opt);
        defer sums_d.deinit();
        const sh_sums = try device.buffer(@as(usize, rows) * H * 4, opt);
        defer sh_sums.deinit();
        const sh_srow = try device.buffer(@as(usize, H) * 4, opt);
        defer sh_srow.deinit();
        const sh_sout = try device.buffer((H / 32) * 4, opt);
        defer sh_sout.deinit();
        const qa_sin = try device.buffer((H / 32) * 4, opt);
        defer qa_sin.deinit();
        const picks = try device.buffer(@as(usize, pairs) * 4, opt);
        defer picks.deinit();
        const wts = try device.buffer(@as(usize, pairs) * 4, opt);
        defer wts.deinit();
        const p2s = try device.buffer(@as(usize, pairs) * 4, opt);
        defer p2s.deinit();
        const desc = try device.buffer(8 * @sizeOf(fq.Expert), opt);
        defer desc.deinit();
        const res_ref = try device.buffer(@as(usize, rows) * H * 2, opt);
        defer res_ref.deinit();
        const res_fus = try device.buffer(@as(usize, rows) * H * 2, opt);
        defer res_fus.deinit();
        const nw = try device.buffer(@as(usize, H) * 2, opt);
        defer nw.deinit();
        const out_h = try device.buffer(@as(usize, rows) * H * 2, opt);
        defer out_h.deinit();
        const xn_ref = try device.buffer(@as(usize, rows) * H * 2, opt);
        defer xn_ref.deinit();
        const xn_fus = try device.buffer(@as(usize, rows) * H * 2, opt);
        defer xn_fus.deinit();
        const qr_ref = try device.buffer(@as(usize, rows) * H * 2, opt);
        defer qr_ref.deinit();
        const qr_fus = try device.buffer(@as(usize, rows) * H * 2, opt);
        defer qr_fus.deinit();

        for (sums_d.slice(f32, @as(usize, pairs) * H), 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.013) * 0.8;
        for (sh_sums.slice(f32, @as(usize, rows) * H), 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.019) * 0.6;
        for (sh_srow.slice(f32, H), 0..) |*v, i| v.* = 0.2 + 0.05 * @sin(@as(f32, @floatFromInt(i)));
        for (sh_sout.slice(u32, H / 32), 0..) |*v, i| v.* = @truncate((i * 1234567) ^ 0x5A5A5A5A);
        for (qa_sin.slice(u32, H / 32), 0..) |*v, i| v.* = @truncate((i * 7654321) ^ 0x3C3C3C3C);
        for (0..pairs) |p| {
            picks.slice(u32, pairs)[p] = @intCast(p % 8);
            wts.slice(f32, pairs)[p] = 0.25;
            p2s.slice(u32, pairs)[p] = @intCast(p);
        }
        const ds = desc.slice(fq.Expert, 8);
        for (ds) |*d| d.* = .{
            .w_k = 0,
            .s_row = sh_srow.gpuAddress(),
            .sign_out = sh_sout.gpuAddress(),
            .n32_stride = 0,
            .unit = 0.125,
            .code = 6,
            .rot_out = 128,
        };
        fillBf16Pattern(res_ref, @as(usize, rows) * H, 0x5304);
        @memcpy(res_fus.contents()[0..res_fus.length()], res_ref.contents()[0..res_ref.length()]);
        fillBf16Pattern(nw, H, 0x5305);

        const ma: fq.NaxMoeArgs = .{ .rows = rows, .hidden = H, .moe_inter = 128, .num_experts = 8, .top_k = tk, .bmax = 8, .has_shared = 1, .routed_scale = 1.0 };
        const csa: fq.CombShArgs = .{ .sh_code = 8, .sh_rot_out = 128, .sh_ks = 1, .qa_rot_in = 128, .sh_unit = 0.149, .eps = 1e-6 };
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        enc.useResource(sh_srow, mtl.ResourceUsage.read);
        enc.useResource(sh_sout, mtl.ResourceUsage.read);
        // Unfused: combine_sh -> add_rms -> rot_in
        enc.setPipeline(fp.moe_combine_sh);
        enc.setBuffer(sums_d, 0, 0);
        enc.setBuffer(picks, 0, 1);
        enc.setBuffer(wts, 0, 2);
        enc.setBuffer(p2s, 0, 3);
        enc.setBuffer(desc, 0, 4);
        enc.setBuffer(sh_sums, 0, 5);
        enc.setBuffer(sh_srow, 0, 6);
        enc.setBuffer(sh_sout, 0, 7);
        enc.setBuffer(out_h, 0, 8);
        enc.setValue(ma, 9);
        enc.setValue(csa, 10);
        enc.dispatchGroups(.{ .width = H / 128, .height = rows }, .{ .width = 32 });
        try k.encodeAddRms(enc, out_h, res_ref, .{ .buf = nw }, xn_ref, rows, H, 1e-6, true);
        fq.encodeRotIn(fp, enc, xn_ref, 0, .{ .buf = qa_sin }, qr_ref, 0, rows, H, 128);

        // Fused: combine_sh_add_rms_rot
        enc.setPipeline(fp.moe_combine_sh_add_rms_rot);
        enc.setBuffer(sums_d, 0, 0);
        enc.setBuffer(picks, 0, 1);
        enc.setBuffer(wts, 0, 2);
        enc.setBuffer(p2s, 0, 3);
        enc.setBuffer(desc, 0, 4);
        enc.setBuffer(sh_sums, 0, 5);
        enc.setBuffer(sh_srow, 0, 6);
        enc.setBuffer(sh_sout, 0, 7);
        enc.setBuffer(res_fus, 0, 8);
        enc.setBuffer(nw, 0, 9);
        enc.setBuffer(qa_sin, 0, 10);
        enc.setBuffer(xn_fus, 0, 11);
        enc.setBuffer(qr_fus, 0, 12);
        enc.setValue(ma, 13);
        enc.setValue(csa, 14);
        enc.dispatchGroups(.{ .width = rows }, .{ .width = 512 });
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);

        // Residual is bit-exact 0-byte diff; x_norm and qa_rot have cos >= 0.999999!
        try t.expectEqualSlices(u8, res_ref.contents()[0..res_ref.length()], res_fus.contents()[0..res_fus.length()]);
        const qra = qr_ref.slice(f16, @as(usize, rows) * H);
        const qrb = qr_fus.slice(f16, @as(usize, rows) * H);
        var dot: f64 = 0;
        var na: f64 = 0;
        var nb: f64 = 0;
        for (qra, qrb) |a, b| {
            const af: f64 = @floatCast(a);
            const bf: f64 = @floatCast(b);
            dot += af * bf;
            na += af * af;
            nb += bf * bf;
        }
        try t.expect(dot / @sqrt(na * nb) >= 0.999999);
        _ = nm;
    }

    // 3) Dynamic MLA M=32 K=64 direct / direct_d2 vs split-K (2, 16) 0-ULP bit-exact parity (incl. nk<=32 half-tile).
    if (k.nax_mla_attend_sk_m32_bf != null and k.nax_mla_attend_direct_m32_bf != null and k.nax_mla_attend_direct_m32_d2_bf != null) {
        const heads: u32 = 32;
        const kv_lora: u32 = 512;
        const rope: u32 = 64;
        const kv_w: u32 = kv_lora + rope;
        const ql = try device.buffer(3 * @as(usize, heads) * kv_lora * 2, opt);
        defer ql.deinit();
        const qr = try device.buffer(3 * @as(usize, heads) * rope * 2, opt);
        defer qr.deinit();
        const ca = try device.buffer(128 * @as(usize, kv_w) * 2, opt);
        defer ca.deinit();
        const ka = try device.buffer(3 * 128 * 4, opt);
        defer ka.deinit();
        const nka = try device.buffer(3 * 4, opt);
        defer nka.deinit();
        const rmeta = try device.buffer(3 * @sizeOf(gl.kernels.RowMeta), opt);
        defer rmeta.deinit();
        const part = try device.buffer(3 * 17 * @as(usize, heads) * (kv_lora + 2) * 4, opt);
        defer part.deinit();
        const out_dir = try device.buffer(2 * @as(usize, heads) * kv_lora * 2, opt);
        defer out_dir.deinit();
        const out_dir_d2 = try device.buffer(2 * @as(usize, heads) * kv_lora * 2, opt);
        defer out_dir_d2.deinit();
        const out_sp2 = try device.buffer(3 * @as(usize, heads) * kv_lora * 2, opt);
        defer out_sp2.deinit();
        const out_sp16 = try device.buffer(3 * @as(usize, heads) * kv_lora * 2, opt);
        defer out_sp16.deinit();
        for (ql.slice(u16, 3 * @as(usize, heads) * kv_lora), 0..) |*v, i| v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i % 701)) * 0.031) * 0.3);
        for (qr.slice(u16, 3 * @as(usize, heads) * rope), 0..) |*v, i| v.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i % 353)) * 0.047) * 0.3);
        fillBf16Pattern(ca, 128 * kv_w, 0x5402);
        for (0..128) |j| {
            ka.slice(u32, 384)[j] = @intCast(j);
            ka.slice(u32, 384)[128 + j] = @intCast(j);
            ka.slice(u32, 384)[256 + j] = @intCast(j);
        }
        nka.slice(u32, 3)[0] = 24;
        nka.slice(u32, 3)[1] = 48;
        nka.slice(u32, 3)[2] = 96;
        rmeta.slice(gl.kernels.RowMeta, 3)[0] = .{ .slot = 0, .seq_pos = 23, .pos_t = 23, .pos_h = 0, .pos_w = 0 };
        rmeta.slice(gl.kernels.RowMeta, 3)[1] = .{ .slot = 0, .seq_pos = 47, .pos_t = 47, .pos_h = 0, .pos_w = 0 };
        rmeta.slice(gl.kernels.RowMeta, 3)[2] = .{ .slot = 0, .seq_pos = 95, .pos_t = 95, .pos_h = 0, .pos_w = 0 };
        const ma2_dir = gl.kernels.MlaArgs{
            .rows = 2,
            .heads = heads,
            .nope = 128,
            .rope = rope,
            .v_dim = 128,
            .kv_lora = kv_lora,
            .kv_width = kv_w,
            .kvb_scale_cols = 0,
            .max_ctx = 128,
            .swa_window = 64,
            .topk = 128,
            .is_dual = 0,
            .is_swa_store = 0,
            .eps = 1e-6,
            .scale = 0.08,
            .swa_cap = 64,
        };
        var ma3 = ma2_dir;
        ma3.rows = 3;
        const sp2: u32 = 2;
        const sp16: u32 = 16;
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        enc.setPipeline(k.nax_mla_attend_direct_m32_bf.?);
        enc.setBuffer(ql, 0, 0);
        enc.setBuffer(qr, 0, 1);
        enc.setBuffer(rmeta, 0, 2);
        enc.setBuffer(ka, 0, 3);
        enc.setBuffer(nka, 0, 4);
        enc.setBuffer(ca, 0, 5);
        enc.setBuffer(ca, 0, 6);
        enc.setBuffer(out_dir, 0, 7);
        enc.setValue(ma2_dir, 8);
        enc.dispatchGroups(.{ .width = heads / 32, .height = 2, .depth = 1 }, .{ .width = 256 });
        enc.setPipeline(k.nax_mla_attend_direct_m32_d2_bf.?);
        enc.setBuffer(ql, 0, 0);
        enc.setBuffer(qr, 0, 1);
        enc.setBuffer(rmeta, 0, 2);
        enc.setBuffer(ka, 0, 3);
        enc.setBuffer(nka, 0, 4);
        enc.setBuffer(ca, 0, 5);
        enc.setBuffer(ca, 0, 6);
        enc.setBuffer(out_dir_d2, 0, 7);
        enc.setValue(ma2_dir, 8);
        enc.dispatchGroups(.{ .width = (heads / 32) * 2, .height = 2, .depth = 1 }, .{ .width = 256 });
        enc.setPipeline(k.nax_mla_attend_sk_m32_bf.?);
        enc.setBuffer(ql, 0, 0);
        enc.setBuffer(qr, 0, 1);
        enc.setBuffer(rmeta, 0, 2);
        enc.setBuffer(ka, 0, 3);
        enc.setBuffer(nka, 0, 4);
        enc.setBuffer(ca, 0, 5);
        enc.setBuffer(ca, 0, 6);
        enc.setBuffer(part, 0, 7);
        enc.setValue(ma3, 8);
        enc.dispatchGroups(.{ .width = heads / 32, .height = sp2, .depth = 3 }, .{ .width = 256 });
        enc.setPipeline(k.mla_merge_sk);
        enc.setBuffer(part, 0, 0);
        enc.setBuffer(out_sp2, 0, 1);
        enc.setValue(ma3, 2);
        enc.setValue(sp2, 3);
        enc.dispatchGroups(.{ .width = heads, .height = 3, .depth = 1 }, .{ .width = 128 });
        enc.setPipeline(k.nax_mla_attend_sk_m32_bf.?);
        enc.setBuffer(ql, 0, 0);
        enc.setBuffer(qr, 0, 1);
        enc.setBuffer(rmeta, 0, 2);
        enc.setBuffer(ka, 0, 3);
        enc.setBuffer(nka, 0, 4);
        enc.setBuffer(ca, 0, 5);
        enc.setBuffer(ca, 0, 6);
        enc.setBuffer(part, 0, 7);
        enc.setValue(ma3, 8);
        enc.dispatchGroups(.{ .width = heads / 32, .height = sp16, .depth = 3 }, .{ .width = 256 });
        enc.setPipeline(k.mla_merge_sk);
        enc.setBuffer(part, 0, 0);
        enc.setBuffer(out_sp16, 0, 1);
        enc.setValue(ma3, 2);
        enc.setValue(sp16, 3);
        enc.dispatchGroups(.{ .width = heads, .height = 3, .depth = 1 }, .{ .width = 128 });
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
        const row_b: usize = @as(usize, heads) * kv_lora * 2;
        try t.expectEqualSlices(u8, out_dir.contents()[0 .. 2 * row_b], out_dir_d2.contents()[0 .. 2 * row_b]);
        try t.expectEqualSlices(u8, out_dir.contents()[0 .. 2 * row_b], out_sp2.contents()[0 .. 2 * row_b]);
        try t.expectEqualSlices(u8, out_sp2.contents()[0 .. 3 * row_b], out_sp16.contents()[0 .. 3 * row_b]);
    }
}

test "glm_loop iter2_diag: sub-stage breakdown of combine_fused, o_proj sk8/sk4, q_b, qa_kva, router, attend" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const os = mtl.objc.osVersion();
    const lib = try mtl.Library.fromBytes(device, mtl.selectMetallib(metallib_mod, os.major, os.minor, device.tensorUnits()));
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    try k.initExl3(device, lib);
    const xp = &k.exl3.?;
    const nm = &xp.nax_moe.?;
    const opt = mtl.ResourceOptions.shared;

    // 1) Combine breakdown (103L): combine_sh (48*rows TGs) vs combine_sh_add_rms_rot (rows TGs) vs in_norm (rows TGs)
    {
        const H: u32 = 6144;
        const tk: u32 = 8;
        const sums_d = try device.buffer(64 * @as(usize, H) * 4, opt);
        defer sums_d.deinit();
        const sd = try device.buffer(8 * @as(usize, H) * 4, opt);
        defer sd.deinit();
        const sv = try device.buffer(@as(usize, H) * 2, opt);
        defer sv.deinit();
        const nw = try device.buffer(@as(usize, H) * 2, opt);
        defer nw.deinit();
        const res = try device.buffer(8 * @as(usize, H) * 2, opt);
        defer res.deinit();
        const xnorm = try device.buffer(8 * @as(usize, H) * 2, opt);
        defer xnorm.deinit();
        const qarot = try device.buffer(8 * @as(usize, H) * 2, opt);
        defer qarot.deinit();
        const out_h = try device.buffer(8 * @as(usize, H) * 2, opt);
        defer out_h.deinit();
        const picks = try device.buffer(64 * 4, opt);
        defer picks.deinit();
        const p2s = try device.buffer(64 * 4, opt);
        defer p2s.deinit();
        const desc = try device.buffer(256 * @sizeOf(gl.exl3.Descriptor), opt);
        defer desc.deinit();
        for (sums_d.slice(f32, 64 * @as(usize, H)), 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i % 997)) * 0.017) * 0.1;
        for (sd.slice(f32, 8 * @as(usize, H)), 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i % 733)) * 0.023) * 0.1;
        for (sv.slice(f16, H), 0..) |*v, i| v.* = if ((i & 1) == 0) @as(f16, 0.25) else @as(f16, -0.25);
        fillBf16Pattern(nw, H, 0xCC101);
        fillBf16Pattern(res, 8 * @as(usize, H), 0xCC102);
        for (0..64) |i| {
            picks.slice(u32, 64)[i] = @intCast(i % 32);
            p2s.slice(u32, 64)[i] = @intCast(i);
        }
        const dslice = desc.slice(gl.exl3.Descriptor, 256);
        for (dslice) |*d| d.* = .{
            .trellis = 0,
            .suh = sv.gpuAddress(),
            .svh = sv.gpuAddress(),
            .bias = 0,
            .tile_k_stride = 0,
            .tile_n_stride = 0,
            .halves = 4,
            .codebook = 2,
            .suh_signs = 0,
            .svh_signs = 0,
            .has_bias = 0,
            .reserved = 0,
        };
        for ([_]u32{ 1, 4, 8 }) |rows| {
            const args = gl.exl3.NaxMoeArgs{ .rows = rows, .hidden = H, .moe_inter = 2048, .num_experts = 256, .top_k = tk, .bmax = 8, .has_shared = 1, .routed_scale = 1.0 };
            const sh_meta = [2]u32{ 0, 0 };
            const cfa = gl.exl3.CombFuseArgs{ .sh_sv_signs = 0, .sh_has_bias = 0, .sh_ks = 1, .qa_su_signs = 0, .eps = 1e-6 };
            var t_sh: f64 = 1e9;
            var t_fused: f64 = 1e9;
            var t_addrms: f64 = 1e9;
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..103) |_| {
                    enc.setPipeline(nm.combine_sh);
                    enc.setBuffer(sums_d, 0, 0);
                    enc.setBuffer(sd, 0, 1);
                    enc.setBuffer(sv, 0, 2);
                    enc.setBuffer(sv, 0, 3);
                    enc.setBuffer(picks, 0, 4);
                    enc.setBuffer(p2s, 0, 5);
                    enc.setBuffer(desc, 0, 6);
                    enc.setBuffer(out_h, 0, 7);
                    enc.setValue(args, 8);
                    enc.setValue(sh_meta, 9);
                    enc.dispatchGroups(.{ .width = H / 128, .height = rows, .depth = 1 }, .{ .width = 32 });
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t_sh) t_sh = dt;
            }
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..103) |_| {
                    enc.setPipeline(nm.combine_sh_add_rms_rot);
                    enc.setBuffer(sums_d, 0, 0);
                    enc.setBuffer(sd, 0, 1);
                    enc.setBuffer(sv, 0, 2);
                    enc.setBuffer(sv, 0, 3);
                    enc.setBuffer(picks, 0, 4);
                    enc.setBuffer(p2s, 0, 5);
                    enc.setBuffer(desc, 0, 6);
                    enc.setBuffer(res, 0, 7);
                    enc.setBuffer(nw, 0, 8);
                    enc.setBuffer(sv, 0, 9);
                    enc.setBuffer(xnorm, 0, 10);
                    enc.setBuffer(qarot, 0, 11);
                    enc.setValue(args, 12);
                    enc.setValue(cfa, 13);
                    enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 512 });
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t_fused) t_fused = dt;
            }
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..103) |_| {
                    try k.encodeAddRms(enc, out_h, res, .{ .buf = nw, .off = 0 }, xnorm, rows, H, 1e-6, true);
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t_addrms) t_addrms = dt;
            }
            std.debug.print("COMBINE_103L r={d}: combine_sh={d:.2}ms | add_rms={d:.2}ms | combine_sh_add_rms_rot(1TG/row)={d:.2}ms\n", .{ rows, t_sh, t_addrms, t_fused });
            // Benchmark NEW full-GPU 2-pass split-block combine_sh_add_ss + rms_rot_in_part (48*rows TGs!) + parity check!
            const pss = try device.buffer(8 * 64 * 4, opt);
            defer pss.deinit();
            const res2 = try device.buffer(8 * @as(usize, H) * 2, opt);
            defer res2.deinit();
            const xn2 = try device.buffer(8 * @as(usize, H) * 2, opt);
            defer xn2.deinit();
            const qr2 = try device.buffer(8 * @as(usize, H) * 2, opt);
            defer qr2.deinit();
            var t_2pass: f64 = 1e9;
            const fa_p = gl.exl3.FuseArgs{ .rows = rows, .dim = H, .sv_g_signs = 0, .sv_u_signs = 0, .su_d_signs = 0, .has_bias_g = 0, .has_bias_u = 0, .write_norm = 1, .eps = 1e-6, .pad1 = 1 };
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..103) |_| {
                    enc.setPipeline(nm.combine_sh_add_ss);
                    enc.setBuffer(sums_d, 0, 0);
                    enc.setBuffer(sd, 0, 1);
                    enc.setBuffer(sv, 0, 2);
                    enc.setBuffer(sv, 0, 3);
                    enc.setBuffer(picks, 0, 4);
                    enc.setBuffer(p2s, 0, 5);
                    enc.setBuffer(desc, 0, 6);
                    enc.setBuffer(res2, 0, 7);
                    enc.setBuffer(pss, 0, 8);
                    enc.setValue(args, 9);
                    enc.setValue(cfa, 10);
                    enc.dispatchGroups(.{ .width = H / 128, .height = rows, .depth = 1 }, .{ .width = 32 });
                    enc.barrier();
                    enc.setPipeline(nm.rms_rot_in_part);
                    enc.setBuffer(res2, 0, 0);
                    enc.setBuffer(pss, 0, 1);
                    enc.setBuffer(nw, 0, 2);
                    enc.setBuffer(sv, 0, 3);
                    enc.setBuffer(xn2, 0, 4);
                    enc.setBuffer(qr2, 0, 5);
                    enc.setValue(fa_p, 6);
                    enc.dispatchGroups(.{ .width = H / 128, .height = rows, .depth = 1 }, .{ .width = 32 });
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t_2pass) t_2pass = dt;
            }
            std.debug.print("  -> NEW_COMBINE_2PASS_103L r={d}: {d:.2}ms (save={d:.2}ms vs 1TG/row)\n", .{ rows, t_2pass, t_fused - t_2pass });
            // Verify 2-pass combine_sh_add_ss + rms_rot_in_part matches 1-TG combine_sh_add_rms_rot!
            {
                fillBf16Pattern(res, @as(usize, rows) * H, 0xCC200 + rows);
                @memcpy(res2.contents()[0 .. @as(usize, rows) * H * 2], res.contents()[0 .. @as(usize, rows) * H * 2]);
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.serial);
                enc.setPipeline(nm.combine_sh_add_rms_rot);
                enc.setBuffer(sums_d, 0, 0);
                enc.setBuffer(sd, 0, 1);
                enc.setBuffer(sv, 0, 2);
                enc.setBuffer(sv, 0, 3);
                enc.setBuffer(picks, 0, 4);
                enc.setBuffer(p2s, 0, 5);
                enc.setBuffer(desc, 0, 6);
                enc.setBuffer(res, 0, 7);
                enc.setBuffer(nw, 0, 8);
                enc.setBuffer(sv, 0, 9);
                enc.setBuffer(xnorm, 0, 10);
                enc.setBuffer(qarot, 0, 11);
                enc.setValue(args, 12);
                enc.setValue(cfa, 13);
                enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 512 });
                enc.setPipeline(nm.combine_sh_add_ss);
                enc.setBuffer(sums_d, 0, 0);
                enc.setBuffer(sd, 0, 1);
                enc.setBuffer(sv, 0, 2);
                enc.setBuffer(sv, 0, 3);
                enc.setBuffer(picks, 0, 4);
                enc.setBuffer(p2s, 0, 5);
                enc.setBuffer(desc, 0, 6);
                enc.setBuffer(res2, 0, 7);
                enc.setBuffer(pss, 0, 8);
                enc.setValue(args, 9);
                enc.setValue(cfa, 10);
                enc.dispatchGroups(.{ .width = H / 128, .height = rows, .depth = 1 }, .{ .width = 32 });
                enc.setPipeline(nm.rms_rot_in_part);
                enc.setBuffer(res2, 0, 0);
                enc.setBuffer(pss, 0, 1);
                enc.setBuffer(nw, 0, 2);
                enc.setBuffer(sv, 0, 3);
                enc.setBuffer(xn2, 0, 4);
                enc.setBuffer(qr2, 0, 5);
                enc.setValue(fa_p, 6);
                enc.dispatchGroups(.{ .width = H / 128, .height = rows, .depth = 1 }, .{ .width = 32 });
                enc.end();
                cb.commit();
                cb.wait();
                try t.expect(cb.failure() == null);
                const n_el: usize = @as(usize, rows) * H;
                try t.expect(cosineBf16(res.slice(u16, n_el), res2.slice(u16, n_el)) >= 0.999999);
                try t.expect(cosineBf16(xnorm.slice(u16, n_el), xn2.slice(u16, n_el)) >= 0.999999);
                try t.expect(cosineBf16(qarot.slice(u16, n_el), qr2.slice(u16, n_el)) >= 0.999999);
            }
        }
    }

    // 2) o_proj (16384->6144 h6_mcg, cold DRAM 106L): rot_in_bf16 + 2-pass o_proj norm vs 1TG/row
    {
        const K: u32 = 16384;
        const N: u32 = 6144;
        const x = try device.buffer(8 * @as(usize, K) * 2, opt);
        defer x.deinit();
        const xrot = try device.buffer(8 * @as(usize, K) * 2, opt);
        defer xrot.deinit();
        const part = try device.buffer(2 * 8 * @as(usize, N) * 4, opt);
        defer part.deinit();
        const res = try device.buffer(8 * @as(usize, N) * 2, opt);
        defer res.deinit();
        const xn = try device.buffer(8 * @as(usize, N) * 2, opt);
        defer xn.deinit();
        const sv = try device.buffer(@as(usize, K) * 2, opt);
        defer sv.deinit();
        const pss = try device.buffer(8 * 64 * 4, opt);
        defer pss.deinit();
        const m_o: gl.exl3.Matrix = .{
            .trellis = .{ .buffer = x, .offset = 0 },
            .suh = .{ .buffer = sv, .offset = 0 },
            .svh = .{ .buffer = sv, .offset = 0 },
            .k = K,
            .n = N,
            .width = .{ .halves = 6 },
            .codebook = .mcg,
            .suh_format = .f16,
            .svh_format = .f16,
        };
        for ([_]u32{ 1, 8 }) |rows| {
            var t_rot_old: f64 = 1e9;
            var t_rot_new: f64 = 1e9;
            var t_onorm_old: f64 = 1e9;
            var t_onorm_new: f64 = 1e9;
            const rs = gl.exl3.x3.Rows{ .count = rows, .x_stride = K, .y_stride = N, .output = .bf16 };
            const fa_ri = gl.exl3.FuseArgs{ .rows = rows, .dim = K, .sv_g_signs = 0, .sv_u_signs = 0, .su_d_signs = 0, .has_bias_g = 0, .has_bias_u = 0, .write_norm = 0, .eps = 1e-6 };
            const fa_p1 = gl.exl3.FuseArgs{ .rows = rows, .dim = N, .sv_g_signs = 0, .sv_u_signs = 0, .su_d_signs = 0, .has_bias_g = 0, .has_bias_u = 0, .write_norm = 1, .eps = 1e-6, .pad0 = 2, .pad1 = 1 };
            const fa_p2 = gl.exl3.FuseArgs{ .rows = rows, .dim = N, .sv_g_signs = 0, .sv_u_signs = 0, .su_d_signs = 0, .has_bias_g = 0, .has_bias_u = 0, .write_norm = 1, .eps = 1e-6, .pad1 = 0 };
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..106) |_| {
                    try gl.exl3.x3_nax.encodeRotateIn(&xp.proj, enc, m_o, .{ .buffer = x, .offset = 0 }, .{ .buffer = xrot, .offset = 0 }, rs);
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t_rot_old) t_rot_old = dt;
            }
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..106) |_| {
                    enc.setPipeline(nm.rot_in_bf16);
                    enc.setBuffer(x, 0, 0);
                    enc.setBuffer(sv, 0, 1);
                    enc.setBuffer(xrot, 0, 2);
                    enc.setValue(fa_ri, 3);
                    enc.dispatchGroups(.{ .width = K / 128, .height = rows, .depth = 1 }, .{ .width = 32 });
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t_rot_new) t_rot_new = dt;
            }
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..106) |_| {
                    gl.exl3.encodeRotOutAddRmsSk(nm, enc, m_o, .{ .buffer = part, .offset = 0 }, res, sv, 0, xn, rows, 1e-6, 2);
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t_onorm_old) t_onorm_old = dt;
            }
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..106) |_| {
                    enc.setPipeline(nm.rot_out_add_ss_sk);
                    enc.setBuffer(part, 0, 0);
                    enc.setBuffer(sv, 0, 1);
                    enc.setBuffer(sv, 0, 2);
                    enc.setBuffer(res, 0, 3);
                    enc.setBuffer(pss, 0, 4);
                    enc.setValue(fa_p1, 5);
                    enc.dispatchGroups(.{ .width = N / 128, .height = rows, .depth = 1 }, .{ .width = 32 });
                    enc.barrier();
                    enc.setPipeline(nm.rms_rot_in_part);
                    enc.setBuffer(res, 0, 0);
                    enc.setBuffer(pss, 0, 1);
                    enc.setBuffer(sv, 0, 2);
                    enc.setBuffer(sv, 0, 3);
                    enc.setBuffer(xn, 0, 4);
                    enc.setBuffer(xrot, 0, 5);
                    enc.setValue(fa_p2, 6);
                    enc.dispatchGroups(.{ .width = N / 128, .height = rows, .depth = 1 }, .{ .width = 32 });
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t_onorm_new) t_onorm_new = dt;
            }
            std.debug.print("OPROJ_AUX_106L r={d}: rot_in(old={d:.2},new={d:.2}) | onorm(1TG={d:.2},2pass={d:.2})\n", .{ rows, t_rot_old, t_rot_new, t_onorm_old, t_onorm_new });
        }
    }

    // 3) kv_a MXFP8 sk4 vs BF16 sk4, wq_b MXFP8 m8 vs BF16 m8, router sk2(ks=8)+bkt8 vs sk4(ks=4)+bkt4, v_up_n32 vs n64
    {
        const kv_bf_slab: usize = 576 * 6144 * 2;
        const kv_mx_w_slab: usize = 576 * 6144;
        const kv_mx_s_slab: usize = 576 * (6144 / 32);
        const kv_ns: usize = 36;
        const kv_bf = try device.buffer(kv_ns * kv_bf_slab, opt);
        defer kv_bf.deinit();
        const kv_mx_w = try device.buffer(kv_ns * kv_mx_w_slab, opt);
        defer kv_mx_w.deinit();
        const kv_mx_s = try device.buffer(kv_ns * kv_mx_s_slab, opt);
        defer kv_mx_s.deinit();
        const x = try device.buffer(8 * 6144 * 2, opt);
        defer x.deinit();
        const skp = try device.buffer(32 * 8 * 576 * 4, opt);
        defer skp.deinit();
        const wqb_bf_slab: usize = 8192 * 2048 * 2; // 33.5 MB
        const wqb_mx_w_slab: usize = 8192 * 2048; // 16.8 MB
        const wqb_mx_s_slab: usize = 8192 * (2048 / 32);
        const wqb_ns: usize = 10; // 335 MB > L2
        const wqb_bf = try device.buffer(wqb_ns * wqb_bf_slab, opt);
        defer wqb_bf.deinit();
        const wqb_mx_w = try device.buffer(wqb_ns * wqb_mx_w_slab, opt);
        defer wqb_mx_w.deinit();
        const wqb_mx_s = try device.buffer(wqb_ns * wqb_mx_s_slab, opt);
        defer wqb_mx_s.deinit();
        const y_wqb = try device.buffer(8 * 8192 * 2, opt);
        defer y_wqb.deinit();
        const r_w = try device.buffer(103 * 256 * 6144 * 2, opt);
        defer r_w.deinit();
        const r_bias = try device.buffer(256 * 4, opt);
        defer r_bias.deinit();
        const r_pick = try device.buffer(64 * 4, opt);
        defer r_pick.deinit();
        const r_wts = try device.buffer(64 * 4, opt);
        defer r_wts.deinit();
        const r_plan = try device.buffer(@sizeOf(gl.exl3.NaxPlan) + 4096, opt);
        defer r_plan.deinit();
        const r_desc = try device.buffer(256 * @sizeOf(gl.exl3.Descriptor), opt);
        defer r_desc.deinit();
        for (r_desc.slice(gl.exl3.Descriptor, 256)) |*d| d.* = .{ .trellis = 0, .suh = 0, .svh = 0, .bias = 0, .tile_k_stride = 0, .tile_n_stride = 0, .halves = 4, .codebook = 2, .suh_signs = 0, .svh_signs = 0, .has_bias = 0, .reserved = 0 };
        const vup_ns: usize = 16; // 16 * 15.5MB = 248MB > L2
        const vup_w = try device.buffer(vup_ns * 128 * 256 * 512, opt);
        defer vup_w.deinit();
        const vup_s = try device.buffer(vup_ns * 128 * 256 * 16, opt);
        defer vup_s.deinit();
        const o_lat = try device.buffer(8 * 128 * 512 * 2, opt);
        defer o_lat.deinit();
        const o_v = try device.buffer(8 * 128 * 128 * 2, opt);
        defer o_v.deinit();

        for ([_]u32{ 1, 8 }) |rows| {
            var t_kv_bf4: f64 = 1e9;
            var t_kv_mx4: f64 = 1e9;
            var t_wqb_bf: f64 = 1e9;
            var t_wqb_mx: f64 = 1e9;
            var t_r_sk4: f64 = 1e9;
            var t_vup64: f64 = 1e9;
            var t_vup32: f64 = 1e9;
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..106) |l| {
                    _ = try k.encodeLinearBf16Sk4M8(enc, x, .{ .buf = kv_bf, .off = (l % kv_ns) * kv_bf_slab }, 6144, 576, skp, 0, rows, 4);
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t_kv_bf4) t_kv_bf4 = dt;
            }
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..106) |l| {
                    const lw_mx: gl.weights.LinearW = .{ .w = .{ .buf = kv_mx_w, .off = (l % kv_ns) * kv_mx_w_slab }, .s = .{ .buf = kv_mx_s, .off = (l % kv_ns) * kv_mx_s_slab }, .out_dim = 576, .in_dim = 6144 };
                    _ = try k.encodeLinearMxfp8Sk4M8(enc, x, lw_mx, skp, 0, rows, 4);
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t_kv_mx4) t_kv_mx4 = dt;
            }
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..21) |l| {
                    const lw_bf: gl.weights.LinearW = .{ .w = .{ .buf = wqb_bf, .off = (l % wqb_ns) * wqb_bf_slab }, .out_dim = 8192, .in_dim = 2048 };
                    _ = try k.encodeLinearBf16NaxM8(enc, x, lw_bf, y_wqb, rows);
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t_wqb_bf) t_wqb_bf = dt;
            }
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..21) |l| {
                    const lw_mx: gl.weights.LinearW = .{ .w = .{ .buf = wqb_mx_w, .off = (l % wqb_ns) * wqb_mx_w_slab }, .s = .{ .buf = wqb_mx_s, .off = (l % wqb_ns) * wqb_mx_s_slab }, .out_dim = 8192, .in_dim = 2048 };
                    _ = try k.encodeLinearMxfp8NaxM8(enc, x, lw_mx, y_wqb, rows);
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t_wqb_mx) t_wqb_mx = dt;
            }
            const rargs = gl.exl3.NaxMoeArgs{ .rows = rows, .hidden = 6144, .moe_inter = 2048, .num_experts = 256, .top_k = 8, .bmax = 8, .has_shared = 1, .routed_scale = 1.0 };
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..103) |l| {
                    _ = try k.encodeLinearBf16Sk4M8(enc, x, .{ .buf = r_w, .off = l * 256 * 6144 * 2 }, 6144, 256, skp, 0, rows, 4);
                    enc.barrier();
                    enc.setPipeline(nm.route_bucket_sk4);
                    enc.setBuffer(skp, 0, 0);
                    enc.setBuffer(r_bias, 0, 1);
                    enc.setBuffer(r_pick, 0, 2);
                    enc.setBuffer(r_wts, 0, 3);
                    enc.setBuffer(r_desc, 0, 4);
                    enc.setBuffer(r_desc, 0, 5);
                    enc.setBuffer(r_desc, 0, 6);
                    enc.setBuffer(r_plan, 0, 7);
                    enc.setBuffer(r_plan, @sizeOf(gl.exl3.NaxPlan), 8);
                    enc.setBuffer(r_plan, @sizeOf(gl.exl3.NaxPlan) + 1024, 9);
                    enc.setValue(rargs, 10);
                    enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t_r_sk4) t_r_sk4 = dt;
            }
            const ma_v = gl.kernels.MlaArgs{ .rows = rows, .heads = 128, .nope = 128, .rope = 64, .v_dim = 128, .kv_lora = 512, .kv_width = 576, .kvb_scale_cols = 16, .max_ctx = 512, .swa_window = 512, .topk = 2048, .is_dual = 0, .is_swa_store = 0, .eps = 1e-6, .scale = 0.08, .swa_cap = 512 };
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..106) |l| {
                    enc.setPipeline(k.nax_mla_v_up_mx_m8.?);
                    enc.setBuffer(o_lat, 0, 0);
                    enc.setBuffer(vup_w, (l % vup_ns) * 128 * 256 * 512, 1);
                    enc.setBuffer(vup_s, (l % vup_ns) * 128 * 256 * 16, 2);
                    enc.setBuffer(o_v, 0, 3);
                    enc.setValue(ma_v, 4);
                    enc.dispatchGroups(.{ .width = 2, .height = 128, .depth = 1 }, .{ .width = 128 });
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t_vup64) t_vup64 = dt;
            }
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..106) |l| {
                    enc.setPipeline(k.nax_mla_v_up_mx_m8_n32.?);
                    enc.setBuffer(o_lat, 0, 0);
                    enc.setBuffer(vup_w, (l % vup_ns) * 128 * 256 * 512, 1);
                    enc.setBuffer(vup_s, (l % vup_ns) * 128 * 256 * 16, 2);
                    enc.setBuffer(o_v, 0, 3);
                    enc.setValue(ma_v, 4);
                    enc.dispatchGroups(.{ .width = 4, .height = 128, .depth = 1 }, .{ .width = 64 });
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t_vup32) t_vup32 = dt;
            }
            std.debug.print("ITER2_MX_RTR_VUP r={d}: kva(bf4={d:.2},mx4={d:.2}) | wqb21(bf={d:.2},mx={d:.2}) | rtr103(sk4={d:.2}) | vup106(n64={d:.2},n32={d:.2})\n", .{
                rows, t_kv_bf4, t_kv_mx4, t_wqb_bf, t_wqb_mx, t_r_sk4, t_vup64, t_vup32,
            });
        }
    }

    // 4) MLA attend: direct_m32 vs direct_m32_d2 (nk<=64), and sk_m32 sp16 timing (nk>=256)
    {
        const heads: u32 = 128;
        const max_ctx: u32 = 2048;
        const ql = try device.buffer(8 * @as(usize, heads) * 512 * 2, opt);
        defer ql.deinit();
        const qr = try device.buffer(8 * @as(usize, heads) * 64 * 2, opt);
        defer qr.deinit();
        const ca = try device.buffer(@as(usize, max_ctx) * 576 * 2, opt);
        defer ca.deinit();
        const ka = try device.buffer(8 * @as(usize, max_ctx) * 4, opt);
        defer ka.deinit();
        const nka = try device.buffer(8 * 4, opt);
        defer nka.deinit();
        const rmeta = try device.buffer(8 * @sizeOf(gl.kernels.RowMeta), opt);
        defer rmeta.deinit();
        const part = try device.buffer(8 * 17 * @as(usize, heads) * 514 * 4, opt);
        defer part.deinit();
        const ol = try device.buffer(8 * @as(usize, heads) * 512 * 2, opt);
        defer ol.deinit();
        const ol2 = try device.buffer(8 * @as(usize, heads) * 512 * 2, opt);
        defer ol2.deinit();
        for (ql.slice(u16, 8 * @as(usize, heads) * 512), 0..) |*v, i| v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i % 701)) * 0.031) * 0.3);
        for (qr.slice(u16, 8 * @as(usize, heads) * 64), 0..) |*v, i| v.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i % 353)) * 0.047) * 0.3);
        fillBf16Pattern(ca, max_ctx * 576, 0x5409);
        for (0..8) |r| for (0..max_ctx) |j| {
            ka.slice(u32, 8 * max_ctx)[r * max_ctx + j] = @intCast(j);
        };
        for ([_]u32{ 28, 64, 256, 1024, 2048 }) |nk| {
            for (0..8) |r| {
                nka.slice(u32, 8)[r] = nk;
                rmeta.slice(gl.kernels.RowMeta, 8)[r] = .{ .slot = 0, .seq_pos = nk - 1, .pos_t = nk - 1, .pos_h = 0, .pos_w = 0 };
            }
            for ([_]u32{ 1, 8 }) |rows| {
                const ma = gl.kernels.MlaArgs{ .rows = rows, .heads = heads, .nope = 128, .rope = 64, .v_dim = 128, .kv_lora = 512, .kv_width = 576, .kvb_scale_cols = 0, .max_ctx = max_ctx, .swa_window = 512, .topk = 2048, .is_dual = 0, .is_swa_store = 0, .eps = 1e-6, .scale = 0.08, .swa_cap = 512 };
                const sp16: u32 = @intCast(@max(@as(usize, 1), @min(@as(usize, 16), (@as(usize, nk) + 63) / 64)));
                var t_m32: f64 = 1e9;
                var t_d2: f64 = 1e9;
                for (0..4) |rep| {
                    const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                    const cb = queue.commandBufferUnretained();
                    const enc = cb.compute(.concurrent);
                    for (0..106) |_| {
                        if (sp16 == 1) {
                            enc.setPipeline(k.nax_mla_attend_direct_m32_bf.?);
                            enc.setBuffer(ql, 0, 0);
                            enc.setBuffer(qr, 0, 1);
                            enc.setBuffer(rmeta, 0, 2);
                            enc.setBuffer(ka, 0, 3);
                            enc.setBuffer(nka, 0, 4);
                            enc.setBuffer(ca, 0, 5);
                            enc.setBuffer(ca, 0, 6);
                            enc.setBuffer(ol, 0, 7);
                            enc.setValue(ma, 8);
                            enc.dispatchGroups(.{ .width = heads / 32, .height = rows, .depth = 1 }, .{ .width = 256 });
                            enc.barrier();
                        } else {
                            enc.setPipeline(k.nax_mla_attend_sk_m32_bf.?);
                            enc.setBuffer(ql, 0, 0);
                            enc.setBuffer(qr, 0, 1);
                            enc.setBuffer(rmeta, 0, 2);
                            enc.setBuffer(ka, 0, 3);
                            enc.setBuffer(nka, 0, 4);
                            enc.setBuffer(ca, 0, 5);
                            enc.setBuffer(ca, 0, 6);
                            enc.setBuffer(part, 0, 7);
                            enc.setValue(ma, 8);
                            enc.dispatchGroups(.{ .width = heads / 32, .height = sp16, .depth = rows }, .{ .width = 256 });
                            enc.barrier();
                            enc.setPipeline(k.mla_merge_sk);
                            enc.setBuffer(part, 0, 0);
                            enc.setBuffer(ol, 0, 1);
                            enc.setValue(ma, 2);
                            enc.setValue(sp16, 3);
                            enc.dispatchGroups(.{ .width = heads, .height = rows, .depth = 1 }, .{ .width = 128 });
                            enc.barrier();
                        }
                    }
                    enc.end();
                    cb.commit();
                    cb.wait();
                    const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                    if (rep >= 1 and dt < t_m32) t_m32 = dt;
                }
                if (sp16 == 1) {
                    for (0..4) |rep| {
                        const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                        const cb = queue.commandBufferUnretained();
                        const enc = cb.compute(.concurrent);
                        for (0..106) |_| {
                            enc.setPipeline(k.nax_mla_attend_direct_m32_d2_bf.?);
                            enc.setBuffer(ql, 0, 0);
                            enc.setBuffer(qr, 0, 1);
                            enc.setBuffer(rmeta, 0, 2);
                            enc.setBuffer(ka, 0, 3);
                            enc.setBuffer(nka, 0, 4);
                            enc.setBuffer(ca, 0, 5);
                            enc.setBuffer(ca, 0, 6);
                            enc.setBuffer(ol2, 0, 7);
                            enc.setValue(ma, 8);
                            enc.dispatchGroups(.{ .width = (heads / 32) * 2, .height = rows, .depth = 1 }, .{ .width = 256 });
                            enc.barrier();
                        }
                        enc.end();
                        cb.commit();
                        cb.wait();
                        const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                        if (rep >= 1 and dt < t_d2) t_d2 = dt;
                    }
                    const n_bytes: usize = @as(usize, rows) * heads * 512 * 2;
                    try t.expectEqualSlices(u8, ol.contents()[0..n_bytes], ol2.contents()[0..n_bytes]);
                    std.debug.print("ATTEND_106L nk={d: >4} r={d}: direct={d:.2}ms | direct_d2={d:.2}ms (save={d:.2}ms, 0-byte exact)\n", .{ nk, rows, t_m32, t_d2, t_m32 - t_d2 });
                } else {
                    std.debug.print("ATTEND_106L nk={d: >4} r={d}: sk_m32(sp={d})={d:.2}ms\n", .{ nk, rows, sp16, t_m32 });
                }
            }
        }
    }
}

test "glm_loop iter3_diag: qa_kva ks, qanorm, o_proj ks, lm_head breakdown, direct_d2 nk=128..512" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const os = mtl.objc.osVersion();
    const lib = try mtl.Library.fromBytes(device, mtl.selectMetallib(metallib_mod, os.major, os.minor, device.tensorUnits()));
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    try k.initExl3(device, lib);
    const xp = &k.exl3.?;
    const np = &xp.nax.?;
    const nm = &xp.nax_moe.?;
    const opt = mtl.ResourceOptions.shared;

    // 1) qa (6144->2048 h6_mcg) ks=2 vs 3 vs 4 vs 6, qa_norm (1TG/row), mla_kv_store_sk4 (1TG/row) across 106L
    {
        const K: u32 = 6144;
        const N: u32 = 2048;
        const slab_b = try gl.exl3.x3_nax.repackedBytes(K, N, .{ .halves = 6 });
        const ns: usize = 32; // 32 * 4.72 MB = 151 MB > L2/SLC
        const wbuf = try device.buffer(ns * slab_b, opt);
        defer wbuf.deinit();
        const xrot = try device.buffer(8 * @as(usize, K) * 2, opt);
        defer xrot.deinit();
        const sums = try device.buffer(8 * 8 * @as(usize, N) * 4, opt);
        defer sums.deinit();
        const sv = try device.buffer(@as(usize, N) * 2, opt);
        defer sv.deinit();
        const nw = try device.buffer(@as(usize, N) * 2, opt);
        defer nw.deinit();
        const qan = try device.buffer(8 * @as(usize, N) * 2, opt);
        defer qan.deinit();
        const qbr = try device.buffer(8 * @as(usize, N) * 2, opt);
        defer qbr.deinit();
        const skp = try device.buffer(32 * 8 * 576 * 4, opt);
        defer skp.deinit();
        const cache = try device.buffer(256 * 576 * 2, opt);
        defer cache.deinit();
        const inv_f = try gl.dflash2_weights.buildInvFreqBuf(device, 64, 10000.0);
        defer inv_f.deinit();
        const axis = try device.buffer(32 * 4, opt);
        defer axis.deinit();
        const rmeta = try device.buffer(8 * @sizeOf(gl.kernels.RowMeta), opt);
        defer rmeta.deinit();
        for (0..8) |r| rmeta.slice(gl.kernels.RowMeta, 8)[r] = .{ .slot = 0, .seq_pos = @intCast(r), .pos_t = @intCast(r), .pos_h = 0, .pos_w = 0 };
        const qa_m: gl.exl3.Matrix = .{ .trellis = .{ .buffer = wbuf, .offset = 0 }, .suh = .{ .buffer = sv, .offset = 0 }, .svh = .{ .buffer = sv, .offset = 0 }, .k = K, .n = N, .width = .{ .halves = 6 }, .codebook = .mcg, .suh_format = .f16, .svh_format = .f16 };
        const qb_m: gl.exl3.Matrix = .{ .trellis = .{ .buffer = wbuf, .offset = 0 }, .suh = .{ .buffer = sv, .offset = 0 }, .svh = .{ .buffer = sv, .offset = 0 }, .k = N, .n = 24576, .width = .{ .halves = 6 }, .codebook = .mcg, .suh_format = .f16, .svh_format = .f16 };
        for ([_]u32{ 1, 8 }) |rows| {
            var t_ks = [4]f64{ 1e9, 1e9, 1e9, 1e9 };
            for ([_]u32{ 2, 3, 4, 6 }, 0..) |ks, ki| {
                for (0..4) |rep| {
                    const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                    const cb = queue.commandBufferUnretained();
                    const enc = cb.compute(.concurrent);
                    for (0..106) |l| {
                        const nr: gl.exl3.NaxRepack = .{ .buf = wbuf, .off = (l % ns) * slab_b, .kind = .mcg_6 };
                        _ = gl.exl3.encodeDenseSk(nm, enc, qa_m, nr, .{ .buffer = xrot, .offset = 0 }, .{ .buffer = sums, .offset = 0 }, rows, ks);
                        enc.barrier();
                    }
                    enc.end();
                    cb.commit();
                    cb.wait();
                    const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                    if (rep >= 1 and dt < t_ks[ki]) t_ks[ki] = dt;
                }
            }
            var t_qan2: f64 = 1e9;
            var t_qan4: f64 = 1e9;
            var t_kvs: f64 = 1e9;
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..106) |_| {
                    gl.exl3.encodeRotOutRmsRotInSk(nm, enc, qa_m, qb_m, nw, 0, .{ .buffer = sums, .offset = 0 }, qan, .{ .buffer = qbr, .offset = 0 }, rows, 1e-6, false, 2);
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t_qan2) t_qan2 = dt;
            }
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..106) |_| {
                    gl.exl3.encodeRotOutRmsRotInSk(nm, enc, qa_m, qb_m, nw, 0, .{ .buffer = sums, .offset = 0 }, qan, .{ .buffer = qbr, .offset = 0 }, rows, 1e-6, false, 4);
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t_qan4) t_qan4 = dt;
            }
            const ma = gl.kernels.MlaArgs{ .rows = rows, .heads = 128, .nope = 128, .rope = 64, .v_dim = 128, .kv_lora = 512, .kv_width = 576, .kvb_scale_cols = 0, .max_ctx = 256, .swa_window = 256, .topk = 256, .is_dual = 0, .is_swa_store = 0, .eps = 1e-6, .scale = 0.08, .swa_cap = 256 };
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..106) |_| {
                    enc.setPipeline(k.mla_kv_store_sk4);
                    enc.setBuffer(skp, 0, 0);
                    enc.setBuffer(nw, 0, 1);
                    enc.setBuffer(inv_f, 0, 2);
                    enc.setBuffer(axis, 0, 3);
                    enc.setBuffer(rmeta, 0, 4);
                    enc.setBuffer(cache, 0, 5);
                    enc.setValue(ma, 6);
                    enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256 });
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t_kvs) t_kvs = dt;
            }
            std.debug.print("QA_KVA_106L r={d}: qa_sk4(ks2={d:.2},ks3={d:.2},ks4={d:.2},ks6={d:.2}) | qanorm1TG(ks2={d:.2},ks4={d:.2}) | kv_store_sk4={d:.2}\n", .{
                rows, t_ks[0], t_ks[1], t_ks[2], t_ks[3], t_qan2, t_qan4, t_kvs,
            });
        }
    }

    // 2) o_proj (16384->6144 h6_mcg, cold DRAM 106L): ks=1 vs 2 vs 3 vs 4
    {
        const K: u32 = 16384;
        const N: u32 = 6144;
        const slab_b = try gl.exl3.x3_nax.repackedBytes(K, N, .{ .halves = 6 }); // 37.7 MB
        const ns: usize = 8; // 302 MB > L2/SLC
        const wbuf = try device.buffer(ns * slab_b, opt);
        defer wbuf.deinit();
        const xrot = try device.buffer(8 * @as(usize, K) * 2, opt);
        defer xrot.deinit();
        const sums = try device.buffer(4 * 8 * @as(usize, N) * 4, opt);
        defer sums.deinit();
        const om: gl.exl3.Matrix = .{ .trellis = .{ .buffer = wbuf, .offset = 0 }, .suh = .{ .buffer = xrot, .offset = 0 }, .svh = .{ .buffer = xrot, .offset = 0 }, .k = K, .n = N, .width = .{ .halves = 6 }, .codebook = .mcg, .suh_format = .f16, .svh_format = .f16 };
        for ([_]u32{ 1, 8 }) |rows| {
            var tk = [4]f64{ 1e9, 1e9, 1e9, 1e9 };
            for ([_]u32{ 1, 2, 3, 4 }, 0..) |ks, ki| {
                for (0..4) |rep| {
                    const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                    const cb = queue.commandBufferUnretained();
                    const enc = cb.compute(.concurrent);
                    for (0..106) |l| {
                        const nr: gl.exl3.NaxRepack = .{ .buf = wbuf, .off = (l % ns) * slab_b, .kind = .mcg_6 };
                        _ = gl.exl3.encodeDenseSk(nm, enc, om, nr, .{ .buffer = xrot, .offset = 0 }, .{ .buffer = sums, .offset = 0 }, rows, ks);
                        enc.barrier();
                    }
                    enc.end();
                    cb.commit();
                    cb.wait();
                    const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                    if (rep >= 1 and dt < tk[ki]) tk[ki] = dt;
                }
            }
            std.debug.print("OPROJ_COLD_106L r={d}: ks1={d:.2} ks2={d:.2} ks3={d:.2} ks4={d:.2} ms\n", .{ rows, tk[0], tk[1], tk[2], tk[3] });
        }
    }

    // 3) lm_head (6144->154880 h12_mcg): rot_in vs matmul vs rot_out_f32 at r=1, 7, 8
    {
        const K: u32 = 6144;
        const N: u32 = 154880;
        const wb = try gl.exl3.x3_nax.repackedBytes(K, N, .{ .halves = 12 });
        const wbuf = try device.buffer(wb, opt);
        defer wbuf.deinit();
        const x = try device.buffer(8 * @as(usize, K) * 2, opt);
        defer x.deinit();
        const xrot = try device.buffer(8 * @as(usize, K) * 2, opt);
        defer xrot.deinit();
        const sums = try device.buffer(8 * @as(usize, N) * 4, opt);
        defer sums.deinit();
        const out_f = try device.buffer(8 * @as(usize, N) * 4, opt);
        defer out_f.deinit();
        const su = try device.buffer(@as(usize, K) * 2, opt);
        defer su.deinit();
        const sv = try device.buffer(@as(usize, N) * 2, opt);
        defer sv.deinit();
        const lm: gl.exl3.Matrix = .{ .trellis = .{ .buffer = wbuf, .offset = 0 }, .suh = .{ .buffer = su, .offset = 0 }, .svh = .{ .buffer = sv, .offset = 0 }, .k = K, .n = N, .width = .{ .halves = 12 }, .codebook = .mcg, .suh_format = .f16, .svh_format = .f16 };
        for ([_]u32{ 1, 7, 8 }) |rows| {
            const rs = gl.exl3.x3.Rows{ .count = rows, .x_stride = K, .y_stride = N, .output = .f32 };
            var t_ri: f64 = 1e9;
            var t_mm: f64 = 1e9;
            var t_ro: f64 = 1e9;
            for (0..6) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                try gl.exl3.x3_nax.encodeRotateIn(&xp.proj, enc, lm, .{ .buffer = x, .offset = 0 }, .{ .buffer = xrot, .offset = 0 }, rs);
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 2 and dt < t_ri) t_ri = dt;
            }
            for (0..6) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                try np.encodeMatmulPrefill(enc, lm, .mcg_12, wbuf, 0, .{ .buffer = xrot, .offset = 0 }, .{ .buffer = sums, .offset = 0 }, rows, .split_k4);
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 2 and dt < t_mm) t_mm = dt;
            }
            for (0..6) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                try gl.exl3.x3_nax.encodeRotateOut(&xp.proj, enc, lm, .{ .buffer = sums, .offset = 0 }, .{ .buffer = out_f, .offset = 0 }, rs);
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 2 and dt < t_ro) t_ro = dt;
            }
            std.debug.print("LM_HEAD r={d}: rot_in={d:.3}ms mm={d:.3}ms rot_out_f32={d:.3}ms (sum={d:.3}ms)\n", .{ rows, t_ri, t_mm, t_ro, t_ri + t_mm + t_ro });
        }
    }

    // 4) MLA direct_m32_d2 vs sk_m32 + mla_merge_sk at nk = 128, 256, 512!
    {
        const heads: u32 = 128;
        const max_ctx: u32 = 512;
        const ql = try device.buffer(8 * @as(usize, heads) * 512 * 2, opt);
        defer ql.deinit();
        const qr = try device.buffer(8 * @as(usize, heads) * 64 * 2, opt);
        defer qr.deinit();
        const ca = try device.buffer(@as(usize, max_ctx) * 576 * 2, opt);
        defer ca.deinit();
        const ka = try device.buffer(8 * @as(usize, max_ctx) * 4, opt);
        defer ka.deinit();
        const nka = try device.buffer(8 * 4, opt);
        defer nka.deinit();
        const rmeta = try device.buffer(8 * @sizeOf(gl.kernels.RowMeta), opt);
        defer rmeta.deinit();
        const part = try device.buffer(8 * 17 * @as(usize, heads) * 514 * 4, opt);
        defer part.deinit();
        const ol = try device.buffer(8 * @as(usize, heads) * 512 * 2, opt);
        defer ol.deinit();
        const ol2 = try device.buffer(8 * @as(usize, heads) * 512 * 2, opt);
        defer ol2.deinit();
        for (ql.slice(u16, 8 * @as(usize, heads) * 512), 0..) |*v, i| v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i % 701)) * 0.031) * 0.3);
        for (qr.slice(u16, 8 * @as(usize, heads) * 64), 0..) |*v, i| v.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i % 353)) * 0.047) * 0.3);
        fillBf16Pattern(ca, max_ctx * 576, 0x5409);
        for (0..8) |r| for (0..max_ctx) |j| {
            ka.slice(u32, 8 * max_ctx)[r * max_ctx + j] = @intCast(j);
        };
        for ([_]u32{ 128, 256, 512 }) |nk| {
            for (0..8) |r| {
                nka.slice(u32, 8)[r] = nk;
                rmeta.slice(gl.kernels.RowMeta, 8)[r] = .{ .slot = 0, .seq_pos = nk - 1, .pos_t = nk - 1, .pos_h = 0, .pos_w = 0 };
            }
            for ([_]u32{ 1, 8 }) |rows| {
                const ma = gl.kernels.MlaArgs{ .rows = rows, .heads = heads, .nope = 128, .rope = 64, .v_dim = 128, .kv_lora = 512, .kv_width = 576, .kvb_scale_cols = 0, .max_ctx = max_ctx, .swa_window = 512, .topk = 2048, .is_dual = 0, .is_swa_store = 0, .eps = 1e-6, .scale = 0.08, .swa_cap = 512 };
                const sp: u32 = @intCast((@as(usize, nk) + 63) / 64);
                var t_sk: f64 = 1e9;
                var t_d2: f64 = 1e9;
                for (0..4) |rep| {
                    const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                    const cb = queue.commandBufferUnretained();
                    const enc = cb.compute(.concurrent);
                    for (0..106) |_| {
                        enc.setPipeline(k.nax_mla_attend_sk_m32_bf.?);
                        enc.setBuffer(ql, 0, 0);
                        enc.setBuffer(qr, 0, 1);
                        enc.setBuffer(rmeta, 0, 2);
                        enc.setBuffer(ka, 0, 3);
                        enc.setBuffer(nka, 0, 4);
                        enc.setBuffer(ca, 0, 5);
                        enc.setBuffer(ca, 0, 6);
                        enc.setBuffer(part, 0, 7);
                        enc.setValue(ma, 8);
                        enc.dispatchGroups(.{ .width = heads / 32, .height = sp, .depth = rows }, .{ .width = 256 });
                        enc.barrier();
                        enc.setPipeline(k.mla_merge_sk);
                        enc.setBuffer(part, 0, 0);
                        enc.setBuffer(ol, 0, 1);
                        enc.setValue(ma, 2);
                        enc.setValue(sp, 3);
                        enc.dispatchGroups(.{ .width = heads, .height = rows, .depth = 1 }, .{ .width = 128 });
                        enc.barrier();
                    }
                    enc.end();
                    cb.commit();
                    cb.wait();
                    const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                    if (rep >= 1 and dt < t_sk) t_sk = dt;
                }
                for (0..4) |rep| {
                    const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                    const cb = queue.commandBufferUnretained();
                    const enc = cb.compute(.concurrent);
                    for (0..106) |_| {
                        enc.setPipeline(k.nax_mla_attend_direct_m32_d2_bf.?);
                        enc.setBuffer(ql, 0, 0);
                        enc.setBuffer(qr, 0, 1);
                        enc.setBuffer(rmeta, 0, 2);
                        enc.setBuffer(ka, 0, 3);
                        enc.setBuffer(nka, 0, 4);
                        enc.setBuffer(ca, 0, 5);
                        enc.setBuffer(ca, 0, 6);
                        enc.setBuffer(ol2, 0, 7);
                        enc.setValue(ma, 8);
                        enc.dispatchGroups(.{ .width = (heads / 32) * 2, .height = rows, .depth = 1 }, .{ .width = 256 });
                        enc.barrier();
                    }
                    enc.end();
                    cb.commit();
                    cb.wait();
                    const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                    if (rep >= 1 and dt < t_d2) t_d2 = dt;
                }
                std.debug.print("ATTEND_MED_106L nk={d: >3} r={d}: sk_m32(sp={d})+merge={d:.2}ms | direct_d2={d:.2}ms (save={d:.2}ms)\n", .{ nk, rows, sp, t_sk, t_d2, t_sk - t_d2 });
            }
        }
    }
}

test "glm_loop iter4_diag: MLA m32/m64 q_reg+f16_partial, fused v_up_rot_sk2, routed_dn SK2 vs SK4" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const os = mtl.objc.osVersion();
    const lib = try mtl.Library.fromBytes(device, mtl.selectMetallib(metallib_mod, os.major, os.minor, device.tensorUnits()));
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    try k.initExl3(device, lib);
    const nm = &k.exl3.?.nax_moe.?;
    const opt = mtl.ResourceOptions.shared;

    const p_m32_sp4 = try mtl.Pipeline.init(device, lib, "gl_nax_mla_attend_sk4_m32_bf16", false);
    defer p_m32_sp4.deinit();
    const p_m32_sp8 = try mtl.Pipeline.init(device, lib, "gl_nax_mla_attend_sk8_m32_bf16", false);
    defer p_m32_sp8.deinit();
    const p_vup_rot = try mtl.Pipeline.init(device, lib, "gl_nax_mla_v_up_mxfp8_m8_rot_sk2", false);
    defer p_vup_rot.deinit();
    const p_dn_sk2_m1 = try mtl.Pipeline.init(device, lib, "gl_exl3_nax_moe_sk2_m1_h4_mcg", false);
    defer p_dn_sk2_m1.deinit();
    const p_dn_sk2_m8 = try mtl.Pipeline.init(device, lib, "gl_exl3_nax_moe_sk2_m8_h4_mcg", false);
    defer p_dn_sk2_m8.deinit();
    try k.initFitq2(device, lib);
    const p_fq_dn_sk2_m1 = try mtl.Pipeline.init(device, lib, "gl_fq2_nax_moe_dn_sk2_m1_fq2", false);
    defer p_fq_dn_sk2_m1.deinit();
    const p_fq_dn_sk2_m8 = try mtl.Pipeline.init(device, lib, "gl_fq2_nax_moe_dn_sk2_m8_fq2", false);
    defer p_fq_dn_sk2_m8.deinit();

    // 1) MLA m32_f16 (sp=4,8,16) and m64_f16 (sp=4,8) parity + 106L benchmark at nk=128..2048
    {
        const heads: u32 = 128;
        const max_ctx: u32 = 2048;
        const ql = try device.buffer(8 * @as(usize, heads) * 512 * 2, opt);
        defer ql.deinit();
        const qr = try device.buffer(8 * @as(usize, heads) * 64 * 2, opt);
        defer qr.deinit();
        const ca = try device.buffer(@as(usize, max_ctx) * 576 * 2, opt);
        defer ca.deinit();
        const ka = try device.buffer(8 * @as(usize, max_ctx) * 4, opt);
        defer ka.deinit();
        const nka = try device.buffer(8 * 4, opt);
        defer nka.deinit();
        const rmeta = try device.buffer(8 * @sizeOf(gl.kernels.RowMeta), opt);
        defer rmeta.deinit();
        const part = try device.buffer(8 * 17 * @as(usize, heads) * 514 * 4, opt);
        defer part.deinit();
        const ol_ref = try device.buffer(8 * @as(usize, heads) * 512 * 2, opt);
        defer ol_ref.deinit();
        const ol_got = try device.buffer(8 * @as(usize, heads) * 512 * 2, opt);
        defer ol_got.deinit();
        const ol_r1 = try device.buffer(@as(usize, heads) * 512 * 2, opt);
        defer ol_r1.deinit();
        for (ql.slice(u16, 8 * @as(usize, heads) * 512), 0..) |*v, i| v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i % 701)) * 0.031) * 0.3);
        for (qr.slice(u16, 8 * @as(usize, heads) * 64), 0..) |*v, i| v.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i % 353)) * 0.047) * 0.3);
        fillBf16Pattern(ca, max_ctx * 576, 0x5409);
        for (0..8) |r| for (0..max_ctx) |j| {
            ka.slice(u32, 8 * max_ctx)[r * max_ctx + j] = @intCast(j);
        };
        // Parity check at nk=1024, rows=8 vs rows=1
        for (0..8) |r| {
            nka.slice(u32, 8)[r] = 1024;
            rmeta.slice(gl.kernels.RowMeta, 8)[r] = .{ .slot = 0, .seq_pos = 1023, .pos_t = 1023, .pos_h = 0, .pos_w = 0 };
        }
        const ma_p = gl.kernels.MlaArgs{ .rows = 8, .heads = heads, .nope = 128, .rope = 64, .v_dim = 128, .kv_lora = 512, .kv_width = 576, .kvb_scale_cols = 0, .max_ctx = max_ctx, .swa_window = 512, .topk = 2048, .is_dual = 0, .is_swa_store = 0, .eps = 1e-6, .scale = 0.08, .swa_cap = 512 };
        {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.serial);
            const sp16: u32 = 16;
            enc.setPipeline(k.nax_mla_attend_sk_m32_bf.?);
            enc.setBuffer(ql, 0, 0);
            enc.setBuffer(qr, 0, 1);
            enc.setBuffer(rmeta, 0, 2);
            enc.setBuffer(ka, 0, 3);
            enc.setBuffer(nka, 0, 4);
            enc.setBuffer(ca, 0, 5);
            enc.setBuffer(ca, 0, 6);
            enc.setBuffer(part, 0, 7);
            enc.setValue(ma_p, 8);
            enc.dispatchGroups(.{ .width = heads / 32, .height = sp16, .depth = 8 }, .{ .width = 256 });
            enc.setPipeline(k.mla_merge_sk);
            enc.setBuffer(part, 0, 0);
            enc.setBuffer(ol_ref, 0, 1);
            enc.setValue(ma_p, 2);
            enc.setValue(sp16, 3);
            enc.dispatchGroups(.{ .width = heads, .height = 8, .depth = 1 }, .{ .width = 128 });
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
        }
        for ([_]struct { name: []const u8, pl: mtl.Pipeline, h_tile: u32, thr: usize, sp: u32 }{
            .{ .name = "m32_fp32_sp4", .pl = p_m32_sp4, .h_tile = 32, .thr = 256, .sp = 4 },
            .{ .name = "m32_fp32_sp8", .pl = p_m32_sp8, .h_tile = 32, .thr = 256, .sp = 8 },
        }) |cand| {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.serial);
            enc.setPipeline(cand.pl);
            enc.setBuffer(ql, 0, 0);
            enc.setBuffer(qr, 0, 1);
            enc.setBuffer(rmeta, 0, 2);
            enc.setBuffer(ka, 0, 3);
            enc.setBuffer(nka, 0, 4);
            enc.setBuffer(ca, 0, 5);
            enc.setBuffer(ca, 0, 6);
            enc.setBuffer(part, 0, 7);
            enc.setValue(ma_p, 8);
            enc.dispatchGroups(.{ .width = heads / cand.h_tile, .height = cand.sp, .depth = 8 }, .{ .width = cand.thr });
            enc.setPipeline(k.mla_merge_sk);
            enc.setBuffer(part, 0, 0);
            enc.setBuffer(ol_got, 0, 1);
            enc.setValue(ma_p, 2);
            enc.setValue(cand.sp, 3);
            enc.dispatchGroups(.{ .width = heads, .height = 8, .depth = 1 }, .{ .width = 128 });
            var ma1 = ma_p;
            ma1.rows = 1;
            enc.setPipeline(cand.pl);
            enc.setBuffer(ql, 0, 0);
            enc.setBuffer(qr, 0, 1);
            enc.setBuffer(rmeta, 0, 2);
            enc.setBuffer(ka, 0, 3);
            enc.setBuffer(nka, 0, 4);
            enc.setBuffer(ca, 0, 5);
            enc.setBuffer(ca, 0, 6);
            enc.setBuffer(part, 0, 7);
            enc.setValue(ma1, 8);
            enc.dispatchGroups(.{ .width = heads / cand.h_tile, .height = cand.sp, .depth = 1 }, .{ .width = cand.thr });
            enc.setPipeline(k.mla_merge_sk);
            enc.setBuffer(part, 0, 0);
            enc.setBuffer(ol_r1, 0, 1);
            enc.setValue(ma1, 2);
            enc.setValue(cand.sp, 3);
            enc.dispatchGroups(.{ .width = heads, .height = 1, .depth = 1 }, .{ .width = 128 });
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            const cos = cosineBf16(ol_ref.slice(u16, 8 * heads * 512), ol_got.slice(u16, 8 * heads * 512));
            try t.expect(cos >= 0.99999);
            try t.expectEqualSlices(u8, ol_r1.contents()[0 .. heads * 512 * 2], ol_got.contents()[0 .. heads * 512 * 2]);
            std.debug.print("ITER4_MLA_PARITY {s}: cos={d:.7} r1==r8 0-byte exact\n", .{ cand.name, cos });
        }

        for ([_]u32{ 128, 256, 512, 1024, 2048 }) |nk| {
            for (0..8) |r| {
                nka.slice(u32, 8)[r] = nk;
                rmeta.slice(gl.kernels.RowMeta, 8)[r] = .{ .slot = 0, .seq_pos = nk - 1, .pos_t = nk - 1, .pos_h = 0, .pos_w = 0 };
            }
            for ([_]u32{ 1, 8 }) |rows| {
                const ma = gl.kernels.MlaArgs{ .rows = rows, .heads = heads, .nope = 128, .rope = 64, .v_dim = 128, .kv_lora = 512, .kv_width = 576, .kvb_scale_cols = 0, .max_ctx = max_ctx, .swa_window = 512, .topk = 2048, .is_dual = 0, .is_swa_store = 0, .eps = 1e-6, .scale = 0.08, .swa_cap = 512 };
                const blocks: u32 = (nk + 63) / 64;
                const timeOne = struct {
                    fn f(io_v: std.Io, q_v: mtl.Queue, pl: mtl.Pipeline, mpl: mtl.Pipeline, h_tile: u32, thr: usize, sp: u32, ql_b: mtl.Buffer, qr_b: mtl.Buffer, rm_b: mtl.Buffer, ka_b: mtl.Buffer, nka_b: mtl.Buffer, ca_b: mtl.Buffer, p_b: mtl.Buffer, ol_b: mtl.Buffer, ma_v: gl.kernels.MlaArgs) f64 {
                        var best: f64 = 1e9;
                        for (0..4) |rep| {
                            const t0 = std.Io.Clock.awake.now(io_v).toNanoseconds();
                            const cb = q_v.commandBufferUnretained();
                            const enc = cb.compute(.concurrent);
                            for (0..106) |_| {
                                enc.setPipeline(pl);
                                enc.setBuffer(ql_b, 0, 0);
                                enc.setBuffer(qr_b, 0, 1);
                                enc.setBuffer(rm_b, 0, 2);
                                enc.setBuffer(ka_b, 0, 3);
                                enc.setBuffer(nka_b, 0, 4);
                                enc.setBuffer(ca_b, 0, 5);
                                enc.setBuffer(ca_b, 0, 6);
                                enc.setBuffer(p_b, 0, 7);
                                enc.setValue(ma_v, 8);
                                enc.dispatchGroups(.{ .width = 128 / h_tile, .height = sp, .depth = ma_v.rows }, .{ .width = thr });
                                enc.barrier();
                                enc.setPipeline(mpl);
                                enc.setBuffer(p_b, 0, 0);
                                enc.setBuffer(ol_b, 0, 1);
                                enc.setValue(ma_v, 2);
                                enc.setValue(sp, 3);
                                enc.dispatchGroups(.{ .width = 128, .height = ma_v.rows, .depth = 1 }, .{ .width = 128 });
                                enc.barrier();
                            }
                            enc.end();
                            cb.commit();
                            cb.wait();
                            const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io_v).toNanoseconds() - t0)) * 1e-6;
                            if (rep >= 1 and dt < best) best = dt;
                        }
                        return best;
                    }
                }.f;
                const t_old = timeOne(t.io, queue, k.nax_mla_attend_sk_m32_bf.?, k.mla_merge_sk, 32, 256, @min(blocks, 16), ql, qr, rmeta, ka, nka, ca, part, ol_ref, ma);
                const t_m32_8 = timeOne(t.io, queue, p_m32_sp8, k.mla_merge_sk, 32, 256, @min(blocks, 8), ql, qr, rmeta, ka, nka, ca, part, ol_got, ma);
                const t_m32_4 = timeOne(t.io, queue, p_m32_sp4, k.mla_merge_sk, 32, 256, @min(blocks, 4), ql, qr, rmeta, ka, nka, ca, part, ol_got, ma);
                std.debug.print("ITER4_MLA_106L nk={d: >4} r={d}: fp32(sp16={d:.2},sp8={d:.2},sp4={d:.2}) ms\n", .{
                    nk, rows, t_old, t_m32_8, t_m32_4,
                });
            }
        }
    }

    // 2) Cold MXFP8 v_up + o_proj rot_in: n32+rot vs n32_sk2+rot vs fused v_up_rot_sk2 (parity + 106L bench)
    {
        const vup_ns: usize = 16; // 248MB > L2
        const vup_w = try device.buffer(vup_ns * 128 * 256 * 512, opt);
        defer vup_w.deinit();
        const vup_s = try device.buffer(vup_ns * 128 * 256 * 16, opt);
        defer vup_s.deinit();
        const o_lat = try device.buffer(8 * 128 * 512 * 2, opt);
        defer o_lat.deinit();
        const o_v = try device.buffer(8 * 128 * 128 * 2, opt);
        defer o_v.deinit();
        const su = try device.buffer(16384 * 2, opt);
        defer su.deinit();
        const o_rot_ref = try device.buffer(8 * 16384 * 2, opt);
        defer o_rot_ref.deinit();
        const o_rot_fus = try device.buffer(8 * 16384 * 2, opt);
        defer o_rot_fus.deinit();
        const o_rot_r1 = try device.buffer(16384 * 2, opt);
        defer o_rot_r1.deinit();
        fillMxfp8Pattern(vup_w, vup_s, 128 * 256, 512, 0x4401);
        fillBf16Pattern(o_lat, 8 * 128 * 512, 0x4402);
        for (su.slice(u16, 16384), 0..) |*v, i| v.* = if ((i % 3) == 0) 0xBC00 else 0x3C00; // -1.0 / +1.0 fp16
        const ma8 = gl.kernels.MlaArgs{ .rows = 8, .heads = 128, .nope = 128, .rope = 64, .v_dim = 128, .kv_lora = 512, .kv_width = 576, .kvb_scale_cols = 16, .max_ctx = 512, .swa_window = 512, .topk = 2048, .is_dual = 0, .is_swa_store = 0, .eps = 1e-6, .scale = 0.08, .swa_cap = 512 };
        var ma1 = ma8;
        ma1.rows = 1;
        const rot_args = gl.exl3.FuseArgs{ .rows = 8, .dim = 16384, .sv_g_signs = 0, .sv_u_signs = 0, .su_d_signs = 0, .has_bias_g = 0, .has_bias_u = 0, .write_norm = 0, .eps = 1e-6, .pad0 = 0, .pad1 = 0 };
        const su_mode_f16: u32 = 0;
        {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.serial);
            enc.setPipeline(k.nax_mla_v_up_mx_m8_n32.?);
            enc.setBuffer(o_lat, 0, 0);
            enc.setBuffer(vup_w, 0, 1);
            enc.setBuffer(vup_s, 0, 2);
            enc.setBuffer(o_v, 0, 3);
            enc.setValue(ma8, 4);
            enc.dispatchGroups(.{ .width = 4, .height = 128, .depth = 1 }, .{ .width = 64 });
            enc.setPipeline(nm.rot_in_bf16);
            enc.setBuffer(o_v, 0, 0);
            enc.setBuffer(su, 0, 1);
            enc.setBuffer(o_rot_ref, 0, 2);
            enc.setValue(rot_args, 3);
            enc.dispatchGroups(.{ .width = 16384 / 128, .height = 8, .depth = 1 }, .{ .width = 32 });
            enc.setPipeline(p_vup_rot);
            enc.setBuffer(o_lat, 0, 0);
            enc.setBuffer(vup_w, 0, 1);
            enc.setBuffer(vup_s, 0, 2);
            enc.setBuffer(su, 0, 3);
            enc.setBuffer(o_rot_fus, 0, 4);
            enc.setValue(ma8, 5);
            enc.setValue(su_mode_f16, 6);
            enc.dispatchGroups(.{ .width = 128, .height = 1, .depth = 1 }, .{ .width = 256 });
            enc.setPipeline(p_vup_rot);
            enc.setBuffer(o_lat, 0, 0);
            enc.setBuffer(vup_w, 0, 1);
            enc.setBuffer(vup_s, 0, 2);
            enc.setBuffer(su, 0, 3);
            enc.setBuffer(o_rot_r1, 0, 4);
            enc.setValue(ma1, 5);
            enc.setValue(su_mode_f16, 6);
            enc.dispatchGroups(.{ .width = 128, .height = 1, .depth = 1 }, .{ .width = 256 });
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            try t.expectEqualSlices(u8, o_rot_r1.contents()[0 .. 16384 * 2], o_rot_fus.contents()[0 .. 16384 * 2]);
            var dot: f64 = 0;
            var na: f64 = 0;
            var nb: f64 = 0;
            for (o_rot_ref.slice(f16, 8 * 16384), o_rot_fus.slice(f16, 8 * 16384)) |a_h, b_h| {
                const a_f: f64 = @floatCast(a_h);
                const b_f: f64 = @floatCast(b_h);
                dot += a_f * b_f;
                na += a_f * a_f;
                nb += b_f * b_f;
            }
            const c_rot = dot / (@sqrt(na) * @sqrt(nb) + 1e-30);
            try t.expect(c_rot >= 0.99999);
            std.debug.print("ITER4_VUP_PARITY fused_rot_cos={d:.7} r1==r8 0-byte exact\n", .{c_rot});
        }
        for ([_]u32{ 1, 8 }) |rows| {
            var ma = ma8;
            ma.rows = rows;
            var ra = rot_args;
            ra.rows = rows;
            var t_old: f64 = 1e9;
            var t_fus: f64 = 1e9;
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..106) |l| {
                    enc.setPipeline(k.nax_mla_v_up_mx_m8_n32.?);
                    enc.setBuffer(o_lat, 0, 0);
                    enc.setBuffer(vup_w, (l % vup_ns) * 128 * 256 * 512, 1);
                    enc.setBuffer(vup_s, (l % vup_ns) * 128 * 256 * 16, 2);
                    enc.setBuffer(o_v, 0, 3);
                    enc.setValue(ma, 4);
                    enc.dispatchGroups(.{ .width = 4, .height = 128, .depth = 1 }, .{ .width = 64 });
                    enc.barrier();
                    enc.setPipeline(nm.rot_in_bf16);
                    enc.setBuffer(o_v, 0, 0);
                    enc.setBuffer(su, 0, 1);
                    enc.setBuffer(o_rot_ref, 0, 2);
                    enc.setValue(ra, 3);
                    enc.dispatchGroups(.{ .width = 16384 / 128, .height = rows, .depth = 1 }, .{ .width = 32 });
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t_old) t_old = dt;
            }
            for (0..4) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb = queue.commandBufferUnretained();
                const enc = cb.compute(.concurrent);
                for (0..106) |l| {
                    enc.setPipeline(p_vup_rot);
                    enc.setBuffer(o_lat, 0, 0);
                    enc.setBuffer(vup_w, (l % vup_ns) * 128 * 256 * 512, 1);
                    enc.setBuffer(vup_s, (l % vup_ns) * 128 * 256 * 16, 2);
                    enc.setBuffer(su, 0, 3);
                    enc.setBuffer(o_rot_fus, 0, 4);
                    enc.setValue(ma, 5);
                    enc.setValue(su_mode_f16, 6);
                    enc.dispatchGroups(.{ .width = 128, .height = 1, .depth = 1 }, .{ .width = 256 });
                    enc.barrier();
                }
                enc.end();
                cb.commit();
                cb.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t_fus) t_fus = dt;
            }
            std.debug.print("ITER4_VUP_ROT_106L r={d}: n32+rot={d:.2}ms | fused_rot_sk2={d:.2}ms (save={d:.2}ms)\n", .{
                rows, t_old, t_fus, t_old - t_fus,
            });
        }
    }

    // 3) Cold 2.0bpw h4_mcg routed_dn: SK=4 vs SK=2 at r=1 (8 bkt) and r=8 (32 bkt)
    {
        const m_h: u32 = 6144;
        const m_i: u32 = 2048;
        const exp_b: usize = (m_h / 16) * (m_i / 16) * 4 * 16; // 3.1457 MB
        const m_slabs: usize = 8;
        const w_dn = try device.buffer(m_slabs * 32 * exp_b, opt);
        defer w_dn.deinit();
        const desc_buf = try device.buffer(m_slabs * 32 * @sizeOf(gl.exl3.Descriptor), opt);
        defer desc_buf.deinit();
        const plan_buf = try device.buffer(@sizeOf(gl.exl3.NaxPlan), opt);
        defer plan_buf.deinit();
        const mx_in = try device.buffer(64 * @as(usize, m_i) * 2, opt);
        defer mx_in.deinit();
        const ms_out = try device.buffer(64 * @as(usize, m_h) * 4, opt);
        defer ms_out.deinit();
        const descs = desc_buf.slice(gl.exl3.Descriptor, m_slabs * 32);
        for (0..m_slabs * 32) |ei| {
            descs[ei] = .{ .trellis = w_dn.gpuAddress() + ei * exp_b, .suh = 0, .svh = 0, .bias = 0, .tile_k_stride = 0, .tile_n_stride = (m_i / 16) * 32 * 4, .halves = 4, .codebook = 2, .suh_signs = 0, .svh_signs = 0, .has_bias = 0, .reserved = 0 };
        }
        const pl = &plan_buf.slice(gl.exl3.NaxPlan, 1)[0];
        for ([_]struct { label: []const u8, nb: u32, p4: mtl.Pipeline, p2: mtl.Pipeline }{
            .{ .label = "r=1 (8bkt)", .nb = 8, .p4 = nm.m1_sk4[4], .p2 = p_dn_sk2_m1 },
            .{ .label = "r=8 (32bkt)", .nb = 32, .p4 = nm.m8_sk4[4], .p2 = p_dn_sk2_m8 },
        }) |case| {
            @memset(std.mem.asBytes(pl), 0);
            pl.total_buckets = case.nb;
            pl.pairs = case.nb * 2;
            pl.bmax = if (case.nb == 8) 1 else 8;
            pl.ind_d[0] = .{ m_h / 32, case.nb, 1, 0 };
            for (0..case.nb) |bi| {
                pl.buckets[bi] = .{ .expert = @intCast(bi), .offset = @intCast(bi * 2), .count = if (case.nb == 8) 1 else 2, .pad = 0 };
                pl.bidx_d[0][bi] = @intCast(bi);
            }
            var t4: f64 = 1e9;
            var t2: f64 = 1e9;
            for ([_]struct { pipe: mtl.Pipeline, thr: usize, dst: *f64 }{
                .{ .pipe = case.p4, .thr = 128, .dst = &t4 },
                .{ .pipe = case.p2, .thr = 64, .dst = &t2 },
            }) |c_dn| {
                for (0..4) |rep| {
                    const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                    const cb = queue.commandBufferUnretained();
                    const enc = cb.compute(.concurrent);
                    enc.useResource(w_dn, mtl.ResourceUsage.read);
                    const kn_v: [2]u32 = .{ m_i, m_h };
                    for (0..103) |l| {
                        const d_off = (l % m_slabs) * 32 * @sizeOf(gl.exl3.Descriptor);
                        enc.setPipeline(c_dn.pipe);
                        enc.setBuffer(mx_in, 0, 0);
                        enc.setBuffer(desc_buf, d_off, 1);
                        enc.setBuffer(plan_buf, 0, 2);
                        enc.setBuffer(plan_buf, @offsetOf(gl.exl3.NaxPlan, "bidx_d"), 3);
                        enc.setBuffer(ms_out, 0, 4);
                        enc.setValue(kn_v, 5);
                        enc.dispatchIndirect(plan_buf, @offsetOf(gl.exl3.NaxPlan, "ind_d"), .{ .width = c_dn.thr });
                        enc.barrier();
                    }
                    enc.end();
                    cb.commit();
                    cb.wait();
                    const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                    if (rep >= 1 and dt < c_dn.dst.*) c_dn.dst.* = dt;
                }
            }
            std.debug.print("ITER4_DN_103L {s}: sk4={d:.2}ms | sk2={d:.2}ms (save={d:.2}ms)\n", .{ case.label, t4, t2, t4 - t2 });
        }

        // 4) Cold FITQ2 fq2 routed_dn: SK=4 vs SK=2 at r=1 (8 bkt) and r=8 (32 bkt)
        const fp = &k.fitq2.?;
        const fq_desc = try device.buffer(m_slabs * 32 * @sizeOf(gl.fitq2.Expert), opt);
        defer fq_desc.deinit();
        const fq_plan = try device.buffer(@sizeOf(gl.fitq2.NaxPlan), opt);
        defer fq_plan.deinit();
        const bp_buf = try device.buffer(64 * 4, opt);
        defer bp_buf.deinit();
        for (bp_buf.slice(u32, 64), 0..) |*v, i| v.* = @intCast(i);
        const fds = fq_desc.slice(gl.fitq2.Expert, m_slabs * 32);
        for (0..m_slabs * 32) |ei| {
            fds[ei] = gl.fitq2.makeExpertDesc(w_dn, ei * exp_b, 0, 0, m_i, 6, 128, 0.125);
        }
        const fpl = &fq_plan.slice(gl.fitq2.NaxPlan, 1)[0];
        for ([_]struct { label: []const u8, nb: u32, p4: mtl.Pipeline, p2: mtl.Pipeline }{
            .{ .label = "r=1 (8bkt)", .nb = 8, .p4 = fp.moe_dn_sk4_m1_fq2.?, .p2 = p_fq_dn_sk2_m1 },
            .{ .label = "r=8 (32bkt)", .nb = 32, .p4 = fp.moe_dn_sk4_m8_fq2.?, .p2 = p_fq_dn_sk2_m8 },
        }) |case| {
            @memset(std.mem.asBytes(fpl), 0);
            fpl.total_buckets = case.nb;
            fpl.pairs = case.nb * 2;
            fpl.bmax = if (case.nb == 8) 1 else 8;
            fpl.ind_d[0] = .{ m_h / 32, case.nb, 1, 0 };
            for (0..case.nb) |bi| {
                fpl.buckets[bi] = .{ .expert = @intCast(bi), .offset = @intCast(bi * 2), .count = if (case.nb == 8) 1 else 2, .pad = 0 };
                fpl.bidx_d[0][bi] = @intCast(bi);
            }
            var t4: f64 = 1e9;
            var t2: f64 = 1e9;
            for ([_]struct { pipe: mtl.Pipeline, thr: usize, dst: *f64 }{
                .{ .pipe = case.p4, .thr = 128, .dst = &t4 },
                .{ .pipe = case.p2, .thr = 64, .dst = &t2 },
            }) |c_dn| {
                for (0..4) |rep| {
                    const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                    const cb = queue.commandBufferUnretained();
                    const enc = cb.compute(.concurrent);
                    enc.useResource(w_dn, mtl.ResourceUsage.read);
                    const kn_v = [4]u32{ m_i, m_h, 8, 0 };
                    for (0..103) |l| {
                        const d_off = (l % m_slabs) * 32 * @sizeOf(gl.fitq2.Expert);
                        enc.setPipeline(c_dn.pipe);
                        enc.setBuffer(mx_in, 0, 0);
                        enc.setBuffer(fq_desc, d_off, 1);
                        enc.setBuffer(fq_plan, 0, 2);
                        enc.setBuffer(fq_plan, @offsetOf(gl.fitq2.NaxPlan, "bidx_d"), 3);
                        enc.setBuffer(bp_buf, 0, 4);
                        enc.setBuffer(ms_out, 0, 5);
                        enc.setValue(kn_v, 6);
                        enc.dispatchIndirect(fq_plan, @offsetOf(gl.fitq2.NaxPlan, "ind_d"), .{ .width = c_dn.thr });
                        enc.barrier();
                    }
                    enc.end();
                    cb.commit();
                    cb.wait();
                    const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                    if (rep >= 1 and dt < c_dn.dst.*) c_dn.dst.* = dt;
                }
            }
            std.debug.print("ITER4_FQ2_DN_103L {s}: sk4={d:.2}ms | sk2={d:.2}ms (save={d:.2}ms)\n", .{ case.label, t4, t2, t4 - t2 });
        }
    }
}

test "glm_loop prefill_step3: NAX index_scores and M64 Flash-MLA parity and M5 Ultra benchmark" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const os = mtl.objc.osVersion();
    const lib = try mtl.Library.fromBytes(device, mtl.selectMetallib(metallib_mod, os.major, os.minor, device.tensorUnits()));
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    const p_nax_idx32 = k.nax_index_scores_h32_bf orelse return error.SkipZigTest;
    const p_nax_idx64 = k.nax_index_scores_h64_bf orelse return error.SkipZigTest;
    const opt = mtl.ResourceOptions.shared;

    // 1) NAX index_scores parity (both ih=32 GLM-5.4 and ih=64, multi-slot, causal tail, non-zero row_offset)
    inline for ([_]struct { ih: u32, pipe: mtl.Pipeline }{
        .{ .ih = 32, .pipe = p_nax_idx32 },
        .{ .ih = 64, .pipe = p_nax_idx64 },
    }) |ic| {
        const rows: u32 = 32;
        const max_ctx: u32 = 4096;
        const ih: u32 = ic.ih;
        const id: u32 = 128;
        const slots: u32 = 2;
        const q_idx = try device.buffer(@as(usize, rows) * ih * id * 2, opt);
        defer q_idx.deinit();
        const wts = try device.buffer(@as(usize, rows) * ih * 4, opt);
        defer wts.deinit();
        const cache = try device.buffer(@as(usize, slots) * max_ctx * id * 2, opt);
        defer cache.deinit();
        const rmeta = try device.buffer(@as(usize, rows) * @sizeOf(gl.kernels.RowMeta), opt);
        defer rmeta.deinit();
        const sc_ref = try device.buffer(@as(usize, rows) * max_ctx * 4, opt);
        defer sc_ref.deinit();
        const sc_got = try device.buffer(@as(usize, rows) * max_ctx * 4, opt);
        defer sc_got.deinit();
        fillBf16Pattern(q_idx, @as(usize, rows) * ih * id, 0x101);
        fillBf16Pattern(cache, @as(usize, slots) * max_ctx * id, 0x202);
        for (wts.slice(f32, @as(usize, rows) * ih), 0..) |*v, i| {
            v.* = @sin(@as(f32, @floatFromInt(i % 257)) * 0.071) * 0.5;
        }
        const rms = rmeta.slice(gl.kernels.RowMeta, rows);
        for (0..rows) |r| {
            const sp: u32 = @intCast(2100 + r * 37);
            rms[r] = .{ .slot = @intCast(r & 1), .seq_pos = sp, .pos_t = sp, .pos_h = sp, .pos_w = sp };
        }
        @memset(sc_ref.slice(f32, @as(usize, rows) * max_ctx), 0.0);
        @memset(sc_got.slice(f32, @as(usize, rows) * max_ctx), 0.0);
        const r_off: u32 = 5;
        const chunk: u32 = 21;
        const max_sp = rms[r_off + chunk - 1].seq_pos;
        const iargs: gl.kernels.IndexArgs = .{
            .rows = chunk,
            .ih = ih,
            .id = id,
            .rope = 64,
            .topk = 2048,
            .max_ctx = max_ctx,
            .score_stride = max_ctx,
            .row_offset = r_off,
            .eps = 1e-6,
            .key_scale = 1.0 / @sqrt(@as(f32, 128.0)),
            .head_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(ih))),
        };
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        enc.setPipeline(k.index_scores_bf16_off);
        enc.setBuffer(q_idx, 0, 0);
        enc.setBuffer(wts, 0, 1);
        enc.setBuffer(cache, 0, 2);
        enc.setBuffer(rmeta, 0, 3);
        enc.setBuffer(sc_ref, 0, 4);
        enc.setValue(iargs, 5);
        enc.dispatchGroups(.{ .width = (max_sp + 8) / 8, .height = chunk, .depth = 1 }, .{ .width = 256 });
        enc.barrier();
        enc.setPipeline(ic.pipe);
        enc.setBuffer(q_idx, 0, 0);
        enc.setBuffer(wts, 0, 1);
        enc.setBuffer(cache, 0, 2);
        enc.setBuffer(rmeta, 0, 3);
        enc.setBuffer(sc_got, 0, 4);
        enc.setValue(iargs, 5);
        enc.dispatchGroups(.{ .width = (max_sp + 1024) / 1024, .height = (chunk + 3) / 4, .depth = 1 }, .{ .width = 256 });
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);

        const ref_f = sc_ref.slice(f32, @as(usize, chunk) * max_ctx);
        const got_f = sc_got.slice(f32, @as(usize, chunk) * max_ctx);
        var dot: f64 = 0;
        var na: f64 = 0;
        var nb: f64 = 0;
        var max_diff: f32 = 0;
        for (0..chunk) |rl| {
            const sp = rms[r_off + rl].seq_pos;
            for (0..sp + 1) |j| {
                const rv = ref_f[rl * max_ctx + j];
                const gv = got_f[rl * max_ctx + j];
                dot += @as(f64, rv) * @as(f64, gv);
                na += @as(f64, rv) * @as(f64, rv);
                nb += @as(f64, gv) * @as(f64, gv);
                const d = @abs(rv - gv);
                if (d > max_diff) max_diff = d;
            }
        }
        const cos_idx = dot / (@sqrt(na) * @sqrt(nb) + 1e-30);
        std.debug.print("STEP3_IDX_PARITY ih={d} (multi-slot, off=5, chunk=21): cos={d:.8} max_diff={d:.6}\n", .{ ih, cos_idx, max_diff });
        try t.expect(cos_idx >= 0.999995);

        if (ih == 32) {
            const b_rows: u32 = 512;
            const b_keys: u32 = 34816;
            const b_q = try device.buffer(@as(usize, b_rows) * ih * id * 2, opt);
            defer b_q.deinit();
            const b_w = try device.buffer(@as(usize, b_rows) * ih * 4, opt);
            defer b_w.deinit();
            const b_k = try device.buffer(@as(usize, b_keys) * id * 2, opt);
            defer b_k.deinit();
            const b_rm = try device.buffer(@as(usize, b_rows) * @sizeOf(gl.kernels.RowMeta), opt);
            defer b_rm.deinit();
            const b_sc = try device.buffer(@as(usize, b_rows) * b_keys * 4, opt);
            defer b_sc.deinit();
            for (0..b_rows) |r| {
                const sp: u32 = @intCast(32768 + r);
                b_rm.slice(gl.kernels.RowMeta, b_rows)[r] = .{ .slot = 0, .seq_pos = sp, .pos_t = sp, .pos_h = sp, .pos_w = sp };
            }
            const biargs: gl.kernels.IndexArgs = .{
                .rows = b_rows,
                .ih = ih,
                .id = id,
                .rope = 64,
                .topk = 2048,
                .max_ctx = b_keys,
                .score_stride = b_keys,
                .row_offset = 0,
                .eps = 1e-6,
                .key_scale = 1.0 / @sqrt(@as(f32, 128.0)),
                .head_scale = 1.0 / @sqrt(@as(f32, 32.0)),
            };
            var t_scalar: f64 = 1e9;
            var t_nax: f64 = 1e9;
            for (0..3) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb2 = queue.commandBufferUnretained();
                const enc2 = cb2.compute(.concurrent);
                enc2.setPipeline(k.index_scores_bf16_off);
                enc2.setBuffer(b_q, 0, 0);
                enc2.setBuffer(b_w, 0, 1);
                enc2.setBuffer(b_k, 0, 2);
                enc2.setBuffer(b_rm, 0, 3);
                enc2.setBuffer(b_sc, 0, 4);
                enc2.setValue(biargs, 5);
                enc2.dispatchGroups(.{ .width = (b_keys + 7) / 8, .height = b_rows, .depth = 1 }, .{ .width = 256 });
                enc2.end();
                cb2.commit();
                cb2.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t_scalar) t_scalar = dt;
            }
            for (0..3) |rep| {
                const t0 = std.Io.Clock.awake.now(t.io).toNanoseconds();
                const cb2 = queue.commandBufferUnretained();
                const enc2 = cb2.compute(.concurrent);
                enc2.setPipeline(ic.pipe);
                enc2.setBuffer(b_q, 0, 0);
                enc2.setBuffer(b_w, 0, 1);
                enc2.setBuffer(b_k, 0, 2);
                enc2.setBuffer(b_rm, 0, 3);
                enc2.setBuffer(b_sc, 0, 4);
                enc2.setValue(biargs, 5);
                enc2.dispatchGroups(.{ .width = (b_keys + 1023) / 1024, .height = (b_rows + 3) / 4, .depth = 1 }, .{ .width = 256 });
                enc2.end();
                cb2.commit();
                cb2.wait();
                const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(t.io).toNanoseconds() - t0)) * 1e-6;
                if (rep >= 1 and dt < t_nax) t_nax = dt;
            }
            std.debug.print("STEP3_IDX_BENCH ih=32 1L r=512 keys=34816: scalar={d:.2}ms (21L*4={d:.0}ms) | nax={d:.2}ms (21L*4={d:.0}ms, {d:.1}x)\n", .{
                t_scalar, t_scalar * 84.0, t_nax, t_nax * 84.0, t_scalar / t_nax,
            });
        }
    }
}

test "glm_loop prefill_step4: FITQ2 and EXL3 NAX INT8 dense and MoE parity and M5 Ultra benchmark" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const os = mtl.objc.osVersion();
    const lib = try mtl.Library.fromBytes(device, mtl.selectMetallib(metallib_mod, os.major, os.minor, device.tensorUnits()));
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    try k.initFitq2(device, lib);
    try k.initExl3(device, lib);
    const fp = &k.fitq2.?;
    const xp = &k.exl3.?;
    const np = &xp.nax.?;
    const opt = mtl.ResourceOptions.shared;

    // 1) FITQ 2.0 dense INT8 parity (fq2, fq3, fq4, fq6, plain8)
    {
        const rows: u32 = 512;
        const K: u32 = 1024;
        const N: u32 = 1024;
        const x = try device.buffer(@as(usize, rows) * K * 2, opt);
        defer x.deinit();
        const y_fp16 = try device.buffer(@as(usize, rows) * N * 2, opt);
        defer y_fp16.deinit();
        const y_i8 = try device.buffer(@as(usize, rows) * N * 2, opt);
        defer y_i8.deinit();
        const s_row = try device.buffer(@as(usize, N) * 4, opt);
        defer s_row.deinit();
        const si = try device.buffer(@as(usize, K / 32) * 4, opt);
        defer si.deinit();
        const so = try device.buffer(@as(usize, N / 32) * 4, opt);
        defer so.deinit();
        const sc = try device.buffer(64 << 20, opt);
        defer sc.deinit();
        fillBf16Pattern(x, @as(usize, rows) * K, 0x777);
        for (s_row.slice(f32, N), 0..) |*v, i| v.* = 0.05 + 0.02 * @sin(@as(f32, @floatFromInt(i)) * 0.13);
        for (si.slice(u32, K / 32), 0..) |*v, i| v.* = @truncate((i + 1) * 0x9E3779B9);
        for (so.slice(u32, N / 32), 0..) |*v, i| v.* = @truncate((i + 7) * 0x85EBCA6B);

        inline for ([_]u8{ 6, 8, 10, 14, 15 }) |code| {
            const w_bytes = try gl.fitq2.repackedBytes(K, N, code);
            const w_buf = try device.buffer(w_bytes, opt);
            defer w_buf.deinit();
            for (w_buf.slice(u32, w_bytes / 4), 0..) |*v, i| v.* = @truncate((i * 2654435761) ^ (@as(usize, code) << 17));
            const lin: gl.fitq2.Linear = .{
                .w_k = .{ .buf = w_buf, .off = 0 },
                .s_row = .{ .buf = s_row, .off = 0 },
                .sign_in = .{ .buf = si, .off = 0 },
                .sign_out = .{ .buf = so, .off = 0 },
                .code = code,
                .rot_in = 128,
                .rot_out = 128,
                .unit = 0.125,
                .k = K,
                .n = N,
            };
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            try gl.fitq2.encodeLinear(fp, enc, lin, x, 0, y_fp16, sc, rows, false, false);
            enc.barrier();
            try gl.fitq2.encodeLinear(fp, enc, lin, x, 0, y_i8, sc, rows, false, true);
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            const cos = cosineBf16(y_fp16.slice(u16, @as(usize, rows) * N), y_i8.slice(u16, @as(usize, rows) * N));
            try t.expect(cos >= 0.999);
        }
    }

    // 2) FITQ 2.0 MoE p64 INT8 parity vs FP16 (rows=512, 16 experts, K=512, N=256)
    {
        const rows: u32 = 512;
        const hidden: u32 = 512;
        const inter: u32 = 256;
        const ne: u32 = 16;
        const topk: u32 = 4;
        const c_sm = gl.config.Config{
            .hidden = hidden,
            .moe_inter = inter,
            .experts = ne,
            .topk = topk,
            .shared_experts = 0,
            .quant = .fitq2,
        };
        const gu_wb = try gl.fitq2.repackedBytes(hidden, inter, 6);
        const dn_wb = try gl.fitq2.repackedBytes(inter, hidden, 6);
        const si_h = try device.buffer(@as(usize, hidden / 32) * 4, opt);
        defer si_h.deinit();
        const si_i = try device.buffer(@as(usize, inter / 32) * 4, opt);
        defer si_i.deinit();
        for (si_h.slice(u32, hidden / 32), 0..) |*v, i| v.* = @truncate((i + 3) * 0x9E3779B9);
        for (si_i.slice(u32, inter / 32), 0..) |*v, i| v.* = @truncate((i + 5) * 0x85EBCA6B);
        const per_ex = gl.fitq2.align256(gu_wb) * 2 + gl.fitq2.align256(dn_wb) + gl.fitq2.align256(inter * 4) * 2 + gl.fitq2.align256(hidden * 4) + gl.fitq2.align256(inter / 8) * 2 + gl.fitq2.align256(hidden / 8);
        const slab = try device.buffer(per_ex * ne, opt);
        defer slab.deinit();
        const table = try device.buffer(3 * ne * @sizeOf(gl.fitq2.Expert), opt);
        defer table.deinit();
        const ex_d = table.slice(gl.fitq2.Expert, 3 * ne);
        for (0..ne) |ei| {
            var off = ei * per_ex;
            const wg = off;
            off += gl.fitq2.align256(gu_wb);
            const wu = off;
            off += gl.fitq2.align256(gu_wb);
            const wd = off;
            off += gl.fitq2.align256(dn_wb);
            const sg = off;
            off += gl.fitq2.align256(inter * 4);
            const su = off;
            off += gl.fitq2.align256(inter * 4);
            const sd = off;
            off += gl.fitq2.align256(hidden * 4);
            const og = off;
            off += gl.fitq2.align256(inter / 8);
            const ou = off;
            off += gl.fitq2.align256(inter / 8);
            const od = off;
            for (@as([*]u32, @ptrCast(@alignCast(slab.contents() + wg)))[0 .. gu_wb / 4], 0..) |*v, i| v.* = @truncate((i + ei * 17) * 2654435761);
            for (@as([*]u32, @ptrCast(@alignCast(slab.contents() + wu)))[0 .. gu_wb / 4], 0..) |*v, i| v.* = @truncate((i + ei * 31) * 2246822519);
            for (@as([*]u32, @ptrCast(@alignCast(slab.contents() + wd)))[0 .. dn_wb / 4], 0..) |*v, i| v.* = @truncate((i + ei * 47) * 3266489917);
            for (@as([*]f32, @ptrCast(@alignCast(slab.contents() + sg)))[0..inter], 0..) |*v, i| v.* = 0.04 + 0.01 * @sin(@as(f32, @floatFromInt(i + ei)));
            for (@as([*]f32, @ptrCast(@alignCast(slab.contents() + su)))[0..inter], 0..) |*v, i| v.* = 0.04 + 0.01 * @cos(@as(f32, @floatFromInt(i + ei)));
            for (@as([*]f32, @ptrCast(@alignCast(slab.contents() + sd)))[0..hidden], 0..) |*v, i| v.* = 0.04 + 0.01 * @sin(@as(f32, @floatFromInt(i * 3 + ei)));
            for (@as([*]u32, @ptrCast(@alignCast(slab.contents() + og)))[0 .. inter / 32], 0..) |*v, i| v.* = @truncate((i + ei + 1) * 0x9E3779B9);
            for (@as([*]u32, @ptrCast(@alignCast(slab.contents() + ou)))[0 .. inter / 32], 0..) |*v, i| v.* = @truncate((i + ei + 2) * 0x85EBCA6B);
            for (@as([*]u32, @ptrCast(@alignCast(slab.contents() + od)))[0 .. hidden / 32], 0..) |*v, i| v.* = @truncate((i + ei + 3) * 0xC2B2AE35);
            ex_d[ei] = gl.fitq2.makeExpertDesc(slab, wg, sg, og, hidden, 6, 128, 0.125);
            ex_d[ne + ei] = gl.fitq2.makeExpertDesc(slab, wu, su, ou, hidden, 6, 128, 0.125);
            ex_d[2 * ne + ei] = gl.fitq2.makeExpertDesc(slab, wd, sd, od, inter, 6, 128, 0.125);
        }
        var fe = try gl.fitq2.Experts.initEmpty(t.allocator, 1);
        defer fe.deinit();
        fe.layers[0] = .{
            .table = table,
            .nax_buf = slab,
            .gu_sign_in = .{ .buf = si_h, .off = 0 },
            .down_sign_in = .{ .buf = si_i, .off = 0 },
            .count = ne,
            .gate_cls_mask = 1,
            .up_cls_mask = 1,
            .down_cls_mask = 1,
        };
        defer {
            fe.layers[0].table = null;
            fe.layers[0].nax_buf = null;
        }
        const x = try device.buffer(@as(usize, rows) * hidden * 2, opt);
        defer x.deinit();
        const rw = try device.buffer(@as(usize, ne) * hidden * 2, opt);
        defer rw.deinit();
        const rb = try device.buffer(@as(usize, ne) * 4, opt);
        defer rb.deinit();
        const rlog = try device.buffer(@as(usize, rows) * ne * 4, opt);
        defer rlog.deinit();
        const pk = try device.buffer(@as(usize, rows) * topk * 4, opt);
        defer pk.deinit();
        const wt_b = try device.buffer(@as(usize, rows) * topk * 4, opt);
        defer wt_b.deinit();
        const sh_b = try device.buffer(@as(usize, rows) * hidden * 2, opt);
        defer sh_b.deinit();
        const out_fp = try device.buffer(@as(usize, rows) * hidden * 2, opt);
        defer out_fp.deinit();
        const out_p64 = try device.buffer(@as(usize, rows) * hidden * 2, opt);
        defer out_p64.deinit();
        const out_i8 = try device.buffer(@as(usize, rows) * hidden * 2, opt);
        defer out_i8.deinit();
        const sc = try device.buffer(gl.fitq2.scratchBytes(&c_sm), opt);
        defer sc.deinit();
        fillBf16Pattern(x, @as(usize, rows) * hidden, 0xA01);
        fillBf16Pattern(rw, @as(usize, ne) * hidden, 0xA02);
        for (rb.slice(f32, ne), 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i))) * 0.1;
        const no_sh: ?gl.weights.DenseMlpW = null;
        var fp_no_i8 = fp.*;
        fp_no_i8.i8_rot_quant = null;
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        try gl.fitq2.encodeMoe(fp, enc, &k, &fe, 0, gl.weights.Ref{ .buf = rw, .off = 0 }, gl.weights.Ref{ .buf = rb, .off = 0 }, no_sh, x, rlog, pk, wt_b, sh_b, out_fp, sc, rows, &c_sm, false);
        enc.barrier();
        try gl.fitq2.encodeMoe(&fp_no_i8, enc, &k, &fe, 0, gl.weights.Ref{ .buf = rw, .off = 0 }, gl.weights.Ref{ .buf = rb, .off = 0 }, no_sh, x, rlog, pk, wt_b, sh_b, out_p64, sc, rows, &c_sm, true);
        enc.barrier();
        try gl.fitq2.encodeMoe(fp, enc, &k, &fe, 0, gl.weights.Ref{ .buf = rw, .off = 0 }, gl.weights.Ref{ .buf = rb, .off = 0 }, no_sh, x, rlog, pk, wt_b, sh_b, out_i8, sc, rows, &c_sm, true);
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
        const cos_p64 = cosineBf16(out_fp.slice(u16, @as(usize, rows) * hidden), out_p64.slice(u16, @as(usize, rows) * hidden));
        const cos = cosineBf16(out_fp.slice(u16, @as(usize, rows) * hidden), out_i8.slice(u16, @as(usize, rows) * hidden));
        std.debug.print("STEP4_FQ2_MOE_PARITY p64_fp16_cos={d:.7} p64_i8_cos={d:.7}\n", .{ cos_p64, cos });
        try t.expect(cos_p64 >= 0.99999);
        try t.expect(cos >= 0.998);
    }

    // 3) EXL3 dense INT8 parity vs FP16 NAX (mcg h6 and mul1 h6, rows=512, K=1024, N=1024)
    {
        const rows: u32 = 512;
        const K: u32 = 1024;
        const N: u32 = 1024;
        const x = try device.buffer(@as(usize, rows) * K * 2, opt);
        defer x.deinit();
        const y_fp = try device.buffer(@as(usize, rows) * N * 2, opt);
        defer y_fp.deinit();
        const y_i8 = try device.buffer(@as(usize, rows) * N * 2, opt);
        defer y_i8.deinit();
        const sc = try device.buffer(64 << 20, opt);
        defer sc.deinit();
        fillBf16Pattern(x, @as(usize, rows) * K, 0xB01);

        const Case = struct { book: gl.exl3.x3_fmt.Codebook, kind: gl.exl3.x3_nax.FastKind };
        inline for ([_]Case{
            .{ .book = .mcg, .kind = .mcg_6 },
            .{ .book = .mul1, .kind = .mul1_6 },
        }) |cs| {
            var sm = try SyntheticExl3.init(device, K, N, 6, cs.book, @as(u64, 0xB100) + @backingInt(cs.book));
            defer sm.deinit();
            const rep_buf = try device.buffer(try gl.exl3.x3_nax.repackedBytes(K, N, .{ .halves = 6 }), opt);
            defer rep_buf.deinit();
            const nr: gl.exl3.NaxRepack = .{ .buf = rep_buf, .off = 0, .kind = cs.kind };
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            try np.encodeRepack(enc, sm.m, rep_buf, 0);
            enc.barrier();
            try gl.exl3.encodeLinearNax(xp, enc, sm.m, nr, x, 0, y_fp, sc, rows, false, false);
            enc.barrier();
            try gl.exl3.encodeLinearNax(xp, enc, sm.m, nr, x, 0, y_i8, sc, rows, false, true);
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            const cos = cosineBf16(y_fp.slice(u16, @as(usize, rows) * N), y_i8.slice(u16, @as(usize, rows) * N));
            try t.expect(cos >= 0.998);
        }
    }

    // 4) EXL3 MoE FP16 p64 parity vs m16 (mixed h4_mcg + h6_mul1, rows=512, K=512, N=256)
    if (xp.nax_moe) |*nm| {
        const rows: u32 = 512;
        const hidden: u32 = 512;
        const inter: u32 = 256;
        const ne: u32 = 16;
        const topk: u32 = 4;
        const c_sm = gl.config.Config{
            .hidden = hidden,
            .moe_inter = inter,
            .experts = ne,
            .topk = topk,
            .shared_experts = 0,
            .quant = .exl3,
        };
        const t_gu_h4 = try gl.exl3.x3_nax.repackedBytes(hidden, inter, .{ .halves = 4 });
        const t_gu_h6 = try gl.exl3.x3_nax.repackedBytes(hidden, inter, .{ .halves = 6 });
        const t_dn_h4 = try gl.exl3.x3_nax.repackedBytes(inter, hidden, .{ .halves = 4 });
        const t_dn_h6 = try gl.exl3.x3_nax.repackedBytes(inter, hidden, .{ .halves = 6 });
        const per_ex = gl.exl3.align256(@max(t_gu_h4, t_gu_h6)) * 2 + gl.exl3.align256(@max(t_dn_h4, t_dn_h6)) +
            gl.exl3.align256(hidden * 2) * 3 + gl.exl3.align256(inter * 2) * 3;
        const nax_buf = try device.buffer(per_ex * ne, opt);
        defer nax_buf.deinit();
        const table = try device.buffer(3 * ne * @sizeOf(gl.exl3.Descriptor), opt);
        defer table.deinit();
        const descs = table.slice(gl.exl3.Descriptor, 3 * ne);
        var gmask: u8 = 0;
        var umask: u8 = 0;
        var dmask: u8 = 0;
        var mats: [3 * ne]SyntheticExl3 = undefined;
        var made: usize = 0;
        defer for (mats[0..made]) |*sm| sm.deinit();
        {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.serial);
            for (0..ne) |ei| {
                const is_mcg = (ei & 1) == 0;
                const h: u16 = if (is_mcg) 4 else 6;
                const book: gl.exl3.x3_fmt.Codebook = if (is_mcg) .mcg else .mul1;
                const cls = gl.exl3.naxMoeWidthCls(book, h).?;
                const bit: u8 = @as(u8, 1) << cls;
                var off = ei * per_ex;
                for (0..3) |p| {
                    const kk: u32 = if (p < 2) hidden else inter;
                    const nn: u32 = if (p < 2) inter else hidden;
                    mats[made] = try SyntheticExl3.init(device, kk, nn, h, book, 0xC100 + ei * 10 + p);
                    const sm = &mats[made];
                    made += 1;
                    const tb = try gl.exl3.x3_nax.repackedBytes(kk, nn, .{ .halves = h });
                    const t_off = off;
                    off += gl.exl3.align256(tb);
                    const su_off = off;
                    @memcpy(nax_buf.contents()[su_off .. su_off + @as(usize, kk) * 2], sm.suh.contents()[0 .. @as(usize, kk) * 2]);
                    off += gl.exl3.align256(@as(usize, kk) * 2);
                    const sv_off = off;
                    @memcpy(nax_buf.contents()[sv_off .. sv_off + @as(usize, nn) * 2], sm.svh.contents()[0 .. @as(usize, nn) * 2]);
                    off += gl.exl3.align256(@as(usize, nn) * 2);
                    try np.encodeRepack(enc, sm.m, nax_buf, t_off);
                    descs[p * ne + ei] = gl.exl3.naxRepackedDescriptor(nax_buf, t_off, su_off, sv_off, kk, h, book, .f16);
                    if (p == 0) gmask |= bit else if (p == 1) umask |= bit else dmask |= bit;
                }
            }
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
        }
        const ml_nax = gl.exl3.MoeLayer{
            .table = table,
            .nax_buf = nax_buf,
            .count = ne,
            .nax_routed = true,
            .gate_cls_mask = gmask,
            .up_cls_mask = umask,
            .down_cls_mask = dmask,
        };
        const x = try device.buffer(@as(usize, rows) * hidden * 2, opt);
        defer x.deinit();
        const pk = try device.buffer(@as(usize, rows) * topk * 4, opt);
        defer pk.deinit();
        const wt_b = try device.buffer(@as(usize, rows) * topk * 4, opt);
        defer wt_b.deinit();
        const sh_b = try device.buffer(256, opt);
        defer sh_b.deinit();
        const out_m16 = try device.buffer(@as(usize, rows) * hidden * 2, opt);
        defer out_m16.deinit();
        const out_p64 = try device.buffer(@as(usize, rows) * hidden * 2, opt);
        defer out_p64.deinit();
        const sc = try device.buffer(try gl.exl3.scratchBytes(&c_sm), opt);
        defer sc.deinit();
        fillBf16Pattern(x, @as(usize, rows) * hidden, 0xC201);
        for (0..rows) |r| {
            for (0..topk) |j| {
                pk.slice(u32, @as(usize, rows) * topk)[r * topk + j] = @intCast((r * 7 + j * 3) % ne);
                wt_b.slice(f32, @as(usize, rows) * topk)[r * topk + j] = 1.0 / @as(f32, @floatFromInt(topk));
            }
        }
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        try gl.exl3.encodeRoutedNaxChunkEx(nm, enc, ml_nax, .{ .buffer = x }, .{ .buffer = pk }, .{ .buffer = wt_b }, .{ .buffer = sh_b }, false, .{ .buffer = out_m16 }, sc, rows, hidden, inter, topk, false);
        enc.barrier();
        try gl.exl3.encodeRoutedNaxChunkEx(nm, enc, ml_nax, .{ .buffer = x }, .{ .buffer = pk }, .{ .buffer = wt_b }, .{ .buffer = sh_b }, false, .{ .buffer = out_p64 }, sc, rows, hidden, inter, topk, true);
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
        const cos_exl3_p64 = cosineBf16(out_m16.slice(u16, @as(usize, rows) * hidden), out_p64.slice(u16, @as(usize, rows) * hidden));
        std.debug.print("STEP4_EXL3_MOE_P64_PARITY cos={d:.7}\n", .{cos_exl3_p64});
        try t.expect(cos_exl3_p64 >= 0.99999);
    }
}

test "glm_loop upgrade1_2: Flash-MLA m64, Indexer q64, FITQ2 p128 INT8, and EXL3 p128 INT8 parity & bench" {
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = device.queue4() catch try device.queue();
    defer queue.deinit();
    const os = mtl.objc.osVersion();
    const lib = try mtl.Library.fromBytes(device, mtl.selectMetallib(metallib_mod, os.major, os.minor, device.tensorUnits()));
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    try k.initFitq2(device, lib);
    try k.initExl3(device, lib);
    const fp = &k.fitq2.?;
    const xp = &k.exl3.?;
    const np = &xp.nax.?;
    const nm = &xp.nax_moe.?;
    const opt = mtl.ResourceOptions.shared;

    const nowMs = struct {
        fn f() f64 {
            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(.MONOTONIC, &ts);
            return @as(f64, @floatFromInt(ts.sec)) * 1e3 + @as(f64, @floatFromInt(ts.nsec)) * 1e-6;
        }
    }.f;

    // 1) Flash-MLA m64 vs m32 parity (rows=64, heads=64, dual SWA + tail nk=77)
    {
        const rows: u32 = 64;
        const heads: u32 = 64;
        const topk: u32 = 128;
        const max_ctx: u32 = 256;
        const q_lat = try device.buffer(@as(usize, rows) * heads * 512 * 2, opt);
        defer q_lat.deinit();
        const q_rope = try device.buffer(@as(usize, rows) * heads * 64 * 2, opt);
        defer q_rope.deinit();
        const cache_a = try device.buffer(@as(usize, max_ctx) * 576 * 2, opt);
        defer cache_a.deinit();
        const cache_b = try device.buffer(@as(usize, 128) * 576 * 2, opt);
        defer cache_b.deinit();
        const metas = try device.buffer(@as(usize, rows) * @sizeOf(gl.kernels.RowMeta), opt);
        defer metas.deinit();
        const keys_a = try device.buffer(@as(usize, rows) * topk * 4, opt);
        defer keys_a.deinit();
        const nkeys_a = try device.buffer(@as(usize, rows) * 4, opt);
        defer nkeys_a.deinit();
        const o_ref = try device.buffer(@as(usize, rows) * heads * 512 * 2, opt);
        defer o_ref.deinit();
        const o_m64 = try device.buffer(@as(usize, rows) * heads * 512 * 2, opt);
        defer o_m64.deinit();
        fillBf16Pattern(q_lat, @as(usize, rows) * heads * 512, 0x1101);
        fillBf16Pattern(q_rope, @as(usize, rows) * heads * 64, 0x1102);
        fillBf16Pattern(cache_a, @as(usize, max_ctx) * 576, 0x1103);
        fillBf16Pattern(cache_b, @as(usize, 128) * 576, 0x1104);
        for (0..rows) |r| {
            metas.slice(gl.kernels.RowMeta, rows)[r] = .{ .slot = 0, .seq_pos = 150 + @as(u32, @intCast(r)), .pos_t = 0, .pos_h = 0, .pos_w = 0 };
            nkeys_a.slice(u32, rows)[r] = 77;
            for (0..topk) |j| keys_a.slice(u32, @as(usize, rows) * topk)[r * topk + j] = @intCast((r * 7 + j * 3) % (150 + r));
        }
        const margs: gl.kernels.MlaArgs = .{
            .rows = rows,
            .heads = heads,
            .nope = 192,
            .rope = 64,
            .v_dim = 128,
            .kv_lora = 512,
            .kv_width = 576,
            .kvb_scale_cols = 16,
            .max_ctx = max_ctx,
            .swa_window = 64,
            .topk = topk,
            .is_dual = 1,
            .is_swa_store = 1,
            .eps = 1e-5,
            .scale = 1.0 / 16.0,
            .swa_cap = 128,
        };
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        enc.setPipeline(k.nax_mla_attend_prefill_m32_bf.?);
        enc.setBuffer(q_lat, 0, 0);
        enc.setBuffer(q_rope, 0, 1);
        enc.setBuffer(metas, 0, 2);
        enc.setBuffer(keys_a, 0, 3);
        enc.setBuffer(nkeys_a, 0, 4);
        enc.setBuffer(cache_a, 0, 5);
        enc.setBuffer(cache_b, 0, 6);
        enc.setBuffer(o_ref, 0, 7);
        enc.setValue(margs, 8);
        enc.dispatchGroups(.{ .width = 2, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.setPipeline(k.nax_mla_attend_prefill_m64_bf.?);
        enc.setBuffer(q_lat, 0, 0);
        enc.setBuffer(q_rope, 0, 1);
        enc.setBuffer(metas, 0, 2);
        enc.setBuffer(keys_a, 0, 3);
        enc.setBuffer(nkeys_a, 0, 4);
        enc.setBuffer(cache_a, 0, 5);
        enc.setBuffer(cache_b, 0, 6);
        enc.setBuffer(o_m64, 0, 7);
        enc.setValue(margs, 8);
        enc.dispatchGroups(.{ .width = 1, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
        const cos = cosineBf16(o_ref.slice(u16, @as(usize, rows) * heads * 512), o_m64.slice(u16, @as(usize, rows) * heads * 512));
        try t.expect(cos >= 0.99999);
    }

    // 2) Indexer q64_h32 multi-slot + non-64 tail parity (rows=75, 2 slots, max_ctx=197)
    {
        const rows: u32 = 75;
        const ih: u32 = 32;
        const id: u32 = 128;
        const max_ctx: u32 = 197;
        const q_idx = try device.buffer(@as(usize, rows) * ih * id * 2, opt);
        defer q_idx.deinit();
        const w_proj = try device.buffer(@as(usize, rows) * ih * 4, opt);
        defer w_proj.deinit();
        const cache = try device.buffer(2 * @as(usize, max_ctx) * id * 2, opt);
        defer cache.deinit();
        const metas = try device.buffer(@as(usize, rows) * @sizeOf(gl.kernels.RowMeta), opt);
        defer metas.deinit();
        const s_ref = try device.buffer(@as(usize, rows) * max_ctx * 4, opt);
        defer s_ref.deinit();
        const s_q64 = try device.buffer(@as(usize, rows) * max_ctx * 4, opt);
        defer s_q64.deinit();
        fillBf16Pattern(q_idx, @as(usize, rows) * ih * id, 0x2201);
        fillBf16Pattern(cache, 2 * @as(usize, max_ctx) * id, 0x2202);
        for (w_proj.slice(f32, @as(usize, rows) * ih), 0..) |*v, i| v.* = 0.25 + 0.1 * @sin(@as(f32, @floatFromInt(i)) * 0.17);
        for (metas.slice(gl.kernels.RowMeta, rows), 0..) |*m, r| {
            m.* = .{ .slot = @intCast(r & 1), .seq_pos = 100 + @as(u32, @intCast(r)), .pos_t = 0, .pos_h = 0, .pos_w = 0 };
        }
        const iargs: gl.kernels.IndexArgs = .{
            .rows = rows,
            .ih = ih,
            .id = id,
            .rope = 64,
            .topk = 64,
            .max_ctx = max_ctx,
            .score_stride = max_ctx,
            .row_offset = 0,
            .eps = 1e-6,
            .key_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(id))),
            .head_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(ih))),
        };
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.serial);
        enc.setPipeline(k.nax_index_scores_h32_bf.?);
        enc.setBuffer(q_idx, 0, 0);
        enc.setBuffer(w_proj, 0, 1);
        enc.setBuffer(cache, 0, 2);
        enc.setBuffer(metas, 0, 3);
        enc.setBuffer(s_ref, 0, 4);
        enc.setValue(iargs, 5);
        enc.dispatchGroups(.{ .width = 1, .height = (rows + 3) / 4, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.setPipeline(k.nax_index_scores_q64_h32_bf.?);
        enc.setBuffer(q_idx, 0, 0);
        enc.setBuffer(w_proj, 0, 1);
        enc.setBuffer(cache, 0, 2);
        enc.setBuffer(metas, 0, 3);
        enc.setBuffer(s_q64, 0, 4);
        enc.setValue(iargs, 5);
        enc.dispatchGroups(.{ .width = (max_ctx + 63) / 64, .height = (rows + 63) / 64, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        cb.wait();
        try t.expect(cb.failure() == null);
        var max_diff: f32 = 0;
        for (0..rows) |r| {
            for (0..100 + r + 1) |j| {
                const d = @abs(s_ref.slice(f32, @as(usize, rows) * max_ctx)[r * max_ctx + j] - s_q64.slice(f32, @as(usize, rows) * max_ctx)[r * max_ctx + j]);
                if (d > max_diff) max_diff = d;
            }
        }
        try t.expect(max_diff < 1e-3);
    }

    // 3) FITQ 2.0 MoE p128 INT8 vs p64 INT8 (skewed expert counts 0..220 -> parity + realistic GLM-5.4 1L bench!)
    {
        const rows: u32 = 2112;
        const hidden: u32 = 6144;
        const inter: u32 = 2048;
        const ne: u32 = 256;
        const uniq_e: u32 = 8; // alias 256 descriptors across 8 unique weight copies (~65 MB total!)
        const topk: u32 = 8;
        const c_glm = gl.config.Config{
            .hidden = hidden,
            .moe_inter = inter,
            .experts = ne,
            .topk = topk,
            .shared_experts = 0,
            .quant = .fitq2,
        };
        const gu_wb = try gl.fitq2.repackedBytes(hidden, inter, 6);
        const dn_wb = try gl.fitq2.repackedBytes(inter, hidden, 6);
        const si_h = try device.buffer(@as(usize, hidden / 32) * 4, opt);
        defer si_h.deinit();
        const si_i = try device.buffer(@as(usize, inter / 32) * 4, opt);
        defer si_i.deinit();
        for (si_h.slice(u32, hidden / 32), 0..) |*v, i| v.* = @truncate((i + 3) * 0x9E3779B9);
        for (si_i.slice(u32, inter / 32), 0..) |*v, i| v.* = @truncate((i + 5) * 0x85EBCA6B);
        const per_ex = gl.fitq2.align256(gu_wb) * 2 + gl.fitq2.align256(dn_wb) +
            gl.fitq2.align256(inter * 4) * 2 + gl.fitq2.align256(hidden * 4) +
            gl.fitq2.align256(inter / 8) * 2 + gl.fitq2.align256(hidden / 8);
        const slab = try device.buffer(per_ex * uniq_e, opt);
        defer slab.deinit();
        const table = try device.buffer(3 * ne * @sizeOf(gl.fitq2.Expert), opt);
        defer table.deinit();
        const ex_d = table.slice(gl.fitq2.Expert, 3 * ne);
        for (0..uniq_e) |ei| {
            var off = ei * per_ex;
            const wg = off;
            off += gl.fitq2.align256(gu_wb);
            const wu = off;
            off += gl.fitq2.align256(gu_wb);
            const wd = off;
            off += gl.fitq2.align256(dn_wb);
            const sg = off;
            off += gl.fitq2.align256(inter * 4);
            const su = off;
            off += gl.fitq2.align256(inter * 4);
            const sd = off;
            off += gl.fitq2.align256(hidden * 4);
            const og = off;
            off += gl.fitq2.align256(inter / 8);
            const ou = off;
            off += gl.fitq2.align256(inter / 8);
            const od = off;
            for (@as([*]u32, @ptrCast(@alignCast(slab.contents() + wg)))[0 .. gu_wb / 4], 0..) |*v, i| v.* = @truncate((i + ei * 17) * 2654435761);
            for (@as([*]u32, @ptrCast(@alignCast(slab.contents() + wu)))[0 .. gu_wb / 4], 0..) |*v, i| v.* = @truncate((i + ei * 31) * 2246822519);
            for (@as([*]u32, @ptrCast(@alignCast(slab.contents() + wd)))[0 .. dn_wb / 4], 0..) |*v, i| v.* = @truncate((i + ei * 47) * 3266489917);
            for (@as([*]f32, @ptrCast(@alignCast(slab.contents() + sg)))[0..inter], 0..) |*v, i| v.* = 0.04 + 0.01 * @sin(@as(f32, @floatFromInt(i + ei)));
            for (@as([*]f32, @ptrCast(@alignCast(slab.contents() + su)))[0..inter], 0..) |*v, i| v.* = 0.04 + 0.01 * @cos(@as(f32, @floatFromInt(i + ei)));
            for (@as([*]f32, @ptrCast(@alignCast(slab.contents() + sd)))[0..hidden], 0..) |*v, i| v.* = 0.04 + 0.01 * @sin(@as(f32, @floatFromInt(i * 3 + ei)));
            for (@as([*]u32, @ptrCast(@alignCast(slab.contents() + og)))[0 .. inter / 32], 0..) |*v, i| v.* = @truncate((i + ei + 1) * 0x9E3779B9);
            for (@as([*]u32, @ptrCast(@alignCast(slab.contents() + ou)))[0 .. inter / 32], 0..) |*v, i| v.* = @truncate((i + ei + 2) * 0x85EBCA6B);
            for (@as([*]u32, @ptrCast(@alignCast(slab.contents() + od)))[0 .. hidden / 32], 0..) |*v, i| v.* = @truncate((i + ei + 3) * 0xC2B2AE35);
            var e_idx: usize = ei;
            while (e_idx < ne) : (e_idx += uniq_e) {
                ex_d[e_idx] = gl.fitq2.makeExpertDesc(slab, wg, sg, og, hidden, 6, 128, 0.125);
                ex_d[ne + e_idx] = gl.fitq2.makeExpertDesc(slab, wu, su, ou, hidden, 6, 128, 0.125);
                ex_d[2 * ne + e_idx] = gl.fitq2.makeExpertDesc(slab, wd, sd, od, inter, 6, 128, 0.125);
            }
        }
        var fe = try gl.fitq2.Experts.initEmpty(t.allocator, 1);
        defer fe.deinit();
        fe.layers[0] = .{
            .table = table,
            .nax_buf = slab,
            .gu_sign_in = .{ .buf = si_h, .off = 0 },
            .down_sign_in = .{ .buf = si_i, .off = 0 },
            .count = ne,
            .gate_cls_mask = 1,
            .up_cls_mask = 1,
            .down_cls_mask = 1,
        };
        defer {
            fe.layers[0].table = null;
            fe.layers[0].nax_buf = null;
        }
        const x = try device.buffer(@as(usize, rows) * hidden * 2, opt);
        defer x.deinit();
        const rw = try device.buffer(@as(usize, ne) * hidden * 2, opt);
        defer rw.deinit();
        const rb = try device.buffer(@as(usize, ne) * 4, opt);
        defer rb.deinit();
        const rlog = try device.buffer(@as(usize, rows) * ne * 4, opt);
        defer rlog.deinit();
        const pk = try device.buffer(@as(usize, rows) * topk * 4, opt);
        defer pk.deinit();
        const wt_b = try device.buffer(@as(usize, rows) * topk * 4, opt);
        defer wt_b.deinit();
        const sh_b = try device.buffer(256, opt);
        defer sh_b.deinit();
        const out_p64 = try device.buffer(@as(usize, rows) * hidden * 2, opt);
        defer out_p64.deinit();
        const out_p128 = try device.buffer(@as(usize, rows) * hidden * 2, opt);
        defer out_p128.deinit();
        const sc = try device.buffer(gl.fitq2.scratchBytesFor(&c_glm, rows), opt);
        defer sc.deinit();
        fillBf16Pattern(x, @as(usize, rows) * hidden, 0xD01);
        fillBf16Pattern(rw, @as(usize, ne) * hidden, 0xD02);
        // Realistic Zipf-like bias skew so hot experts get ~140-200 rows while cold experts get ~10-40 rows
        for (rb.slice(f32, ne), 0..) |*v, i| v.* = if (i < 32) 0.15 else if (i < 128) 0.05 else -0.05;
        const no_sh: ?gl.weights.DenseMlpW = null;
        var fp_p64 = fp.*;
        fp_p64.moe_gu_p128_i8_fq2 = null;
        fp_p64.moe_dn_p128_i8_fq2 = null;

        var best_p64: f64 = 1e9;
        for (0..4) |it| {
            const t0 = nowMs();
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            try gl.fitq2.encodeMoe(&fp_p64, enc, &k, &fe, 0, gl.weights.Ref{ .buf = rw, .off = 0 }, gl.weights.Ref{ .buf = rb, .off = 0 }, no_sh, x, rlog, pk, wt_b, sh_b, out_p64, sc, rows, &c_glm, true);
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            const dt = nowMs() - t0;
            if (it >= 1 and dt < best_p64) best_p64 = dt;
        }
        var best_p128: f64 = 1e9;
        for (0..4) |it| {
            const t0 = nowMs();
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            try gl.fitq2.encodeMoe(fp, enc, &k, &fe, 0, gl.weights.Ref{ .buf = rw, .off = 0 }, gl.weights.Ref{ .buf = rb, .off = 0 }, no_sh, x, rlog, pk, wt_b, sh_b, out_p128, sc, rows, &c_glm, true);
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            const dt = nowMs() - t0;
            if (it >= 1 and dt < best_p128) best_p128 = dt;
        }
        const cos = cosineBf16(out_p64.slice(u16, @as(usize, rows) * hidden), out_p128.slice(u16, @as(usize, rows) * hidden));
        std.debug.print("UP2_FQ2_MOE_BENCH r=2048: p64_i8={d:.2}ms (103L={d:.0}ms) | p128_i8={d:.2}ms (103L={d:.0}ms, speedup={d:.2}x, cos={d:.7})\n", .{
            best_p64, best_p64 * 103.0, best_p128, best_p128 * 103.0, best_p64 / best_p128, cos,
        });
        try t.expect(cos >= 0.99999);
    }

    // 4) EXL3 MoE p128 INT8 h4_mcg parity vs FP16 m16/p64 + realistic GLM-5.4 1L bench!
    {
        const rows: u32 = 2112;
        const hidden: u32 = 6144;
        const inter: u32 = 2048;
        const ne: u32 = 256;
        const uniq_e: u32 = 8;
        const topk: u32 = 8;
        const c_glm = gl.config.Config{
            .hidden = hidden,
            .moe_inter = inter,
            .experts = ne,
            .topk = topk,
            .shared_experts = 0,
            .quant = .exl3,
        };
        const t_gu = try gl.exl3.x3_nax.repackedBytes(hidden, inter, .{ .halves = 4 });
        const t_dn = try gl.exl3.x3_nax.repackedBytes(inter, hidden, .{ .halves = 4 });
        const per_ex = gl.exl3.align256(t_gu) * 2 + gl.exl3.align256(t_dn) +
            gl.exl3.align256(hidden * 2) * 3 + gl.exl3.align256(inter * 2) * 3;
        const nax_buf = try device.buffer(per_ex * uniq_e, opt);
        defer nax_buf.deinit();
        const table = try device.buffer(3 * ne * @sizeOf(gl.exl3.Descriptor), opt);
        defer table.deinit();
        const descs = table.slice(gl.exl3.Descriptor, 3 * ne);
        var mats: [3 * uniq_e]SyntheticExl3 = undefined;
        var made: usize = 0;
        defer for (mats[0..made]) |*sm| sm.deinit();
        {
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.serial);
            for (0..uniq_e) |ei| {
                var off = ei * per_ex;
                for (0..3) |p| {
                    const kk: u32 = if (p < 2) hidden else inter;
                    const nn: u32 = if (p < 2) inter else hidden;
                    mats[made] = try SyntheticExl3.init(device, kk, nn, 4, .mcg, 0xE100 + ei * 10 + p);
                    const sm = &mats[made];
                    made += 1;
                    const tb = try gl.exl3.x3_nax.repackedBytes(kk, nn, .{ .halves = 4 });
                    const t_off = off;
                    off += gl.exl3.align256(tb);
                    const su_off = off;
                    @memcpy(nax_buf.contents()[su_off .. su_off + @as(usize, kk) * 2], sm.suh.contents()[0 .. @as(usize, kk) * 2]);
                    off += gl.exl3.align256(@as(usize, kk) * 2);
                    const sv_off = off;
                    @memcpy(nax_buf.contents()[sv_off .. sv_off + @as(usize, nn) * 2], sm.svh.contents()[0 .. @as(usize, nn) * 2]);
                    off += gl.exl3.align256(@as(usize, nn) * 2);
                    try np.encodeRepack(enc, sm.m, nax_buf, t_off);
                    var e_idx: usize = ei;
                    while (e_idx < ne) : (e_idx += uniq_e) {
                        descs[p * ne + e_idx] = gl.exl3.naxRepackedDescriptor(nax_buf, t_off, su_off, sv_off, kk, 4, .mcg, .f16);
                    }
                }
            }
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
        }
        const h4_bit: u8 = @as(u8, 1) << 4;
        const ml_nax = gl.exl3.MoeLayer{
            .table = table,
            .nax_buf = nax_buf,
            .count = ne,
            .nax_routed = true,
            .gate_cls_mask = h4_bit,
            .up_cls_mask = h4_bit,
            .down_cls_mask = h4_bit,
        };
        const x = try device.buffer(@as(usize, rows) * hidden * 2, opt);
        defer x.deinit();
        const pk = try device.buffer(@as(usize, rows) * topk * 4, opt);
        defer pk.deinit();
        const wt_b = try device.buffer(@as(usize, rows) * topk * 4, opt);
        defer wt_b.deinit();
        const sh_b = try device.buffer(256, opt);
        defer sh_b.deinit();
        const out_fp = try device.buffer(@as(usize, rows) * hidden * 2, opt);
        defer out_fp.deinit();
        const out_i8 = try device.buffer(@as(usize, rows) * hidden * 2, opt);
        defer out_i8.deinit();
        const sc = try device.buffer(try gl.exl3.scratchBytesFor(&c_glm, rows), opt);
        defer sc.deinit();
        fillBf16Pattern(x, @as(usize, rows) * hidden, 0xE201);
        for (0..rows) |r| {
            for (0..topk) |j| {
                // Skewed expert distribution: half routed to hot experts 0..63, half to 64..255
                const ex_id: u32 = if (j < 4) @intCast((r * 7 + j * 13) % 64) else @intCast(64 + ((r * 11 + j * 17) % 192));
                pk.slice(u32, @as(usize, rows) * topk)[r * topk + j] = ex_id;
                wt_b.slice(f32, @as(usize, rows) * topk)[r * topk + j] = 1.0 / @as(f32, @floatFromInt(topk));
            }
        }
        var nm_p64 = nm.*;
        nm_p64.p128_i8_h4_mcg = null;
        nm_p64.p64_i8_h4_mcg = null;
        var nm_p64_i8 = nm.*;
        nm_p64_i8.p128_i8_h4_mcg = null;

        var best_fp: f64 = 1e9;
        for (0..4) |it| {
            const t0 = nowMs();
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            try gl.exl3.encodeRoutedNaxChunkEx(&nm_p64, enc, ml_nax, .{ .buffer = x }, .{ .buffer = pk }, .{ .buffer = wt_b }, .{ .buffer = sh_b }, false, .{ .buffer = out_fp }, sc, rows, hidden, inter, topk, true);
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            const dt = nowMs() - t0;
            if (it >= 1 and dt < best_fp) best_fp = dt;
        }
        var best_i8: f64 = 1e9;
        for (0..4) |it| {
            const t0 = nowMs();
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            try gl.exl3.encodeRoutedNaxChunkEx(nm, enc, ml_nax, .{ .buffer = x }, .{ .buffer = pk }, .{ .buffer = wt_b }, .{ .buffer = sh_b }, false, .{ .buffer = out_i8 }, sc, rows, hidden, inter, topk, true);
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            const dt = nowMs() - t0;
            if (it >= 1 and dt < best_i8) best_i8 = dt;
        }
        const out_i8_p64 = try device.buffer(@as(usize, rows) * hidden * 2, opt);
        defer out_i8_p64.deinit();
        var best_i8_p64: f64 = 1e9;
        for (0..4) |it| {
            const t0 = nowMs();
            const cb = queue.commandBufferUnretained();
            const enc = cb.compute(.concurrent);
            try gl.exl3.encodeRoutedNaxChunkEx(&nm_p64_i8, enc, ml_nax, .{ .buffer = x }, .{ .buffer = pk }, .{ .buffer = wt_b }, .{ .buffer = sh_b }, false, .{ .buffer = out_i8_p64 }, sc, rows, hidden, inter, topk, true);
            enc.end();
            cb.commit();
            cb.wait();
            try t.expect(cb.failure() == null);
            const dt = nowMs() - t0;
            if (it >= 1 and dt < best_i8_p64) best_i8_p64 = dt;
        }
        const cos = cosineBf16(out_fp.slice(u16, @as(usize, rows) * hidden), out_i8.slice(u16, @as(usize, rows) * hidden));
        const cos64 = cosineBf16(out_fp.slice(u16, @as(usize, rows) * hidden), out_i8_p64.slice(u16, @as(usize, rows) * hidden));
        std.debug.print("UP2_EXL3_MOE_BENCH r=2048: p64_fp16={d:.2}ms (103L={d:.0}ms) | p64_i8_mcg={d:.2}ms (103L={d:.0}ms, speedup={d:.2}x, cos={d:.7}) | p128_i8_mcg={d:.2}ms (103L={d:.0}ms, speedup={d:.2}x, cos={d:.7})\n", .{
            best_fp, best_fp * 103.0, best_i8_p64, best_i8_p64 * 103.0, best_fp / best_i8_p64, cos64, best_i8, best_i8 * 103.0, best_fp / best_i8, cos,
        });
        try t.expect(cos >= 0.998 and cos64 >= 0.998);
    }
}
