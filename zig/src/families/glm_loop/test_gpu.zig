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
    const q_lat = try device.buffer(@as(usize, heads) * kv_lora * 4, opt);
    defer q_lat.deinit();
    const q_rope = try device.buffer(@as(usize, heads) * rope * 4, opt);
    defer q_rope.deinit();
    const cache_a = try device.buffer(@as(usize, n_keys) * kv_w * 2, opt);
    defer cache_a.deinit();
    const partial = try device.buffer(@as(usize, heads) * 16 * (kv_lora + 2) * 4, opt);
    defer partial.deinit();
    const o_lat = try device.buffer(@as(usize, heads) * kv_lora * 4, opt);
    defer o_lat.deinit();

    // Include deliberate score ties at the threshold so tie-breaking is exercised deterministically.
    var prng = std.Random.DefaultPrng.init(0x5A1E_2048);
    const rng = prng.random();
    const sc_s = scores.slice(f32, n_keys);
    for (sc_s, 0..) |*v, idx| {
        v.* = if ((idx % 11) == 0) 0.5 else rng.float(f32);
    }
    metas.slice(gl.kernels.RowMeta, 1)[0] = .{ .slot = 0, .seq_pos = n_keys - 1, .pos_t = n_keys - 1, .pos_h = n_keys - 1, .pos_w = n_keys - 1 };
    for (q_lat.slice(f32, @as(usize, heads) * kv_lora)) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;
    for (q_rope.slice(f32, @as(usize, heads) * rope)) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;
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
    const out_bytes = @as(usize, heads) * kv_lora * 4;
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
    const lib = try mtl.Library.fromBytes(device, metallib_mod.bytes);
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    try k.initExl3(device);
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

        const ql_ref = try device.buffer(@as(usize, max_rows) * heads * kv_lora * 4, opt);
        defer ql_ref.deinit();
        const ql_bat = try device.buffer(@as(usize, max_rows) * heads * kv_lora * 4, opt);
        defer ql_bat.deinit();
        const ql_nax = try device.buffer(@as(usize, max_rows) * heads * kv_lora * 4, opt);
        defer ql_nax.deinit();
        const qr_ref = try device.buffer(@as(usize, max_rows) * heads * rope * 4, opt);
        defer qr_ref.deinit();
        const qr_bat = try device.buffer(@as(usize, max_rows) * heads * rope * 4, opt);
        defer qr_bat.deinit();
        const qr_nax = try device.buffer(@as(usize, max_rows) * heads * rope * 4, opt);
        defer qr_nax.deinit();

        const ol_all = try device.buffer(@as(usize, max_rows) * heads * kv_lora * 4, opt);
        defer ol_all.deinit();
        const ol_one = try device.buffer(@as(usize, heads) * kv_lora * 4, opt);
        defer ol_one.deinit();
        var prng = std.Random.DefaultPrng.init(0xBF2003);
        for (ol_all.slice(f32, @as(usize, max_rows) * heads * kv_lora)) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.5;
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
            @memcpy(ol_one.contents()[0 .. heads * kv_lora * 4], ol_all.contents()[r * heads * kv_lora * 4 ..][0 .. heads * kv_lora * 4]);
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
            @memcpy(ql_ref.contents()[r * heads * kv_lora * 4 ..][0 .. heads * kv_lora * 4], ql_bat.contents()[0 .. heads * kv_lora * 4]);
            @memcpy(qr_ref.contents()[r * heads * rope * 4 ..][0 .. heads * rope * 4], qr_bat.contents()[0 .. heads * rope * 4]);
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
        try t.expectEqualSlices(u8, ql_ref.contents()[0 .. max_rows * heads * kv_lora * 4], ql_bat.contents()[0 .. max_rows * heads * kv_lora * 4]);
        try t.expectEqualSlices(u8, qr_ref.contents()[0 .. max_rows * heads * rope * 4], qr_bat.contents()[0 .. max_rows * heads * rope * 4]);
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
            const c_qabs = cosineF32(ql_bat.slice(f32, max_rows * heads * kv_lora), ql_nax.slice(f32, max_rows * heads * kv_lora));
            const c_vup = cosineBf16(ov_bat.slice(u16, max_rows * heads * v_dim), ov_nax.slice(u16, max_rows * heads * v_dim));
            std.debug.print("MLA_BF16_NAX qabs_cos={d:.6} vup_cos={d:.6}\n", .{ c_qabs, c_vup });
            try t.expect(c_qabs >= 0.9999);
            try t.expectEqualSlices(u8, qr_bat.contents()[0 .. max_rows * heads * rope * 4], qr_nax.contents()[0 .. max_rows * heads * rope * 4]);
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

        const q_lat = try device.buffer(@as(usize, heads) * kv_lora * 4, opt);
        defer q_lat.deinit();
        const q_rope = try device.buffer(@as(usize, heads) * rope * 4, opt);
        defer q_rope.deinit();
        var prng = std.Random.DefaultPrng.init(0xBF3002);
        for (q_lat.slice(f32, heads * kv_lora)) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.4;
        for (q_rope.slice(f32, heads * rope)) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.4;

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
        const o_bf = try device.buffer(@as(usize, heads) * kv_lora * 4, opt);
        defer o_bf.deinit();
        const o_q8 = try device.buffer(@as(usize, heads) * kv_lora * 4, opt);
        defer o_q8.deinit();
        const o_q4 = try device.buffer(@as(usize, heads) * kv_lora * 4, opt);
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

        const cos_q8 = cosineF32(o_bf.slice(f32, heads * kv_lora), o_q8.slice(f32, heads * kv_lora));
        const cos_q4 = cosineF32(o_bf.slice(f32, heads * kv_lora), o_q4.slice(f32, heads * kv_lora));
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
    const lib = try mtl.Library.fromBytes(device, metallib_mod.bytes);
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    try k.initExl3(device);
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
        const q_lat = try device.buffer(8 * @as(usize, heads) * kv_lora * 4, opt);
        defer q_lat.deinit();
        const q_rope = try device.buffer(8 * @as(usize, heads) * rope * 4, opt);
        defer q_rope.deinit();
        const o_lat = try device.buffer(8 * @as(usize, heads) * kv_lora * 4, opt);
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
            std.debug.print("MLA_BF16_BENCH r={d} ({d:.1}MB kv_b): m3={d:.3}ms ({d:.0} GB/s, 106L={d:.1}ms) | nax={d:.3}ms ({d:.0} GB/s, 106L={d:.1}ms)\n", .{
                rows,
                kvb_mb,
                ms_m3,
                kvb_mb / ms_m3,
                ms_m3 * 106.0,
                ms_nax,
                kvb_mb / ms_nax,
                ms_nax * 106.0,
            });
        }
    }
}
