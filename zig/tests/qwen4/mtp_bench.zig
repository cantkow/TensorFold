//! Qwen4 1-layer MTP speculative decode benchmark and bit-exact greedy parity verification.
const std = @import("std");
const M = @import("metal");
const tf = @import("tensorfold");
const F = @import("qwen4").family;

const B = F.metal_storage.Backend(M);
const G = F.metal_gpu.Gpu(M);
const E = F.engine.Engine(G);
const D = F.metal_draw.Drawer(M, tf.lanes, B);
const Mtp = F.mtp_metal.Head(M);

pub fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @intCast(@as(i128, ts.sec) * 1_000_000_000 + ts.nsec);
}

pub fn bf16Argmax(bytes: []const u8, vocab: usize) u32 {
    var best_i: usize = 0;
    var best_v: f32 = -std.math.inf(f32);
    for (0..vocab) |i| {
        const w = std.mem.readInt(u16, bytes[2 * i ..][0..2], .little);
        const v: f32 = @bitCast(@as(u32, w) << 16);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return @intCast(best_i);
}

const DrawBatch = struct {
    d: *D,
    n: usize,
    pub fn encode(gd: @This(), _: *G, logits: E.Tensor, _: []const E.Segment) !void {
        var pos_arr: [16]u64 = undefined;
        for (0..gd.n) |i| pos_arr[i] = i + 1;
        try gd.d.draw(logits, 0, pos_arr[0..gd.n], null, &.{});
    }
};

pub fn run(
    a: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    tokens: []const u32,
    steps: usize,
    depth: usize,
    min_prob: f32,
    comptime Session: type,
) !void {
    const pool = M.objc.Pool.push();
    defer pool.pop();
    if (tokens.len == 0 or steps == 0) return error.EmptyTokens;
    const window: usize = 16;
    const cap = @max(tokens.len + steps + depth + 32, 128);
    const s = try Session.init(a, io, dir, cap, window);
    defer s.deinit(a);
    const c = &s.engine.c;
    const wide_bytes = c.wide() * 2;

    var mtp = (try Mtp.tryLoad(a, &s.storage, &s.engine.reader, c, cap, window)) orelse {
        std.debug.print("bench-mtp: checkpoint has no MTP head\n", .{});
        return error.Qwen4MtpMissing;
    };
    defer {
        s.storage.drain() catch {};
        mtp.deinitDrained();
    }
    s.engine.hidden_capture = mtp.mtp_in;
    defer s.engine.hidden_capture = null;

    const prev_h = try s.storage.allocate(wide_bytes);
    defer s.storage.release(prev_h);
    const catch_h = try s.storage.allocate(window * wide_bytes);
    defer s.storage.release(catch_h);

    const slot = try s.engine.lease();
    defer s.engine.release(slot) catch {};
    var drawer = try D.load(a, &s.storage, c.vocab, s.engine.plan.rows, 1);
    defer drawer.close() catch {};
    var p: F.Problem = .{};

    // Prefill main model and catch up MTP KV cache on positions 0..N-2
    const t_pre0 = nowNs();
    var pos: usize = 0;
    while (pos < tokens.len) {
        const n = @min(window, tokens.len - pos);
        try s.engine.forward(&.{.{ .state = &slot.state, .tokens = tokens[pos .. pos + n] }}, E.NoDraw{}, &p);
        try s.engine.keep(slot, n);
        if (pos == 0) {
            if (n > 1) {
                try mtp.step(&s.engine.gpu, &s.engine.model, &s.engine.scratch, a, &p, mtp.mtp_in, 0, tokens[1..n], 0, false, false);
            }
        } else {
            try s.storage.copy(catch_h, 0, prev_h, 0, wide_bytes);
            if (n > 1) {
                try s.storage.copy(catch_h, wide_bytes, mtp.mtp_in, 0, (n - 1) * wide_bytes);
            }
            try mtp.step(&s.engine.gpu, &s.engine.model, &s.engine.scratch, a, &p, catch_h, 0, tokens[pos .. pos + n], pos - 1, false, false);
        }
        try s.storage.copy(prev_h, 0, mtp.mtp_in, (n - 1) * wide_bytes, wide_bytes);
        pos += n;
    }
    try s.storage.drain();
    const pre_ms = @as(f64, @floatFromInt(nowNs() - t_pre0)) / 1e6;

    var seed_tok = bf16Argmax(slot.last.contents()[0 .. c.vocab * 2], c.vocab);
    var mtp_pos: usize = tokens.len - 1;

    const gen = try a.alloc(u32, steps);
    defer a.free(gen);
    gen[0] = seed_tok;
    var emitted: usize = 1;
    var rounds: usize = 0;
    var total_drafted: usize = 0;
    var total_accepted: usize = 0;

    var drafts: [15]u32 = undefined;
    var ver_toks: [16]u32 = undefined;
    var picked: [16]u32 = undefined;

    const t_dec0 = nowNs();
    while (emitted < steps) {
        const max_d = @min(depth, @min(window - 1, steps - emitted));
        var d_cnt: usize = 0;
        if (max_d > 0) {
            // Draft step 0 from exact main-model hidden state prev_h + seed_tok at mtp_pos
            const s0 = [_]u32{seed_tok};
            try mtp.step(&s.engine.gpu, &s.engine.model, &s.engine.scratch, a, &p, prev_h, 0, &s0, mtp_pos, true, true);
            try s.storage.drain();
            var prop = mtp.readProposal();
            if (prop.prob >= min_prob) {
                drafts[0] = prop.token;
                d_cnt = 1;
                while (d_cnt < max_d) {
                    const sd = [_]u32{drafts[d_cnt - 1]};
                    try mtp.step(&s.engine.gpu, &s.engine.model, &s.engine.scratch, a, &p, mtp.mtp_out, 0, &sd, mtp_pos + d_cnt, true, true);
                    try s.storage.drain();
                    prop = mtp.readProposal();
                    if (prop.prob < min_prob) break;
                    drafts[d_cnt] = prop.token;
                    d_cnt += 1;
                }
            }
        }
        total_drafted += d_cnt;

        // Batched main-model verification of [seed_tok, drafts[0..d_cnt]]
        ver_toks[0] = seed_tok;
        for (0..d_cnt) |i| ver_toks[i + 1] = drafts[i];
        const n_ver = 1 + d_cnt;
        try s.engine.forward(&.{.{ .state = &slot.state, .tokens = ver_toks[0..n_ver] }}, DrawBatch{ .d = &drawer, .n = n_ver }, &p);
        try drawer.read(0, picked[0..n_ver]);

        var acc_drafts: usize = 0;
        while (acc_drafts < d_cnt and picked[acc_drafts] == drafts[acc_drafts]) {
            acc_drafts += 1;
        }
        total_accepted += acc_drafts;
        const keep_n = 1 + acc_drafts;
        try s.engine.keep(slot, keep_n);

        const to_emit = @min(keep_n, steps - emitted);
        for (0..to_emit) |i| gen[emitted + i] = picked[i];
        emitted += to_emit;
        rounds += 1;
        if (emitted >= steps) break;

        // Update prev_h and catch up MTP KV cache for accepted intermediate drafts
        seed_tok = picked[acc_drafts];
        try s.storage.copy(prev_h, 0, mtp.mtp_in, acc_drafts * wide_bytes, wide_bytes);
        if (acc_drafts > 0) {
            try mtp.step(&s.engine.gpu, &s.engine.model, &s.engine.scratch, a, &p, mtp.mtp_in, 0, drafts[0..acc_drafts], mtp_pos + 1, false, false);
        } else if (max_d == 0) {
            const s0 = [_]u32{seed_tok};
            try mtp.step(&s.engine.gpu, &s.engine.model, &s.engine.scratch, a, &p, prev_h, 0, &s0, mtp_pos, false, false);
        }
        mtp_pos += keep_n;
    }
    const dec_ms = @as(f64, @floatFromInt(nowNs() - t_dec0)) / 1e6;
    const acc_rate = if (total_drafted > 0) @as(f64, @floatFromInt(total_accepted)) * 100.0 / @as(f64, @floatFromInt(total_drafted)) else 0.0;
    const tok_per_round = @as(f64, @floatFromInt(steps - 1)) / @as(f64, @floatFromInt(@max(rounds, 1)));
    std.debug.print("mtp: depth={d} min_prob={d:.2} rounds={d} drafted={d} accepted={d} ({d:.1}%) tok/round={d:.2}\n", .{
        depth, min_prob, rounds, total_drafted, total_accepted, acc_rate, tok_per_round,
    });
    std.debug.print("prefill: {d} tokens in {d:.2} ms ({d:.2} tok/s)\n", .{
        tokens.len, pre_ms, @as(f64, @floatFromInt(tokens.len)) * 1e3 / @max(pre_ms, 1e-6),
    });
    std.debug.print("decode:  {d} tokens in {d:.2} ms ({d:.2} tok/s)\n", .{
        steps, dec_ms, @as(f64, @floatFromInt(steps)) * 1e3 / @max(dec_ms, 1e-6),
    });
    const ids_str = try tf.ids_json.write(a, gen);
    defer a.free(ids_str);
    std.debug.print("tokens:  {s}\n", .{ids_str});
}
