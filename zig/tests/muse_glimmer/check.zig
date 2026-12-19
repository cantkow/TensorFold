//! Live Metal 4 parity check, DFlash-2 acceptance/losslessness check, and throughput benchmark for Muse Glimmer 1.5.
const std = @import("std");
const mtl = @import("metal");
const mg = @import("muse_glimmer");
const metallib_mod = @import("muse_glimmer_metallib");

fn topK(logits: []const f32, k: usize, out_ids: []u32, out_vals: []f32) void {
    for (0..k) |i| {
        out_ids[i] = 0;
        out_vals[i] = -std.math.inf(f32);
    }
    for (logits, 0..) |v, idx| {
        if (v > out_vals[k - 1]) {
            var pos: usize = k - 1;
            while (pos > 0 and v > out_vals[pos - 1]) : (pos -= 1) {
                out_vals[pos] = out_vals[pos - 1];
                out_ids[pos] = out_ids[pos - 1];
            }
            out_vals[pos] = v;
            out_ids[pos] = @intCast(idx);
        }
    }
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    var args_it = try init.minimal.args.iterateAllocator(a);
    defer args_it.deinit();
    _ = args_it.next();
    const dir = args_it.next() orelse "/Users/xian/models/Muse-Glimmer-1.5-30B";
    const draft_dir: ?[]const u8 = args_it.next();

    const pool = mtl.objc.Pool.push();
    defer pool.pop();

    const dev = try mtl.Device.init();
    defer dev.deinit();
    const q = dev.queue4() catch try dev.queue();
    defer q.deinit();
    const lib = try mtl.Library.fromBytes(dev, metallib_mod.bytes);
    defer lib.deinit();
    var k = try mg.kernels.Kernels.init(dev, lib);
    defer k.deinit();

    var t0 = std.Io.Clock.awake.now(io);
    var shards = try mg.shards.Shards.open(a, io, dev, dir);
    defer shards.deinit();
    var model = try mg.weights.Model.load(a, shards.cfg, shards.source());
    defer model.deinit();

    var drafter: ?*mg.dflash2.Drafter = null;
    if (draft_dir) |dd| {
        const ring_size = mg.state.State.ringSizeFor(model.c, mg.backend.gpu_rows);
        drafter = try mg.dflash2.Drafter.init(a, io, dev, lib, model.c, dd, 1, mg.backend.gpu_rows, ring_size);
    }
    defer if (drafter) |dr| dr.deinit();

    const t_load = std.Io.Clock.awake.now(io);
    const load_ms = @as(f64, @floatFromInt(t_load.nanoseconds - t0.nanoseconds)) / 1e6;

    var src_bufs: std.ArrayList(mtl.Buffer) = .empty;
    defer src_bufs.deinit(a);
    try shards.buffers(&src_bufs, a);

    const be = try mg.backend.Metal.init(a, &model, drafter, null, dev, q, &k, 1, 8192, src_bufs.items);
    defer be.deinit();

    std.debug.print("Loaded {s} in {d:.1} ms (mapped {d:.2} GiB, {d} layers, drafter={s})\n", .{
        dir,
        load_ms,
        @as(f64, @floatFromInt(shards.totalMappedBytes())) / (1 << 30),
        model.c.layers,
        draft_dir orelse "none",
    });

    const prompt = [_]u32{ 200000, 200022, 1556, 200023, 3668, 373, 220, 30, 584, 220, 30, 43, 37081, 517, 1910, 290, 1416, 26, 200008, 200022, 140680 };

    // 1. Plain greedy reference (64 tokens)
    be.state.reset(0);
    be.drafter = null;
    t0 = std.Io.Clock.awake.now(io);
    try be.runTarget(&.{.{ .slot = 0, .rows = prompt.len }}, &prompt, 1, null);
    const t1 = std.Io.Clock.awake.now(io);
    be.state.advance(0, prompt.len);

    const logits = be.scratch.logits.slice(f32, model.c.vocab);
    const argmax_tok = be.scratch.tokens.slice(u32, 1)[0];
    var top_ids: [5]u32 = undefined;
    var top_vals: [5]f32 = undefined;
    topK(logits, 5, &top_ids, &top_vals);
    std.debug.print("Prompt ({d} tok) in {d:.2} ms | gpu_argmax={d} (#0 logit={d:.5})\n", .{
        prompt.len,
        @as(f64, @floatFromInt(t1.nanoseconds - t0.nanoseconds)) / 1e6,
        argmax_tok,
        top_vals[0],
    });

    var plain_gen: [64]u32 = undefined;
    plain_gen[0] = argmax_tok;
    const td0 = std.Io.Clock.awake.now(io);
    for (1..plain_gen.len) |step| {
        try be.runTarget(&.{.{ .slot = 0, .rows = 1 }}, &.{plain_gen[step - 1]}, 1, null);
        be.state.advance(0, 1);
        plain_gen[step] = be.scratch.tokens.slice(u32, 1)[0];
    }
    const td1 = std.Io.Clock.awake.now(io);
    const plain_s = @as(f64, @floatFromInt(td1.nanoseconds - td0.nanoseconds)) / 1e9;
    std.debug.print("Plain greedy 63 tok in {d:.3} s ({d:.2} tok/s)\n", .{ plain_s, 63.0 / plain_s });

    // 2. DFlash-2 speculative decode test (64 tokens, verifying 100% match vs plain greedy!)
    if (drafter) |dr| {
        be.drafter = dr;
        be.state.reset(0);
        try be.runTarget(&.{.{ .slot = 0, .rows = prompt.len }}, &prompt, 1, null);
        be.state.advance(0, prompt.len);
        var spec_gen: [64]u32 = undefined;
        spec_gen[0] = be.scratch.tokens.slice(u32, 1)[0];
        var produced: usize = 1;
        var rounds: usize = 0;
        var total_draft_ms: f64 = 0;
        var total_verify_ms: f64 = 0;
        const B: usize = dr.c.block_size;
        var drafts: [16]u32 = undefined;
        var block_ids: [16]u32 = undefined;

        const ts0 = std.Io.Clock.awake.now(io);
        while (produced < spec_gen.len) {
            const anchor = spec_gen[produced - 1];
            const pos0 = be.state.streams[0].pos;
            const d_t0 = std.Io.Clock.awake.now(io);
            try be.runDraft(0, anchor, pos0, drafts[0 .. B - 1]);
            const d_t1 = std.Io.Clock.awake.now(io);
            total_draft_ms += @as(f64, @floatFromInt(d_t1.nanoseconds - d_t0.nanoseconds)) / 1e6;

            block_ids[0] = anchor;
            @memcpy(block_ids[1..B], drafts[0 .. B - 1]);

            const v_t0 = std.Io.Clock.awake.now(io);
            try be.runTarget(&.{.{ .slot = 0, .rows = @intCast(B) }}, block_ids[0..B], @intCast(B), null);
            const v_t1 = std.Io.Clock.awake.now(io);
            total_verify_ms += @as(f64, @floatFromInt(v_t1.nanoseconds - v_t0.nanoseconds)) / 1e6;

            const verified = be.scratch.tokens.slice(u32, B);
            var accepted: usize = 0;
            while (accepted < B - 1 and verified[accepted] == drafts[accepted]) : (accepted += 1) {}
            // Keep accepted drafts + 1 bonus token from verified[accepted]
            const step_tokens = accepted + 1;
            be.state.advance(0, @intCast(step_tokens));
            for (0..step_tokens) |j| {
                if (produced < spec_gen.len) {
                    spec_gen[produced] = verified[j];
                    produced += 1;
                }
            }
            rounds += 1;
        }
        const ts1 = std.Io.Clock.awake.now(io);
        const spec_s = @as(f64, @floatFromInt(ts1.nanoseconds - ts0.nanoseconds)) / 1e9;

        var mismatches: usize = 0;
        for (0..spec_gen.len) |i| {
            if (spec_gen[i] != plain_gen[i]) {
                if (mismatches < 5) std.debug.print("  MISMATCH at pos {d}: plain={d} spec={d}\n", .{ i, plain_gen[i], spec_gen[i] });
                mismatches += 1;
            }
        }
        std.debug.print("DFlash-2 spec 63 tok in {d:.3} s ({d:.2} tok/s, {d:.2}x speedup) | rounds={d}, avg_accept={d:.2} tok/round | avg draft={d:.1} ms, verify={d:.1} ms | mismatches={d}/{d}\n", .{
            spec_s,
            63.0 / spec_s,
            plain_s / spec_s,
            rounds,
            63.0 / @as(f64, @floatFromInt(rounds)),
            total_draft_ms / @as(f64, @floatFromInt(rounds)),
            total_verify_ms / @as(f64, @floatFromInt(rounds)),
            mismatches,
            spec_gen.len,
        });
    }
}
