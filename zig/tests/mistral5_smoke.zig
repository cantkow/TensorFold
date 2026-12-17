//! Standalone smoke test: loads Tekken + Mistral 5 on Metal and runs greedy generation.
const std = @import("std");
const tk_mod = @import("tekken");
const m5 = @import("mistral5");

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) {
        std.debug.print("usage: tf-m5-smoke <model-dir> [prompt] [max-new]\n", .{});
        return error.InvalidArguments;
    }
    const dir = args[1];
    const prompt_str = if (args.len >= 3) args[2] else "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"none\"}[/MODEL_SETTINGS][INST]What is 2 + 2? Reply with just the number.[/INST]";
    const max_new: usize = if (args.len >= 4) try std.fmt.parseInt(usize, args[3], 10) else 64;

    const t_tok0 = std.Io.Clock.awake.now(io).toNanoseconds();
    var tok = try tk_mod.Tekken.load(io, gpa, dir);
    defer tok.deinit();
    const t_tok1 = std.Io.Clock.awake.now(io).toNanoseconds();
    std.debug.print("tekken loaded in {d:.2}s (vocab={d}, special={d})\n", .{ @as(f64, @floatFromInt(t_tok1 - t_tok0)) / 1e9, tok.vocab_size, tok.num_special });

    const ids = try tok.encodeAlloc(gpa, prompt_str, true);
    defer gpa.free(ids);
    std.debug.print("prompt ({d} tokens): {any}\n", .{ ids.len, ids });

    const m = try m5.backend.Metal.init(gpa, io, dir, 1, 4096);
    defer m.deinit();
    m.resetSlot(0);

    const t_pf0 = std.Io.Clock.awake.now(io).toNanoseconds();
    var pos: usize = 0;
    while (pos < ids.len) {
        const chunk = @min(ids.len - pos, m5.backend.gpu_rows);
        const is_last = (pos + chunk == ids.len);
        try m.forwardSlot(0, ids[pos .. pos + chunk], is_last);
        pos += chunk;
    }
    const t_pf1 = std.Io.Clock.awake.now(io).toNanoseconds();
    const pf_s = @as(f64, @floatFromInt(t_pf1 - t_pf0)) / 1e9;
    std.debug.print("prefill {d} tok in {d:.3}s ({d:.1} tok/s)\n", .{ ids.len, pf_s, @as(f64, @floatFromInt(ids.len)) / pf_s });

    const logits = m.slotLogits(0);
    var next = m5.backend.greedy(logits);
    std.debug.print("first token: {d} (logit={d:.4})\n", .{ next, logits[next] });

    var gen: std.ArrayList(u32) = .empty;
    defer gen.deinit(gpa);
    const t_d0 = std.Io.Clock.awake.now(io).toNanoseconds();
    for (0..max_new) |_| {
        try gen.append(gpa, next);
        if (next == 2) break;
        try m.forwardSlot(0, &.{next}, true);
        next = m5.backend.greedy(m.slotLogits(0));
    }
    const t_d1 = std.Io.Clock.awake.now(io).toNanoseconds();
    const d_s = @as(f64, @floatFromInt(t_d1 - t_d0)) / 1e9;
    const decoded = try tok.decodeAlloc(gpa, gen.items);
    defer gpa.free(decoded);
    std.debug.print("decoded ({d} tok, {d:.2}s, {d:.1} tok/s):\n{s}\n", .{ gen.items.len, d_s, @as(f64, @floatFromInt(gen.items.len)) / @max(d_s, 1e-6), decoded });
}
