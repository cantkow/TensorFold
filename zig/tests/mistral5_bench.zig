//! Standalone Mistral 5 (NemoChonk) benchmark + parity harness (supports TF_METAL4_TIMELINE=N).
const std = @import("std");
const tk_mod = @import("tekken");
const m5 = @import("mistral5");
const mtl = @import("metal");

pub const tf_metal4 = true;

fn nowNs(io: std.Io) i96 {
    return std.Io.Clock.awake.now(io).toNanoseconds();
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) {
        std.debug.print("usage: tf-m5-bench <model-dir> [pf-reps]\n", .{});
        return error.InvalidArguments;
    }
    const dir = args[1];
    var tok = try tk_mod.Tekken.load(io, gpa, dir);
    defer tok.deinit();

    if (args.len >= 3 and std.mem.eql(u8, args[2], "--verify")) {
        try @import("mistral5_verify.zig").runVerify(gpa, io, dir, &tok);
        return;
    }
    if (args.len >= 3 and std.mem.eql(u8, args[2], "--long")) {
        try runLongDsaBench(gpa, io, dir);
        return;
    }
    const pf_reps: usize = if (args.len >= 3) try std.fmt.parseInt(usize, args[2], 10) else 1;

    const m = try m5.backend.Metal.init(gpa, io, dir, 1, 16384);
    defer m.deinit();

    // 1. Warmup GPU residency and shader state
    const prompt_str = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"none\"}[/MODEL_SETTINGS][INST]What is 2 + 2? Reply with just the number.[/INST]";
    const ids = try tok.encodeAlloc(gpa, prompt_str, true);
    defer gpa.free(ids);
    m.resetSlot(0);
    try m.forwardSlot(0, ids, true);
    var first_id = m5.backend.greedy(m.slotLogits(0));
    const gpu_id = m.slotArgmax(0);
    std.debug.print("parity_short: tok={d} gpu={d} logit={d:.4}\n", .{ first_id, gpu_id, m.slotLogits(0)[first_id] });
    if (gpu_id != first_id) return error.ArgmaxMismatch;

    // Second parity check: reasoning prompt (first 16 greedy tokens)
    const rprompt = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?[/INST]";
    const rids = try tok.encodeAlloc(gpa, rprompt, true);
    defer gpa.free(rids);
    m.resetSlot(0);
    try m.forwardSlot(0, rids, true);
    var rtoks: [16]u32 = undefined;
    rtoks[0] = m5.backend.greedy(m.slotLogits(0));
    if (m.slotArgmax(0) != rtoks[0]) return error.ArgmaxMismatch;
    const rlogit0 = m.slotLogits(0)[rtoks[0]];
    for (1..16) |i| {
        try m.forwardSlot(0, &.{rtoks[i - 1]}, true);
        rtoks[i] = m5.backend.greedy(m.slotLogits(0));
        if (m.slotArgmax(0) != rtoks[i]) return error.ArgmaxMismatch;
    }
    std.debug.print("parity_reason: logit0={d:.4} toks={any}\n", .{ rlogit0, rtoks });

    // 2. Short-context decode benchmark (pos ~ 64): 10 warmup + 32 timed
    const dec_warm: usize = 10;
    const dec_n: usize = 32;
    first_id = rtoks[15];
    for (0..dec_warm) |_| {
        try m.forwardSlot(0, &.{first_id}, true);
        first_id = m.slotArgmax(0);
    }
    const td0 = nowNs(io);
    for (0..dec_n) |_| {
        try m.forwardSlot(0, &.{first_id}, true);
        first_id = m.slotArgmax(0);
    }
    const td1 = nowNs(io);
    const dec_ms = @as(f64, @floatFromInt(td1 - td0)) / 1e6 / @as(f64, dec_n);
    std.debug.print("decode_short (pos~70): {d:.2} ms/tok ({d:.1} tok/s)\n", .{ dec_ms, 1000.0 / dec_ms });

    // 3. Prefill benchmark: 4096 tokens using deterministic filler + needle
    const pf_len: usize = 4096;
    const pf_ids = try gpa.alloc(u32, pf_len);
    defer gpa.free(pf_ids);
    for (0..pf_len) |i| pf_ids[i] = ids[i % ids.len];

    // Warmup one full chunk
    m.resetSlot(0);
    const wchunk = @min(pf_len, m5.backend.gpu_rows);
    try m.forwardSlot(0, pf_ids[0..wchunk], false);

    // Timed 4096-token prefill (optionally repeated for TF_METAL4_TIMELINE capture)
    const tp0 = nowNs(io);
    for (0..pf_reps) |_| {
        m.resetSlot(0);
        var pos: usize = 0;
        while (pos < pf_len) {
            const ch = @min(pf_len - pos, m5.backend.gpu_rows);
            try m.forwardSlot(0, pf_ids[pos .. pos + ch], pos + ch == pf_len);
            pos += ch;
        }
    }
    const tp1 = nowNs(io);
    const pf_s = @as(f64, @floatFromInt(tp1 - tp0)) / 1e9 / @as(f64, @floatFromInt(pf_reps));
    const pf_top = m5.backend.greedy(m.slotLogits(0));
    if (m.slotArgmax(0) != pf_top) return error.ArgmaxMismatch;
    std.debug.print("prefill_4096 (chunk={d} x{d}): {d:.3}s ({d:.1} tok/s) top={d} logit={d:.4}\n", .{ m5.backend.gpu_rows, pf_reps, pf_s, @as(f64, pf_len) / pf_s, pf_top, m.slotLogits(0)[pf_top] });

    // 4. Sparse-context decode benchmark (pos ~ 4096): 8 warmup + 24 timed
    var sid = pf_top;
    for (0..8) |_| {
        try m.forwardSlot(0, &.{sid}, true);
        sid = m.slotArgmax(0);
    }
    const ts0 = nowNs(io);
    for (0..24) |_| {
        try m.forwardSlot(0, &.{sid}, true);
        sid = m.slotArgmax(0);
    }
    const ts1 = nowNs(io);
    const sp_ms = @as(f64, @floatFromInt(ts1 - ts0)) / 1e6 / 24.0;
    std.debug.print("decode_sparse (pos~4100): {d:.2} ms/tok ({d:.1} tok/s)\n", .{ sp_ms, 1000.0 / sp_ms });

    // 4b. Sparse-context 3K needle-in-a-haystack verification
    {
        var nb: std.ArrayList(u8) = .empty;
        defer nb.deinit(gpa);
        try nb.appendSlice(gpa, "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"none\"}[/MODEL_SETTINGS][INST]Read the log below and answer the question at the end.\n");
        for (0..180) |i| {
            var line: [128]u8 = undefined;
            if (i == 90) {
                try nb.appendSlice(gpa, "ENTRY 090: The secret vault code is COBALT-7492-FERN.\n");
            } else {
                const s = std.fmt.bufPrint(&line, "ENTRY {d:0>3}: Routine telemetry nominal; sensor reading steady at 42.1 units.\n", .{i}) catch unreachable;
                try nb.appendSlice(gpa, s);
            }
        }
        try nb.appendSlice(gpa, "What is the exact secret vault code? Reply with just the code.[/INST]");
        const nids = try tok.encodeAlloc(gpa, nb.items, true);
        defer gpa.free(nids);
        m.resetSlot(0);
        var npos: usize = 0;
        const nt0 = nowNs(io);
        while (npos < nids.len) {
            const ch = @min(nids.len - npos, m5.backend.gpu_rows);
            try m.forwardSlot(0, nids[npos .. npos + ch], npos + ch == nids.len);
            npos += ch;
        }
        const nt1 = nowNs(io);
        var out_ids: std.ArrayList(u32) = .empty;
        defer out_ids.deinit(gpa);
        var nt = m.slotArgmax(0);
        for (0..24) |_| {
            if (nt == 2) break;
            try out_ids.append(gpa, nt);
            try m.forwardSlot(0, &.{nt}, true);
            nt = m.slotArgmax(0);
        }
        const ntxt = try tok.decodeAlloc(gpa, out_ids.items);
        defer gpa.free(ntxt);
        std.debug.print("needle ({d} tok, {d:.3}s): {s}\n", .{ nids.len, @as(f64, @floatFromInt(nt1 - nt0)) / 1e9, ntxt });
    }

    // 4c. 8192-token prefill benchmark
    {
        const pf8_len: usize = 8192;
        const pf8 = try gpa.alloc(u32, pf8_len);
        defer gpa.free(pf8);
        for (0..pf8_len) |i| pf8[i] = ids[i % ids.len];
        m.resetSlot(0);
        const t8_0 = nowNs(io);
        var p8: usize = 0;
        while (p8 < pf8_len) {
            const ch = @min(pf8_len - p8, m5.backend.gpu_rows);
            try m.forwardSlot(0, pf8[p8 .. p8 + ch], p8 + ch == pf8_len);
            p8 += ch;
        }
        const t8_1 = nowNs(io);
        const s8 = @as(f64, @floatFromInt(t8_1 - t8_0)) / 1e9;
        std.debug.print("prefill_8192 (chunk={d}): {d:.3}s ({d:.1} tok/s)\n", .{ m5.backend.gpu_rows, s8, @as(f64, pf8_len) / s8 });
    }

    // 5. Raw GEMV microbenches (BF16, Q8, MXFP4)
    const blk0_w = m.model.blocks[0].mixer.gdp.wqkv_gate;
    const lm_w = m.model.lm_head;
    const sc = &m.scratch;
    const runLinearBench = struct {
        fn f(io_: std.Io, m_: *m5.backend.Metal, label: []const u8, w: mtl.Buffer, y: mtl.Buffer, f32_out: bool, M: u32, N: u32, K: u32, iters: usize) void {
            for (0..5) |_| {
                const cb = m_.queue.commandBuffer();
                const e = cb.compute(.serial);
                m_.k.linear(e, .{ .buf = m_.scratch.normed }, .{ .buf = w }, .{ .buf = y }, f32_out, M, N, K, 0, 0, 0, 0);
                e.end();
                cb.commit();
                cb.wait();
            }
            const t0 = nowNs(io_);
            const cb = m_.queue.commandBuffer();
            const e = cb.compute(.serial);
            for (0..iters) |_| {
                m_.k.linear(e, .{ .buf = m_.scratch.normed }, .{ .buf = w }, .{ .buf = y }, f32_out, M, N, K, 0, 0, 0, 0);
            }
            e.end();
            cb.commit();
            cb.wait();
            const t1 = nowNs(io_);
            const ms = @as(f64, @floatFromInt(t1 - t0)) / 1e6 / @as(f64, @floatFromInt(iters));
            const bytes = @as(f64, @floatFromInt(N)) * @as(f64, @floatFromInt(K)) * 2.0 + @as(f64, @floatFromInt(M)) * @as(f64, @floatFromInt(N)) * @as(f64, if (f32_out) 4.0 else 2.0);
            const flops = 2.0 * @as(f64, @floatFromInt(M)) * @as(f64, @floatFromInt(N)) * @as(f64, @floatFromInt(K));
            std.debug.print("micro {s} ({d}x{d}x{d}): {d:.3} ms | {d:.1} GB/s | {d:.2} TFLOPS\n", .{ label, M, N, K, ms, bytes / (ms * 1e6), flops / (ms * 1e9) });
        }
    }.f;
    const c = &m.model.c;
    const wqkv_n = c.gdpQkvDim() + c.gdpOutDim();
    runLinearBench(io, m, "wqkv_mv1", blk0_w, sc.qkv_gate, false, 1, wqkv_n, c.dim, 100);
    runLinearBench(io, m, "lm_mv1", lm_w, m.slots[0].logits, true, 1, c.vocab_size, c.dim, 30);
    runLinearBench(io, m, "wqkv_mm", blk0_w, sc.qkv_gate, false, m5.backend.gpu_rows, wqkv_n, c.dim, 20);
    const benchMv = struct {
        fn bf(io_: std.Io, m_: *m5.backend.Metal, label: []const u8, p: mtl.Pipeline, rptg: u32, w: mtl.Buffer, y: mtl.Buffer, N: u32, K: u32, iters: usize) void {
            const la: m5.kernels.LinearArgs = .{ .M = 1, .N = N, .K = K, .x_stride = K, .y_stride = N, .flags = 0, .clamp_scale = 0 };
            for (0..3) |_| {
                const cb = m_.queue.commandBuffer();
                const e = cb.compute(.serial);
                e.setPipeline(p);
                e.setBuffer(m_.scratch.normed, 0, 0);
                e.setBuffer(w, 0, 1);
                e.setBuffer(y, 0, 2);
                e.setValue(la, 3);
                e.dispatchGroups(mtl.Size.of((N + rptg - 1) / rptg, 1, 1), mtl.Size.of(128, 1, 1));
                e.end();
                cb.commit();
                cb.wait();
            }
            const t0 = nowNs(io_);
            const cb = m_.queue.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(p);
            e.setBuffer(m_.scratch.normed, 0, 0);
            e.setBuffer(w, 0, 1);
            e.setBuffer(y, 0, 2);
            e.setValue(la, 3);
            for (0..iters) |_| e.dispatchGroups(mtl.Size.of((N + rptg - 1) / rptg, 1, 1), mtl.Size.of(128, 1, 1));
            e.end();
            cb.commit();
            cb.wait();
            const ms = @as(f64, @floatFromInt(nowNs(io_) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));
            const bytes = @as(f64, @floatFromInt(N)) * @as(f64, @floatFromInt(K)) * 2.0;
            std.debug.print("  mv {s}: {d:.3} ms | {d:.1} GB/s\n", .{ label, ms, bytes / (ms * 1e6) });
        }
        fn q8(io_: std.Io, m_: *m5.backend.Metal, label: []const u8, p: mtl.Pipeline, rptg: u32, qm: m5.backend.Q8Mat, y: mtl.Buffer, N: u32, K: u32, iters: usize) void {
            const la: m5.kernels.LinearArgs = .{ .M = 1, .N = N, .K = K, .x_stride = K, .y_stride = N, .flags = 0, .clamp_scale = 0 };
            for (0..3) |_| {
                const cb = m_.queue.commandBuffer();
                const e = cb.compute(.serial);
                e.setPipeline(p);
                e.setBuffer(m_.scratch.normed, 0, 0);
                e.setBuffer(qm.q, 0, 1);
                e.setBuffer(qm.s, 0, 2);
                e.setBuffer(y, 0, 3);
                e.setValue(la, 4);
                e.dispatchGroups(mtl.Size.of((N + rptg - 1) / rptg, 1, 1), mtl.Size.of(128, 1, 1));
                e.end();
                cb.commit();
                cb.wait();
            }
            const t0 = nowNs(io_);
            const cb = m_.queue.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(p);
            e.setBuffer(m_.scratch.normed, 0, 0);
            e.setBuffer(qm.q, 0, 1);
            e.setBuffer(qm.s, 0, 2);
            e.setBuffer(y, 0, 3);
            e.setValue(la, 4);
            for (0..iters) |_| e.dispatchGroups(mtl.Size.of((N + rptg - 1) / rptg, 1, 1), mtl.Size.of(128, 1, 1));
            e.end();
            cb.commit();
            cb.wait();
            const ms = @as(f64, @floatFromInt(nowNs(io_) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));
            const bpw: f64 = if (qm.is_q4) (0.5 + 2.0 / 32.0) else (1.0 + 2.0 / 64.0);
            const bytes = @as(f64, @floatFromInt(N)) * @as(f64, @floatFromInt(K)) * bpw;
            std.debug.print("  mv {s}: {d:.3} ms | {d:.1} GB/s\n", .{ label, ms, bytes / (ms * 1e6) });
        }
        fn fp4(io_: std.Io, m_: *m5.backend.Metal, label: []const u8, p: mtl.Pipeline, rptg: u32, x: mtl.Buffer, wq: mtl.Buffer, ws: mtl.Buffer, y: mtl.Buffer, K: u32, N: u32, iters: usize) void {
            const topk: u32 = m_.model.c.num_experts_per_tok;
            const tids = m_.scratch.topk_ids.slice(u32, topk);
            for (0..topk) |i| tids[i] = @intCast(i * 47);
            const ma: m5.kernels.Mxfp4Args = .{ .K = K, .N = N, .topk = topk, .clamp_scale = 0 };
            for (0..3) |_| {
                const cb = m_.queue.commandBuffer();
                const e = cb.compute(.serial);
                e.setPipeline(p);
                e.setBuffer(x, 0, 0);
                e.setBuffer(wq, 0, 1);
                e.setBuffer(ws, 0, 2);
                e.setBuffer(m_.scratch.topk_ids, 0, 3);
                e.setBuffer(y, 0, 4);
                e.setValue(ma, 5);
                e.dispatchGroups(mtl.Size.of((N + rptg - 1) / rptg, topk, 1), mtl.Size.of(128, 1, 1));
                e.end();
                cb.commit();
                cb.wait();
            }
            const t0 = nowNs(io_);
            const cb = m_.queue.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(p);
            e.setBuffer(x, 0, 0);
            e.setBuffer(wq, 0, 1);
            e.setBuffer(ws, 0, 2);
            e.setBuffer(m_.scratch.topk_ids, 0, 3);
            e.setBuffer(y, 0, 4);
            e.setValue(ma, 5);
            for (0..iters) |_| e.dispatchGroups(mtl.Size.of((N + rptg - 1) / rptg, topk, 1), mtl.Size.of(128, 1, 1));
            e.end();
            cb.commit();
            cb.wait();
            const ms = @as(f64, @floatFromInt(nowNs(io_) - t0)) / 1e6 / @as(f64, @floatFromInt(iters));
            const bytes = @as(f64, @floatFromInt(topk)) * @as(f64, @floatFromInt(N)) * @as(f64, @floatFromInt(K)) * (17.0 / 32.0);
            std.debug.print("  mv {s}: {d:.3} ms | {d:.1} GB/s\n", .{ label, ms, bytes / (ms * 1e6) });
        }
    };
    benchMv.bf(io, m, "bf16_wqkv_c1", m.k.bf16_mv_bf16_c1, 4, blk0_w, sc.qkv_gate, wqkv_n, c.dim, 80);
    benchMv.bf(io, m, "bf16_wqkv_c2", m.k.bf16_mv_bf16_c2, 8, blk0_w, sc.qkv_gate, wqkv_n, c.dim, 80);
    benchMv.bf(io, m, "bf16_wqkv_c4", m.k.bf16_mv_bf16_c4, 16, blk0_w, sc.qkv_gate, wqkv_n, c.dim, 80);
    benchMv.bf(io, m, "bf16_wqkv_8l", m.k.bf16_mv_bf16_8l, 16, blk0_w, sc.qkv_gate, wqkv_n, c.dim, 80);
    benchMv.bf(io, m, "bf16_lm_c1", m.k.bf16_mv_f32_c1, 4, lm_w, m.slots[0].logits, c.vocab_size, c.dim, 20);
    benchMv.bf(io, m, "bf16_lm_c2", m.k.bf16_mv_f32_c2, 8, lm_w, m.slots[0].logits, c.vocab_size, c.dim, 20);
    benchMv.bf(io, m, "bf16_lm_8l", m.k.bf16_mv_f32_8l, 16, lm_w, m.slots[0].logits, c.vocab_size, c.dim, 20);
    if (m.q8) |*qs| {
        const wq0 = qs.blocks[0].wqkv_gate.?;
        if (wq0.is_q4) {
            benchMv.q8(io, m, "q4_wqkv_c1", m.k.q4_mv_bf16_c1, 4, wq0, sc.qkv_gate, wqkv_n, c.dim, 80);
            benchMv.q8(io, m, "q4_wqkv_c2", m.k.q4_mv_bf16_c2, 8, wq0, sc.qkv_gate, wqkv_n, c.dim, 80);
            benchMv.q8(io, m, "q4_wqkv_c4", m.k.q4_mv_bf16_c4, 16, wq0, sc.qkv_gate, wqkv_n, c.dim, 80);
        } else {
            benchMv.q8(io, m, "q8_wqkv_c1", m.k.q8_mv_bf16_c1, 4, wq0, sc.qkv_gate, wqkv_n, c.dim, 80);
            benchMv.q8(io, m, "q8_wqkv_c2", m.k.q8_mv_bf16_c2, 8, wq0, sc.qkv_gate, wqkv_n, c.dim, 80);
            benchMv.q8(io, m, "q8_wqkv_c4", m.k.q8_mv_bf16_c4, 16, wq0, sc.qkv_gate, wqkv_n, c.dim, 80);
        }
        benchMv.q8(io, m, "q8_lm_c1", m.k.q8_mv_f32_c1, 4, qs.lm_head.?, m.slots[0].logits, c.vocab_size, c.dim, 30);
        benchMv.q8(io, m, "q8_lm_c2", m.k.q8_mv_f32_c2, 8, qs.lm_head.?, m.slots[0].logits, c.vocab_size, c.dim, 30);
        benchMv.q8(io, m, "q8_lm_c4", m.k.q8_mv_f32_c4, 16, qs.lm_head.?, m.slots[0].logits, c.vocab_size, c.dim, 30);
    }
    for (m.model.blocks) |*bw| {
        if (bw.ffn == .moe) {
            const mw = &bw.ffn.moe;
            const L = m.model.c.expert_latent_dim;
            const I = m.model.c.expert_hidden_dim;
            benchMv.fp4(io, m, "fp4_w1_c1", m.k.mxfp4_mv1_w1, 16, sc.latent_in, mw.e_w1_q, mw.e_w1_s, sc.moe_mid, L, I, 100);
            benchMv.fp4(io, m, "fp4_w1_c2", m.k.mxfp4_mv1_w1_c2, 32, sc.latent_in, mw.e_w1_q, mw.e_w1_s, sc.moe_mid, L, I, 100);
            benchMv.fp4(io, m, "fp4_w1_c4", m.k.mxfp4_mv1_w1_c4, 64, sc.latent_in, mw.e_w1_q, mw.e_w1_s, sc.moe_mid, L, I, 100);
            benchMv.fp4(io, m, "fp4_w2_c1", m.k.mxfp4_mv1_w2, 16, sc.moe_mid, mw.e_w2_q, mw.e_w2_s, sc.moe_out, I, L, 100);
            benchMv.fp4(io, m, "fp4_w2_c2", m.k.mxfp4_mv1_w2_c2, 32, sc.moe_mid, mw.e_w2_q, mw.e_w2_s, sc.moe_out, I, L, 100);
            benchMv.fp4(io, m, "fp4_w2_c4", m.k.mxfp4_mv1_w2_c4, 64, sc.moe_mid, mw.e_w2_q, mw.e_w2_s, sc.moe_out, I, L, 100);
            if (m.k.use_nax) {
                const M_mm: u32 = m5.backend.gpu_rows;
                // MXFP4 NAX grouped prefill microbench (synthetic uniform routing across experts)
                const pairs_tot = M_mm * c.num_experts_per_tok;
                const mt: u32 = @min(c.num_experts, pairs_tot) + pairs_tot / 64;
                const sl_buf = sc.plan_slots.slice(u32, mt * 3);
                const ns_buf = sc.plan_nslots.slice(u32, 1);
                const pr_buf = sc.plan_pairs.slice(u32, pairs_tot);
                for (0..pairs_tot) |pi| pr_buf[pi] = @intCast(pi);
                var ti_u: u32 = 0;
                const per_e: u32 = pairs_tot / c.num_experts;
                for (0..c.num_experts) |ei| {
                    var rem = per_e;
                    var off: u32 = @intCast(ei * per_e);
                    while (rem > 0) {
                        const rn = @min(rem, 64);
                        sl_buf[ti_u * 3 + 0] = @intCast(ei);
                        sl_buf[ti_u * 3 + 1] = off;
                        sl_buf[ti_u * 3 + 2] = rn;
                        ti_u += 1;
                        off += rn;
                        rem -= rn;
                    }
                }
                ns_buf[0] = ti_u;
                inline for (.{
                    .{ "moe_w1_tg64", m.k.mxfp4_nax64_w1.?, sc.latent_in, mw.e_w1_q, mw.e_w1_s, sc.moe_mid, L, I, 64, 128 },
                    .{ "moe_w2_tg64", m.k.mxfp4_nax64_w2.?, sc.moe_mid, mw.e_w2_q, mw.e_w2_s, sc.moe_out, I, L, 64, 128 },
                }) |mc| {
                    const ma: m5.kernels.Mxfp4Args = .{ .K = mc[6], .N = mc[7], .topk = c.num_experts_per_tok, .clamp_scale = c.clamp_scale };
                    for (0..2) |_| {
                        const cb = m.queue.commandBuffer();
                        const e = cb.compute(.serial);
                        e.setPipeline(mc[1]);
                        e.setBuffer(mc[2], 0, 0);
                        e.setBuffer(mc[3], 0, 1);
                        e.setBuffer(mc[4], 0, 2);
                        e.setBuffer(sc.plan_slots, 0, 3);
                        e.setBuffer(sc.plan_nslots, 0, 4);
                        e.setBuffer(sc.plan_pairs, 0, 5);
                        e.setBuffer(mc[5], 0, 6);
                        e.setValue(ma, 7);
                        e.dispatchGroups(mtl.Size.of((mc[7] + mc[8] - 1) / mc[8], ti_u, 1), mtl.Size.of(mc[9], 1, 1));
                        e.end();
                        cb.commit();
                        cb.wait();
                    }
                    const ta = nowNs(io);
                    const cb = m.queue.commandBuffer();
                    const e = cb.compute(.serial);
                    e.setPipeline(mc[1]);
                    e.setBuffer(mc[2], 0, 0);
                    e.setBuffer(mc[3], 0, 1);
                    e.setBuffer(mc[4], 0, 2);
                    e.setBuffer(sc.plan_slots, 0, 3);
                    e.setBuffer(sc.plan_nslots, 0, 4);
                    e.setBuffer(sc.plan_pairs, 0, 5);
                    e.setBuffer(mc[5], 0, 6);
                    e.setValue(ma, 7);
                    for (0..10) |_| e.dispatchGroups(mtl.Size.of((mc[7] + mc[8] - 1) / mc[8], ti_u, 1), mtl.Size.of(mc[9], 1, 1));
                    e.end();
                    cb.commit();
                    cb.wait();
                    const ms = @as(f64, @floatFromInt(nowNs(io) - ta)) / 1e6 / 10.0;
                    const tflops = 2.0 * @as(f64, @floatFromInt(pairs_tot)) * @as(f64, @floatFromInt(mc[6])) * @as(f64, @floatFromInt(mc[7])) / (ms * 1e9);
                    std.debug.print("  mm {s}: {d:.3} ms | {d:.2} TFLOPS\n", .{ mc[0], ms, tflops });
                }
            }
            break;
        }
    }
}

fn runLongDsaBench(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !void {
    const max_ctx: u32 = 1048576;
    const m = try m5.backend.Metal.initWith(gpa, io, dir, 1, max_ctx, .{ .load_mtp = false, .load_vision = false });
    defer m.deinit();
    const c = &m.model.c;
    const sc = &m.scratch;
    const sl = &m.slots[0];
    const dsa_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.dsa_head_dim * c.dsa_n_heads)));

    const iq = sc.idx_q.slice(u16, 16 * c.dsa_n_heads * 128);
    for (0..iq.len) |i| {
        const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((i *% 2654435761) & 1023)) - 512)) / 256.0;
        iq[i] = @truncate(@as(u32, @bitCast(v)) >> 16);
    }
    const iw = sc.idx_w.slice(f32, 16 * c.dsa_n_heads);
    for (0..iw.len) |i| iw[i] = 0.25 + @as(f32, @floatFromInt(i & 7)) * 0.1;

    if (m.ik_q8) {
        const ik8 = sl.ik_cache.slice(i8, @as(usize, max_ctx) * 128);
        const iks = sl.ik_scale.?.slice(f32, max_ctx);
        for (0..max_ctx) |j| {
            iks[j] = 0.015;
            const base = j * 128;
            for (0..128) |d| ik8[base + d] = @intCast(@as(i32, @intCast(((j *% 131 +% d *% 17) & 255))) - 128);
        }
    } else {
        const ik = sl.ik_cache.slice(u16, @as(usize, max_ctx) * 128);
        for (0..ik.len) |i| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((i *% 1103515245) & 511)) - 256)) / 128.0;
            ik[i] = @truncate(@as(u32, @bitCast(v)) >> 16);
        }
    }

    const ref_idx = try gpa.alloc(u32, 8 * c.dsa_topk);
    defer gpa.free(ref_idx);
    const got_idx = try gpa.alloc(u32, 8 * c.dsa_topk);
    defer gpa.free(got_idx);

    std.debug.print("=== 1M-Context DSA Scores & Parallel Top-K Parity/Timing (ik_q8={}) ===\n", .{m.ik_q8});
    for ([_]u32{ 16384, 262144, 1048560 }) |kv_len| {
        for ([_]u32{ 1, 4, 8 }) |br| {
            const pos = kv_len - br;
            const max_kv = pos + br;
            const sargs: m5.kernels.DsaScoreArgs = .{ .rows = br, .pos = pos, .row_off = 0, .stride = m.score_stride, .n_heads = c.dsa_n_heads, .scale = dsa_scale };
            const targs: m5.kernels.DsaTopkArgs = .{ .rows = br, .pos = pos, .row_off = 0, .stride = m.score_stride, .topk = c.dsa_topk };

            const cb0 = m.queue.commandBuffer();
            const e0 = cb0.compute(.serial);
            if (m.ik_q8) {
                e0.setPipeline(m.k.dsa_scores_ik8);
                e0.setBuffer(sc.idx_q, 0, 0);
                e0.setBuffer(sc.idx_w, 0, 1);
                e0.setBuffer(sl.ik_cache, 0, 2);
                e0.setBuffer(sl.ik_scale.?, 0, 3);
                e0.setBuffer(sc.dsa_scores, 0, 4);
                e0.setValue(sargs, 5);
            } else {
                e0.setPipeline(m.k.dsa_scores);
                e0.setBuffer(sc.idx_q, 0, 0);
                e0.setBuffer(sc.idx_w, 0, 1);
                e0.setBuffer(sl.ik_cache, 0, 2);
                e0.setBuffer(sc.dsa_scores, 0, 3);
                e0.setValue(sargs, 4);
            }
            e0.dispatchGroups(mtl.Size.of((max_kv + 3) / 4, br, 1), mtl.Size.of(128, 1, 1));
            e0.setPipeline(m.k.dsa_topk);
            e0.setBuffer(sc.dsa_scores, 0, 0);
            e0.setBuffer(sc.topk_idx, 0, 1);
            e0.setValue(targs, 2);
            e0.dispatchGroups(mtl.Size.of(br, 1, 1), mtl.Size.of(256, 1, 1));
            e0.end();
            cb0.commit();
            cb0.wait();
            @memcpy(ref_idx[0 .. br * c.dsa_topk], sc.topk_idx.slice(u32, br * c.dsa_topk));

            @memset(sc.topk_idx.slice(u32, br * c.dsa_topk), 0);
            const cb1 = m.queue.commandBuffer();
            const e1 = cb1.compute(.concurrent);
            m5.encode.encodeDsaScores(&m.k, e1, sc, sl.ik_cache, 0, sl.ik_scale, 0, br, pos, 0, max_kv, m.score_stride, c.dsa_n_heads, dsa_scale);
            e1.barrier();
            m5.encode.encodeDsaTopk(&m.k, e1, sc, br, pos, 0, max_kv, m.score_stride, c.dsa_topk);
            e1.end();
            cb1.commit();
            cb1.wait();
            @memcpy(got_idx[0 .. br * c.dsa_topk], sc.topk_idx.slice(u32, br * c.dsa_topk));

            var mm: usize = 0;
            for (0..br * c.dsa_topk) |i| if (ref_idx[i] != got_idx[i]) {
                mm += 1;
            };
            const reps: usize = if (kv_len >= 1000000) 5 else 10;
            const ts0 = nowNs(io);
            for (0..reps) |_| {
                const cb = m.queue.commandBuffer();
                const e = cb.compute(.concurrent);
                m5.encode.encodeDsaScores(&m.k, e, sc, sl.ik_cache, 0, sl.ik_scale, 0, br, pos, 0, max_kv, m.score_stride, c.dsa_n_heads, dsa_scale);
                e.end();
                cb.commit();
                cb.wait();
            }
            const sc_ms = @as(f64, @floatFromInt(nowNs(io) - ts0)) / 1e6 / @as(f64, @floatFromInt(reps));
            const tt0 = nowNs(io);
            for (0..reps) |_| {
                const cb = m.queue.commandBuffer();
                const e = cb.compute(.concurrent);
                m5.encode.encodeDsaTopk(&m.k, e, sc, br, pos, 0, max_kv, m.score_stride, c.dsa_topk);
                e.end();
                cb.commit();
                cb.wait();
            }
            const tk_ms = @as(f64, @floatFromInt(nowNs(io) - tt0)) / 1e6 / @as(f64, @floatFromInt(reps));
            std.debug.print("long kv={d:7} M={d}: exact={} mm={d} | scores={d:.3} ms topk={d:.3} ms\n", .{ kv_len, br, mm == 0, mm, sc_ms, tk_ms });
            if (mm != 0) return error.LongDsaMismatch;
        }
    }
}
