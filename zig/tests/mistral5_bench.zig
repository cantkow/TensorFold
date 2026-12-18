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
        try runVerify(gpa, io, dir, &tok);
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
                // MXFP4 NAX grouped prefill microbench (uses synthetic uniform routing: 64 pairs/expert across 256 experts)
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

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn medianMs(vals: []f64) f64 {
    std.mem.sort(f64, vals, {}, std.sort.asc(f64));
    return vals[vals.len / 2];
}

fn prefillBoth(m: *m5.backend.Metal, ids: []const u32, want_mtp_slot1: bool) !void {
    m.resetSlot(0);
    m.resetSlot(1);
    var pos: usize = 0;
    while (pos < ids.len) {
        const ch = @min(ids.len - pos, m5.backend.gpu_rows);
        const end = pos + ch;
        const is_last = (end == ids.len);
        try m.forwardSlotEx(0, ids[pos..end], .{ .need_logits = is_last });
        const mtp_end = if (want_mtp_slot1) @min(end, ids.len - 1) else pos;
        const mtp_follow: []const u32 = if (want_mtp_slot1 and mtp_end > pos) ids[pos + 1 .. mtp_end + 1] else &.{};
        try m.forwardSlotEx(1, ids[pos..end], .{
            .need_logits = is_last,
            .save_last_h = want_mtp_slot1 and is_last,
            .mtp_follow = mtp_follow,
        });
        pos = end;
    }
}

fn checkVerifyParity(gpa: std.mem.Allocator, m: *m5.backend.Metal, label: []const u8, prompt: []const u32, probe: [4]u32, check_rollback: bool) !void {
    const vocab = m.model.c.vocab_size;
    var ref_logits: [4][]f32 = undefined;
    for (0..4) |r| ref_logits[r] = try gpa.alloc(f32, vocab);
    defer for (0..4) |r| gpa.free(ref_logits[r]);

    try prefillBoth(m, prompt, false);
    for (0..4) |r| {
        try m.forwardSlot(0, &.{probe[r]}, true);
        @memcpy(ref_logits[r], m.slotLogits(0));
    }

    var all_zero = true;
    var max_overall: f32 = 0;
    for ([_]u32{ 1, 2, 3, 4 }) |width| {
        if (width > 1) {
            m.resetSlot(1);
            var pos: usize = 0;
            while (pos < prompt.len) {
                const ch = @min(prompt.len - pos, m5.backend.gpu_rows);
                try m.forwardSlot(1, prompt[pos .. pos + ch], pos + ch == prompt.len);
                pos += ch;
            }
        }
        m.slots[1].last_verify_start = m.slots[1].pos;
        m.slots[1].last_verify_rows = width;
        try m.forwardSlotEx(1, probe[0..width], .{ .need_logits = true, .all_logits = true, .save_hist = width > 1 });
        var wmax: f32 = 0;
        var arg_mismatch: u32 = 0;
        var worst_r: u32 = 0;
        var worst_i: usize = 0;
        for (0..width) |r| {
            const got = m.slotLogitsRow(1, @intCast(r));
            const ref = ref_logits[r];
            for (0..vocab) |i| {
                const d = @abs(got[i] - ref[i]);
                if (d > wmax or std.math.isNan(d)) {
                    wmax = d;
                    worst_r = @intCast(r);
                    worst_i = i;
                }
            }
            if (m.slotArgmaxRow(1, @intCast(r)) != m5.backend.greedy(ref)) arg_mismatch += 1;
        }
        if (wmax != 0 or arg_mismatch != 0) all_zero = false;
        if (wmax > max_overall) max_overall = wmax;
        if (wmax != 0 or arg_mismatch != 0) {
            std.debug.print("  MISMATCH {s} M={d}: max_abs={e:.4} (row={d} idx={d} got={d:.6} ref={d:.6}) arg_mm={d}\n", .{
                label, width, wmax, worst_r, worst_i, m.slotLogitsRow(1, worst_r)[worst_i], ref_logits[worst_r][worst_i], arg_mismatch,
            });
        }
    }
    std.debug.print("parity {s} (pos={d}): exact={} max_abs={e:.3}\n", .{ label, prompt.len, all_zero, max_overall });
    if (!all_zero) return error.VerifyParityMismatch;

    if (check_rollback) {
        for ([_]u32{ 1, 2, 3 }) |keep_n| {
            m.resetSlot(1);
            var pos: usize = 0;
            while (pos < prompt.len) {
                const ch = @min(prompt.len - pos, m5.backend.gpu_rows);
                try m.forwardSlot(1, prompt[pos .. pos + ch], pos + ch == prompt.len);
                pos += ch;
            }
            m.slots[1].last_verify_start = m.slots[1].pos;
            m.slots[1].last_verify_rows = 4;
            try m.forwardSlotEx(1, &probe, .{ .need_logits = true, .all_logits = true, .save_hist = true });
            try m.keepSlot(1, keep_n);
            try m.forwardSlot(1, &.{probe[keep_n]}, true);
            const got = m.slotLogits(1);
            const ref = ref_logits[keep_n];
            var rmax: f32 = 0;
            for (0..vocab) |i| {
                const d = @abs(got[i] - ref[i]);
                if (d > rmax or std.math.isNan(d)) rmax = d;
            }
            std.debug.print("rollback {s} (pos={d}) keep={d}: exact={} max_abs={e:.3}\n", .{ label, prompt.len, keep_n, rmax == 0, rmax });
            if (rmax != 0) return error.RollbackParityMismatch;
        }
    }
}

fn checkMtpPrompt(gpa: std.mem.Allocator, io: std.Io, m: *m5.backend.Metal, label: []const u8, prompt: []const u32, n_gen: usize) !void {
    const ref_toks = try gpa.alloc(u32, n_gen);
    defer gpa.free(ref_toks);
    const spec_toks = try gpa.alloc(u32, n_gen);
    defer gpa.free(spec_toks);

    // Reference plain M=1
    m.resetSlot(0);
    try m.forwardSlot(0, prompt, true);
    var cur = m.slotArgmax(0);
    ref_toks[0] = cur;
    const tp0 = nowNs(io);
    for (1..n_gen) |i| {
        try m.forwardSlot(0, &.{cur}, true);
        cur = m.slotArgmax(0);
        ref_toks[i] = cur;
    }
    const plain_s = @as(f64, @floatFromInt(nowNs(io) - tp0)) / 1e9;

    // Speculative MTP-3
    try prefillBoth(m, prompt, true);
    var pending = m.slotArgmax(1);
    spec_toks[0] = pending;
    var emitted: usize = 1;
    var follow_buf: [4]u32 = .{ pending, 0, 0, 0 };
    var follow_len: usize = 1;
    var prop: [3]u32 = .{ 0, 0, 0 };
    var acc: [3]u32 = .{ 0, 0, 0 };
    var rounds: u32 = 0;

    const ts0 = nowNs(io);
    while (emitted < n_gen) {
        const want_d: u32 = @intCast(@min(@as(usize, m.mtp_depth), n_gen - emitted - 1));
        const drafted = try m.draftSlot(1, follow_buf[0..follow_len], want_d);
        var win: [4]u32 = undefined;
        win[0] = pending;
        for (drafted, 0..) |dt, di| {
            win[1 + di] = dt;
            prop[di] += 1;
        }
        const width: u32 = @intCast(1 + drafted.len);
        m.slots[1].last_verify_start = m.slots[1].pos;
        m.slots[1].last_verify_rows = width;
        try m.forwardSlotEx(1, win[0..width], .{ .need_logits = true, .all_logits = true, .save_hist = width > 1, .save_last_h = true });
        var kept: u32 = 1;
        var next_tok = m.slotArgmaxRow(1, 0);
        follow_buf[0] = next_tok;
        var d_idx: usize = 0;
        while (d_idx < drafted.len and next_tok == drafted[d_idx]) : (d_idx += 1) {
            acc[d_idx] += 1;
            if (emitted < n_gen) {
                spec_toks[emitted] = next_tok;
                emitted += 1;
            }
            kept += 1;
            next_tok = m.slotArgmaxRow(1, kept - 1);
            follow_buf[kept - 1] = next_tok;
        }
        if (emitted < n_gen) {
            spec_toks[emitted] = next_tok;
            emitted += 1;
        }
        try m.keepSlot(1, kept);
        pending = next_tok;
        follow_len = kept;
        rounds += 1;
    }
    const spec_s = @as(f64, @floatFromInt(nowNs(io) - ts0)) / 1e9;

    var mismatches: usize = 0;
    for (0..n_gen) |i| {
        if (ref_toks[i] != spec_toks[i]) {
            if (mismatches < 5) std.debug.print("  MTP MISMATCH {s} idx={d}: spec={d} ref={d}\n", .{ label, i, spec_toks[i], ref_toks[i] });
            mismatches += 1;
        }
    }
    const p_tps = @as(f64, @floatFromInt(n_gen - 1)) / plain_s;
    const s_tps = @as(f64, @floatFromInt(n_gen - 1)) / spec_s;
    const r0 = if (prop[0] > 0) 100.0 * @as(f64, @floatFromInt(acc[0])) / @as(f64, @floatFromInt(prop[0])) else 0;
    const r1 = if (prop[1] > 0) 100.0 * @as(f64, @floatFromInt(acc[1])) / @as(f64, @floatFromInt(prop[1])) else 0;
    const r2 = if (prop[2] > 0) 100.0 * @as(f64, @floatFromInt(acc[2])) / @as(f64, @floatFromInt(prop[2])) else 0;
    std.debug.print("mtp {s} ({d} tok, {d} rnd, {d:.2} tok/rnd): exact={} plain={d:.1} tok/s spec={d:.1} tok/s ({d:.2}x) d0={d}/{d}({d:.0}%) d1={d}/{d}({d:.0}%) d2={d}/{d}({d:.0}%)\n", .{
        label,           n_gen,   rounds, @as(f64, @floatFromInt(n_gen - 1)) / @as(f64, @floatFromInt(rounds)),
        mismatches == 0, p_tps,   s_tps,  s_tps / p_tps,
        acc[0],          prop[0], r0,     acc[1],
        prop[1],         r1,      acc[2], prop[2],
        r2,
    });
    if (mismatches != 0) return error.MtpParityMismatch;
}

fn runVerify(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, tok: *tk_mod.Tekken) !void {
    std.debug.print("=== Mistral 5 MTP-3 + Vision verify & timing ===\n", .{});
    const m = try m5.backend.Metal.initWith(gpa, io, dir, 2, 4096, .{
        .load_mtp = true,
        .load_vision = true,
        .vis_image_tokens = 3025,
    });
    defer m.deinit();

    const base_str = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"none\"}[/MODEL_SETTINGS][INST]Write a clean Python function implementing binary search on a sorted list of integers, including docstring, type hints, and edge case handling for empty lists.[/INST]";
    const base_ids = try tok.encodeAlloc(gpa, base_str, true);
    defer gpa.free(base_ids);

    // Build probe tokens that look like real continuation tokens (diverse IDs).
    m.resetSlot(0);
    try m.forwardSlot(0, base_ids, true);
    const t0 = m.slotArgmax(0);
    try m.forwardSlot(0, &.{t0}, true);
    const t1 = m.slotArgmax(0);
    try m.forwardSlot(0, &.{t1}, true);
    const t2 = m.slotArgmax(0);
    const probe: [4]u32 = .{ t0, t1, t2, 12345 };

    // 1. M=1..4 exact parity + rollback
    try checkVerifyParity(gpa, m, "short", base_ids, probe, true);

    const p126 = try gpa.alloc(u32, 126);
    defer gpa.free(p126);
    for (0..126) |i| p126[i] = base_ids[i % base_ids.len];
    try checkVerifyParity(gpa, m, "cross128", p126, probe, false);

    const p2046 = try gpa.alloc(u32, 2046);
    defer gpa.free(p2046);
    for (0..2046) |i| p2046[i] = base_ids[i % base_ids.len];
    try checkVerifyParity(gpa, m, "cross2048", p2046, probe, true);
    // Repeat cross2048 M=3 15x to guard against any sparse/layernorm nondeterminism.
    {
        m.resetSlot(0);
        try m.forwardSlot(0, p2046, true);
        for (0..3) |r| try m.forwardSlot(0, &.{probe[r]}, true);
        const ref_v = m.slotLogits(0)[1628];
        for (0..15) |it| {
            m.resetSlot(1);
            try m.forwardSlot(1, p2046, true);
            try m.forwardSlotEx(1, probe[0..3], .{ .need_logits = true, .all_logits = true, .save_hist = true });
            const got_v = m.slotLogitsRow(1, 2)[1628];
            if (got_v != ref_v) {
                std.debug.print("  REPEAT MISMATCH it={d}: got={d:.6} ref={d:.6}\n", .{ it, got_v, ref_v });
                return error.VerifyParityMismatch;
            }
        }
        std.debug.print("parity cross2048_repeat (15x): exact=true ref={d:.6}\n", .{ref_v});
    }

    // 2. MTP-3 acceptance + parity (Q4 draft lm_head vs Q8 draft lm_head, plus depth=2)
    try checkMtpPrompt(gpa, io, m, "code_q4_d3", base_ids, 64);

    const reason_str = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. Explain step by step how much the ball costs.[/INST]";
    const reason_ids = try tok.encodeAlloc(gpa, reason_str, true);
    defer gpa.free(reason_ids);
    try checkMtpPrompt(gpa, io, m, "reason_q4_d3", reason_ids, 64);

    m.mtp_depth = 2;
    try checkMtpPrompt(gpa, io, m, "code_q4_d2", base_ids, 64);
    try checkMtpPrompt(gpa, io, m, "reason_q4_d2", reason_ids, 64);
    m.mtp_depth = 3;

    if (m.q8) |*qs| {
        const saved_q4 = qs.lm_head_q4;
        qs.lm_head_q4 = null;
        try checkMtpPrompt(gpa, io, m, "code_q8_d3", base_ids, 64);
        try checkMtpPrompt(gpa, io, m, "reason_q8_d3", reason_ids, 64);
        qs.lm_head_q4 = saved_q4;
    }

    // 3. Detailed cost measurements (for win_costs & mtp_step_ms)
    var samples: [11]f64 = undefined;
    for ([_]u32{ 1, 2, 3, 4 }) |w| {
        m.resetSlot(0);
        try m.forwardSlot(0, base_ids, true);
        for (0..3) |_| {
            m.slots[0].last_verify_start = m.slots[0].pos;
            m.slots[0].last_verify_rows = w;
            try m.forwardSlotEx(0, probe[0..w], .{ .need_logits = true, .all_logits = true, .save_hist = w > 1, .save_last_h = true });
            try m.keepSlot(0, 1);
        }
        for (0..samples.len) |si| {
            m.slots[0].last_verify_start = m.slots[0].pos;
            m.slots[0].last_verify_rows = w;
            const ta = nowNs(io);
            try m.forwardSlotEx(0, probe[0..w], .{ .need_logits = true, .all_logits = true, .save_hist = w > 1, .save_last_h = true });
            samples[si] = @as(f64, @floatFromInt(nowNs(io) - ta)) / 1e6;
            try m.keepSlot(0, 1);
        }
        std.debug.print("cost verify_short M={d}: {d:.3} ms (median)\n", .{ w, medianMs(&samples) });
    }
    // Sparse verify cost (pos ~ 2100)
    for ([_]u32{ 1, 2, 3, 4 }) |w| {
        m.resetSlot(0);
        var pos: usize = 0;
        while (pos < p2046.len) {
            const ch = @min(p2046.len - pos, m5.backend.gpu_rows);
            try m.forwardSlot(0, p2046[pos .. pos + ch], pos + ch == p2046.len);
            pos += ch;
        }
        for (0..samples.len) |si| {
            m.slots[0].last_verify_start = m.slots[0].pos;
            m.slots[0].last_verify_rows = w;
            const ta = nowNs(io);
            try m.forwardSlotEx(0, probe[0..w], .{ .need_logits = true, .all_logits = true, .save_hist = w > 1, .save_last_h = true });
            samples[si] = @as(f64, @floatFromInt(nowNs(io) - ta)) / 1e6;
            try m.keepSlot(0, 1);
        }
        std.debug.print("cost verify_sparse M={d}: {d:.3} ms (median)\n", .{ w, medianMs(&samples) });
    }
    // Rollback cost (deferred: measures verify M=1 after keep=1 vs after keep=4)
    m.resetSlot(0);
    try m.forwardSlot(0, base_ids, true);
    for (0..samples.len) |si| {
        m.slots[0].last_verify_start = m.slots[0].pos;
        m.slots[0].last_verify_rows = 4;
        try m.forwardSlotEx(0, &probe, .{ .need_logits = true, .all_logits = true, .save_hist = true });
        try m.keepSlot(0, 1);
        const ta = nowNs(io);
        try m.forwardSlotEx(0, probe[0..4], .{ .need_logits = true, .all_logits = true, .save_hist = true });
        samples[si] = @as(f64, @floatFromInt(nowNs(io) - ta)) / 1e6;
        try m.keepSlot(0, 1);
    }
    std.debug.print("cost verify_M4_with_deferred_rollback: {d:.3} ms (median, ssm={d:.1} MiB conv={d:.2} MiB)\n", .{
        medianMs(&samples),
        @as(f64, @floatFromInt(m.ssm_bytes)) / (1024.0 * 1024.0),
        @as(f64, @floatFromInt(m.conv_bytes)) / (1024.0 * 1024.0),
    });

    // Q4 draft lm_head kernel microbench (c1/c2/c4) + Q8 lm_head r4 microbench
    if (m.q8) |*qs| {
        const la1: m5.kernels.LinearArgs = .{ .M = 1, .N = m.model.c.vocab_size, .K = m.model.c.dim, .x_stride = m.model.c.dim, .y_stride = m.model.c.vocab_size, .flags = 0, .clamp_scale = 0 };
        if (qs.lm_head_q4) |qm4| {
            inline for (.{ .{ "q4_lm_c1", m.k.q4_mv_f32_c1, 4 }, .{ "q4_lm_c2", m.k.q4_mv_f32_c2, 8 }, .{ "q4_lm_c4", m.k.q4_mv_f32_c4, 16 } }) |cfg_| {
                for (0..3) |_| {
                    const cb = m.queue.commandBuffer();
                    const e = cb.compute(.serial);
                    e.setPipeline(cfg_[1]);
                    e.setBuffer(m.scratch.normed, 0, 0);
                    e.setBuffer(qm4.q, 0, 1);
                    e.setBuffer(qm4.s, 0, 2);
                    e.setBuffer(m.slots[0].logits, 0, 3);
                    e.setValue(la1, 4);
                    e.dispatchGroups(mtl.Size.of((m.model.c.vocab_size + cfg_[2] - 1) / cfg_[2], 1, 1), mtl.Size.of(128, 1, 1));
                    e.end();
                    cb.commit();
                    cb.wait();
                }
                const ta = nowNs(io);
                const cb = m.queue.commandBuffer();
                const e = cb.compute(.serial);
                e.setPipeline(cfg_[1]);
                e.setBuffer(m.scratch.normed, 0, 0);
                e.setBuffer(qm4.q, 0, 1);
                e.setBuffer(qm4.s, 0, 2);
                e.setBuffer(m.slots[0].logits, 0, 3);
                e.setValue(la1, 4);
                for (0..30) |_| e.dispatchGroups(mtl.Size.of((m.model.c.vocab_size + cfg_[2] - 1) / cfg_[2], 1, 1), mtl.Size.of(128, 1, 1));
                e.end();
                cb.commit();
                cb.wait();
                const ms = @as(f64, @floatFromInt(nowNs(io) - ta)) / 1e6 / 30.0;
                const bytes = @as(f64, @floatFromInt(m.model.c.vocab_size)) * @as(f64, @floatFromInt(m.model.c.dim)) * (18.0 / 32.0);
                std.debug.print("micro {s}: {d:.3} ms | {d:.1} GB/s\n", .{ cfg_[0], ms, bytes / (ms * 1e6) });
            }
        }
        if (qs.lm_head) |qm8| {
            for ([_]u32{ 1, 2, 3, 4 }) |M_| {
                const lam: m5.kernels.LinearArgs = .{ .M = M_, .N = m.model.c.vocab_size, .K = m.model.c.dim, .x_stride = m.model.c.dim, .y_stride = m.model.c.vocab_size, .flags = 0, .clamp_scale = 0 };
                const p = if (M_ == 1) m.k.q8_mv_f32_c1 else m.k.q8_mv_f32_r4;
                const ta = nowNs(io);
                const cb = m.queue.commandBuffer();
                const e = cb.compute(.serial);
                e.setPipeline(p);
                e.setBuffer(m.scratch.normed, 0, 0);
                e.setBuffer(qm8.q, 0, 1);
                e.setBuffer(qm8.s, 0, 2);
                e.setBuffer(m.slots[0].logits, 0, 3);
                e.setValue(lam, 4);
                for (0..20) |_| e.dispatchGroups(mtl.Size.of((m.model.c.vocab_size + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
                e.end();
                cb.commit();
                cb.wait();
                std.debug.print("micro q8_lm M={d}: {d:.3} ms\n", .{ M_, @as(f64, @floatFromInt(nowNs(io) - ta)) / 1e6 / 20.0 });
            }
        }
    }

    // Draft cost vs depth (k_rows = 1 and k_rows = 4)
    for ([_]u32{ 1, 4 }) |kr| {
        for ([_]u32{ 0, 1, 2, 3 }) |d| {
            try prefillBoth(m, base_ids, true);
            m.slots[1].last_verify_start = m.slots[1].pos;
            m.slots[1].last_verify_rows = 4;
            try m.forwardSlotEx(1, &probe, .{ .need_logits = true, .all_logits = true, .save_hist = true, .save_last_h = true });
            const saved_mtp_pos = m.slots[1].mtp_pos;
            for (0..3) |_| {
                m.slots[1].mtp_pos = saved_mtp_pos;
                _ = try m.draftSlot(1, probe[0..kr], d);
            }
            for (0..samples.len) |si| {
                m.slots[1].mtp_pos = saved_mtp_pos;
                const ta = nowNs(io);
                _ = try m.draftSlot(1, probe[0..kr], d);
                samples[si] = @as(f64, @floatFromInt(nowNs(io) - ta)) / 1e6;
            }
            std.debug.print("cost draft k={d} depth={d}: {d:.3} ms (median)\n", .{ kr, d, medianMs(&samples) });
        }
    }

    // 4. Vision encoder NAX vs fallback parity & timing
    const vw = &(m.model.vision orelse return error.NoVisionWeights);
    const vs = &(m.vis_scratch orelse return error.NoVisionScratch);
    const dst = m.slots[0].vis_emb orelse return error.NoVisionBuf;
    const raw_pw: usize = 3 * @as(usize, m.model.c.vis_patch) * m.model.c.vis_patch;
    const max_pix = try gpa.alloc(f32, @as(usize, 110 * 110) * raw_pw);
    defer gpa.free(max_pix);
    for (0..max_pix.len) |i| {
        const v: u16 = @truncate((i *% 2654435761) >> 16);
        max_pix[i] = (@as(f32, @floatFromInt(v)) / 65535.0) * 2.0 - 1.0;
    }

    // 12x12 = 144 patches (non-multiple of 64) -> 36 merged tokens
    const gh12: u32 = 12;
    const gw12: u32 = 12;
    const out12_n: usize = @as(usize, (gh12 / 2) * (gw12 / 2)) * m.model.c.dim;
    const nax_out = try gpa.alloc(f32, out12_n);
    defer gpa.free(nax_out);
    const ref_out = try gpa.alloc(f32, out12_n);
    defer gpa.free(ref_out);

    const orig_nax = m.k.use_nax;
    m.k.use_nax = true;
    try m.encodeVisionImage(vw, vs, dst, 0, max_pix[0 .. gh12 * gw12 * raw_pw], gh12, gw12);
    for (0..out12_n) |i| nax_out[i] = bf16ToF32(dst.slice(u16, out12_n)[i]);
    m.k.use_nax = false;
    try m.encodeVisionImage(vw, vs, dst, 0, max_pix[0 .. gh12 * gw12 * raw_pw], gh12, gw12);
    for (0..out12_n) |i| ref_out[i] = bf16ToF32(dst.slice(u16, out12_n)[i]);
    m.k.use_nax = orig_nax;

    var vmax: f32 = 0;
    var vsum_sq: f64 = 0;
    var vdiff_sq: f64 = 0;
    var vnan: usize = 0;
    for (0..out12_n) |i| {
        const a = nax_out[i];
        const b = ref_out[i];
        if (!std.math.isFinite(a) or !std.math.isFinite(b)) {
            vnan += 1;
            continue;
        }
        const d = @abs(a - b);
        if (d > vmax) vmax = d;
        vsum_sq += @as(f64, b) * b;
        vdiff_sq += @as(f64, d) * d;
    }
    std.debug.print("vision parity 12x12 (144 patches, nax vs ref): max_abs={d:.5} rel_rmse={d:.5} rms={d:.4} nonfinite={d}\n", .{
        vmax, @sqrt(vdiff_sq / @max(vsum_sq, 1e-12)), @sqrt(vsum_sq / @as(f64, @floatFromInt(out12_n))), vnan,
    });
    if (vnan != 0 or vsum_sq == 0) return error.VisionInvalid;

    // Vision timing: 24x24 (336x336) and 110x110 (1540x1540)
    for ([_][2]u32{ .{ 24, 24 }, .{ 64, 64 }, .{ 110, 110 } }) |hw| {
        const gh = hw[0];
        const gw = hw[1];
        const np = @as(usize, gh) * gw;
        try m.encodeVisionImage(vw, vs, dst, 0, max_pix[0 .. np * raw_pw], gh, gw);
        var vsamp: [5]f64 = undefined;
        for (0..vsamp.len) |si| {
            const ta = nowNs(io);
            try m.encodeVisionImage(vw, vs, dst, 0, max_pix[0 .. np * raw_pw], gh, gw);
            vsamp[si] = @as(f64, @floatFromInt(nowNs(io) - ta)) / 1e6;
        }
        std.debug.print("vision time {d}x{d} ({d} px, {d} patches -> {d} tok): {d:.2} ms (median)\n", .{
            gh, gw, gh * 14, np, np / 4, medianMs(&vsamp),
        });
    }
    std.debug.print("=== ALL VERIFY CHECKS PASSED ===\n", .{});
}
