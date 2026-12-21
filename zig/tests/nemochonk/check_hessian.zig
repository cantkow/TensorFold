//! Single-CB-per-sequence GPU calibration Hessian collector for NemoChonk EXL3 quantization.
//! Encodes the entire 52-block + MTP forward pass AND all Gram/diagonal Hessian accumulations
//! into ONE Metal command buffer per sequence (zero CPU blits, zero per-block syncs).
const std = @import("std");
const mtl = @import("metal");
const nc = @import("nemochonk");
const bench = @import("check_bench.zig");
const runCmd = bench.runCmd;
const nowNs = bench.nowNs;

const HessGramArgs = extern struct {
    rows: u32,
    dim: u32,
};

const HessRoutedArgs = extern struct {
    experts: u32,
    moe_inter: u32,
};

fn encodeGramAdd(k: *const nc.kernels.Kernels, e: mtl.ComputeEncoder, x: mtl.Buffer, h: mtl.Buffer, rows: u32, dim: u32) void {
    e.setPipeline(k.gram_add_bf16);
    e.setBuffer(x, 0, 0);
    e.setBuffer(h, 0, 1);
    e.setValue(HessGramArgs{ .rows = rows, .dim = dim }, 2);
    const tiles = (dim + 31) / 32;
    e.dispatchGroups(mtl.Size.of(tiles, tiles, 1), mtl.Size.of(16, 16, 1));
}

fn encodeDiagAdd(k: *const nc.kernels.Kernels, e: mtl.ComputeEncoder, x: mtl.Buffer, diag: mtl.Buffer, rows: u32, dim: u32) void {
    e.setPipeline(k.diag_add_bf16);
    e.setBuffer(x, 0, 0);
    e.setBuffer(diag, 0, 1);
    e.setValue(HessGramArgs{ .rows = rows, .dim = dim }, 2);
    e.dispatchGroups(mtl.Size.of((dim + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
}

fn encodeRoutedDiagAdd(k: *const nc.kernels.Kernels, e: mtl.ComputeEncoder, xp_act: mtl.Buffer, slots: mtl.Buffer, nslots: mtl.Buffer, diag: mtl.Buffer, counts: mtl.Buffer, experts: u32, moe_inter: u32) void {
    e.setPipeline(k.routed_diag_add_bf16);
    e.setBuffer(xp_act, 0, 0);
    e.setBuffer(slots, 0, 1);
    e.setBuffer(nslots, 0, 2);
    e.setBuffer(diag, 0, 3);
    e.setBuffer(counts, 0, 4);
    e.setValue(HessRoutedArgs{ .experts = experts, .moe_inter = moe_inter }, 5);
    e.dispatchGroups(mtl.Size.of((moe_inter + 255) / 256, experts, 1), mtl.Size.of(256, 1, 1));
}

fn allocZeroShared(device: mtl.Device, bytes: usize) !mtl.Buffer {
    const b = try device.buffer(@max(bytes, 16), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    @memset(b.contents()[0..@max(bytes, 16)], 0);
    return b;
}

fn writeHessianF32(io: std.Io, path: []const u8, buf: mtl.Buffer, dim: usize, n_tok: u64) !void {
    const acc = buf.slice(f32, dim * dim);
    const inv: f32 = @floatCast(1.0 / @as(f64, @floatFromInt(@max(n_tok, 1))));
    for (0..dim) |r| {
        const rb = r * dim;
        for (r..dim) |c| {
            const v: f32 = acc[rb + c] * inv;
            acc[rb + c] = v;
            acc[c * dim + r] = v;
        }
    }
    var hdr: [20]u8 = undefined;
    @memcpy(hdr[0..8], "TFEXL3F3");
    std.mem.writeInt(u32, hdr[8..12], @intCast(dim), .little);
    std.mem.writeInt(u64, hdr[12..20], n_tok, .little);
    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, &hdr);
    try file.writeStreamingAll(io, std.mem.sliceAsBytes(acc));
}

fn writeDiagF64FromF32(io: std.Io, gpa: std.mem.Allocator, path: []const u8, diag_buf: mtl.Buffer, cnt_buf: ?mtl.Buffer, n_rows: usize, dim: usize, default_n: u64) !void {
    const src = diag_buf.slice(f32, n_rows * dim);
    const out = try gpa.alloc(f64, n_rows * dim);
    defer gpa.free(out);
    const cnt_u64 = if (cnt_buf != null) try gpa.alloc(u64, n_rows) else null;
    defer if (cnt_u64) |p| gpa.free(p);

    if (cnt_buf) |cb| {
        const c32 = cb.slice(u32, n_rows);
        for (0..n_rows) |r| {
            cnt_u64.?[r] = c32[r];
            const inv: f64 = if (c32[r] > 0) 1.0 / @as(f64, @floatFromInt(c32[r])) else 0.0;
            for (0..dim) |j| out[r * dim + j] = @as(f64, src[r * dim + j]) * inv;
        }
    } else {
        const inv: f64 = 1.0 / @as(f64, @floatFromInt(@max(default_n, 1)));
        for (0..n_rows * dim) |i| out[i] = @as(f64, src[i]) * inv;
    }

    var hdr: [20]u8 = undefined;
    @memcpy(hdr[0..8], "TFEXL3D8");
    std.mem.writeInt(u32, hdr[8..12], @intCast(n_rows), .little);
    std.mem.writeInt(u32, hdr[12..16], @intCast(dim), .little);
    std.mem.writeInt(u32, hdr[16..20], @intCast(default_n), .little);
    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, &hdr);
    try file.writeStreamingAll(io, std.mem.sliceAsBytes(out));
    if (cnt_u64) |cu| try file.writeStreamingAll(io, std.mem.sliceAsBytes(cu));
}

pub fn dumpHessians(
    gpa: std.mem.Allocator,
    io: std.Io,
    device: mtl.Device,
    model: *const nc.weights.Model,
    k: *const nc.kernels.Kernels,
    state: *nc.state.State,
    sc: *nc.round.Scratch,
    queue: mtl.Queue,
    cal_path: []const u8,
    out_dir: []const u8,
) !void {
    const c = &model.c;
    const H: u32 = c.hidden;
    const L: u32 = c.latent;
    const I_moe: u32 = c.moe_inter;
    const I_dn: u32 = c.dense_inter;
    const E: u32 = c.experts;
    const gdp_od: u32 = c.gdpOutDim();
    const dsa_od: u32 = c.dsaOutDim();

    try std.Io.Dir.cwd().createDirPath(io, out_dir);

    const cal_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cal_path, gpa, .limited(128 * 1024 * 1024));
    defer gpa.free(cal_bytes);
    if (cal_bytes.len < 8) return error.InvalidCalFile;
    const n_seqs = std.mem.readInt(u32, cal_bytes[0..4], .little);
    const seq_len = std.mem.readInt(u32, cal_bytes[4..8], .little);
    const total_toks: usize = @as(usize, n_seqs) * seq_len;
    if (cal_bytes.len < 8 + total_toks * 4) return error.InvalidCalFile;
    if (seq_len > sc.rows_max) return error.ChunkTooSmall;

    std.debug.print("\n--- Single-CB GPU Hessian Collector ({d}x{d} = {d} tokens -> {s}) ---\n", .{
        n_seqs, seq_len, total_toks, out_dir,
    });

    const n_blk: usize = c.num_blocks;
    const attn_in = try gpa.alloc(mtl.Buffer, n_blk);
    const mixer_wo = try gpa.alloc(mtl.Buffer, n_blk);
    const ffn_w1 = try gpa.alloc(?mtl.Buffer, n_blk);
    const sh_w2 = try gpa.alloc(?mtl.Buffer, n_blk);
    const dn_w2_diag = try gpa.alloc(?mtl.Buffer, n_blk);
    const rt_w1 = try gpa.alloc(?mtl.Buffer, n_blk);
    const rt_w2_diag = try gpa.alloc(?mtl.Buffer, n_blk);
    const rt_counts = try gpa.alloc(?mtl.Buffer, n_blk);
    var res_bufs: std.ArrayList(mtl.Buffer) = .empty;
    defer res_bufs.deinit(gpa);

    defer {
        for (0..n_blk) |bi| {
            attn_in[bi].deinit();
            mixer_wo[bi].deinit();
            if (ffn_w1[bi]) |b| b.deinit();
            if (sh_w2[bi]) |b| b.deinit();
            if (dn_w2_diag[bi]) |b| b.deinit();
            if (rt_w1[bi]) |b| b.deinit();
            if (rt_w2_diag[bi]) |b| b.deinit();
            if (rt_counts[bi]) |b| b.deinit();
        }
        gpa.free(attn_in);
        gpa.free(mixer_wo);
        gpa.free(ffn_w1);
        gpa.free(sh_w2);
        gpa.free(dn_w2_diag);
        gpa.free(rt_w1);
        gpa.free(rt_w2_diag);
        gpa.free(rt_counts);
    }

    for (0..n_blk) |bi| {
        const blk = &model.blocks[bi];
        attn_in[bi] = try allocZeroShared(device, @as(usize, H) * H * 4);
        try res_bufs.append(gpa, attn_in[bi]);
        const wo_k: usize = if (blk.mixer == .gdp) gdp_od else dsa_od;
        mixer_wo[bi] = try allocZeroShared(device, wo_k * wo_k * 4);
        try res_bufs.append(gpa, mixer_wo[bi]);
        ffn_w1[bi] = null;
        sh_w2[bi] = null;
        dn_w2_diag[bi] = null;
        rt_w1[bi] = null;
        rt_w2_diag[bi] = null;
        rt_counts[bi] = null;
        switch (blk.ffn) {
            .none => {},
            .dense => {
                ffn_w1[bi] = try allocZeroShared(device, @as(usize, H) * H * 4);
                dn_w2_diag[bi] = try allocZeroShared(device, @as(usize, I_dn) * 4);
                try res_bufs.append(gpa, ffn_w1[bi].?);
                try res_bufs.append(gpa, dn_w2_diag[bi].?);
            },
            .moe => {
                ffn_w1[bi] = try allocZeroShared(device, @as(usize, H) * H * 4);
                sh_w2[bi] = try allocZeroShared(device, @as(usize, I_moe) * I_moe * 4);
                rt_w1[bi] = try allocZeroShared(device, @as(usize, L) * L * 4);
                rt_w2_diag[bi] = try allocZeroShared(device, @as(usize, E) * I_moe * 4);
                rt_counts[bi] = try allocZeroShared(device, @as(usize, E) * 4);
                try res_bufs.append(gpa, ffn_w1[bi].?);
                try res_bufs.append(gpa, sh_w2[bi].?);
                try res_bufs.append(gpa, rt_w1[bi].?);
                try res_bufs.append(gpa, rt_w2_diag[bi].?);
                try res_bufs.append(gpa, rt_counts[bi].?);
            },
        }
    }

    var mtp_rt_w1: ?mtl.Buffer = null;
    var mtp_rt_w2_diag: ?mtl.Buffer = null;
    var mtp_rt_counts: ?mtl.Buffer = null;
    defer {
        if (mtp_rt_w1) |b| b.deinit();
        if (mtp_rt_w2_diag) |b| b.deinit();
        if (mtp_rt_counts) |b| b.deinit();
    }
    if (model.mtp != null) {
        mtp_rt_w1 = try allocZeroShared(device, @as(usize, L) * L * 4);
        mtp_rt_w2_diag = try allocZeroShared(device, @as(usize, E) * I_moe * 4);
        mtp_rt_counts = try allocZeroShared(device, @as(usize, E) * 4);
        try res_bufs.append(gpa, mtp_rt_w1.?);
        try res_bufs.append(gpa, mtp_rt_w2_diag.?);
        try res_bufs.append(gpa, mtp_rt_counts.?);
    }

    const h_res = device.residencySet(res_bufs.items.len) catch null;
    defer if (h_res) |r| {
        queue.removeResidencySet(r);
        r.deinit();
    };
    if (h_res) |r| {
        for (res_bufs.items) |b| r.add(b);
        r.commit();
        r.requestResidency();
        queue.addResidencySet(r);
    }

    const seq_toks = try gpa.alloc(u32, seq_len);
    defer gpa.free(seq_toks);
    const mtp_next = try gpa.alloc(u32, seq_len);
    defer gpa.free(mtp_next);

    const t_start = nowNs(io);
    const x_ctx = nc.layer.Ctx{ .c = c, .k = k, .st = state, .sc = sc, .has_aux = false };

    for (0..n_seqs) |si| {
        const ts0 = nowNs(io);
        const tok_off = 8 + si * seq_len * 4;
        for (0..seq_len) |j| seq_toks[j] = std.mem.readInt(u32, cal_bytes[tok_off + j * 4 ..][0..4], .little);
        for (0..seq_len - 1) |j| mtp_next[j] = seq_toks[j + 1];
        mtp_next[seq_len - 1] = seq_toks[seq_len - 1];

        state.reset(0);
        try sc.load(state, &.{.{ .slot = 0, .rows = seq_len, .commit = true }}, seq_toks);
        @memcpy(sc.mtp_sync_ids.slice(u32, seq_len), mtp_next);
        const mr = sc.mtp_mrows.slice(nc.kernels.DsaRow, seq_len);
        for (0..seq_len) |j| mr[j] = .{ .slot = 0, .pos = @intCast(j) };

        // ONE SINGLE COMMAND BUFFER FOR ALL 52 BLOCKS + MTP + ALL HESSIAN ACCUMULATIONS!
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);

            k.embedWide(enc, sc.ref("ids"), model.head.tok_emb, sc.ref("streams"), seq_len, H);
            const b0 = &model.blocks[0];
            const b0_has_sc = (b0.ffn == .moe and b0.ffn.moe.shortcut_read_logit != null);
            const b0_snw: ?nc.kernels.Ref = if (b0_has_sc) b0.ffn.moe.shortcut_norm else null;
            const b0_srd: [3]f32 = if (b0_has_sc) b0.ffn.moe.shortcut_rd else .{ 0, 0, 0 };
            k.wideReadNormFast(enc, sc.ref("streams"), b0.attn_norm, sc.ref("x_mixer"), b0_snw, if (b0_has_sc) sc.ref("x_shortcut") else null, null, null, .{
                .D = H,
                .rows = seq_len,
                .eps = c.norm_eps,
                .flags = nc.layer.wideAuxFlags(seq_len, false, b0_has_sc, false, false),
                .ww = .{ 0, 0, 0 },
                .rt = .{ 0, 0, 0 },
                .f1 = b0.attn_conn.rd,
                .f2 = b0_srd,
            });

            for (0..n_blk) |bi| {
                const blk = &model.blocks[bi];
                encodeGramAdd(k, enc, sc.x_mixer, attn_in[bi], seq_len, H);

                switch (blk.mixer) {
                    .gdp => |*g| {
                        nc.layer.runGdp(x_ctx, enc, blk.spec.gdp_idx, g);
                        encodeGramAdd(k, enc, sc.gdp_y, mixer_wo[bi], seq_len, gdp_od);
                    },
                    .dsa => |*d| {
                        const arena = state.dsa[blk.spec.dsa_idx];
                        nc.layer.runDsa(x_ctx, enc, d, arena.kv, arena.ix, sc.ref("mrows"), seq_len, sc.max_pos, blk.spec.use_sparse);
                        encodeGramAdd(k, enc, sc.dsa_y, mixer_wo[bi], seq_len, dsa_od);
                    },
                }

                var last_conn = blk.attn_conn;
                var last_upd = sc.ref("m_out");
                var last_extra: ?nc.kernels.Ref = null;

                if (blk.ffn != .none) {
                    const fc = blk.ffn_conn.?;
                    const fn_w = blk.ffn_norm.?;
                    k.wideWriteReadFast(enc, sc.ref("streams"), sc.ref("m_out"), null, fn_w, sc.ref("x_ffn"), null, null, null, null, .{
                        .D = H,
                        .rows = seq_len,
                        .eps = c.norm_eps,
                        .flags = 0,
                        .ww = blk.attn_conn.ww,
                        .rt = blk.attn_conn.rt,
                        .f1 = fc.rd,
                        .f2 = .{ 0, 0, 0 },
                    });
                    encodeGramAdd(k, enc, sc.x_ffn, ffn_w1[bi].?, seq_len, H);

                    switch (blk.ffn) {
                        .dense => |*df| {
                            nc.layer.runDenseFfn(x_ctx, enc, df, seq_len);
                            encodeDiagAdd(k, enc, sc.dense_act, dn_w2_diag[bi].?, seq_len, I_dn);
                            last_upd = sc.ref("f_out");
                            last_extra = null;
                        },
                        .moe => |*moe| {
                            nc.layer.runMoe(x_ctx, enc, moe, seq_len);
                            encodeGramAdd(k, enc, sc.sh_act, sh_w2[bi].?, seq_len, I_moe);
                            encodeGramAdd(k, enc, sc.lat_in, rt_w1[bi].?, seq_len, L);
                            encodeRoutedDiagAdd(k, enc, sc.xp_act, sc.slots, sc.nslots, rt_w2_diag[bi].?, rt_counts[bi].?, E, I_moe);
                            last_upd = sc.ref("f_out");
                            last_extra = sc.ref("s_out");
                        },
                        .none => unreachable,
                    }
                    last_conn = fc;
                }

                if (bi + 1 < n_blk) {
                    const nxt = &model.blocks[bi + 1];
                    const nxt_has_sc = (nxt.ffn == .moe and nxt.ffn.moe.shortcut_read_logit != null);
                    const nxt_snw: ?nc.kernels.Ref = if (nxt_has_sc) nxt.ffn.moe.shortcut_norm else null;
                    const nxt_srd: [3]f32 = if (nxt_has_sc) nxt.ffn.moe.shortcut_rd else .{ 0, 0, 0 };
                    k.wideWriteReadFast(enc, sc.ref("streams"), last_upd, last_extra, nxt.attn_norm, sc.ref("x_mixer"), nxt_snw, if (nxt_has_sc) sc.ref("x_shortcut") else null, null, null, .{
                        .D = H,
                        .rows = seq_len,
                        .eps = c.norm_eps,
                        .flags = nc.layer.wideAuxFlags(seq_len, last_extra != null, nxt_has_sc, false, false),
                        .ww = last_conn.ww,
                        .rt = last_conn.rt,
                        .f1 = nxt.attn_conn.rd,
                        .f2 = nxt_srd,
                    });
                } else {
                    k.wideWriteReadFast(enc, sc.ref("streams"), last_upd, last_extra, model.head.norm, sc.ref("h_final"), null, null, null, null, .{
                        .D = H,
                        .rows = seq_len,
                        .eps = c.norm_eps,
                        .flags = nc.layer.wideAuxFlags(seq_len, last_extra != null, false, false, false),
                        .ww = last_conn.ww,
                        .rt = last_conn.rt,
                        .f1 = model.head.read_sc,
                        .f2 = .{ 0, 0, 0 },
                    });
                }
            }

            if (model.mtp != null) {
                nc.forward.encodeMtp(model, k, state, sc, enc, sc.ref("mtp_sync_ids"), sc.ref("h_final"), seq_len, seq_len - 1, false);
                encodeGramAdd(k, enc, sc.lat_in, mtp_rt_w1.?, seq_len, L);
                encodeRoutedDiagAdd(k, enc, sc.xp_act, sc.slots, sc.nslots, mtp_rt_w2_diag.?, mtp_rt_counts.?, E, I_moe);
            }

            enc.end();
            try runCmd(cb);
        }

        const seq_s = @as(f64, @floatFromInt(nowNs(io) - ts0)) / 1e9;
        const tot_s = @as(f64, @floatFromInt(nowNs(io) - t_start)) / 1e9;
        std.debug.print("  [cal seq {d:2}/{d}] {d:.2}s (elapsed {d:.1}s, {d:.1} tok/s)\n", .{
            si + 1, n_seqs, seq_s, tot_s, @as(f64, @floatFromInt((si + 1) * seq_len)) / tot_s,
        });
    }

    std.debug.print("Writing normalized Hessians to {s}...\n", .{out_dir});
    const n_tok_u64: u64 = @intCast(total_toks);
    var pbuf: [512]u8 = undefined;
    for (0..n_blk) |bi| {
        const blk = &model.blocks[bi];
        const ms = blk.spec.mixer_sub;
        const p_in = try std.fmt.bufPrint(&pbuf, "{s}/layers.{d}_attn_in.h.f32", .{ out_dir, ms });
        try writeHessianF32(io, p_in, attn_in[bi], H, n_tok_u64);

        const wo_k: usize = if (blk.mixer == .gdp) gdp_od else dsa_od;
        const p_wo = try std.fmt.bufPrint(&pbuf, "{s}/layers.{d}_wo.h.f32", .{ out_dir, ms });
        try writeHessianF32(io, p_wo, mixer_wo[bi], wo_k, n_tok_u64);

        switch (blk.ffn) {
            .none => {},
            .dense => {
                const fs = blk.spec.ffn_sub;
                const p_w1 = try std.fmt.bufPrint(&pbuf, "{s}/layers.{d}_dense_w1.h.f32", .{ out_dir, fs });
                try writeHessianF32(io, p_w1, ffn_w1[bi].?, H, n_tok_u64);
                const p_w2 = try std.fmt.bufPrint(&pbuf, "{s}/layers.{d}_dense_w2.diag.f64", .{ out_dir, fs });
                try writeDiagF64FromF32(io, gpa, p_w2, dn_w2_diag[bi].?, null, 1, I_dn, n_tok_u64);
            },
            .moe => {
                const fs = blk.spec.ffn_sub;
                const p_sw1 = try std.fmt.bufPrint(&pbuf, "{s}/layers.{d}_shared_w1.h.f32", .{ out_dir, fs });
                try writeHessianF32(io, p_sw1, ffn_w1[bi].?, H, n_tok_u64);
                const p_sw2 = try std.fmt.bufPrint(&pbuf, "{s}/layers.{d}_shared_w2.h.f32", .{ out_dir, fs });
                try writeHessianF32(io, p_sw2, sh_w2[bi].?, I_moe, n_tok_u64);
                const p_rw1 = try std.fmt.bufPrint(&pbuf, "{s}/layers.{d}_routed_w1.h.f32", .{ out_dir, fs });
                try writeHessianF32(io, p_rw1, rt_w1[bi].?, L, n_tok_u64);
                const p_rw2 = try std.fmt.bufPrint(&pbuf, "{s}/layers.{d}_routed_w2.diag.f64", .{ out_dir, fs });
                try writeDiagF64FromF32(io, gpa, p_rw2, rt_w2_diag[bi].?, rt_counts[bi].?, E, I_moe, n_tok_u64);
            },
        }
    }
    if (model.mtp != null) {
        const p_mw1 = try std.fmt.bufPrint(&pbuf, "{s}/mtp_routed_w1.h.f32", .{out_dir});
        try writeHessianF32(io, p_mw1, mtp_rt_w1.?, L, n_tok_u64);
        const p_mw2 = try std.fmt.bufPrint(&pbuf, "{s}/mtp_routed_w2.diag.f64", .{out_dir});
        try writeDiagF64FromF32(io, gpa, p_mw2, mtp_rt_w2_diag.?, mtp_rt_counts.?, E, I_moe, n_tok_u64);
    }

    const total_s = @as(f64, @floatFromInt(nowNs(io) - t_start)) / 1e9;
    std.debug.print("DONE GPU Hessian collection in {d:.1}s!\n", .{total_s});
}
