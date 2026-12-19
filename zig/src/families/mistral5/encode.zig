//! Mistral 5 compute-encoder dispatch helpers (linear, wide residual, MoE, norms).
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const mdl = @import("model.zig");
const krn = @import("kernels.zig");
const q8s = @import("q8_store.zig");
const scr = @import("scratch.zig");
const Kernels = krn.Kernels;
const Q8Mat = q8s.Q8Mat;
const Scratch = scr.Scratch;
const max_verify_rows = scr.max_verify_rows;

pub fn encodeRmsNorm(k: *const Kernels, e: mtl.ComputeEncoder, x: mtl.Buffer, x_off: usize, w: mtl.Buffer, y: mtl.Buffer, y_off: usize, rows: u32, D: u32, eps: f32) void {
    e.setPipeline(k.rmsnorm);
    e.setBuffer(x, x_off, 0);
    e.setBuffer(w, 0, 1);
    e.setBuffer(y, y_off, 2);
    e.setValue(krn.RmsArgs{ .rows = rows, .D = D, .eps = eps }, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeAddRmsNorm(k: *const Kernels, e: mtl.ComputeEncoder, x: mtl.Buffer, upd: mtl.Buffer, extra: mtl.Buffer, w: mtl.Buffer, y: mtl.Buffer, has_extra: bool, rows: u32, D: u32, eps: f32) void {
    e.setPipeline(k.add_rmsnorm);
    e.setBuffer(x, 0, 0);
    e.setBuffer(upd, 0, 1);
    e.setBuffer(extra, 0, 2);
    e.setBuffer(w, 0, 3);
    e.setBuffer(y, 0, 4);
    e.setValue(krn.RmsArgs{ .rows = rows, .D = D, .has_extra = @intFromBool(has_extra), .eps = eps }, 5);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeAddInplace(k: *const Kernels, e: mtl.ComputeEncoder, x: mtl.Buffer, upd: mtl.Buffer, extra: mtl.Buffer, has_extra: bool, rows: u32, D: u32) void {
    e.setPipeline(k.add_inplace);
    e.setBuffer(x, 0, 0);
    e.setBuffer(upd, 0, 1);
    e.setBuffer(extra, 0, 2);
    e.setValue(krn.RmsArgs{ .rows = rows, .D = D, .has_extra = @intFromBool(has_extra), .eps = 0 }, 3);
    e.dispatchGroups(mtl.Size.of((D / 4 + 255) / 256, rows, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeMtpFuse(k: *const Kernels, e: mtl.ComputeEncoder, ids: mtl.Buffer, ids_off: usize, embed: mtl.Buffer, raw_h: mtl.Buffer, h_off: usize, norm_e: mtl.Buffer, norm_h: mtl.Buffer, out: mtl.Buffer, rows: u32, D: u32, tok_off: u32, swap_eh: u32, eps: f32) void {
    e.setPipeline(k.mtp_fuse);
    e.setBuffer(ids, ids_off, 0);
    e.setBuffer(embed, 0, 1);
    e.setBuffer(raw_h, h_off, 2);
    e.setBuffer(norm_e, 0, 3);
    e.setBuffer(norm_h, 0, 4);
    e.setBuffer(out, 0, 5);
    e.setValue(krn.MtpFuseArgs{ .rows = rows, .D = D, .tok_off = tok_off, .swap_eh = swap_eh, .eps = eps }, 6);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn lin(k: *const Kernels, e: mtl.ComputeEncoder, x: mtl.Buffer, w: mtl.Buffer, q8: ?Q8Mat, y: mtl.Buffer, f32_out: bool, M: u32, N: u32, K: u32, flags: u32, clamp_scale: f32) void {
    linSum(k, e, x, x, w, q8, y, y, f32_out, M, N, K, flags, clamp_scale);
}

pub fn linSum(k: *const Kernels, e: mtl.ComputeEncoder, x: mtl.Buffer, xsum_in: mtl.Buffer, w: mtl.Buffer, q8: ?Q8Mat, y: mtl.Buffer, xsum_out: mtl.Buffer, f32_out: bool, M: u32, N: u32, K: u32, flags: u32, clamp_scale: f32) void {
    if (M <= max_verify_rows) {
        if (q8) |qm| {
            if (qm.is_nax) {
                if (qm.is_q4a) {
                    k.linearQ4aNax(e, .{ .buf = x }, qm.q, qm.s, xsum_in, .{ .buf = y }, xsum_out, f32_out, qm.is_g64, qm.is_n16, M, N, K, flags, clamp_scale);
                } else {
                    k.linearQ8Nax(e, .{ .buf = x }, qm.q, qm.s, .{ .buf = y }, f32_out, M, N, K, flags, clamp_scale);
                }
            } else if (qm.is_q4a) {
                k.linearQ4a(e, .{ .buf = x }, qm.q, qm.s, .{ .buf = y }, f32_out, M, N, K, flags & ~krn.lin_xsum, clamp_scale);
            } else if (qm.is_q4) {
                k.linearQ4(e, .{ .buf = x }, qm.q, qm.s, .{ .buf = y }, f32_out, M, N, K, flags & ~krn.lin_xsum, clamp_scale);
            } else {
                k.linearQ8(e, .{ .buf = x }, qm.q, qm.s, .{ .buf = y }, f32_out, M, N, K, flags & ~krn.lin_xsum, clamp_scale);
            }
            return;
        }
    }
    k.linear(e, .{ .buf = x }, .{ .buf = w }, .{ .buf = y }, f32_out, M, N, K, 0, 0, flags & ~krn.lin_xsum, clamp_scale);
}

pub fn encodeBlockEntryRead(k: *const Kernels, e: mtl.ComputeEncoder, sc: *const Scratch, bw: *const mdl.BlockWeights, is_moe: bool, rows: u32, D: u32, eps: f32) void {
    if (is_moe) {
        const mw = &bw.ffn.moe;
        e.setPipeline(k.wide_read_norm_pair);
        e.setBuffer(sc.streams, 0, 0);
        e.setBuffer(bw.attn_norm, 0, 1);
        e.setBuffer(mw.shortcut_norm.?, 0, 2);
        e.setBuffer(sc.normed, 0, 3);
        e.setBuffer(sc.shortcut, 0, 4);
        e.setBuffer(sc.xsum_a, 0, 5);
        e.setBuffer(sc.xsum_b, 0, 6);
        e.setValue(krn.WideReadPairArgs{
            .rows = rows,
            .D = D,
            .a0 = bw.attn_conn.read[0],
            .a1 = bw.attn_conn.read[1],
            .a2 = bw.attn_conn.read[2],
            .s0 = mw.shortcut_read[0],
            .s1 = mw.shortcut_read[1],
            .s2 = mw.shortcut_read[2],
            .eps = eps,
        }, 7);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    } else {
        encodeWideRead(k, e, sc.streams, bw.attn_norm, sc.normed, sc.xsum_a, rows, D, bw.attn_conn.read, eps);
    }
}

pub fn encodeWideWriteRead(k: *const Kernels, e: mtl.ComputeEncoder, sc: *const Scratch, has_extra: bool, conn: mdl.WideConn, norm_w: mtl.Buffer, r: [3]f32, rows: u32, D: u32, eps: f32) void {
    e.setPipeline(k.wide_write_read_norm);
    e.setBuffer(sc.streams, 0, 0);
    e.setBuffer(sc.upd, 0, 1);
    e.setBuffer(if (has_extra) sc.extra else sc.upd, 0, 2);
    e.setBuffer(norm_w, 0, 3);
    e.setBuffer(sc.normed, 0, 4);
    e.setBuffer(sc.xsum_a, 0, 5);
    e.setValue(krn.WideWriteReadArgs{
        .rows = rows,
        .D = D,
        .has_extra = @intFromBool(has_extra),
        .w0 = conn.write[0],
        .w1 = conn.write[1],
        .w2 = conn.write[2],
        .t0 = conn.ret[0],
        .t1 = conn.ret[1],
        .t2 = conn.ret[2],
        .r0 = r[0],
        .r1 = r[1],
        .r2 = r[2],
        .eps = eps,
    }, 6);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeWriteToNextBlock(k: *const Kernels, e: mtl.ComputeEncoder, sc: *const Scratch, has_extra: bool, conn: mdl.WideConn, next_bw: ?*const mdl.BlockWeights, next_moe: bool, rows: u32, D: u32, eps: f32) void {
    const nb = next_bw orelse {
        encodeWideWrite(k, e, sc.streams, sc.upd, if (has_extra) sc.extra else sc.upd, has_extra, rows, D, conn);
        return;
    };
    if (next_moe) {
        const nmw = &nb.ffn.moe;
        e.setPipeline(k.wide_write_read_norm_pair);
        e.setBuffer(sc.streams, 0, 0);
        e.setBuffer(sc.upd, 0, 1);
        e.setBuffer(if (has_extra) sc.extra else sc.upd, 0, 2);
        e.setBuffer(nb.attn_norm, 0, 3);
        e.setBuffer(nmw.shortcut_norm.?, 0, 4);
        e.setBuffer(sc.normed, 0, 5);
        e.setBuffer(sc.shortcut, 0, 6);
        e.setBuffer(sc.xsum_a, 0, 7);
        e.setBuffer(sc.xsum_b, 0, 8);
        e.setValue(krn.WideWriteReadPairArgs{
            .rows = rows,
            .D = D,
            .has_extra = @intFromBool(has_extra),
            .w0 = conn.write[0],
            .w1 = conn.write[1],
            .w2 = conn.write[2],
            .t0 = conn.ret[0],
            .t1 = conn.ret[1],
            .t2 = conn.ret[2],
            .a0 = nb.attn_conn.read[0],
            .a1 = nb.attn_conn.read[1],
            .a2 = nb.attn_conn.read[2],
            .s0 = nmw.shortcut_read[0],
            .s1 = nmw.shortcut_read[1],
            .s2 = nmw.shortcut_read[2],
            .eps = eps,
        }, 9);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    } else {
        encodeWideWriteRead(k, e, sc, has_extra, conn, nb.attn_norm, nb.attn_conn.read, rows, D, eps);
    }
}

pub fn encodePostMixerWriteRead(k: *const Kernels, e: mtl.ComputeEncoder, sc: *const Scratch, bw: *const mdl.BlockWeights, next_bw: ?*const mdl.BlockWeights, next_moe: bool, rows: u32, D: u32, eps: f32) void {
    switch (bw.ffn) {
        .dense => |*dw| encodeWideWriteRead(k, e, sc, false, bw.attn_conn, dw.norm, dw.conn.read, rows, D, eps),
        .moe => |*mw| encodeWideWriteRead(k, e, sc, false, bw.attn_conn, mw.norm, mw.conn.read, rows, D, eps),
        .none => encodeWriteToNextBlock(k, e, sc, false, bw.attn_conn, next_bw, next_moe, rows, D, eps),
    }
}

pub fn encodeRouteTopk(k: *const Kernels, e: mtl.ComputeEncoder, sc: *const Scratch, mw: *const mdl.MoeWeights, rows: u32, E: u32, topk: u32, bias_in_logit: bool, routed_scale: f32) void {
    e.setPipeline(k.route_topk);
    e.setBuffer(sc.router_logits, 0, 0);
    e.setBuffer(mw.router_biases, 0, 1);
    e.setBuffer(sc.topk_ids, 0, 2);
    e.setBuffer(sc.topk_w, 0, 3);
    e.setValue(krn.RouteArgs{ .rows = rows, .E = E, .topk = topk, .bias_in_logit = @intFromBool(bias_in_logit), .routed_scale = routed_scale }, 4);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(128, 1, 1));
}

pub fn encodeRouteTopkPlan(k: *const Kernels, e: mtl.ComputeEncoder, sc: *const Scratch, mw: *const mdl.MoeWeights, rows: u32, E: u32, topk: u32, tile_m: u32, bias_in_logit: bool, routed_scale: f32) void {
    e.setPipeline(k.route_topk_plan);
    e.setBuffer(sc.router_logits, 0, 0);
    e.setBuffer(mw.router_biases, 0, 1);
    e.setBuffer(sc.topk_ids, 0, 2);
    e.setBuffer(sc.topk_w, 0, 3);
    e.setBuffer(sc.plan_slots, 0, 4);
    e.setBuffer(sc.plan_nslots, 0, 5);
    e.setBuffer(sc.plan_pairs, 0, 6);
    e.setBuffer(sc.plan_where, 0, 7);
    e.setValue(krn.RoutePlanArgs{ .rows = rows, .E = E, .topk = topk, .bias_in_logit = @intFromBool(bias_in_logit), .tile_m = tile_m, .routed_scale = routed_scale }, 8);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(512, 1, 1));
}

pub fn encodeGrammarMask(k: *const Kernels, e: mtl.ComputeEncoder, logits: mtl.Buffer, bits: mtl.Buffer, vocab: u32, words: u32, rows: u32) void {
    e.setPipeline(k.grammar_mask_f32);
    e.setBuffer(logits, 0, 0);
    e.setBuffer(bits, 0, 1);
    const dims = [4]u32{ vocab, words, rows, 0 };
    e.setBytes(std.mem.asBytes(&dims), 2);
    e.dispatchGroups(mtl.Size.of((words + 255) / 256, rows, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeSampleFull(k: *const Kernels, e: mtl.ComputeEncoder, logits: mtl.Buffer, picks: mtl.Buffer, picks_off: usize, samp: lanes.Sampling, positions: []const u64, vocab: u32) void {
    const rows = positions.len;
    const r = lanes.gpu_rule.rule(samp);
    const sh = r.seedHalves();
    const rc = r.cfg();
    var seeds: [2 * max_verify_rows]u32 = @splat(0);
    var pos32: [max_verify_rows]u32 = @splat(0);
    var cfgs: [4 * max_verify_rows]f32 = @splat(0);
    var caps: [max_verify_rows]u32 = @splat(0);
    for (0..rows) |i| {
        seeds[2 * i] = sh[0];
        seeds[2 * i + 1] = sh[1];
        pos32[i] = @intCast(positions[i]);
        cfgs[4 * i ..][0..4].* = rc;
        caps[i] = r.top_k;
    }
    e.setPipeline(k.sample_full_f32);
    e.setBuffer(logits, 0, 0);
    e.setBytes(std.mem.sliceAsBytes(seeds[0 .. 2 * rows]), 1);
    e.setBytes(std.mem.sliceAsBytes(pos32[0..rows]), 2);
    e.setBytes(std.mem.sliceAsBytes(cfgs[0 .. 4 * rows]), 3);
    e.setBytes(std.mem.sliceAsBytes(caps[0..rows]), 4);
    e.setBuffer(picks, picks_off, 5);
    e.setBytes(std.mem.asBytes(&vocab), 7);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
}

pub fn encodeRoutePlan(k: *const Kernels, e: mtl.ComputeEncoder, sc: *const Scratch, pairs: u32, E: u32, tile_m: u32) void {
    e.setPipeline(k.route_plan);
    e.setBuffer(sc.topk_ids, 0, 0);
    e.setBuffer(sc.plan_slots, 0, 1);
    e.setBuffer(sc.plan_nslots, 0, 2);
    e.setBuffer(sc.plan_pairs, 0, 3);
    e.setBuffer(sc.plan_where, 0, 4);
    e.setValue(krn.PlanArgs{ .pairs = pairs, .E = E, .tile_m = tile_m }, 5);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(512, 1, 1));
}

pub fn encodeMxfp4W1(k: *const Kernels, e: mtl.ComputeEncoder, sc: *const Scratch, mw: *const mdl.MoeWeights, L: u32, I: u32, topk: u32, clamp_scale: f32, grp: bool, ver: bool, nax: bool, m64: bool, max_tiles: u32) void {
    if (!grp) {
        e.setPipeline(k.mxfp4_mv1_w1_c2);
        e.setBuffer(sc.latent_in, 0, 0);
        e.setBuffer(mw.e_w1_q, 0, 1);
        e.setBuffer(mw.e_w1_s, 0, 2);
        e.setBuffer(sc.topk_ids, 0, 3);
        e.setBuffer(sc.moe_mid, 0, 4);
        e.setValue(krn.Mxfp4Args{ .K = L, .N = I, .topk = topk, .clamp_scale = clamp_scale }, 5);
        e.dispatchGroups(mtl.Size.of((I + 31) / 32, topk, 1), mtl.Size.of(128, 1, 1));
    } else if (ver) {
        e.setPipeline(k.mxfp4_ver_w1);
        e.setBuffer(sc.latent_in, 0, 0);
        e.setBuffer(mw.e_w1_q, 0, 1);
        e.setBuffer(mw.e_w1_s, 0, 2);
        e.setBuffer(sc.plan_slots, 0, 3);
        e.setBuffer(sc.plan_nslots, 0, 4);
        e.setBuffer(sc.plan_pairs, 0, 5);
        e.setBuffer(sc.moe_mid, 0, 6);
        e.setValue(krn.Mxfp4Args{ .K = L, .N = I, .topk = topk, .clamp_scale = clamp_scale }, 7);
        e.dispatchGroups(mtl.Size.of((I + 31) / 32, max_tiles, 1), mtl.Size.of(128, 1, 1));
    } else if (nax) {
        e.setPipeline(if (m64) k.mxfp4_nax64_w1.? else k.mxfp4_nax_w1.?);
        e.setBuffer(sc.latent_in, 0, 0);
        e.setBuffer(mw.e_w1_q, 0, 1);
        e.setBuffer(mw.e_w1_s, 0, 2);
        e.setBuffer(sc.plan_slots, 0, 3);
        e.setBuffer(sc.plan_nslots, 0, 4);
        e.setBuffer(sc.plan_pairs, 0, 5);
        e.setBuffer(sc.moe_mid, 0, 6);
        e.setValue(krn.Mxfp4Args{ .K = L, .N = I, .topk = topk, .clamp_scale = clamp_scale }, 7);
        e.dispatchGroups(mtl.Size.of((I + 63) / 64, max_tiles, 1), mtl.Size.of(128, 1, 1));
    } else {
        e.setPipeline(k.mxfp4_grp_w1);
        e.setBuffer(sc.latent_in, 0, 0);
        e.setBuffer(mw.e_w1_q, 0, 1);
        e.setBuffer(mw.e_w1_s, 0, 2);
        e.setBuffer(sc.plan_slots, 0, 3);
        e.setBuffer(sc.plan_nslots, 0, 4);
        e.setBuffer(sc.plan_pairs, 0, 5);
        e.setBuffer(sc.moe_mid, 0, 6);
        e.setValue(krn.Mxfp4Args{ .K = L, .N = I, .topk = topk, .clamp_scale = clamp_scale }, 7);
        e.dispatchGroups(mtl.Size.of((I + 15) / 16, max_tiles, 1), mtl.Size.of(128, 1, 1));
    }
}

pub fn encodeMxfp4W2(k: *const Kernels, e: mtl.ComputeEncoder, sc: *const Scratch, mw: *const mdl.MoeWeights, L: u32, I: u32, topk: u32, grp: bool, ver: bool, nax: bool, m64: bool, max_tiles: u32) void {
    if (!grp) {
        e.setPipeline(k.mxfp4_mv1_w2);
        e.setBuffer(sc.moe_mid, 0, 0);
        e.setBuffer(mw.e_w2_q, 0, 1);
        e.setBuffer(mw.e_w2_s, 0, 2);
        e.setBuffer(sc.topk_ids, 0, 3);
        e.setBuffer(sc.moe_out, 0, 4);
        e.setValue(krn.Mxfp4Args{ .K = I, .N = L, .topk = topk, .clamp_scale = 0 }, 5);
        e.dispatchGroups(mtl.Size.of((L + 15) / 16, topk, 1), mtl.Size.of(128, 1, 1));
    } else if (ver) {
        e.setPipeline(k.mxfp4_ver_w2);
        e.setBuffer(sc.moe_mid, 0, 0);
        e.setBuffer(mw.e_w2_q, 0, 1);
        e.setBuffer(mw.e_w2_s, 0, 2);
        e.setBuffer(sc.plan_slots, 0, 3);
        e.setBuffer(sc.plan_nslots, 0, 4);
        e.setBuffer(sc.plan_pairs, 0, 5);
        e.setBuffer(sc.moe_out, 0, 6);
        e.setValue(krn.Mxfp4Args{ .K = I, .N = L, .topk = topk, .clamp_scale = 0 }, 7);
        e.dispatchGroups(mtl.Size.of((L + 15) / 16, max_tiles, 1), mtl.Size.of(128, 1, 1));
    } else if (nax) {
        e.setPipeline(if (m64) k.mxfp4_nax64_w2.? else k.mxfp4_nax_w2.?);
        e.setBuffer(sc.moe_mid, 0, 0);
        e.setBuffer(mw.e_w2_q, 0, 1);
        e.setBuffer(mw.e_w2_s, 0, 2);
        e.setBuffer(sc.plan_slots, 0, 3);
        e.setBuffer(sc.plan_nslots, 0, 4);
        e.setBuffer(sc.plan_pairs, 0, 5);
        e.setBuffer(sc.moe_out, 0, 6);
        e.setValue(krn.Mxfp4Args{ .K = I, .N = L, .topk = topk, .clamp_scale = 0 }, 7);
        e.dispatchGroups(mtl.Size.of((L + 63) / 64, max_tiles, 1), mtl.Size.of(128, 1, 1));
    } else {
        e.setPipeline(k.mxfp4_grp_w2);
        e.setBuffer(sc.moe_mid, 0, 0);
        e.setBuffer(mw.e_w2_q, 0, 1);
        e.setBuffer(mw.e_w2_s, 0, 2);
        e.setBuffer(sc.plan_slots, 0, 3);
        e.setBuffer(sc.plan_nslots, 0, 4);
        e.setBuffer(sc.plan_pairs, 0, 5);
        e.setBuffer(sc.moe_out, 0, 6);
        e.setValue(krn.Mxfp4Args{ .K = I, .N = L, .topk = topk, .clamp_scale = 0 }, 7);
        e.dispatchGroups(mtl.Size.of((L + 15) / 16, max_tiles, 1), mtl.Size.of(128, 1, 1));
    }
}

pub fn encodeMoeCombine(k: *const Kernels, e: mtl.ComputeEncoder, sc: *const Scratch, mw: *const mdl.MoeWeights, rows: u32, L: u32, topk: u32, use_where: bool, eps: f32) void {
    e.setPipeline(k.moe_combine_norm);
    e.setBuffer(sc.moe_out, 0, 0);
    e.setBuffer(sc.topk_w, 0, 1);
    e.setBuffer(sc.plan_where, 0, 2);
    e.setBuffer(mw.routed_norm, 0, 3);
    e.setBuffer(sc.latent_out, 0, 4);
    e.setBuffer(sc.xsum_b, 0, 5);
    e.setValue(krn.CombineArgs{ .rows = rows, .D = L, .topk = topk, .use_where = @intFromBool(use_where), .eps = eps }, 6);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeWideRead(k: *const Kernels, e: mtl.ComputeEncoder, streams: mtl.Buffer, norm_w: mtl.Buffer, out: mtl.Buffer, out_xsum: mtl.Buffer, rows: u32, D: u32, r: [3]f32, eps: f32) void {
    e.setPipeline(k.wide_read_norm);
    e.setBuffer(streams, 0, 0);
    e.setBuffer(norm_w, 0, 1);
    e.setBuffer(out, 0, 2);
    e.setBuffer(out_xsum, 0, 3);
    e.setValue(krn.WideReadArgs{ .rows = rows, .D = D, .r0 = r[0], .r1 = r[1], .r2 = r[2], .eps = eps }, 4);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeKvStore(
    k: *const Kernels,
    e: mtl.ComputeEncoder,
    sc: *const Scratch,
    k_cache: mtl.Buffer,
    v_cache: mtl.Buffer,
    kv_off: usize,
    ik_cache: mtl.Buffer,
    ik_off: usize,
    ik_scale: ?mtl.Buffer,
    iks_off: usize,
    rows: u32,
    pos: u32,
    qkv_dim: u32,
    qd: u32,
) void {
    if (ik_scale) |sc_buf| {
        e.setPipeline(k.kv_store_ik8);
        e.setBuffer(sc.qkv_gate, 0, 0);
        e.setBuffer(sc.idx_k, 0, 1);
        e.setBuffer(k_cache, kv_off, 2);
        e.setBuffer(v_cache, kv_off, 3);
        e.setBuffer(ik_cache, ik_off, 4);
        e.setBuffer(sc_buf, iks_off, 5);
        e.setValue(krn.KvStoreArgs{ .rows = rows, .pos = pos, .qkv_stride = qkv_dim, .q_dim = qd }, 6);
    } else {
        e.setPipeline(k.kv_store);
        e.setBuffer(sc.qkv_gate, 0, 0);
        e.setBuffer(sc.idx_k, 0, 1);
        e.setBuffer(k_cache, kv_off, 2);
        e.setBuffer(v_cache, kv_off, 3);
        e.setBuffer(ik_cache, ik_off, 4);
        e.setValue(krn.KvStoreArgs{ .rows = rows, .pos = pos, .qkv_stride = qkv_dim, .q_dim = qd }, 5);
    }
    e.dispatchGroups(mtl.Size.of(1, rows, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodeDsaScores(
    k: *const Kernels,
    e: mtl.ComputeEncoder,
    sc: *const Scratch,
    ik_cache: mtl.Buffer,
    ik_off: usize,
    ik_scale: ?mtl.Buffer,
    iks_off: usize,
    br: u32,
    pos: u32,
    roff: u32,
    max_kv: u32,
    score_stride: u32,
    n_heads: u32,
    dsa_scale: f32,
) void {
    const args: krn.DsaScoreArgs = .{
        .rows = br,
        .pos = pos,
        .row_off = roff,
        .stride = score_stride,
        .n_heads = n_heads,
        .scale = dsa_scale,
    };
    if (ik_scale) |sc_buf| {
        if ((k.use_nax_quant or k.use_nax) and (br > max_verify_rows or (k.use_nax_quant and max_kv >= 16384))) {
            e.setPipeline(if (k.use_nax_quant) k.dsa_scores_nax_ik8_i8.? else k.dsa_scores_nax_ik8.?);
            e.setBuffer(sc.idx_q, 0, 0);
            e.setBuffer(sc.idx_w, 0, 1);
            e.setBuffer(ik_cache, ik_off, 2);
            e.setBuffer(sc_buf, iks_off, 3);
            e.setBuffer(sc.dsa_scores, 0, 4);
            e.setValue(args, 5);
            e.dispatchGroups(mtl.Size.of((max_kv + 127) / 128, (br + 15) / 16, 1), mtl.Size.of(128, 1, 1));
        } else {
            const rb: u32 = if (br >= 5) 8 else if (br >= 2) 4 else 1;
            e.setPipeline(if (rb == 8) k.dsa_scores_ik8_r8 else if (rb == 4) k.dsa_scores_ik8_r4 else k.dsa_scores_ik8);
            e.setBuffer(sc.idx_q, 0, 0);
            e.setBuffer(sc.idx_w, 0, 1);
            e.setBuffer(ik_cache, ik_off, 2);
            e.setBuffer(sc_buf, iks_off, 3);
            e.setBuffer(sc.dsa_scores, 0, 4);
            e.setValue(args, 5);
            e.dispatchGroups(mtl.Size.of((max_kv + 3) / 4, (br + rb - 1) / rb, 1), mtl.Size.of(128, 1, 1));
        }
    } else if (k.use_nax and (br > max_verify_rows or max_kv >= 16384)) {
        e.setPipeline(k.dsa_scores_nax.?);
        e.setBuffer(sc.idx_q, 0, 0);
        e.setBuffer(sc.idx_w, 0, 1);
        e.setBuffer(ik_cache, ik_off, 2);
        e.setBuffer(sc.dsa_scores, 0, 3);
        e.setValue(args, 4);
        e.dispatchGroups(mtl.Size.of((max_kv + 127) / 128, (br + 15) / 16, 1), mtl.Size.of(128, 1, 1));
    } else {
        const rb: u32 = if (br >= 5) 8 else if (br >= 2) 4 else 1;
        e.setPipeline(if (rb == 8) k.dsa_scores_r8 else if (rb == 4) k.dsa_scores_r4 else k.dsa_scores);
        e.setBuffer(sc.idx_q, 0, 0);
        e.setBuffer(sc.idx_w, 0, 1);
        e.setBuffer(ik_cache, ik_off, 2);
        e.setBuffer(sc.dsa_scores, 0, 3);
        e.setValue(args, 4);
        e.dispatchGroups(mtl.Size.of((max_kv + 3) / 4, (br + rb - 1) / rb, 1), mtl.Size.of(128, 1, 1));
    }
}

pub fn encodeDsaTopk(
    k: *const Kernels,
    e: mtl.ComputeEncoder,
    sc: *const Scratch,
    br: u32,
    pos: u32,
    roff: u32,
    max_kv: u32,
    score_stride: u32,
    topk: u32,
) void {
    const parts: u32 = if (max_kv <= 8192) 1 else @min(scr.max_topk_parts, @max(@as(u32, 16), (max_kv + 1023) / 1024));
    if (parts == 1) {
        e.setPipeline(k.dsa_topk);
        e.setBuffer(sc.dsa_scores, 0, 0);
        e.setBuffer(sc.topk_idx, 0, 1);
        e.setValue(krn.DsaTopkArgs{ .rows = br, .pos = pos, .row_off = roff, .stride = score_stride, .topk = topk }, 2);
        e.dispatchGroups(mtl.Size.of(br, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
        return;
    }
    var pa: krn.DsaTopkPartArgs = .{ .rows = br, .pos = pos, .row_off = roff, .stride = score_stride, .topk = topk, .parts = parts, .pass = 0 };
    e.setPipeline(k.dsa_topk_init);
    e.setBuffer(sc.dsa_hist, 0, 0);
    e.setBuffer(sc.dsa_state, 0, 1);
    e.setValue(pa, 2);
    e.dispatchGroups(mtl.Size.of(br, 1, 1), mtl.Size.of(256, 1, 1));
    e.barrier();
    for (0..4) |pi| {
        pa.pass = @intCast(pi);
        e.setPipeline(k.dsa_topk_hist);
        e.setBuffer(sc.dsa_scores, 0, 0);
        e.setBuffer(sc.dsa_state, 0, 1);
        e.setBuffer(sc.dsa_hist, 0, 2);
        e.setValue(pa, 3);
        e.dispatchGroups(mtl.Size.of(parts, br, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
        e.setPipeline(k.dsa_topk_pick);
        e.setBuffer(sc.dsa_hist, 0, 0);
        e.setBuffer(sc.dsa_state, 0, 1);
        e.setValue(pa, 2);
        e.dispatchGroups(mtl.Size.of(br, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
    }
    e.setPipeline(k.dsa_topk_count);
    e.setBuffer(sc.dsa_scores, 0, 0);
    e.setBuffer(sc.dsa_state, 0, 1);
    e.setBuffer(sc.dsa_blk_cnt, 0, 2);
    e.setValue(pa, 3);
    e.dispatchGroups(mtl.Size.of(parts, br, 1), mtl.Size.of(256, 1, 1));
    e.barrier();
    e.setPipeline(k.dsa_topk_emit);
    e.setBuffer(sc.dsa_scores, 0, 0);
    e.setBuffer(sc.dsa_state, 0, 1);
    e.setBuffer(sc.dsa_blk_cnt, 0, 2);
    e.setBuffer(sc.topk_idx, 0, 3);
    e.setValue(pa, 4);
    e.dispatchGroups(mtl.Size.of(parts, br, 1), mtl.Size.of(256, 1, 1));
    e.barrier();
}

pub fn encodeWideWrite(k: *const Kernels, e: mtl.ComputeEncoder, streams: mtl.Buffer, upd: mtl.Buffer, extra: mtl.Buffer, has_extra: bool, rows: u32, D: u32, conn: mdl.WideConn) void {
    e.setPipeline(k.wide_write);
    e.setBuffer(streams, 0, 0);
    e.setBuffer(upd, 0, 1);
    e.setBuffer(extra, 0, 2);
    e.setValue(krn.WideWriteArgs{
        .rows = rows,
        .D = D,
        .has_extra = @intFromBool(has_extra),
        .w0 = conn.write[0],
        .w1 = conn.write[1],
        .w2 = conn.write[2],
        .t0 = conn.ret[0],
        .t1 = conn.ret[1],
        .t2 = conn.ret[2],
    }, 3);
    e.dispatchGroups(mtl.Size.of(((D / 4) + 127) / 128, rows, 1), mtl.Size.of(128, 1, 1));
}
