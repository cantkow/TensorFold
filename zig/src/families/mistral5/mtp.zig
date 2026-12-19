//! Mistral 5 MTP-3 speculative drafting, rollback scheduling, and MTP layer encoder.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const cfg = @import("config.zig");
const mdl = @import("model.zig");
const krn = @import("kernels.zig");
const q8s = @import("q8_store.zig");
const scr = @import("scratch.zig");
const enc = @import("encode.zig");
const be_mod = @import("backend.zig");
const Config = cfg.Config;
const Kernels = krn.Kernels;
const Q8Mat = q8s.Q8Mat;
const Q8Block = q8s.Q8Block;
const Scratch = scr.Scratch;
const Metal = be_mod.Metal;
const max_verify_rows = scr.max_verify_rows;
const max_mqa_splits = scr.max_mqa_splits;
const dsa_batch_rows = scr.dsa_batch_rows;

pub fn keepSlot(m: *Metal, slot: u32, keep_n: u32) !void {
    const sl = &m.slots[slot];
    if (keep_n == 0 or keep_n > sl.last_verify_rows) return error.Mistral5Window;
    // Defer SSM/conv rollback blit to next forwardSlotEx (draftSlot never touches GDP state).
    sl.pending_rollback = if (keep_n < sl.last_verify_rows) keep_n - 1 else null;
    sl.pos = sl.last_verify_start + keep_n;
}

pub fn draftSlot(m: *Metal, slot: u32, follow: []const u32, depth: u32) ![]const u32 {
    return draftSlotEx(m, slot, follow, depth, null);
}

pub fn draftSlotEx(m: *Metal, slot: u32, follow: []const u32, depth: u32, sampling: ?lanes.Sampling) ![]const u32 {
    if (!m.healthy.load(.acquire)) return error.Mistral5EngineFailed;
    const mt = &(m.model.mtp orelse return error.Mistral5NoDraftHead);
    const sl = &m.slots[slot];
    const k_rows: u32 = @intCast(follow.len);
    if (k_rows == 0 or k_rows > max_verify_rows) return error.Mistral5Window;
    if (sl.mtp_pos + k_rows > m.max_ctx) return error.Mistral5ContextLimit;
    for (follow) |id| if (id >= m.model.c.vocab_size) return error.Mistral5TokenOutOfRange;

    const c = &m.model.c;
    const D = c.dim;
    const k = &m.k;
    const sc = &m.scratch;
    @memcpy(sc.mtp_ids.slice(u32, k_rows), follow);

    const commit_pos = sl.mtp_pos + k_rows;
    const room = if (commit_pos < m.max_ctx) m.max_ctx - commit_pos else 0;
    const want_depth: u32 = @min(depth, @min(m.mtp_depth, room));
    const q8_mlin: ?Q8Mat = if (m.q8) |*qs| qs.mtp_linear else null;
    const q8_mblk: ?*const Q8Block = if (m.q8) |*qs| &qs.mtp_block else null;
    const q8_lm: ?Q8Mat = if (m.q8) |*qs| qs.lm_head else null;
    const q4_lm: ?Q8Mat = if (m.q8) |*qs| qs.lm_head_q4 else null;
    const draft_vocab: u32 = if (m.q8) |*qs| (if (qs.lm_head_q4_vocab > 0) qs.lm_head_q4_vocab else c.vocab_size) else c.vocab_size;

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    m.queue.roundBegin("mtp_draft");
    const cb = m.queue.commandBuffer();
    const e = cb.compute(.concurrent);

    // Absorb k_rows kept (h, follow_tok) pairs into MTP KV cache at sl.mtp_pos.
    enc.encodeMtpFuse(k, e, sc.mtp_ids, 0, m.model.embed, sl.last_h.?, 0, mt.norm_e, mt.norm_h, sc.mtp_cat, k_rows, D, 0, 0, c.norm_eps);
    e.barrier();
    enc.lin(k, e, sc.mtp_cat, mt.linear, q8_mlin, sc.mtp_h, false, k_rows, D, D * 2, 0, 0);
    e.barrier();
    encodeMtpLayer(k, e, sc, mt, q8_mblk, sl.mtp_k_cache.?, sl.mtp_v_cache.?, sl.mtp_ik_cache.?, sl.mtp_ik_scale, c, m.score_stride, sc.mtp_h, sl.mtp_pos, k_rows);

    // Chain up to want_depth speculative drafts (d = 0..want_depth-1) without advancing committed mtp_pos.
    const coupled = if (sampling) |samp|
        samp.temperature > 0 and @as(u64, commit_pos) + want_depth <= std.math.maxInt(u32)
    else
        false;
    for (0..want_depth) |di| {
        const d: u32 = @intCast(di);
        if (d == 0) {
            const last_h_off = @as(usize, k_rows - 1) * D * 2;
            enc.encodeRmsNorm(k, e, sc.mtp_h, last_h_off, mt.norm, sc.normed, 0, 1, D, c.norm_eps);
            e.barrier();
        } else {
            enc.encodeMtpFuse(k, e, sl.argmax, 0, m.model.embed, sc.normed, 0, mt.norm_e, mt.norm_h, sc.mtp_cat, 1, D, d - 1, 0, c.norm_eps);
            e.barrier();
            enc.lin(k, e, sc.mtp_cat, mt.linear, q8_mlin, sc.mtp_cur_h, false, 1, D, D * 2, 0, 0);
            e.barrier();
            encodeMtpLayer(k, e, sc, mt, q8_mblk, sl.mtp_k_cache.?, sl.mtp_v_cache.?, sl.mtp_ik_cache.?, sl.mtp_ik_scale, c, m.score_stride, sc.mtp_cur_h, commit_pos + (d - 1), 1);
            enc.encodeRmsNorm(k, e, sc.mtp_cur_h, 0, mt.norm, sc.normed, 0, 1, D, c.norm_eps);
            e.barrier();
        }
        const lm_n: u32 = if (q4_lm != null) draft_vocab else c.vocab_size;
        if (!coupled and q4_lm != null and q4_lm.?.is_q4a) {
            const qm4 = q4_lm.?;
            const n_parts: u32 = (lm_n + 7) / 8;
            e.setPipeline(k.q4a_lm_top1_part);
            e.setBuffer(sc.normed, 0, 0);
            e.setBuffer(qm4.q, 0, 1);
            e.setBuffer(qm4.s, 0, 2);
            e.setBuffer(sl.logits, 0, 3);
            e.setValue(krn.LinearArgs{ .M = 1, .N = lm_n, .K = D, .x_stride = D, .y_stride = lm_n, .flags = 0, .clamp_scale = 0 }, 4);
            e.dispatchGroups(mtl.Size.of(n_parts, 1, 1), mtl.Size.of(128, 1, 1));
            e.barrier();
            e.setPipeline(k.top1_prob_reduce);
            e.setBuffer(sl.logits, 0, 0);
            e.setBuffer(sl.argmax, @as(usize, d) * 4, 1);
            e.setBuffer(sl.draft_probs_buf.?, @as(usize, d) * 4, 2);
            e.setValue(n_parts, 3);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1024, 1, 1));
        } else {
            if (q4_lm) |qm4| {
                if (qm4.is_q4a) {
                    k.linearQ4a(e, .{ .buf = sc.normed }, qm4.q, qm4.s, .{ .buf = sl.logits }, true, 1, lm_n, D, 0, 0);
                } else {
                    k.linearQ4(e, .{ .buf = sc.normed }, qm4.q, qm4.s, .{ .buf = sl.logits }, true, 1, lm_n, D, 0, 0);
                }
            } else {
                const lm_fb = if (q8_lm) |q| (if (q.is_q4a and q.is_nax) null else q8_lm) else null;
                enc.lin(k, e, sc.normed, m.model.lm_head, lm_fb, sl.logits, true, 1, c.vocab_size, D, 0, 0);
            }
            e.barrier();
            if (coupled) {
                const draft_pos = [1]u64{@as(u64, commit_pos) + 1 + d};
                enc.encodeSampleFull(k, e, sl.logits, sl.argmax, @as(usize, d) * 4, sampling.?, &draft_pos, lm_n);
                e.barrier();
                e.setPipeline(k.picked_prob_f32);
                e.setBuffer(sl.logits, 0, 0);
                e.setBuffer(sl.argmax, @as(usize, d) * 4, 1);
                e.setBuffer(sl.draft_probs_buf.?, @as(usize, d) * 4, 2);
                e.setValue(krn.PickProbArgs{ .vocab = lm_n, .inv_t = lanes.gpu_rule.rule(sampling.?).inv_t }, 3);
                e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1024, 1, 1));
            } else {
                e.setPipeline(k.argmax_prob_f32);
                e.setBuffer(sl.logits, 0, 0);
                e.setBuffer(sl.argmax, @as(usize, d) * 4, 1);
                e.setBuffer(sl.draft_probs_buf.?, @as(usize, d) * 4, 2);
                e.setValue(lm_n, 3);
                e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1024, 1, 1));
            }
        }
        if (d + 1 < want_depth) e.barrier();
    }

    e.end();
    cb.commit();
    cb.wait();
    m.queue.roundEnd();
    if (cb.failure()) |msg| {
        std.log.err("mistral5: MTP draft command buffer failed: {s}", .{msg});
        m.healthy.store(false, .release);
        return error.Mistral5GpuFailed;
    }
    sl.mtp_pos = commit_pos;
    sl.held_count = want_depth;
    if (want_depth > 0) {
        @memcpy(sl.held_drafts[0..want_depth], sl.argmax.slice(u32, want_depth));
        @memcpy(sl.held_probs[0..want_depth], sl.draft_probs_buf.?.slice(f32, want_depth));
    }
    return sl.held_drafts[0..want_depth];
}

pub fn encodeMtpLayer(
    k: *const Kernels,
    e: mtl.ComputeEncoder,
    sc: *const Scratch,
    mt: *const mdl.MtpWeights,
    q8b: ?*const Q8Block,
    k_cache: mtl.Buffer,
    v_cache: mtl.Buffer,
    ik_cache: mtl.Buffer,
    ik_scale: ?mtl.Buffer,
    c: *const Config,
    score_stride: u32,
    x_buf: mtl.Buffer,
    pos: u32,
    rows: u32,
) void {
    const D = c.dim;
    const E = c.num_experts;
    const topk = c.num_experts_per_tok;
    const L = c.expert_latent_dim;
    const I = c.expert_hidden_dim;
    const qd = c.n_heads * 256;
    const qkv_dim = qd + 512;
    const dsa_topk = c.mtp_dsa_topk;
    const need_dsa = pos + rows > dsa_topk;
    const use_grp = rows > 1;
    const use_ver = use_grp and rows <= max_verify_rows;
    const late_plan = use_grp and !(use_ver and E <= 512 and topk <= 32);
    const use_nax_moe = use_grp and k.use_nax and rows > max_verify_rows;
    const use_m64 = use_nax_moe and rows > 1024;
    const tile_m: u32 = if (use_ver) 4 else if (!use_nax_moe) 0 else if (use_m64) 64 else 32;
    const max_tiles: u32 = @min(E, rows * topk) + if (tile_m > 0) (rows * topk) / tile_m else 0;
    const fw = &mt.attn;
    const iw = &fw.indexer;
    const mw = &mt.moe;
    const has_sc = c.mtp_shortcut_moe;
    const dsa_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.dsa_head_dim * c.dsa_n_heads)));

    // Entry RMSNorm: dual norm if shortcut MoE (Nano), single norm if sequential MoE (Flash).
    if (has_sc) {
        e.setPipeline(k.rmsnorm_pair);
        e.setBuffer(x_buf, 0, 0);
        e.setBuffer(mt.attn_norm, 0, 1);
        e.setBuffer(mw.shortcut_norm.?, 0, 2);
        e.setBuffer(sc.normed, 0, 3);
        e.setBuffer(sc.shortcut, 0, 4);
        e.setValue(krn.RmsArgs{ .rows = rows, .D = D, .eps = c.norm_eps }, 5);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    } else {
        enc.encodeRmsNorm(k, e, x_buf, 0, mt.attn_norm, sc.normed, 0, rows, D, c.norm_eps);
    }
    e.barrier();

    enc.lin(k, e, sc.normed, fw.wqkv, if (q8b) |q| q.wqkv_gate else null, sc.qkv_gate, false, rows, qkv_dim, D, 0, 0);
    enc.lin(k, e, sc.normed, iw.wk, if (q8b) |q| q.wk else null, sc.idx_k_raw, false, rows, 128, D, 0, 0);
    if (need_dsa) {
        k.layerNorm(e, .{ .buf = sc.normed }, .{ .buf = iw.q_in_norm_w }, .{ .buf = iw.q_in_norm_b }, .{ .buf = sc.idx_q_in }, rows, D, D, D, c.dsa_norm_eps);
        k.linear(e, .{ .buf = sc.normed }, .{ .buf = iw.weights_proj }, .{ .buf = sc.idx_w }, true, rows, c.dsa_n_heads, D, 0, 0, 0, 0);
    }
    if (has_sc) {
        enc.lin(k, e, sc.shortcut, mw.gate, if (q8b) |q| q.gate else null, sc.router_logits, true, rows, E, D, 0, 0);
        enc.lin(k, e, sc.shortcut, mw.down_proj, if (q8b) |q| q.down_proj else null, sc.latent_in, false, rows, L, D, 0, 0);
    }
    e.barrier();

    k.layerNorm(e, .{ .buf = sc.idx_k_raw }, .{ .buf = iw.k_norm_w }, .{ .buf = iw.k_norm_b }, .{ .buf = sc.idx_k }, rows, 128, 128, 128, c.dsa_norm_eps);
    if (need_dsa) {
        enc.lin(k, e, sc.idx_q_in, iw.wq_b, if (q8b) |q| q.wq_b else null, sc.idx_q, false, rows, c.dsa_n_heads * c.dsa_head_dim, D, 0, 0);
    }
    if (has_sc) {
        if (use_ver and !late_plan) {
            enc.encodeRouteTopkPlan(k, e, sc, mw, rows, E, topk, tile_m, c.router_bias_in_logit, c.routed_scale);
        } else {
            enc.encodeRouteTopk(k, e, sc, mw, rows, E, topk, c.router_bias_in_logit, c.routed_scale);
        }
    }
    e.barrier();

    enc.encodeKvStore(k, e, sc, k_cache, v_cache, 0, ik_cache, 0, ik_scale, 0, rows, pos, qkv_dim, qd);
    if (has_sc) {
        if (late_plan) enc.encodeRoutePlan(k, e, sc, rows * topk, E, tile_m) else enc.encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, use_grp, use_ver, use_nax_moe, use_m64, max_tiles);
    }
    e.barrier();

    if (need_dsa) {
        var roff: u32 = 0;
        var launched_moe = false;
        while (roff < rows) : (roff += dsa_batch_rows) {
            const br = @min(dsa_batch_rows, rows - roff);
            const max_kv = pos + roff + br;
            if (max_kv <= dsa_topk) continue;
            enc.encodeDsaScores(k, e, sc, ik_cache, 0, ik_scale, 0, br, pos, roff, max_kv, score_stride, c.dsa_n_heads, dsa_scale);
            if (has_sc and !launched_moe) {
                if (late_plan) enc.encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, true, use_ver, use_nax_moe, use_m64, max_tiles) else enc.encodeMxfp4W2(k, e, sc, mw, L, I, topk, use_grp, use_ver, use_nax_moe, use_m64, max_tiles);
                launched_moe = true;
            }
            e.barrier();
            enc.encodeDsaTopk(k, e, sc, br, pos, roff, max_kv, score_stride, dsa_topk);
        }
        if (has_sc and !launched_moe) {
            if (late_plan) enc.encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, true, use_ver, use_nax_moe, use_m64, max_tiles) else enc.encodeMxfp4W2(k, e, sc, mw, L, I, topk, use_grp, use_ver, use_nax_moe, use_m64, max_tiles);
            e.barrier();
        }
    } else if (has_sc) {
        if (late_plan) enc.encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, true, use_ver, use_nax_moe, use_m64, max_tiles) else enc.encodeMxfp4W2(k, e, sc, mw, L, I, topk, use_grp, use_ver, use_nax_moe, use_m64, max_tiles);
        e.barrier();
    }

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
    const eff_keys: u32 = @min(pos + 1, dsa_topk);
    const splits: u32 = if (rows > 1) max_mqa_splits else (if (eff_keys <= 128) 1 else if (eff_keys <= 512) 8 else if (eff_keys <= 1024) 16 else max_mqa_splits);
    const mqa_args: krn.MqaArgs = .{ .rows = rows, .pos = pos, .n_heads = c.n_heads, .qkv_stride = qkv_dim, .topk = dsa_topk, .splits = splits, .scale = scale };
    if (rows <= max_verify_rows) {
        e.setPipeline(k.mqa_split);
        e.setBuffer(sc.qkv_gate, 0, 0);
        e.setBuffer(k_cache, 0, 1);
        e.setBuffer(v_cache, 0, 2);
        e.setBuffer(sc.topk_idx, 0, 3);
        e.setBuffer(sc.mqa_part_o, 0, 4);
        e.setBuffer(sc.mqa_part_ml, 0, 5);
        e.setValue(mqa_args, 6);
        e.dispatchGroups(mtl.Size.of((c.n_heads + 3) / 4, splits, rows), mtl.Size.of(128, 1, 1));
        if (has_sc) {
            if (late_plan) enc.encodeMxfp4W2(k, e, sc, mw, L, I, topk, true, use_ver, use_nax_moe, use_m64, max_tiles) else enc.encodeMoeCombine(k, e, sc, mw, rows, L, topk, use_grp, c.norm_eps);
        }
        e.barrier();

        e.setPipeline(k.mqa_merge);
        e.setBuffer(sc.mqa_part_o, 0, 0);
        e.setBuffer(sc.mqa_part_ml, 0, 1);
        e.setBuffer(sc.attn_out, 0, 2);
        e.setBuffer(sc.xsum_c, 0, 3);
        e.setValue(mqa_args, 4);
        e.dispatchGroups(mtl.Size.of(c.n_heads, rows, 1), mtl.Size.of(256, 1, 1));
        if (has_sc and !late_plan) enc.lin(k, e, sc.latent_out, mw.up_proj, if (q8b) |q| q.up_proj else null, sc.extra, false, rows, D, L, 0, 0);
        e.barrier();
    } else {
        if (k.use_nax and rows >= 16) {
            e.setPipeline(k.mqa_nax.?);
            e.setBuffer(sc.qkv_gate, 0, 0);
            e.setBuffer(k_cache, 0, 1);
            e.setBuffer(v_cache, 0, 2);
            e.setBuffer(sc.topk_idx, 0, 3);
            e.setBuffer(sc.attn_out, 0, 4);
            e.setValue(mqa_args, 5);
            e.dispatchGroups(mtl.Size.of(c.n_heads / 16, rows, 1), mtl.Size.of(128, 1, 1));
        } else {
            e.setPipeline(k.mqa_attn);
            e.setBuffer(sc.qkv_gate, 0, 0);
            e.setBuffer(k_cache, 0, 1);
            e.setBuffer(v_cache, 0, 2);
            e.setBuffer(sc.topk_idx, 0, 3);
            e.setBuffer(sc.attn_out, 0, 4);
            e.setValue(mqa_args, 5);
            e.dispatchGroups(mtl.Size.of((c.n_heads + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
        }
        if (has_sc) enc.encodeMxfp4W2(k, e, sc, mw, L, I, topk, true, use_ver, use_nax_moe, use_m64, max_tiles);
        e.barrier();
    }

    enc.lin(k, e, sc.attn_out, fw.wo, if (q8b) |q| q.wo else null, sc.upd, false, rows, D, qd, 0, 0);
    if (has_sc and late_plan) enc.encodeMoeCombine(k, e, sc, mw, rows, L, topk, true, c.norm_eps);
    e.barrier();

    enc.encodeAddRmsNorm(k, e, x_buf, sc.upd, sc.upd, mw.norm, sc.normed, false, rows, D, c.norm_eps);
    if (has_sc and late_plan) enc.lin(k, e, sc.latent_out, mw.up_proj, if (q8b) |q| q.up_proj else null, sc.extra, false, rows, D, L, 0, 0);
    e.barrier();

    if (!has_sc) {
        // Sequential MoE (Flash MTP): routed experts and shared expert both consume post-attention sc.normed.
        enc.lin(k, e, sc.normed, mw.sh_w1, if (q8b) |q| q.sh_w1 else null, sc.sh_mid, false, rows, I, D, krn.lin_act, c.clamp_scale);
        enc.lin(k, e, sc.normed, mw.gate, if (q8b) |q| q.gate else null, sc.router_logits, true, rows, E, D, 0, 0);
        enc.lin(k, e, sc.normed, mw.down_proj, if (q8b) |q| q.down_proj else null, sc.latent_in, false, rows, L, D, 0, 0);
        e.barrier();

        enc.lin(k, e, sc.sh_mid, mw.sh_w2, if (q8b) |q| q.sh_w2 else null, sc.upd, false, rows, D, I, 0, 0);
        enc.encodeRouteTopk(k, e, sc, mw, rows, E, topk, c.router_bias_in_logit, c.routed_scale);
        e.barrier();

        if (use_grp) {
            enc.encodeRoutePlan(k, e, sc, rows * topk, E, tile_m);
            e.barrier();
            enc.encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, true, use_ver, use_nax_moe, use_m64, max_tiles);
            e.barrier();
            enc.encodeMxfp4W2(k, e, sc, mw, L, I, topk, true, use_ver, use_nax_moe, use_m64, max_tiles);
            e.barrier();
            enc.encodeMoeCombine(k, e, sc, mw, rows, L, topk, true, c.norm_eps);
            e.barrier();
        } else {
            enc.encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, false, false, false, false, 0);
            e.barrier();
            enc.encodeMxfp4W2(k, e, sc, mw, L, I, topk, false, false, false, false, 0);
            e.barrier();
            enc.encodeMoeCombine(k, e, sc, mw, rows, L, topk, false, c.norm_eps);
            e.barrier();
        }
        enc.lin(k, e, sc.latent_out, mw.up_proj, if (q8b) |q| q.up_proj else null, sc.extra, false, rows, D, L, 0, 0);
        e.barrier();
        enc.encodeAddInplace(k, e, x_buf, sc.upd, sc.extra, true, rows, D);
        e.barrier();
    } else {
        enc.lin(k, e, sc.normed, mw.sh_w1, if (q8b) |q| q.sh_w1 else null, sc.sh_mid, false, rows, I, D, krn.lin_act, c.clamp_scale);
        e.barrier();
        enc.lin(k, e, sc.sh_mid, mw.sh_w2, if (q8b) |q| q.sh_w2 else null, sc.upd, false, rows, D, I, 0, 0);
        e.barrier();
        enc.encodeAddInplace(k, e, x_buf, sc.upd, sc.extra, true, rows, D);
        e.barrier();
    }
}
