//! Mistral 5 Metal forward pass (embed, 52 hybrid blocks, readout, LM head, optional MTP absorb).
const std = @import("std");
const mtl = @import("metal");
const mdl = @import("model.zig");
const krn = @import("kernels.zig");
const q8s = @import("q8_store.zig");
const scr = @import("scratch.zig");
const enc = @import("encode.zig");
const mixer = @import("forward_mixer.zig");
const mtp_mod = @import("mtp.zig");
const be_mod = @import("backend.zig");
const Q8Mat = q8s.Q8Mat;
const Q8Block = q8s.Q8Block;
const Metal = be_mod.Metal;
const ForwardOpts = be_mod.Metal.ForwardOpts;
const gpu_rows = scr.gpu_rows;
const max_verify_rows = scr.max_verify_rows;

pub fn forwardSlotEx(m: *Metal, slot: u32, ids: []const u32, opts: ForwardOpts) !void {
    if (!m.healthy.load(.acquire)) return error.Mistral5EngineFailed;
    const rows: u32 = @intCast(ids.len);
    if (rows == 0 or rows > gpu_rows) return error.InvalidMistral5Rows;
    if (opts.all_logits and rows > max_verify_rows) return error.InvalidMistral5Rows;
    if (opts.mtp_follow.len > rows) return error.InvalidMistral5Rows;
    const sl = &m.slots[slot];
    const pos = sl.pos;
    const c = &m.model.c;
    if (pos + rows > m.max_ctx) return error.Mistral5ContextLimit;
    for (ids) |id| if (id >= c.vocab_size) return error.Mistral5TokenOutOfRange;

    @memcpy(m.scratch.ids.slice(u32, rows), ids);
    if (opts.mtp_follow.len > 0) {
        if (sl.mtp_pos + @as(u32, @intCast(opts.mtp_follow.len)) > m.max_ctx) return error.Mistral5ContextLimit;
        @memcpy(m.scratch.mtp_ids.slice(u32, opts.mtp_follow.len), opts.mtp_follow);
    }
    const words = (c.vocab_size + 31) / 32;
    const draw_rows: u32 = if (opts.all_logits) rows else 1;
    const mask_rows: u32 = if (opts.masks.len >= words) @intCast(@min(@as(usize, draw_rows), opts.masks.len / words)) else 0;
    if (mask_rows > 0) {
        @memcpy(m.scratch.grammar_bits.slice(u32, @as(usize, mask_rows) * words), opts.masks[0 .. @as(usize, mask_rows) * words]);
    }
    const use_gpu_sample: bool = if (opts.sampling) |samp|
        samp.temperature > 0 and opts.positions.len == draw_rows and opts.positions[draw_rows - 1] <= std.math.maxInt(u32)
    else
        false;

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const round_name: []const u8 = if (rows == 1) (if (pos >= c.dsa_topk) "decode_sparse" else "decode") else if (opts.all_logits) "verify" else "prefill";
    m.queue.roundBegin(round_name);
    const cb = m.queue.commandBuffer();
    if (sl.pending_rollback) |ridx| {
        const b = cb.blit();
        b.copy(sl.ssm_hist.?, @as(usize, ridx) * m.ssm_slot_bytes, sl.ssm, 0, m.ssm_bytes);
        b.copy(sl.conv_hist.?, @as(usize, ridx) * m.conv_slot_bytes, sl.conv, 0, m.conv_bytes);
        b.end();
        sl.pending_rollback = null;
    }
    const e = cb.compute(.concurrent);
    const k = &m.k;
    const sc = &m.scratch;
    const D = c.dim;

    // 1. Embed into 3-stream wide residual (+ scatter encoded vision rows if present)
    e.setPipeline(k.embed_wide);
    e.setBuffer(sc.ids, 0, 0);
    e.setBuffer(m.model.embed, 0, 1);
    e.setBuffer(sc.streams, 0, 2);
    e.setValue(krn.EmbedArgs{ .rows = rows, .D = D }, 3);
    e.dispatchGroups(mtl.Size.of((D / 8 + 31) / 32, rows, 1), mtl.Size.of(32, 1, 1));
    e.barrier();

    if (sl.vis_emb) |vemb| if (sl.vis_spans.items.len > 0) {
        var did_vis = false;
        const end_pos = pos + rows;
        for (sl.vis_spans.items) |sp| {
            const lo = @max(sp.at, pos);
            const hi = @min(sp.at + sp.tokens, end_pos);
            if (lo >= hi) continue;
            const cnt = hi - lo;
            e.setPipeline(k.scatter_vis_wide);
            e.setBuffer(vemb, 0, 0);
            e.setBuffer(sc.streams, 0, 1);
            e.setValue(krn.ScatterVisArgs{ .count = cnt, .D = D, .dst_off = lo - pos, .src_off = sp.src_off + (lo - sp.at) }, 2);
            e.dispatchGroups(mtl.Size.of((D / 8 + 31) / 32, cnt, 1), mtl.Size.of(32, 1, 1));
            did_vis = true;
        }
        if (did_vis) e.barrier();
    };

    // 2. 40 hybrid decoder blocks (concurrent encoder overlaps shortcut MoE with mixer, fused wide write+read).
    const specs = c.blockSlice();
    if (specs.len > 0) {
        enc.encodeBlockEntryRead(k, e, sc, &m.model.blocks[0], specs[0].ffn_kind == .moe, rows, D, c.norm_eps);
        e.barrier();
    }
    for (specs, 0..) |spec, bi| {
        const bw = &m.model.blocks[bi];
        const q8b: ?*const Q8Block = if (opts.allow_q8) (if (m.q8) |*qs| &qs.blocks[bi] else null) else null;
        const is_moe = (spec.ffn_kind == .moe);
        const has_next = (bi + 1 < specs.len);
        const next_bw: ?*const mdl.BlockWeights = if (has_next) &m.model.blocks[bi + 1] else null;
        const next_moe = has_next and (specs[bi + 1].ffn_kind == .moe);

        // Helper: MoE routed expert stages launched alongside mixer waves (all read sc.shortcut, disjoint buffers!).
        const use_grp = rows > 1;
        const use_ver = use_grp and rows <= max_verify_rows;
        const use_nax_moe = use_grp and k.use_nax and rows > max_verify_rows;
        const use_m64 = use_nax_moe and rows > 1024;
        const tile_m: u32 = if (use_ver) 4 else if (!use_nax_moe) 0 else if (use_m64) 64 else 32;
        const E = c.num_experts;
        const topk = c.num_experts_per_tok;
        const L = c.expert_latent_dim;
        const I = c.expert_hidden_dim;
        const late_plan = use_grp and !(use_ver and E <= 512 and topk <= 32);
        const max_tiles: u32 = @min(E, rows * topk) + if (tile_m > 0) (rows * topk) / tile_m else 0;

        const bx: mixer.BlockCtx = .{
            .spec = spec,
            .bw = bw,
            .q8b = q8b,
            .next_bw = next_bw,
            .next_moe = next_moe,
            .is_moe = is_moe,
            .rows = rows,
            .pos = pos,
            .use_grp = use_grp,
            .use_ver = use_ver,
            .use_nax_moe = use_nax_moe,
            .use_m64 = use_m64,
            .tile_m = tile_m,
            .late_plan = late_plan,
            .max_tiles = max_tiles,
            .save_hist = opts.save_hist,
        };
        if (spec.is_full_attn) mixer.encodeFullAttn(m, sl, e, bx) else mixer.encodeGdp(m, sl, e, bx);

        // Optional FFN (sc.normed ready from mixer write-read; write fuses into next block read).
        switch (bw.ffn) {
            .none => {},
            .dense => |*dw| {
                enc.linSum(k, e, sc.normed, sc.xsum_a, dw.w1, if (q8b) |q| q.w1 else null, sc.ffn_mid, sc.xsum_mid, false, rows, c.hidden_dim, D, krn.lin_act | krn.lin_xsum, c.clamp_scale);
                e.barrier();
                enc.linSum(k, e, sc.ffn_mid, sc.xsum_mid, dw.w2, if (q8b) |q| q.w2 else null, sc.upd, sc.xsum_mid, false, rows, D, c.hidden_dim, 0, 0);
                e.barrier();
                enc.encodeWriteToNextBlock(k, e, sc, false, dw.conn, next_bw, next_moe, rows, D, c.norm_eps);
                e.barrier();
            },
            .moe => |*mw| {
                enc.linSum(k, e, sc.normed, sc.xsum_a, mw.sh_w1, if (q8b) |q| q.sh_w1 else null, sc.sh_mid, sc.xsum_mid, false, rows, I, D, krn.lin_act | krn.lin_xsum, c.clamp_scale);
                const need_late_up = !spec.is_full_attn and late_plan and !(k.use_nax and rows >= 32 and c.gdp_num_householder == 3);
                if (need_late_up) {
                    enc.linSum(k, e, sc.latent_out, sc.xsum_b, mw.up_proj, if (q8b) |q| q.up_proj else null, sc.extra, sc.xsum_b, false, rows, D, L, 0, 0);
                }
                e.barrier();
                enc.linSum(k, e, sc.sh_mid, sc.xsum_mid, mw.sh_w2, if (q8b) |q| q.sh_w2 else null, sc.upd, sc.xsum_mid, false, rows, D, I, 0, 0);
                e.barrier();
                enc.encodeWriteToNextBlock(k, e, sc, true, mw.conn, next_bw, next_moe, rows, D, c.norm_eps);
                e.barrier();
            },
        }
    }

    // 3. Final readout + LM head (FP32 logits) + GPU argmax (+ optional MTP prefill absorb)
    const q8_lm: ?Q8Mat = if (m.q8) |*qs| qs.lm_head else null;
    if (opts.all_logits) {
        if (opts.save_last_h and sl.last_h != null) {
            e.setPipeline(k.wide_read_norm_save);
            e.setBuffer(sc.streams, 0, 0);
            e.setBuffer(m.model.norm, 0, 1);
            e.setBuffer(sl.last_h.?, 0, 2);
            e.setBuffer(sc.normed, 0, 3);
            e.setBuffer(sc.xsum_a, 0, 4);
            e.setValue(krn.WideReadSaveArgs{ .rows = rows, .D = D, .write_norm = 3, .r0 = m.model.readout[0], .r1 = m.model.readout[1], .r2 = m.model.readout[2], .eps = c.norm_eps }, 5);
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
        } else {
            enc.encodeWideRead(k, e, sc.streams, m.model.norm, sc.normed, sc.xsum_a, rows, D, m.model.readout, c.norm_eps);
        }
        e.barrier();
        enc.linSum(k, e, sc.normed, sc.xsum_a, m.model.lm_head, q8_lm, sl.logits, sc.xsum_a, true, rows, c.vocab_size, D, 0, 0);
        e.barrier();
        if (mask_rows > 0) {
            enc.encodeGrammarMask(k, e, sl.logits, sc.grammar_bits, c.vocab_size, words, mask_rows);
            e.barrier();
        }
        if (use_gpu_sample) {
            enc.encodeSampleFull(k, e, sl.logits, sl.argmax, 0, opts.sampling.?, opts.positions, c.vocab_size);
        } else {
            e.setPipeline(k.argmax_f32);
            e.setBuffer(sl.logits, 0, 0);
            e.setBuffer(sl.argmax, 0, 1);
            e.setValue(c.vocab_size, 2);
            e.dispatchGroups(mtl.Size.of(1, rows, 1), mtl.Size.of(1024, 1, 1));
        }
    } else {
        const mlen: u32 = @intCast(opts.mtp_follow.len);
        const last_off = @as(usize, rows - 1) * 3 * D * 2;
        var did_read = false;
        if (mlen > 0 and m.model.mtp != null) {
            e.setPipeline(k.wide_read_norm_save);
            e.setBuffer(sc.streams, 0, 0);
            e.setBuffer(m.model.norm, 0, 1);
            e.setBuffer(sc.raw_h, 0, 2);
            e.setBuffer(sc.normed, 0, 3);
            e.setBuffer(sc.xsum_a, 0, 4);
            e.setValue(krn.WideReadSaveArgs{ .rows = mlen, .D = D, .write_norm = 2, .r0 = m.model.readout[0], .r1 = m.model.readout[1], .r2 = m.model.readout[2], .eps = c.norm_eps }, 5);
            e.dispatchGroups(mtl.Size.of(mlen, 1, 1), mtl.Size.of(256, 1, 1));
            did_read = true;
        }
        if (opts.save_last_h and sl.last_h != null) {
            e.setPipeline(k.wide_read_norm_save);
            e.setBuffer(sc.streams, last_off, 0);
            e.setBuffer(m.model.norm, 0, 1);
            e.setBuffer(sl.last_h.?, 0, 2);
            e.setBuffer(sc.normed, 0, 3);
            e.setBuffer(sc.xsum_a, 0, 4);
            e.setValue(krn.WideReadSaveArgs{ .rows = 1, .D = D, .write_norm = @as(u32, @intFromBool(opts.need_logits)) | 2, .r0 = m.model.readout[0], .r1 = m.model.readout[1], .r2 = m.model.readout[2], .eps = c.norm_eps }, 5);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
            did_read = true;
        } else if (opts.need_logits) {
            e.setPipeline(k.wide_read_norm);
            e.setBuffer(sc.streams, last_off, 0);
            e.setBuffer(m.model.norm, 0, 1);
            e.setBuffer(sc.normed, 0, 2);
            e.setBuffer(sc.xsum_a, 0, 3);
            e.setValue(krn.WideReadArgs{ .rows = 1, .D = D, .r0 = m.model.readout[0], .r1 = m.model.readout[1], .r2 = m.model.readout[2], .eps = c.norm_eps }, 4);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
            did_read = true;
        }
        if (did_read) e.barrier();
        if (opts.need_logits) {
            enc.linSum(k, e, sc.normed, sc.xsum_a, m.model.lm_head, q8_lm, sl.logits, sc.xsum_a, true, 1, c.vocab_size, D, 0, 0);
            e.barrier();
            if (mask_rows > 0) {
                enc.encodeGrammarMask(k, e, sl.logits, sc.grammar_bits, c.vocab_size, words, mask_rows);
                e.barrier();
            }
            if (use_gpu_sample) {
                enc.encodeSampleFull(k, e, sl.logits, sl.argmax, 0, opts.sampling.?, opts.positions, c.vocab_size);
            } else {
                e.setPipeline(k.argmax_f32);
                e.setBuffer(sl.logits, 0, 0);
                e.setBuffer(sl.argmax, 0, 1);
                e.setValue(c.vocab_size, 2);
                e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1024, 1, 1));
            }
            if (mlen > 0 and m.model.mtp != null) e.barrier();
        }
        if (mlen > 0) if (m.model.mtp) |*mt| {
            const q8_mlin: ?Q8Mat = if (opts.allow_q8) (if (m.q8) |*qs| qs.mtp_linear else null) else null;
            const q8_mblk: ?*const Q8Block = if (opts.allow_q8) (if (m.q8) |*qs| &qs.mtp_block else null) else null;
            enc.encodeMtpFuse(k, e, sc.mtp_ids, 0, m.model.embed, sc.raw_h, 0, mt.norm_e, mt.norm_h, sc.mtp_cat, mlen, D, 0, 0, c.norm_eps);
            e.barrier();
            enc.lin(k, e, sc.mtp_cat, mt.linear, q8_mlin, sc.mtp_h, false, mlen, D, D * 2, 0, 0);
            e.barrier();
            mtp_mod.encodeMtpLayer(k, e, sc, mt, q8_mblk, sl.mtp_k_cache.?, sl.mtp_v_cache.?, sl.mtp_ik_cache.?, sl.mtp_ik_scale, c, m.score_stride, sc.mtp_h, sl.mtp_pos, mlen);
        };
    }

    e.end();
    cb.commit();
    cb.wait();
    m.queue.roundEnd();
    if (cb.failure()) |msg| {
        std.log.err("mistral5: Metal command buffer failed: {s}", .{msg});
        m.healthy.store(false, .release);
        return error.Mistral5GpuFailed;
    }
    sl.pos = pos + rows;
    if (!opts.all_logits and opts.need_logits and mask_rows == 0 and opts.positions.len == 1 and (use_gpu_sample or opts.sampling == null or opts.sampling.?.temperature == 0)) {
        sl.gpu_drawn_pos = opts.positions[0];
        sl.gpu_drawn_tok = sl.argmax.slice(u32, 1)[0];
    } else {
        sl.gpu_drawn_pos = null;
    }
    if (!opts.all_logits and opts.mtp_follow.len > 0 and m.model.mtp != null) {
        sl.mtp_pos += @intCast(opts.mtp_follow.len);
    }
}
