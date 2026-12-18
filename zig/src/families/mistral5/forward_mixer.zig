//! Mistral 5 full-attention (DSA/MQA) and Gated DeltaProduct (GDP) mixer block encoders.
const mtl = @import("metal");
const cfg = @import("config.zig");
const mdl = @import("model.zig");
const krn = @import("kernels.zig");
const q8s = @import("q8_store.zig");
const scr = @import("scratch.zig");
const enc = @import("encode.zig");
const be_mod = @import("backend.zig");
const Q8Block = q8s.Q8Block;
const SlotState = scr.SlotState;
const Metal = be_mod.Metal;
const max_verify_rows = scr.max_verify_rows;
const max_mqa_splits = scr.max_mqa_splits;
const dsa_batch_rows = scr.dsa_batch_rows;

pub const BlockCtx = struct {
    spec: cfg.BlockSpec,
    bw: *const mdl.BlockWeights,
    q8b: ?*const Q8Block,
    next_bw: ?*const mdl.BlockWeights,
    next_moe: bool,
    is_moe: bool,
    rows: u32,
    pos: u32,
    use_grp: bool,
    use_ver: bool,
    use_nax_moe: bool,
    use_m64: bool,
    tile_m: u32,
    late_plan: bool,
    max_tiles: u32,
    save_hist: bool,
};

pub fn encodeFullAttn(m: *const Metal, sl: *const SlotState, e: mtl.ComputeEncoder, bx: BlockCtx) void {
    const k = &m.k;
    const sc = &m.scratch;
    const c = &m.model.c;
    const D = c.dim;
    const E = c.num_experts;
    const topk = c.num_experts_per_tok;
    const L = c.expert_latent_dim;
    const I = c.expert_hidden_dim;
    const kv_layer_bytes = @as(usize, m.max_ctx) * 256 * 2;
    const ik_layer_bytes = @as(usize, m.max_ctx) * 128 * 2;
    const spec = bx.spec;
    const bw = bx.bw;
    const q8b = bx.q8b;
    const next_bw = bx.next_bw;
    const next_moe = bx.next_moe;
    const is_moe = bx.is_moe;
    const rows = bx.rows;
    const pos = bx.pos;
    const use_grp = bx.use_grp;
    const use_ver = bx.use_ver;
    const use_nax_moe = bx.use_nax_moe;
    const use_m64 = bx.use_m64;
    const late_plan = bx.late_plan;
    const tile_m = bx.tile_m;
    const max_tiles = bx.max_tiles;
    const fw = &bw.mixer.full;
    const iw = &fw.indexer;
    const qd = c.n_heads * 256;
    const qkv_dim = qd + 512;
    const need_dsa = pos + rows > c.dsa_topk;
    const ko = @as(usize, spec.attn_idx) * kv_layer_bytes;
    const iko = @as(usize, spec.attn_idx) * ik_layer_bytes;

    // Wave 2: wqkv, indexer wk, optional sparse q_in LN/weights_proj, and MoE gate/down_proj.
    enc.lin(k, e, sc.normed, fw.wqkv, if (q8b) |q| q.wqkv_gate else null, sc.qkv_gate, false, rows, qkv_dim, D, 0, 0);
    enc.lin(k, e, sc.normed, iw.wk, if (q8b) |q| q.wk else null, sc.idx_k_raw, false, rows, 128, D, 0, 0);
    if (need_dsa) {
        k.layerNorm(e, .{ .buf = sc.normed }, .{ .buf = iw.q_in_norm_w }, .{ .buf = iw.q_in_norm_b }, .{ .buf = sc.idx_q_in }, rows, D, D, D, c.dsa_norm_eps);
        k.linear(e, .{ .buf = sc.normed }, .{ .buf = iw.weights_proj }, .{ .buf = sc.idx_w }, true, rows, c.dsa_n_heads, D, 0, 0, 0, 0);
    }
    if (is_moe) {
        const mw = &bw.ffn.moe;
        enc.lin(k, e, sc.shortcut, mw.gate, if (q8b) |q| q.gate else null, sc.router_logits, true, rows, E, D, 0, 0);
        enc.lin(k, e, sc.shortcut, mw.down_proj, if (q8b) |q| q.down_proj else null, sc.latent_in, false, rows, L, D, 0, 0);
    }
    e.barrier();

    // Wave 3: k_norm LN, (+ wq_b if sparse), (+ MoE route_topk)
    k.layerNorm(e, .{ .buf = sc.idx_k_raw }, .{ .buf = iw.k_norm_w }, .{ .buf = iw.k_norm_b }, .{ .buf = sc.idx_k }, rows, 128, 128, 128, c.dsa_norm_eps);
    if (need_dsa) {
        enc.lin(k, e, sc.idx_q_in, iw.wq_b, if (q8b) |q| q.wq_b else null, sc.idx_q, false, rows, c.dsa_n_heads * c.dsa_head_dim, D, 0, 0);
    }
    if (is_moe) enc.encodeRouteTopk(k, e, sc, &bw.ffn.moe, rows, E, topk, c.router_bias_in_logit, c.routed_scale);
    e.barrier();

    // Wave 4: kv_store (+ MoE route_plan if late_plan, else mxfp4_w1)
    e.setPipeline(k.kv_store);
    e.setBuffer(sc.qkv_gate, 0, 0);
    e.setBuffer(sc.idx_k, 0, 1);
    e.setBuffer(sl.k_cache, ko, 2);
    e.setBuffer(sl.v_cache, ko, 3);
    e.setBuffer(sl.ik_cache, iko, 4);
    e.setValue(krn.KvStoreArgs{ .rows = rows, .pos = pos, .qkv_stride = qkv_dim, .q_dim = qd }, 5);
    e.dispatchGroups(mtl.Size.of(1, rows, 1), mtl.Size.of(256, 1, 1));
    if (is_moe) {
        const mw = &bw.ffn.moe;
        if (late_plan) enc.encodeRoutePlan(k, e, sc, rows * topk, E, tile_m) else enc.encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, use_grp, use_ver, use_nax_moe, use_m64, max_tiles);
    }
    e.barrier();

    // Wave 5: DSA indexer scores + topk (if sparse), (+ MoE mxfp4_w1 if late_plan, else w2)
    if (need_dsa) {
        const dsa_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.dsa_head_dim * c.dsa_n_heads)));
        var roff: u32 = 0;
        var launched_moe = false;
        while (roff < rows) : (roff += dsa_batch_rows) {
            const br = @min(dsa_batch_rows, rows - roff);
            const max_kv = pos + roff + br;
            if (max_kv <= c.dsa_topk) continue;
            if (k.use_nax and br >= 8) {
                e.setPipeline(k.dsa_scores_nax.?);
                e.setBuffer(sc.idx_q, 0, 0);
                e.setBuffer(sc.idx_w, 0, 1);
                e.setBuffer(sl.ik_cache, iko, 2);
                e.setBuffer(sc.dsa_scores, 0, 3);
                e.setValue(krn.DsaScoreArgs{ .rows = br, .pos = pos, .row_off = roff, .stride = m.score_stride, .n_heads = c.dsa_n_heads, .scale = dsa_scale }, 4);
                e.dispatchGroups(mtl.Size.of((max_kv + 127) / 128, (br + 15) / 16, 1), mtl.Size.of(128, 1, 1));
            } else {
                e.setPipeline(k.dsa_scores);
                e.setBuffer(sc.idx_q, 0, 0);
                e.setBuffer(sc.idx_w, 0, 1);
                e.setBuffer(sl.ik_cache, iko, 2);
                e.setBuffer(sc.dsa_scores, 0, 3);
                e.setValue(krn.DsaScoreArgs{ .rows = br, .pos = pos, .row_off = roff, .stride = m.score_stride, .n_heads = c.dsa_n_heads, .scale = dsa_scale }, 4);
                e.dispatchGroups(mtl.Size.of((max_kv + 3) / 4, br, 1), mtl.Size.of(128, 1, 1));
            }
            if (is_moe and !launched_moe) {
                const mw = &bw.ffn.moe;
                if (late_plan) enc.encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, true, use_ver, use_nax_moe, use_m64, max_tiles) else enc.encodeMxfp4W2(k, e, sc, mw, L, I, topk, use_grp, use_ver, use_nax_moe, use_m64, max_tiles);
                launched_moe = true;
            }
            e.barrier();

            e.setPipeline(k.dsa_topk);
            e.setBuffer(sc.dsa_scores, 0, 0);
            e.setBuffer(sc.topk_idx, 0, 1);
            e.setValue(krn.DsaTopkArgs{ .rows = br, .pos = pos, .row_off = roff, .stride = m.score_stride, .topk = c.dsa_topk }, 2);
            e.dispatchGroups(mtl.Size.of(br, 1, 1), mtl.Size.of(256, 1, 1));
            e.barrier();
        }
        if (is_moe and !launched_moe) {
            const mw = &bw.ffn.moe;
            if (late_plan) enc.encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, true, use_ver, use_nax_moe, use_m64, max_tiles) else enc.encodeMxfp4W2(k, e, sc, mw, L, I, topk, use_grp, use_ver, use_nax_moe, use_m64, max_tiles);
            e.barrier();
        }
    } else if (is_moe) {
        const mw = &bw.ffn.moe;
        if (late_plan) enc.encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, true, use_ver, use_nax_moe, use_m64, max_tiles) else enc.encodeMxfp4W2(k, e, sc, mw, L, I, topk, use_grp, use_ver, use_nax_moe, use_m64, max_tiles);
        e.barrier();
    }

    // Wave 6: MQA attention (+ MoE next stage)
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
    const eff_keys: u32 = @min(pos + 1, c.dsa_topk);
    const splits: u32 = if (rows > 1) max_mqa_splits else (if (eff_keys <= 128) 1 else if (eff_keys <= 512) 8 else if (eff_keys <= 1024) 16 else max_mqa_splits);
    const mqa_args: krn.MqaArgs = .{ .rows = rows, .pos = pos, .n_heads = c.n_heads, .qkv_stride = qkv_dim, .topk = c.dsa_topk, .splits = splits, .scale = scale };
    if (rows <= max_verify_rows) {
        e.setPipeline(k.mqa_split);
        e.setBuffer(sc.qkv_gate, 0, 0);
        e.setBuffer(sl.k_cache, ko, 1);
        e.setBuffer(sl.v_cache, ko, 2);
        e.setBuffer(sc.topk_idx, 0, 3);
        e.setBuffer(sc.mqa_part_o, 0, 4);
        e.setBuffer(sc.mqa_part_ml, 0, 5);
        e.setValue(mqa_args, 6);
        e.dispatchGroups(mtl.Size.of((c.n_heads + 3) / 4, splits, rows), mtl.Size.of(128, 1, 1));
        if (is_moe) {
            if (late_plan) enc.encodeMxfp4W2(k, e, sc, &bw.ffn.moe, L, I, topk, true, use_ver, use_nax_moe, use_m64, max_tiles) else enc.encodeMoeCombine(k, e, sc, &bw.ffn.moe, rows, L, topk, use_grp, c.norm_eps);
        }
        e.barrier();

        e.setPipeline(k.mqa_merge);
        e.setBuffer(sc.mqa_part_o, 0, 0);
        e.setBuffer(sc.mqa_part_ml, 0, 1);
        e.setBuffer(sc.attn_out, 0, 2);
        e.setValue(mqa_args, 3);
        e.dispatchGroups(mtl.Size.of(c.n_heads, rows, 1), mtl.Size.of(256, 1, 1));
        if (is_moe and !late_plan) enc.lin(k, e, sc.latent_out, bw.ffn.moe.up_proj, if (q8b) |q| q.up_proj else null, sc.extra, false, rows, D, L, 0, 0);
        e.barrier();
    } else {
        if (k.use_nax and rows >= 16) {
            e.setPipeline(k.mqa_nax.?);
            e.setBuffer(sc.qkv_gate, 0, 0);
            e.setBuffer(sl.k_cache, ko, 1);
            e.setBuffer(sl.v_cache, ko, 2);
            e.setBuffer(sc.topk_idx, 0, 3);
            e.setBuffer(sc.attn_out, 0, 4);
            e.setValue(mqa_args, 5);
            e.dispatchGroups(mtl.Size.of(c.n_heads / 16, rows, 1), mtl.Size.of(128, 1, 1));
        } else {
            e.setPipeline(k.mqa_attn);
            e.setBuffer(sc.qkv_gate, 0, 0);
            e.setBuffer(sl.k_cache, ko, 1);
            e.setBuffer(sl.v_cache, ko, 2);
            e.setBuffer(sc.topk_idx, 0, 3);
            e.setBuffer(sc.attn_out, 0, 4);
            e.setValue(mqa_args, 5);
            e.dispatchGroups(mtl.Size.of((c.n_heads + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
        }
        if (is_moe) enc.encodeMxfp4W2(k, e, sc, &bw.ffn.moe, L, I, topk, true, use_ver, use_nax_moe, use_m64, max_tiles);
        e.barrier();
    }

    // Wave 7: attn wo (+ MoE combine if late_plan)
    enc.lin(k, e, sc.attn_out, fw.wo, if (q8b) |q| q.wo else null, sc.upd, false, rows, D, qd, 0, 0);
    if (is_moe and late_plan) enc.encodeMoeCombine(k, e, sc, &bw.ffn.moe, rows, L, topk, true, c.norm_eps);
    e.barrier();

    // Wave 8: fused write mixer update + read next sub-block (+ MoE up_proj if late_plan)
    enc.encodePostMixerWriteRead(k, e, sc, bw, next_bw, next_moe, rows, D, c.norm_eps);
    if (is_moe and late_plan) enc.lin(k, e, sc.latent_out, bw.ffn.moe.up_proj, if (q8b) |q| q.up_proj else null, sc.extra, false, rows, D, L, 0, 0);
    e.barrier();
}

pub fn encodeGdp(m: *const Metal, sl: *const SlotState, e: mtl.ComputeEncoder, bx: BlockCtx) void {
    const k = &m.k;
    const sc = &m.scratch;
    const c = &m.model.c;
    const D = c.dim;
    const E = c.num_experts;
    const topk = c.num_experts_per_tok;
    const L = c.expert_latent_dim;
    const I = c.expert_hidden_dim;
    const ssm_layer_bytes = @as(usize, c.gdp_n_heads) * 64 * 128 * 4;
    const conv_layer_bytes = @as(usize, c.gdpQkvDim()) * 3 * 2;
    const spec = bx.spec;
    const bw = bx.bw;
    const q8b = bx.q8b;
    const next_bw = bx.next_bw;
    const next_moe = bx.next_moe;
    const is_moe = bx.is_moe;
    const rows = bx.rows;
    const use_grp = bx.use_grp;
    const use_ver = bx.use_ver;
    const use_nax_moe = bx.use_nax_moe;
    const use_m64 = bx.use_m64;
    const late_plan = bx.late_plan;
    const tile_m = bx.tile_m;
    const max_tiles = bx.max_tiles;
    const gw = &bw.mixer.gdp;
    const qkv_c = c.gdpQkvDim();
    const od = c.gdpOutDim();
    const tot_qkv = qkv_c + od;
    const db_dim = c.gdp_n_heads * (1 + c.gdp_num_householder);
    const co = @as(usize, spec.attn_idx) * conv_layer_bytes;
    const so = @as(usize, spec.attn_idx) * ssm_layer_bytes;
    const use_gdp_chunk = k.use_nax and rows >= 32 and c.gdp_num_householder == 3;

    // Wave 2: wqkv_gate, w_decay_beta (+ MoE gate, down_proj)
    enc.lin(k, e, sc.normed, gw.wqkv_gate, if (q8b) |q| q.wqkv_gate else null, sc.qkv_gate, false, rows, tot_qkv, D, 0, 0);
    enc.lin(k, e, sc.normed, gw.w_decay_beta, if (q8b) |q| q.w_db else null, sc.db, true, rows, db_dim, D, 0, 0);
    if (is_moe) {
        const mw = &bw.ffn.moe;
        enc.lin(k, e, sc.shortcut, mw.gate, if (q8b) |q| q.gate else null, sc.router_logits, true, rows, E, D, 0, 0);
        enc.lin(k, e, sc.shortcut, mw.down_proj, if (q8b) |q| q.down_proj else null, sc.latent_in, false, rows, L, D, 0, 0);
    }
    e.barrier();

    if (use_gdp_chunk) {
        const nc: u32 = (rows * 3 + 63) / 64;
        const layout = scr.gdpChunkLayout(c, rows, nc);
        const n_tok_tgs: u32 = (nc * 64 + 2) / 3;

        // Wave 3: fused conv1d+silu+L2norm+scatter (+ MoE route_topk)
        e.setPipeline(k.gdp_chunk_prep.?);
        e.setBuffer(sc.qkv_gate, 0, 0);
        e.setBuffer(gw.conv1d, 0, 1);
        e.setBuffer(sl.conv, co, 2);
        e.setBuffer(sc.db, 0, 3);
        e.setBuffer(gw.a_log, 0, 4);
        e.setBuffer(gw.dt_bias, 0, 5);
        e.setBuffer(sc.gdp_chunk, 0, 6);
        e.setValue(layout.args, 7);
        e.dispatchGroups(mtl.Size.of(c.gdp_n_heads, n_tok_tgs, 1), mtl.Size.of(128, 1, 1));
        if (is_moe) enc.encodeRouteTopk(k, e, sc, &bw.ffn.moe, rows, E, topk, c.router_bias_in_logit, c.routed_scale);
        e.barrier();

        // Wave 4: WY prep + conv1d_tail (+ MoE route_plan)
        e.setPipeline(k.conv1d_tail);
        e.setBuffer(sc.qkv_gate, 0, 0);
        e.setBuffer(sl.conv, co, 1);
        e.setValue(krn.ConvArgs{ .rows = rows, .C = qkv_c, .qkv_stride = tot_qkv }, 2);
        e.dispatchGroups(mtl.Size.of((qkv_c + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
        e.setPipeline(k.gdp_chunk_wy.?);
        e.setBuffer(sc.gdp_chunk, 0, 0);
        e.setValue(layout.args, 1);
        e.dispatchGroups(mtl.Size.of(c.gdp_n_heads, nc, 1), mtl.Size.of(128, 1, 1));
        if (is_moe) enc.encodeRoutePlan(k, e, sc, rows * topk, E, tile_m);
        e.barrier();

        // Wave 5: inter-chunk recurrence (+ MoE mxfp4_w1)
        e.setPipeline(k.gdp_chunk_recur.?);
        e.setBuffer(sl.ssm, so, 0);
        e.setBuffer(sc.gdp_chunk, 0, 1);
        e.setBuffer(sc.attn_out, 0, 2);
        e.setValue(layout.args, 3);
        e.dispatchGroups(mtl.Size.of(2, c.gdp_n_heads, 1), mtl.Size.of(128, 1, 1));
        if (is_moe) enc.encodeMxfp4W1(k, e, sc, &bw.ffn.moe, L, I, topk, c.clamp_scale, true, use_ver, use_nax_moe, use_m64, max_tiles);
        e.barrier();

        // Wave 6: rmsnorm_gated (+ MoE mxfp4_w2)
        e.setPipeline(k.rmsnorm_gated);
        e.setBuffer(sc.attn_out, 0, 0);
        e.setBuffer(sc.qkv_gate, 0, 1);
        e.setBuffer(gw.o_norm, 0, 2);
        e.setValue(krn.GatedNormArgs{ .rows = rows, .n_heads = c.gdp_n_heads, .qkv_stride = tot_qkv, .gate_off = qkv_c, .eps = c.norm_eps }, 3);
        e.dispatchGroups(mtl.Size.of(c.gdp_n_heads, rows, 1), mtl.Size.of(32, 1, 1));
        if (is_moe) enc.encodeMxfp4W2(k, e, sc, &bw.ffn.moe, L, I, topk, true, use_ver, use_nax_moe, use_m64, max_tiles);
        e.barrier();

        // Wave 7: gdp wo (+ MoE combine)
        k.linear(e, .{ .buf = sc.attn_out }, .{ .buf = gw.wo }, .{ .buf = sc.upd }, false, rows, D, od, 0, 0, 0, 0);
        if (is_moe) enc.encodeMoeCombine(k, e, sc, &bw.ffn.moe, rows, L, topk, true, c.norm_eps);
        e.barrier();

        // Wave 8: fused write mixer update + read next sub-block (+ MoE up_proj)
        enc.encodePostMixerWriteRead(k, e, sc, bw, next_bw, next_moe, rows, D, c.norm_eps);
        if (is_moe) enc.lin(k, e, sc.latent_out, bw.ffn.moe.up_proj, if (q8b) |q| q.up_proj else null, sc.extra, false, rows, D, L, 0, 0);
        e.barrier();
    } else {
        const do_save = bx.save_hist and rows > 1 and rows <= max_verify_rows and sl.conv_hist != null and sl.ssm_hist != null;
        // Wave 3: conv1d_silu (+ MoE route_topk)
        if (rows <= 16) {
            if (do_save) {
                e.setPipeline(k.conv1d_silu_save);
                e.setBuffer(sc.qkv_gate, 0, 0);
                e.setBuffer(gw.conv1d, 0, 1);
                e.setBuffer(sl.conv, co, 2);
                e.setBuffer(sl.conv_hist.?, co, 3);
                e.setBuffer(sc.qkv_conv, 0, 4);
                e.setValue(krn.ConvSaveArgs{ .rows = rows, .C = qkv_c, .qkv_stride = tot_qkv, .hist_stride = m.conv_slot_bytes / 2 }, 5);
            } else {
                e.setPipeline(k.conv1d_silu);
                e.setBuffer(sc.qkv_gate, 0, 0);
                e.setBuffer(gw.conv1d, 0, 1);
                e.setBuffer(sl.conv, co, 2);
                e.setBuffer(sc.qkv_conv, 0, 3);
                e.setValue(krn.ConvArgs{ .rows = rows, .C = qkv_c, .qkv_stride = tot_qkv }, 4);
            }
            e.dispatchGroups(mtl.Size.of((qkv_c + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
        } else {
            e.setPipeline(k.conv1d_silu_pf);
            e.setBuffer(sc.qkv_gate, 0, 0);
            e.setBuffer(gw.conv1d, 0, 1);
            e.setBuffer(sl.conv, co, 2);
            e.setBuffer(sc.qkv_conv, 0, 3);
            e.setValue(krn.ConvArgs{ .rows = rows, .C = qkv_c, .qkv_stride = tot_qkv }, 4);
            e.dispatchGroups(mtl.Size.of((qkv_c + 255) / 256, rows, 1), mtl.Size.of(256, 1, 1));
        }
        if (is_moe) enc.encodeRouteTopk(k, e, sc, &bw.ffn.moe, rows, E, topk, c.router_bias_in_logit, c.routed_scale);
        e.barrier();

        // Wave 4+5: fused gdp_recur_gated for non-MoE decode/verify (removes rmsnorm_gated barrier).
        if (!is_moe and rows <= 16) {
            e.setPipeline(if (do_save) k.gdp_recur_gated_save else k.gdp_recur_gated);
            e.setBuffer(sc.qkv_conv, 0, 0);
            e.setBuffer(sc.db, 0, 1);
            e.setBuffer(gw.a_log, 0, 2);
            e.setBuffer(gw.dt_bias, 0, 3);
            e.setBuffer(sl.ssm, so, 4);
            e.setBuffer(if (do_save) sl.ssm_hist.? else sl.ssm, if (do_save) so else 0, 5);
            e.setBuffer(sc.qkv_gate, 0, 6);
            e.setBuffer(gw.o_norm, 0, 7);
            e.setBuffer(sc.attn_out, 0, 8);
            e.setValue(krn.GdpGatedArgs{
                .rows = rows,
                .n_heads = c.gdp_n_heads,
                .num_hh = c.gdp_num_householder,
                .q_dim = c.gdpQDim(),
                .k_dim = c.gdpKDim(),
                .qkv_c = qkv_c,
                .qkv_stride = tot_qkv,
                .gate_off = qkv_c,
                .db_stride = db_dim,
                .decay_lower_bound = c.gdp_decay_lower_bound,
                .eps = c.norm_eps,
                .hist_stride_f4 = if (do_save) m.ssm_slot_bytes / 16 else 0,
            }, 9);
            e.dispatchGroups(mtl.Size.of(1, c.gdp_n_heads, 1), mtl.Size.of(256, 1, 1));
            e.barrier();
        } else {
            // Wave 4: gdp_recur (+ conv1d_tail if pf) (+ MoE route_plan if late_plan, else mxfp4_w1)
            if (rows > 16) {
                e.setPipeline(k.conv1d_tail);
                e.setBuffer(sc.qkv_gate, 0, 0);
                e.setBuffer(sl.conv, co, 1);
                e.setValue(krn.ConvArgs{ .rows = rows, .C = qkv_c, .qkv_stride = tot_qkv }, 2);
                e.dispatchGroups(mtl.Size.of((qkv_c + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
            }
            if (do_save) {
                e.setPipeline(k.gdp_recur_r4_save);
                e.setBuffer(sc.qkv_conv, 0, 0);
                e.setBuffer(sc.db, 0, 1);
                e.setBuffer(gw.a_log, 0, 2);
                e.setBuffer(gw.dt_bias, 0, 3);
                e.setBuffer(sl.ssm, so, 4);
                e.setBuffer(sl.ssm_hist.?, so, 5);
                e.setBuffer(sc.attn_out, 0, 6);
                e.setValue(krn.GdpSaveArgs{
                    .rows = rows,
                    .n_heads = c.gdp_n_heads,
                    .num_hh = c.gdp_num_householder,
                    .q_dim = c.gdpQDim(),
                    .k_dim = c.gdpKDim(),
                    .qkv_c = qkv_c,
                    .db_stride = db_dim,
                    .decay_lower_bound = c.gdp_decay_lower_bound,
                    .hist_stride_f4 = m.ssm_slot_bytes / 16,
                }, 7);
                e.dispatchGroups(mtl.Size.of(4, c.gdp_n_heads, 1), mtl.Size.of(128, 1, 1));
            } else {
                const gdp_args = krn.GdpArgs{
                    .rows = rows,
                    .n_heads = c.gdp_n_heads,
                    .num_hh = c.gdp_num_householder,
                    .q_dim = c.gdpQDim(),
                    .k_dim = c.gdpKDim(),
                    .qkv_c = qkv_c,
                    .db_stride = db_dim,
                    .decay_lower_bound = c.gdp_decay_lower_bound,
                };
                e.setPipeline(if (rows >= 32) k.gdp_recur_r1 else k.gdp_recur_r4);
                e.setBuffer(sc.qkv_conv, 0, 0);
                e.setBuffer(sc.db, 0, 1);
                e.setBuffer(gw.a_log, 0, 2);
                e.setBuffer(gw.dt_bias, 0, 3);
                e.setBuffer(sl.ssm, so, 4);
                e.setBuffer(sc.attn_out, 0, 5);
                e.setValue(gdp_args, 6);
                e.dispatchGroups(mtl.Size.of(if (rows >= 32) @as(usize, 16) else @as(usize, 4), c.gdp_n_heads, 1), mtl.Size.of(128, 1, 1));
            }
            if (is_moe) {
                const mw = &bw.ffn.moe;
                if (late_plan) enc.encodeRoutePlan(k, e, sc, rows * topk, E, tile_m) else enc.encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, use_grp, use_ver, use_nax_moe, use_m64, max_tiles);
            }
            e.barrier();

            // Wave 5: rmsnorm_gated (+ MoE mxfp4_w1 if late_plan, else w2)
            e.setPipeline(k.rmsnorm_gated);
            e.setBuffer(sc.attn_out, 0, 0);
            e.setBuffer(sc.qkv_gate, 0, 1);
            e.setBuffer(gw.o_norm, 0, 2);
            e.setValue(krn.GatedNormArgs{ .rows = rows, .n_heads = c.gdp_n_heads, .qkv_stride = tot_qkv, .gate_off = qkv_c, .eps = c.norm_eps }, 3);
            e.dispatchGroups(mtl.Size.of(c.gdp_n_heads, rows, 1), mtl.Size.of(32, 1, 1));
            if (is_moe) {
                const mw = &bw.ffn.moe;
                if (late_plan) enc.encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, true, use_ver, use_nax_moe, use_m64, max_tiles) else enc.encodeMxfp4W2(k, e, sc, mw, L, I, topk, use_grp, use_ver, use_nax_moe, use_m64, max_tiles);
            }
            e.barrier();
        }

        // Wave 6: gdp wo (+ MoE w2 if late_plan, else combine)
        enc.lin(k, e, sc.attn_out, gw.wo, if (q8b) |q| q.wo else null, sc.upd, false, rows, D, od, 0, 0);
        if (is_moe) {
            const mw = &bw.ffn.moe;
            if (late_plan) enc.encodeMxfp4W2(k, e, sc, mw, L, I, topk, true, use_ver, use_nax_moe, use_m64, max_tiles) else enc.encodeMoeCombine(k, e, sc, mw, rows, L, topk, use_grp, c.norm_eps);
        }
        e.barrier();

        // Wave 7: fused write mixer update + read next sub-block (+ MoE combine if late_plan, else up_proj)
        enc.encodePostMixerWriteRead(k, e, sc, bw, next_bw, next_moe, rows, D, c.norm_eps);
        if (is_moe) {
            const mw = &bw.ffn.moe;
            if (late_plan) enc.encodeMoeCombine(k, e, sc, mw, rows, L, topk, true, c.norm_eps) else enc.lin(k, e, sc.latent_out, mw.up_proj, if (q8b) |q| q.up_proj else null, sc.extra, false, rows, D, L, 0, 0);
        }
        e.barrier();
    }
}
