//! Single-layer Metal forward pass for Amazon-FMR/Ergo (single-Mac and 2-Mac TB5 RDMA hybrid TP=2/EP=2).
const std = @import("std");
const mtl = @import("metal");
const pr = @import("../../core/pair.zig");
const cfg = @import("config.zig");
const exl3_coop = @import("exl3_coop.zig");
const exl3_dense = @import("exl3_dense.zig");
const exl3_pair = @import("exl3_pair.zig");
const gpu = @import("gpu.zig");
const kn = @import("kernels.zig");
const ref = @import("ref.zig");
const wt = @import("weights.zig");

pub fn encode(
    queue: mtl.Queue,
    cb_ptr: *mtl.CommandBuffer,
    enc_ptr: *mtl.ComputeEncoder,
    K: *const kn.Kernels,
    c: *const cfg.Config,
    l: *const wt.LayerWeights,
    next_norm_buf: mtl.Buffer,
    next_norm_off: usize,
    has_next_norm: bool,
    next_wqkv: ?exl3_dense.Exl3Dense,
    wqkv_pre_rot: bool,
    kv: *const gpu.KvCache,
    s: *const gpu.Scratch,
    pair: ?*pr.Pair,
    world: u32,
    rank: u32,
    row_off: u32,
    rows: u32,
    is_prefill: bool,
) !bool {
    var enc = enc_ptr.*;
    defer enc_ptr.* = enc;
    var wo_sums_off: ?usize = null;
    const attn_bytes = encodeAttnEx(enc, K, c, l, kv, s, pair, world, rank, row_off, rows, is_prefill, wqkv_pre_rot, if (pair == null) &wo_sums_off else null);
    var sh_pre_rot = false;
    if (pair) |p| {
        enc.end();
        const ex = p.asyncExchange(queue, cb_ptr, attn_bytes);
        enc = cb_ptr.compute(if (l.is_moe) .concurrent else .serial);
        encodeAttnRes(enc, K, c, l, ex, s, row_off, rows, is_prefill);
    } else if (wo_sums_off) |so| {
        const sv = l.wo.exl3.matrix.svh;
        const bf: u32 = 1 | (@as(u32, @intFromBool(l.wo.exl3.matrix.svh_format == .packed_signs)) << 1);
        const can_sh_rot = l.is_moe and rows <= 16 and l.routed == .exl3 and l.ffn_up == .exl3 and l.ffn_down == .exl3 and
            c.sharedCols(world, rank).len() <= c.hidden_size and
            c.sharedCols(world, rank).len() <= 4096 and
            K.exl3_dense_fast.select(l.ffn_up.exl3.fast_kind, rows) != null and
            K.exl3_dense_fast.select(l.ffn_down.exl3.fast_kind, rows) != null;
        const nx_su_buf = if (can_sh_rot) l.ffn_up.exl3.matrix.suh.buffer else sv.buffer;
        const nx_su_off: usize = if (can_sh_rot) l.ffn_up.exl3.matrix.suh.offset else sv.offset;
        const nx_rot: u32 = if (can_sh_rot) (1 | (@as(u32, @intFromBool(l.ffn_up.exl3.matrix.suh_format == .packed_signs)) << 1) | 4) else 0;
        K.exl3_coop.encodeResidualExl3Single(enc, s.dense_exl3_scratch, so, s.shared_f32, 0, l.norms_buf, l.post_attn_norm_off, l.norms_buf, l.post_attn_norm_off, l.norms_buf, l.post_attn_scale_off, l.norms_buf, l.ffn_norm_off, s.res_f32, @as(usize, row_off) * c.hidden_size * 4, s.normed_bf16, @as(usize, row_off) * c.hidden_size * 2, sv.buffer, sv.offset, sv.buffer, sv.offset, nx_su_buf, nx_su_off, s.dense_exl3_scratch, .{
            .rows = rows,
            .hidden = c.hidden_size,
            .has_shared = 0,
            .has_next_norm = 1,
            .branch_rot_flags = bf,
            .shared_rot_flags = 0,
            .next_rot_flags = nx_rot,
            .eps = c.rms_norm_eps,
        });
        sh_pre_rot = can_sh_rot;
    } else {
        encodeAttnRes(enc, K, c, l, null, s, row_off, rows, is_prefill);
    }
    enc.barrier();

    var sh_sums_off: ?usize = null;
    var fused_moe: ?exl3_pair.Result = null;
    const ffn_bytes = try encodeFfnEx(enc, K, c, l, s, pair, world, rank, row_off, rows, is_prefill, sh_pre_rot, if (pair == null) &sh_sums_off else null, if (pair == null) &fused_moe else null);
    var pre_rot_next = false;
    if (pair) |p| {
        enc.end();
        const ex = p.asyncExchange(queue, cb_ptr, ffn_bytes);
        enc = cb_ptr.compute(.serial);
        encodeFfnRes(enc, K, c, l, ex, next_norm_buf, next_norm_off, has_next_norm, s, row_off, rows, is_prefill);
    } else if (fused_moe) |fm| {
        const xm = &l.routed.exl3;
        const dn_exp = xm.downExperts(c);
        const sh_rot: u32 = if (fm.sh_dn_sums_off != null) (1 | (@as(u32, @intFromBool(l.ffn_down.exl3.matrix.svh_format == .packed_signs)) << 1)) else 0;
        const nxt_rot: u32 = if (has_next_norm and next_wqkv != null) (1 | (@as(u32, @intFromBool(next_wqkv.?.matrix.suh_format == .packed_signs)) << 1)) else 0;
        const sh_sv_buf = if (fm.sh_dn_sums_off != null) l.ffn_down.exl3.matrix.svh.buffer else s.shared_f32;
        const sh_sv_off: usize = if (fm.sh_dn_sums_off != null) l.ffn_down.exl3.matrix.svh.offset else 0;
        const nx_su_buf = if (nxt_rot != 0) next_wqkv.?.matrix.suh.buffer else s.shared_f32;
        const nx_su_off: usize = if (nxt_rot != 0) next_wqkv.?.matrix.suh.offset else 0;
        const comb_args: exl3_coop.CombResArgs = .{
            .rows = rows,
            .hidden = c.hidden_size,
            .top_k = c.num_experts_per_tok,
            .use_inv_perm = @intFromBool(fm.sorted),
            .has_next_norm = @intFromBool(has_next_norm),
            .shared_rot_flags = sh_rot,
            .next_rot_flags = nxt_rot,
            .eps = c.rms_norm_eps,
        };
        if (rows <= 16 and !fm.sorted and c.num_experts_per_tok <= 8 and (c.hidden_size >> 7) <= 64) {
            K.exl3_coop.encodeCombineP1(
                enc,
                s.exl3_scratch,
                fm.dn_sums_off,
                dn_exp.descriptors.buffer,
                dn_exp.descriptors.offset,
                s.router_ids,
                if (fm.sh_dn_sums_off != null) s.dense_exl3_scratch else s.shared_f32,
                fm.sh_dn_sums_off orelse 0,
                sh_sv_buf,
                sh_sv_off,
                s.shared_f32,
                s.qkv_bf16,
                comb_args,
            );
            enc.barrier();
            K.exl3_coop.encodeCombineP2(
                enc,
                s.exl3_scratch,
                fm.dn_sums_off,
                s.router_ids,
                s.router_w,
                l.norms_buf,
                l.expert_norm_off,
                s.shared_f32,
                l.norms_buf,
                l.shared_norm_off,
                s.qkv_bf16,
                s.delta_f32,
                comb_args,
            );
            enc.barrier();
            K.exl3_coop.encodeResidualExl3Single(
                enc,
                s.delta_f32,
                0,
                s.shared_f32,
                0,
                l.norms_buf,
                l.shared_norm_off,
                l.norms_buf,
                l.post_ffn_norm_off,
                l.norms_buf,
                l.post_ffn_scale_off,
                next_norm_buf,
                next_norm_off,
                s.res_f32,
                @as(usize, row_off) * c.hidden_size * 4,
                s.normed_bf16,
                @as(usize, row_off) * c.hidden_size * 2,
                sh_sv_buf,
                sh_sv_off,
                sh_sv_buf,
                sh_sv_off,
                nx_su_buf,
                nx_su_off,
                s.dense_exl3_scratch,
                .{
                    .rows = rows,
                    .hidden = c.hidden_size,
                    .has_shared = 0,
                    .has_next_norm = @intFromBool(has_next_norm),
                    .branch_rot_flags = 0,
                    .shared_rot_flags = 0,
                    .next_rot_flags = nxt_rot,
                    .eps = c.rms_norm_eps,
                },
            );
        } else {
            K.exl3_coop.encodeCombineResSingle(
                enc,
                s.exl3_scratch,
                fm.dn_sums_off,
                dn_exp.descriptors.buffer,
                dn_exp.descriptors.offset,
                s.router_ids,
                s.router_w,
                l.norms_buf,
                l.expert_norm_off,
                s.moe_group,
                if (fm.sh_dn_sums_off != null) s.dense_exl3_scratch else s.shared_f32,
                fm.sh_dn_sums_off orelse 0,
                l.norms_buf,
                l.shared_norm_off,
                l.norms_buf,
                l.post_ffn_norm_off,
                l.norms_buf,
                l.post_ffn_scale_off,
                next_norm_buf,
                next_norm_off,
                s.res_f32,
                @as(usize, row_off) * c.hidden_size * 4,
                s.normed_bf16,
                @as(usize, row_off) * c.hidden_size * 2,
                sh_sv_buf,
                sh_sv_off,
                nx_su_buf,
                nx_su_off,
                s.dense_exl3_scratch,
                comb_args,
            );
        }
        pre_rot_next = (nxt_rot != 0);
    } else if (sh_sums_off != null or (has_next_norm and next_wqkv != null)) {
        const sh_off = if (l.is_moe) l.shared_norm_off else l.post_ffn_norm_off;
        const sh_rot: u32 = if (sh_sums_off != null) (1 | (@as(u32, @intFromBool(l.ffn_down.exl3.matrix.svh_format == .packed_signs)) << 1)) else 0;
        const nxt_rot: u32 = if (has_next_norm and next_wqkv != null) (1 | (@as(u32, @intFromBool(next_wqkv.?.matrix.suh_format == .packed_signs)) << 1)) else 0;
        const sh_sv_buf = if (sh_sums_off != null) l.ffn_down.exl3.matrix.svh.buffer else s.shared_f32;
        const sh_sv_off: usize = if (sh_sums_off != null) l.ffn_down.exl3.matrix.svh.offset else 0;
        const nx_su_buf = if (nxt_rot != 0) next_wqkv.?.matrix.suh.buffer else s.shared_f32;
        const nx_su_off: usize = if (nxt_rot != 0) next_wqkv.?.matrix.suh.offset else 0;
        K.exl3_coop.encodeResidualExl3Single(enc, s.delta_f32, 0, if (sh_sums_off != null) s.dense_exl3_scratch else s.shared_f32, sh_sums_off orelse 0, l.norms_buf, sh_off, l.norms_buf, l.post_ffn_norm_off, l.norms_buf, l.post_ffn_scale_off, next_norm_buf, next_norm_off, s.res_f32, @as(usize, row_off) * c.hidden_size * 4, s.normed_bf16, @as(usize, row_off) * c.hidden_size * 2, sh_sv_buf, sh_sv_off, sh_sv_buf, sh_sv_off, nx_su_buf, nx_su_off, s.dense_exl3_scratch, .{
            .rows = rows,
            .hidden = c.hidden_size,
            .has_shared = @intFromBool(l.is_moe),
            .has_next_norm = @intFromBool(has_next_norm),
            .branch_rot_flags = 0,
            .shared_rot_flags = sh_rot,
            .next_rot_flags = nxt_rot,
            .eps = c.rms_norm_eps,
        });
        pre_rot_next = (nxt_rot != 0);
    } else {
        encodeFfnRes(enc, K, c, l, null, next_norm_buf, next_norm_off, has_next_norm, s, row_off, rows, is_prefill);
    }
    enc.barrier();
    return pre_rot_next;
}

/// Encode attention (wqkv -> QK-norm/RoPE -> Flash GQA -> wo -> RDMA pack) for `[row_off .. row_off+rows)`.
pub fn encodeAttn(enc: mtl.ComputeEncoder, K: *const kn.Kernels, c: *const cfg.Config, l: *const wt.LayerWeights, kv: *const gpu.KvCache, s: *const gpu.Scratch, pair: ?*pr.Pair, world: u32, rank: u32, row_off: u32, rows: u32, is_prefill: bool) usize {
    return encodeAttnEx(enc, K, c, l, kv, s, pair, world, rank, row_off, rows, is_prefill, false, null);
}

fn encodeAttnEx(
    enc: mtl.ComputeEncoder,
    K: *const kn.Kernels,
    c: *const cfg.Config,
    l: *const wt.LayerWeights,
    kv: *const gpu.KvCache,
    s: *const gpu.Scratch,
    pair: ?*pr.Pair,
    world: u32,
    rank: u32,
    row_off: u32,
    rows: u32,
    is_prefill: bool,
    wqkv_pre_rot: bool,
    wo_sums_out: ?*?usize,
) usize {
    const H: u32 = c.hidden_size;
    const hd: u32 = c.head_dim;
    const qh: u32 = c.qHeads(world, rank).len();
    const kvh: u32 = c.kvHeads(world, rank).len();
    const qkv_stride: u32 = (qh + 2 * kvh) * hd;
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const qk_scale: f32 = if (l.is_local) 0.0 else ref.qkScale(c.global_attention_scale);
    const norm_off: usize = @as(usize, row_off) * H * 2;
    const u32_off: usize = @as(usize, row_off) * 4;
    const cs_off: usize = @as(usize, row_off) * (hd / 2) * 8;
    const ti_off: usize = @as(usize, row_off) * 16;

    var wqkv_sums_off: ?usize = null;
    if (l.wqkv == .exl3 and l.wqkv.exl3.matrix.bias == null) {
        wqkv_sums_off = exl3_dense.encodeFast(&K.exl3_pipes, &K.exl3_dense_fast, &K.exl3_coop, enc, l.wqkv.exl3, s.normed_bf16, norm_off, s.qkv_bf16, 0, s.dense_exl3_scratch, s.dense_w_fp16, rows, H, qkv_stride, false, wqkv_pre_rot, true);
    }
    if (wqkv_sums_off == null) {
        K.denseLinearMode(enc, s.normed_bf16, norm_off, l.wqkv, s.qkv_bf16, 0, s.dense_exl3_scratch, s.dense_w_fp16, rows, H, qkv_stride, false, is_prefill);
    }
    enc.barrier();

    const k_buf = if (l.is_local) kv.local_k else kv.global_k;
    const v_buf = if (l.is_local) kv.local_v else kv.global_v;
    const kv_off = if (l.is_local) @as(usize, l.local_idx) * kv.local_layer_stride else @as(usize, l.global_idx) * kv.global_layer_stride;
    const kv_slot_stride: u32 = if (l.is_local) kv.ring_size else kv.context;
    const ring_sz: u32 = if (l.is_local) kv.ring_size else 0;
    const use_global_i8 = !l.is_local and kv.global_i8;

    if (wqkv_sums_off) |so| {
        const sv = l.wqkv.exl3.matrix.svh;
        const sv_signs: u32 = @intFromBool(l.wqkv.exl3.matrix.svh_format == .packed_signs);
        if (use_global_i8) {
            K.kv_i8_pipes.encodeQkNormExl3(enc, s.dense_exl3_scratch, so, sv.buffer, sv.offset, l.norms_buf, l.q_norm_off, l.k_norm_off, s.positions, s.slots, u32_off, s.q_bf16, kv, l.global_idx, .{
                .rows = rows,
                .num_heads = qh,
                .num_kv_heads = kvh,
                .head_dim = hd,
                .qkv_stride = qkv_stride,
                .use_rope = 0,
                .ring_size = 0,
                .kv_slot_stride = kv_slot_stride,
                .eps = c.rms_norm_eps,
                .qk_scale = qk_scale,
                .sv_signs = sv_signs,
            });
        } else {
            exl3_coop.Pipelines.encodeQkNormRopeExl3(K.qk_norm_rope_exl3, enc, s.dense_exl3_scratch, so, sv.buffer, sv.offset, l.norms_buf, l.q_norm_off, l.k_norm_off, s.cos_sin, cs_off, s.positions, s.slots, u32_off, s.q_bf16, k_buf, v_buf, kv_off, .{
                .rows = rows,
                .num_heads = qh,
                .num_kv_heads = kvh,
                .head_dim = hd,
                .qkv_stride = qkv_stride,
                .use_rope = @intFromBool(l.is_local),
                .ring_size = ring_sz,
                .kv_slot_stride = kv_slot_stride,
                .eps = c.rms_norm_eps,
                .qk_scale = qk_scale,
                .sv_signs = sv_signs,
            });
        }
    } else if (use_global_i8) {
        K.kv_i8_pipes.encodeQkNorm(enc, s.qkv_bf16, l.norms_buf, l.q_norm_off, l.k_norm_off, s.positions, s.slots, u32_off, s.q_bf16, kv, l.global_idx, .{
            .rows = rows,
            .num_heads = qh,
            .num_kv_heads = kvh,
            .head_dim = hd,
            .qkv_stride = qkv_stride,
            .use_rope = 0,
            .ring_size = 0,
            .kv_slot_stride = kv_slot_stride,
            .eps = c.rms_norm_eps,
            .qk_scale = qk_scale,
        });
    } else {
        enc.setPipeline(K.qk_norm_rope);
        enc.setBuffer(s.qkv_bf16, 0, 0);
        enc.setBuffer(l.norms_buf, l.q_norm_off, 1);
        enc.setBuffer(l.norms_buf, l.k_norm_off, 2);
        enc.setBuffer(s.cos_sin, cs_off, 3);
        enc.setBuffer(s.positions, u32_off, 4);
        enc.setBuffer(s.slots, u32_off, 5);
        enc.setBuffer(s.q_bf16, 0, 6);
        enc.setBuffer(k_buf, kv_off, 7);
        enc.setBuffer(v_buf, kv_off, 8);
        enc.setValue(kn.QkArgs{
            .rows = rows,
            .num_heads = qh,
            .num_kv_heads = kvh,
            .head_dim = hd,
            .qkv_stride = qkv_stride,
            .use_rope = @intFromBool(l.is_local),
            .ring_size = ring_sz,
            .kv_slot_stride = kv_slot_stride,
            .eps = c.rms_norm_eps,
            .qk_scale = qk_scale,
        }, 9);
        enc.dispatchGroups(.{ .width = qh + kvh, .height = rows }, .{ .width = 32 });
    }
    enc.barrier();

    const attn_args: kn.AttnArgs = .{
        .rows = rows,
        .num_heads = qh,
        .num_kv_heads = kvh,
        .ring_size = ring_sz,
        .sliding_window = if (l.is_local) c.local_attention_window else 0,
        .kv_slot_stride = kv_slot_stride,
        .scale = attn_scale,
    };
    const use_prefill_attn = is_prefill and K.flash_attn_prefill_m4 != null;
    const use_split_attn = !use_prefill_attn and !l.is_local and rows <= gpu.max_rows and (qh / kvh) <= 8 and K.flash_attn_split != null and K.flash_attn_reduce != null;
    const can_wo_rot = !use_prefill_attn and l.wo == .exl3 and l.wo.exl3.fast_kind != .none and
        l.wo.exl3.matrix.bias == null and K.exl3_dense_fast.select(l.wo.exl3.fast_kind, rows) != null;
    var wo_pre_rot = false;
    if (use_global_i8) {
        const wr = if (can_wo_rot and K.flash_attn_reduce_wo_rot != null) blk: {
            const su = l.wo.exl3.matrix.suh;
            break :blk @import("kv_i8.zig").Pipelines.WoRot{
                .pipe = K.flash_attn_reduce_wo_rot.?,
                .su_buf = su.buffer,
                .su_off = su.offset,
                .su_signs = @intFromBool(l.wo.exl3.matrix.suh_format == .packed_signs),
                .dst = s.dense_exl3_scratch,
            };
        } else null;
        wo_pre_rot = K.kv_i8_pipes.encodeAttn(enc, K.flash_attn_reduce, wr, s.q_bf16, kv, l.global_idx, s.seq_lens, s.slots, u32_off, s.attn_split_f32, s.attn_out_bf16, s.dense_w_fp16, s.tree_info, ti_off, .{
            .rows = rows,
            .num_heads = qh,
            .num_kv_heads = kvh,
            .ring_size = 0,
            .sliding_window = 0,
            .kv_slot_stride = kv_slot_stride,
            .scale = attn_scale,
        }, is_prefill);
    } else if (use_split_attn) {
        enc.setPipeline(K.flash_attn_split.?);
        enc.setBuffer(s.q_bf16, 0, 0);
        enc.setBuffer(k_buf, kv_off, 1);
        enc.setBuffer(v_buf, kv_off, 2);
        enc.setBuffer(s.seq_lens, u32_off, 3);
        enc.setBuffer(s.slots, u32_off, 4);
        enc.setBuffer(s.attn_split_f32, 0, 5);
        enc.setValue(attn_args, 6);
        enc.setBuffer(s.tree_info, ti_off, 7);
        enc.dispatchGroups(.{ .width = kvh, .height = (rows + 3) / 4, .depth = gpu.attn_splits }, .{ .width = 256 });
        enc.barrier();
        if (can_wo_rot and K.flash_attn_reduce_wo_rot != null) {
            const su = l.wo.exl3.matrix.suh;
            enc.setPipeline(K.flash_attn_reduce_wo_rot.?);
            enc.setBuffer(s.attn_split_f32, 0, 0);
            enc.setBuffer(s.dense_exl3_scratch, 0, 1);
            enc.setValue(attn_args, 2);
            enc.setBuffer(su.buffer, su.offset, 3);
            enc.setValue(@as(u32, @intFromBool(l.wo.exl3.matrix.suh_format == .packed_signs)), 4);
            enc.dispatchGroups(.{ .width = qh, .height = rows }, .{ .width = 32 });
            wo_pre_rot = true;
        } else {
            enc.setPipeline(K.flash_attn_reduce.?);
            enc.setBuffer(s.attn_split_f32, 0, 0);
            enc.setBuffer(s.attn_out_bf16, 0, 1);
            enc.setValue(attn_args, 2);
            enc.dispatchGroups(.{ .width = qh, .height = rows }, .{ .width = 32 });
        }
    } else if (can_wo_rot and K.flash_attn_wo_rot != null) {
        const su = l.wo.exl3.matrix.suh;
        enc.setPipeline(K.flash_attn_wo_rot.?);
        enc.setBuffer(s.q_bf16, 0, 0);
        enc.setBuffer(k_buf, kv_off, 1);
        enc.setBuffer(v_buf, kv_off, 2);
        enc.setBuffer(s.seq_lens, u32_off, 3);
        enc.setBuffer(s.slots, u32_off, 4);
        enc.setBuffer(s.dense_exl3_scratch, 0, 5);
        enc.setValue(attn_args, 6);
        enc.setBuffer(s.tree_info, ti_off, 7);
        enc.setBuffer(su.buffer, su.offset, 8);
        enc.setValue(@as(u32, @intFromBool(l.wo.exl3.matrix.suh_format == .packed_signs)), 9);
        enc.dispatchGroups(.{ .width = qh, .height = rows }, .{ .width = 128 });
        wo_pre_rot = true;
    } else {
        enc.setPipeline(if (use_prefill_attn) K.flash_attn_prefill_m4.? else K.flash_attn);
        enc.setBuffer(s.q_bf16, 0, 0);
        enc.setBuffer(k_buf, kv_off, 1);
        enc.setBuffer(v_buf, kv_off, 2);
        enc.setBuffer(s.seq_lens, u32_off, 3);
        enc.setBuffer(s.slots, u32_off, 4);
        enc.setBuffer(s.attn_out_bf16, 0, 5);
        enc.setValue(attn_args, 6);
        if (!use_prefill_attn) enc.setBuffer(s.tree_info, ti_off, 7);
        enc.dispatchGroups(if (use_prefill_attn) .{ .width = (rows + 63) / 64, .height = qh } else .{ .width = qh, .height = rows }, .{ .width = if (use_prefill_attn) @as(usize, 256) else 128 });
    }
    enc.barrier();

    const row_bytes = if (is_prefill) kn.packedRowBytesI8(H) else kn.packedRowBytes(H);
    if (pair == null and wo_sums_out != null and l.wo == .exl3 and l.wo.exl3.matrix.bias == null) {
        if (exl3_dense.encodeFast(&K.exl3_pipes, &K.exl3_dense_fast, &K.exl3_coop, enc, l.wo.exl3, s.attn_out_bf16, 0, s.delta_f32, 0, s.dense_exl3_scratch, s.dense_w_fp16, rows, qh * hd, H, true, wo_pre_rot, true)) |so| {
            wo_sums_out.?.* = so;
            enc.barrier();
            return @as(usize, rows) * row_bytes;
        }
    }
    if (wo_pre_rot and exl3_dense.encodeFast(&K.exl3_pipes, &K.exl3_dense_fast, &K.exl3_coop, enc, l.wo.exl3, s.attn_out_bf16, 0, s.delta_f32, 0, s.dense_exl3_scratch, s.dense_w_fp16, rows, qh * hd, H, true, true, false) != null) {} else {
        K.denseLinearMode(enc, s.attn_out_bf16, 0, l.wo, s.delta_f32, 0, s.dense_exl3_scratch, s.dense_w_fp16, rows, qh * hd, H, true, is_prefill);
    }
    enc.barrier();
    if (pair) |p| {
        const dst = p.part();
        K.packMode(enc, s.delta_f32, 0, dst.buf, dst.off, rows, H, is_prefill);
    }
    return @as(usize, rows) * row_bytes;
}

/// Encode attention spherical residual boundary + pre-FFN RMSNorm for slice `[row_off .. row_off+rows)`.
pub fn encodeAttnRes(enc: mtl.ComputeEncoder, K: *const kn.Kernels, c: *const cfg.Config, l: *const wt.LayerWeights, ex: ?pr.Pair.Exchange, s: *const gpu.Scratch, row_off: u32, rows: u32, is_prefill: bool) void {
    const H: u32 = c.hidden_size;
    const res_off: usize = @as(usize, row_off) * H * 4;
    const norm_off: usize = @as(usize, row_off) * H * 2;
    if (ex) |e| {
        K.residualPair(enc, e, l.norms_buf, l.post_attn_norm_off, l.norms_buf, l.post_attn_norm_off, l.norms_buf, l.post_attn_scale_off, l.norms_buf, l.ffn_norm_off, s.res_f32, res_off, s.normed_bf16, norm_off, rows, H, false, true, c.rms_norm_eps, is_prefill);
    } else {
        encodeResidualSingle(enc, K, s.delta_f32, s.shared_f32, l.norms_buf, l.post_attn_norm_off, l.norms_buf, l.post_attn_norm_off, l.norms_buf, l.post_attn_scale_off, l.norms_buf, l.ffn_norm_off, s.res_f32, res_off, s.normed_bf16, norm_off, rows, H, false, true, c.rms_norm_eps);
    }
}

/// Encode FFN (L0 dense ReLU^2 or L1..L63 MoE + shared -> RDMA pack) for `[row_off .. row_off+rows)`.
pub fn encodeFfn(enc: mtl.ComputeEncoder, K: *const kn.Kernels, c: *const cfg.Config, l: *const wt.LayerWeights, s: *const gpu.Scratch, pair: ?*pr.Pair, world: u32, rank: u32, row_off: u32, rows: u32, is_prefill: bool) !usize {
    return encodeFfnEx(enc, K, c, l, s, pair, world, rank, row_off, rows, is_prefill, false, null, null);
}

fn encodeFfnEx(
    enc: mtl.ComputeEncoder,
    K: *const kn.Kernels,
    c: *const cfg.Config,
    l: *const wt.LayerWeights,
    s: *const gpu.Scratch,
    pair: ?*pr.Pair,
    world: u32,
    rank: u32,
    row_off: u32,
    rows: u32,
    is_prefill: bool,
    sh_pre_rot: bool,
    sh_sums_out: ?*?usize,
    fused_moe_out: ?*?exl3_pair.Result,
) !usize {
    const H: u32 = c.hidden_size;
    const norm_off: usize = @as(usize, row_off) * H * 2;
    const row_bytes = if (is_prefill) kn.packedRowBytesI8(H) else kn.packedRowBytes(H);
    if (!l.is_moe) {
        const dense_w = c.denseCols(world, rank).len();
        K.denseLinearMode(enc, s.normed_bf16, norm_off, l.ffn_up, s.dense_act_bf16, 0, s.dense_exl3_scratch, s.dense_w_fp16, rows, H, dense_w, false, is_prefill);
        enc.barrier();
        const cnt: u32 = rows * dense_w;
        enc.setPipeline(K.relu2);
        enc.setBuffer(s.dense_act_bf16, 0, 0);
        enc.setBuffer(s.dense_act_bf16, 0, 1);
        enc.setValue(cnt, 2);
        enc.dispatchThreads(.{ .width = cnt }, .{ .width = 256 });
        enc.barrier();
        K.denseLinearMode(enc, s.dense_act_bf16, 0, l.ffn_down, s.delta_f32, 0, s.dense_exl3_scratch, s.dense_w_fp16, rows, dense_w, H, true, is_prefill);
        enc.barrier();
        if (pair) |p| {
            const dst = p.part();
            K.packMode(enc, s.delta_f32, 0, dst.buf, dst.off, rows, H, is_prefill);
        }
        return @as(usize, rows) * row_bytes;
    }

    const ep = c.expertRange(world, rank);
    const sh_w = c.sharedCols(world, rank).len();
    const sh_cnt: u32 = rows * sh_w;
    const inter: u32 = c.moe_intermediate_size;
    const fused_rg = (l.routed == .exl3 and rows <= 16);
    const sh_overlap = fused_rg and sh_pre_rot;
    const sh_up_sums_off = exl3_dense.sumsOffset(rows, H);
    K.bf16LinearMode(enc, s.normed_bf16, norm_off, l.norms_buf, l.gate_t_off, s.router_logits, 0, rows, H, c.num_experts, true, is_prefill);
    if (sh_overlap) _ = exl3_dense.encodeMatmulFast(&K.exl3_dense_fast, enc, l.ffn_up.exl3, s.dense_exl3_scratch, sh_up_sums_off, rows, H, sh_w);
    enc.barrier();
    if (fused_rg) {
        K.exl3_coop.encodeRouterGroup(enc, s.router_logits, l.norms_buf, l.router_bias_off, s.router_ids, s.router_w, s.router_local_ids, s.moe_group, .{
            .rows = rows,
            .n_experts = c.num_experts,
            .top_k = c.num_experts_per_tok,
            .local_count = l.routed.exl3.local_count,
            .routed_scale = c.moe_routed_scaling_factor,
            .e_lo = ep.lo,
            .e_hi = ep.hi,
            .up_n = inter,
            .dn_n = H,
        });
        if (sh_overlap) exl3_dense.encodeFusedUpRelu2DnRot(K.exl3_dense_up_relu2_dn_rot, enc, l.ffn_up.exl3, l.ffn_down.exl3, s.dense_exl3_scratch, sh_up_sums_off, rows, sh_w, sh_w == c.shared_intermediate_size);
    } else {
        enc.setPipeline(K.router);
        enc.setBuffer(s.router_logits, 0, 0);
        enc.setBuffer(l.norms_buf, l.router_bias_off, 1);
        enc.setBuffer(s.router_ids, 0, 2);
        enc.setBuffer(s.router_w, 0, 3);
        enc.setBuffer(s.router_local_ids, 0, 4);
        enc.setValue(kn.RouterArgs{ .rows = rows, .hidden = H, .n_experts = c.num_experts, .top_k = c.num_experts_per_tok, .routed_scale = c.moe_routed_scaling_factor, .e_lo = ep.lo, .e_hi = ep.hi }, 5);
        enc.dispatchGroups(.{ .width = 1, .height = rows }, .{ .width = 256 });
    }
    enc.barrier();

    const moe_dst_buf = if (pair) |p| p.part().buf else s.delta_f32;
    const moe_dst_off = if (pair) |p| p.part().off else 0;
    const pack_i16: u32 = if (pair == null) 0 else if (is_prefill) 2 else 1;
    switch (l.routed) {
        .exl3 => |*xm| {
            xm.useResources(enc);
            const res = try exl3_pair.encode(K, enc, l, xm, c, s, norm_off, rows, sh_w, sh_cnt, is_prefill, fused_rg, sh_overlap);
            if (pair == null and fused_moe_out != null and (res.sh_dn_sums_off == null or l.ffn_down.exl3.matrix.bias == null)) {
                fused_moe_out.?.* = res;
                return @as(usize, rows) * row_bytes * 2;
            }
            const dn_exp = xm.downExperts(c);
            enc.setPipeline(K.exl3_combine);
            enc.setBuffer(s.exl3_scratch, res.dn_sums_off, 0);
            enc.setBuffer(dn_exp.descriptors.buffer, dn_exp.descriptors.offset, 1);
            enc.setBuffer(s.router_ids, 0, 2);
            enc.setBuffer(s.router_w, 0, 3);
            enc.setBuffer(l.norms_buf, l.expert_norm_off, 4);
            enc.setBuffer(moe_dst_buf, moe_dst_off, 5);
            enc.setValue(kn.CombineArgs{ .rows = rows, .hidden = H, .top_k = c.num_experts_per_tok, .e_lo = ep.lo, .e_hi = ep.hi, .pack_i16 = pack_i16, .eps = c.rms_norm_eps, .use_inv_perm = @intFromBool(res.sorted) }, 6);
            enc.setBuffer(s.moe_group, 0, 7);
            enc.dispatchGroups(.{ .width = 1, .height = rows }, .{ .width = 1024 });
            if (res.sh_dn_sums_off) |sh_off| {
                if (pair == null and sh_sums_out != null and l.ffn_down.exl3.matrix.bias == null) {
                    sh_sums_out.?.* = sh_off;
                } else {
                    exl3_dense.encodeRotateOut(&K.exl3_pipes, enc, l.ffn_down.exl3, s.dense_exl3_scratch, sh_off, s.shared_f32, 0, rows, sh_w, H, true);
                    if (pair) |p| {
                        enc.barrier();
                        K.packMode(enc, s.shared_f32, 0, p.part().buf, p.part().off + @as(usize, rows) * row_bytes, rows, H, is_prefill);
                    }
                }
            } else if (pair) |p| {
                K.packMode(enc, s.shared_f32, 0, p.part().buf, p.part().off + @as(usize, rows) * row_bytes, rows, H, is_prefill);
            }
            enc.barrier();
        },
        .mxfp4 => |*mm| {
            K.denseLinearMode(enc, s.normed_bf16, norm_off, l.ffn_up, s.dense_act_bf16, 0, s.dense_exl3_scratch, s.dense_w_fp16, rows, H, sh_w, false, is_prefill);
            enc.setPipeline(K.mxfp4_routed);
            enc.setBuffer(s.normed_bf16, norm_off, 0);
            enc.setBuffer(mm.up_blocks, 0, 1);
            enc.setBuffer(mm.up_scales, 0, 2);
            enc.setBuffer(s.router_ids, 0, 3);
            enc.setBuffer(s.moe_act_bf16, 0, 4);
            enc.setValue(kn.Mxfp4Args{ .rows = rows, .top_k = c.num_experts_per_tok, .k = H, .n = inter, .e_lo = mm.e_lo, .e_hi = mm.e_hi, .apply_relu2 = 1, .out_f32 = 0 }, 5);
            enc.dispatchGroups(.{ .width = (inter + 3) / 4, .height = c.num_experts_per_tok, .depth = rows }, .{ .width = 128 });
            enc.barrier();

            enc.setPipeline(K.relu2);
            enc.setBuffer(s.dense_act_bf16, 0, 0);
            enc.setBuffer(s.dense_act_bf16, 0, 1);
            enc.setValue(sh_cnt, 2);
            enc.dispatchThreads(.{ .width = sh_cnt }, .{ .width = 256 });
            enc.barrier();

            K.denseLinearMode(enc, s.dense_act_bf16, 0, l.ffn_down, s.shared_f32, 0, s.dense_exl3_scratch, s.dense_w_fp16, rows, sh_w, H, true, is_prefill);
            enc.setPipeline(K.mxfp4_routed);
            enc.setBuffer(s.moe_act_bf16, 0, 0);
            enc.setBuffer(mm.down_blocks, 0, 1);
            enc.setBuffer(mm.down_scales, 0, 2);
            enc.setBuffer(s.router_ids, 0, 3);
            enc.setBuffer(s.moe_out_f32, 0, 4);
            enc.setValue(kn.Mxfp4Args{ .rows = rows, .top_k = c.num_experts_per_tok, .k = inter, .n = H, .e_lo = mm.e_lo, .e_hi = mm.e_hi, .apply_relu2 = 0, .out_f32 = 1 }, 5);
            enc.dispatchGroups(.{ .width = (H + 3) / 4, .height = c.num_experts_per_tok, .depth = rows }, .{ .width = 128 });
            enc.barrier();

            enc.setPipeline(K.combine);
            enc.setBuffer(s.moe_out_f32, 0, 0);
            enc.setBuffer(s.router_ids, 0, 1);
            enc.setBuffer(s.router_w, 0, 2);
            enc.setBuffer(l.norms_buf, l.expert_norm_off, 3);
            enc.setBuffer(moe_dst_buf, moe_dst_off, 4);
            enc.setValue(kn.CombineArgs{ .rows = rows, .hidden = H, .top_k = c.num_experts_per_tok, .e_lo = ep.lo, .e_hi = ep.hi, .pack_i16 = pack_i16, .eps = c.rms_norm_eps }, 5);
            enc.dispatchGroups(.{ .width = 1, .height = rows }, .{ .width = 1024 });
            if (pair) |p| K.packMode(enc, s.shared_f32, 0, p.part().buf, p.part().off + @as(usize, rows) * row_bytes, rows, H, is_prefill);
            enc.barrier();
        },
        .none => return error.MissingRoutedWeights,
    }
    return 2 * @as(usize, rows) * row_bytes;
}

/// Encode FFN/MoE spherical residual boundary + next-layer RMSNorm for slice `[row_off .. row_off+rows)`.
pub fn encodeFfnRes(enc: mtl.ComputeEncoder, K: *const kn.Kernels, c: *const cfg.Config, l: *const wt.LayerWeights, ex: ?pr.Pair.Exchange, next_norm_buf: mtl.Buffer, next_norm_off: usize, has_next_norm: bool, s: *const gpu.Scratch, row_off: u32, rows: u32, is_prefill: bool) void {
    const H: u32 = c.hidden_size;
    const res_off: usize = @as(usize, row_off) * H * 4;
    const norm_off: usize = @as(usize, row_off) * H * 2;
    const sh_off = if (l.is_moe) l.shared_norm_off else l.post_ffn_norm_off;
    if (ex) |e| {
        K.residualPair(enc, e, l.norms_buf, sh_off, l.norms_buf, l.post_ffn_norm_off, l.norms_buf, l.post_ffn_scale_off, next_norm_buf, next_norm_off, s.res_f32, res_off, s.normed_bf16, norm_off, rows, H, l.is_moe, has_next_norm, c.rms_norm_eps, is_prefill);
    } else {
        encodeResidualSingle(enc, K, s.delta_f32, s.shared_f32, l.norms_buf, sh_off, l.norms_buf, l.post_ffn_norm_off, l.norms_buf, l.post_ffn_scale_off, next_norm_buf, next_norm_off, s.res_f32, res_off, s.normed_bf16, norm_off, rows, H, l.is_moe, has_next_norm, c.rms_norm_eps);
    }
}

fn encodeResidualSingle(
    enc: mtl.ComputeEncoder,
    K: *const kn.Kernels,
    branch_f32: mtl.Buffer,
    shared_f32: mtl.Buffer,
    shared_scale: mtl.Buffer,
    shared_scale_off: usize,
    post_w: mtl.Buffer,
    post_w_off: usize,
    res_scale: mtl.Buffer,
    res_scale_off: usize,
    next_w: mtl.Buffer,
    next_w_off: usize,
    residual: mtl.Buffer,
    res_off: usize,
    next_in: mtl.Buffer,
    next_in_off: usize,
    rows: u32,
    hidden: u32,
    has_shared: bool,
    has_next: bool,
    eps: f32,
) void {
    enc.setPipeline(K.residual_single);
    enc.setBuffer(branch_f32, 0, 0);
    enc.setBuffer(shared_f32, 0, 1);
    enc.setBuffer(shared_scale, shared_scale_off, 2);
    enc.setBuffer(post_w, post_w_off, 3);
    enc.setBuffer(res_scale, res_scale_off, 4);
    enc.setBuffer(next_w, next_w_off, 5);
    enc.setBuffer(residual, res_off, 6);
    enc.setBuffer(next_in, next_in_off, 7);
    enc.setValue(kn.ResidualArgs{
        .rows = rows,
        .hidden = hidden,
        .has_shared = @intFromBool(has_shared),
        .has_next_norm = @intFromBool(has_next),
        .rank = 0,
        .x_seq = 0,
        .eps = eps,
    }, 8);
    enc.dispatchGroups(.{ .width = 1, .height = rows }, .{ .width = 1024 });
}
