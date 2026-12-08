//! Single-layer Metal forward pass for Amazon-FMR/Ergo (single-Mac and 2-Mac TB5 RDMA hybrid TP=2/EP=2).
const std = @import("std");
const mtl = @import("metal");
const exl3 = @import("../../core/exl3_projection.zig");
const pr = @import("../../core/pair.zig");
const cfg = @import("config.zig");
const exl3_dense = @import("exl3_dense.zig");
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
    kv: *const gpu.KvCache,
    s: *const gpu.Scratch,
    pair: ?*pr.Pair,
    world: u32,
    rank: u32,
    row_off: u32,
    rows: u32,
    is_prefill: bool,
    split_global: bool,
) !void {
    var enc = enc_ptr.*;
    defer enc_ptr.* = enc;
    const attn_bytes = encodeAttn(enc, K, c, l, kv, s, pair, world, rank, row_off, rows, is_prefill, split_global);
    if (pair) |p| {
        enc.end();
        const ex = p.asyncExchange(queue, cb_ptr, attn_bytes);
        enc = cb_ptr.compute(if (l.is_moe) .concurrent else .serial);
        encodeAttnRes(enc, K, c, l, ex, s, row_off, rows, is_prefill);
    } else {
        encodeAttnRes(enc, K, c, l, null, s, row_off, rows, is_prefill);
    }
    enc.barrier();

    if (pair == null and l.is_moe and l.routed == .exl3 and l.ffn_down != .exl3) {
        try encodeExl3FfnFusedSingle(enc, K, c, l, next_norm_buf, next_norm_off, has_next_norm, s, world, rank, row_off, rows, is_prefill);
        enc.barrier();
        return;
    }
    const ffn_bytes = try encodeFfn(enc, K, c, l, s, pair, world, rank, row_off, rows, is_prefill);
    if (pair) |p| {
        enc.end();
        const ex = p.asyncExchange(queue, cb_ptr, ffn_bytes);
        enc = cb_ptr.compute(.serial);
        encodeFfnRes(enc, K, c, l, ex, next_norm_buf, next_norm_off, has_next_norm, s, row_off, rows, is_prefill);
    } else {
        encodeFfnRes(enc, K, c, l, null, next_norm_buf, next_norm_off, has_next_norm, s, row_off, rows, is_prefill);
    }
    enc.barrier();
}

/// Encode attention (wqkv -> QK-norm/RoPE -> Flash GQA -> wo -> RDMA pack) for `[row_off .. row_off+rows)`.
pub fn encodeAttn(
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
    split_global: bool,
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

    K.denseLinearMode(enc, s.normed_bf16, norm_off, l.wqkv, s.qkv_bf16, 0, s.dense_exl3_scratch, rows, H, qkv_stride, false, is_prefill);
    enc.barrier();

    const k_buf = if (l.is_local) kv.local_k else kv.global_k;
    const v_buf = if (l.is_local) kv.local_v else kv.global_v;
    const kv_off = if (l.is_local) @as(usize, l.local_idx) * kv.local_layer_stride else @as(usize, l.global_idx) * kv.global_layer_stride;
    const kv_slot_stride: u32 = if (l.is_local) kv.ring_size else kv.context;
    const ring_sz: u32 = if (l.is_local) kv.ring_size else 0;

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
    const use_global_m4 = use_prefill_attn and !l.is_local and K.flash_attn_global_m4 != null and @as(u64, kv.context) * @as(u64, kvh) * @as(u64, hd) <= std.math.maxInt(i32);
    const use_split_attn = split_global and !use_prefill_attn and !l.is_local and rows <= gpu.max_rows and (qh / kvh) <= 8 and K.flash_attn_split != null and K.flash_attn_reduce != null;
    if (use_split_attn) {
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
        enc.setPipeline(K.flash_attn_reduce.?);
        enc.setBuffer(s.attn_split_f32, 0, 0);
        enc.setBuffer(s.attn_out_bf16, 0, 1);
        enc.setValue(attn_args, 2);
        enc.dispatchGroups(.{ .width = qh, .height = rows }, .{ .width = 32 });
    } else {
        enc.setPipeline(if (use_global_m4) K.flash_attn_global_m4.? else if (use_prefill_attn) K.flash_attn_prefill_m4.? else K.flash_attn);
        enc.setBuffer(s.q_bf16, 0, 0);
        enc.setBuffer(k_buf, kv_off, 1);
        enc.setBuffer(v_buf, kv_off, 2);
        enc.setBuffer(s.seq_lens, u32_off, 3);
        enc.setBuffer(s.slots, u32_off, 4);
        enc.setBuffer(s.attn_out_bf16, 0, 5);
        enc.setValue(attn_args, 6);
        if (!use_prefill_attn) enc.setBuffer(s.tree_info, ti_off, 7);
        enc.dispatchGroups(.{ .width = qh, .height = if (use_prefill_attn) (rows + 31) / 32 else rows }, .{ .width = 128 });
    }
    enc.barrier();

    const row_bytes = if (is_prefill) kn.packedRowBytesI8(H) else kn.packedRowBytes(H);
    K.denseLinearMode(enc, s.attn_out_bf16, 0, l.wo, s.delta_f32, 0, s.dense_exl3_scratch, rows, qh * hd, H, true, is_prefill);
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
pub fn encodeFfn(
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
) !usize {
    const H: u32 = c.hidden_size;
    const norm_off: usize = @as(usize, row_off) * H * 2;
    const row_bytes = if (is_prefill) kn.packedRowBytesI8(H) else kn.packedRowBytes(H);
    if (!l.is_moe) {
        const dense_w = c.denseCols(world, rank).len();
        K.denseLinearMode(enc, s.normed_bf16, norm_off, l.ffn_up, s.dense_act_bf16, 0, s.dense_exl3_scratch, rows, H, dense_w, false, is_prefill);
        enc.barrier();
        const cnt: u32 = rows * dense_w;
        enc.setPipeline(K.relu2);
        enc.setBuffer(s.dense_act_bf16, 0, 0);
        enc.setBuffer(s.dense_act_bf16, 0, 1);
        enc.setValue(cnt, 2);
        enc.dispatchThreads(.{ .width = cnt }, .{ .width = 256 });
        enc.barrier();
        K.denseLinearMode(enc, s.dense_act_bf16, 0, l.ffn_down, s.delta_f32, 0, s.dense_exl3_scratch, rows, dense_w, H, true, is_prefill);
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
    K.bf16LinearMode(enc, s.normed_bf16, norm_off, l.norms_buf, l.gate_t_off, s.router_logits, 0, rows, H, c.num_experts, true, is_prefill);
    enc.barrier();
    enc.setPipeline(K.router);
    enc.setBuffer(s.router_logits, 0, 0);
    enc.setBuffer(l.norms_buf, l.router_bias_off, 1);
    enc.setBuffer(s.router_ids, 0, 2);
    enc.setBuffer(s.router_w, 0, 3);
    enc.setBuffer(s.router_local_ids, 0, 4);
    enc.setValue(kn.RouterArgs{ .rows = rows, .hidden = H, .n_experts = c.num_experts, .top_k = c.num_experts_per_tok, .routed_scale = c.moe_routed_scaling_factor, .e_lo = ep.lo, .e_hi = ep.hi }, 5);
    enc.dispatchGroups(.{ .width = 1, .height = rows }, .{ .width = 256 });
    enc.barrier();

    const inter: u32 = c.moe_intermediate_size;
    const moe_dst_buf = if (pair) |p| p.part().buf else s.delta_f32;
    const moe_dst_off = if (pair) |p| p.part().off else 0;
    const pack_i16: u32 = if (pair == null) 0 else if (is_prefill) 2 else 1;
    switch (l.routed) {
        .exl3 => |*xm| {
            xm.useResources(enc);
            const res = try encodeExl3Pair(K, enc, l, xm, c, s, norm_off, rows, sh_w, sh_cnt, is_prefill);
            const dn_exp = xm.downExperts(c);
            enc.setPipeline(K.exl3_combine);
            enc.setBuffer(s.exl3_scratch, res.dn_sums_off, 0);
            enc.setBuffer(dn_exp.descriptors.buffer, dn_exp.descriptors.offset, 1);
            enc.setBuffer(s.router_ids, 0, 2);
            enc.setBuffer(s.router_w, 0, 3);
            enc.setBuffer(l.norms_buf, l.expert_norm_off, 4);
            enc.setBuffer(moe_dst_buf, moe_dst_off, 5);
            enc.setValue(kn.CombineArgs{ .rows = rows, .hidden = H, .top_k = c.num_experts_per_tok, .e_lo = ep.lo, .e_hi = ep.hi, .pack_i16 = pack_i16, .eps = c.rms_norm_eps }, 6);
            enc.dispatchGroups(.{ .width = 1, .height = rows }, .{ .width = 1024 });
            if (res.sh_dn_sums_off) |sh_off| {
                exl3_dense.encodeRotateOut(&K.exl3_pipes, enc, l.ffn_down.exl3, s.dense_exl3_scratch, sh_off, s.shared_f32, 0, rows, sh_w, H, true);
                if (pair) |p| {
                    enc.barrier();
                    K.packMode(enc, s.shared_f32, 0, p.part().buf, p.part().off + @as(usize, rows) * row_bytes, rows, H, is_prefill);
                }
            } else if (pair) |p| {
                K.packMode(enc, s.shared_f32, 0, p.part().buf, p.part().off + @as(usize, rows) * row_bytes, rows, H, is_prefill);
            }
            enc.barrier();
        },
        .mxfp4 => |*mm| {
            K.denseLinearMode(enc, s.normed_bf16, norm_off, l.ffn_up, s.dense_act_bf16, 0, s.dense_exl3_scratch, rows, H, sh_w, false, is_prefill);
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

            K.denseLinearMode(enc, s.dense_act_bf16, 0, l.ffn_down, s.shared_f32, 0, s.dense_exl3_scratch, rows, sh_w, H, true, is_prefill);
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

/// Single-Mac fused EXL3 MoE FFN + combine + shared/post-FFN spherical residual + next-layer RMSNorm.
fn encodeExl3FfnFusedSingle(
    enc: mtl.ComputeEncoder,
    K: *const kn.Kernels,
    c: *const cfg.Config,
    l: *const wt.LayerWeights,
    next_norm_buf: mtl.Buffer,
    next_norm_off: usize,
    has_next_norm: bool,
    s: *const gpu.Scratch,
    world: u32,
    rank: u32,
    row_off: u32,
    rows: u32,
    is_prefill: bool,
) !void {
    const H: u32 = c.hidden_size;
    const norm_off: usize = @as(usize, row_off) * H * 2;
    const res_off: usize = @as(usize, row_off) * H * 4;
    const ep = c.expertRange(world, rank);
    const sh_w = c.sharedCols(world, rank).len();
    const sh_cnt: u32 = rows * sh_w;
    K.bf16LinearMode(enc, s.normed_bf16, norm_off, l.norms_buf, l.gate_t_off, s.router_logits, 0, rows, H, c.num_experts, true, is_prefill);
    enc.barrier();
    enc.setPipeline(K.router);
    enc.setBuffer(s.router_logits, 0, 0);
    enc.setBuffer(l.norms_buf, l.router_bias_off, 1);
    enc.setBuffer(s.router_ids, 0, 2);
    enc.setBuffer(s.router_w, 0, 3);
    enc.setBuffer(s.router_local_ids, 0, 4);
    enc.setValue(kn.RouterArgs{ .rows = rows, .hidden = H, .n_experts = c.num_experts, .top_k = c.num_experts_per_tok, .routed_scale = c.moe_routed_scaling_factor, .e_lo = ep.lo, .e_hi = ep.hi }, 5);
    enc.dispatchGroups(.{ .width = 1, .height = rows }, .{ .width = 256 });
    enc.barrier();
    const xm = &l.routed.exl3;
    xm.useResources(enc);
    const res = try encodeExl3Pair(K, enc, l, xm, c, s, norm_off, rows, sh_w, sh_cnt, is_prefill);
    const dn_exp = xm.downExperts(c);
    enc.setPipeline(K.exl3_combine_res);
    enc.setBuffer(s.exl3_scratch, res.dn_sums_off, 0);
    enc.setBuffer(dn_exp.descriptors.buffer, dn_exp.descriptors.offset, 1);
    enc.setBuffer(s.router_ids, 0, 2);
    enc.setBuffer(s.router_w, 0, 3);
    enc.setBuffer(l.norms_buf, l.expert_norm_off, 4);
    enc.setBuffer(s.shared_f32, 0, 5);
    enc.setBuffer(l.norms_buf, l.shared_norm_off, 6);
    enc.setBuffer(l.norms_buf, l.post_ffn_norm_off, 7);
    enc.setBuffer(l.norms_buf, l.post_ffn_scale_off, 8);
    enc.setBuffer(next_norm_buf, next_norm_off, 9);
    enc.setBuffer(s.res_f32, res_off, 10);
    enc.setBuffer(s.normed_bf16, norm_off, 11);
    enc.setValue(kn.CombineResArgs{ .rows = rows, .hidden = H, .top_k = c.num_experts_per_tok, .e_lo = ep.lo, .e_hi = ep.hi, .has_next_norm = @intFromBool(has_next_norm), .eps = c.rms_norm_eps }, 12);
    enc.dispatchGroups(.{ .width = 1, .height = rows }, .{ .width = 1024 });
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

fn encodeExl3Pair(
    K: *const kn.Kernels,
    enc: mtl.ComputeEncoder,
    l: *const wt.LayerWeights,
    xm: *const wt.Exl3Moe,
    c: *const cfg.Config,
    s: *const gpu.Scratch,
    norm_off: usize,
    rows: u32,
    sh_w: u32,
    sh_cnt: u32,
    is_prefill: bool,
) !struct { dn_sums_off: usize, sh_dn_sums_off: ?usize } {
    const H: u32 = c.hidden_size;
    const inter: u32 = c.moe_intermediate_size;
    const pairs: u32 = rows * c.num_experts_per_tok;
    const sel_up = K.selectExl3Pipe(xm.up_fast, rows);
    const sel_dn = K.selectExl3Pipe(xm.dn_fast, rows);
    const up_exp = xm.upExperts(c);
    const dn_exp = xm.downExperts(c);
    const sc: exl3.View = .{ .buffer = s.exl3_scratch };
    const up_ind_off: usize = if (sel_up.prefill_tiled) 32 else 0;
    const dn_ind_off: usize = if (sel_dn.prefill_tiled) 48 else 16;
    const shared_fast = l.ffn_up == .exl3 and l.ffn_down == .exl3 and sh_w <= H and
        K.exl3_dense_fast.select(l.ffn_up.exl3.fast_kind, rows) != null and
        K.exl3_dense_fast.select(l.ffn_down.exl3.fast_kind, rows) != null;
    const sh_up_sums_off = exl3_dense.sumsOffset(rows, H);
    const sh_dn_sums_off = exl3_dense.sumsOffset(rows, sh_w);

    // Overlap CSR grouping with routed and shared up-projection input Hadamard rotations.
    enc.setPipeline(K.exl3_group);
    enc.setBuffer(s.router_local_ids, 0, 0);
    enc.setBuffer(s.moe_group, 0, 1);
    enc.setValue(kn.Exl3GroupArgs{ .pairs = pairs, .local_count = xm.local_count, .up_n = inter, .dn_n = H }, 2);
    enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
    try exl3.encodeRotateIndexed(&K.exl3_pipes, enc, up_exp, .{ .buffer = s.normed_bf16, .offset = norm_off }, .{ .buffer = s.router_local_ids }, sc, pairs, c.num_experts_per_tok, H);
    if (shared_fast) exl3_dense.encodeRotateIn(&K.exl3_pipes, enc, l.ffn_up.exl3, s.normed_bf16, norm_off, s.dense_exl3_scratch, rows, H);
    enc.barrier();

    // Overlap routed up_proj with shared expert ffn_up (fills GPU cores at small batch widths).
    const up_sums_off: usize = ((@as(usize, pairs) * H * 2) + 15) & ~@as(usize, 15);
    enc.setPipeline(sel_up.pipe);
    enc.setBuffer(s.exl3_scratch, 0, 0);
    enc.setBuffer(up_exp.descriptors.buffer, up_exp.descriptors.offset, 1);
    enc.setBuffer(s.moe_group, 0, 2);
    enc.setBuffer(s.exl3_scratch, up_sums_off, 3);
    enc.setValue(kn.Exl3MatArgs{ .k = H, .n = inter }, 4);
    enc.dispatchIndirect(s.moe_group, up_ind_off, .{ .width = sel_up.tg });
    if (shared_fast) {
        _ = exl3_dense.encodeMatmulFast(&K.exl3_dense_fast, enc, l.ffn_up.exl3, s.dense_exl3_scratch, sh_up_sums_off, rows, H, sh_w);
    } else {
        K.denseLinearMode(enc, s.normed_bf16, norm_off, l.ffn_up, s.dense_act_bf16, 0, s.dense_exl3_scratch, rows, H, sh_w, false, is_prefill);
    }
    enc.barrier();

    if (inter <= H) {
        enc.setPipeline(K.exl3_up_relu2_down_rot);
        enc.setBuffer(s.exl3_scratch, up_sums_off, 0);
        enc.setBuffer(up_exp.descriptors.buffer, up_exp.descriptors.offset, 1);
        enc.setBuffer(dn_exp.descriptors.buffer, dn_exp.descriptors.offset, 2);
        enc.setBuffer(s.router_local_ids, 0, 3);
        enc.setBuffer(s.exl3_scratch, 0, 4);
        enc.setValue(kn.Exl3FuseArgs{ .pairs = pairs, .local_count = xm.local_count, .inter = inter }, 5);
        enc.dispatchGroups(.{ .width = inter / 128, .height = pairs }, .{ .width = 32 });
        if (shared_fast) {
            exl3_dense.encodeFusedUpRelu2DnRot(K.exl3_dense_up_relu2_dn_rot, enc, l.ffn_up.exl3, l.ffn_down.exl3, s.dense_exl3_scratch, sh_up_sums_off, rows, sh_w);
        } else {
            enc.setPipeline(K.relu2);
            enc.setBuffer(s.dense_act_bf16, 0, 0);
            enc.setBuffer(s.dense_act_bf16, 0, 1);
            enc.setValue(sh_cnt, 2);
            enc.dispatchThreads(.{ .width = sh_cnt }, .{ .width = 256 });
        }
        enc.barrier();
    } else {
        encodeExl3RotateOut(K, enc, up_exp, s.exl3_scratch, up_sums_off, s.moe_act_bf16, s.router_local_ids, pairs, c.num_experts_per_tok, H, inter, false);
        const act_cnt: u32 = pairs * inter;
        enc.setPipeline(K.relu2);
        enc.setBuffer(s.moe_act_bf16, 0, 0);
        enc.setBuffer(s.moe_act_bf16, 0, 1);
        enc.setValue(act_cnt, 2);
        enc.dispatchThreads(.{ .width = act_cnt }, .{ .width = 256 });
        if (shared_fast) {
            exl3_dense.encodeFusedUpRelu2DnRot(K.exl3_dense_up_relu2_dn_rot, enc, l.ffn_up.exl3, l.ffn_down.exl3, s.dense_exl3_scratch, sh_up_sums_off, rows, sh_w);
        } else {
            enc.setPipeline(K.relu2);
            enc.setBuffer(s.dense_act_bf16, 0, 0);
            enc.setBuffer(s.dense_act_bf16, 0, 1);
            enc.setValue(sh_cnt, 2);
            enc.dispatchThreads(.{ .width = sh_cnt }, .{ .width = 256 });
        }
        enc.barrier();
        try exl3.encodeRotateIndexed(&K.exl3_pipes, enc, dn_exp, .{ .buffer = s.moe_act_bf16 }, .{ .buffer = s.router_local_ids }, sc, pairs, 1, inter);
        enc.barrier();
    }

    // Overlap routed down_proj with shared expert ffn_down (disjoint output buffers).
    const dn_sums_off: usize = ((@as(usize, pairs) * inter * 2) + 15) & ~@as(usize, 15);
    enc.setPipeline(sel_dn.pipe);
    enc.setBuffer(s.exl3_scratch, 0, 0);
    enc.setBuffer(dn_exp.descriptors.buffer, dn_exp.descriptors.offset, 1);
    enc.setBuffer(s.moe_group, 0, 2);
    enc.setBuffer(s.exl3_scratch, dn_sums_off, 3);
    enc.setValue(kn.Exl3MatArgs{ .k = inter, .n = H }, 4);
    enc.dispatchIndirect(s.moe_group, dn_ind_off, .{ .width = sel_dn.tg });
    if (shared_fast) {
        _ = exl3_dense.encodeMatmulFast(&K.exl3_dense_fast, enc, l.ffn_down.exl3, s.dense_exl3_scratch, sh_dn_sums_off, rows, sh_w, H);
    } else {
        K.denseLinearMode(enc, s.dense_act_bf16, 0, l.ffn_down, s.shared_f32, 0, s.dense_exl3_scratch, rows, sh_w, H, true, is_prefill);
    }
    enc.barrier();
    return .{ .dn_sums_off = dn_sums_off, .sh_dn_sums_off = if (shared_fast) sh_dn_sums_off else null };
}

fn encodeExl3RotateOut(
    K: *const kn.Kernels,
    enc: mtl.ComputeEncoder,
    experts: exl3.Experts,
    scratch: mtl.Buffer,
    sums_off: usize,
    y: mtl.Buffer,
    routes: mtl.Buffer,
    pairs: u32,
    repeat: u32,
    in_k: u32,
    out_n: u32,
    out_f32: bool,
) void {
    const a: exl3.Args = .{
        .k = in_k,
        .n = out_n,
        .rows = pairs,
        .halves = 0,
        .codebook = 0,
        .su_signs = 0,
        .sv_signs = 0,
        .has_bias = 0,
        .output_f32 = @intFromBool(out_f32),
        .input_ids = 0,
        .output_ids = 0,
        .routed = 1,
        .expert_id = 0,
        .repeat = repeat,
        .indexed = 1,
        .experts = @intCast(experts.count),
        .x_stride = in_k,
        .y_stride = out_n,
        .tile_k_stride = 0,
        .tile_n_stride = 0,
    };
    enc.setPipeline(K.exl3_pipes.rotate_out);
    enc.setBuffer(scratch, sums_off, 0);
    enc.setBuffer(scratch, 0, 1);
    enc.setBuffer(scratch, 0, 2);
    enc.setBuffer(y, 0, 3);
    enc.setValue(a, 4);
    enc.setBuffer(scratch, 0, 5);
    enc.setBuffer(routes, 0, 6);
    enc.setBuffer(experts.descriptors.buffer, experts.descriptors.offset, 7);
    enc.dispatchGroups(.{ .width = out_n / 128, .height = pairs }, .{ .width = 32 });
    enc.barrier();
}
