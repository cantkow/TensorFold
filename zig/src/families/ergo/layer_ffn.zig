//! FFN, MoE routing, and spherical residual Metal encoders for Amazon-FMR/Ergo layers.
const mtl = @import("metal");
const pr = @import("../../core/pair.zig");
const cfg = @import("config.zig");
const exl3_dense = @import("exl3_dense.zig");
const exl3_pair = @import("exl3_pair.zig");
const gpu = @import("gpu.zig");
const kn = @import("kernels.zig");
const wt = @import("weights.zig");

pub fn encodeFfn(enc: mtl.ComputeEncoder, K: *const kn.Kernels, c: *const cfg.Config, l: *const wt.LayerWeights, s: *const gpu.Scratch, pair: ?*pr.Pair, world: u32, rank: u32, row_off: u32, rows: u32, is_prefill: bool) !usize {
    return encodeFfnEx(enc, K, c, l, s, pair, world, rank, row_off, rows, is_prefill, false, null, null);
}

pub fn encodeFfnEx(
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

pub fn encodeResidualSingle(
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
