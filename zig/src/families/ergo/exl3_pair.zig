//! Overlapped routed + shared EXL3 MoE FFN pair dispatch (cooperative CSR-sorted prefill and decode) for Ergo.
const mtl = @import("metal");
const exl3 = @import("../../core/exl3_projection.zig");
const cfg = @import("config.zig");
const exl3_dense = @import("exl3_dense.zig");
const gpu = @import("gpu.zig");
const kn = @import("kernels.zig");
const wt = @import("weights.zig");

pub const Result = struct { dn_sums_off: usize, sh_dn_sums_off: ?usize, sorted: bool };

pub fn encode(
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
    pre_grouped: bool,
    shared_ready_down: bool,
) !Result {
    const H: u32 = c.hidden_size;
    const inter: u32 = c.moe_intermediate_size;
    const pairs: u32 = rows * c.num_experts_per_tok;
    const up_exp = xm.upExperts(c);
    const dn_exp = xm.downExperts(c);
    const shared_fast = l.ffn_up == .exl3 and l.ffn_down == .exl3 and sh_w <= H and sh_w <= 4096 and
        K.exl3_dense_fast.select(l.ffn_up.exl3.fast_kind, rows) != null and
        K.exl3_dense_fast.select(l.ffn_down.exl3.fast_kind, rows) != null;
    const sh_allow_rescale = sh_w == c.shared_intermediate_size;
    const sh_up_sums_off = exl3_dense.sumsOffset(rows, H);
    const sh_dn_sums_off = exl3_dense.sumsOffset(rows, H);
    const up_sums_off: usize = ((@as(usize, pairs) * H * 2) + 15) & ~@as(usize, 15);
    const dn_sums_off: usize = ((@as(usize, pairs) * inter * 2) + 15) & ~@as(usize, 15);

    const coop_up = K.exl3_coop.selectRoutedPrefill(xm.up_fast, rows, H, inter);
    const coop_dn = K.exl3_coop.selectRoutedPrefill(xm.dn_fast, rows, inter, H);
    if (coop_up != null and coop_dn != null and coop_up.?.bm == coop_dn.?.bm and coop_up.?.bn == coop_dn.?.bn and inter <= H and inter <= 4096) {
        const cu = coop_up.?;
        const cd = coop_dn.?;
        const sh_up_slc = shared_fast and K.exl3_coop.canDenseSingleSlc(l.ffn_up.exl3, rows, H, sh_w);
        const sh_dn_slc = shared_fast and K.exl3_coop.canDenseSingleSlc(l.ffn_down.exl3, rows, sh_w, H);
        enc.setPipeline(K.exl3_group);
        enc.setBuffer(s.router_local_ids, 0, 0);
        enc.setBuffer(s.moe_group, 0, 1);
        enc.setValue(kn.Exl3GroupArgs{ .pairs = pairs, .local_count = xm.local_count, .up_n = inter, .dn_n = H, .pf_bm = cu.bm, .pf_bn = cu.bn }, 2);
        enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
        if (shared_fast) exl3_dense.encodeRotateIn(&K.exl3_pipes, enc, l.ffn_up.exl3, s.normed_bf16, norm_off, s.dense_exl3_scratch, rows, H);
        if (sh_up_slc) K.exl3_coop.encodeDenseDeq(enc, l.ffn_up.exl3, s.dense_w_fp16, H, sh_w, 0, sh_w);
        enc.barrier();

        K.exl3_coop.encodeRotateInSorted(enc, s.normed_bf16, norm_off, up_exp, s.router_local_ids, s.moe_group, s.exl3_scratch, pairs, xm.local_count, H, c.num_experts_per_tok);
        if (sh_up_slc) {
            K.exl3_coop.encodeDenseNax(enc, s.dense_exl3_scratch, sh_up_sums_off, s.dense_w_fp16, rows, H, sh_w, 0, sh_w);
        } else if (shared_fast) {
            if (!K.exl3_coop.encodeDensePrefill(enc, l.ffn_up.exl3, s.dense_exl3_scratch, sh_up_sums_off, s.dense_w_fp16, rows, H, sh_w))
                _ = exl3_dense.encodeMatmulFast(&K.exl3_dense_fast, enc, l.ffn_up.exl3, s.dense_exl3_scratch, sh_up_sums_off, rows, H, sh_w);
        } else {
            K.denseLinearMode(enc, s.normed_bf16, norm_off, l.ffn_up, s.dense_act_bf16, 0, s.dense_exl3_scratch, s.dense_w_fp16, rows, H, sh_w, false, is_prefill);
        }
        enc.barrier();

        enc.setPipeline(cu.pipe);
        enc.setBuffer(s.exl3_scratch, 0, 0);
        enc.setBuffer(up_exp.descriptors.buffer, up_exp.descriptors.offset, 1);
        enc.setBuffer(s.moe_group, 0, 2);
        enc.setBuffer(s.exl3_scratch, up_sums_off, 3);
        enc.setValue(kn.Exl3MatArgs{ .k = H, .n = inter }, 4);
        enc.dispatchIndirect(s.moe_group, 32, .{ .width = cu.tg });
        if (shared_fast) {
            exl3_dense.encodeFusedUpRelu2DnRot(K.exl3_dense_up_relu2_dn_rot, enc, l.ffn_up.exl3, l.ffn_down.exl3, s.dense_exl3_scratch, sh_up_sums_off, rows, sh_w, sh_allow_rescale);
            if (sh_dn_slc) K.exl3_coop.encodeDenseDeq(enc, l.ffn_down.exl3, s.dense_w_fp16, sh_w, H, 0, H);
        } else {
            enc.setPipeline(K.relu2);
            enc.setBuffer(s.dense_act_bf16, 0, 0);
            enc.setBuffer(s.dense_act_bf16, 0, 1);
            enc.setValue(sh_cnt, 2);
            enc.dispatchThreads(.{ .width = sh_cnt }, .{ .width = 256 });
        }
        enc.barrier();

        K.exl3_coop.encodeUpRelu2DownRotSorted(enc, s.exl3_scratch, up_sums_off, up_exp, dn_exp, s.router_local_ids, s.moe_group, s.exl3_scratch, pairs, xm.local_count, inter, c.num_experts_per_tok);
        if (sh_dn_slc) {
            K.exl3_coop.encodeDenseNax(enc, s.dense_exl3_scratch, sh_dn_sums_off, s.dense_w_fp16, rows, sh_w, H, 0, H);
        } else if (shared_fast) {
            if (!K.exl3_coop.encodeDensePrefill(enc, l.ffn_down.exl3, s.dense_exl3_scratch, sh_dn_sums_off, s.dense_w_fp16, rows, sh_w, H))
                _ = exl3_dense.encodeMatmulFast(&K.exl3_dense_fast, enc, l.ffn_down.exl3, s.dense_exl3_scratch, sh_dn_sums_off, rows, sh_w, H);
        } else {
            K.denseLinearMode(enc, s.dense_act_bf16, 0, l.ffn_down, s.shared_f32, 0, s.dense_exl3_scratch, s.dense_w_fp16, rows, sh_w, H, true, is_prefill);
        }
        enc.barrier();

        enc.setPipeline(cd.pipe);
        enc.setBuffer(s.exl3_scratch, 0, 0);
        enc.setBuffer(dn_exp.descriptors.buffer, dn_exp.descriptors.offset, 1);
        enc.setBuffer(s.moe_group, 0, 2);
        enc.setBuffer(s.exl3_scratch, dn_sums_off, 3);
        enc.setValue(kn.Exl3MatArgs{ .k = inter, .n = H }, 4);
        enc.dispatchIndirect(s.moe_group, 48, .{ .width = cd.tg });
        enc.barrier();
        return .{ .dn_sums_off = dn_sums_off, .sh_dn_sums_off = if (shared_fast) sh_dn_sums_off else null, .sorted = true };
    }

    const sel_up = K.selectExl3Pipe(xm.up_fast, rows);
    const sel_dn = K.selectExl3Pipe(xm.dn_fast, rows);
    const sc: exl3.View = .{ .buffer = s.exl3_scratch };
    const up_ind_off: usize = if (sel_up.prefill_tiled) 32 else 0;
    const dn_ind_off: usize = if (sel_dn.prefill_tiled) 48 else 16;

    if (!pre_grouped) {
        enc.setPipeline(K.exl3_group);
        enc.setBuffer(s.router_local_ids, 0, 0);
        enc.setBuffer(s.moe_group, 0, 1);
        enc.setValue(kn.Exl3GroupArgs{ .pairs = pairs, .local_count = xm.local_count, .up_n = inter, .dn_n = H }, 2);
        enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
    }
    try exl3.encodeRotateIndexed(&K.exl3_pipes, enc, up_exp, .{ .buffer = s.normed_bf16, .offset = norm_off }, .{ .buffer = s.router_local_ids }, sc, pairs, c.num_experts_per_tok, H);
    if (shared_ready_down) {
        _ = exl3_dense.encodeMatmulFast(&K.exl3_dense_fast, enc, l.ffn_down.exl3, s.dense_exl3_scratch, sh_dn_sums_off, rows, sh_w, H);
    } else if (shared_fast) {
        exl3_dense.encodeRotateIn(&K.exl3_pipes, enc, l.ffn_up.exl3, s.normed_bf16, norm_off, s.dense_exl3_scratch, rows, H);
    }
    enc.barrier();

    enc.setPipeline(sel_up.pipe);
    enc.setBuffer(s.exl3_scratch, 0, 0);
    enc.setBuffer(up_exp.descriptors.buffer, up_exp.descriptors.offset, 1);
    enc.setBuffer(s.moe_group, 0, 2);
    enc.setBuffer(s.exl3_scratch, up_sums_off, 3);
    enc.setValue(kn.Exl3MatArgs{ .k = H, .n = inter }, 4);
    enc.dispatchIndirect(s.moe_group, up_ind_off, .{ .width = sel_up.tg });
    if (!shared_ready_down) {
        if (shared_fast) {
            if (!K.exl3_coop.encodeDensePrefill(enc, l.ffn_up.exl3, s.dense_exl3_scratch, sh_up_sums_off, s.dense_w_fp16, rows, H, sh_w))
                _ = exl3_dense.encodeMatmulFast(&K.exl3_dense_fast, enc, l.ffn_up.exl3, s.dense_exl3_scratch, sh_up_sums_off, rows, H, sh_w);
        } else {
            K.denseLinearMode(enc, s.normed_bf16, norm_off, l.ffn_up, s.dense_act_bf16, 0, s.dense_exl3_scratch, s.dense_w_fp16, rows, H, sh_w, false, is_prefill);
        }
    }
    enc.barrier();

    if (inter <= H and inter <= 4096) {
        enc.setPipeline(K.exl3_up_relu2_down_rot);
        enc.setBuffer(s.exl3_scratch, up_sums_off, 0);
        enc.setBuffer(up_exp.descriptors.buffer, up_exp.descriptors.offset, 1);
        enc.setBuffer(dn_exp.descriptors.buffer, dn_exp.descriptors.offset, 2);
        enc.setBuffer(s.router_local_ids, 0, 3);
        enc.setBuffer(s.exl3_scratch, 0, 4);
        enc.setValue(kn.Exl3FuseArgs{ .pairs = pairs, .local_count = xm.local_count, .inter = inter }, 5);
        enc.dispatchGroups(.{ .width = 1, .height = pairs }, .{ .width = @min(@as(u32, 256), (inter / 128) * 32) });
        if (!shared_ready_down) {
            if (shared_fast) {
                exl3_dense.encodeFusedUpRelu2DnRot(K.exl3_dense_up_relu2_dn_rot, enc, l.ffn_up.exl3, l.ffn_down.exl3, s.dense_exl3_scratch, sh_up_sums_off, rows, sh_w, sh_allow_rescale);
            } else {
                enc.setPipeline(K.relu2);
                enc.setBuffer(s.dense_act_bf16, 0, 0);
                enc.setBuffer(s.dense_act_bf16, 0, 1);
                enc.setValue(sh_cnt, 2);
                enc.dispatchThreads(.{ .width = sh_cnt }, .{ .width = 256 });
            }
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
        if (!shared_ready_down) {
            if (shared_fast) {
                exl3_dense.encodeFusedUpRelu2DnRot(K.exl3_dense_up_relu2_dn_rot, enc, l.ffn_up.exl3, l.ffn_down.exl3, s.dense_exl3_scratch, sh_up_sums_off, rows, sh_w, sh_allow_rescale);
            } else {
                enc.setPipeline(K.relu2);
                enc.setBuffer(s.dense_act_bf16, 0, 0);
                enc.setBuffer(s.dense_act_bf16, 0, 1);
                enc.setValue(sh_cnt, 2);
                enc.dispatchThreads(.{ .width = sh_cnt }, .{ .width = 256 });
            }
        }
        enc.barrier();
        try exl3.encodeRotateIndexed(&K.exl3_pipes, enc, dn_exp, .{ .buffer = s.moe_act_bf16 }, .{ .buffer = s.router_local_ids }, sc, pairs, 1, inter);
        enc.barrier();
    }

    enc.setPipeline(sel_dn.pipe);
    enc.setBuffer(s.exl3_scratch, 0, 0);
    enc.setBuffer(dn_exp.descriptors.buffer, dn_exp.descriptors.offset, 1);
    enc.setBuffer(s.moe_group, 0, 2);
    enc.setBuffer(s.exl3_scratch, dn_sums_off, 3);
    enc.setValue(kn.Exl3MatArgs{ .k = inter, .n = H }, 4);
    enc.dispatchIndirect(s.moe_group, dn_ind_off, .{ .width = sel_dn.tg });
    if (!shared_ready_down) {
        if (shared_fast) {
            if (!K.exl3_coop.encodeDensePrefill(enc, l.ffn_down.exl3, s.dense_exl3_scratch, sh_dn_sums_off, s.dense_w_fp16, rows, sh_w, H))
                _ = exl3_dense.encodeMatmulFast(&K.exl3_dense_fast, enc, l.ffn_down.exl3, s.dense_exl3_scratch, sh_dn_sums_off, rows, sh_w, H);
        } else {
            K.denseLinearMode(enc, s.dense_act_bf16, 0, l.ffn_down, s.shared_f32, 0, s.dense_exl3_scratch, s.dense_w_fp16, rows, sh_w, H, true, is_prefill);
        }
    }
    enc.barrier();
    return .{ .dn_sums_off = dn_sums_off, .sh_dn_sums_off = if (shared_fast) sh_dn_sums_off else null, .sorted = false };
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
