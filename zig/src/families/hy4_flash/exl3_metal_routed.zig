//! Routed MoE EXL3 Metal encoders and p32_rot prefill for Hy4-flash.
const mtl = @import("metal");
const x3 = @import("../../core/exl3_projection.zig");
const x3_fast = @import("../../core/exl3_fast.zig");
const x3_nax_moe = @import("../../core/exl3_nax_moe.zig");
const xm = @import("exl3_metal.zig");

const Ref = xm.Ref;
const Linear = xm.Linear;
const RoutedExperts = xm.RoutedExperts;
const SharedDownOverlap = xm.SharedDownOverlap;
const SharedDownPrefill = xm.SharedDownPrefill;
const Kernels = xm.Kernels;
const align256 = xm.align256;

const RoutedCombineArgs = extern struct {
    rows: u32,
    width: u32,
    picks: u32,
    experts: u32,
    up_su_signs: u32,
    write_rot: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

const MoeSwigluBfArgs = extern struct {
    cap_slots: u32,
    expert_width: u32,
    num_experts: u32,
    limit: f32,
};

const EoutCombineArgs = extern struct {
    rows: u32,
    width: u32,
    picks: u32,
    pad0: u32 = 0,
};

pub fn encodeRoutedCombinePrerot(
    self: *const Kernels,
    e: mtl.ComputeEncoder,
    dn_sums: x3.View,
    picks: mtl.Buffer,
    wts: mtl.Buffer,
    down_desc: x3.View,
    up_lin: Linear,
    weighted_out: Ref,
    up_rot_out: x3.View,
    rows: u32,
    width: u32,
    topk: u32,
    experts: u32,
    write_rot: bool,
) void {
    const args: RoutedCombineArgs = .{
        .rows = rows,
        .width = width,
        .picks = topk,
        .experts = experts,
        .up_su_signs = @intFromBool(up_lin.m.suh_format == .packed_signs),
        .write_rot = @intFromBool(write_rot),
    };
    e.setPipeline(self.routed_combine_prerot);
    x3.bind(e, dn_sums, 0);
    e.setBuffer(picks, 0, 1);
    e.setBuffer(wts, 0, 2);
    x3.bind(e, down_desc, 3);
    x3.bind(e, up_lin.m.suh, 4);
    e.setBuffer(weighted_out.buffer, weighted_out.offset, 5);
    x3.bind(e, up_rot_out, 6);
    e.setValue(args, 7);
    e.dispatchGroups(mtl.Size.of(width / 128, rows, 1), mtl.Size.of(256, 1, 1));
    e.barrier();
}

/// Routed MoE tail ending directly in `routed_combine_prerot` (eliminates FP32 pair_outputs + tf_hy4_routed_sum).
pub fn encodeRoutedTail(
    self: *const Kernels,
    e: mtl.ComputeEncoder,
    exp: *const RoutedExperts,
    picks: mtl.Buffer,
    wts: mtl.Buffer,
    up_lin: Linear,
    weighted_out: Ref,
    up_rot_out: x3.View,
    moe_scratch: mtl.Buffer,
    rows: u32,
    hidden: u32,
    inner: u32,
    topk: u32,
    limit: f32,
    write_rot: bool,
    shared_down_after_rot: ?SharedDownOverlap,
) !void {
    const nm = if (self.nax_moe) |*p| p else return error.Exl3NaxMoeUnavailable;
    const slots: usize = @as(usize, rows) * topk;
    const gu_slots: usize = slots * 2;
    const gu_part = try x3_fast.partialsOffset(hidden, inner, gu_slots);
    const dn_part = try x3_fast.partialsOffset(inner, hidden, slots);
    const tail_off = @max(gu_part, dn_part);
    const routes_bytes = x3_fast.align16(gu_slots * 4);
    const fused_ids: x3.View = .{ .buffer = moe_scratch, .offset = tail_off };
    const plan: x3.View = .{ .buffer = moe_scratch, .offset = tail_off + routes_bytes * 2 };
    const mode = x3_nax_moe.modeFor(rows);
    const picks_v: x3.View = .{ .buffer = picks };
    const gate_desc: x3.View = .{ .buffer = exp.desc, .offset = 0 };
    const down_desc: x3.View = .{ .buffer = exp.desc, .offset = @as(usize, exp.count) * 2 * @sizeOf(x3.ExpertDescriptor) };
    const scratch_v: x3.View = .{ .buffer = moe_scratch, .offset = 0 };

    // Wave 5: routed gate+up NAX matmul (overlapped with shared_down rotate_out if present!)
    const gu_sums_off = try x3_fast.sumsOffset(hidden, gu_slots);
    const gu_sums_gate: x3.View = .{ .buffer = moe_scratch, .offset = gu_sums_off };
    const gu_sums_up: x3.View = .{ .buffer = moe_scratch, .offset = gu_sums_off + slots * inner * 4 };
    if (shared_down_after_rot) |sd| {
        try self.encodeLinearRotOutSplitsNoBarrier(e, sd.lin, .{ .buffer = self.scratch, .offset = sd.sum_off }, sd.out, rows, sd.splits);
    }
    nm.encodeMatmulNoBarrier(e, exp.kind, scratch_v, gate_desc, plan, gu_sums_gate, @intCast(slots), hidden, inner, exp.count, mode, true);
    e.barrier();

    // Wave 6: unweighted clamped SwiGLU + BF16 + down suh Hadamard pre-rotation
    x3_fast.encode.encodeRotSwiGLUPreRotate(
        &self.fast,
        e,
        gu_sums_gate,
        gu_sums_up,
        picks_v,
        picks_v,
        fused_ids,
        gate_desc,
        down_desc,
        scratch_v,
        .{
            .rows = @intCast(slots),
            .k = inner,
            .weighted = 0,
            .experts = exp.count,
            .gateup_experts = exp.count * 2,
            .up_row_off = @intCast(slots),
            .act_quant = 0,
            .limit = limit,
        },
    );

    // Wave 7: routed down NAX matmul
    const dn_sums_off = try x3_fast.sumsOffset(inner, slots);
    const dn_sums: x3.View = .{ .buffer = moe_scratch, .offset = dn_sums_off };
    nm.encodeMatmul(e, exp.kind, scratch_v, down_desc, plan, dn_sums, @intCast(slots), inner, hidden, exp.count, mode, false);

    // Wave 8: fused down rotate_out + weighted sum across picks + optional w.up rotate_in
    self.encodeRoutedCombinePrerot(e, dn_sums, picks, wts, down_desc, up_lin, weighted_out, up_rot_out, rows, hidden, topk, exp.count, write_rot);
}

pub fn encodeRouted(
    self: *const Kernels,
    e: mtl.ComputeEncoder,
    exp: *const RoutedExperts,
    picks: mtl.Buffer,
    wts: mtl.Buffer,
    up_lin: Linear,
    x: Ref,
    weighted_out: Ref,
    moe_scratch: mtl.Buffer,
    rows: u32,
    hidden: u32,
    inner: u32,
    topk: u32,
    limit: f32,
) !void {
    const nm = if (self.nax_moe) |*p| p else return error.Exl3NaxMoeUnavailable;
    const slots: usize = @as(usize, rows) * topk;
    const gu_slots: usize = slots * 2;
    const gu_part = try x3_fast.partialsOffset(hidden, inner, gu_slots);
    const dn_part = try x3_fast.partialsOffset(inner, hidden, slots);
    const tail_off = @max(gu_part, dn_part);
    const routes_bytes = x3_fast.align16(gu_slots * 4);
    const fused_ids: x3.View = .{ .buffer = moe_scratch, .offset = tail_off };
    const fused_sources: x3.View = .{ .buffer = moe_scratch, .offset = tail_off + routes_bytes };
    const plan: x3.View = .{ .buffer = moe_scratch, .offset = tail_off + routes_bytes * 2 };
    const mode = x3_nax_moe.modeFor(rows);

    if (@hasDecl(mtl.ComputeEncoder, "useResource")) e.useResource(exp.backing, mtl.ResourceUsage.read);

    const picks_v: x3.View = .{ .buffer = picks };
    x3_fast.encode.encodeGateUpRoutesNoBarrier(&self.fast, e, picks_v, fused_ids, fused_sources, .{
        .rows = rows,
        .picks = topk,
        .experts = exp.count,
    });
    nm.encodeBucketNoBarrier(e, picks_v, plan, @intCast(slots), exp.count, inner, hidden, mode);
    e.barrier();

    const gate_desc: x3.View = .{ .buffer = exp.desc, .offset = 0 };
    const scratch_v: x3.View = .{ .buffer = moe_scratch, .offset = 0 };
    try x3_fast.encode.encodeIndexedRotateIn(&self.fast, e, .{
        .descriptors = gate_desc,
        .count = @as(usize, exp.count) * 2,
        .k = hidden,
        .n = inner,
    }, .{ .buffer = x.buffer, .offset = x.offset }, scratch_v, .{
        .count = gu_slots,
        .x_stride = hidden,
        .y_stride = inner,
        .input_ids = fused_sources,
        .input_rows = rows,
        .output_rows = gu_slots,
        .routes = .{ .ids = fused_ids, .repeat = 1 },
    });
    try self.encodeRoutedTail(e, exp, picks, wts, up_lin, weighted_out, .{ .buffer = weighted_out.buffer, .offset = weighted_out.offset }, moe_scratch, rows, hidden, inner, topk, limit, false, null);
}

/// Sliced BN=128 SK=1 p32_rot routed MoE prefill, optionally overlapping shared_down into self.scratch.
pub fn encodeRoutedPrefillP32Rot(
    self: *const Kernels,
    e: mtl.ComputeEncoder,
    exp: *const RoutedExperts,
    picks: mtl.Buffer,
    wts: mtl.Buffer,
    x: Ref,
    weighted_out: Ref,
    moe_scratch: mtl.Buffer,
    rows: u32,
    hidden: u32,
    inner: u32,
    topk: u32,
    limit: f32,
    shared_down: ?SharedDownPrefill,
) !bool {
    const nm = if (self.nax_moe) |*p| p else return false;
    if (rows < 256 or hidden % 128 != 0 or inner % 128 != 0) return false;
    const slots: usize = @as(usize, rows) * topk;
    const cap: usize = x3_nax_moe.slice_cap_slots;
    const b_step: u32 = x3_nax_moe.slice_buckets_step;
    const max_b: usize = @as(usize, exp.count) + (slots / 32);
    if (max_b > x3_nax_moe.max_all_buckets) return false;

    const x_rot_plane = cap * hidden * 2;
    const gu_out_plane = cap * inner * 2;
    var cur: usize = 0;
    const x_rot_gate: x3.View = .{ .buffer = moe_scratch, .offset = cur };
    cur += x_rot_plane;
    const x_rot_up: x3.View = .{ .buffer = moe_scratch, .offset = cur };
    cur += x_rot_plane;
    const gate_out: x3.View = .{ .buffer = moe_scratch, .offset = cur };
    cur += gu_out_plane;
    const up_out: x3.View = .{ .buffer = moe_scratch, .offset = cur };
    cur += gu_out_plane;
    const eout: x3.View = .{ .buffer = moe_scratch, .offset = cur };
    cur += align256(slots * hidden * 2);
    const all_buckets: x3.View = .{ .buffer = moe_scratch, .offset = cur };
    cur += align256(x3_nax_moe.max_all_buckets * 16);
    const all_pairs: x3.View = .{ .buffer = moe_scratch, .offset = cur };
    cur += align256(slots * 4);
    const total_buckets: x3.View = .{ .buffer = moe_scratch, .offset = cur };
    cur += 256;
    const slice_buckets: x3.View = .{ .buffer = moe_scratch, .offset = cur };
    cur += align256(@as(usize, b_step) * 16);
    const local_pairs: x3.View = .{ .buffer = moe_scratch, .offset = cur };
    cur += align256(cap * 4);
    const slice_picks: x3.View = .{ .buffer = moe_scratch, .offset = cur };
    cur += align256(cap * 4);
    const slice_wts: x3.View = .{ .buffer = moe_scratch, .offset = cur };
    cur += align256(cap * 4);
    const slice_rows: x3.View = .{ .buffer = moe_scratch, .offset = cur };
    cur += align256(cap * 4);
    const ind: x3.View = .{ .buffer = moe_scratch, .offset = cur };
    cur += 256;
    if (cur > moe_scratch.length()) return false;

    if (@hasDecl(mtl.ComputeEncoder, "useResource")) e.useResource(exp.backing, mtl.ResourceUsage.read);

    const picks_v: x3.View = .{ .buffer = picks };
    const wts_v: x3.View = .{ .buffer = wts };
    const x_v: x3.View = .{ .buffer = x.buffer, .offset = x.offset };
    const gate_desc: x3.View = .{ .buffer = exp.desc, .offset = 0 };
    const down_desc: x3.View = .{ .buffer = exp.desc, .offset = @as(usize, exp.count) * 2 * @sizeOf(x3.ExpertDescriptor) };

    if (shared_down) |sd| {
        try self.nax.?.encodeDeqNoBarrier(e, sd.lin.m, sd.kind, .{ .buffer = self.scratch, .offset = 0 });
    }
    nm.encodeBucketAll(e, picks_v, all_buckets, all_pairs, total_buckets, @intCast(slots), exp.count);

    const n_slices: u32 = @intCast((max_b + b_step - 1) / b_step);
    for (0..n_slices) |si| {
        if (si == 0) {
            if (shared_down) |sd| {
                self.nax.?.encodeBfGemmNoBarrier(
                    e,
                    sd.lin.m,
                    .{ .buffer = sd.x.buffer, .offset = sd.x.offset },
                    .{ .buffer = self.scratch, .offset = 0 },
                    .{ .buffer = sd.y.buffer, .offset = sd.y.offset },
                    rows,
                    false,
                );
            }
        }
        nm.encodeSlicePrep(
            e,
            all_buckets,
            all_pairs,
            total_buckets,
            wts_v,
            slice_buckets,
            local_pairs,
            slice_picks,
            slice_wts,
            slice_rows,
            ind,
            .{
                .slice_idx = @intCast(si),
                .b_step = b_step,
                .cap_slots = @intCast(cap),
                .topk = topk,
                .num_experts = exp.count,
                .n_gu_tiles = inner / 128,
                .n_dn_tiles = hidden / 128,
                .hidden = hidden,
                .expert_width = inner,
            },
        );
        nm.encodeRotInGu(e, x_v, gate_desc, slice_rows, slice_picks, x_rot_gate, x_rot_up, ind, .{
            .cap_slots = @intCast(cap),
            .hidden = hidden,
            .num_experts = exp.count,
        });
        nm.encodeP32RotSlice(
            e,
            exp.kind,
            x_rot_gate,
            gate_desc,
            slice_buckets,
            local_pairs,
            gate_out,
            .{ .buffer = ind.buffer, .offset = ind.offset + 16 },
            .{
                .slots = @intCast(cap),
                .k = hidden,
                .n = inner,
                .num_experts = exp.count,
                .scatter_out = 0,
            },
        );
        // Exact Hy4 unweighted clamped SwiGLU + down rotate_in (reuses x_rot_gate as x_rot_down).
        const sw_args: MoeSwigluBfArgs = .{
            .cap_slots = @intCast(cap),
            .expert_width = inner,
            .num_experts = exp.count,
            .limit = limit,
        };
        e.setPipeline(self.moe_swiglu_prerot_bf);
        x3.bind(e, gate_out, 0);
        x3.bind(e, up_out, 1);
        x3.bind(e, slice_picks, 2);
        x3.bind(e, down_desc, 3);
        x3.bind(e, x_rot_gate, 4);
        e.setValue(sw_args, 5);
        e.dispatchIndirect(ind.buffer, ind.offset + 32, mtl.Size.of(128, 1, 1));
        e.barrier();

        nm.encodeP32RotSlice(
            e,
            exp.kind,
            x_rot_gate,
            down_desc,
            slice_buckets,
            local_pairs,
            eout,
            .{ .buffer = ind.buffer, .offset = ind.offset + 48 },
            .{
                .slots = @intCast(cap),
                .k = inner,
                .n = hidden,
                .num_experts = exp.count,
                .scatter_out = 1,
            },
        );
    }

    const comb: EoutCombineArgs = .{ .rows = rows, .width = hidden, .picks = topk };
    e.setPipeline(self.eout_combine);
    x3.bind(e, eout, 0);
    e.setBuffer(wts, 0, 1);
    e.setBuffer(weighted_out.buffer, weighted_out.offset, 2);
    e.setValue(comb, 3);
    e.dispatchThreads(mtl.Size.of(hidden, rows, 1), mtl.Size.of(128, 1, 1));
    e.barrier();
    return true;
}
