//! DFly2 draft H128-Q3 lm_head builder and fused correction encoders for Hy4-flash.
const std = @import("std");
const mtl = @import("metal");
const dense = @import("metal_dense.zig");
const x3 = @import("../../core/exl3_projection.zig");
const xm = @import("exl3_metal.zig");

const Ref = xm.Ref;
const Linear = xm.Linear;
const DraftHeadQ3 = xm.DraftHeadQ3;
const Kernels = xm.Kernels;
const align256 = xm.align256;
const trellisKey = xm.trellisKey;
const naxSplits = Kernels.naxSplits;

const DraftHeadArgs = extern struct {
    n: u32,
    k: u32,
    out_col: u32,
    pad0: u32 = 0,
};

const DraftCorrectNormRotArgs = extern struct {
    hidden: u32,
    su0_signs: u32,
    su1_signs: u32,
    eps: f32,
};

const DraftDownAddRotArgs = extern struct {
    k: u32,
    splits: u32,
    sv_signs: u32,
    has_bias: u32,
};

/// Startup build of an SLC-resident H128 Q3 draft lm_head (target verify keeps full precision).
pub fn buildDraftHeadQ3(self: *const Kernels, device: mtl.Device, queue: mtl.Queue, vocab: dense.Linear) !?DraftHeadQ3 {
    const enabled = @import("sys").environment.read(bool, "TF_HY4_DRAFT_HEAD_Q3", true) catch true;
    if (!enabled) return null;
    const n: u32 = switch (vocab) {
        .exl3 => |xl| xl.n_logical,
        .bf16 => |b| b.n,
        else => return null,
    };
    const k: u32 = switch (vocab) {
        .exl3 => |xl| @intCast(xl.m.k),
        .bf16 => |b| b.k,
        else => return null,
    };
    if (k != 3072 or n == 0) return null;

    const n_tgs: u32 = (n + 31) / 32;
    const codes_bytes: usize = @as(usize, n) * (k / 1024) * 96 * 4;
    const scales_bytes: usize = @as(usize, n) * (k / 128) * 2;
    const codes = try device.buffer(codes_bytes, mtl.ResourceOptions.private);
    errdefer codes.deinit();
    const scales = try device.buffer(scales_bytes, mtl.ResourceOptions.private);
    errdefer scales.deinit();
    const x_rot = try device.buffer(@as(usize, k) * 2, mtl.ResourceOptions.private);
    errdefer x_rot.deinit();
    const part_val = try device.buffer(@as(usize, n_tgs) * 4, mtl.ResourceOptions.private);
    errdefer part_val.deinit();
    const part_idx = try device.buffer(@as(usize, n_tgs) * 4, mtl.ResourceOptions.private);
    errdefer part_idx.deinit();

    const t0 = mtl.clock.seconds();
    switch (vocab) {
        .exl3 => |xl| {
            const np = if (self.nax) |*p| p else return null;
            const ent = self.nax_map.get(trellisKey(xl.m)) orelse return null;
            const w_eff = try device.buffer(@as(usize, xl.m.n) * k * 2, mtl.ResourceOptions.private);
            defer w_eff.deinit();
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            try np.encodeDeqNoBarrier(e, xl.m, ent.kind, .{ .buffer = w_eff, .offset = 0 });
            e.barrier();
            e.setPipeline(self.draft_head_quant_q3);
            e.setBuffer(w_eff, 0, 0);
            e.setBuffer(codes, 0, 1);
            e.setBuffer(scales, 0, 2);
            e.setValue(DraftHeadArgs{ .n = n, .k = k, .out_col = 0 }, 3);
            e.dispatchGroups(mtl.Size.of(k / 1024, n, 1), mtl.Size.of(256, 1, 1));
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return null;
        },
        .bf16 => |b| {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(self.draft_head_quant_q3);
            e.setBuffer(b.w, 0, 0);
            e.setBuffer(codes, 0, 1);
            e.setBuffer(scales, 0, 2);
            e.setValue(DraftHeadArgs{ .n = n, .k = k, .out_col = 0 }, 3);
            e.dispatchGroups(mtl.Size.of(k / 1024, n, 1), mtl.Size.of(256, 1, 1));
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return null;
        },
        else => return null,
    }
    const dt_ms = (mtl.clock.seconds() - t0) * 1000.0;
    const mib = @as(f64, @floatFromInt(codes_bytes + scales_bytes)) / (1024.0 * 1024.0);
    std.log.info("hy4 exl3 metal: built SLC-resident draft H128-Q3 lm_head ({d:.1} MiB in {d:.1} ms)", .{ mib, dt_ms });
    return .{
        .codes = codes,
        .scales = scales,
        .x_rot = x_rot,
        .part_val = part_val,
        .part_idx = part_idx,
        .n = n,
        .k = k,
        .n_tgs = n_tgs,
    };
}

/// Fused DFly2 1-row hidden correction, Q3 draft lm_head, and argmax into out_tokens[out_col].
pub fn encodeDraftCorrectionAndPick(
    self: *const Kernels,
    e: mtl.ComputeEncoder,
    draft_row: Ref,
    embed_row: Ref,
    gain_hidden: mtl.Buffer,
    gain_embed: mtl.Buffer,
    eps: f32,
    gate: Linear,
    up: Linear,
    down: Linear,
    head_q3: *const DraftHeadQ3,
    out_tokens: Ref,
    out_col: u32,
    gate_tmp: Ref,
    up_tmp: Ref,
) bool {
    const np = if (self.nax) |*p| p else return false;
    const h = head_q3.k;
    if (gate.m.k != h * 2 or up.m.k != h * 2 or down.m.n != h or down.m.n != down.n_logical) return false;
    if (gate.m.n != gate.n_logical or up.m.n != up.n_logical or gate.m.n != up.m.n or down.m.k != gate.m.n) return false;
    const gu = self.planNaxWave(2, &.{ .{ .lin = gate, .x = draft_row, .y = gate_tmp }, .{ .lin = up, .x = draft_row, .y = up_tmp } }, 1) orelse return false;
    const dn_entry = self.nax_map.get(trellisKey(down.m)) orelse return false;
    const splits = naxSplits(down, 1);
    const d_rot_off = gu.used_bytes;
    const d_rot_bytes = align256(down.m.k * 2);
    const d_sum_off = std.math.add(usize, d_rot_off, d_rot_bytes) catch return false;
    const d_sum_bytes = align256(@as(usize, splits) * down.m.n * 4);
    const total = std.math.add(usize, d_sum_off, d_sum_bytes) catch return false;
    if (total > self.scratch.length()) return false;

    // Wave 1: fused RMSNorm(draft) + RMSNorm(embed) + correction gate/up rotate_in
    const cn_args: DraftCorrectNormRotArgs = .{
        .hidden = h,
        .su0_signs = @intFromBool(gate.m.suh_format == .packed_signs),
        .su1_signs = @intFromBool(up.m.suh_format == .packed_signs),
        .eps = eps,
    };
    e.setPipeline(self.draft_correct_norm_rot_in);
    e.setBuffer(draft_row.buffer, draft_row.offset, 0);
    e.setBuffer(embed_row.buffer, embed_row.offset, 1);
    e.setBuffer(gain_hidden, 0, 2);
    e.setBuffer(gain_embed, 0, 3);
    x3.bind(e, gate.m.suh, 4);
    x3.bind(e, up.m.suh, 5);
    e.setBuffer(self.scratch, gu.rot_off[0], 6);
    e.setBuffer(self.scratch, gu.rot_off[1], 7);
    e.setValue(cn_args, 8);
    e.dispatchGroups(mtl.Size.of(2, 1, 1), mtl.Size.of(256, 1, 1));
    e.barrier();

    // Wave 2: correction gate + up NAX matmul
    self.encodeWaveMatmulNoBarrier(e, 2, &gu, 1);
    e.barrier();

    // Wave 3: fused SwiGLU + down rotate_in
    const d_rot: x3.View = .{ .buffer = self.scratch, .offset = d_rot_off };
    self.encodeSwigluPrerotNoBarrier(
        e,
        gate,
        up,
        down,
        .{ .buffer = self.scratch, .offset = gu.sum_off[0] },
        .{ .buffer = self.scratch, .offset = gu.sum_off[1] },
        d_rot,
        1,
    );
    e.barrier();

    // Wave 4: correction down NAX matmul (grid Split-K)
    const d_sum: x3.View = .{ .buffer = self.scratch, .offset = d_sum_off };
    np.encodeMatmulSplitsNoBarrier(e, down.m, dn_entry.kind, dn_entry.buf, dn_entry.off, d_rot, d_sum, 1, splits);
    e.barrier();

    // Wave 5: fused down Split-K reduce + rotate_out + residual add + Hadamard-128 x_rot
    const dn_bias = down.m.bias orelse down.m.svh;
    const da_args: DraftDownAddRotArgs = .{
        .k = h,
        .splits = splits,
        .sv_signs = @intFromBool(down.m.svh_format == .packed_signs),
        .has_bias = @intFromBool(down.m.bias != null),
    };
    e.setPipeline(self.draft_down_add_rot_x);
    x3.bind(e, d_sum, 0);
    x3.bind(e, down.m.svh, 1);
    x3.bind(e, dn_bias, 2);
    e.setBuffer(draft_row.buffer, draft_row.offset, 3);
    e.setBuffer(head_q3.x_rot, 0, 4);
    e.setValue(da_args, 5);
    e.dispatchGroups(mtl.Size.of(h / 128, 1, 1), mtl.Size.of(32, 1, 1));
    e.barrier();

    // Wave 6: SLC-resident Q3 draft lm_head GEMV + TG argmax
    e.setPipeline(self.draft_head_argmax_q3);
    e.setBuffer(head_q3.x_rot, 0, 0);
    e.setBuffer(head_q3.codes, 0, 1);
    e.setBuffer(head_q3.scales, 0, 2);
    e.setBuffer(head_q3.part_val, 0, 3);
    e.setBuffer(head_q3.part_idx, 0, 4);
    e.setValue(DraftHeadArgs{ .n = head_q3.n, .k = h, .out_col = out_col }, 5);
    e.dispatchGroups(mtl.Size.of(head_q3.n_tgs, 1, 1), mtl.Size.of(256, 1, 1));
    e.barrier();

    // Wave 7: 1-TG argmax reduction directly into out_tokens[out_col]
    e.setPipeline(self.draft_argmax_reduce);
    e.setBuffer(head_q3.part_val, 0, 0);
    e.setBuffer(head_q3.part_idx, 0, 1);
    e.setBuffer(out_tokens.buffer, out_tokens.offset, 2);
    e.setValue(DraftHeadArgs{ .n = head_q3.n_tgs, .k = h, .out_col = out_col }, 3);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    e.barrier();
    return true;
}

/// Fallback fused add + Hadamard-128 x_rot + Q3 draft lm_head + argmax (when correction MLP is not EXL3).
pub fn encodeDraftAddAndPick(
    self: *const Kernels,
    e: mtl.ComputeEncoder,
    draft_row: Ref,
    delta_row: Ref,
    head_q3: *const DraftHeadQ3,
    out_tokens: Ref,
    out_col: u32,
) void {
    const h = head_q3.k;
    e.setPipeline(self.draft_add_rot_x);
    e.setBuffer(draft_row.buffer, draft_row.offset, 0);
    e.setBuffer(delta_row.buffer, delta_row.offset, 1);
    e.setBuffer(head_q3.x_rot, 0, 2);
    e.setValue(DraftHeadArgs{ .n = head_q3.n, .k = h, .out_col = out_col }, 3);
    e.dispatchGroups(mtl.Size.of(h / 128, 1, 1), mtl.Size.of(32, 1, 1));
    e.barrier();

    e.setPipeline(self.draft_head_argmax_q3);
    e.setBuffer(head_q3.x_rot, 0, 0);
    e.setBuffer(head_q3.codes, 0, 1);
    e.setBuffer(head_q3.scales, 0, 2);
    e.setBuffer(head_q3.part_val, 0, 3);
    e.setBuffer(head_q3.part_idx, 0, 4);
    e.setValue(DraftHeadArgs{ .n = head_q3.n, .k = h, .out_col = out_col }, 5);
    e.dispatchGroups(mtl.Size.of(head_q3.n_tgs, 1, 1), mtl.Size.of(256, 1, 1));
    e.barrier();

    e.setPipeline(self.draft_argmax_reduce);
    e.setBuffer(head_q3.part_val, 0, 0);
    e.setBuffer(head_q3.part_idx, 0, 1);
    e.setBuffer(out_tokens.buffer, out_tokens.offset, 2);
    e.setValue(DraftHeadArgs{ .n = head_q3.n_tgs, .k = h, .out_col = out_col }, 3);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    e.barrier();
}
