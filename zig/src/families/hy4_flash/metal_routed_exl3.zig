//! EXL3 Metal 4 NAX routed MoE forward pass for Hy4-flash.
const std = @import("std");
const mtl = @import("metal");
const route = @import("../../core/moe_route.zig");
const dense = @import("metal_dense.zig");
const ihc = @import("ihc.zig");
const exl3_metal = @import("exl3_metal.zig");
const x3 = @import("../../core/exl3_projection.zig");
const x3_fast = @import("../../core/exl3_fast.zig");
const x3_nax = @import("../../core/exl3_nax.zig");
const x3_nax_moe = @import("../../core/exl3_nax_moe.zig");
const routed = @import("metal_routed.zig");

const Ref = dense.Ref;
const Layer = routed.Layer;
const Scratch = routed.Scratch;
const Kernels = routed.Kernels;

pub fn forward(
    self: *const Kernels,
    shared: *const dense.Kernels,
    e: mtl.ComputeEncoder,
    w: *const Layer,
    d: *const dense.Scratch,
    s: *const Scratch,
    x: Ref,
    out: Ref,
    seam: dense.Kernels.Seam,
    merge: ihc.Shape,
    rows: u32,
    inner: u32,
) !void {
    const xk = if (shared.exl3) |*p| p else return error.Hy4ExpertKernelsMissing;
    const ms = s.exl3_scratch orelse return error.ShortHy4Scratch;
    const mat = &w.expert_weights.exl3;
    const nm = if (xk.nax_moe) |*p| p else return error.Exl3NaxMoeUnavailable;
    var shape = w.size;
    shape.rows = rows;
    shape.pairs = rows * s.picks;
    if (@hasDecl(mtl.ComputeEncoder, "useResource")) e.useResource(mat.backing, mtl.ResourceUsage.read);

    const wave1_items = [_]exl3_metal.WaveItem{
        .{ .lin = w.down.exl3, .x = d.normalized, .y = s.latent },
        .{ .lin = w.shared_gate.exl3, .x = d.normalized, .y = d.gate },
        .{ .lin = w.shared_up.exl3, .x = d.normalized, .y = d.up },
    };

    // 10-wave overlapped NAX decode: w.down, shared expert, router, routed MoE, and fused combine+prerot -> w.up.
    if (rows < 256) {
        if (xk.planNaxWave(3, &wave1_items, rows)) |plan1| {
            const sd_lin = w.shared_down.exl3;
            const up_lin = w.up.exl3;
            if (xk.nax_map.get(exl3_metal.trellisKey(sd_lin.m))) |sd_entry| {
                if (xk.nax_map.get(exl3_metal.trellisKey(up_lin.m))) |up_entry| {
                    const align256 = struct {
                        fn f(v: usize) usize {
                            return (v + 255) & ~@as(usize, 255);
                        }
                    }.f;
                    const sd_splits = exl3_metal.Kernels.naxSplits(sd_lin, rows);
                    const up_splits = exl3_metal.Kernels.naxSplits(up_lin, rows);
                    const sd_rot_off = plan1.used_bytes;
                    const sd_rot_bytes = align256(std.math.mul(usize, rows, sd_lin.m.k * 2) catch std.math.maxInt(usize));
                    const sd_sum_off = std.math.add(usize, sd_rot_off, sd_rot_bytes) catch std.math.maxInt(usize);
                    const sd_sum_bytes = align256(std.math.mul(usize, @as(usize, rows) * sd_splits, sd_lin.m.n * 4) catch std.math.maxInt(usize));
                    const sd_end = std.math.add(usize, sd_sum_off, sd_sum_bytes) catch std.math.maxInt(usize);
                    const up_rot_bytes = align256(std.math.mul(usize, rows, up_lin.m.k * 2) catch std.math.maxInt(usize));
                    const up_sum_bytes = align256(std.math.mul(usize, @as(usize, rows) * up_splits, up_lin.m.n * 4) catch std.math.maxInt(usize));
                    const up_end = std.math.add(usize, up_rot_bytes, up_sum_bytes) catch std.math.maxInt(usize);
                    if (sd_end <= xk.scratch.length() and up_end <= xk.scratch.length()) {
                        const slots: usize = @as(usize, rows) * s.picks;
                        const gu_slots: usize = slots * 2;
                        const gu_part = try x3_fast.partialsOffset(shape.width, shape.inner, gu_slots);
                        const dn_part = try x3_fast.partialsOffset(shape.inner, shape.width, slots);
                        const tail_off = @max(gu_part, dn_part);
                        const routes_bytes = x3_fast.align16(gu_slots * 4);
                        const fused_ids: x3.View = .{ .buffer = ms, .offset = tail_off };
                        const fused_sources: x3.View = .{ .buffer = ms, .offset = tail_off + routes_bytes };
                        const plan: x3.View = .{ .buffer = ms, .offset = tail_off + routes_bytes * 2 };
                        const mode = x3_nax_moe.modeFor(rows);
                        const picks_v: x3.View = .{ .buffer = s.select.pick.buf };
                        const gate_desc: x3.View = .{ .buffer = mat.desc, .offset = 0 };
                        const scratch_v: x3.View = .{ .buffer = ms, .offset = 0 };

                        // Wave 1: w.down + shared_gate + shared_up rotate_in + router logits
                        try xk.encodeWaveRotInNoBarrier(e, 3, &plan1, rows);
                        route.logits(e, self.logits, self.shape, dense.Kernels.dref(d.normalized), w.router, s.logits, rows);
                        e.barrier();

                        // Wave 2: w.down + shared_gate + shared_up NAX matmuls + router select
                        xk.encodeWaveMatmulNoBarrier(e, 3, &plan1, rows);
                        self.encodeSelect(e, w, s, rows);
                        e.barrier();

                        // Wave 3: w.down rot_out + shared swiglu_prerot + gateup_routes + bucket
                        try xk.encodeLinearRotOutNoBarrier(e, w.down.exl3, .{ .buffer = xk.scratch, .offset = plan1.sum_off[0] }, s.latent, rows);
                        xk.encodeSwigluPrerotNoBarrier(
                            e,
                            w.shared_gate.exl3,
                            w.shared_up.exl3,
                            sd_lin,
                            .{ .buffer = xk.scratch, .offset = plan1.sum_off[1] },
                            .{ .buffer = xk.scratch, .offset = plan1.sum_off[2] },
                            .{ .buffer = xk.scratch, .offset = sd_rot_off },
                            rows,
                        );
                        x3_fast.encode.encodeGateUpRoutesNoBarrier(&xk.fast, e, picks_v, fused_ids, fused_sources, .{
                            .rows = rows,
                            .picks = s.picks,
                            .experts = mat.count,
                        });
                        nm.encodeBucketNoBarrier(e, picks_v, plan, @intCast(slots), mat.count, shape.inner, shape.width, mode);
                        e.barrier();

                        // Wave 4: shared_down NAX matmul (xk.scratch) + routed indexed_rot_in (moe_scratch)
                        xk.nax.?.encodeMatmulSplitsNoBarrier(
                            e,
                            sd_lin.m,
                            sd_entry.kind,
                            sd_entry.buf,
                            sd_entry.off,
                            .{ .buffer = xk.scratch, .offset = sd_rot_off },
                            .{ .buffer = xk.scratch, .offset = sd_sum_off },
                            rows,
                            sd_splits,
                        );
                        try x3_fast.encode.encodeIndexedRotateInNoBarrier(&xk.fast, e, .{
                            .descriptors = gate_desc,
                            .count = @as(usize, mat.count) * 2,
                            .k = shape.width,
                            .n = shape.inner,
                        }, .{ .buffer = s.latent.buffer, .offset = s.latent.offset }, scratch_v, .{
                            .count = gu_slots,
                            .x_stride = shape.width,
                            .y_stride = shape.inner,
                            .input_ids = fused_sources,
                            .input_rows = rows,
                            .output_rows = gu_slots,
                            .routes = .{ .ids = fused_ids, .repeat = 1 },
                        });
                        e.barrier();

                        // Waves 5-8: overlap shared_down rot_out with routed MoE and combine+prerot(w.up).
                        const up_rot_v: x3.View = .{ .buffer = xk.scratch, .offset = 0 };
                        try xk.encodeRoutedTail(
                            e,
                            mat,
                            s.select.pick.buf,
                            s.select.wts.buf,
                            up_lin,
                            s.weighted,
                            up_rot_v,
                            ms,
                            rows,
                            shape.width,
                            shape.inner,
                            s.picks,
                            shape.swiglu_limit,
                            true,
                            .{ .lin = sd_lin, .entry = sd_entry, .rot_off = sd_rot_off, .sum_off = sd_sum_off, .splits = sd_splits, .out = s.shared },
                        );

                        // Wave 9: w.up NAX matmul (grid Split-K)
                        const up_sum_v: x3.View = .{ .buffer = xk.scratch, .offset = up_rot_bytes };
                        xk.nax.?.encodeMatmulSplitsNoBarrier(e, up_lin.m, up_entry.kind, up_entry.buf, up_entry.off, up_rot_v, up_sum_v, rows, up_splits);
                        e.barrier();

                        // Wave 10: w.up 4-warp rotate_out (+ Split-K reduce)
                        try xk.encodeLinearRotOutSplitsNoBarrier(e, up_lin, up_sum_v, s.routed, rows, up_splits);
                        e.barrier();
                        try shared.tailTo(e, s.routed, s.shared, w.output_norm, merge.eps, x, out, d, merge, seam);
                        return;
                    }
                }
            }
        }
    }

    // Prefill / fallback path: concurrent deq/bf_gemm waves, overlapped shared_down + routed MoE, fused combine.
    route.logits(e, self.logits, self.shape, dense.Kernels.dref(d.normalized), w.router, s.logits, rows);
    try xk.encodeWave(e, &wave1_items, rows);
    self.encodeSelect(e, w, s, rows);
    try shared.dense.swiglu(e, dense.Kernels.dref(d.gate), dense.Kernels.dref(d.up), dense.Kernels.dref(d.inner), .{
        .rows = rows,
        .width = inner,
        .gate_stride = inner,
        .up_stride = inner,
        .y_stride = inner,
    });
    e.barrier();

    const sd_lin = w.shared_down.exl3;
    var overlapped_prefill = false;
    if (rows >= 256) {
        if (xk.nax) |*np| {
            if (sd_lin.m.k % 128 == 0 and sd_lin.m.n % 128 == 0) {
                if (x3_nax.FastKind.from(sd_lin.m.codebook, sd_lin.m.width.halves)) |sd_kind| {
                    const need = std.math.mul(usize, sd_lin.m.n, sd_lin.m.k * 2) catch std.math.maxInt(usize);
                    if (need <= xk.scratch.length()) {
                        if (try xk.encodeRoutedPrefillP32Rot(
                            e,
                            mat,
                            s.select.pick.buf,
                            s.select.wts.buf,
                            s.latent,
                            s.weighted,
                            ms,
                            rows,
                            shape.width,
                            shape.inner,
                            s.picks,
                            shape.swiglu_limit,
                            .{ .lin = sd_lin, .kind = sd_kind, .x = d.inner, .y = s.shared },
                        )) {
                            overlapped_prefill = true;
                        } else {
                            const slots: usize = @as(usize, rows) * s.picks;
                            const gu_slots: usize = slots * 2;
                            const gu_part = try x3_fast.partialsOffset(shape.width, shape.inner, gu_slots);
                            const dn_part = try x3_fast.partialsOffset(shape.inner, shape.width, slots);
                            const tail_off = @max(gu_part, dn_part);
                            const routes_bytes = x3_fast.align16(gu_slots * 4);
                            const fused_ids: x3.View = .{ .buffer = ms, .offset = tail_off };
                            const fused_sources: x3.View = .{ .buffer = ms, .offset = tail_off + routes_bytes };
                            const plan: x3.View = .{ .buffer = ms, .offset = tail_off + routes_bytes * 2 };
                            const mode = x3_nax_moe.modeFor(rows);
                            const picks_v: x3.View = .{ .buffer = s.select.pick.buf };
                            const gate_desc: x3.View = .{ .buffer = mat.desc, .offset = 0 };
                            const scratch_v: x3.View = .{ .buffer = ms, .offset = 0 };
                            const sv: x3.View = .{ .buffer = xk.scratch, .offset = 0 };

                            try np.encodeDeqNoBarrier(e, sd_lin.m, sd_kind, sv);
                            x3_fast.encode.encodeGateUpRoutesNoBarrier(&xk.fast, e, picks_v, fused_ids, fused_sources, .{
                                .rows = rows,
                                .picks = s.picks,
                                .experts = mat.count,
                            });
                            nm.encodeBucketNoBarrier(e, picks_v, plan, @intCast(slots), mat.count, shape.inner, shape.width, mode);
                            e.barrier();

                            np.encodeBfGemmNoBarrier(e, sd_lin.m, .{ .buffer = d.inner.buffer, .offset = d.inner.offset }, sv, .{ .buffer = s.shared.buffer, .offset = s.shared.offset }, rows, false);
                            try x3_fast.encode.encodeIndexedRotateInNoBarrier(&xk.fast, e, .{
                                .descriptors = gate_desc,
                                .count = @as(usize, mat.count) * 2,
                                .k = shape.width,
                                .n = shape.inner,
                            }, .{ .buffer = s.latent.buffer, .offset = s.latent.offset }, scratch_v, .{
                                .count = gu_slots,
                                .x_stride = shape.width,
                                .y_stride = shape.inner,
                                .input_ids = fused_sources,
                                .input_rows = rows,
                                .output_rows = gu_slots,
                                .routes = .{ .ids = fused_ids, .repeat = 1 },
                            });
                            e.barrier();

                            try xk.encodeRoutedTail(e, mat, s.select.pick.buf, s.select.wts.buf, w.up.exl3, s.weighted, .{ .buffer = s.weighted.buffer, .offset = s.weighted.offset }, ms, rows, shape.width, shape.inner, s.picks, shape.swiglu_limit, false, null);
                            overlapped_prefill = true;
                        }
                    }
                }
            }
        }
    }
    if (!overlapped_prefill) {
        try xk.encodeLinear(e, sd_lin, d.inner, s.shared, rows);
        try xk.encodeRouted(e, mat, s.select.pick.buf, s.select.wts.buf, w.up.exl3, s.latent, s.weighted, ms, rows, shape.width, shape.inner, s.picks, shape.swiglu_limit);
    }
    try xk.encodeLinear(e, w.up.exl3, s.weighted, s.routed, rows);
    try shared.tailTo(e, s.routed, s.shared, w.output_norm, merge.eps, x, out, d, merge, seam);
}
