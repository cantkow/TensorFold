//! Fused epilogues, wave planner, MLP, and linear EXL3 Metal encoders for Hy4-flash.
const std = @import("std");
const mtl = @import("metal");
const x3 = @import("../../core/exl3_projection.zig");
const x3_fast = @import("../../core/exl3_fast.zig");
const x3_nax = @import("../../core/exl3_nax.zig");
const xm = @import("exl3_metal.zig");

const Ref = xm.Ref;
const Linear = xm.Linear;
const WaveItem = xm.WaveItem;
const WavePlan = xm.WavePlan;
const PreNorm = xm.PreNorm;
const Kernels = xm.Kernels;
const align256 = xm.align256;
const trellisKey = xm.trellisKey;
const naxSplits = Kernels.naxSplits;

const NormRotInArgs = extern struct {
    rows: u32,
    dim: u32,
    su0_signs: u32,
    su1_signs: u32,
    has_second: u32,
    write_norm: u32,
    eps: f32,
    pad0: u32 = 0,
};

const SwigluPrerotArgs = extern struct {
    rows: u32,
    n: u32,
    g_sv_signs: u32,
    u_sv_signs: u32,
    g_has_bias: u32,
    u_has_bias: u32,
    d_su_signs: u32,
    pad0: u32 = 0,
};

const QaNormRotInArgs = extern struct {
    rows: u32,
    dim: u32,
    splits: u32,
    qa_sv_signs: u32,
    qa_has_bias: u32,
    su0_signs: u32,
    su1_signs: u32,
    has_second: u32,
    write_norm: u32,
    eps: f32,
};

const KvaCacheArgs = extern struct {
    rows: u32,
    n_padded: u32,
    splits: u32,
    sv_signs: u32,
    has_bias: u32,
    capacity: u32,
    eps: f32,
    pad0: u32 = 0,
};

pub fn encodeSwigluPrerotNoBarrier(
    self: *const Kernels,
    e: mtl.ComputeEncoder,
    gate: Linear,
    up: Linear,
    down: Linear,
    gs: x3.View,
    us: x3.View,
    drot: x3.View,
    rows: u32,
) void {
    const gb = gate.m.bias orelse gate.m.svh;
    const ub = up.m.bias orelse up.m.svh;
    const args: SwigluPrerotArgs = .{
        .rows = rows,
        .n = @intCast(gate.m.n),
        .g_sv_signs = @intFromBool(gate.m.svh_format == .packed_signs),
        .u_sv_signs = @intFromBool(up.m.svh_format == .packed_signs),
        .g_has_bias = @intFromBool(gate.m.bias != null),
        .u_has_bias = @intFromBool(up.m.bias != null),
        .d_su_signs = @intFromBool(down.m.suh_format == .packed_signs),
    };
    e.setPipeline(self.swiglu_prerot);
    x3.bind(e, gs, 0);
    x3.bind(e, us, 1);
    x3.bind(e, gate.m.svh, 2);
    x3.bind(e, up.m.svh, 3);
    x3.bind(e, gb, 4);
    x3.bind(e, ub, 5);
    x3.bind(e, down.m.suh, 6);
    x3.bind(e, drot, 7);
    e.setValue(args, 8);
    const width: usize = (gate.m.n / 128 + 3) / 4;
    e.dispatchGroups(mtl.Size.of(width, rows, 1), mtl.Size.of(128, 1, 1));
}

pub fn encodeNormRotInNoBarrier(
    self: *const Kernels,
    e: mtl.ComputeEncoder,
    x: Ref,
    gain: mtl.Buffer,
    eps: f32,
    norm_out: Ref,
    m0: x3.Matrix,
    rot0: x3.View,
    m1: ?x3.Matrix,
    rot1: x3.View,
    rows: u32,
    write_norm: bool,
) void {
    const su1 = if (m1) |sec| sec.suh else m0.suh;
    const args: NormRotInArgs = .{
        .rows = rows,
        .dim = @intCast(m0.k),
        .su0_signs = @intFromBool(m0.suh_format == .packed_signs),
        .su1_signs = if (m1) |sec| @intFromBool(sec.suh_format == .packed_signs) else 0,
        .has_second = @intFromBool(m1 != null),
        .write_norm = @intFromBool(write_norm),
        .eps = eps,
    };
    e.setPipeline(self.norm_rot_in);
    e.setBuffer(x.buffer, x.offset, 0);
    e.setBuffer(gain, 0, 1);
    e.setBuffer(norm_out.buffer, norm_out.offset, 2);
    x3.bind(e, m0.suh, 3);
    x3.bind(e, rot0, 4);
    x3.bind(e, su1, 5);
    x3.bind(e, rot1, 6);
    e.setValue(args, 7);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

/// Fused q_a Split-K reduce + rotate_out + RMSNorm + q_b (+ optional ix.query) rotate_in (eliminates Wave A4).
pub fn encodeQaNormRotInNoBarrier(
    self: *const Kernels,
    e: mtl.ComputeEncoder,
    qa_lin: Linear,
    qa_sums: x3.View,
    qa_splits: u32,
    gain: mtl.Buffer,
    eps: f32,
    norm_out: Ref,
    m0: x3.Matrix,
    rot0: x3.View,
    m1: ?x3.Matrix,
    rot1: x3.View,
    rows: u32,
    write_norm: bool,
) void {
    const qa_bias = qa_lin.m.bias orelse qa_lin.m.svh;
    const su1 = if (m1) |sec| sec.suh else m0.suh;
    const args: QaNormRotInArgs = .{
        .rows = rows,
        .dim = @intCast(m0.k),
        .splits = qa_splits,
        .qa_sv_signs = @intFromBool(qa_lin.m.svh_format == .packed_signs),
        .qa_has_bias = @intFromBool(qa_lin.m.bias != null),
        .su0_signs = @intFromBool(m0.suh_format == .packed_signs),
        .su1_signs = if (m1) |sec| @intFromBool(sec.suh_format == .packed_signs) else 0,
        .has_second = @intFromBool(m1 != null),
        .write_norm = @intFromBool(write_norm),
        .eps = eps,
    };
    e.setPipeline(self.qa_norm_rot_in);
    x3.bind(e, qa_sums, 0);
    x3.bind(e, qa_lin.m.svh, 1);
    x3.bind(e, qa_bias, 2);
    e.setBuffer(gain, 0, 3);
    e.setBuffer(norm_out.buffer, norm_out.offset, 4);
    x3.bind(e, m0.suh, 5);
    x3.bind(e, rot0, 6);
    x3.bind(e, su1, 7);
    x3.bind(e, rot1, 8);
    e.setValue(args, 9);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

/// Fused kv_a Split-K reduce, rotate_out_trunc, kv_norm, and k_rope directly into the KV cache.
pub fn encodeKvaCacheKeysNoBarrier(
    self: *const Kernels,
    e: mtl.ComputeEncoder,
    kv_lin: Linear,
    kv_sums: x3.View,
    kv_splits: u32,
    gain: mtl.Buffer,
    table: Ref,
    write_slots: Ref,
    cache: Ref,
    capacity: u32,
    eps: f32,
    rows: u32,
) void {
    const kv_bias = kv_lin.m.bias orelse kv_lin.m.svh;
    const args: KvaCacheArgs = .{
        .rows = rows,
        .n_padded = @intCast(kv_lin.m.n),
        .splits = kv_splits,
        .sv_signs = @intFromBool(kv_lin.m.svh_format == .packed_signs),
        .has_bias = @intFromBool(kv_lin.m.bias != null),
        .capacity = capacity,
        .eps = eps,
    };
    e.setPipeline(self.kva_cache_keys);
    x3.bind(e, kv_sums, 0);
    x3.bind(e, kv_lin.m.svh, 1);
    x3.bind(e, kv_bias, 2);
    e.setBuffer(gain, 0, 3);
    e.setBuffer(table.buffer, table.offset, 4);
    e.setBuffer(write_slots.buffer, write_slots.offset, 5);
    e.setBuffer(cache.buffer, cache.offset, 6);
    e.setValue(args, 7);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

/// Plans disjoint scratch offsets for a concurrent NAX decode wave (`rows < 256`). Returns null to use fallback.
pub fn planNaxWave(self: *const Kernels, comptime cap: usize, items: []const WaveItem, rows: u32) ?WavePlan(cap) {
    return self.planNaxWaveSplits(cap, items, rows, false);
}

/// Plans a NAX decode wave, optionally enabling Grid Split-K (`naxSplits`) on narrow-N items.
pub fn planNaxWaveSplits(self: *const Kernels, comptime cap: usize, items: []const WaveItem, rows: u32, use_splits: bool) ?WavePlan(cap) {
    return self.planNaxWaveOffset(cap, items, rows, use_splits, 0);
}

/// Plans a NAX decode wave starting at `base_off` in `self.scratch` (for disjoint pipelined waves).
pub fn planNaxWaveOffset(self: *const Kernels, comptime cap: usize, items: []const WaveItem, rows: u32, use_splits: bool, base_off: usize) ?WavePlan(cap) {
    if (self.nax == null or rows == 0 or rows >= 256 or items.len == 0 or items.len > cap) return null;
    var plan: WavePlan(cap) = .{ .len = items.len };
    var cursor: usize = align256(base_off);
    for (items, 0..) |it, i| {
        const entry = self.nax_map.get(trellisKey(it.lin.m)) orelse return null;
        const sp: u32 = if (use_splits) naxSplits(it.lin, rows) else 1;
        const rot_bytes = align256(std.math.mul(usize, rows, it.lin.m.k * 2) catch return null);
        const sum_bytes = align256(std.math.mul(usize, @as(usize, rows) * sp, it.lin.m.n * 4) catch return null);
        plan.items[i] = it;
        plan.entries[i] = entry;
        plan.splits[i] = sp;
        plan.rot_off[i] = cursor;
        cursor = std.math.add(usize, cursor, rot_bytes) catch return null;
        plan.sum_off[i] = cursor;
        cursor = std.math.add(usize, cursor, sum_bytes) catch return null;
    }
    if (cursor > self.scratch.length()) return null;
    plan.used_bytes = cursor;
    return plan;
}

pub fn encodeWaveRotInNoBarrier(self: *const Kernels, e: mtl.ComputeEncoder, comptime cap: usize, plan: *const WavePlan(cap), rows: u32) !void {
    for (0..plan.len) |i| {
        const it = plan.items[i];
        const r: x3.Rows = .{ .count = rows, .x_stride = it.lin.m.k, .y_stride = it.lin.m.n, .output = .bf16 };
        try x3_fast.encode.encodeDenseRotateInNoBarrier(
            &self.fast,
            e,
            it.lin.m,
            .{ .buffer = it.x.buffer, .offset = it.x.offset },
            .{ .buffer = self.scratch, .offset = plan.rot_off[i] },
            r,
        );
    }
}

pub fn encodeWaveMatmulNoBarrier(self: *const Kernels, e: mtl.ComputeEncoder, comptime cap: usize, plan: *const WavePlan(cap), rows: u32) void {
    const np = &self.nax.?;
    for (0..plan.len) |i| {
        const it = plan.items[i];
        const entry = plan.entries[i];
        np.encodeMatmulSplitsNoBarrier(
            e,
            it.lin.m,
            entry.kind,
            entry.buf,
            entry.off,
            .{ .buffer = self.scratch, .offset = plan.rot_off[i] },
            .{ .buffer = self.scratch, .offset = plan.sum_off[i] },
            rows,
            plan.splits[i],
        );
    }
}

pub fn encodeWaveRotOutNoBarrier(self: *const Kernels, e: mtl.ComputeEncoder, comptime cap: usize, plan: *const WavePlan(cap), rows: u32) !void {
    for (0..plan.len) |i| {
        const it = plan.items[i];
        try self.encodeLinearRotOutSplitsNoBarrier(e, it.lin, .{ .buffer = self.scratch, .offset = plan.sum_off[i] }, it.y, rows, plan.splits[i]);
    }
}

/// Runs a concurrent EXL3 dense wave: 3-stage NAX for `rows < 256`, concurrent deq + bf_gemm for `rows >= 256`.
pub fn encodeWave(self: *const Kernels, e: mtl.ComputeEncoder, items: []const WaveItem, rows: u32) !void {
    if (items.len == 0) return;
    if (items.len == 1) return self.encodeLinear(e, items[0].lin, items[0].x, items[0].y, rows);
    if (rows < 256 and items.len <= 8) {
        if (self.planNaxWave(8, items, rows)) |plan| {
            try self.encodeWaveRotInNoBarrier(e, 8, &plan, rows);
            e.barrier();
            self.encodeWaveMatmulNoBarrier(e, 8, &plan, rows);
            e.barrier();
            try self.encodeWaveRotOutNoBarrier(e, 8, &plan, rows);
            e.barrier();
            return;
        }
    }
    if (rows >= 256) {
        if (self.nax) |*np| {
            var idx: usize = 0;
            while (idx < items.len) {
                var offs: [8]usize = undefined;
                var kinds: [8]x3_nax.FastKind = undefined;
                var count: usize = 0;
                var cursor: usize = 0;
                while (idx + count < items.len and count < 8) {
                    const it = items[idx + count];
                    if (it.lin.m.k % 128 != 0 or it.lin.m.n % 128 != 0) break;
                    const kind = x3_nax.FastKind.from(it.lin.m.codebook, it.lin.m.width.halves) orelse break;
                    const need = align256(std.math.mul(usize, it.lin.m.n, it.lin.m.k * 2) catch break);
                    if (cursor + need > self.scratch.length()) break;
                    offs[count] = cursor;
                    kinds[count] = kind;
                    cursor += need;
                    count += 1;
                }
                if (count == 0) {
                    try self.encodeLinear(e, items[idx].lin, items[idx].x, items[idx].y, rows);
                    idx += 1;
                    continue;
                }
                for (0..count) |j| {
                    try np.encodeDeqNoBarrier(e, items[idx + j].lin.m, kinds[j], .{ .buffer = self.scratch, .offset = offs[j] });
                }
                e.barrier();
                var trunc_idx: ?usize = null;
                for (0..count) |j| {
                    const it = items[idx + j];
                    const dst: x3.View = if (it.lin.m.n == it.lin.n_logical)
                        .{ .buffer = it.y.buffer, .offset = it.y.offset }
                    else blk: {
                        trunc_idx = idx + j;
                        break :blk .{ .buffer = self.kv_pad, .offset = 0 };
                    };
                    np.encodeBfGemmNoBarrier(e, it.lin.m, .{ .buffer = it.x.buffer, .offset = it.x.offset }, .{ .buffer = self.scratch, .offset = offs[j] }, dst, rows, false);
                }
                e.barrier();
                if (trunc_idx) |ti| {
                    const it = items[ti];
                    self.encodeSliceRowsNoBarrier(e, self.kv_pad, it.y, rows, @intCast(it.lin.m.n), it.lin.n_logical);
                    e.barrier();
                }
                idx += count;
            }
            return;
        }
    }
    for (items) |it| try self.encodeLinear(e, it.lin, it.x, it.y, rows);
}

/// Fused EXL3 SwiGLU MLP with optional fused RMSNorm + gate/up rotate_in on Wave 1 (`rows < 256`).
pub fn encodeNormMlpFused(
    self: *const Kernels,
    e: mtl.ComputeEncoder,
    gate: Linear,
    up: Linear,
    down: Linear,
    x: Ref,
    pre_norm: ?PreNorm,
    y: Ref,
    rows: u32,
    ops: *const @import("draft_ops").Ops,
    gate_tmp: Ref,
    up_tmp: Ref,
    inner_tmp: Ref,
) !void {
    if (rows < 256 and gate.m.n == gate.n_logical and up.m.n == up.n_logical and down.m.n == down.n_logical and gate.m.n == up.m.n and down.m.k == gate.m.n) {
        if (self.nax) |*np| {
            if (self.planNaxWave(2, &.{ .{ .lin = gate, .x = x, .y = gate_tmp }, .{ .lin = up, .x = x, .y = up_tmp } }, rows)) |gu| {
                if (self.nax_map.get(trellisKey(down.m))) |dn_entry| {
                    const splits = naxSplits(down, rows);
                    const d_rot_off = gu.used_bytes;
                    const d_rot_bytes = align256(std.math.mul(usize, rows, down.m.k * 2) catch std.math.maxInt(usize));
                    const d_sum_off = std.math.add(usize, d_rot_off, d_rot_bytes) catch std.math.maxInt(usize);
                    const d_sum_bytes = align256(std.math.mul(usize, @as(usize, rows) * splits, down.m.n * 4) catch std.math.maxInt(usize));
                    const total = std.math.add(usize, d_sum_off, d_sum_bytes) catch std.math.maxInt(usize);
                    if (total <= self.scratch.length()) {
                        // Wave 1: gate + up rotate_in (optionally fused with RMSNorm)
                        if (pre_norm) |pn| {
                            if (gate.m.k <= 4096 and gate.m.k % 128 == 0) {
                                self.encodeNormRotInNoBarrier(
                                    e,
                                    x,
                                    pn.gain,
                                    pn.eps,
                                    pn.norm_out,
                                    gate.m,
                                    .{ .buffer = self.scratch, .offset = gu.rot_off[0] },
                                    up.m,
                                    .{ .buffer = self.scratch, .offset = gu.rot_off[1] },
                                    rows,
                                    false,
                                );
                            } else {
                                try ops.norm(e, .{ .buf = x.buffer, .off = x.offset }, .{ .buf = pn.gain }, .{ .buf = pn.norm_out.buffer, .off = pn.norm_out.offset }, .{
                                    .rows = rows,
                                    .heads = 1,
                                    .dim = @intCast(gate.m.k),
                                    .x_stride = @intCast(gate.m.k),
                                    .y_stride = @intCast(gate.m.k),
                                    .eps = pn.eps,
                                });
                                e.barrier();
                                var gu2 = gu;
                                gu2.items[0].x = pn.norm_out;
                                gu2.items[1].x = pn.norm_out;
                                try self.encodeWaveRotInNoBarrier(e, 2, &gu2, rows);
                            }
                        } else {
                            try self.encodeWaveRotInNoBarrier(e, 2, &gu, rows);
                        }
                        e.barrier();
                        // Wave 2: gate + up NAX matmuls
                        self.encodeWaveMatmulNoBarrier(e, 2, &gu, rows);
                        e.barrier();
                        // Wave 3: fused gate/up rotate_out + exact BF16 SwiGLU + down rotate_in
                        const d_rot: x3.View = .{ .buffer = self.scratch, .offset = d_rot_off };
                        self.encodeSwigluPrerotNoBarrier(
                            e,
                            gate,
                            up,
                            down,
                            .{ .buffer = self.scratch, .offset = gu.sum_off[0] },
                            .{ .buffer = self.scratch, .offset = gu.sum_off[1] },
                            d_rot,
                            rows,
                        );
                        e.barrier();
                        // Wave 4: down NAX matmul (with grid Split-K when narrow-N)
                        const d_sum: x3.View = .{ .buffer = self.scratch, .offset = d_sum_off };
                        np.encodeMatmulSplitsNoBarrier(e, down.m, dn_entry.kind, dn_entry.buf, dn_entry.off, d_rot, d_sum, rows, splits);
                        e.barrier();
                        // Wave 5: down 4-warp rotate_out (+ Split-K reduce)
                        try self.encodeLinearRotOutSplitsNoBarrier(e, down, d_sum, y, rows, splits);
                        e.barrier();
                        return;
                    }
                }
            }
        }
    }
    var mlp_x = x;
    if (pre_norm) |pn| {
        try ops.norm(e, .{ .buf = x.buffer, .off = x.offset }, .{ .buf = pn.gain }, .{ .buf = pn.norm_out.buffer, .off = pn.norm_out.offset }, .{
            .rows = rows,
            .heads = 1,
            .dim = @intCast(gate.m.k),
            .x_stride = @intCast(gate.m.k),
            .y_stride = @intCast(gate.m.k),
            .eps = pn.eps,
        });
        e.barrier();
        mlp_x = pn.norm_out;
    }
    try self.encodeWave(e, &.{ .{ .lin = gate, .x = mlp_x, .y = gate_tmp }, .{ .lin = up, .x = mlp_x, .y = up_tmp } }, rows);
    const inner = gate.n_logical;
    try ops.swiglu(e, .{ .buf = gate_tmp.buffer, .off = gate_tmp.offset }, .{ .buf = up_tmp.buffer, .off = up_tmp.offset }, .{ .buf = inner_tmp.buffer, .off = inner_tmp.offset }, .{
        .rows = rows,
        .width = inner,
        .gate_stride = inner,
        .up_stride = inner,
        .y_stride = inner,
    });
    e.barrier();
    try self.encodeLinear(e, down, inner_tmp, y, rows);
}

/// Fused EXL3 SwiGLU MLP: 5 NAX waves for rows < 256, concurrent deq/bf_gemm for rows >= 256.
pub fn encodeMlpFused(
    self: *const Kernels,
    e: mtl.ComputeEncoder,
    gate: Linear,
    up: Linear,
    down: Linear,
    x: Ref,
    y: Ref,
    rows: u32,
    ops: *const @import("draft_ops").Ops,
    gate_tmp: Ref,
    up_tmp: Ref,
    inner_tmp: Ref,
) !void {
    return self.encodeNormMlpFused(e, gate, up, down, x, null, y, rows, ops, gate_tmp, up_tmp, inner_tmp);
}

pub fn encodeLinear(self: *const Kernels, e: mtl.ComputeEncoder, lin: Linear, x: Ref, y: Ref, rows: u32) !void {
    const m = lin.m;
    const xv: x3.View = .{ .buffer = x.buffer, .offset = x.offset };
    const yv: x3.View = .{ .buffer = y.buffer, .offset = y.offset };
    const sv: x3.View = .{ .buffer = self.scratch, .offset = 0 };
    if (self.nax) |*np| {
        // Fast 1-pass Hadamard dequant + native Metal 4 BF16 matmul2d(64,128) for large prompt chunks.
        if (rows >= 256 and m.k % 128 == 0 and m.n % 128 == 0) {
            if (x3_nax.FastKind.from(m.codebook, m.width.halves)) |kind| {
                const need = std.math.mul(usize, m.n, m.k * 2) catch std.math.maxInt(usize);
                if (need <= self.scratch.length()) {
                    const dst = if (m.n == lin.n_logical) yv else x3.View{ .buffer = self.kv_pad, .offset = 0 };
                    try np.encodeDeqProj(e, m, kind, xv, dst, sv, rows, false);
                    if (m.n != lin.n_logical) {
                        self.encodeSliceRowsNoBarrier(e, self.kv_pad, y, rows, @intCast(m.n), lin.n_logical);
                        e.barrier();
                    }
                    return;
                }
            }
        }
        if (self.nax_map.get(trellisKey(m))) |entry| {
            const rot_bytes = align256(std.math.mul(usize, rows, m.k * 2) catch std.math.maxInt(usize));
            const splits = naxSplits(lin, rows);
            const sum_bytes = align256(std.math.mul(usize, @as(usize, rows) * splits, m.n * 4) catch std.math.maxInt(usize));
            const total = std.math.add(usize, rot_bytes, sum_bytes) catch std.math.maxInt(usize);
            if (total <= self.scratch.length()) {
                const r: x3.Rows = .{ .count = rows, .x_stride = m.k, .y_stride = m.n, .output = .bf16 };
                const sum_v: x3.View = .{ .buffer = self.scratch, .offset = rot_bytes };
                try x3_fast.encode.encodeDenseRotateIn(&self.fast, e, m, xv, sv, r);
                np.encodeMatmulSplitsNoBarrier(e, m, entry.kind, entry.buf, entry.off, sv, sum_v, rows, splits);
                e.barrier();
                try self.encodeLinearRotOutSplitsNoBarrier(e, lin, sum_v, y, rows, splits);
                e.barrier();
                return;
            }
        }
    }
    const dst = if (m.n == lin.n_logical) yv else x3.View{ .buffer = self.kv_pad, .offset = 0 };
    const r: x3.Rows = .{ .count = rows, .x_stride = m.k, .y_stride = m.n, .output = .bf16 };
    try x3.encode(&self.proj, e, m, xv, dst, sv, r);
    e.barrier();
    if (m.n != lin.n_logical) {
        self.encodeSliceRowsNoBarrier(e, self.kv_pad, y, rows, @intCast(m.n), lin.n_logical);
        e.barrier();
    }
}
