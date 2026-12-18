//! Attention and dense feed-forward seam dispatch for Hy4-flash on Metal.
const mtl = @import("metal");
const mla_gpu = @import("mla_metal.zig");
const shape_ = @import("mla_weights.zig");
const index = @import("metal_index.zig");
const exl3_metal = @import("exl3_metal.zig");
const x3 = @import("../../core/exl3_projection.zig");
const md = @import("metal_dense.zig");

const Ref = md.Ref;
const Attention = md.Attention;
const Feed = md.Feed;
const Scratch = md.Scratch;
const CacheRows = md.CacheRows;
const Kernels = md.Kernels;
const Seam = Kernels.Seam;
const dref = Kernels.dref;
const tref = Kernels.tref;

fn twoStep(keys: u32) bool {
    return keys >= 1024;
}

pub fn attendSeam(self: *const Kernels, e: mtl.ComputeEncoder, w: *const Attention, s: *const Scratch, cache: CacheRows, x: Ref, out: Ref, seam: Seam) !void {
    if (s.shape.heads != w.heads) return error.Hy4WrongAttentionHeadCount;
    if (w.inputs == .tensor and (self.tensors == null or s.qkv == null)) return error.ShortHy4Scratch;
    const shape = try self.collapseSeamFrom(e, x, w.merge, w.norm, s, seam);
    const rows = shape.rows;
    var q_a = s.query_a;
    var kv = s.kv;
    var gates = s.value_logits;
    const ix_pass: ?index.Pass = if (cache.index) |p| (if (w.index != null) p else null) else null;
    var ix_done = false;
    var rotary_ready = false;
    var kv_cached = false;
    var gates_ov: ?mla_gpu.GatesOverlap = null;
    // past 2,048 keys a sparse layer attends each row's recalled slots
    const lists_pre = if (ix_pass) |p| p.scratch.selects() else false;
    const lists_from_pre: ?u32 = if (lists_pre and cache.ranges != null and ix_pass.?.scratch.first < index.keys_a_row) index.keys_a_row - ix_pass.?.scratch.first else null;
    const can_flash_decode = self.projections.nax != null and rows <= 16 and w.heads % 16 == 0 and s.flash_parts != null and lists_from_pre == null;
    switch (w.inputs) {
        .portable => |m| {
            try self.project(e, m.q_a, s.normalized, q_a, rows);
            try self.project(e, m.kv_a, s.normalized, kv, rows);
            try self.project(e, m.gates, s.normalized, gates, rows);
            e.barrier();
            try self.norm(e, q_a, w.q_norm, s.query_norm, rows, w.query_rank, w.epsilon);
            e.barrier();
            try self.project(e, m.q_b, s.query_norm, s.query, rows);
            e.barrier();
        },
        .tensor => |m| {
            const kernels = &self.tensors.?;
            const qkv = s.qkv.?;
            try kernels.inputFor(m.flavor, rows).encode(e, tref(s.normalized), m.qkv.w, m.qkv.sb, tref(qkv), rows);
            e.barrier();
            if (rows == 1) {
                q_a = qkv;
                kv = .{ .buffer = qkv.buffer, .offset = @as(usize, w.query_rank) * @sizeOf(u16) };
                gates = .{ .buffer = qkv.buffer, .offset = (@as(usize, w.query_rank) + shape_.absorbed_stride) * @sizeOf(u16) };
            } else {
                kernels.split(e, tref(qkv), tref(q_a), tref(kv), tref(gates), rows, w.query_rank, w.heads * shape_.value_width);
                e.barrier();
            }
            try self.norm(e, q_a, w.q_norm, s.query_norm, rows, w.query_rank, w.epsilon);
            e.barrier();
            try kernels.queryFor(m.flavor, rows).encode(e, tref(s.query_norm), m.q_b.w, m.q_b.sb, tref(s.query), rows);
            e.barrier();
        },
        .exl3 => |m| {
            const xk = if (self.exl3) |*p| p else return error.Hy4LinearsMissing;
            if (ix_pass) |p| if (p.scratch.rows != rows) return error.Hy4IndexRowsOutOfStep;
            const ix_selects = if (ix_pass) |p| p.scratch.selects() else false;
            const wave1_items = [_]exl3_metal.WaveItem{
                .{ .lin = m.q_a.exl3, .x = s.normalized, .y = q_a },
                .{ .lin = m.kv_a.exl3, .x = s.normalized, .y = kv },
                .{ .lin = m.gates.exl3, .x = s.normalized, .y = gates },
            };
            const defer_gates = can_flash_decode and w.heads <= 32 and xk.nax_map.get(exl3_metal.trellisKey(m.gates.exl3.m)) != null;
            if (xk.planNaxWaveSplits(3, if (defer_gates) wave1_items[0..2] else &wave1_items, rows, defer_gates)) |plan1| {
                if (defer_gates) {
                    const gm = m.gates.exl3.m;
                    const g_rot_b = ((@as(usize, rows) * gm.k * 2) + 255) & ~@as(usize, 255);
                    const g_sum_b = ((@as(usize, rows) * gm.n * 4) + 255) & ~@as(usize, 255);
                    const g_tot = g_rot_b + g_sum_b;
                    if (g_tot + 8 * 1024 * 1024 <= xk.scratch.length()) {
                        const g_base = xk.scratch.length() - g_tot;
                        gates_ov = .{
                            .xk = xk,
                            .lin = m.gates.exl3,
                            .entry = xk.nax_map.get(exl3_metal.trellisKey(gm)).?,
                            .rot_v = .{ .buffer = xk.scratch, .offset = g_base },
                            .sum_v = .{ .buffer = xk.scratch, .offset = g_base + g_rot_b },
                            .y = gates,
                        };
                    }
                }
                // Decode NAX Waves A1-A5: q_a + kv_a (gates deferred on sparse) overlapped with indexer.
                if (ix_pass) |p| {
                    try index.encodePreWave1(p, self, self.projections, e, &w.index.?, s.normalized, cache.positions, s.rotary, w.rope);
                } else {
                    self.projections.rotaryTable(e, cache.positions, s.rotary, rows, w.rope);
                }
                rotary_ready = true;
                try xk.encodeWaveRotInNoBarrier(e, 3, &plan1, rows);
                if (gates_ov) |g| {
                    const gr: x3.Rows = .{ .count = rows, .x_stride = g.lin.m.k, .y_stride = g.lin.m.n, .output = .bf16 };
                    try @import("../../core/exl3_fast.zig").encode.encodeDenseRotateInNoBarrier(
                        &xk.fast,
                        e,
                        g.lin.m,
                        .{ .buffer = s.normalized.buffer, .offset = s.normalized.offset },
                        g.rot_v,
                        gr,
                    );
                } else if (defer_gates) {
                    try xk.encodeLinear(e, m.gates.exl3, s.normalized, gates, rows);
                }
                e.barrier();
                if (ix_pass) |p| index.encodeKeysNoBarrier(p, e, &w.index.?, cache.write_slots, w.epsilon);
                xk.encodeWaveMatmulNoBarrier(e, 3, &plan1, rows);
                e.barrier();
                // Plan Wave A4 (q_b + optional ix.query) ahead so Wave A3 fuses q_a rot_out + q_norm + rot_in.
                var q_buf: [2]exl3_metal.WaveItem = undefined;
                q_buf[0] = .{ .lin = m.q_b.exl3, .x = s.query_norm, .y = s.query };
                var q_len: usize = 1;
                if (ix_selects and w.index.?.query == .exl3) {
                    q_buf[1] = .{ .lin = w.index.?.query.exl3, .x = s.query_norm, .y = ix_pass.?.scratch.query };
                    q_len = 2;
                }
                const fused_qplan: ?exl3_metal.WavePlan(2) = if (w.query_rank <= 4096 and w.query_rank % 128 == 0 and m.q_a.exl3.m.n == m.q_a.exl3.n_logical and m.q_a.exl3.m.n == w.query_rank)
                    if (xk.planNaxWaveOffset(2, q_buf[0..q_len], rows, false, plan1.used_bytes)) |qp|
                        (if (gates_ov == null or qp.used_bytes <= gates_ov.?.rot_v.offset) qp else null)
                    else
                        null
                else
                    null;

                // Wave A3: fused q_a norm+rot_in, fused kv_a cacheKeys, optional gates rot_out, and ix groups.
                if (ix_pass) |p| index.encodeGroupsNoBarrier(p, e, &w.index.?, w.epsilon);
                if (fused_qplan) |qplan| {
                    const sec_m: ?x3.Matrix = if (qplan.len == 2) qplan.items[1].lin.m else null;
                    const sec_rot: x3.View = .{ .buffer = xk.scratch, .offset = if (qplan.len == 2) qplan.rot_off[1] else qplan.rot_off[0] };
                    const need_norm = ix_selects and qplan.len == 1;
                    xk.encodeQaNormRotInNoBarrier(
                        e,
                        plan1.items[0].lin,
                        .{ .buffer = xk.scratch, .offset = plan1.sum_off[0] },
                        plan1.splits[0],
                        w.q_norm,
                        w.epsilon,
                        s.query_norm,
                        qplan.items[0].lin.m,
                        .{ .buffer = xk.scratch, .offset = qplan.rot_off[0] },
                        sec_m,
                        sec_rot,
                        rows,
                        need_norm,
                    );
                    if (m.kv_a.exl3.n_logical == 576 and m.kv_a.exl3.m.n <= 1024 and m.kv_a.exl3.m.n % 128 == 0) {
                        xk.encodeKvaCacheKeysNoBarrier(
                            e,
                            plan1.items[1].lin,
                            .{ .buffer = xk.scratch, .offset = plan1.sum_off[1] },
                            plan1.splits[1],
                            w.kv_norm,
                            s.rotary,
                            cache.write_slots,
                            cache.cache,
                            cache.capacity,
                            w.epsilon,
                            rows,
                        );
                        kv_cached = true;
                    } else {
                        try xk.encodeLinearRotOutSplitsNoBarrier(e, plan1.items[1].lin, .{ .buffer = xk.scratch, .offset = plan1.sum_off[1] }, plan1.items[1].y, rows, plan1.splits[1]);
                    }
                    if (plan1.len > 2) {
                        try xk.encodeLinearRotOutSplitsNoBarrier(e, plan1.items[2].lin, .{ .buffer = xk.scratch, .offset = plan1.sum_off[2] }, plan1.items[2].y, rows, plan1.splits[2]);
                    }
                    e.barrier();

                    // Wave A4: q_b (+ ix.query) NAX matmul overlapped with group RoPE (old Wave A4 deleted!)
                    if (ix_pass) |p| try index.encodeGroupRotateNoBarrier(p, self.projections, e);
                    xk.encodeWaveMatmulNoBarrier(e, 2, &qplan, rows);
                    e.barrier();
                    try xk.encodeWaveRotOutNoBarrier(e, 2, &qplan, rows);
                    e.barrier();
                    if (need_norm) {
                        try self.linear(e, w.index.?.query, s.query_norm, ix_pass.?.scratch.query, rows);
                        e.barrier();
                    }
                    if (ix_pass) |p| {
                        if (ix_selects) try index.encodeSelectTail(p, self.projections, e, s.rotary);
                        ix_done = true;
                    }
                } else {
                    try xk.encodeWaveRotOutNoBarrier(e, 3, &plan1, rows);
                    e.barrier();
                    if (ix_pass) |p| try index.encodeGroupRotateNoBarrier(p, self.projections, e);
                    try self.norm(e, q_a, w.q_norm, s.query_norm, rows, w.query_rank, w.epsilon);
                    e.barrier();
                    try xk.encodeWave(e, q_buf[0..q_len], rows);
                    if (ix_selects and q_len == 1) {
                        try self.linear(e, w.index.?.query, s.query_norm, ix_pass.?.scratch.query, rows);
                        e.barrier();
                    }
                    if (ix_pass) |p| {
                        if (ix_selects) try index.encodeSelectTail(p, self.projections, e, s.rotary);
                        ix_done = true;
                    }
                }
            } else {
                // Prefill or fallback: concurrent deq/bf_gemm waves overlapped with indexer and rotary table.
                if (ix_pass) |p| {
                    try index.encodePreWave1(p, self, self.projections, e, &w.index.?, s.normalized, cache.positions, s.rotary, w.rope);
                } else {
                    self.projections.rotaryTable(e, cache.positions, s.rotary, rows, w.rope);
                }
                rotary_ready = true;
                try xk.encodeWave(e, &wave1_items, rows);
                if (ix_pass) |p| index.encodeKeysNoBarrier(p, e, &w.index.?, cache.write_slots, w.epsilon);
                try self.norm(e, q_a, w.q_norm, s.query_norm, rows, w.query_rank, w.epsilon);
                e.barrier();
                if (ix_pass) |p| index.encodeGroupsNoBarrier(p, e, &w.index.?, w.epsilon);
                if (ix_selects and w.index.?.query == .exl3) {
                    try xk.encodeWave(e, &.{
                        .{ .lin = m.q_b.exl3, .x = s.query_norm, .y = s.query },
                        .{ .lin = w.index.?.query.exl3, .x = s.query_norm, .y = ix_pass.?.scratch.query },
                    }, rows);
                } else {
                    try xk.encodeLinear(e, m.q_b.exl3, s.query_norm, s.query, rows);
                    if (ix_selects) {
                        try self.linear(e, w.index.?.query, s.query_norm, ix_pass.?.scratch.query, rows);
                        e.barrier();
                    }
                }
                if (ix_pass) |p| {
                    try index.encodeGroupRotateNoBarrier(p, self.projections, e);
                    e.barrier();
                    if (ix_selects) try index.encodeSelectTail(p, self.projections, e, s.rotary);
                    ix_done = true;
                }
            }
        },
    }
    if (ix_pass != null and !ix_done) {
        const p = ix_pass.?;
        if (p.scratch.rows != rows) return error.Hy4IndexRowsOutOfStep;
        try index.run(p, self, self.projections, e, &w.index.?, s.normalized, s.query_norm, cache.write_slots, cache.positions, s.rotary, w.rope, w.epsilon);
        e.barrier();
    }
    // past 2,048 keys a sparse layer attends each row's recalled slots
    const lists = if (ix_pass) |p| p.scratch.selects() else false;
    // rows of a pass across 2,048 keys that sit before it attend as they would in any other pass
    const lists_from: ?u32 = if (lists and cache.ranges != null and ix_pass.?.scratch.first < index.keys_a_row) index.keys_a_row - ix_pass.?.scratch.first else null;
    try mla_gpu.forward(self.projections, self.attention, e, .{
        .query = s.query,
        .key_weights = .{ .buffer = w.wk },
        .value_weights = .{ .buffer = w.wv },
        .value_logits = gates,
        .positions = cache.positions,
        .rotary_table = s.rotary,
        .values = s.values,
        .skip_rotary_table = rotary_ready or ix_done,
        .kv_b_q8 = w.kv_b_q8,
        .overlap_gates = gates_ov,
        .kv = if (kv_cached) null else .{ .projection = kv, .gain = .{ .buffer = w.kv_norm }, .write_slots = cache.write_slots, .capacity = cache.capacity, .epsilon = w.epsilon },
        .attention = .{
            .query = s.absorbed,
            .cache = cache.cache,
            .slots = if (lists) ix_pass.?.cache.tokens else cache.retained,
            .counts = if (lists) ix_pass.?.cache.counts else cache.counts,
            .sinks = .{ .buffer = w.sinks },
            .scratch = s.attention,
            .output = s.latent,
            // two steps pay off from two chunks of keys; below that the one-step kernel is quicker
            .key_scores = if (twoStep(s.shape.key_stride)) s.key_scores else null,
            .ranges = if (lists and lists_from == null) null else cache.ranges,
            .lists_from = lists_from,
            .flash_parts = s.flash_parts,
            .live_keys = if (lists) index.keys_a_row else cache.live_keys,
        },
    }, s.shape, w.rope);
    e.barrier();
    try self.linear(e, w.o, s.values, s.branch, rows);
    if (w.o != .exl3) e.barrier();
    try self.tailTo(e, s.branch, null, w.o_norm, w.epsilon, x, out, s, shape, seam);
}

pub fn feedSeam(self: *const Kernels, e: mtl.ComputeEncoder, w: *const Feed, s: *const Scratch, x: Ref, out: Ref, seam: Seam) !void {
    const inner: u32 = w.gate.outputs();
    if (inner > s.inner_capacity) return error.ShortHy4Scratch;
    const shape = try self.collapseSeamFrom(e, x, w.merge, w.norm, s, seam);
    if (w.gate == .exl3 and w.up == .exl3 and w.down == .exl3) {
        const xk = if (self.exl3) |*p| p else return error.Hy4LinearsMissing;
        try xk.encodeMlpFused(e, w.gate.exl3, w.up.exl3, w.down.exl3, s.normalized, s.branch, shape.rows, &self.dense, s.gate, s.up, s.inner);
        try self.tailTo(e, s.branch, null, w.output_norm, shape.eps, x, out, s, shape, seam);
        return;
    }
    try self.linearsFrom(e, s.normalized, &.{ .{ .w = w.gate, .y = s.gate }, .{ .w = w.up, .y = s.up } }, shape.rows);
    e.barrier();
    try self.dense.swiglu(e, dref(s.gate), dref(s.up), dref(s.inner), .{
        .rows = shape.rows,
        .width = inner,
        .gate_stride = inner,
        .up_stride = inner,
        .y_stride = inner,
    });
    e.barrier();
    try self.linear(e, w.down, s.inner, s.branch, shape.rows);
    e.barrier();
    try self.tailTo(e, s.branch, null, w.output_norm, shape.eps, x, out, s, shape, seam);
}
