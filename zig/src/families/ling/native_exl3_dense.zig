//! Dense EXL3 linear loader (Metal 3.2 fallback + Metal 4 NAX K-repack) and dispatch for Ling-3.3.
const std = @import("std");
const mtl = @import("metal");
const core_exl3 = @import("exl3");
const config = @import("config.zig");
const types = @import("native_kernels_types.zig");
const io_mod = @import("native_graph_io.zig");
const exl3_moe = @import("native_exl3.zig");

pub const exl3 = core_exl3.projection;
pub const exl3_nax = core_exl3.nax;
pub const exl3_nax_int8 = core_exl3.nax_int8;
const Ref = types.Ref;

pub const Part = struct {
    matrix: exl3.Matrix,
    repacked: ?mtl.Buffer = null,
    kind: ?exl3_nax.FastKind = null,
    k: u32,
    n: u32,
};

pub const DenseLinear = struct {
    parts: [3]Part = undefined,
    n: u32 = 0,
};

pub const BatchItem = struct {
    part: *const Part,
    x: Ref,
    y: Ref,
    x_stride: u32,
    y_stride: u32,
    f32_out: bool,
};

fn align16(v: usize) usize {
    return std.mem.alignForward(usize, v, 16);
}

pub const Pipes = struct {
    base: exl3.Pipelines,
    nax: ?exl3_nax.Pipelines = null,
    nax_int8: ?exl3_nax_int8.Pipelines = null,

    pub fn load(device: mtl.Device, metal4_kernels: bool) !Pipes {
        const base = try exl3.Pipelines.load(device);
        errdefer {
            var b = base;
            b.deinit();
        }
        const use_m4 = metal4_kernels and device.tensorUnits();
        const nax = if (use_m4) exl3_nax.Pipelines.load(device) catch null else null;
        errdefer if (nax) |*n| @constCast(n).deinit();
        const nax_int8 = if (use_m4 and nax != null) exl3_nax_int8.Pipelines.load(device) catch null else null;
        return .{ .base = base, .nax = nax, .nax_int8 = nax_int8 };
    }

    pub fn deinit(self: *Pipes) void {
        if (self.nax_int8) |*n| n.deinit();
        if (self.nax) |*n| n.deinit();
        self.base.deinit();
    }

    /// True if a single dense EXL3 part can run 3-stage zero-extra-barrier overlap beside routed MoE.
    pub fn canOverlap(self: *const Pipes, part: *const Part, rows_n: u32) bool {
        return rows_n > 0 and rows_n <= 16 and self.nax != null and part.repacked != null and part.kind != null and
            validPartDispatch(rows_n, part.k, part.n, part.k, part.n);
    }

    pub fn overlapRotIn(self: *const Pipes, e: mtl.ComputeEncoder, part: *const Part, x: Ref, scratch: Ref, rows_n: u32) void {
        const rows = exl3.Rows{ .count = rows_n, .x_stride = part.k, .y_stride = part.n, .output = .bf16 };
        exl3_nax.encodeRotateIn(&self.base, e, part.matrix, .{ .buffer = x.buf, .offset = x.off }, .{ .buffer = scratch.buf, .offset = scratch.off }, rows) catch unreachable;
    }

    pub fn overlapMatmul(self: *const Pipes, e: mtl.ComputeEncoder, part: *const Part, scratch: Ref, rows_n: u32) void {
        const rot_b = align16(exl3.rotatedBytes(part.k, rows_n) catch unreachable);
        self.nax.?.encodeMatmulPrefill(e, part.matrix, part.kind.?, part.repacked.?, 0, .{ .buffer = scratch.buf, .offset = scratch.off }, .{ .buffer = scratch.buf, .offset = scratch.off + rot_b }, rows_n, .seq_128x64) catch unreachable;
    }

    pub fn overlapRotOut(self: *const Pipes, e: mtl.ComputeEncoder, part: *const Part, y: Ref, scratch: Ref, rows_n: u32) void {
        const rot_b = align16(exl3.rotatedBytes(part.k, rows_n) catch unreachable);
        const rows = exl3.Rows{ .count = rows_n, .x_stride = part.k, .y_stride = part.n, .output = .bf16 };
        exl3_nax.encodeRotateOut(&self.base, e, part.matrix, .{ .buffer = scratch.buf, .offset = scratch.off + rot_b }, .{ .buffer = y.buf, .offset = y.off }, rows) catch unreachable;
    }

    /// Encode one dense EXL3 part into `y` (`y_stride >= part.n`), using `scratch` (`rot`).
    pub fn encodePart(
        self: *const Pipes,
        e: mtl.ComputeEncoder,
        part: *const Part,
        x: Ref,
        y: Ref,
        scratch: Ref,
        rows_n: u32,
        x_stride: u32,
        y_stride: u32,
        f32_out: bool,
    ) void {
        const item = [1]BatchItem{.{ .part = part, .x = x, .y = y, .x_stride = x_stride, .y_stride = y_stride, .f32_out = f32_out }};
        self.encodeBatch(e, &item, scratch, rows_n, true);
    }

    /// Encode independent dense EXL3 parts concurrently (3 waves: rotate_in -> NAX matmul -> rotate_out).
    pub fn encodeBatch(
        self: *const Pipes,
        e: mtl.ComputeEncoder,
        items: []const BatchItem,
        scratch: Ref,
        rows_n: u32,
        trailing_barrier: bool,
    ) void {
        if (items.len == 0 or rows_n == 0) return;
        const cap = scratch.buf.length() - scratch.off;
        var from: usize = 0;
        while (from < items.len) {
            const first = items[from];
            if (!validPartDispatch(rows_n, first.part.k, first.part.n, first.x_stride, first.y_stride)) {
                from += 1;
                continue;
            }
            const first_nax = self.nax != null and first.part.repacked != null and first.part.kind != null;
            if (!first_nax) {
                const need = scratchBytes(first.part.k, first.part.n, rows_n);
                if (need > cap) @panic("ling: EXL3 dense scratch too small");
                const rows = exl3.Rows{
                    .count = rows_n,
                    .x_stride = first.x_stride,
                    .y_stride = first.y_stride,
                    .output = if (first.f32_out) .f32 else .bf16,
                };
                exl3.encode(&self.base, e, first.part.matrix, .{ .buffer = first.x.buf, .offset = first.x.off }, .{ .buffer = first.y.buf, .offset = first.y.off }, .{ .buffer = scratch.buf, .offset = scratch.off }, rows) catch |err| {
                    std.log.err("ling: EXL3 dense encode failed: {s}", .{@errorName(err)});
                    @panic("ling: EXL3 dense encode failed");
                };
                if (trailing_barrier or from + 1 < items.len) e.barrier();
                from += 1;
                continue;
            }

            // Prefill fast path: Metal 4 NAX INT8 (W*A8) over repacked K-contiguous slabs with fused rot_out.
            if (rows_n >= exl3_nax_int8.min_rows and self.nax_int8 != null) {
                const i8p = &self.nax_int8.?;
                const QKey = struct { x_id: usize, x_off: usize, xs: u32, su_id: usize, su_off: usize, k: u32 };
                var q_keys: [16]QKey = undefined;
                var q_offs: [16]usize = undefined;
                var n_q: usize = 0;
                var item_q: [16]usize = undefined;
                var used_q: usize = 0;
                var max_min_w8: usize = 0;
                var count: usize = 0;

                while (from + count < items.len and count < 16) {
                    const it = items[from + count];
                    if (!validPartDispatch(rows_n, it.part.k, it.part.n, it.x_stride, it.y_stride)) break;
                    if (it.part.repacked == null or it.part.kind == null or it.part.k > exl3_nax_int8.max_k) break;
                    const qk = QKey{
                        .x_id = @intFromPtr(it.x.buf.id),
                        .x_off = it.x.off,
                        .xs = it.x_stride,
                        .su_id = @intFromPtr(it.part.matrix.suh.buffer.id),
                        .su_off = it.part.matrix.suh.offset,
                        .k = it.part.k,
                    };
                    var found_q: ?usize = null;
                    for (q_keys[0..n_q], q_offs[0..n_q]) |k0, off0| {
                        if (std.meta.eql(k0, qk)) {
                            found_q = off0;
                            break;
                        }
                    }
                    const q_add = if (found_q != null) 0 else align16(exl3_nax_int8.quantBytes(it.part.k, rows_n) catch break);
                    const mw8 = exl3_nax_int8.minW8Bytes(it.part.k) catch break;
                    const next_mw8 = @max(max_min_w8, mw8);
                    if (used_q + q_add + next_mw8 > cap) break;
                    const qo = found_q orelse blk: {
                        const o = used_q;
                        q_keys[n_q] = qk;
                        q_offs[n_q] = o;
                        n_q += 1;
                        used_q += q_add;
                        break :blk o;
                    };
                    item_q[count] = qo;
                    max_min_w8 = next_mw8;
                    count += 1;
                }

                if (count > 0) {
                    var q_emitted: [16]bool = @splat(false);
                    for (0..count) |i| {
                        const it = items[from + i];
                        var qi: usize = 0;
                        while (q_offs[qi] != item_q[i]) : (qi += 1) {}
                        if (q_emitted[qi]) continue;
                        q_emitted[qi] = true;
                        const rows = exl3.Rows{
                            .count = rows_n,
                            .x_stride = it.x_stride,
                            .y_stride = it.y_stride,
                            .output = if (it.f32_out) .f32 else .bf16,
                        };
                        i8p.encodeQuantIn(e, it.part.matrix, .{ .buffer = it.x.buf, .offset = it.x.off }, .{ .buffer = scratch.buf, .offset = scratch.off + item_q[i] }, rows) catch |err| {
                            std.log.err("ling: EXL3 INT8 quant_in failed: {s}", .{@errorName(err)});
                            @panic("ling: EXL3 INT8 quant_in failed");
                        };
                    }
                    e.barrier();

                    const w8_off = align16(used_q);
                    const w8_cap = cap - w8_off;
                    const w8_view = exl3.View{ .buffer = scratch.buf, .offset = scratch.off + w8_off };
                    for (0..count) |i| {
                        if (i > 0) e.barrier();
                        const it = items[from + i];
                        const rows = exl3.Rows{
                            .count = rows_n,
                            .x_stride = it.x_stride,
                            .y_stride = it.y_stride,
                            .output = if (it.f32_out) .f32 else .bf16,
                        };
                        i8p.encodeMatmul(
                            e,
                            it.part.matrix,
                            it.part.kind.?,
                            it.part.repacked.?,
                            0,
                            .{ .buffer = scratch.buf, .offset = scratch.off + item_q[i] },
                            w8_view,
                            w8_cap,
                            .{ .buffer = it.y.buf, .offset = it.y.off },
                            rows,
                        ) catch |err| {
                            std.log.err("ling: EXL3 INT8 matmul failed: {s}", .{@errorName(err)});
                            @panic("ling: EXL3 INT8 matmul failed");
                        };
                    }
                    if (trailing_barrier or from + count < items.len) e.barrier();
                    from += count;
                    continue;
                }
            }

            // Pack as many consecutive NAX parts into `scratch` as fit (max 16 per wave).
            const RotKey = struct { x_id: usize, x_off: usize, xs: u32, su_id: usize, su_off: usize, k: u32 };
            var rot_keys: [16]RotKey = undefined;
            var rot_offs: [16]usize = undefined;
            var n_rot: usize = 0;
            var item_rot: [16]usize = undefined;
            var item_sum: [16]usize = undefined;
            var used: usize = 0;
            var count: usize = 0;

            while (from + count < items.len and count < 16) {
                const it = items[from + count];
                if (!validPartDispatch(rows_n, it.part.k, it.part.n, it.x_stride, it.y_stride)) break;
                if (it.part.repacked == null or it.part.kind == null) break;
                const rk = RotKey{
                    .x_id = @intFromPtr(it.x.buf.id),
                    .x_off = it.x.off,
                    .xs = it.x_stride,
                    .su_id = @intFromPtr(it.part.matrix.suh.buffer.id),
                    .su_off = it.part.matrix.suh.offset,
                    .k = it.part.k,
                };
                var found_rot: ?usize = null;
                for (rot_keys[0..n_rot], rot_offs[0..n_rot]) |k0, off0| {
                    if (std.meta.eql(k0, rk)) {
                        found_rot = off0;
                        break;
                    }
                }
                const rot_add = if (found_rot != null) 0 else align16(exl3.rotatedBytes(it.part.k, rows_n) catch unreachable);
                const sum_b = align16(exl3_nax.sumsBytes(it.part.n, rows_n) catch unreachable);
                if (used + rot_add + sum_b > cap) {
                    if (count == 0) @panic("ling: EXL3 dense scratch too small");
                    break;
                }
                const r_off = found_rot orelse blk: {
                    const o = used;
                    rot_keys[n_rot] = rk;
                    rot_offs[n_rot] = o;
                    n_rot += 1;
                    used += rot_add;
                    break :blk o;
                };
                item_rot[count] = r_off;
                item_sum[count] = used;
                used += sum_b;
                count += 1;
            }

            // Wave 1: unique rotate_in launches concurrently.
            var rot_emitted: [16]bool = @splat(false);
            for (0..count) |i| {
                const it = items[from + i];
                var r_idx: usize = 0;
                while (rot_offs[r_idx] != item_rot[i]) : (r_idx += 1) {}
                if (rot_emitted[r_idx]) continue;
                rot_emitted[r_idx] = true;
                const rows = exl3.Rows{
                    .count = rows_n,
                    .x_stride = it.x_stride,
                    .y_stride = it.y_stride,
                    .output = if (it.f32_out) .f32 else .bf16,
                };
                exl3_nax.encodeRotateIn(&self.base, e, it.part.matrix, .{ .buffer = it.x.buf, .offset = it.x.off }, .{ .buffer = scratch.buf, .offset = scratch.off + item_rot[i] }, rows) catch |err| {
                    std.log.err("ling: EXL3 dense rotate_in failed: {s}", .{@errorName(err)});
                    @panic("ling: EXL3 dense rotate_in failed");
                };
            }
            e.barrier();

            // Wave 2: NAX matmuls concurrently (SK=8 m8..m64 through 64 rows, 128x64 sequential prefill > 64 rows).
            const np = &self.nax.?;
            for (0..count) |i| {
                const it = items[from + i];
                np.encodeMatmulPrefill(
                    e,
                    it.part.matrix,
                    it.part.kind.?,
                    it.part.repacked.?,
                    0,
                    .{ .buffer = scratch.buf, .offset = scratch.off + item_rot[i] },
                    .{ .buffer = scratch.buf, .offset = scratch.off + item_sum[i] },
                    rows_n,
                    .seq_128x64,
                ) catch |err| {
                    std.log.err("ling: EXL3 dense NAX matmul failed: {s}", .{@errorName(err)});
                    @panic("ling: EXL3 dense NAX matmul failed");
                };
            }
            e.barrier();

            // Wave 3: rotate_out concurrently.
            for (0..count) |i| {
                const it = items[from + i];
                const rows = exl3.Rows{
                    .count = rows_n,
                    .x_stride = it.x_stride,
                    .y_stride = it.y_stride,
                    .output = if (it.f32_out) .f32 else .bf16,
                };
                exl3_nax.encodeRotateOut(&self.base, e, it.part.matrix, .{ .buffer = scratch.buf, .offset = scratch.off + item_sum[i] }, .{ .buffer = it.y.buf, .offset = it.y.off }, rows) catch |err| {
                    std.log.err("ling: EXL3 dense rotate_out failed: {s}", .{@errorName(err)});
                    @panic("ling: EXL3 dense rotate_out failed");
                };
            }
            if (trailing_barrier or from + count < items.len) e.barrier();
            from += count;
        }
    }
};

pub fn validPartDispatch(rows_n: u32, k: u32, n: u32, x_stride: u32, y_stride: u32) bool {
    if (rows_n == 0 or k == 0 or n == 0) return false;
    if ((k % 128) != 0 or (n % 128) != 0) return false;
    if (x_stride < k or y_stride < n) return false;
    return true;
}

/// Scratch bytes for one dense EXL3 projection (`rotated[rows, k]` FP16 + `sums[rows, n]` FP32, or INT8 prefill).
pub fn scratchBytes(k: usize, n: usize, rows: usize) usize {
    if (k == 0 or n == 0 or rows == 0) return 0;
    const fp16_b = exl3.scratchBytes(k, n, rows) catch 0;
    const i8_b = if (rows >= exl3_nax_int8.min_rows and k <= exl3_nax_int8.max_k)
        (exl3_nax_int8.scratchBytes(k, n, rows) catch 0)
    else
        0;
    return @max(fp16_b, i8_b);
}

/// True if `r` contains any non-expert `.trellis` tensor (indicating dense backbone EXL3 weights).
pub fn hasAnyDense(r: *const io_mod.Reader) bool {
    var it = r.where.keyIterator();
    while (it.next()) |kp| {
        const name = kp.*;
        if (std.mem.endsWith(u8, name, ".trellis") and std.mem.indexOf(u8, name, ".experts.") == null) {
            return true;
        }
    }
    return false;
}

pub fn hasModule(r: *const io_mod.Reader, module: []const u8) bool {
    var kbuf: [256]u8 = undefined;
    const key = std.fmt.bufPrint(&kbuf, "{s}.trellis", .{module}) catch return false;
    return r.contains(key);
}

/// Load one dense EXL3 module (`{module}.trellis`, `.suh`/`.su`, `.svh`/`.sv`, optional `.mul1`/`.mcg`).
pub fn loadPart(
    owned: *std.ArrayList(mtl.Buffer),
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    pipes: *const Pipes,
    r: *io_mod.Reader,
    c: *const config.Config,
    module: []const u8,
    N: u32,
    K: u32,
) !Part {
    var kbuf: [256]u8 = undefined;
    const t_key = try std.fmt.bufPrint(&kbuf, "{s}.trellis", .{module});
    const t_sl = try r.get(t_key);
    if (t_sl.entry.dtype != .i16) return error.BadExl3Trellis;
    const info = exl3_moe.validTrellisShape(t_sl.entry.rank, &t_sl.entry.shape, t_sl.bytes.len, K, N) orelse return error.BadExl3Trellis;

    const has_mul1 = r.contains(try std.fmt.bufPrint(&kbuf, "{s}.mul1", .{module}));
    const has_mcg = r.contains(try std.fmt.bufPrint(&kbuf, "{s}.mcg", .{module}));
    if (has_mul1 and has_mcg) return error.TwoCodebookMarkers;
    const cb: exl3.format.Codebook = if (has_mul1) .mul1 else if (has_mcg) .mcg else .inst3;
    if (c.codebook) |want| {
        const want_cb: exl3.format.Codebook = switch (want) {
            .mul1 => .mul1,
            .mcg => .mcg,
            .inst3 => .inst3,
        };
        if (cb != want_cb) return error.CodebookDiffers;
    }

    const width = exl3.format.Width{ .halves = @intCast(info.halves) };
    const kind = exl3_nax.FastKind.from(cb, width.halves);
    const use_nax = pipes.nax != null and kind != null;

    // Copy trellis before calling r.get again (8-shard LRU safety).
    const t_bytes = t_sl.bytes.len;
    var trellis_buf: mtl.Buffer = undefined;
    var repacked_buf: ?mtl.Buffer = null;
    if (use_nax) {
        const stage = try device.buffer(t_bytes, io_mod.opts);
        defer stage.deinit();
        @memcpy(stage.contents()[0..t_bytes], t_sl.bytes);

        const rep_bytes = try exl3_nax.repackedBytes(K, N, width);
        const rep = try io_mod.allocBuf(owned, gpa, device, rep_bytes);
        const dummy_mat = exl3.Matrix{
            .trellis = .{ .buffer = stage, .offset = 0 },
            .suh = .{ .buffer = stage, .offset = 0 },
            .svh = .{ .buffer = stage, .offset = 0 },
            .k = K,
            .n = N,
            .width = width,
            .codebook = cb,
        };
        const cb_cmd = queue.commandBuffer();
        const enc = cb_cmd.compute(.serial);
        try pipes.nax.?.encodeRepack(enc, dummy_mat, rep, 0);
        enc.end();
        cb_cmd.commit();
        cb_cmd.wait();
        if (cb_cmd.failure() != null) return error.GpuFailed;
        trellis_buf = rep;
        repacked_buf = rep;
    } else {
        trellis_buf = try io_mod.allocBuf(owned, gpa, device, t_bytes);
        @memcpy(trellis_buf.contents()[0..t_bytes], t_sl.bytes);
    }

    const su_h_key = try std.fmt.bufPrint(&kbuf, "{s}.suh", .{module});
    const su_signs = !r.contains(su_h_key);
    const su_sl = if (!su_signs) try r.get(su_h_key) else try r.get(try std.fmt.bufPrint(&kbuf, "{s}.su", .{module}));
    if (!exl3_moe.validScaleBytes(K, su_signs, su_sl.bytes.len)) return error.BadExl3Trellis;
    const su_buf = try io_mod.allocBuf(owned, gpa, device, su_sl.bytes.len);
    @memcpy(su_buf.contents()[0..su_sl.bytes.len], su_sl.bytes);

    const sv_h_key = try std.fmt.bufPrint(&kbuf, "{s}.svh", .{module});
    const sv_signs = !r.contains(sv_h_key);
    const sv_sl = if (!sv_signs) try r.get(sv_h_key) else try r.get(try std.fmt.bufPrint(&kbuf, "{s}.sv", .{module}));
    if (!exl3_moe.validScaleBytes(N, sv_signs, sv_sl.bytes.len)) return error.BadExl3Trellis;
    const sv_buf = try io_mod.allocBuf(owned, gpa, device, sv_sl.bytes.len);
    @memcpy(sv_buf.contents()[0..sv_sl.bytes.len], sv_sl.bytes);

    const matrix = exl3.Matrix{
        .trellis = .{ .buffer = trellis_buf, .offset = 0 },
        .suh = .{ .buffer = su_buf, .offset = 0 },
        .svh = .{ .buffer = sv_buf, .offset = 0 },
        .k = K,
        .n = N,
        .width = width,
        .codebook = cb,
        .suh_format = if (su_signs) .packed_signs else .f16,
        .svh_format = if (sv_signs) .packed_signs else .f16,
    };
    try matrix.validate();
    return .{
        .matrix = matrix,
        .repacked = repacked_buf,
        .kind = kind,
        .k = K,
        .n = N,
    };
}

test "EXL3 dense host dispatch validation and scratch sizing cover 6 bpw and 5 bpw shapes" {
    const t = std.testing;
    try t.expect(validPartDispatch(1, 4096, 8192, 4096, 24576));
    try t.expect(validPartDispatch(64, 10240, 4096, 10240, 4096));
    try t.expect(!validPartDispatch(0, 4096, 8192, 4096, 8192));
    try t.expect(!validPartDispatch(1, 4096, 576, 4096, 576));
    try t.expect(!validPartDispatch(1, 4096, 8192, 2048, 8192));
    try t.expect(!validPartDispatch(1, 4096, 8192, 4096, 4096));

    // Ling-3.3 widest dense EXL3 shapes: K=10240, N=12288.
    const sc1 = scratchBytes(10240, 12288, 1);
    try t.expectEqual(@as(usize, 10240 * 2 + 12288 * 4), sc1);
    const sc32 = scratchBytes(10240, 12288, 32);
    try t.expectEqual(@as(usize, 32 * (10240 * 2 + 12288 * 4)), sc32);
    const sc64 = scratchBytes(10240, 12288, 64);
    try t.expect(sc64 >= 64 * (10240 * 2 + 12288 * 4));
    try t.expect(sc64 >= (try exl3_nax_int8.scratchBytes(10240, 12288, 64)));
    try t.expectEqual(@as(usize, 0), scratchBytes(0, 4096, 1));

    // Both 6.0 bpw (halves=12) and 5.0 bpw (halves=10) map to NAX FastKind.
    try t.expectEqual(exl3_nax.FastKind.mul1_12, exl3_nax.FastKind.from(.mul1, 12).?);
    try t.expectEqual(exl3_nax.FastKind.mul1_10, exl3_nax.FastKind.from(.mul1, 10).?);
}
