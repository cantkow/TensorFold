//! Native Metal 4 NAX EXL3 loader, dense/routed dispatch, and trellis token embedding for Hy4-flash.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const sources = @import("kernel_sources");
const cfg = @import("config.zig");
const exl3_weights = @import("exl3_weights.zig");
const x3 = @import("../../core/exl3_projection.zig");
const x3_fast = @import("../../core/exl3_fast.zig");
const x3_nax = @import("../../core/exl3_nax.zig");
const x3_nax_moe = @import("../../core/exl3_nax_moe.zig");
const dense = @import("metal_dense.zig");

const Ref = dense.Ref;

pub const NaxEntry = struct {
    kind: x3_nax.FastKind,
    buf: mtl.Buffer,
    off: usize,
};

pub const Linear = struct {
    m: x3.Matrix,
    n_logical: u32,
};

pub const Embed = struct {
    trellis: mtl.Buffer,
    signs: mtl.Buffer,
    hidden: u32,
    groups: u32,
    k_bits: u32,
    words_per_group: u32,
    vocab_size: u32,
};

pub const RoutedExperts = struct {
    backing: mtl.Buffer,
    desc: mtl.Buffer,
    kind: x3_nax_moe.MoeKind,
    count: u32,

    pub fn deinit(self: *RoutedExperts) void {
        self.desc.deinit();
        self.backing.deinit();
        self.* = undefined;
    }
};

const EmbedArgs = extern struct {
    rows: u32,
    hidden: u32,
    groups: u32,
    k_bits: u32,
    words_per_group: u32,
    vocab_size: u32,
};

const SliceArgs = extern struct {
    rows: u32,
    src_stride: u32,
    dst_stride: u32,
    pad0: u32 = 0,
};

/// Convert any BF16, F16, or F32 tensor into owned BF16 bytes.
pub fn asBf16(a: std.mem.Allocator, t: core.checkpoint_host.Tensor) ![]u8 {
    switch (t.dtype) {
        .bf16 => return a.dupe(u8, t.bytes),
        .f16 => {
            const count = t.bytes.len / 2;
            const out = try a.alloc(u8, count * 2);
            for (0..count) |i| {
                const h: f16 = @bitCast(std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little));
                std.mem.writeInt(u16, out[2 * i ..][0..2], core.quant.convert.bf16(@floatCast(h)), .little);
            }
            return out;
        },
        .f32 => {
            const count = t.bytes.len / 4;
            const out = try a.alloc(u8, count * 2);
            for (0..count) |i| {
                const f: f32 = @bitCast(std.mem.readInt(u32, t.bytes[4 * i ..][0..4], .little));
                std.mem.writeInt(u16, out[2 * i ..][0..2], core.quant.convert.bf16(f), .little);
            }
            return out;
        },
        else => return error.BadTensorDType,
    }
}

pub fn uploadBf16Tensor(b: *dense.Buffers, ck: *core.Checkpoint, name: []const u8, shape: []const usize) !mtl.Buffer {
    const t = try ck.get(name);
    if (t.rank != shape.len) return error.BadTensorShape;
    for (shape, 0..) |dim, i| if (t.shape[i] != dim) return error.BadTensorShape;
    if (t.dtype == .bf16) return b.upload(t.bytes);
    const converted = try asBf16(b.a, t);
    defer b.a.free(converted);
    return b.upload(converted);
}

pub fn uploadBf16Linear(b: *dense.Buffers, ck: *core.Checkpoint, name: []const u8, n: u32, k: u32) !dense.Linear {
    const buf = try uploadBf16Tensor(b, ck, name, &.{ n, k });
    return .{ .bf16 = .{ .w = buf, .n = n, .k = k } };
}

pub fn loadLinear(b: *dense.Buffers, ck: *core.Checkpoint, prefix: []const u8, k: usize, n_logical: usize) !Linear {
    const p = try exl3_weights.readLinear(ck, prefix, k, n_logical);
    const trellis = try b.upload(p.parts.trellis.bytes);
    const suh = try b.upload(p.parts.suh.bytes);
    const svh = try b.upload(p.parts.svh.bytes);
    const m: x3.Matrix = .{
        .trellis = .{ .buffer = trellis },
        .suh = .{ .buffer = suh },
        .svh = .{ .buffer = svh },
        .k = p.geometry.k(),
        .n = p.geometry.n(),
        .width = .{ .halves = @intCast(p.geometry.k2()) },
        .codebook = .mul1,
        .suh_format = .f16,
        .svh_format = .f16,
    };
    try m.validate();
    return .{ .m = m, .n_logical = @intCast(n_logical) };
}

pub fn loadEmbed(b: *dense.Buffers, ck: *core.Checkpoint, vocab: u32, hidden: u32) !Embed {
    const trellis = try ck.get("model.embed_tokens.trellis");
    const signs = try ck.get("model.embed_tokens.signs");
    if (trellis.dtype != .i16 or trellis.rank != 2 or trellis.shape[0] != vocab) return error.BadHy4Embed;
    if (signs.dtype != .f16 or signs.rank != 2 or signs.shape[1] != 256) return error.BadHy4Embed;
    const groups = signs.shape[0];
    if (groups == 0 or groups * 256 < hidden) return error.BadHy4Embed;
    const row_words = trellis.shape[1];
    if (row_words % groups != 0) return error.BadHy4Embed;
    const words_per_group = row_words / groups;
    if (words_per_group < 2 or (words_per_group - 1) % 16 != 0) return error.BadHy4Embed;
    const k_bits = (words_per_group - 1) / 16;
    if (k_bits == 0 or k_bits > 8) return error.BadHy4Embed;
    return .{
        .trellis = try b.upload(trellis.bytes),
        .signs = try b.upload(signs.bytes),
        .hidden = hidden,
        .groups = @intCast(groups),
        .k_bits = @intCast(k_bits),
        .words_per_group = @intCast(words_per_group),
        .vocab_size = vocab,
    };
}

fn align256(v: usize) usize {
    return (v + 255) & ~@as(usize, 255);
}

pub fn loadRoutedExperts(a: std.mem.Allocator, device: mtl.Device, ck: *core.Checkpoint, layer: u32, t: cfg.Text) !RoutedExperts {
    const count: usize = t.n_routed_experts;
    const latent: usize = t.routed_expert_hidden_size;
    const inner: usize = t.moe_intermediate_size;
    const experts = try a.alloc(exl3_weights.Expert, count);
    defer a.free(experts);

    var total_bytes: usize = 0;
    var kind: ?x3_nax_moe.MoeKind = null;
    for (0..count) |e_idx| {
        const exp = try exl3_weights.readExpert(ck, layer, e_idx, latent, inner);
        experts[e_idx] = exp;
        inline for (.{ exp.gate, exp.up, exp.down }) |p| {
            const knd = x3_nax_moe.MoeKind.from(.mul1, @intCast(p.geometry.k2())) orelse return error.UnsupportedExl3Width;
            if (kind) |prev| {
                if (prev != knd) return error.UnsupportedExl3Width;
            } else kind = knd;
            total_bytes += align256(p.parts.trellis.bytes.len);
            total_bytes += align256(p.parts.suh.bytes.len);
            total_bytes += align256(p.parts.svh.bytes.len);
        }
    }

    const backing = try device.buffer(total_bytes, mtl.ResourceOptions.shared);
    errdefer backing.deinit();
    const dst = backing.slice(u8, total_bytes);
    const desc_count = count * 3;
    const desc_buf = try device.buffer(desc_count * @sizeOf(x3.ExpertDescriptor), mtl.ResourceOptions.shared);
    errdefer desc_buf.deinit();
    const descs = desc_buf.slice(x3.ExpertDescriptor, desc_count);

    var off: usize = 0;
    const packProj = struct {
        fn run(buf: mtl.Buffer, raw: []u8, cursor: *usize, p: exl3_weights.Projection) !x3.ExpertDescriptor {
            const t_off = cursor.*;
            @memcpy(raw[t_off..][0..p.parts.trellis.bytes.len], p.parts.trellis.bytes);
            cursor.* += align256(p.parts.trellis.bytes.len);
            const su_off = cursor.*;
            @memcpy(raw[su_off..][0..p.parts.suh.bytes.len], p.parts.suh.bytes);
            cursor.* += align256(p.parts.suh.bytes.len);
            const sv_off = cursor.*;
            @memcpy(raw[sv_off..][0..p.parts.svh.bytes.len], p.parts.svh.bytes);
            cursor.* += align256(p.parts.svh.bytes.len);
            const m: x3.Matrix = .{
                .trellis = .{ .buffer = buf, .offset = t_off },
                .suh = .{ .buffer = buf, .offset = su_off },
                .svh = .{ .buffer = buf, .offset = sv_off },
                .k = p.geometry.k(),
                .n = p.geometry.n(),
                .width = .{ .halves = @intCast(p.geometry.k2()) },
                .codebook = .mul1,
                .suh_format = .f16,
                .svh_format = .f16,
            };
            return x3.descriptor(m);
        }
    }.run;

    for (experts, 0..) |exp, e_idx| {
        descs[e_idx] = try packProj(backing, dst, &off, exp.gate);
        descs[count + e_idx] = try packProj(backing, dst, &off, exp.up);
        descs[2 * count + e_idx] = try packProj(backing, dst, &off, exp.down);
    }

    return .{
        .backing = backing,
        .desc = desc_buf,
        .kind = kind orelse return error.UnsupportedExl3Width,
        .count = @intCast(count),
    };
}

/// Scratch bytes needed for `encodeRouted` up to `max_rows` at `topk`, `hidden`, `inner`.
pub fn routedScratchBytes(hidden: usize, inner: usize, max_rows: usize, topk: usize) !usize {
    const slots = try std.math.mul(usize, max_rows, topk);
    const gu_slots = try std.math.mul(usize, slots, 2);
    const gu_part = try x3_fast.partialsOffset(hidden, inner, gu_slots);
    const dn_part = try x3_fast.partialsOffset(inner, hidden, slots);
    const tail_off = @max(gu_part, dn_part);
    const routes_bytes = x3_fast.align16(try std.math.mul(usize, gu_slots, 4));
    return std.math.add(usize, tail_off, routes_bytes * 2 + x3_nax_moe.planBytes(slots));
}

pub fn trellisKey(m: x3.Matrix) u64 {
    const base: u64 = if (@hasDecl(mtl.Buffer, "gpuAddress"))
        m.trellis.buffer.gpuAddress()
    else
        @intFromPtr(m.trellis.buffer.id);
    return base +% m.trellis.offset;
}

pub const Kernels = struct {
    proj: x3.Pipelines,
    fast: x3_fast.Pipelines,
    nax: ?x3_nax.Pipelines,
    nax_moe: ?x3_nax_moe.Pipelines,
    embed_pipe: mtl.Pipeline,
    slice_pipe: mtl.Pipeline,
    scratch: mtl.Buffer,
    kv_pad: mtl.Buffer,
    nax_bufs: std.ArrayList(mtl.Buffer) = .empty,
    nax_map: std.AutoHashMapUnmanaged(u64, NaxEntry) = .empty,
    nax_alloc: ?std.mem.Allocator = null,

    pub fn load(device: mtl.Device) !Kernels {
        var proj = try x3.Pipelines.load(device);
        errdefer proj.deinit();
        var fast = try x3_fast.Pipelines.load(device);
        errdefer fast.deinit();
        var nax: ?x3_nax.Pipelines = if (device.hasMetal4()) x3_nax.Pipelines.load(device) catch null else null;
        errdefer if (nax) |*n| n.deinit();
        var nax_moe: ?x3_nax_moe.Pipelines = if (device.hasMetal4()) x3_nax_moe.Pipelines.load(device) catch null else null;
        errdefer if (nax_moe) |*nm| nm.deinit();

        const aux_lib = try mtl.Library.fromSource(device, sources.hy4_flash_exl3_aux, mtl.CompileOptions.mlx());
        defer aux_lib.deinit();
        const embed_pipe = try mtl.Pipeline.init(device, aux_lib, "tf_hy4_embed_exl3", false);
        errdefer embed_pipe.deinit();
        const slice_pipe = try mtl.Pipeline.init(device, aux_lib, "tf_hy4_slice_rows", false);
        errdefer slice_pipe.deinit();

        // 104 MiB holds both 512-row NAX dense scratch (48 MiB) and 1-pass deq W_eff (up to 16384*3072*2 = 96 MiB).
        const scratch = try device.buffer(104 * 1024 * 1024, mtl.ResourceOptions.shared);
        errdefer scratch.deinit();
        // Padded kv_a_proj_with_mqa output [512, 640] BF16.
        const kv_pad = try device.buffer(512 * 640 * 2, mtl.ResourceOptions.shared);
        errdefer kv_pad.deinit();

        return .{
            .proj = proj,
            .fast = fast,
            .nax = nax,
            .nax_moe = nax_moe,
            .embed_pipe = embed_pipe,
            .slice_pipe = slice_pipe,
            .scratch = scratch,
            .kv_pad = kv_pad,
        };
    }

    pub fn deinit(self: *Kernels) void {
        for (self.nax_bufs.items) |b| b.deinit();
        if (self.nax_alloc) |a| {
            self.nax_bufs.deinit(a);
            self.nax_map.deinit(a);
        }
        self.kv_pad.deinit();
        self.scratch.deinit();
        self.slice_pipe.deinit();
        self.embed_pipe.deinit();
        if (self.nax_moe) |*nm| nm.deinit();
        if (self.nax) |*n| n.deinit();
        self.fast.deinit();
        self.proj.deinit();
    }

    /// One-shot GPU K-repack of dense EXL3 matrices for Metal 4 NAX tensor-op projections.
    pub fn prepareNaxMatrices(self: *Kernels, a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, matrices: []const x3.Matrix) !void {
        const np = if (self.nax) |*n| n else return;
        const max_chunk: usize = 1 << 30;
        const Item = struct { m: x3.Matrix, kind: x3_nax.FastKind, buf_idx: usize, off: usize };
        var items: std.ArrayList(Item) = .empty;
        defer items.deinit(a);
        var chunk_sizes: std.ArrayList(usize) = .empty;
        defer chunk_sizes.deinit(a);
        var cur_off: usize = 0;

        for (matrices) |m| {
            if (m.k % 128 != 0 or m.n % 32 != 0) continue;
            if (self.nax_map.contains(trellisKey(m))) continue;
            const kind = x3_nax.FastKind.from(m.codebook, m.width.halves) orelse continue;
            const bytes = std.mem.alignForward(usize, try m.storageBytes(), 256);
            if (cur_off > 0 and cur_off + bytes > max_chunk) {
                try chunk_sizes.append(a, cur_off);
                cur_off = 0;
            }
            try items.append(a, .{ .m = m, .kind = kind, .buf_idx = chunk_sizes.items.len, .off = cur_off });
            cur_off += bytes;
        }
        if (items.items.len == 0) return;
        try chunk_sizes.append(a, cur_off);

        self.nax_alloc = a;
        const base_buf_idx = self.nax_bufs.items.len;
        try self.nax_bufs.ensureUnusedCapacity(a, chunk_sizes.items.len);
        var total_bytes: u64 = 0;
        for (chunk_sizes.items) |sz| {
            const b = try device.buffer(sz, mtl.ResourceOptions.shared);
            self.nax_bufs.appendAssumeCapacity(b);
            total_bytes += sz;
        }
        try self.nax_map.ensureUnusedCapacity(a, @intCast(items.items.len));
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        for (items.items) |it| {
            const dst = self.nax_bufs.items[base_buf_idx + it.buf_idx];
            try np.encodeRepack(enc, it.m, dst, it.off);
            self.nax_map.putAssumeCapacity(trellisKey(it.m), .{ .kind = it.kind, .buf = dst, .off = it.off });
        }
        enc.end();
        cb.commit();
        cb.wait();
        std.log.info("hy4 exl3 metal: NAX repacked {d} dense matrices ({d} MiB)", .{ items.items.len, total_bytes >> 20 });
    }

    pub fn encodeEmbed(self: *const Kernels, e: mtl.ComputeEncoder, w: Embed, ids: Ref, out: Ref, rows: u32) void {
        const args: EmbedArgs = .{
            .rows = rows,
            .hidden = w.hidden,
            .groups = w.groups,
            .k_bits = w.k_bits,
            .words_per_group = w.words_per_group,
            .vocab_size = w.vocab_size,
        };
        e.setPipeline(self.embed_pipe);
        e.setBuffer(ids.buffer, ids.offset, 0);
        e.setBuffer(w.trellis, 0, 1);
        e.setBuffer(w.signs, 0, 2);
        e.setBuffer(out.buffer, out.offset, 3);
        e.setValue(args, 4);
        e.dispatchGroups(mtl.Size.of(w.groups, rows, 1), mtl.Size.of(256, 1, 1));
    }

    fn encodeMat(self: *const Kernels, e: mtl.ComputeEncoder, m: x3.Matrix, x: Ref, y: Ref, rows: u32) !void {
        const xv: x3.View = .{ .buffer = x.buffer, .offset = x.offset };
        const yv: x3.View = .{ .buffer = y.buffer, .offset = y.offset };
        const sv: x3.View = .{ .buffer = self.scratch, .offset = 0 };
        if (self.nax) |*np| {
            // Fast 1-pass Hadamard dequant + native Metal 4 BF16 matmul2d(64,128) for large prompt chunks.
            if (rows >= 256 and m.k % 128 == 0 and m.n % 128 == 0) {
                if (x3_nax.FastKind.from(m.codebook, m.width.halves)) |kind| {
                    const need = std.math.mul(usize, m.n, m.k * 2) catch std.math.maxInt(usize);
                    if (need <= self.scratch.length()) {
                        try np.encodeDeqProj(e, m, kind, xv, yv, sv, rows, false);
                        return;
                    }
                }
            }
            if (self.nax_map.get(trellisKey(m))) |entry| {
                const r: x3.Rows = .{ .count = rows, .x_stride = m.k, .y_stride = m.n, .output = .bf16 };
                try np.encode(&self.proj, e, m, entry.kind, entry.buf, entry.off, xv, yv, sv, r);
                return;
            }
        }
        const r: x3.Rows = .{ .count = rows, .x_stride = m.k, .y_stride = m.n, .output = .bf16 };
        try x3.encode(&self.proj, e, m, xv, yv, sv, r);
        e.barrier();
    }

    pub fn encodeLinear(self: *const Kernels, e: mtl.ComputeEncoder, lin: Linear, x: Ref, y: Ref, rows: u32) !void {
        if (lin.m.n == lin.n_logical) {
            return self.encodeMat(e, lin.m, x, y, rows);
        }
        const pad_ref: Ref = .{ .buffer = self.kv_pad };
        try self.encodeMat(e, lin.m, x, pad_ref, rows);
        const sa: SliceArgs = .{
            .rows = rows,
            .src_stride = @intCast(lin.m.n),
            .dst_stride = lin.n_logical,
        };
        e.setPipeline(self.slice_pipe);
        e.setBuffer(self.kv_pad, 0, 0);
        e.setBuffer(y.buffer, y.offset, 1);
        e.setValue(sa, 2);
        e.dispatchThreads(mtl.Size.of(lin.n_logical, rows, 1), mtl.Size.of(128, 1, 1));
        e.barrier();
    }

    pub fn encodeRouted(
        self: *const Kernels,
        e: mtl.ComputeEncoder,
        exp: *const RoutedExperts,
        picks: mtl.Buffer,
        x: Ref,
        pair_outputs: mtl.Buffer,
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

        // Indirect pointers inside `exp.desc` address `exp.backing`; declare it for both warm() and served passes.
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
        const down_desc: x3.View = .{ .buffer = exp.desc, .offset = @as(usize, exp.count) * 2 * @sizeOf(x3.ExpertDescriptor) };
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

        const gu_sums_off = try x3_fast.sumsOffset(hidden, gu_slots);
        const gu_sums_gate: x3.View = .{ .buffer = moe_scratch, .offset = gu_sums_off };
        const gu_sums_up: x3.View = .{ .buffer = moe_scratch, .offset = gu_sums_off + slots * inner * 4 };
        nm.encodeMatmul(e, exp.kind, scratch_v, gate_desc, plan, gu_sums_gate, @intCast(slots), hidden, inner, exp.count, mode, true);

        // Unweighted clamped SwiGLU + BF16 + down suh Hadamard pre-rotation (Hy4 weights FP32 down outputs in tf_hy4_routed_sum).
        x3_fast.encode.encodeRotSwiGLUPreRotate(
            &self.fast,
            e,
            gu_sums_gate,
            gu_sums_up,
            picks_v, // unused when weighted == 0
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

        const dn_sums_off = try x3_fast.sumsOffset(inner, slots);
        const dn_sums: x3.View = .{ .buffer = moe_scratch, .offset = dn_sums_off };
        nm.encodeMatmul(e, exp.kind, scratch_v, down_desc, plan, dn_sums, @intCast(slots), inner, hidden, exp.count, mode, false);

        // Indexed rotate_out -> FP32 pair_outputs [slots, hidden], ready for tf_hy4_routed_sum.
        const out_args: x3.Args = .{
            .k = inner,
            .n = hidden,
            .rows = @intCast(slots),
            .halves = 0,
            .codebook = 0,
            .su_signs = 0,
            .sv_signs = 0,
            .has_bias = 0,
            .output_f32 = 1,
            .input_ids = 0,
            .output_ids = 0,
            .routed = 0,
            .expert_id = 0,
            .repeat = 1,
            .indexed = 1,
            .experts = exp.count,
            .x_stride = inner,
            .y_stride = hidden,
            .tile_k_stride = 0,
            .tile_n_stride = 0,
        };
        e.setPipeline(self.proj.rotate_out);
        x3.bind(e, dn_sums, 0);
        x3.bind(e, scratch_v, 1);
        x3.bind(e, scratch_v, 2);
        e.setBuffer(pair_outputs, 0, 3);
        e.setValue(out_args, 4);
        x3.bind(e, picks_v, 5);
        x3.bind(e, picks_v, 6);
        x3.bind(e, down_desc, 7);
        e.dispatchGroups(mtl.Size.of(hidden / 128, slots, 1), mtl.Size.of(32, 1, 1));
    }
};
