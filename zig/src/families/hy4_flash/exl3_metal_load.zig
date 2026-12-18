//! EXL3 checkpoint weight loaders and NAX matrix preparation for Hy4-flash on Metal.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const cfg = @import("config.zig");
const exl3_weights = @import("exl3_weights.zig");
const x3 = @import("../../core/exl3_projection.zig");
const x3_fast = @import("../../core/exl3_fast.zig");
const x3_nax = @import("../../core/exl3_nax.zig");
const x3_nax_moe = @import("../../core/exl3_nax_moe.zig");
const dense = @import("metal_dense.zig");
const xm = @import("exl3_metal.zig");

const Linear = xm.Linear;
const Embed = xm.Embed;
const RoutedExperts = xm.RoutedExperts;
const Kernels = xm.Kernels;
const align256 = xm.align256;
const trellisKey = xm.trellisKey;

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
        .codebook = p.codebook,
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
            const knd = x3_nax_moe.MoeKind.from(p.codebook, @intCast(p.geometry.k2())) orelse return error.UnsupportedExl3Width;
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
                .codebook = p.codebook,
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

/// Scratch bytes needed for `encodeRouted` / `encodeRoutedPrefillP32Rot` up to `max_rows` at `topk`, `hidden`, `inner`.
pub fn routedScratchBytes(hidden: usize, inner: usize, max_rows: usize, topk: usize) !usize {
    const decode_rows = @min(max_rows, 255);
    const decode_slots = try std.math.mul(usize, decode_rows, topk);
    const gu_slots = try std.math.mul(usize, decode_slots, 2);
    const gu_part = try x3_fast.partialsOffset(hidden, inner, gu_slots);
    const dn_part = try x3_fast.partialsOffset(inner, hidden, decode_slots);
    const tail_off = @max(gu_part, dn_part);
    const routes_bytes = x3_fast.align16(try std.math.mul(usize, gu_slots, 4));
    const decode_need = try std.math.add(usize, tail_off, routes_bytes * 2 + x3_nax_moe.planBytes(decode_slots));
    if (max_rows < 256) return decode_need;
    const slots = try std.math.mul(usize, max_rows, topk);
    const cap: usize = x3_nax_moe.slice_cap_slots;
    var p32_need: usize = 0;
    p32_need += align256(cap * hidden * 2) * 2; // x_rot_gate + x_rot_up
    p32_need += align256(cap * inner * 2) * 2; // gate_out + up_out (BF16)
    p32_need += align256(slots * hidden * 2); // eout (BF16)
    p32_need += align256(x3_nax_moe.max_all_buckets * 16); // all_buckets
    p32_need += align256(slots * 4); // all_pairs
    p32_need += 256; // total_buckets
    p32_need += align256(x3_nax_moe.slice_buckets_step * 16); // slice_buckets
    p32_need += align256(cap * 4) * 4; // local_pairs, slice_picks, slice_wts, slice_rows
    p32_need += 256; // ind
    return @max(decode_need, p32_need);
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

/// Dequantize a 128-aligned EXL3 linear projection into [n_stored, k] BF16 on GPU when NAX supports it.
pub fn tryDequantizeBf16(self: *const Kernels, device: mtl.Device, queue: mtl.Queue, p: exl3_weights.Projection, dst: mtl.Buffer, dst_offset: usize) !bool {
    const np = if (self.nax) |*x| x else return false;
    const k = p.geometry.k();
    const n = p.geometry.n();
    if (k % 128 != 0 or n % 128 != 0) return false;
    const kind = x3_nax.FastKind.from(p.codebook, @intCast(p.geometry.k2())) orelse return false;
    const opts = mtl.ResourceOptions.shared;
    const trellis = try device.buffer(p.parts.trellis.bytes.len, opts);
    defer trellis.deinit();
    @memcpy(trellis.contents()[0..p.parts.trellis.bytes.len], p.parts.trellis.bytes);
    const suh = try device.buffer(p.parts.suh.bytes.len, opts);
    defer suh.deinit();
    @memcpy(suh.contents()[0..p.parts.suh.bytes.len], p.parts.suh.bytes);
    const svh = try device.buffer(p.parts.svh.bytes.len, opts);
    defer svh.deinit();
    @memcpy(svh.contents()[0..p.parts.svh.bytes.len], p.parts.svh.bytes);
    const m: x3.Matrix = .{
        .trellis = .{ .buffer = trellis },
        .suh = .{ .buffer = suh },
        .svh = .{ .buffer = svh },
        .k = k,
        .n = n,
        .width = .{ .halves = @intCast(p.geometry.k2()) },
        .codebook = p.codebook,
        .suh_format = .f16,
        .svh_format = .f16,
    };
    try m.validate();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    np.encodeDeqNoBarrier(e, m, kind, .{ .buffer = dst, .offset = dst_offset }) catch |err| {
        e.end();
        return err;
    };
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.Hy4GpuFailed;
    return true;
}
