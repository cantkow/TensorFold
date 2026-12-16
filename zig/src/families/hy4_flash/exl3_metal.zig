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

const RotOutTruncArgs = extern struct {
    rows: u32,
    n_padded: u32,
    n_logical: u32,
    sv_signs: u32,
    has_bias: u32,
    pad0: u32 = 0,
};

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

pub const WaveItem = struct {
    lin: Linear,
    x: Ref,
    y: Ref,
};

pub fn WavePlan(comptime cap: usize) type {
    return struct {
        len: usize = 0,
        items: [cap]WaveItem = undefined,
        entries: [cap]NaxEntry = undefined,
        rot_off: [cap]usize = undefined,
        sum_off: [cap]usize = undefined,
        used_bytes: usize = 0,
    };
}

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

/// Scratch bytes needed for `encodeRouted` / `encodeRoutedPrefillP32Rot` up to `max_rows` at `topk`, `hidden`, `inner`.
pub fn routedScratchBytes(hidden: usize, inner: usize, max_rows: usize, topk: usize) !usize {
    const slots = try std.math.mul(usize, max_rows, topk);
    const gu_slots = try std.math.mul(usize, slots, 2);
    const gu_part = try x3_fast.partialsOffset(hidden, inner, gu_slots);
    const dn_part = try x3_fast.partialsOffset(inner, hidden, slots);
    const tail_off = @max(gu_part, dn_part);
    const routes_bytes = x3_fast.align16(try std.math.mul(usize, gu_slots, 4));
    const decode_need = try std.math.add(usize, tail_off, routes_bytes * 2 + x3_nax_moe.planBytes(slots));
    if (max_rows < 256) return decode_need;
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
    rot_out_trunc: mtl.Pipeline,
    norm_rot_in: mtl.Pipeline,
    swiglu_prerot: mtl.Pipeline,
    routed_combine_prerot: mtl.Pipeline,
    moe_swiglu_prerot_bf: mtl.Pipeline,
    eout_combine: mtl.Pipeline,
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
        const rot_out_trunc = try mtl.Pipeline.init(device, aux_lib, "tf_hy4_exl3_rotate_out_trunc", false);
        errdefer rot_out_trunc.deinit();
        const norm_rot_in = try mtl.Pipeline.init(device, aux_lib, "tf_hy4_exl3_norm_rot_in", false);
        errdefer norm_rot_in.deinit();
        const swiglu_prerot = try mtl.Pipeline.init(device, aux_lib, "tf_hy4_exl3_swiglu_prerotate", false);
        errdefer swiglu_prerot.deinit();
        const routed_combine_prerot = try mtl.Pipeline.init(device, aux_lib, "tf_hy4_exl3_routed_combine_prerotate", false);
        errdefer routed_combine_prerot.deinit();
        const moe_swiglu_prerot_bf = try mtl.Pipeline.init(device, aux_lib, "tf_hy4_exl3_moe_swiglu_prerot_bf", false);
        errdefer moe_swiglu_prerot_bf.deinit();
        const eout_combine = try mtl.Pipeline.init(device, aux_lib, "tf_hy4_exl3_eout_combine", false);
        errdefer eout_combine.deinit();

        // 152 MiB holds concurrent 512-row deq W_eff waves (e.g. q_a+kv_a+gates = 105.75 MiB, dense gate+up = 144 MiB).
        const scratch = try device.buffer(152 * 1024 * 1024, mtl.ResourceOptions.shared);
        errdefer scratch.deinit();
        // Padded kv_a_proj_with_mqa output [512, 640] BF16 for prefill bf_gemm.
        const kv_pad = try device.buffer(512 * 640 * 2, mtl.ResourceOptions.shared);
        errdefer kv_pad.deinit();

        return .{
            .proj = proj,
            .fast = fast,
            .nax = nax,
            .nax_moe = nax_moe,
            .embed_pipe = embed_pipe,
            .slice_pipe = slice_pipe,
            .rot_out_trunc = rot_out_trunc,
            .norm_rot_in = norm_rot_in,
            .swiglu_prerot = swiglu_prerot,
            .routed_combine_prerot = routed_combine_prerot,
            .moe_swiglu_prerot_bf = moe_swiglu_prerot_bf,
            .eout_combine = eout_combine,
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
        self.eout_combine.deinit();
        self.moe_swiglu_prerot_bf.deinit();
        self.routed_combine_prerot.deinit();
        self.swiglu_prerot.deinit();
        self.norm_rot_in.deinit();
        self.rot_out_trunc.deinit();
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

    /// Direct Metal 4 BF16 GEMM (matmul2d 64x128) for unquantized BF16 projections (Engram, indexer).
    pub fn encodeBfGemmNoBarrier(self: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: mtl.Buffer, y: Ref, rows: u32, n: u32, k: u32) bool {
        const np = if (self.nax) |*p| p else return false;
        if (n % 128 != 0 or k % 128 != 0) return false;
        const args: x3_nax.BfGemmArgs = .{
            .rows = rows,
            .k = k,
            .n = n,
            .x_stride = k,
            .y_stride = n,
            .has_bias = 0,
            .output_f32 = 0,
        };
        e.setPipeline(np.bf_gemm);
        e.setBuffer(x.buffer, x.offset, 0);
        e.setBuffer(w, 0, 1);
        e.setBuffer(w, 0, 2); // unused when has_bias == 0
        e.setBuffer(y.buffer, y.offset, 3);
        e.setValue(args, 4);
        e.dispatchGroups(mtl.Size.of(n / 128, (rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
        return true;
    }

    pub fn encodeSliceRowsNoBarrier(self: *const Kernels, e: mtl.ComputeEncoder, src: mtl.Buffer, y: Ref, rows: u32, src_stride: u32, dst_stride: u32) void {
        const sa: SliceArgs = .{
            .rows = rows,
            .src_stride = src_stride,
            .dst_stride = dst_stride,
        };
        e.setPipeline(self.slice_pipe);
        e.setBuffer(src, 0, 0);
        e.setBuffer(y.buffer, y.offset, 1);
        e.setValue(sa, 2);
        e.dispatchThreads(mtl.Size.of(dst_stride, rows, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn encodeRotOutTruncNoBarrier(self: *const Kernels, e: mtl.ComputeEncoder, lin: Linear, sums: x3.View, y: Ref, rows: u32) void {
        const bias = lin.m.bias orelse lin.m.svh;
        const args: RotOutTruncArgs = .{
            .rows = rows,
            .n_padded = @intCast(lin.m.n),
            .n_logical = lin.n_logical,
            .sv_signs = @intFromBool(lin.m.svh_format == .packed_signs),
            .has_bias = @intFromBool(lin.m.bias != null),
        };
        e.setPipeline(self.rot_out_trunc);
        x3.bind(e, sums, 0);
        x3.bind(e, lin.m.svh, 1);
        x3.bind(e, bias, 2);
        e.setBuffer(y.buffer, y.offset, 3);
        e.setValue(args, 4);
        const width: usize = (lin.m.n / 128 + 3) / 4;
        e.dispatchGroups(mtl.Size.of(width, rows, 1), mtl.Size.of(128, 1, 1));
    }

    /// Selects row-invariant grid Split-K for narrow-N (`n <= 3072`) decode projections (`rows <= 16`) to eliminate 80-core GPU tail waves.
    pub fn naxSplits(lin: Linear, rows: u32) u32 {
        if (rows == 0 or rows > 16 or lin.m.n > 3072 or lin.m.n != lin.n_logical) return 1;
        const kt = lin.m.k / 16;
        if (kt % 64 == 0) return 4;
        if (kt % 48 == 0) return 3;
        if (kt % 32 == 0) return 2;
        return 1;
    }

    pub fn encodeLinearRotOutSplitsNoBarrier(self: *const Kernels, e: mtl.ComputeEncoder, lin: Linear, sums: x3.View, y: Ref, rows: u32, splits: u32) !void {
        if (splits > 1 and lin.m.n == lin.n_logical) {
            const r: x3.Rows = .{ .count = rows, .x_stride = lin.m.k, .y_stride = lin.m.n, .output = .bf16 };
            try x3_fast.encode.encodeDenseRotateOutReduceNoBarrier(&self.fast, e, lin.m, sums, .{ .buffer = y.buffer, .offset = y.offset }, r, splits);
            return;
        }
        return self.encodeLinearRotOutNoBarrier(e, lin, sums, y, rows);
    }

    pub fn encodeLinearRotOutNoBarrier(self: *const Kernels, e: mtl.ComputeEncoder, lin: Linear, sums: x3.View, y: Ref, rows: u32) !void {
        if (lin.m.n == lin.n_logical) {
            const r: x3.Rows = .{ .count = rows, .x_stride = lin.m.k, .y_stride = lin.m.n, .output = .bf16 };
            try x3_fast.encode.encodeDenseRotateOutNoBarrier(&self.fast, e, lin.m, sums, .{ .buffer = y.buffer, .offset = y.offset }, r);
        } else {
            self.encodeRotOutTruncNoBarrier(e, lin, sums, y, rows);
        }
    }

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

    /// Plans disjoint scratch offsets for a concurrent NAX decode wave (`rows < 256`). Returns null to use fallback.
    pub fn planNaxWave(self: *const Kernels, comptime cap: usize, items: []const WaveItem, rows: u32) ?WavePlan(cap) {
        if (self.nax == null or rows == 0 or rows >= 256 or items.len == 0 or items.len > cap) return null;
        var plan: WavePlan(cap) = .{ .len = items.len };
        var cursor: usize = 0;
        for (items, 0..) |it, i| {
            const entry = self.nax_map.get(trellisKey(it.lin.m)) orelse return null;
            const rot_bytes = align256(std.math.mul(usize, rows, it.lin.m.k * 2) catch return null);
            const sum_bytes = align256(std.math.mul(usize, rows, it.lin.m.n * 4) catch return null);
            plan.items[i] = it;
            plan.entries[i] = entry;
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
            np.encodeMatmulNoBarrier(
                e,
                it.lin.m,
                entry.kind,
                entry.buf,
                entry.off,
                .{ .buffer = self.scratch, .offset = plan.rot_off[i] },
                .{ .buffer = self.scratch, .offset = plan.sum_off[i] },
                rows,
            );
        }
    }

    pub fn encodeWaveRotOutNoBarrier(self: *const Kernels, e: mtl.ComputeEncoder, comptime cap: usize, plan: *const WavePlan(cap), rows: u32) !void {
        for (0..plan.len) |i| {
            const it = plan.items[i];
            try self.encodeLinearRotOutNoBarrier(e, it.lin, .{ .buffer = self.scratch, .offset = plan.sum_off[i] }, it.y, rows);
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
        pre_norm: ?struct { gain: mtl.Buffer, eps: f32, norm_out: Ref },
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

    /// Fused EXL3 SwiGLU MLP: for `rows < 256` uses 5 NAX waves (gate+up -> swiglu_prerot -> down); for `rows >= 256` uses concurrent deq/bf_gemm.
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
                const splits = naxSplits(lin, rows);
                const rot_bytes = align256(std.math.mul(usize, rows, m.k * 2) catch std.math.maxInt(usize));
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
        shared_down_after_rot: ?struct { lin: Linear, entry: NaxEntry, rot_off: usize, sum_off: usize, splits: u32, out: Ref },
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

    /// Sliced BN=128 SK=1 `p32_rot` routed MoE prefill (fused in-register Hadamard128 rotate_out -> BF16, 1x input read via `rot_in_gu`).
    /// Optionally overlaps `shared_down` (`deq` + `bf_gemm`) into `self.scratch` for zero extra barriers.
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
        shared_down: ?struct { lin: Linear, kind: x3_nax.FastKind, x: Ref, y: Ref },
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
};
