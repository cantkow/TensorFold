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

pub const DraftHeadQ3 = struct {
    codes: mtl.Buffer,
    scales: mtl.Buffer,
    x_rot: mtl.Buffer,
    part_val: mtl.Buffer,
    part_idx: mtl.Buffer,
    n: u32,
    k: u32,
    n_tgs: u32,

    pub fn deinit(self: *DraftHeadQ3) void {
        self.part_idx.deinit();
        self.part_val.deinit();
        self.x_rot.deinit();
        self.scales.deinit();
        self.codes.deinit();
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

const Bf16GemvArgs = extern struct {
    rows: u32,
    n: u32,
    k: u32,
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
        splits: [cap]u32 = @splat(1),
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
    bf16_gemv_vec: mtl.Pipeline,
    qa_norm_rot_in: mtl.Pipeline,
    kva_cache_keys: mtl.Pipeline,
    draft_head_quant_q3: mtl.Pipeline,
    draft_correct_norm_rot_in: mtl.Pipeline,
    draft_down_add_rot_x: mtl.Pipeline,
    draft_add_rot_x: mtl.Pipeline,
    draft_head_argmax_q3: mtl.Pipeline,
    draft_argmax_reduce: mtl.Pipeline,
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
        const bf16_gemv_vec = try mtl.Pipeline.init(device, aux_lib, "tf_hy4_bf16_gemv_vec", false);
        errdefer bf16_gemv_vec.deinit();
        const qa_norm_rot_in = try mtl.Pipeline.init(device, aux_lib, "tf_hy4_exl3_qa_norm_rot_in", false);
        errdefer qa_norm_rot_in.deinit();
        const kva_cache_keys = try mtl.Pipeline.init(device, aux_lib, "tf_hy4_exl3_kva_cache_keys", false);
        errdefer kva_cache_keys.deinit();
        const draft_head_quant_q3 = try mtl.Pipeline.init(device, aux_lib, "tf_hy4_draft_head_quant_q3", false);
        errdefer draft_head_quant_q3.deinit();
        const draft_correct_norm_rot_in = try mtl.Pipeline.init(device, aux_lib, "tf_hy4_draft_correct_norm_rot_in", false);
        errdefer draft_correct_norm_rot_in.deinit();
        const draft_down_add_rot_x = try mtl.Pipeline.init(device, aux_lib, "tf_hy4_draft_down_add_rot_x", false);
        errdefer draft_down_add_rot_x.deinit();
        const draft_add_rot_x = try mtl.Pipeline.init(device, aux_lib, "tf_hy4_draft_add_rot_x", false);
        errdefer draft_add_rot_x.deinit();
        const draft_head_argmax_q3 = try mtl.Pipeline.init(device, aux_lib, "tf_hy4_draft_head_argmax_q3", false);
        errdefer draft_head_argmax_q3.deinit();
        const draft_argmax_reduce = try mtl.Pipeline.init(device, aux_lib, "tf_hy4_draft_argmax_reduce", false);
        errdefer draft_argmax_reduce.deinit();

        // 152 MiB holds concurrent prefill deq W_eff waves (e.g. q_a+kv_a+gates = 105.75 MiB, dense gate+up = 144 MiB).
        const scratch = try device.buffer(152 * 1024 * 1024, mtl.ResourceOptions.shared);
        errdefer scratch.deinit();
        // Padded kv_a_proj_with_mqa output [1024, 640] BF16 for prefill bf_gemm.
        const kv_pad = try device.buffer(1024 * 640 * 2, mtl.ResourceOptions.shared);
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
            .bf16_gemv_vec = bf16_gemv_vec,
            .qa_norm_rot_in = qa_norm_rot_in,
            .kva_cache_keys = kva_cache_keys,
            .draft_head_quant_q3 = draft_head_quant_q3,
            .draft_correct_norm_rot_in = draft_correct_norm_rot_in,
            .draft_down_add_rot_x = draft_down_add_rot_x,
            .draft_add_rot_x = draft_add_rot_x,
            .draft_head_argmax_q3 = draft_head_argmax_q3,
            .draft_argmax_reduce = draft_argmax_reduce,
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
        self.draft_argmax_reduce.deinit();
        self.draft_head_argmax_q3.deinit();
        self.draft_add_rot_x.deinit();
        self.draft_down_add_rot_x.deinit();
        self.draft_correct_norm_rot_in.deinit();
        self.draft_head_quant_q3.deinit();
        self.kva_cache_keys.deinit();
        self.qa_norm_rot_in.deinit();
        self.bf16_gemv_vec.deinit();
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
        return self.encodeBfGemmModeNoBarrier(e, x, w, y, rows, n, k, false);
    }

    /// Direct Metal 4 BF16 x BF16^T -> FP32 GEMM (matmul2d 64x128) for ViT projections.
    pub fn encodeBfGemmF32NoBarrier(self: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: mtl.Buffer, y: Ref, rows: u32, n: u32, k: u32) bool {
        return self.encodeBfGemmModeNoBarrier(e, x, w, y, rows, n, k, true);
    }

    fn encodeBfGemmModeNoBarrier(self: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: mtl.Buffer, y: Ref, rows: u32, n: u32, k: u32, output_f32: bool) bool {
        const np = if (self.nax) |*p| p else return false;
        if (n % 128 != 0 or k % 128 != 0) return false;
        const args: x3_nax.BfGemmArgs = .{
            .rows = rows,
            .k = k,
            .n = n,
            .x_stride = k,
            .y_stride = n,
            .has_bias = 0,
            .output_f32 = @intFromBool(output_f32),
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

    /// Dequantize a single 128-aligned EXL3 linear projection into row-major [n_stored, k] BF16 on GPU when NAX supports its codebook/bitwidth.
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

    /// Fused kv_a Split-K reduce + rotate_out_trunc + kv_norm + k_rope directly into KV cache (eliminates cacheKeys wave).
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

    pub fn encodeBf16GemvNoBarrier(self: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: mtl.Buffer, y: Ref, rows: u32, n: u32, k: u32) bool {
        if (rows == 0 or n == 0 or k == 0 or k % 4 != 0) return false;
        const args: Bf16GemvArgs = .{ .rows = rows, .n = n, .k = k };
        e.setPipeline(self.bf16_gemv_vec);
        e.setBuffer(x.buffer, x.offset, 0);
        e.setBuffer(w, 0, 1);
        e.setBuffer(y.buffer, y.offset, 2);
        e.setValue(args, 3);
        e.dispatchGroups(mtl.Size.of(n, rows, 1), mtl.Size.of(128, 1, 1));
        return true;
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

    /// One-shot startup build of an SLC-resident Hadamard-128 Q3 draft lm_head (138.3 MiB for Hy4-flash).
    /// Target verify always uses the full-precision lm_head, so exact greedy parity is unaffected.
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

    /// Fused DFly2 1-row hidden correction + SLC-resident Q3 lm_head + argmax directly into `out_tokens[out_col]`.
    /// Collapses 11 serial barriers down to 7 waves and cuts draft lm_head latency ~2x via SLC residency.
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
};
