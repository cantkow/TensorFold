//! Native Metal 4 NAX EXL3 loader, dense/routed dispatch, and trellis token embedding for Hy4-flash.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const exl3_weights = @import("exl3_weights.zig");
const x3 = @import("../../core/exl3_projection.zig");
const x3_fast = @import("../../core/exl3_fast.zig");
const x3_nax = @import("../../core/exl3_nax.zig");
const x3_nax_moe = @import("../../core/exl3_nax_moe.zig");
const dense = @import("metal_dense.zig");
const load_mod = @import("exl3_metal_load.zig");
const wave_mod = @import("exl3_metal_wave.zig");
const routed_mod = @import("exl3_metal_routed.zig");
const draft_mod = @import("exl3_metal_draft.zig");

pub const Ref = dense.Ref;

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

pub const PreNorm = struct { gain: mtl.Buffer, eps: f32, norm_out: Ref };
pub const SharedDownOverlap = struct { lin: Linear, entry: NaxEntry, rot_off: usize, sum_off: usize, splits: u32, out: Ref };
pub const SharedDownPrefill = struct { lin: Linear, kind: x3_nax.FastKind, x: Ref, y: Ref };

pub const asBf16 = load_mod.asBf16;
pub const uploadBf16Tensor = load_mod.uploadBf16Tensor;
pub const uploadBf16Linear = load_mod.uploadBf16Linear;
pub const loadLinear = load_mod.loadLinear;
pub const loadEmbed = load_mod.loadEmbed;
pub const loadRoutedExperts = load_mod.loadRoutedExperts;
pub const routedScratchBytes = load_mod.routedScratchBytes;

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

const Bf16GemvArgs = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    pad0: u32 = 0,
};

pub fn align256(v: usize) usize {
    return (v + 255) & ~@as(usize, 255);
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

    /// Row-invariant grid Split-K for narrow-N (n <= 3072) decode projections (rows <= 16) to cut tail waves.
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

    pub fn prepareNaxMatrices(self: *Kernels, a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, matrices: []const x3.Matrix) !void {
        return load_mod.prepareNaxMatrices(self, a, device, queue, matrices);
    }

    pub fn tryDequantizeBf16(self: *const Kernels, device: mtl.Device, queue: mtl.Queue, p: exl3_weights.Projection, dst: mtl.Buffer, dst_offset: usize) !bool {
        return load_mod.tryDequantizeBf16(self, device, queue, p, dst, dst_offset);
    }

    pub fn encodeSwigluPrerotNoBarrier(self: *const Kernels, e: mtl.ComputeEncoder, gate: Linear, up: Linear, down: Linear, gs: x3.View, us: x3.View, drot: x3.View, rows: u32) void {
        return wave_mod.encodeSwigluPrerotNoBarrier(self, e, gate, up, down, gs, us, drot, rows);
    }

    pub fn encodeNormRotInNoBarrier(self: *const Kernels, e: mtl.ComputeEncoder, x: Ref, gain: mtl.Buffer, eps: f32, norm_out: Ref, m0: x3.Matrix, rot0: x3.View, m1: ?x3.Matrix, rot1: x3.View, rows: u32, write_norm: bool) void {
        return wave_mod.encodeNormRotInNoBarrier(self, e, x, gain, eps, norm_out, m0, rot0, m1, rot1, rows, write_norm);
    }

    pub fn encodeQaNormRotInNoBarrier(self: *const Kernels, e: mtl.ComputeEncoder, qa_lin: Linear, qa_sums: x3.View, qa_splits: u32, gain: mtl.Buffer, eps: f32, norm_out: Ref, m0: x3.Matrix, rot0: x3.View, m1: ?x3.Matrix, rot1: x3.View, rows: u32, write_norm: bool) void {
        return wave_mod.encodeQaNormRotInNoBarrier(self, e, qa_lin, qa_sums, qa_splits, gain, eps, norm_out, m0, rot0, m1, rot1, rows, write_norm);
    }

    pub fn encodeKvaCacheKeysNoBarrier(self: *const Kernels, e: mtl.ComputeEncoder, kv_lin: Linear, kv_sums: x3.View, kv_splits: u32, gain: mtl.Buffer, table: Ref, write_slots: Ref, cache: Ref, capacity: u32, eps: f32, rows: u32) void {
        return wave_mod.encodeKvaCacheKeysNoBarrier(self, e, kv_lin, kv_sums, kv_splits, gain, table, write_slots, cache, capacity, eps, rows);
    }

    pub fn planNaxWave(self: *const Kernels, comptime cap: usize, items: []const WaveItem, rows: u32) ?WavePlan(cap) {
        return wave_mod.planNaxWave(self, cap, items, rows);
    }

    pub fn planNaxWaveSplits(self: *const Kernels, comptime cap: usize, items: []const WaveItem, rows: u32, use_splits: bool) ?WavePlan(cap) {
        return wave_mod.planNaxWaveSplits(self, cap, items, rows, use_splits);
    }

    pub fn planNaxWaveOffset(self: *const Kernels, comptime cap: usize, items: []const WaveItem, rows: u32, use_splits: bool, base_off: usize) ?WavePlan(cap) {
        return wave_mod.planNaxWaveOffset(self, cap, items, rows, use_splits, base_off);
    }

    pub fn encodeWaveRotInNoBarrier(self: *const Kernels, e: mtl.ComputeEncoder, comptime cap: usize, plan: *const WavePlan(cap), rows: u32) !void {
        return wave_mod.encodeWaveRotInNoBarrier(self, e, cap, plan, rows);
    }

    pub fn encodeWaveMatmulNoBarrier(self: *const Kernels, e: mtl.ComputeEncoder, comptime cap: usize, plan: *const WavePlan(cap), rows: u32) void {
        return wave_mod.encodeWaveMatmulNoBarrier(self, e, cap, plan, rows);
    }

    pub fn encodeWaveRotOutNoBarrier(self: *const Kernels, e: mtl.ComputeEncoder, comptime cap: usize, plan: *const WavePlan(cap), rows: u32) !void {
        return wave_mod.encodeWaveRotOutNoBarrier(self, e, cap, plan, rows);
    }

    pub fn encodeWave(self: *const Kernels, e: mtl.ComputeEncoder, items: []const WaveItem, rows: u32) !void {
        return wave_mod.encodeWave(self, e, items, rows);
    }

    pub fn encodeNormMlpFused(self: *const Kernels, e: mtl.ComputeEncoder, gate: Linear, up: Linear, down: Linear, x: Ref, pre_norm: ?PreNorm, y: Ref, rows: u32, ops: *const @import("draft_ops").Ops, gate_tmp: Ref, up_tmp: Ref, inner_tmp: Ref) !void {
        return wave_mod.encodeNormMlpFused(self, e, gate, up, down, x, pre_norm, y, rows, ops, gate_tmp, up_tmp, inner_tmp);
    }

    pub fn encodeMlpFused(self: *const Kernels, e: mtl.ComputeEncoder, gate: Linear, up: Linear, down: Linear, x: Ref, y: Ref, rows: u32, ops: *const @import("draft_ops").Ops, gate_tmp: Ref, up_tmp: Ref, inner_tmp: Ref) !void {
        return wave_mod.encodeMlpFused(self, e, gate, up, down, x, y, rows, ops, gate_tmp, up_tmp, inner_tmp);
    }

    pub fn encodeLinear(self: *const Kernels, e: mtl.ComputeEncoder, lin: Linear, x: Ref, y: Ref, rows: u32) !void {
        return wave_mod.encodeLinear(self, e, lin, x, y, rows);
    }

    pub fn encodeRoutedCombinePrerot(self: *const Kernels, e: mtl.ComputeEncoder, dn_sums: x3.View, picks: mtl.Buffer, wts: mtl.Buffer, down_desc: x3.View, up_lin: Linear, weighted_out: Ref, up_rot_out: x3.View, rows: u32, width: u32, topk: u32, experts: u32, write_rot: bool) void {
        return routed_mod.encodeRoutedCombinePrerot(self, e, dn_sums, picks, wts, down_desc, up_lin, weighted_out, up_rot_out, rows, width, topk, experts, write_rot);
    }

    pub fn encodeRoutedTail(self: *const Kernels, e: mtl.ComputeEncoder, exp: *const RoutedExperts, picks: mtl.Buffer, wts: mtl.Buffer, up_lin: Linear, weighted_out: Ref, up_rot_out: x3.View, moe_scratch: mtl.Buffer, rows: u32, hidden: u32, inner: u32, topk: u32, limit: f32, write_rot: bool, shared_down_after_rot: ?SharedDownOverlap) !void {
        return routed_mod.encodeRoutedTail(self, e, exp, picks, wts, up_lin, weighted_out, up_rot_out, moe_scratch, rows, hidden, inner, topk, limit, write_rot, shared_down_after_rot);
    }

    pub fn encodeRouted(self: *const Kernels, e: mtl.ComputeEncoder, exp: *const RoutedExperts, picks: mtl.Buffer, wts: mtl.Buffer, up_lin: Linear, x: Ref, weighted_out: Ref, moe_scratch: mtl.Buffer, rows: u32, hidden: u32, inner: u32, topk: u32, limit: f32) !void {
        return routed_mod.encodeRouted(self, e, exp, picks, wts, up_lin, x, weighted_out, moe_scratch, rows, hidden, inner, topk, limit);
    }

    pub fn encodeRoutedPrefillP32Rot(self: *const Kernels, e: mtl.ComputeEncoder, exp: *const RoutedExperts, picks: mtl.Buffer, wts: mtl.Buffer, x: Ref, weighted_out: Ref, moe_scratch: mtl.Buffer, rows: u32, hidden: u32, inner: u32, topk: u32, limit: f32, shared_down: ?SharedDownPrefill) !bool {
        return routed_mod.encodeRoutedPrefillP32Rot(self, e, exp, picks, wts, x, weighted_out, moe_scratch, rows, hidden, inner, topk, limit, shared_down);
    }

    pub fn buildDraftHeadQ3(self: *const Kernels, device: mtl.Device, queue: mtl.Queue, vocab: dense.Linear) !?DraftHeadQ3 {
        return draft_mod.buildDraftHeadQ3(self, device, queue, vocab);
    }

    pub fn encodeDraftCorrectionAndPick(self: *const Kernels, e: mtl.ComputeEncoder, draft_row: Ref, embed_row: Ref, gain_hidden: mtl.Buffer, gain_embed: mtl.Buffer, eps: f32, gate: Linear, up: Linear, down: Linear, head_q3: *const DraftHeadQ3, out_tokens: Ref, out_col: u32, gate_tmp: Ref, up_tmp: Ref) bool {
        return draft_mod.encodeDraftCorrectionAndPick(self, e, draft_row, embed_row, gain_hidden, gain_embed, eps, gate, up, down, head_q3, out_tokens, out_col, gate_tmp, up_tmp);
    }

    pub fn encodeDraftAddAndPick(self: *const Kernels, e: mtl.ComputeEncoder, draft_row: Ref, delta_row: Ref, head_q3: *const DraftHeadQ3, out_tokens: Ref, out_col: u32) void {
        return draft_mod.encodeDraftAddAndPick(self, e, draft_row, delta_row, head_q3, out_tokens, out_col);
    }
};
