//! Compiled Metal pipelines and typed dispatch helpers for Amazon-FMR/Ergo.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const exl3 = @import("../../core/exl3_projection.zig");
const pr = @import("../../core/pair.zig");
const exl3_coop = @import("exl3_coop.zig");
const exl3_dense = @import("exl3_dense.zig");
const kv_i8 = @import("kv_i8.zig");
const q4 = @import("q4.zig");
const q8 = @import("q8.zig");
const wt = @import("weights.zig");

pub const Exl3FastSet = exl3_dense.Exl3FastSet;
const fast_names = exl3_dense.fast_names;

pub const EmbedArgs = extern struct { rows: u32, hidden: u32, embed_f32: u32, eps: f32 };
pub const QkArgs = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    qkv_stride: u32,
    use_rope: u32,
    ring_size: u32,
    kv_slot_stride: u32,
    eps: f32,
    qk_scale: f32,
};
pub const AttnArgs = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, ring_size: u32, sliding_window: u32, kv_slot_stride: u32, scale: f32, pad: f32 = 0 };
pub const LinearArgs = extern struct { rows: u32, k: u32, n: u32, out_f32: u32 };
pub const ResidualArgs = extern struct { rows: u32, hidden: u32, has_shared: u32, has_next_norm: u32, rank: u32, x_seq: u32, eps: f32, pad: f32 = 0 };
pub const PackI16Args = extern struct { rows: u32, hidden: u32, pad0: u32 = 0, pad1: u32 = 0 };
pub const RouterArgs = extern struct { rows: u32, hidden: u32, n_experts: u32, top_k: u32, routed_scale: f32, e_lo: u32, e_hi: u32, pad2: u32 = 0 };
pub const Mxfp4Args = extern struct { rows: u32, top_k: u32, k: u32, n: u32, e_lo: u32, e_hi: u32, apply_relu2: u32, out_f32: u32 };
pub const CombineArgs = extern struct { rows: u32, hidden: u32, top_k: u32, e_lo: u32, e_hi: u32, pack_i16: u32, eps: f32, use_inv_perm: u32 = 0 };

pub fn packedRowBytes(hidden: u32) usize {
    const scale_bytes: usize = ((@as(usize, hidden >> 7) * 4) + 15) & ~@as(usize, 15);
    return scale_bytes + @as(usize, hidden) * 2;
}
pub fn packedRowBytesI8(hidden: u32) usize {
    const scale_bytes: usize = ((@as(usize, hidden >> 7) * 4) + 15) & ~@as(usize, 15);
    return scale_bytes + @as(usize, hidden);
}
pub const Exl3GroupArgs = extern struct { pairs: u32, local_count: u32, up_n: u32, dn_n: u32, pf_bm: u32 = 32, pf_bn: u32 = 32, pad0: u32 = 0, pad1: u32 = 0 };
pub const Exl3FuseArgs = extern struct { pairs: u32, local_count: u32, inter: u32, pad: u32 = 0 };
pub const Exl3MatArgs = extern struct { k: u32, n: u32, pad0: u32 = 0, pad1: u32 = 0 };
pub const KvCompactArgs = extern struct {
    slot: u32,
    base: u32,
    kept: u32,
    ring_size: u32,
    kv_slot_stride: u32,
    row_b4: u32,
    layer_stride_b4: u32,
    pad: u32 = 0,
    path: [16]u32,
};

pub const Kernels = struct {
    embed_norm: mtl.Pipeline,
    qk_norm_rope: mtl.Pipeline,
    qk_norm_rope_exl3: mtl.Pipeline,
    flash_attn: mtl.Pipeline,
    flash_attn_wo_rot: ?mtl.Pipeline,
    flash_attn_split: ?mtl.Pipeline,
    flash_attn_reduce: ?mtl.Pipeline,
    flash_attn_reduce_wo_rot: ?mtl.Pipeline,
    flash_attn_prefill_m4: ?mtl.Pipeline,
    bf16_linear: mtl.Pipeline,
    bf16_linear_1c_tg: ?mtl.Pipeline,
    bf16_linear_2c: ?mtl.Pipeline,
    bf16_linear_hi: ?mtl.Pipeline,
    bf16_small_m4: ?mtl.Pipeline,
    bf16_gemm: mtl.Pipeline,
    bf16_gemm_m4: ?mtl.Pipeline,
    residual_single: mtl.Pipeline,
    residual_pair: mtl.Pipeline,
    residual_pair_i8: mtl.Pipeline,
    pack_i16: mtl.Pipeline,
    pack_i8: mtl.Pipeline,
    f32_to_bf16: mtl.Pipeline,
    argmax_single: mtl.Pipeline,
    pair_argmax: mtl.Pipeline,
    pair_pick: mtl.Pipeline,
    router: mtl.Pipeline,
    relu2: mtl.Pipeline,
    mxfp4_routed: mtl.Pipeline,
    combine: mtl.Pipeline,
    exl3_combine: mtl.Pipeline,
    exl3_group: mtl.Pipeline,
    exl3_up_relu2_down_rot: mtl.Pipeline,
    exl3_dense_up_relu2_dn_rot: mtl.Pipeline,
    exl3_mul1_grouped: mtl.Pipeline,
    exl3_fast: [fast_names.len]Exl3FastSet,
    exl3_dense_fast: exl3_dense.DenseFastTable = .{},
    fast_lib: ?mtl.Library = null,
    q8_linear_2c: mtl.Pipeline,
    q8_linear_hi: mtl.Pipeline,
    q8_gemm: mtl.Pipeline,
    q8_small_m4: ?mtl.Pipeline,
    q8_gemm_m4: ?mtl.Pipeline,
    q4_linear_2c: mtl.Pipeline,
    q4_linear_hi: mtl.Pipeline,
    q4_gemm: mtl.Pipeline,
    q4_small_m4: ?mtl.Pipeline,
    q4_gemm_m4: ?mtl.Pipeline,
    gpu_hold: mtl.Pipeline,
    kv_compact: mtl.Pipeline,
    kv_i8_pipes: kv_i8.Pipelines,
    exl3_coop: exl3_coop.Pipelines,
    exl3_pipes: exl3.Pipelines,

    pub fn load(device: mtl.Device) !Kernels {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const core_lib = try mtl.Library.fromSource(device, sources.ergo_core, mtl.CompileOptions.mlx());
        defer core_lib.deinit();
        const moe_lib = try mtl.Library.fromSource(device, sources.ergo_moe, mtl.CompileOptions.mlx());
        defer moe_lib.deinit();
        const prefill_lib = mtl.Library.fromSource(device, sources.ergo_attn_prefill, mtl.CompileOptions.mlx()) catch null;
        defer if (prefill_lib) |lib| lib.deinit();
        const fast_lib = try mtl.Library.fromSource(device, sources.ergo_fast_quant, mtl.CompileOptions.mlx());
        errdefer fast_lib.deinit();
        const q4_lib = try mtl.Library.fromSource(device, sources.ergo_dense_q4, mtl.CompileOptions.mlx());
        defer q4_lib.deinit();

        const embed_norm = try mtl.Pipeline.init(device, core_lib, "ergo_embed_norm", false);
        errdefer embed_norm.deinit();
        const qk_norm_rope = try mtl.Pipeline.init(device, core_lib, "ergo_qk_norm_rope", false);
        errdefer qk_norm_rope.deinit();
        const qk_norm_rope_exl3 = try mtl.Pipeline.init(device, core_lib, "ergo_qk_norm_rope_exl3", false);
        errdefer qk_norm_rope_exl3.deinit();
        const flash_attn = try mtl.Pipeline.init(device, core_lib, "ergo_flash_attn", false);
        errdefer flash_attn.deinit();
        const flash_attn_wo_rot = if (prefill_lib) |lib| mtl.Pipeline.init(device, lib, "ergo_flash_attn_wo_rot", false) catch null else null;
        errdefer if (flash_attn_wo_rot) |p| p.deinit();
        const flash_attn_split = if (prefill_lib) |lib| mtl.Pipeline.init(device, lib, "ergo_flash_attn_split", false) catch null else null;
        errdefer if (flash_attn_split) |p| p.deinit();
        const flash_attn_reduce = if (prefill_lib) |lib| mtl.Pipeline.init(device, lib, "ergo_flash_attn_reduce", false) catch null else null;
        errdefer if (flash_attn_reduce) |p| p.deinit();
        const flash_attn_reduce_wo_rot = if (prefill_lib) |lib| mtl.Pipeline.init(device, lib, "ergo_flash_attn_reduce_wo_rot", false) catch null else null;
        errdefer if (flash_attn_reduce_wo_rot) |p| p.deinit();
        const flash_attn_prefill_m4 = if (prefill_lib) |lib| mtl.Pipeline.init(device, lib, "ergo_flash_attn_prefill_m4", false) catch null else null;
        errdefer if (flash_attn_prefill_m4) |p| p.deinit();
        const bf16_linear = try mtl.Pipeline.init(device, core_lib, "ergo_bf16_linear", false);
        errdefer bf16_linear.deinit();
        const bf16_linear_1c_tg = if (prefill_lib) |lib| mtl.Pipeline.init(device, lib, "ergo_bf16_linear_1c_tg", false) catch null else null;
        errdefer if (bf16_linear_1c_tg) |p| p.deinit();
        const bf16_linear_2c = if (prefill_lib) |lib| mtl.Pipeline.init(device, lib, "ergo_bf16_linear_2c", false) catch null else null;
        errdefer if (bf16_linear_2c) |p| p.deinit();
        const bf16_linear_hi = if (prefill_lib) |lib| mtl.Pipeline.init(device, lib, "ergo_bf16_linear_hi", false) catch null else null;
        errdefer if (bf16_linear_hi) |p| p.deinit();
        const bf16_small_m4 = if (prefill_lib) |lib| mtl.Pipeline.init(device, lib, "ergo_bf16_small_m4", false) catch null else null;
        errdefer if (bf16_small_m4) |p| p.deinit();
        const bf16_gemm = try mtl.Pipeline.init(device, core_lib, "ergo_bf16_gemm", false);
        errdefer bf16_gemm.deinit();
        const bf16_gemm_m4 = if (prefill_lib) |lib| mtl.Pipeline.init(device, lib, "ergo_bf16_gemm_m4", false) catch null else null;
        errdefer if (bf16_gemm_m4) |p| p.deinit();
        const residual_single = try mtl.Pipeline.init(device, core_lib, "ergo_residual_norm_single", false);
        errdefer residual_single.deinit();
        const residual_pair = try mtl.Pipeline.init(device, core_lib, "ergo_pair_residual_norm", false);
        errdefer residual_pair.deinit();
        const pack_i16 = try mtl.Pipeline.init(device, core_lib, "ergo_pack_i16", false);
        errdefer pack_i16.deinit();
        const f32_to_bf16 = try mtl.Pipeline.init(device, core_lib, "ergo_f32_to_bf16", false);
        errdefer f32_to_bf16.deinit();
        const argmax_single = try mtl.Pipeline.init(device, core_lib, "ergo_argmax_single", false);
        errdefer argmax_single.deinit();
        const pair_argmax = try mtl.Pipeline.init(device, core_lib, "ergo_pair_argmax", false);
        errdefer pair_argmax.deinit();
        const pair_pick = try mtl.Pipeline.init(device, core_lib, "ergo_pair_pick", false);
        errdefer pair_pick.deinit();

        const router = try mtl.Pipeline.init(device, moe_lib, "ergo_router", false);
        errdefer router.deinit();
        const relu2 = try mtl.Pipeline.init(device, moe_lib, "ergo_relu2_bf16", false);
        errdefer relu2.deinit();
        const mxfp4_routed = try mtl.Pipeline.init(device, moe_lib, "ergo_mxfp4_routed", false);
        errdefer mxfp4_routed.deinit();
        const combine = try mtl.Pipeline.init(device, moe_lib, "ergo_expert_rmsnorm_combine_f32", false);
        errdefer combine.deinit();
        const exl3_combine = try mtl.Pipeline.init(device, moe_lib, "ergo_exl3_combine", false);
        errdefer exl3_combine.deinit();
        const exl3_group = try mtl.Pipeline.init(device, moe_lib, "ergo_exl3_group", false);
        errdefer exl3_group.deinit();
        const exl3_up_relu2_down_rot = try mtl.Pipeline.init(device, moe_lib, "ergo_exl3_up_relu2_down_rot", false);
        errdefer exl3_up_relu2_down_rot.deinit();
        const exl3_dense_up_relu2_dn_rot = try mtl.Pipeline.init(device, moe_lib, "ergo_exl3_dense_up_relu2_dn_rot", false);
        errdefer exl3_dense_up_relu2_dn_rot.deinit();
        const exl3_mul1_grouped = try mtl.Pipeline.init(device, moe_lib, "ergo_exl3_mul1_grouped", false);
        errdefer exl3_mul1_grouped.deinit();
        const q8_linear_2c = try mtl.Pipeline.init(device, fast_lib, "ergo_q8_linear_2c", false);
        errdefer q8_linear_2c.deinit();
        const q8_linear_hi = try mtl.Pipeline.init(device, fast_lib, "ergo_q8_linear_hi", false);
        errdefer q8_linear_hi.deinit();
        const q8_gemm = try mtl.Pipeline.init(device, fast_lib, "ergo_q8_gemm", false);
        errdefer q8_gemm.deinit();
        const q8_gemm_m4 = mtl.Pipeline.init(device, fast_lib, "ergo_q8_gemm_m4", false) catch null;
        errdefer if (q8_gemm_m4) |p| p.deinit();
        const q8_small_m4 = mtl.Pipeline.init(device, q4_lib, "ergo_q8_small_m4", false) catch null;
        errdefer if (q8_small_m4) |p| p.deinit();
        const q4_linear_2c = try mtl.Pipeline.init(device, q4_lib, "ergo_q4_linear_2c", false);
        errdefer q4_linear_2c.deinit();
        const q4_linear_hi = try mtl.Pipeline.init(device, q4_lib, "ergo_q4_linear_hi", false);
        errdefer q4_linear_hi.deinit();
        const q4_gemm = try mtl.Pipeline.init(device, q4_lib, "ergo_q4_gemm", false);
        errdefer q4_gemm.deinit();
        const q4_small_m4 = mtl.Pipeline.init(device, q4_lib, "ergo_q4_small_m4", false) catch null;
        errdefer if (q4_small_m4) |p| p.deinit();
        const q4_gemm_m4 = mtl.Pipeline.init(device, q4_lib, "ergo_q4_gemm_m4", false) catch null;
        errdefer if (q4_gemm_m4) |p| p.deinit();
        const pack_i8 = try mtl.Pipeline.init(device, q4_lib, "ergo_pack_i8", false);
        errdefer pack_i8.deinit();
        const residual_pair_i8 = try mtl.Pipeline.init(device, q4_lib, "ergo_pair_residual_norm_i8", false);
        errdefer residual_pair_i8.deinit();
        const gpu_hold = try mtl.Pipeline.init(device, fast_lib, "ergo_gpu_hold", false);
        errdefer gpu_hold.deinit();
        const exl3_fast: [fast_names.len]Exl3FastSet = @splat(.{});
        const kv_compact = try mtl.Pipeline.init(device, moe_lib, "ergo_kv_compact", false);
        errdefer kv_compact.deinit();

        var kv_i8_pipes = try kv_i8.Pipelines.load(device);
        errdefer kv_i8_pipes.deinit();
        var exl3_coop_pipes = try exl3_coop.Pipelines.load(device);
        errdefer exl3_coop_pipes.deinit();
        var exl3_pipes = try exl3.Pipelines.load(device);
        errdefer exl3_pipes.deinit();

        return .{
            .embed_norm = embed_norm,
            .qk_norm_rope = qk_norm_rope,
            .qk_norm_rope_exl3 = qk_norm_rope_exl3,
            .flash_attn = flash_attn,
            .flash_attn_wo_rot = flash_attn_wo_rot,
            .flash_attn_split = flash_attn_split,
            .flash_attn_reduce = flash_attn_reduce,
            .flash_attn_reduce_wo_rot = flash_attn_reduce_wo_rot,
            .flash_attn_prefill_m4 = flash_attn_prefill_m4,
            .bf16_linear = bf16_linear,
            .bf16_linear_1c_tg = bf16_linear_1c_tg,
            .bf16_linear_2c = bf16_linear_2c,
            .bf16_linear_hi = bf16_linear_hi,
            .bf16_small_m4 = bf16_small_m4,
            .bf16_gemm = bf16_gemm,
            .bf16_gemm_m4 = bf16_gemm_m4,
            .residual_single = residual_single,
            .residual_pair = residual_pair,
            .residual_pair_i8 = residual_pair_i8,
            .pack_i16 = pack_i16,
            .pack_i8 = pack_i8,
            .f32_to_bf16 = f32_to_bf16,
            .argmax_single = argmax_single,
            .pair_argmax = pair_argmax,
            .pair_pick = pair_pick,
            .router = router,
            .relu2 = relu2,
            .mxfp4_routed = mxfp4_routed,
            .combine = combine,
            .exl3_combine = exl3_combine,
            .exl3_group = exl3_group,
            .exl3_up_relu2_down_rot = exl3_up_relu2_down_rot,
            .exl3_dense_up_relu2_dn_rot = exl3_dense_up_relu2_dn_rot,
            .exl3_mul1_grouped = exl3_mul1_grouped,
            .exl3_fast = exl3_fast,
            .exl3_dense_fast = .{},
            .fast_lib = fast_lib,
            .q8_linear_2c = q8_linear_2c,
            .q8_linear_hi = q8_linear_hi,
            .q8_gemm = q8_gemm,
            .q8_small_m4 = q8_small_m4,
            .q8_gemm_m4 = q8_gemm_m4,
            .q4_linear_2c = q4_linear_2c,
            .q4_linear_hi = q4_linear_hi,
            .q4_gemm = q4_gemm,
            .q4_small_m4 = q4_small_m4,
            .q4_gemm_m4 = q4_gemm_m4,
            .gpu_hold = gpu_hold,
            .kv_compact = kv_compact,
            .kv_i8_pipes = kv_i8_pipes,
            .exl3_coop = exl3_coop_pipes,
            .exl3_pipes = exl3_pipes,
        };
    }

    pub fn deinit(k: *Kernels) void {
        for ([_]mtl.Pipeline{
            k.embed_norm,   k.qk_norm_rope,           k.qk_norm_rope_exl3,          k.flash_attn,        k.bf16_linear,
            k.bf16_gemm,    k.residual_single,        k.residual_pair,              k.residual_pair_i8,  k.pack_i16,
            k.pack_i8,      k.f32_to_bf16,            k.argmax_single,              k.pair_argmax,       k.pair_pick,
            k.router,       k.relu2,                  k.mxfp4_routed,               k.combine,           k.exl3_combine,
            k.exl3_group,   k.exl3_up_relu2_down_rot, k.exl3_dense_up_relu2_dn_rot, k.exl3_mul1_grouped, k.q8_linear_2c,
            k.q8_linear_hi, k.q8_gemm,                k.q4_linear_2c,               k.q4_linear_hi,      k.q4_gemm,
            k.gpu_hold,     k.kv_compact,
        }) |p| p.deinit();
        for ([_]?mtl.Pipeline{
            k.flash_attn_wo_rot,     k.flash_attn_split,  k.flash_attn_reduce, k.flash_attn_reduce_wo_rot,
            k.flash_attn_prefill_m4, k.bf16_linear_1c_tg, k.bf16_linear_2c,    k.bf16_linear_hi,
            k.bf16_small_m4,         k.bf16_gemm_m4,      k.q8_small_m4,       k.q8_gemm_m4,
            k.q4_small_m4,           k.q4_gemm_m4,
        }) |opt| if (opt) |p| p.deinit();
        for (&k.exl3_fast) |*s| s.deinit();
        k.exl3_dense_fast.deinit();
        if (k.fast_lib) |lib| lib.deinit();
        k.exl3_coop.deinit();
        k.kv_i8_pipes.deinit();
        k.exl3_pipes.deinit();
    }

    /// Compile only the routed and dense EXL3 fast bitrate sets present in `mask`/`dense_mask`, then release fast_lib.
    pub fn prepareExl3Fast(k: *Kernels, device: mtl.Device, mask: u32, dense_mask: u32) void {
        const lib = k.fast_lib orelse return;
        defer {
            lib.deinit();
            k.fast_lib = null;
        }
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        inline for (fast_names, 0..) |nm, i| {
            if ((mask & (@as(u32, 1) << @intCast(i))) != 0 and k.exl3_fast[i].m8 == null) {
                k.exl3_fast[i] = .{
                    .m1 = mtl.Pipeline.init(device, lib, "ergo_exl3_" ++ nm ++ "_m1", false) catch null,
                    .m4 = mtl.Pipeline.init(device, lib, "ergo_exl3_" ++ nm ++ "_m4", false) catch null,
                    .m8 = mtl.Pipeline.init(device, lib, "ergo_exl3_" ++ nm ++ "_m8", false) catch null,
                    .m16 = mtl.Pipeline.init(device, lib, "ergo_exl3_" ++ nm ++ "_m16", false) catch null,
                    .prefill = mtl.Pipeline.init(device, lib, "ergo_exl3_" ++ nm ++ "_prefill", false) catch null,
                };
            }
        }
        k.exl3_dense_fast.prepare(device, lib, dense_mask);
        k.exl3_coop.prepare(device, mask, dense_mask);
    }

    pub fn selectExl3Pipe(k: *const Kernels, kind: wt.Exl3FastKind, rows: u32) struct { pipe: mtl.Pipeline, tg: usize, prefill_tiled: bool } {
        if (kind != .none) {
            const set = k.exl3_fast[@backingInt(kind) - 1];
            if (rows == 1) if (set.m1) |p| return .{ .pipe = p, .tg = 256, .prefill_tiled = false };
            if (rows <= 4) if (set.m4) |p| return .{ .pipe = p, .tg = 256, .prefill_tiled = false };
            if (rows <= 8) if (set.m8) |p| return .{ .pipe = p, .tg = 256, .prefill_tiled = false };
            if (rows <= 16) if (set.m16) |p| return .{ .pipe = p, .tg = 256, .prefill_tiled = false };
            if (set.prefill) |p| return .{ .pipe = p, .tg = 128, .prefill_tiled = true };
        }
        return .{ .pipe = k.exl3_mul1_grouped, .tg = 128, .prefill_tiled = false };
    }

    pub fn denseLinear(k: *const Kernels, e: mtl.ComputeEncoder, x: mtl.Buffer, x_off: usize, w: q8.DenseWeight, y: mtl.Buffer, y_off: usize, scratch: mtl.Buffer, rows: u32, in_k: u32, out_n: u32, out_f32: bool) void {
        k.denseLinearMode(e, x, x_off, w, y, y_off, scratch, null, rows, in_k, out_n, out_f32, false);
    }

    pub fn denseLinearMode(k: *const Kernels, e: mtl.ComputeEncoder, x: mtl.Buffer, x_off: usize, w: q8.DenseWeight, y: mtl.Buffer, y_off: usize, scratch: mtl.Buffer, w_fp16: ?mtl.Buffer, rows: u32, in_k: u32, out_n: u32, out_f32: bool, force_gemm: bool) void {
        switch (w) {
            .bf16 => |buf| k.bf16LinearMode(e, x, x_off, buf, 0, y, y_off, rows, in_k, out_n, out_f32, force_gemm),
            .q8 => |m| k.affineLinearMode(e, x, x_off, m.buf, 0, m.scales_off, m.biases_off, y, y_off, rows, in_k, out_n, out_f32, force_gemm, false, false),
            .q4 => |m| k.affineLinearMode(e, x, x_off, m.buf, m.w_off, m.scales_off, m.biases_off, y, y_off, rows, in_k, out_n, out_f32, force_gemm, true, false),
            .exl3 => |m| exl3_dense.encode(&k.exl3_pipes, &k.exl3_dense_fast, &k.exl3_coop, e, m, x, x_off, y, y_off, scratch, w_fp16, rows, in_k, out_n, out_f32),
        }
    }

    pub fn q4LinearMode(k: *const Kernels, e: mtl.ComputeEncoder, x: mtl.Buffer, x_off: usize, m: q4.Q4Matrix, y: mtl.Buffer, y_off: usize, rows: u32, in_k: u32, out_n: u32, out_f32: bool, force_gemm: bool) void {
        k.affineLinearMode(e, x, x_off, m.buf, m.w_off, m.scales_off, m.biases_off, y, y_off, rows, in_k, out_n, out_f32, force_gemm, true, true);
    }

    fn affineLinearMode(k: *const Kernels, e: mtl.ComputeEncoder, x: mtl.Buffer, x_off: usize, wbuf: mtl.Buffer, w_off: usize, s_off: usize, b_off: usize, y: mtl.Buffer, y_off: usize, rows: u32, in_k: u32, out_n: u32, out_f32: bool, force_gemm: bool, is_q4: bool, is_drafter: bool) void {
        const args: LinearArgs = .{ .rows = rows, .k = in_k, .n = out_n, .out_f32 = @intFromBool(out_f32) };
        const p_m4 = if (is_q4) k.q4_gemm_m4 else k.q8_gemm_m4;
        const p_sm4 = if (is_q4) k.q4_small_m4 else k.q8_small_m4;
        const p_gm = if (is_q4) k.q4_gemm else k.q8_gemm;
        const p_hi = if (is_q4) k.q4_linear_hi else k.q8_linear_hi;
        const p_2c = if (is_q4) k.q4_linear_2c else k.q8_linear_2c;
        e.setBuffer(x, x_off, 0);
        e.setBuffer(wbuf, w_off, 1);
        e.setBuffer(wbuf, s_off, 2);
        e.setBuffer(wbuf, b_off, 3);
        e.setBuffer(y, y_off, 4);
        e.setValue(args, 5);
        // Keep target rows 1..12 on coalesced 0-ULP 2c/hi for EXACT_MAX parity; drafter (5..16) and batched 13..16 use NAX.
        const sm4_min: u32 = if (is_drafter and is_q4) 5 else 13;
        const k_align: u32 = if (is_q4) 256 else 512;
        if (!force_gemm and rows >= sm4_min and rows <= 16 and in_k >= k_align and (in_k & (k_align - 1)) == 0) {
            if (p_sm4) |p| {
                e.setPipeline(p);
                e.dispatchGroups(.{ .width = (out_n + 31) / 32, .height = 1 }, .{ .width = if (is_q4) 128 else 256 });
                return;
            }
        }
        if (force_gemm or rows > 12) {
            if (p_m4) |p| if (@as(u64, rows) * @as(u64, in_k) <= std.math.maxInt(i32)) {
                e.setPipeline(p);
                e.dispatchGroups(.{ .width = (out_n + 127) / 128, .height = (rows + 63) / 64 }, .{ .width = 256 });
                return;
            };
            e.setPipeline(p_gm);
            e.dispatchGroups(.{ .width = (out_n + 31) / 32, .height = (rows + 31) / 32 }, .{ .width = 128 });
            return;
        }
        if (rows >= 9) {
            e.setPipeline(p_hi);
            e.dispatchGroups(.{ .width = (out_n + 7) / 8, .height = 1 }, .{ .width = 256 });
            return;
        }
        e.setPipeline(p_2c);
        e.dispatchGroups(.{ .width = (out_n + 7) / 8, .height = 1 }, .{ .width = 128 });
    }

    pub fn packI16(k: *const Kernels, e: mtl.ComputeEncoder, src: mtl.Buffer, src_off: usize, dst: mtl.Buffer, dst_off: usize, rows: u32, hidden: u32) void {
        k.packMode(e, src, src_off, dst, dst_off, rows, hidden, false);
    }

    pub fn packMode(k: *const Kernels, e: mtl.ComputeEncoder, src: mtl.Buffer, src_off: usize, dst: mtl.Buffer, dst_off: usize, rows: u32, hidden: u32, use_i8: bool) void {
        e.setPipeline(if (use_i8) k.pack_i8 else k.pack_i16);
        e.setBuffer(src, src_off, 0);
        e.setBuffer(dst, dst_off, 1);
        e.setValue(PackI16Args{ .rows = rows, .hidden = hidden }, 2);
        e.dispatchGroups(.{ .width = 1, .height = rows }, .{ .width = 1024 });
    }

    pub fn bf16Linear(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        x: mtl.Buffer,
        x_off: usize,
        w: mtl.Buffer,
        w_off: usize,
        y: mtl.Buffer,
        y_off: usize,
        rows: u32,
        in_k: u32,
        out_n: u32,
        out_f32: bool,
    ) void {
        k.bf16LinearMode(e, x, x_off, w, w_off, y, y_off, rows, in_k, out_n, out_f32, false);
    }

    pub fn bf16LinearMode(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        x: mtl.Buffer,
        x_off: usize,
        w: mtl.Buffer,
        w_off: usize,
        y: mtl.Buffer,
        y_off: usize,
        rows: u32,
        in_k: u32,
        out_n: u32,
        out_f32: bool,
        force_gemm: bool,
    ) void {
        const args: LinearArgs = .{ .rows = rows, .k = in_k, .n = out_n, .out_f32 = @intFromBool(out_f32) };
        if (force_gemm or rows > 16) {
            if (k.bf16_gemm_m4) |p| {
                const max_i32: u64 = std.math.maxInt(i32);
                if (@as(u64, out_n) * @as(u64, in_k) <= max_i32 and @as(u64, rows) * @as(u64, out_n) <= max_i32 and @as(u64, rows) * @as(u64, in_k) <= max_i32) {
                    e.setPipeline(p);
                    e.setBuffer(x, x_off, 0);
                    e.setBuffer(w, w_off, 1);
                    e.setBuffer(y, y_off, 2);
                    e.setValue(args, 3);
                    e.dispatchGroups(.{ .width = (out_n + 127) / 128, .height = (rows + 127) / 128 }, .{ .width = 256 });
                    return;
                }
            }
            e.setPipeline(k.bf16_gemm);
            e.setBuffer(x, x_off, 0);
            e.setBuffer(w, w_off, 1);
            e.setBuffer(y, y_off, 2);
            e.setValue(args, 3);
            e.dispatchGroups(.{ .width = (out_n + 31) / 32, .height = (rows + 31) / 32 }, .{ .width = 128 });
        } else {
            // Decode rows 2..8: 0-ULP 2-col/SG; rows 9..12: 0-ULP 1-col/SG single pass; rows 13..16: NAX 16x64.
            const max_i32: u64 = std.math.maxInt(i32);
            if (rows >= 13 and rows <= 16) if (k.bf16_small_m4) |p| {
                if (@as(u64, out_n) * @as(u64, in_k) <= max_i32 and @as(u64, rows) * @as(u64, out_n) <= max_i32 and @as(u64, rows) * @as(u64, in_k) <= max_i32) {
                    e.setPipeline(p);
                    e.setBuffer(x, x_off, 0);
                    e.setBuffer(w, w_off, 1);
                    e.setBuffer(y, y_off, 2);
                    e.setValue(args, 3);
                    e.dispatchGroups(.{ .width = (out_n + 63) / 64, .height = 1 }, .{ .width = 128 });
                    return;
                }
            };
            if (rows >= 9 and rows <= 12 and (in_k & 7) == 0) if (k.bf16_linear_hi) |p| {
                e.setPipeline(p);
                e.setBuffer(x, x_off, 0);
                e.setBuffer(w, w_off, 1);
                e.setBuffer(y, y_off, 2);
                e.setValue(args, 3);
                e.dispatchGroups(.{ .width = (out_n + 7) / 8, .height = 1 }, .{ .width = 256 });
                return;
            };
            if (rows >= 1 and rows <= 8 and out_n <= 512 and (in_k & 3) == 0) if (k.bf16_linear_1c_tg) |p| {
                e.setPipeline(p);
                e.setBuffer(x, x_off, 0);
                e.setBuffer(w, w_off, 1);
                e.setBuffer(y, y_off, 2);
                e.setValue(args, 3);
                e.dispatchGroups(.{ .width = out_n, .height = 1 }, .{ .width = 256 });
                return;
            };
            if (rows >= 2 and rows <= 8 and (in_k & 7) == 0) if (k.bf16_linear_2c) |p| {
                const nsg: u32 = 4;
                e.setPipeline(p);
                e.setBuffer(x, x_off, 0);
                e.setBuffer(w, w_off, 1);
                e.setBuffer(y, y_off, 2);
                e.setValue(args, 3);
                e.dispatchGroups(.{ .width = (out_n + nsg * 2 - 1) / (nsg * 2), .height = 1 }, .{ .width = nsg * 32 });
                return;
            };
            const y_elem: usize = if (out_f32) 4 else 2;
            var done: u32 = 0;
            while (done < rows) {
                const chunk: u32 = @min(8, rows - done);
                const nsg: u32 = if (chunk == 1) 2 else if (chunk <= 5) 8 else 4;
                const ca: LinearArgs = .{ .rows = chunk, .k = in_k, .n = out_n, .out_f32 = @intFromBool(out_f32) };
                e.setPipeline(k.bf16_linear);
                e.setBuffer(x, x_off + @as(usize, done) * in_k * 2, 0);
                e.setBuffer(w, w_off, 1);
                e.setBuffer(y, y_off + @as(usize, done) * out_n * y_elem, 2);
                e.setValue(ca, 3);
                e.dispatchGroups(.{ .width = (out_n + nsg - 1) / nsg, .height = 1 }, .{ .width = nsg * 32 });
                done += chunk;
            }
        }
    }

    pub fn residualPair(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        ex: pr.Pair.Exchange,
        shared_scale: mtl.Buffer,
        shared_scale_off: usize,
        post_w: mtl.Buffer,
        post_w_off: usize,
        res_scale: mtl.Buffer,
        res_scale_off: usize,
        next_w: mtl.Buffer,
        next_w_off: usize,
        residual: mtl.Buffer,
        res_off: usize,
        next_in: mtl.Buffer,
        next_in_off: usize,
        rows: u32,
        hidden: u32,
        has_shared: bool,
        has_next: bool,
        eps: f32,
        use_i8: bool,
    ) void {
        e.setPipeline(if (use_i8) k.residual_pair_i8 else k.residual_pair);
        e.setBuffer(ex.wbuf, ex.send_off, 0);
        e.setBuffer(ex.wbuf, ex.recv_off, 1);
        e.setBuffer(shared_scale, shared_scale_off, 2);
        e.setBuffer(post_w, post_w_off, 3);
        e.setBuffer(res_scale, res_scale_off, 4);
        e.setBuffer(next_w, next_w_off, 5);
        e.setBuffer(residual, res_off, 6);
        e.setBuffer(next_in, next_in_off, 7);
        e.setValue(ResidualArgs{
            .rows = rows,
            .hidden = hidden,
            .has_shared = @intFromBool(has_shared),
            .has_next_norm = @intFromBool(has_next),
            .rank = ex.rank,
            .x_seq = ex.x,
            .eps = eps,
        }, 8);
        e.dispatchGroups(.{ .width = 1, .height = rows }, .{ .width = 1024 });
    }
};
