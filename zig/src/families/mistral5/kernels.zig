//! Metal pipeline handles and dispatch helpers for Mistral 5 (NemoChonk).
const std = @import("std");
const mtl = @import("metal");

pub const metal_source: []const u8 =
    @embedFile("metal_common.metal") ++
    @embedFile("metal_linear_bf16.metal") ++
    @embedFile("metal_linear_quant.metal") ++
    @embedFile("metal_linear_q4a.metal") ++
    @embedFile("metal_gdp.metal") ++
    @embedFile("metal_gdp_chunk.metal") ++
    @embedFile("metal_dsa.metal") ++
    @embedFile("metal_dsa_long.metal") ++
    @embedFile("metal_mqa.metal") ++
    @embedFile("metal_moe_decode.metal") ++
    @embedFile("metal_moe_nax.metal") ++
    @embedFile("metal_mtp_vis.metal") ++
    @embedFile("metal_verify_opt.metal");

pub const nax_quant_source: []const u8 = @embedFile("metal_linear_nax_quant.metal");

pub const Ref = struct {
    buf: mtl.Buffer,
    off: usize = 0,

    pub fn at(r: Ref, bytes: usize) Ref {
        return .{ .buf = r.buf, .off = r.off + bytes };
    }
};

pub const EmbedArgs = extern struct { rows: u32, D: u32 };
pub const ScatterVisArgs = extern struct { count: u32, D: u32, dst_off: u32, src_off: u32 };
pub const WideReadArgs = extern struct { rows: u32, D: u32, r0: f32, r1: f32, r2: f32, eps: f32 };
pub const WideReadSaveArgs = extern struct { rows: u32, D: u32, write_norm: u32, _pad: u32 = 0, r0: f32, r1: f32, r2: f32, eps: f32 };
pub const WideReadPairArgs = extern struct { rows: u32, D: u32, a0: f32, a1: f32, a2: f32, s0: f32, s1: f32, s2: f32, eps: f32 };
pub const WideWriteArgs = extern struct { rows: u32, D: u32, has_extra: u32, w0: f32, w1: f32, w2: f32, t0: f32, t1: f32, t2: f32 };
pub const WideWriteReadArgs = extern struct { rows: u32, D: u32, has_extra: u32, w0: f32, w1: f32, w2: f32, t0: f32, t1: f32, t2: f32, r0: f32, r1: f32, r2: f32, eps: f32 };
pub const WideWriteReadPairArgs = extern struct { rows: u32, D: u32, has_extra: u32, w0: f32, w1: f32, w2: f32, t0: f32, t1: f32, t2: f32, a0: f32, a1: f32, a2: f32, s0: f32, s1: f32, s2: f32, eps: f32 };
pub const RmsArgs = extern struct { rows: u32, D: u32, has_extra: u32 = 0, _pad: u32 = 0, eps: f32 };
pub const MtpFuseArgs = extern struct { rows: u32, D: u32, tok_off: u32, swap_eh: u32 = 0, eps: f32 };
pub const LnArgs = extern struct { rows: u32, D: u32, x_stride: u32, y_stride: u32, eps: f32 };
pub const LinearArgs = extern struct { M: u32, N: u32, K: u32, x_stride: u32, y_stride: u32, flags: u32, clamp_scale: f32 };
pub const Q8QuantArgs = extern struct { N: u32, K: u32 };
pub const ConvArgs = extern struct { rows: u32, C: u32, qkv_stride: u32 };
pub const ConvSaveArgs = extern struct { rows: u32, C: u32, qkv_stride: u32, _pad: u32 = 0, hist_stride: u64 };
pub const GdpArgs = extern struct { rows: u32, n_heads: u32, num_hh: u32, q_dim: u32, k_dim: u32, qkv_c: u32, db_stride: u32, decay_lower_bound: f32 };
pub const GdpSaveArgs = extern struct { rows: u32, n_heads: u32, num_hh: u32, q_dim: u32, k_dim: u32, qkv_c: u32, db_stride: u32, decay_lower_bound: f32, hist_stride_f4: u64 };
pub const GdpGatedArgs = extern struct { rows: u32, n_heads: u32, num_hh: u32, q_dim: u32, k_dim: u32, qkv_c: u32, qkv_stride: u32, gate_off: u32, db_stride: u32, decay_lower_bound: f32, eps: f32, _pad: u32 = 0, hist_stride_f4: u64 = 0 };
pub const GdpChunkArgs = extern struct {
    rows: u32,
    n_heads: u32,
    q_dim: u32,
    k_dim: u32,
    qkv_c: u32,
    qkv_stride: u32,
    db_stride: u32,
    nc: u32,
    decay_lower_bound: f32,
    _pad: u32 = 0,
    off_q: u64,
    off_k: u64,
    off_v: u64,
    off_w: u64,
    off_u: u64,
    off_kdt: u64,
    off_m: u64,
    off_lg: u64,
    off_bt: u64,
    off_gend: u64,
};
pub const GatedNormArgs = extern struct { rows: u32, n_heads: u32, qkv_stride: u32, gate_off: u32, eps: f32 };
pub const KvStoreArgs = extern struct { rows: u32, pos: u32, qkv_stride: u32, q_dim: u32 };
pub const DsaScoreArgs = extern struct { rows: u32, pos: u32, row_off: u32, stride: u32, n_heads: u32, scale: f32 };
pub const DsaTopkArgs = extern struct { rows: u32, pos: u32, row_off: u32, stride: u32, topk: u32 };
pub const DsaTopkPartArgs = extern struct { rows: u32, pos: u32, row_off: u32, stride: u32, topk: u32, parts: u32, pass: u32, _pad: u32 = 0 };
pub const MqaArgs = extern struct { rows: u32, pos: u32, n_heads: u32, qkv_stride: u32, topk: u32, splits: u32, scale: f32 };
pub const RouteArgs = extern struct { rows: u32, E: u32, topk: u32, bias_in_logit: u32, routed_scale: f32 };
pub const RoutePlanArgs = extern struct { rows: u32, E: u32, topk: u32, bias_in_logit: u32, tile_m: u32, routed_scale: f32 };
pub const PickProbArgs = extern struct { vocab: u32, inv_t: f32 };
pub const PlanArgs = extern struct { pairs: u32, E: u32, tile_m: u32 };
pub const Mxfp4Args = extern struct { K: u32, N: u32, topk: u32, clamp_scale: f32 };
pub const CombineArgs = extern struct { rows: u32, D: u32, topk: u32, use_where: u32, eps: f32 };
pub const VisRopeArgs = extern struct { N: u32, H: u32, gw: u32, half_mode: u32 = 0, theta: f32 };
pub const VisAttnArgs = extern struct { N: u32, H: u32, scale: f32 };
pub const VisSwigluArgs = extern struct { N: u32, I: u32 };
pub const VisMergeArgs = extern struct { gh: u32, gw: u32, D: u32 };
pub const GeluArgs = extern struct { total4: u32 };

pub const lin_act: u32 = 1;
pub const lin_add: u32 = 2;
pub const lin_xsum: u32 = 4;

pub const Kernels = struct {
    embed_wide: mtl.Pipeline,
    scatter_vis_wide: mtl.Pipeline,
    argmax_f32: mtl.Pipeline,
    wide_read_norm: mtl.Pipeline,
    wide_read_norm_save: mtl.Pipeline,
    wide_read_norm_pair: mtl.Pipeline,
    wide_write: mtl.Pipeline,
    wide_write_read_norm: mtl.Pipeline,
    wide_write_read_norm_pair: mtl.Pipeline,
    rmsnorm: mtl.Pipeline,
    rmsnorm_pair: mtl.Pipeline,
    add_rmsnorm: mtl.Pipeline,
    add_inplace: mtl.Pipeline,
    mtp_fuse: mtl.Pipeline,
    layernorm: mtl.Pipeline,
    bf16_mv_bf16_sk: mtl.Pipeline,
    bf16_mv_f32_sk: mtl.Pipeline,
    bf16_mv_bf16_sk_r4: mtl.Pipeline,
    bf16_mv_f32_sk_r4: mtl.Pipeline,
    bf16_mv_bf16_c1: mtl.Pipeline,
    bf16_mv_bf16_c2: mtl.Pipeline,
    bf16_mv_bf16_c4: mtl.Pipeline,
    bf16_mv_f32_c1: mtl.Pipeline,
    bf16_mv_f32_c2: mtl.Pipeline,
    bf16_mv_f32_c4: mtl.Pipeline,
    bf16_mv_bf16_8l: mtl.Pipeline,
    bf16_mv_f32_8l: mtl.Pipeline,
    q8_quant: mtl.Pipeline,
    q8_mv_bf16_c1: mtl.Pipeline,
    q8_mv_bf16_c2: mtl.Pipeline,
    q8_mv_bf16_c4: mtl.Pipeline,
    q8_mv_f32_c1: mtl.Pipeline,
    q8_mv_f32_c2: mtl.Pipeline,
    q8_mv_f32_c4: mtl.Pipeline,
    q8_mv_bf16_r2: mtl.Pipeline,
    q8_mv_f32_r2: mtl.Pipeline,
    q8_mv_bf16_r3: mtl.Pipeline,
    q8_mv_f32_r3: mtl.Pipeline,
    q8_mv_bf16_r4: mtl.Pipeline,
    q8_mv_f32_r4: mtl.Pipeline,
    q8_mv_bf16_r8: mtl.Pipeline,
    q8_mv_f32_r8: mtl.Pipeline,
    q4_quant: mtl.Pipeline,
    q4_mv_bf16_c1: mtl.Pipeline,
    q4_mv_bf16_c2: mtl.Pipeline,
    q4_mv_bf16_c4: mtl.Pipeline,
    q4_mv_f32_c1: mtl.Pipeline,
    q4_mv_f32_c2: mtl.Pipeline,
    q4_mv_f32_c4: mtl.Pipeline,
    q4_mv_bf16_r2: mtl.Pipeline,
    q4_mv_f32_r2: mtl.Pipeline,
    q4_mv_bf16_r3: mtl.Pipeline,
    q4_mv_f32_r3: mtl.Pipeline,
    q4_mv_bf16_r4: mtl.Pipeline,
    q4_mv_f32_r4: mtl.Pipeline,
    q4_mv_bf16_r8: mtl.Pipeline,
    q4_mv_f32_r8: mtl.Pipeline,
    q4a_quant: mtl.Pipeline,
    q4a_mv_bf16_c1: mtl.Pipeline,
    q4a_mv_bf16_c2: mtl.Pipeline,
    q4a_mv_f32_c1: mtl.Pipeline,
    q4a_mv_f32_c2: mtl.Pipeline,
    q4a_mv_bf16_r2: mtl.Pipeline,
    q4a_mv_f32_r2: mtl.Pipeline,
    q4a_mv_bf16_r3: mtl.Pipeline,
    q4a_mv_f32_r3: mtl.Pipeline,
    q4a_mv_bf16_r4: mtl.Pipeline,
    q4a_mv_f32_r4: mtl.Pipeline,
    q4a_mv_bf16_r8: mtl.Pipeline,
    q4a_mv_f32_r8: mtl.Pipeline,
    bf16_mv_bf16_r4: mtl.Pipeline,
    bf16_mv_f32_r4: mtl.Pipeline,
    bf16_mv_f32_r8: mtl.Pipeline,
    bf16_mm_bf16: mtl.Pipeline,
    bf16_mm_f32: mtl.Pipeline,
    conv1d_silu: mtl.Pipeline,
    conv1d_silu_save: mtl.Pipeline,
    conv1d_silu_pf: mtl.Pipeline,
    conv1d_tail: mtl.Pipeline,
    gdp_recur_r4: mtl.Pipeline,
    gdp_recur_r2: mtl.Pipeline,
    gdp_recur_r4_save: mtl.Pipeline,
    gdp_recur_r2_save: mtl.Pipeline,
    gdp_recur_r1: mtl.Pipeline,
    gdp_recur_gated: mtl.Pipeline,
    gdp_recur_gated_save: mtl.Pipeline,
    rmsnorm_gated: mtl.Pipeline,
    kv_store: mtl.Pipeline,
    kv_store_ik8: mtl.Pipeline,
    dsa_scores: mtl.Pipeline,
    dsa_scores_r4: mtl.Pipeline,
    dsa_scores_r8: mtl.Pipeline,
    dsa_scores_ik8: mtl.Pipeline,
    dsa_scores_ik8_r4: mtl.Pipeline,
    dsa_scores_ik8_r8: mtl.Pipeline,
    dsa_topk: mtl.Pipeline,
    dsa_topk_init: mtl.Pipeline,
    dsa_topk_hist: mtl.Pipeline,
    dsa_topk_pick: mtl.Pipeline,
    dsa_topk_count: mtl.Pipeline,
    dsa_topk_emit: mtl.Pipeline,
    mqa_attn: mtl.Pipeline,
    mqa_split: mtl.Pipeline,
    mqa_merge: mtl.Pipeline,
    route_topk: mtl.Pipeline,
    route_plan: mtl.Pipeline,
    route_topk_plan: mtl.Pipeline,
    grammar_mask_f32: mtl.Pipeline,
    argmax_prob_f32: mtl.Pipeline,
    picked_prob_f32: mtl.Pipeline,
    q4a_lm_top1_part: mtl.Pipeline,
    top1_prob_reduce: mtl.Pipeline,
    sample_full_f32: mtl.Pipeline,
    mxfp4_mv1_w1: mtl.Pipeline,
    mxfp4_mv1_w2: mtl.Pipeline,
    mxfp4_mv1_w1_c2: mtl.Pipeline,
    mxfp4_mv1_w2_c2: mtl.Pipeline,
    mxfp4_mv1_w1_c4: mtl.Pipeline,
    mxfp4_mv1_w2_c4: mtl.Pipeline,
    mxfp4_ver_w1: mtl.Pipeline,
    mxfp4_ver_w2: mtl.Pipeline,
    mxfp4_grp_w1: mtl.Pipeline,
    mxfp4_grp_w2: mtl.Pipeline,
    moe_combine_norm: mtl.Pipeline,
    vis_rope2d_pack: mtl.Pipeline,
    vis_attn: mtl.Pipeline,
    vis_swiglu: mtl.Pipeline,
    vis_patch_merge: mtl.Pipeline,
    gelu_tanh: mtl.Pipeline,
    // Optional Metal 4 NAX pipelines (enabled on applegpu_g17+ / M5+).
    bf16_nax_bf16: ?mtl.Pipeline = null,
    bf16_nax_bf16_s: ?mtl.Pipeline = null,
    bf16_nax_f32: ?mtl.Pipeline = null,
    gdp_chunk_prep: ?mtl.Pipeline = null,
    gdp_chunk_wy: ?mtl.Pipeline = null,
    gdp_chunk_recur: ?mtl.Pipeline = null,
    dsa_scores_nax: ?mtl.Pipeline = null,
    dsa_scores_nax_ik8: ?mtl.Pipeline = null,
    mqa_nax: ?mtl.Pipeline = null,
    vis_attn_nax: ?mtl.Pipeline = null,
    mxfp4_nax_w1: ?mtl.Pipeline = null,
    mxfp4_nax_w2: ?mtl.Pipeline = null,
    mxfp4_nax64_w1: ?mtl.Pipeline = null,
    mxfp4_nax64_w2: ?mtl.Pipeline = null,
    use_nax: bool = false,
    // Optional Metal 4 NAX quantized linear pipelines (compiled from nax_quant_source).
    q8_quant_nax: ?mtl.Pipeline = null,
    q4a_quant_nax32: ?mtl.Pipeline = null,
    q4a_quant_nax64: ?mtl.Pipeline = null,
    q4a_quant_nax32_n16: ?mtl.Pipeline = null,
    q4a_quant_nax64_n16: ?mtl.Pipeline = null,
    q8_nax_bf16_sk4: ?mtl.Pipeline = null,
    q8_nax_f32_sk4: ?mtl.Pipeline = null,
    q8_nax8_f32_t4: ?mtl.Pipeline = null,
    q8_nax_f32_t4: ?mtl.Pipeline = null,
    q4a32_nax8_f32_t4: ?mtl.Pipeline = null,
    q4a32_nax_f32_t4: ?mtl.Pipeline = null,
    q4a32_nax8_bf16_sk4: ?mtl.Pipeline = null,
    q4a32_nax_bf16_sk4: ?mtl.Pipeline = null,
    q4a32_nax8_bf16_sk8: ?mtl.Pipeline = null,
    q4a32_nax_bf16_sk8: ?mtl.Pipeline = null,
    q4a64_nax8_bf16_sk4: ?mtl.Pipeline = null,
    q4a64_nax_bf16_sk4: ?mtl.Pipeline = null,
    q4a32_nax8_16_bf16_sk4: ?mtl.Pipeline = null,
    q4a32_nax16_bf16_sk4: ?mtl.Pipeline = null,
    q4a32_nax8_16_bf16_sk8: ?mtl.Pipeline = null,
    q4a32_nax16_bf16_sk8: ?mtl.Pipeline = null,
    q4a64_nax8_16_bf16_sk4: ?mtl.Pipeline = null,
    q4a64_nax16_bf16_sk4: ?mtl.Pipeline = null,
    q4a64_nax8_16_bf16_sk8: ?mtl.Pipeline = null,
    q4a64_nax16_bf16_sk8: ?mtl.Pipeline = null,
    dsa_scores_nax_ik8_i8: ?mtl.Pipeline = null,
    use_nax_quant: bool = false,

    fn isNaxQuantField(comptime name: []const u8) bool {
        return std.mem.startsWith(u8, name, "q8_quant_nax") or std.mem.startsWith(u8, name, "q4a_quant_nax") or
            std.mem.startsWith(u8, name, "q8_nax") or std.mem.startsWith(u8, name, "q4a32_nax") or
            std.mem.startsWith(u8, name, "q4a64_nax") or std.mem.eql(u8, name, "dsa_scores_nax_ik8_i8");
    }

    pub fn init(device: mtl.Device, lib: mtl.Library, sample_lib: mtl.Library, nax_q_lib: ?mtl.Library) !Kernels {
        @setEvalBranchQuota(10000);
        var k: Kernels = undefined;
        k.use_nax = false;
        k.use_nax_quant = false;
        inline for (@typeInfo(Kernels).@"struct".field_names, @typeInfo(Kernels).@"struct".field_types) |name, T| {
            if (T == mtl.Pipeline) {
                if (comptime std.mem.eql(u8, name, "sample_full_f32")) {
                    k.sample_full_f32 = try mtl.Pipeline.init(device, sample_lib, "tf_sample_full_f32", false);
                } else {
                    @field(k, name) = try mtl.Pipeline.init(device, lib, "m5_" ++ name, false);
                }
            } else if (T == ?mtl.Pipeline) {
                @field(k, name) = null;
            }
        }
        const no_nax = if (@import("sys").environment.rawText("TF_M5_NO_NAX")) |v| v.len > 0 and v[0] == '1' else false;
        if (device.tensorUnits() and !no_nax) {
            var all_ok = true;
            inline for (@typeInfo(Kernels).@"struct".field_names, @typeInfo(Kernels).@"struct".field_types) |name, T| {
                if (T == ?mtl.Pipeline and !comptime isNaxQuantField(name)) {
                    const p = mtl.Pipeline.initOptional(device, lib, "m5_" ++ name, false) catch null;
                    @field(k, name) = p;
                    if (p == null) all_ok = false;
                }
            }
            k.use_nax = all_ok;
            if (nax_q_lib) |nq| {
                var nq_ok = true;
                inline for (@typeInfo(Kernels).@"struct".field_names, @typeInfo(Kernels).@"struct".field_types) |name, T| {
                    if (T == ?mtl.Pipeline and comptime isNaxQuantField(name)) {
                        const p = mtl.Pipeline.initOptional(device, nq, "m5_" ++ name, false) catch null;
                        @field(k, name) = p;
                        if (p == null) nq_ok = false;
                    }
                }
                k.use_nax_quant = nq_ok;
            }
        }
        return k;
    }

    pub fn deinit(k: *Kernels) void {
        inline for (@typeInfo(Kernels).@"struct".field_names, @typeInfo(Kernels).@"struct".field_types) |name, T| {
            if (T == mtl.Pipeline) {
                @field(k, name).deinit();
            } else if (T == ?mtl.Pipeline) {
                if (@field(k, name)) |p| p.deinit();
            }
        }
    }

    pub fn linear(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        x: Ref,
        w: Ref,
        y: Ref,
        f32_out: bool,
        M: u32,
        N: u32,
        K: u32,
        x_stride: u32,
        y_stride: u32,
        flags: u32,
        clamp_scale: f32,
    ) void {
        const xs = if (x_stride == 0) K else x_stride;
        const args: LinearArgs = .{
            .M = M,
            .N = N,
            .K = K,
            .x_stride = xs,
            .y_stride = if (y_stride == 0) N else y_stride,
            .flags = flags,
            .clamp_scale = clamp_scale,
        };
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(y.buf, y.off, 2);
        e.setValue(args, 3);
        if (M == 1) {
            if (N <= 1024) {
                e.setPipeline(if (f32_out) k.bf16_mv_f32_sk else k.bf16_mv_bf16_sk);
                e.dispatchGroups(mtl.Size.of(N, 1, 1), mtl.Size.of(256, 1, 1));
            } else if (f32_out) {
                e.setPipeline(k.bf16_mv_f32_c1);
                e.dispatchGroups(mtl.Size.of((N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
            } else {
                e.setPipeline(k.bf16_mv_bf16_c1);
                e.dispatchGroups(mtl.Size.of((N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
            }
            return;
        }
        if (M <= 16 and N <= 1024) {
            e.setPipeline(if (f32_out) k.bf16_mv_f32_sk_r4 else k.bf16_mv_bf16_sk_r4);
            e.dispatchGroups(mtl.Size.of(N, (M + 3) / 4, 1), mtl.Size.of(256, 1, 1));
            return;
        }
        if (k.use_nax and xs == K and M > 16 and N >= 16) {
            if (f32_out) {
                e.setPipeline(k.bf16_nax_f32.?);
                e.dispatchGroups(mtl.Size.of((N + 63) / 64, (M + 63) / 64, 1), mtl.Size.of(128, 1, 1));
            } else if (N <= 512 or M < 32) {
                e.setPipeline(k.bf16_nax_bf16_s.?);
                e.dispatchGroups(mtl.Size.of((N + 63) / 64, (M + 31) / 32, 1), mtl.Size.of(128, 1, 1));
            } else {
                e.setPipeline(k.bf16_nax_bf16.?);
                e.dispatchGroups(mtl.Size.of((N + 127) / 128, (M + 63) / 64, 1), mtl.Size.of(128, 1, 1));
            }
            return;
        }
        if (M > 16 and N >= 64 and N % 64 == 0 and K % 32 == 0) {
            e.setPipeline(if (f32_out) k.bf16_mm_f32 else k.bf16_mm_bf16);
            e.dispatchGroups(mtl.Size.of((N + 63) / 64, (M + 31) / 32, 1), mtl.Size.of(128, 1, 1));
        } else if (f32_out and M >= 8) {
            e.setPipeline(k.bf16_mv_f32_r8);
            e.dispatchGroups(mtl.Size.of((N + 3) / 4, (M + 7) / 8, 1), mtl.Size.of(128, 1, 1));
        } else {
            e.setPipeline(if (f32_out) k.bf16_mv_f32_r4 else k.bf16_mv_bf16_r4);
            e.dispatchGroups(mtl.Size.of((N + 3) / 4, (M + 3) / 4, 1), mtl.Size.of(128, 1, 1));
        }
    }

    pub fn linearQ8(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        x: Ref,
        wq: mtl.Buffer,
        ws: mtl.Buffer,
        y: Ref,
        f32_out: bool,
        M: u32,
        N: u32,
        K: u32,
        flags: u32,
        clamp_scale: f32,
    ) void {
        const args: LinearArgs = .{ .M = M, .N = N, .K = K, .x_stride = K, .y_stride = N, .flags = flags, .clamp_scale = clamp_scale };
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(wq, 0, 1);
        e.setBuffer(ws, 0, 2);
        e.setBuffer(y.buf, y.off, 3);
        e.setValue(args, 4);
        if (M == 1) {
            if (f32_out and N >= 16384) {
                e.setPipeline(k.q8_mv_f32_c4);
                e.dispatchGroups(mtl.Size.of((N + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
            } else if (!f32_out and N >= 1024) {
                e.setPipeline(k.q8_mv_bf16_c2);
                e.dispatchGroups(mtl.Size.of((N + 7) / 8, 1, 1), mtl.Size.of(128, 1, 1));
            } else {
                e.setPipeline(if (f32_out) k.q8_mv_f32_c1 else k.q8_mv_bf16_c1);
                e.dispatchGroups(mtl.Size.of((N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
            }
        } else if (M == 2) {
            e.setPipeline(if (f32_out) k.q8_mv_f32_r2 else k.q8_mv_bf16_r2);
            e.dispatchGroups(mtl.Size.of((N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
        } else if (M == 3) {
            e.setPipeline(if (f32_out) k.q8_mv_f32_r3 else k.q8_mv_bf16_r3);
            e.dispatchGroups(mtl.Size.of((N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
        } else if (M == 4) {
            e.setPipeline(if (f32_out) k.q8_mv_f32_r4 else k.q8_mv_bf16_r4);
            e.dispatchGroups(mtl.Size.of((N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
        } else {
            e.setPipeline(if (f32_out) k.q8_mv_f32_r8 else k.q8_mv_bf16_r8);
            e.dispatchGroups(mtl.Size.of((N + 3) / 4, (M + 7) / 8, 1), mtl.Size.of(128, 1, 1));
        }
    }

    pub fn linearQ8Nax(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, wq: mtl.Buffer, ws: mtl.Buffer, y: Ref, f32_out: bool, M: u32, N: u32, K: u32, flags: u32, clamp_scale: f32) void {
        const args: LinearArgs = .{ .M = M, .N = N, .K = K, .x_stride = K, .y_stride = N, .flags = flags, .clamp_scale = clamp_scale };
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(wq, 0, 1);
        e.setBuffer(ws, 0, 2);
        e.setBuffer(y.buf, y.off, 3);
        e.setValue(args, 4);
        if (f32_out and N >= 16384) {
            e.setPipeline(if (M <= 8) k.q8_nax8_f32_t4.? else k.q8_nax_f32_t4.?);
            e.dispatchGroups(mtl.Size.of((N + 127) / 128, 1, 1), mtl.Size.of(128, 1, 1));
        } else {
            e.setPipeline(if (f32_out) k.q8_nax_f32_sk4.? else k.q8_nax_bf16_sk4.?);
            e.dispatchGroups(mtl.Size.of((N + 31) / 32, 1, 1), mtl.Size.of(128, 1, 1));
        }
    }

    pub fn linearQ4(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        x: Ref,
        wq: mtl.Buffer,
        ws: mtl.Buffer,
        y: Ref,
        f32_out: bool,
        M: u32,
        N: u32,
        K: u32,
        flags: u32,
        clamp_scale: f32,
    ) void {
        const args: LinearArgs = .{ .M = M, .N = N, .K = K, .x_stride = K, .y_stride = N, .flags = flags, .clamp_scale = clamp_scale };
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(wq, 0, 1);
        e.setBuffer(ws, 0, 2);
        e.setBuffer(y.buf, y.off, 3);
        e.setValue(args, 4);
        if (M == 1) {
            if (!f32_out and N >= 1024) {
                e.setPipeline(k.q4_mv_bf16_c2);
                e.dispatchGroups(mtl.Size.of((N + 7) / 8, 1, 1), mtl.Size.of(128, 1, 1));
            } else {
                e.setPipeline(if (f32_out) k.q4_mv_f32_c1 else k.q4_mv_bf16_c1);
                e.dispatchGroups(mtl.Size.of((N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
            }
        } else if (M == 2) {
            e.setPipeline(if (f32_out) k.q4_mv_f32_r2 else k.q4_mv_bf16_r2);
            e.dispatchGroups(mtl.Size.of((N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
        } else if (M == 3) {
            e.setPipeline(if (f32_out) k.q4_mv_f32_r3 else k.q4_mv_bf16_r3);
            e.dispatchGroups(mtl.Size.of((N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
        } else if (M == 4) {
            e.setPipeline(if (f32_out) k.q4_mv_f32_r4 else k.q4_mv_bf16_r4);
            e.dispatchGroups(mtl.Size.of((N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
        } else {
            e.setPipeline(if (f32_out) k.q4_mv_f32_r8 else k.q4_mv_bf16_r8);
            e.dispatchGroups(mtl.Size.of((N + 3) / 4, (M + 7) / 8, 1), mtl.Size.of(128, 1, 1));
        }
    }

    pub fn linearQ4a(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        x: Ref,
        wq: mtl.Buffer,
        ws: mtl.Buffer,
        y: Ref,
        f32_out: bool,
        M: u32,
        N: u32,
        K: u32,
        flags: u32,
        clamp_scale: f32,
    ) void {
        const args: LinearArgs = .{ .M = M, .N = N, .K = K, .x_stride = K, .y_stride = N, .flags = flags, .clamp_scale = clamp_scale };
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(wq, 0, 1);
        e.setBuffer(ws, 0, 2);
        e.setBuffer(y.buf, y.off, 3);
        e.setValue(args, 4);
        if (M == 1) {
            if (!f32_out and N >= 1024) {
                e.setPipeline(k.q4a_mv_bf16_c2);
                e.dispatchGroups(mtl.Size.of((N + 7) / 8, 1, 1), mtl.Size.of(128, 1, 1));
            } else {
                e.setPipeline(if (f32_out) k.q4a_mv_f32_c1 else k.q4a_mv_bf16_c1);
                e.dispatchGroups(mtl.Size.of((N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
            }
        } else if (M == 2) {
            e.setPipeline(if (f32_out) k.q4a_mv_f32_r2 else k.q4a_mv_bf16_r2);
            e.dispatchGroups(mtl.Size.of((N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
        } else if (M == 3) {
            e.setPipeline(if (f32_out) k.q4a_mv_f32_r3 else k.q4a_mv_bf16_r3);
            e.dispatchGroups(mtl.Size.of((N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
        } else if (M == 4) {
            e.setPipeline(if (f32_out) k.q4a_mv_f32_r4 else k.q4a_mv_bf16_r4);
            e.dispatchGroups(mtl.Size.of((N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
        } else {
            e.setPipeline(if (f32_out) k.q4a_mv_f32_r8 else k.q4a_mv_bf16_r8);
            e.dispatchGroups(mtl.Size.of((N + 3) / 4, (M + 7) / 8, 1), mtl.Size.of(128, 1, 1));
        }
    }

    pub fn linearQ4aNax(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, wq: mtl.Buffer, ws: mtl.Buffer, sums: mtl.Buffer, y: Ref, sums_out: mtl.Buffer, f32_out: bool, is_g64: bool, is_n16: bool, M: u32, N: u32, K: u32, flags: u32, clamp_scale: f32) void {
        const args: LinearArgs = .{ .M = M, .N = N, .K = K, .x_stride = K, .y_stride = N, .flags = flags, .clamp_scale = clamp_scale };
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(wq, 0, 1);
        e.setBuffer(ws, 0, 2);
        e.setBuffer(sums, 0, 3);
        e.setBuffer(y.buf, y.off, 4);
        e.setBuffer(sums_out, 0, 5);
        e.setValue(args, 6);
        const m8 = M <= 8;
        if (f32_out) {
            e.setPipeline(if (m8) k.q4a32_nax8_f32_t4.? else k.q4a32_nax_f32_t4.?);
            e.dispatchGroups(mtl.Size.of((N + 127) / 128, 1, 1), mtl.Size.of(128, 1, 1));
        } else if (is_n16) {
            const use_sk8 = K >= 1536;
            const pipe = if (is_g64) (if (use_sk8) (if (m8) k.q4a64_nax8_16_bf16_sk8.? else k.q4a64_nax16_bf16_sk8.?) else (if (m8) k.q4a64_nax8_16_bf16_sk4.? else k.q4a64_nax16_bf16_sk4.?)) else (if (use_sk8) (if (m8) k.q4a32_nax8_16_bf16_sk8.? else k.q4a32_nax16_bf16_sk8.?) else (if (m8) k.q4a32_nax8_16_bf16_sk4.? else k.q4a32_nax16_bf16_sk4.?));
            e.setPipeline(pipe);
            e.dispatchGroups(mtl.Size.of((N + 15) / 16, 1, 1), mtl.Size.of(if (use_sk8) 256 else 128, 1, 1));
        } else if (!is_g64 and K >= 3072) {
            e.setPipeline(if (m8) k.q4a32_nax8_bf16_sk8.? else k.q4a32_nax_bf16_sk8.?);
            e.dispatchGroups(mtl.Size.of((N + 31) / 32, 1, 1), mtl.Size.of(256, 1, 1));
        } else {
            const pipe = if (is_g64) (if (m8) k.q4a64_nax8_bf16_sk4.? else k.q4a64_nax_bf16_sk4.?) else (if (m8) k.q4a32_nax8_bf16_sk4.? else k.q4a32_nax_bf16_sk4.?);
            e.setPipeline(pipe);
            e.dispatchGroups(mtl.Size.of((N + 31) / 32, 1, 1), mtl.Size.of(128, 1, 1));
        }
    }

    pub fn layerNorm(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, b: Ref, y: Ref, rows: u32, D: u32, x_stride: u32, y_stride: u32, eps: f32) void {
        e.setPipeline(k.layernorm);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(b.buf, b.off, 2);
        e.setBuffer(y.buf, y.off, 3);
        e.setValue(LnArgs{ .rows = rows, .D = D, .x_stride = if (x_stride == 0) D else x_stride, .y_stride = if (y_stride == 0) D else y_stride, .eps = eps }, 4);
        const nt: usize = if (D <= 128) 128 else 256;
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(nt, 1, 1));
    }
};
