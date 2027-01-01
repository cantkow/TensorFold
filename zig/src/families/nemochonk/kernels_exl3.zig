//! Metal 4 EXL3 (4.0 bpw mcg) pipelines and dispatchers for NemoChonk pair-repacked dense & dead-neuron-pruned MoE.
const std = @import("std");
const mtl = @import("metal");
const store = @import("store.zig");
const loader = @import("kernels_load.zig");

pub const Ref = store.Ref;

pub const RotInArgs = extern struct {
    rows: u32,
    k: u32,
    x_stride: u32,
    pad: u32 = 0,
};

pub const RotOutArgs = extern struct {
    rows: u32,
    n: u32,
    y_stride: u32,
    splits: u32,
};

pub const Relu2RotArgs = extern struct {
    rows: u32,
    n: u32,
    splits: u32,
    pad: u32 = 0,
    clamp_scale: f32,
};

pub const DenseArgs = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    pad: u32 = 0,
    ks: u64,
    ns: u64,
};

pub const Fp16GemmArgs = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    swz: u32,
    tn: u32,
    tm: u32,
    y_stride: u32 = 0,
    pad1: u32 = 0,
    clamp_scale: f32 = 0.0,
    pad2: u32 = 0,
};

pub const ExpertDesc = extern struct {
    w1_trellis: u64,
    w2_trellis: u64,
    w1_svh: u64,
    w2_suh: u64,
    w2_svh: u64,
    active_i: u32,
    padded_i: u32,
    w1_n_stride: u64,
    w2_n_stride: u64,
};

pub const MoeArgs = extern struct {
    rows: u32,
    latent: u32,
    max_inter: u32,
    experts: u32,
    topk: u32,
    bucketed: u32,
    clamp_scale: f32,
    pad: u32 = 0,
};

pub const DenseWeight = struct {
    trellis: Ref,
    suh: Ref,
    svh: Ref,
    srow: ?Ref = null,
    N: u32,
    K: u32,
    ks: u64,
    ns: u64,
    bits: u8 = 4,
};

pub const MoeWeight = struct {
    slab: mtl.Buffer,
    table: mtl.Buffer, // ExpertDesc[E]
    w1_suh: Ref, // shared [L] f16 across all E experts
    max_padded_i: u32,
    bits: u8 = 4,
};

pub const ScratchRefs = struct {
    x_rot: Ref,
    sums: Ref,
    deq_w: Ref,
    xp_x_rot: Ref,
    xp_x_sorted: Ref,
    xp_act_rot: Ref,
    xp_out: Ref,
    xp_sums: Ref,
    buckets: Ref,
    bpairs: Ref,
    where: Ref,
    bcount: Ref,
    ind: Ref,
};

inline fn sync(e: mtl.ComputeEncoder) void {
    if (e.dispatchType() == .concurrent) e.barrier();
}

pub const Pipelines = struct {
    rot_in: mtl.Pipeline,
    rot_out: mtl.Pipeline,
    rot_out_relu2_rot_in: mtl.Pipeline,
    fq2_rot_out: mtl.Pipeline,
    fq2_rot_out_relu2_rot_in: mtl.Pipeline,
    k6_m: [6]?mtl.Pipeline = .{ null, null, null, null, null, null },
    k6_sk4_m: [6]?mtl.Pipeline = .{ null, null, null, null, null, null },
    k6_deq_f16: ?mtl.Pipeline = null,
    k4_m: [6]?mtl.Pipeline = .{ null, null, null, null, null, null },
    k4_sk4_m: [6]?mtl.Pipeline = .{ null, null, null, null, null, null },
    k4_deq_f16: ?mtl.Pipeline = null,
    k3_m: [6]?mtl.Pipeline = .{ null, null, null, null, null, null },
    k3_sk4_m: [6]?mtl.Pipeline = .{ null, null, null, null, null, null },
    k3_deq_f16: ?mtl.Pipeline = null,
    fq2_k3_m: [6]?mtl.Pipeline = .{ null, null, null, null, null, null },
    fq2_k3_sk4_m: [6]?mtl.Pipeline = .{ null, null, null, null, null, null },
    fq2_k3_deq_f16: ?mtl.Pipeline = null,
    fp16_gemm_out: ?mtl.Pipeline = null,
    fp16_gemm_out_m128: ?mtl.Pipeline = null,
    fp16_gemm_relu2_rot: ?mtl.Pipeline = null,

    xp_bucket: mtl.Pipeline,
    xp_gather_x: mtl.Pipeline,
    xp_act_rot_in: mtl.Pipeline,
    xp_w2_out: mtl.Pipeline,
    xp_w2_out_combine_norm: mtl.Pipeline,
    xp_fq2_act_rot_in: mtl.Pipeline,
    xp_fq2_w2_out: mtl.Pipeline,
    xp_fq2_w2_out_combine_norm: mtl.Pipeline,
    xp_combine_norm_bf16: mtl.Pipeline,
    xp_w1_m1: ?mtl.Pipeline = null,
    xp_w1_m8: ?mtl.Pipeline = null,
    xp_w1_m16: ?mtl.Pipeline = null,
    xp_w1_act_m1: ?mtl.Pipeline = null,
    xp_w1_act_m8: ?mtl.Pipeline = null,
    xp_w1_act_m16: ?mtl.Pipeline = null,
    xp_w1_act_m32: ?mtl.Pipeline = null,
    xp_w1_p128_act: ?mtl.Pipeline = null,
    xp_w2_m1: ?mtl.Pipeline = null,
    xp_w2_m8: ?mtl.Pipeline = null,
    xp_w2_m16: ?mtl.Pipeline = null,
    xp_w2_m32: ?mtl.Pipeline = null,
    xp_w2_p128_out: ?mtl.Pipeline = null,
    xp_k3p5_w1_m1: ?mtl.Pipeline = null,
    xp_k3p5_w1_m8: ?mtl.Pipeline = null,
    xp_k3p5_w1_m16: ?mtl.Pipeline = null,
    xp_k3p5_w1_act_m1: ?mtl.Pipeline = null,
    xp_k3p5_w1_act_m8: ?mtl.Pipeline = null,
    xp_k3p5_w1_act_m16: ?mtl.Pipeline = null,
    xp_k3p5_w1_act_m32: ?mtl.Pipeline = null,
    xp_k3p5_w1_p128_act: ?mtl.Pipeline = null,
    xp_k3p5_w2_m1: ?mtl.Pipeline = null,
    xp_k3p5_w2_m8: ?mtl.Pipeline = null,
    xp_k3p5_w2_m16: ?mtl.Pipeline = null,
    xp_k3p5_w2_m32: ?mtl.Pipeline = null,
    xp_k3p5_w2_p128_out: ?mtl.Pipeline = null,
    xp_k3_w1_m1: ?mtl.Pipeline = null,
    xp_k3_w1_m8: ?mtl.Pipeline = null,
    xp_k3_w1_m16: ?mtl.Pipeline = null,
    xp_k3_w1_act_m1: ?mtl.Pipeline = null,
    xp_k3_w1_act_m8: ?mtl.Pipeline = null,
    xp_k3_w1_act_m16: ?mtl.Pipeline = null,
    xp_k3_w1_act_m32: ?mtl.Pipeline = null,
    xp_k3_w1_p128_act: ?mtl.Pipeline = null,
    xp_k3_w2_m1: ?mtl.Pipeline = null,
    xp_k3_w2_m8: ?mtl.Pipeline = null,
    xp_k3_w2_m16: ?mtl.Pipeline = null,
    xp_k3_w2_m32: ?mtl.Pipeline = null,
    xp_k3_w2_p128_out: ?mtl.Pipeline = null,
    xp_k2p5_w1_m1: ?mtl.Pipeline = null,
    xp_k2p5_w1_m8: ?mtl.Pipeline = null,
    xp_k2p5_w1_m16: ?mtl.Pipeline = null,
    xp_k2p5_w1_act_m1: ?mtl.Pipeline = null,
    xp_k2p5_w1_act_m8: ?mtl.Pipeline = null,
    xp_k2p5_w1_act_m16: ?mtl.Pipeline = null,
    xp_k2p5_w1_act_m32: ?mtl.Pipeline = null,
    xp_k2p5_w1_p128_act: ?mtl.Pipeline = null,
    xp_k2p5_w2_m1: ?mtl.Pipeline = null,
    xp_k2p5_w2_m8: ?mtl.Pipeline = null,
    xp_k2p5_w2_m16: ?mtl.Pipeline = null,
    xp_k2p5_w2_m32: ?mtl.Pipeline = null,
    xp_k2p5_w2_p128_out: ?mtl.Pipeline = null,
    xp_fq2_k2p5_w1_m1: ?mtl.Pipeline = null,
    xp_fq2_k2p5_w1_m8: ?mtl.Pipeline = null,
    xp_fq2_k2p5_w1_m16: ?mtl.Pipeline = null,
    xp_fq2_k2p5_w1_act_m1: ?mtl.Pipeline = null,
    xp_fq2_k2p5_w1_act_m8: ?mtl.Pipeline = null,
    xp_fq2_k2p5_w1_act_m16: ?mtl.Pipeline = null,
    xp_fq2_k2p5_w1_act_m32: ?mtl.Pipeline = null,
    xp_fq2_k2p5_w1_p128_act: ?mtl.Pipeline = null,
    xp_fq2_k2p5_w2_m1: ?mtl.Pipeline = null,
    xp_fq2_k2p5_w2_m8: ?mtl.Pipeline = null,
    xp_fq2_k2p5_w2_m16: ?mtl.Pipeline = null,
    xp_fq2_k2p5_w2_m32: ?mtl.Pipeline = null,
    xp_fq2_k2p5_w2_p128_out: ?mtl.Pipeline = null,

    pub fn load(device: mtl.Device, lib: mtl.Library) !Pipelines {
        var p = Pipelines{
            .rot_in = try mtl.Pipeline.init(device, lib, "nc_exl3_rot_in", false),
            .rot_out = try mtl.Pipeline.init(device, lib, "nc_exl3_rot_out", false),
            .rot_out_relu2_rot_in = try mtl.Pipeline.init(device, lib, "nc_exl3_rot_out_relu2_rot_in", false),
            .fq2_rot_out = try mtl.Pipeline.init(device, lib, "nc_fq2_rot_out", false),
            .fq2_rot_out_relu2_rot_in = try mtl.Pipeline.init(device, lib, "nc_fq2_rot_out_relu2_rot_in", false),
            .xp_bucket = try mtl.Pipeline.init(device, lib, "nc_xp_exl3_bucket", false),
            .xp_gather_x = try mtl.Pipeline.init(device, lib, "nc_xp_exl3_gather_x", false),
            .xp_act_rot_in = try mtl.Pipeline.init(device, lib, "nc_xp_exl3_act_rot_in", false),
            .xp_w2_out = try mtl.Pipeline.init(device, lib, "nc_xp_exl3_w2_out", false),
            .xp_w2_out_combine_norm = try mtl.Pipeline.init(device, lib, "nc_xp_exl3_w2_out_combine_norm", false),
            .xp_fq2_act_rot_in = try mtl.Pipeline.init(device, lib, "nc_xp_fq2_act_rot_in", false),
            .xp_fq2_w2_out = try mtl.Pipeline.init(device, lib, "nc_xp_fq2_w2_out", false),
            .xp_fq2_w2_out_combine_norm = try mtl.Pipeline.init(device, lib, "nc_xp_fq2_w2_out_combine_norm", false),
            .xp_combine_norm_bf16 = try mtl.Pipeline.init(device, lib, "nc_xp_exl3_combine_norm_bf16", false),
        };
        const m6_names = [_][]const u8{ "nc_exl3_k6_m1", "nc_exl3_k6_m2", "nc_exl3_k6_m4", "nc_exl3_k6_m8", "nc_exl3_k6_m16", "nc_exl3_k6_m32" };
        const sk6_names = [_][]const u8{ "nc_exl3_k6_sk4_m1", "nc_exl3_k6_sk4_m2", "nc_exl3_k6_sk4_m4", "nc_exl3_k6_sk4_m8", "nc_exl3_k6_sk4_m16", "nc_exl3_k6_sk4_m32" };
        const m_names = [_][]const u8{ "nc_exl3_k4_m1", "nc_exl3_k4_m2", "nc_exl3_k4_m4", "nc_exl3_k4_m8", "nc_exl3_k4_m16", "nc_exl3_k4_m32" };
        const sk_names = [_][]const u8{ "nc_exl3_k4_sk4_m1", "nc_exl3_k4_sk4_m2", "nc_exl3_k4_sk4_m4", "nc_exl3_k4_sk4_m8", "nc_exl3_k4_sk4_m16", "nc_exl3_k4_sk4_m32" };
        const m3_names = [_][]const u8{ "nc_exl3_k3_m1", "nc_exl3_k3_m2", "nc_exl3_k3_m4", "nc_exl3_k3_m8", "nc_exl3_k3_m16", "nc_exl3_k3_m32" };
        const sk3_names = [_][]const u8{ "nc_exl3_k3_sk4_m1", "nc_exl3_k3_sk4_m2", "nc_exl3_k3_sk4_m4", "nc_exl3_k3_sk4_m8", "nc_exl3_k3_sk4_m16", "nc_exl3_k3_sk4_m32" };
        const fq3_names = [_][]const u8{ "nc_fq2_k3_m1", "nc_fq2_k3_m2", "nc_fq2_k3_m4", "nc_fq2_k3_m8", "nc_fq2_k3_m16", "nc_fq2_k3_m32" };
        const fq3_sk_names = [_][]const u8{ "nc_fq2_k3_sk4_m1", "nc_fq2_k3_sk4_m2", "nc_fq2_k3_sk4_m4", "nc_fq2_k3_sk4_m8", "nc_fq2_k3_sk4_m16", "nc_fq2_k3_sk4_m32" };
        for (0..6) |i| {
            p.k6_m[i] = loader.loadOptionalNax(mtl.Pipeline, device, lib, m6_names[i]);
            p.k6_sk4_m[i] = loader.loadOptionalNax(mtl.Pipeline, device, lib, sk6_names[i]);
            p.k4_m[i] = loader.loadOptionalNax(mtl.Pipeline, device, lib, m_names[i]);
            p.k4_sk4_m[i] = loader.loadOptionalNax(mtl.Pipeline, device, lib, sk_names[i]);
            p.k3_m[i] = loader.loadOptionalNax(mtl.Pipeline, device, lib, m3_names[i]);
            p.k3_sk4_m[i] = loader.loadOptionalNax(mtl.Pipeline, device, lib, sk3_names[i]);
            p.fq2_k3_m[i] = loader.loadOptionalNax(mtl.Pipeline, device, lib, fq3_names[i]);
            p.fq2_k3_sk4_m[i] = loader.loadOptionalNax(mtl.Pipeline, device, lib, fq3_sk_names[i]);
        }
        p.k6_deq_f16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_exl3_k6_deq_f16");
        p.k4_deq_f16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_exl3_k4_deq_f16");
        p.k3_deq_f16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_exl3_k3_deq_f16");
        p.fq2_k3_deq_f16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_fq2_k3_deq_f16");
        p.fp16_gemm_out = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_exl3_fp16_gemm_out");
        p.fp16_gemm_out_m128 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_exl3_fp16_gemm_out_m128");
        p.fp16_gemm_relu2_rot = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_exl3_fp16_gemm_relu2_rot");

        p.xp_w1_m1 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w1_m1");
        p.xp_w1_m8 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w1_m8");
        p.xp_w1_m16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w1_m16");
        p.xp_w1_act_m1 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w1_act_m1");
        p.xp_w1_act_m8 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w1_act_m8");
        p.xp_w1_act_m16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w1_act_m16");
        p.xp_w1_act_m32 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w1_act_m32");
        p.xp_w1_p128_act = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w1_p128_act");
        p.xp_w2_m1 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w2_m1");
        p.xp_w2_m8 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w2_m8");
        p.xp_w2_m16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w2_m16");
        p.xp_w2_m32 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w2_m32");
        p.xp_w2_p128_out = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w2_p128_out");

        p.xp_k3p5_w1_m1 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3p5_w1_m1");
        p.xp_k3p5_w1_m8 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3p5_w1_m8");
        p.xp_k3p5_w1_m16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3p5_w1_m16");
        p.xp_k3p5_w1_act_m1 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3p5_w1_act_m1");
        p.xp_k3p5_w1_act_m8 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3p5_w1_act_m8");
        p.xp_k3p5_w1_act_m16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3p5_w1_act_m16");
        p.xp_k3p5_w1_act_m32 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3p5_w1_act_m32");
        p.xp_k3p5_w1_p128_act = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3p5_w1_p128_act");
        p.xp_k3p5_w2_m1 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3p5_w2_m1");
        p.xp_k3p5_w2_m8 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3p5_w2_m8");
        p.xp_k3p5_w2_m16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3p5_w2_m16");
        p.xp_k3p5_w2_m32 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3p5_w2_m32");
        p.xp_k3p5_w2_p128_out = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3p5_w2_p128_out");

        p.xp_k3_w1_m1 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3_w1_m1");
        p.xp_k3_w1_m8 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3_w1_m8");
        p.xp_k3_w1_m16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3_w1_m16");
        p.xp_k3_w1_act_m1 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3_w1_act_m1");
        p.xp_k3_w1_act_m8 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3_w1_act_m8");
        p.xp_k3_w1_act_m16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3_w1_act_m16");
        p.xp_k3_w1_act_m32 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3_w1_act_m32");
        p.xp_k3_w1_p128_act = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3_w1_p128_act");
        p.xp_k3_w2_m1 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3_w2_m1");
        p.xp_k3_w2_m8 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3_w2_m8");
        p.xp_k3_w2_m16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3_w2_m16");
        p.xp_k3_w2_m32 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3_w2_m32");
        p.xp_k3_w2_p128_out = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k3_w2_p128_out");

        p.xp_k2p5_w1_m1 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k2p5_w1_m1");
        p.xp_k2p5_w1_m8 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k2p5_w1_m8");
        p.xp_k2p5_w1_m16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k2p5_w1_m16");
        p.xp_k2p5_w1_act_m1 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k2p5_w1_act_m1");
        p.xp_k2p5_w1_act_m8 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k2p5_w1_act_m8");
        p.xp_k2p5_w1_act_m16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k2p5_w1_act_m16");
        p.xp_k2p5_w1_act_m32 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k2p5_w1_act_m32");
        p.xp_k2p5_w1_p128_act = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k2p5_w1_p128_act");
        p.xp_k2p5_w2_m1 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k2p5_w2_m1");
        p.xp_k2p5_w2_m8 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k2p5_w2_m8");
        p.xp_k2p5_w2_m16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k2p5_w2_m16");
        p.xp_k2p5_w2_m32 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k2p5_w2_m32");
        p.xp_k2p5_w2_p128_out = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_k2p5_w2_p128_out");

        p.xp_fq2_k2p5_w1_m1 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_fq2_k2p5_w1_m1");
        p.xp_fq2_k2p5_w1_m8 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_fq2_k2p5_w1_m8");
        p.xp_fq2_k2p5_w1_m16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_fq2_k2p5_w1_m16");
        p.xp_fq2_k2p5_w1_act_m1 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_fq2_k2p5_w1_act_m1");
        p.xp_fq2_k2p5_w1_act_m8 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_fq2_k2p5_w1_act_m8");
        p.xp_fq2_k2p5_w1_act_m16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_fq2_k2p5_w1_act_m16");
        p.xp_fq2_k2p5_w1_act_m32 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_fq2_k2p5_w1_act_m32");
        p.xp_fq2_k2p5_w1_p128_act = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_fq2_k2p5_w1_p128_act");
        p.xp_fq2_k2p5_w2_m1 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_fq2_k2p5_w2_m1");
        p.xp_fq2_k2p5_w2_m8 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_fq2_k2p5_w2_m8");
        p.xp_fq2_k2p5_w2_m16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_fq2_k2p5_w2_m16");
        p.xp_fq2_k2p5_w2_m32 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_fq2_k2p5_w2_m32");
        p.xp_fq2_k2p5_w2_p128_out = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_fq2_k2p5_w2_p128_out");
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        p.rot_in.deinit();
        p.rot_out.deinit();
        p.rot_out_relu2_rot_in.deinit();
        p.fq2_rot_out.deinit();
        p.fq2_rot_out_relu2_rot_in.deinit();
        for (p.k6_m) |opt| if (opt) |pl| pl.deinit();
        for (p.k6_sk4_m) |opt| if (opt) |pl| pl.deinit();
        if (p.k6_deq_f16) |pl| pl.deinit();
        for (p.k4_m) |opt| if (opt) |pl| pl.deinit();
        for (p.k4_sk4_m) |opt| if (opt) |pl| pl.deinit();
        if (p.k4_deq_f16) |pl| pl.deinit();
        for (p.k3_m) |opt| if (opt) |pl| pl.deinit();
        for (p.k3_sk4_m) |opt| if (opt) |pl| pl.deinit();
        if (p.k3_deq_f16) |pl| pl.deinit();
        for (p.fq2_k3_m) |opt| if (opt) |pl| pl.deinit();
        for (p.fq2_k3_sk4_m) |opt| if (opt) |pl| pl.deinit();
        if (p.fq2_k3_deq_f16) |pl| pl.deinit();
        if (p.fp16_gemm_out) |pl| pl.deinit();
        if (p.fp16_gemm_out_m128) |pl| pl.deinit();
        if (p.fp16_gemm_relu2_rot) |pl| pl.deinit();
        p.xp_bucket.deinit();
        p.xp_gather_x.deinit();
        p.xp_act_rot_in.deinit();
        p.xp_w2_out.deinit();
        p.xp_w2_out_combine_norm.deinit();
        p.xp_fq2_act_rot_in.deinit();
        p.xp_fq2_w2_out.deinit();
        p.xp_fq2_w2_out_combine_norm.deinit();
        p.xp_combine_norm_bf16.deinit();
        if (p.xp_w1_m1) |pl| pl.deinit();
        if (p.xp_w1_m8) |pl| pl.deinit();
        if (p.xp_w1_m16) |pl| pl.deinit();
        if (p.xp_w1_act_m1) |pl| pl.deinit();
        if (p.xp_w1_act_m8) |pl| pl.deinit();
        if (p.xp_w1_act_m16) |pl| pl.deinit();
        if (p.xp_w1_act_m32) |pl| pl.deinit();
        if (p.xp_w1_p128_act) |pl| pl.deinit();
        if (p.xp_w2_m1) |pl| pl.deinit();
        if (p.xp_w2_m8) |pl| pl.deinit();
        if (p.xp_w2_m16) |pl| pl.deinit();
        if (p.xp_w2_m32) |pl| pl.deinit();
        if (p.xp_w2_p128_out) |pl| pl.deinit();
        if (p.xp_k3p5_w1_m1) |pl| pl.deinit();
        if (p.xp_k3p5_w1_m8) |pl| pl.deinit();
        if (p.xp_k3p5_w1_m16) |pl| pl.deinit();
        if (p.xp_k3p5_w1_act_m1) |pl| pl.deinit();
        if (p.xp_k3p5_w1_act_m8) |pl| pl.deinit();
        if (p.xp_k3p5_w1_act_m16) |pl| pl.deinit();
        if (p.xp_k3p5_w1_act_m32) |pl| pl.deinit();
        if (p.xp_k3p5_w1_p128_act) |pl| pl.deinit();
        if (p.xp_k3p5_w2_m1) |pl| pl.deinit();
        if (p.xp_k3p5_w2_m8) |pl| pl.deinit();
        if (p.xp_k3p5_w2_m16) |pl| pl.deinit();
        if (p.xp_k3p5_w2_m32) |pl| pl.deinit();
        if (p.xp_k3p5_w2_p128_out) |pl| pl.deinit();
        if (p.xp_k3_w1_m1) |pl| pl.deinit();
        if (p.xp_k3_w1_m8) |pl| pl.deinit();
        if (p.xp_k3_w1_m16) |pl| pl.deinit();
        if (p.xp_k3_w1_act_m1) |pl| pl.deinit();
        if (p.xp_k3_w1_act_m8) |pl| pl.deinit();
        if (p.xp_k3_w1_act_m16) |pl| pl.deinit();
        if (p.xp_k3_w1_act_m32) |pl| pl.deinit();
        if (p.xp_k3_w1_p128_act) |pl| pl.deinit();
        if (p.xp_k3_w2_m1) |pl| pl.deinit();
        if (p.xp_k3_w2_m8) |pl| pl.deinit();
        if (p.xp_k3_w2_m16) |pl| pl.deinit();
        if (p.xp_k3_w2_m32) |pl| pl.deinit();
        if (p.xp_k3_w2_p128_out) |pl| pl.deinit();
        if (p.xp_k2p5_w1_m1) |pl| pl.deinit();
        if (p.xp_k2p5_w1_m8) |pl| pl.deinit();
        if (p.xp_k2p5_w1_m16) |pl| pl.deinit();
        if (p.xp_k2p5_w1_act_m1) |pl| pl.deinit();
        if (p.xp_k2p5_w1_act_m8) |pl| pl.deinit();
        if (p.xp_k2p5_w1_act_m16) |pl| pl.deinit();
        if (p.xp_k2p5_w1_act_m32) |pl| pl.deinit();
        if (p.xp_k2p5_w1_p128_act) |pl| pl.deinit();
        if (p.xp_k2p5_w2_m1) |pl| pl.deinit();
        if (p.xp_k2p5_w2_m8) |pl| pl.deinit();
        if (p.xp_k2p5_w2_m16) |pl| pl.deinit();
        if (p.xp_k2p5_w2_m32) |pl| pl.deinit();
        if (p.xp_k2p5_w2_p128_out) |pl| pl.deinit();
        if (p.xp_fq2_k2p5_w1_m1) |pl| pl.deinit();
        if (p.xp_fq2_k2p5_w1_m8) |pl| pl.deinit();
        if (p.xp_fq2_k2p5_w1_m16) |pl| pl.deinit();
        if (p.xp_fq2_k2p5_w1_act_m1) |pl| pl.deinit();
        if (p.xp_fq2_k2p5_w1_act_m8) |pl| pl.deinit();
        if (p.xp_fq2_k2p5_w1_act_m16) |pl| pl.deinit();
        if (p.xp_fq2_k2p5_w1_act_m32) |pl| pl.deinit();
        if (p.xp_fq2_k2p5_w1_p128_act) |pl| pl.deinit();
        if (p.xp_fq2_k2p5_w2_m1) |pl| pl.deinit();
        if (p.xp_fq2_k2p5_w2_m8) |pl| pl.deinit();
        if (p.xp_fq2_k2p5_w2_m16) |pl| pl.deinit();
        if (p.xp_fq2_k2p5_w2_m32) |pl| pl.deinit();
        if (p.xp_fq2_k2p5_w2_p128_out) |pl| pl.deinit();
    }

    fn rowBucket(rows: u32) usize {
        if (rows <= 1) return 0;
        if (rows <= 2) return 1;
        if (rows <= 4) return 2;
        if (rows <= 8) return 3;
        if (rows <= 16) return 4;
        return 5;
    }

    fn useSk4(rows: u32, n: u32, k: u32) bool {
        return rows <= 32 and n <= 10240 and (k % 512 == 0) and k >= 2048;
    }

    fn encodeMatmulSmall(p: *const Pipelines, e: mtl.ComputeEncoder, x_rot: Ref, w: DenseWeight, sums: Ref, rows: u32) u32 {
        const rb = rowBucket(rows);
        const da = DenseArgs{ .rows = rows, .n = w.N, .k = w.K, .ks = w.ks, .ns = w.ns };
        if (useSk4(rows, w.N, w.K)) {
            const pl = switch (w.bits) {
                103 => p.fq2_k3_sk4_m[rb].?,
                3 => p.k3_sk4_m[rb].?,
                6 => p.k6_sk4_m[rb].?,
                else => p.k4_sk4_m[rb].?,
            };
            e.setPipeline(pl);
            e.setBuffer(x_rot.buf, x_rot.off, 0);
            e.setBuffer(w.trellis.buf, w.trellis.off, 1);
            e.setBuffer(sums.buf, sums.off, 2);
            e.setValue(da, 3);
            e.dispatchGroups(mtl.Size.of(w.N / 32, 1, 4), mtl.Size.of(256, 1, 1));
            return 4;
        }
        const pl = switch (w.bits) {
            103 => p.fq2_k3_m[rb].?,
            3 => p.k3_m[rb].?,
            6 => p.k6_m[rb].?,
            else => p.k4_m[rb].?,
        };
        e.setPipeline(pl);
        e.setBuffer(x_rot.buf, x_rot.off, 0);
        e.setBuffer(w.trellis.buf, w.trellis.off, 1);
        e.setBuffer(sums.buf, sums.off, 2);
        e.setValue(da, 3);
        e.dispatchGroups(mtl.Size.of(w.N / 32, 1, 1), mtl.Size.of(256, 1, 1));
        return 1;
    }

    pub fn encodeRotIn(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, suh: Ref, dst: Ref, rows: u32, k: u32, x_stride: u32) void {
        e.setPipeline(p.rot_in);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(suh.buf, suh.off, 1);
        e.setBuffer(dst.buf, dst.off, 2);
        e.setValue(RotInArgs{ .rows = rows, .k = k, .x_stride = x_stride }, 3);
        e.dispatchGroups(mtl.Size.of((k / 128 + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn encodeRotOut(p: *const Pipelines, e: mtl.ComputeEncoder, sums: Ref, svh: Ref, y: Ref, rows: u32, n: u32, y_stride: u32, splits: u32) void {
        e.setPipeline(p.rot_out);
        e.setBuffer(sums.buf, sums.off, 0);
        e.setBuffer(svh.buf, svh.off, 1);
        e.setBuffer(y.buf, y.off, 2);
        e.setValue(RotOutArgs{ .rows = rows, .n = n, .y_stride = y_stride, .splits = splits }, 3);
        e.dispatchGroups(mtl.Size.of((n / 128 + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn encodeRotOutW(p: *const Pipelines, e: mtl.ComputeEncoder, sums: Ref, w: DenseWeight, y: Ref, rows: u32, y_stride: u32, splits: u32) void {
        if (w.bits >= 100) {
            const sr = w.srow.?;
            e.setPipeline(p.fq2_rot_out);
            e.setBuffer(sums.buf, sums.off, 0);
            e.setBuffer(sr.buf, sr.off, 1);
            e.setBuffer(w.svh.buf, w.svh.off, 2);
            e.setBuffer(y.buf, y.off, 3);
            e.setValue(RotOutArgs{ .rows = rows, .n = w.N, .y_stride = y_stride, .splits = splits }, 4);
            e.dispatchGroups(mtl.Size.of((w.N / 128 + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        p.encodeRotOut(e, sums, w.svh, y, rows, w.N, y_stride, splits);
    }

    fn prefillGrid(rows: u32, n: u32, m128: bool) struct { tn: u32, tm: u32, mb_log: u32, nb_log: u32, gx: u32, gy: u32 } {
        const tn: u32 = (n + 127) / 128;
        const tm: u32 = if (m128) (rows + 127) / 128 else (rows + 63) / 64;
        const mb_log: u32 = if (!m128 and tm >= 16) 4 else if (tm >= 8) 3 else if (tm >= 4) 2 else if (tm >= 2) 1 else 0;
        const nb_log: u32 = if (tn >= 8) 3 else if (tn >= 4) 2 else if (tn >= 2) 1 else 0;
        const mb: u32 = @as(u32, 1) << @intCast(mb_log);
        const nb: u32 = @as(u32, 1) << @intCast(nb_log);
        const n_blocks: u32 = (tn + nb - 1) >> @intCast(nb_log);
        const m_blocks: u32 = (tm + mb - 1) >> @intCast(mb_log);
        return .{ .tn = tn, .tm = tm, .mb_log = mb_log, .nb_log = nb_log, .gx = n_blocks << @intCast(mb_log + nb_log), .gy = m_blocks };
    }

    pub fn encodeDeqF16(p: *const Pipelines, e: mtl.ComputeEncoder, w: DenseWeight, deq_w: Ref) void {
        const da = DenseArgs{ .rows = 0, .n = w.N, .k = w.K, .ks = w.ks, .ns = w.ns };
        if (w.bits >= 100) {
            const sr = w.srow.?;
            e.setPipeline(p.fq2_k3_deq_f16.?);
            e.setBuffer(w.trellis.buf, w.trellis.off, 0);
            e.setBuffer(sr.buf, sr.off, 1);
            e.setBuffer(deq_w.buf, deq_w.off, 2);
            e.setValue(da, 3);
            e.dispatchGroups(mtl.Size.of(w.N / 32, (w.K / 16 + 3) / 4, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        const pl = switch (w.bits) {
            3 => p.k3_deq_f16.?,
            6 => p.k6_deq_f16.?,
            else => p.k4_deq_f16.?,
        };
        e.setPipeline(pl);
        e.setBuffer(w.trellis.buf, w.trellis.off, 0);
        e.setBuffer(deq_w.buf, deq_w.off, 1);
        e.setValue(da, 2);
        e.dispatchGroups(mtl.Size.of(w.N / 32, (w.K / 16 + 3) / 4, 1), mtl.Size.of(128, 1, 1));
    }

    /// Wave 0 for dense EXL3: rot_in (always) || deq_f16 (prefill rows > 32) in parallel before 1 single sync!
    pub fn encodePrep(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: DenseWeight, rows: u32, x_stride: u32, sr: ScratchRefs) void {
        p.encodeRotIn(e, x, w.suh, sr.x_rot, rows, w.K, x_stride);
        if (rows > 32) p.encodeDeqF16(e, w, sr.deq_w);
    }

    fn encodePrefillOut(p: *const Pipelines, e: mtl.ComputeEncoder, x_rot: Ref, w: DenseWeight, y: Ref, rows: u32, y_stride: u32, deq_w: Ref) void {
        const m128 = (w.K > 8192 and rows >= 128 and p.fp16_gemm_out_m128 != null);
        const g = prefillGrid(rows, w.N, m128);
        const ga = Fp16GemmArgs{ .rows = rows, .n = w.N, .k = w.K, .swz = g.mb_log, .tn = g.tn, .tm = g.tm, .y_stride = y_stride, .pad1 = g.nb_log };
        e.setPipeline(if (m128) p.fp16_gemm_out_m128.? else p.fp16_gemm_out.?);
        e.setBuffer(x_rot.buf, x_rot.off, 0);
        e.setBuffer(deq_w.buf, deq_w.off, 1);
        e.setBuffer(w.svh.buf, w.svh.off, 2);
        e.setBuffer(y.buf, y.off, 3);
        e.setValue(ga, 4);
        e.dispatchGroups(mtl.Size.of(g.gx, g.gy, 1), mtl.Size.of(256, 1, 1));
    }

    /// Launch matmul body after encodePrep + sync. Returns 0 when prefill already fused rot_out into y;
    /// returns splits (1 or 4) on decode when caller must call sync + encodeRotOut.
    pub fn denseBody(p: *const Pipelines, e: mtl.ComputeEncoder, w: DenseWeight, y: Ref, rows: u32, y_stride: u32, sr: ScratchRefs) u32 {
        if (rows > 32) {
            p.encodePrefillOut(e, sr.x_rot, w, y, rows, y_stride, sr.deq_w);
            return 0;
        }
        return p.encodeMatmulSmall(e, sr.x_rot, w, sr.sums, rows);
    }

    pub fn dense(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: DenseWeight, y: Ref, rows: u32, x_stride: u32, y_stride: u32, sr: ScratchRefs) void {
        p.encodePrep(e, x, w, rows, x_stride, sr);
        sync(e);

        const splits = p.denseBody(e, w, y, rows, y_stride, sr);
        if (splits == 0) return;
        sync(e);
        p.encodeRotOutW(e, sr.sums, w, y, rows, y_stride, splits);
    }

    /// Launch W1 matmul body after encodePrep + sync. Returns 0 when prefill already fused relu2+rot_in into sr.sums;
    /// returns splits (1 or 4) on decode when caller must call sync + denseFfnW1Tail.
    pub fn denseFfnW1Body(p: *const Pipelines, e: mtl.ComputeEncoder, w1: DenseWeight, w2: DenseWeight, rows: u32, clamp_scale: f32, sr: ScratchRefs) u32 {
        if (rows > 32) {
            const g = prefillGrid(rows, w1.N, false);
            const ga = Fp16GemmArgs{ .rows = rows, .n = w1.N, .k = w1.K, .swz = g.mb_log, .tn = g.tn, .tm = g.tm, .pad1 = g.nb_log, .clamp_scale = clamp_scale };
            e.setPipeline(p.fp16_gemm_relu2_rot.?);
            e.setBuffer(sr.x_rot.buf, sr.x_rot.off, 0);
            e.setBuffer(sr.deq_w.buf, sr.deq_w.off, 1);
            e.setBuffer(w1.svh.buf, w1.svh.off, 2);
            e.setBuffer(w2.suh.buf, w2.suh.off, 3);
            e.setBuffer(sr.sums.buf, sr.sums.off, 4);
            e.setValue(ga, 5);
            e.dispatchGroups(mtl.Size.of(g.gx, g.gy, 1), mtl.Size.of(256, 1, 1));
            return 0;
        }
        return p.encodeMatmulSmall(e, sr.x_rot, w1, sr.sums, rows);
    }

    pub fn denseFfnW1Tail(p: *const Pipelines, e: mtl.ComputeEncoder, w1: DenseWeight, w2: DenseWeight, rows: u32, splits: u32, clamp_scale: f32, sr: ScratchRefs) void {
        if (w1.bits >= 100) {
            const srow = w1.srow.?;
            e.setPipeline(p.fq2_rot_out_relu2_rot_in);
            e.setBuffer(sr.sums.buf, sr.sums.off, 0);
            e.setBuffer(srow.buf, srow.off, 1);
            e.setBuffer(w1.svh.buf, w1.svh.off, 2);
            e.setBuffer(w2.suh.buf, w2.suh.off, 3);
            e.setBuffer(sr.x_rot.buf, sr.x_rot.off, 4);
            e.setValue(Relu2RotArgs{ .rows = rows, .n = w1.N, .splits = splits, .clamp_scale = clamp_scale }, 5);
            e.dispatchGroups(mtl.Size.of((w1.N / 128 + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        e.setPipeline(p.rot_out_relu2_rot_in);
        e.setBuffer(sr.sums.buf, sr.sums.off, 0);
        e.setBuffer(w1.svh.buf, w1.svh.off, 1);
        e.setBuffer(w2.suh.buf, w2.suh.off, 2);
        e.setBuffer(sr.x_rot.buf, sr.x_rot.off, 3);
        e.setValue(Relu2RotArgs{ .rows = rows, .n = w1.N, .splits = splits, .clamp_scale = clamp_scale }, 4);
        e.dispatchGroups(mtl.Size.of((w1.N / 128 + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
    }

    /// Stage 1 of split FFN: (rot_in || deq_f16) -> W1 -> fused rot_out + clamped_relu2 + W2 rot_in.
    /// Decode (<=32): leaves act_rot in sr.x_rot; Prefill (>32): fused kernel writes act_rot directly to sr.sums!
    pub fn denseFfnW1(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w1: DenseWeight, w2: DenseWeight, rows: u32, clamp_scale: f32, sr: ScratchRefs) void {
        p.encodePrep(e, x, w1, rows, w1.K, sr);
        sync(e);
        const s1 = p.denseFfnW1Body(e, w1, w2, rows, clamp_scale, sr);
        if (s1 == 0) return;
        sync(e);
        p.denseFfnW1Tail(e, w1, w2, rows, s1, clamp_scale, sr);
    }

    /// Launch W2 matmul body (caller must have called encodeDeqF16 + sync on prefill!). Returns 0 on prefill; splits on decode.
    pub fn denseFfnW2Body(p: *const Pipelines, e: mtl.ComputeEncoder, w2: DenseWeight, y: Ref, rows: u32, sr: ScratchRefs) u32 {
        if (rows > 32) {
            p.encodePrefillOut(e, sr.sums, w2, y, rows, w2.N, sr.deq_w);
            return 0;
        }
        return p.encodeMatmulSmall(e, sr.x_rot, w2, sr.sums, rows);
    }

    /// Stage 2 of split FFN: W2(act_rot) -> rot_out -> y.
    pub fn denseFfnW2(p: *const Pipelines, e: mtl.ComputeEncoder, w2: DenseWeight, y: Ref, rows: u32, sr: ScratchRefs) void {
        if (rows > 32) {
            p.encodeDeqF16(e, w2, sr.deq_w);
            sync(e);
        }
        const s2 = p.denseFfnW2Body(e, w2, y, rows, sr);
        if (s2 == 0) return;
        sync(e);
        p.encodeRotOutW(e, sr.sums, w2, y, rows, w2.N, s2);
    }

    /// Fused W1 -> clamped_relu2 -> W2 (eliminates intermediate BF16 DRAM round-trip).
    pub fn denseFfn(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w1: DenseWeight, w2: DenseWeight, y: Ref, rows: u32, clamp_scale: f32, sr: ScratchRefs) void {
        p.denseFfnW1(e, x, w1, w2, rows, clamp_scale, sr);
        sync(e);
        p.denseFfnW2(e, w2, y, rows, sr);
    }

    fn moeArgs(rows: u32, latent: u32, max_inter: u32, experts: u32, topk: u32, clamp_scale: f32) MoeArgs {
        return .{
            .rows = rows,
            .latent = latent,
            .max_inter = max_inter,
            .experts = experts,
            .topk = topk,
            .bucketed = if (rows > 1) 1 else 0,
            .clamp_scale = clamp_scale,
        };
    }

    /// Routed MoE Stage A (can run in Wave 2 right alongside routeTopk!): rotate lat_in once per token.
    pub fn routedRotIn(p: *const Pipelines, e: mtl.ComputeEncoder, lat_in: Ref, xm: *const MoeWeight, rows: u32, latent: u32, sr: ScratchRefs) void {
        p.encodeRotIn(e, lat_in, xm.w1_suh, sr.xp_x_rot, rows, latent, latent);
    }

    /// Routed MoE Stage B (rows >= 2): bucket active (row, slot) pairs by expert id + build indirect args.
    pub fn routedBucket(p: *const Pipelines, e: mtl.ComputeEncoder, tids: Ref, rows: u32, latent: u32, max_inter: u32, experts: u32, topk: u32, sr: ScratchRefs) void {
        const ma = moeArgs(rows, latent, max_inter, experts, topk, 0.0);
        e.setPipeline(p.xp_bucket);
        e.setBuffer(tids.buf, tids.off, 0);
        e.setBuffer(sr.buckets.buf, sr.buckets.off, 1);
        e.setBuffer(sr.bpairs.buf, sr.bpairs.off, 2);
        e.setBuffer(sr.where.buf, sr.where.off, 3);
        e.setBuffer(sr.bcount.buf, sr.bcount.off, 4);
        e.setBuffer(sr.ind.buf, sr.ind.off, 5);
        e.setValue(ma, 6);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    }

    /// Routed MoE Stage C (rows >= 2): gather rotated lat_in into bucket order.
    pub fn routedGather(p: *const Pipelines, e: mtl.ComputeEncoder, rows: u32, latent: u32, max_inter: u32, experts: u32, topk: u32, sr: ScratchRefs) void {
        const pairs = rows * topk;
        const ma = moeArgs(rows, latent, max_inter, experts, topk, 0.0);
        e.setPipeline(p.xp_gather_x);
        e.setBuffer(sr.xp_x_rot.buf, sr.xp_x_rot.off, 0);
        e.setBuffer(sr.bpairs.buf, sr.bpairs.off, 1);
        e.setBuffer(sr.xp_x_sorted.buf, sr.xp_x_sorted.off, 2);
        e.setValue(ma, 3);
        e.dispatchGroups(mtl.Size.of((pairs + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
    }

    /// Routed MoE Stage D: W1 matmul (m1/m8/m16 SK=4 for <=16; fused p128_act for >16).
    pub fn routedW1(p: *const Pipelines, e: mtl.ComputeEncoder, xm: *const MoeWeight, tids: Ref, rows: u32, latent: u32, max_inter: u32, experts: u32, topk: u32, clamp_scale: f32, sr: ScratchRefs) void {
        const ma = moeArgs(rows, latent, max_inter, experts, topk, clamp_scale);
        const bits = xm.bits;
        if (rows == 1) {
            const pl = switch (bits) {
                125 => p.xp_fq2_k2p5_w1_m1.?,
                25 => p.xp_k2p5_w1_m1.?,
                3 => p.xp_k3_w1_m1.?,
                35 => p.xp_k3p5_w1_m1.?,
                else => p.xp_w1_m1.?,
            };
            e.setPipeline(pl);
            e.setBuffer(sr.xp_x_rot.buf, sr.xp_x_rot.off, 0);
            e.setBuffer(xm.table, 0, 1);
            e.setBuffer(tids.buf, tids.off, 2);
            e.setBuffer(sr.buckets.buf, sr.buckets.off, 3);
            e.setBuffer(sr.bcount.buf, sr.bcount.off, 4);
            e.setBuffer(sr.xp_sums.buf, sr.xp_sums.off, 5);
            e.setValue(ma, 6);
            e.dispatchGroups(mtl.Size.of(xm.max_padded_i / 32, topk, 1), mtl.Size.of(128, 1, 1));
        } else if (rows <= 16) {
            const pl = switch (bits) {
                125 => if (rows <= 8) p.xp_fq2_k2p5_w1_m8.? else p.xp_fq2_k2p5_w1_m16.?,
                25 => if (rows <= 8) p.xp_k2p5_w1_m8.? else p.xp_k2p5_w1_m16.?,
                3 => if (rows <= 8) p.xp_k3_w1_m8.? else p.xp_k3_w1_m16.?,
                35 => if (rows <= 8) p.xp_k3p5_w1_m8.? else p.xp_k3p5_w1_m16.?,
                else => if (rows <= 8) p.xp_w1_m8.? else p.xp_w1_m16.?,
            };
            e.setPipeline(pl);
            e.setBuffer(sr.xp_x_sorted.buf, sr.xp_x_sorted.off, 0);
            e.setBuffer(xm.table, 0, 1);
            e.setBuffer(tids.buf, tids.off, 2);
            e.setBuffer(sr.buckets.buf, sr.buckets.off, 3);
            e.setBuffer(sr.bcount.buf, sr.bcount.off, 4);
            e.setBuffer(sr.xp_sums.buf, sr.xp_sums.off, 5);
            e.setValue(ma, 6);
            e.dispatchIndirect(sr.ind.buf, sr.ind.off + 0, mtl.Size.of(128, 1, 1));
        } else if (rows <= 32) {
            const pl = switch (bits) {
                125 => p.xp_fq2_k2p5_w1_act_m32.?,
                25 => p.xp_k2p5_w1_act_m32.?,
                3 => p.xp_k3_w1_act_m32.?,
                35 => p.xp_k3p5_w1_act_m32.?,
                else => p.xp_w1_act_m32.?,
            };
            e.setPipeline(pl);
            e.setBuffer(sr.xp_x_sorted.buf, sr.xp_x_sorted.off, 0);
            e.setBuffer(xm.table, 0, 1);
            e.setBuffer(tids.buf, tids.off, 2);
            e.setBuffer(sr.buckets.buf, sr.buckets.off, 3);
            e.setBuffer(sr.bcount.buf, sr.bcount.off, 4);
            e.setBuffer(sr.xp_act_rot.buf, sr.xp_act_rot.off, 5);
            e.setValue(ma, 6);
            e.dispatchIndirect(sr.ind.buf, sr.ind.off + 32, mtl.Size.of(256, 1, 1));
        } else {
            const pl = switch (bits) {
                125 => p.xp_fq2_k2p5_w1_p128_act.?,
                25 => p.xp_k2p5_w1_p128_act.?,
                3 => p.xp_k3_w1_p128_act.?,
                35 => p.xp_k3p5_w1_p128_act.?,
                else => p.xp_w1_p128_act.?,
            };
            e.setPipeline(pl);
            e.setBuffer(sr.xp_x_sorted.buf, sr.xp_x_sorted.off, 0);
            e.setBuffer(xm.table, 0, 1);
            e.setBuffer(sr.buckets.buf, sr.buckets.off, 2);
            e.setBuffer(sr.bcount.buf, sr.bcount.off, 3);
            e.setBuffer(sr.xp_act_rot.buf, sr.xp_act_rot.off, 4);
            e.setValue(ma, 5);
            e.dispatchIndirect(sr.ind.buf, sr.ind.off + 32, mtl.Size.of(256, 1, 1));
        }
    }

    /// Routed MoE Stage E: fused W1 rot_out + active_i mask + clamped_relu2 + W2 rot_in.
    pub fn routedAct(p: *const Pipelines, e: mtl.ComputeEncoder, xm: *const MoeWeight, tids: Ref, rows: u32, latent: u32, max_inter: u32, experts: u32, topk: u32, clamp_scale: f32, sr: ScratchRefs) void {
        const pairs = rows * topk;
        const ma = moeArgs(rows, latent, max_inter, experts, topk, clamp_scale);
        e.setPipeline(if (xm.bits >= 100) p.xp_fq2_act_rot_in else p.xp_act_rot_in);
        e.setBuffer(sr.xp_sums.buf, sr.xp_sums.off, 0);
        e.setBuffer(xm.table, 0, 1);
        e.setBuffer(tids.buf, tids.off, 2);
        e.setBuffer(sr.bpairs.buf, sr.bpairs.off, 3);
        e.setBuffer(sr.xp_act_rot.buf, sr.xp_act_rot.off, 4);
        e.setValue(ma, 5);
        e.dispatchGroups(mtl.Size.of((xm.max_padded_i / 128 + 3) / 4, pairs, 1), mtl.Size.of(128, 1, 1));
    }

    /// Routed MoE Stage F: W2 matmul (m1 / m8 / m16 / 8-SG p128).
    pub fn routedW2(p: *const Pipelines, e: mtl.ComputeEncoder, xm: *const MoeWeight, tids: Ref, rows: u32, latent: u32, max_inter: u32, experts: u32, topk: u32, sr: ScratchRefs) void {
        const ma = moeArgs(rows, latent, max_inter, experts, topk, 0.0);
        const bits = xm.bits;
        if (rows == 1) {
            const pl = switch (bits) {
                125 => p.xp_fq2_k2p5_w2_m1.?,
                25 => p.xp_k2p5_w2_m1.?,
                3 => p.xp_k3_w2_m1.?,
                35 => p.xp_k3p5_w2_m1.?,
                else => p.xp_w2_m1.?,
            };
            e.setPipeline(pl);
            e.setBuffer(sr.xp_act_rot.buf, sr.xp_act_rot.off, 0);
            e.setBuffer(xm.table, 0, 1);
            e.setBuffer(tids.buf, tids.off, 2);
            e.setBuffer(sr.buckets.buf, sr.buckets.off, 3);
            e.setBuffer(sr.bcount.buf, sr.bcount.off, 4);
            e.setBuffer(sr.xp_sums.buf, sr.xp_sums.off, 5);
            e.setValue(ma, 6);
            e.dispatchGroups(mtl.Size.of(latent / 32, topk, 1), mtl.Size.of(256, 1, 1));
        } else if (rows <= 32) {
            const pl = switch (bits) {
                125 => if (rows <= 8) p.xp_fq2_k2p5_w2_m8.? else if (rows <= 16) p.xp_fq2_k2p5_w2_m16.? else p.xp_fq2_k2p5_w2_m32.?,
                25 => if (rows <= 8) p.xp_k2p5_w2_m8.? else if (rows <= 16) p.xp_k2p5_w2_m16.? else p.xp_k2p5_w2_m32.?,
                3 => if (rows <= 8) p.xp_k3_w2_m8.? else if (rows <= 16) p.xp_k3_w2_m16.? else p.xp_k3_w2_m32.?,
                35 => if (rows <= 8) p.xp_k3p5_w2_m8.? else if (rows <= 16) p.xp_k3p5_w2_m16.? else p.xp_k3p5_w2_m32.?,
                else => if (rows <= 8) p.xp_w2_m8.? else if (rows <= 16) p.xp_w2_m16.? else p.xp_w2_m32.?,
            };
            e.setPipeline(pl);
            e.setBuffer(sr.xp_act_rot.buf, sr.xp_act_rot.off, 0);
            e.setBuffer(xm.table, 0, 1);
            e.setBuffer(tids.buf, tids.off, 2);
            e.setBuffer(sr.buckets.buf, sr.buckets.off, 3);
            e.setBuffer(sr.bcount.buf, sr.bcount.off, 4);
            e.setBuffer(sr.xp_sums.buf, sr.xp_sums.off, 5);
            e.setValue(ma, 6);
            e.dispatchIndirect(sr.ind.buf, sr.ind.off + 16, mtl.Size.of(256, 1, 1));
        } else {
            const pl = switch (bits) {
                125 => p.xp_fq2_k2p5_w2_p128_out.?,
                25 => p.xp_k2p5_w2_p128_out.?,
                3 => p.xp_k3_w2_p128_out.?,
                35 => p.xp_k3p5_w2_p128_out.?,
                else => p.xp_w2_p128_out.?,
            };
            e.setPipeline(pl);
            e.setBuffer(sr.xp_act_rot.buf, sr.xp_act_rot.off, 0);
            e.setBuffer(xm.table, 0, 1);
            e.setBuffer(sr.buckets.buf, sr.buckets.off, 2);
            e.setBuffer(sr.bcount.buf, sr.bcount.off, 3);
            e.setBuffer(sr.xp_sums.buf, sr.xp_sums.off, 4);
            e.setValue(ma, 5);
            e.dispatchIndirect(sr.ind.buf, sr.ind.off + 48, mtl.Size.of(256, 1, 1));
        }
    }

    /// Routed MoE Stage G1 (decode/verify): parallel multi-TG FWHT128 * w2_svh -> L2-hot BF16 xp_out (ZERO internal barrier!).
    pub fn routedW2Out(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        xm: *const MoeWeight,
        tids: Ref,
        rows: u32,
        latent: u32,
        max_inter: u32,
        experts: u32,
        topk: u32,
        sr: ScratchRefs,
    ) void {
        const ma = moeArgs(rows, latent, max_inter, experts, topk, 0.0);
        const pairs = rows * topk;
        e.setPipeline(if (xm.bits >= 100) p.xp_fq2_w2_out else p.xp_w2_out);
        e.setBuffer(sr.xp_sums.buf, sr.xp_sums.off, 0);
        e.setBuffer(xm.table, 0, 1);
        e.setBuffer(tids.buf, tids.off, 2);
        e.setBuffer(sr.bpairs.buf, sr.bpairs.off, 3);
        e.setBuffer(sr.xp_out.buf, sr.xp_out.off, 4);
        e.setValue(ma, 5);
        e.dispatchGroups(mtl.Size.of((latent / 128 + 3) / 4, pairs, 1), mtl.Size.of(128, 1, 1));
    }

    /// Routed MoE Stage G2: fast BF16 combine + RMSNorm -> lat_norm (reads xp_sums for prefill, xp_out for decode/verify).
    pub fn routedCombineBf16(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        tids: Ref,
        tw: Ref,
        norm_w: Ref,
        lat_norm: Ref,
        rows: u32,
        latent: u32,
        max_inter: u32,
        experts: u32,
        topk: u32,
        sr: ScratchRefs,
    ) void {
        const ma = moeArgs(rows, latent, max_inter, experts, topk, 0.0);
        const src = if (rows > 32) sr.xp_sums else sr.xp_out;
        e.setPipeline(p.xp_combine_norm_bf16);
        e.setBuffer(src.buf, src.off, 0);
        e.setBuffer(tids.buf, tids.off, 1);
        e.setBuffer(sr.where.buf, sr.where.off, 2);
        e.setBuffer(tw.buf, tw.off, 3);
        e.setBuffer(norm_w.buf, norm_w.off, 4);
        e.setBuffer(lat_norm.buf, lat_norm.off, 5);
        e.setValue(ma, 6);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(384, 1, 1));
    }

    /// Standalone routedOutCombine helper (for runMoeFrom & profiler).
    pub fn routedOutCombine(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        xm: *const MoeWeight,
        tids: Ref,
        tw: Ref,
        norm_w: Ref,
        lat_norm: Ref,
        rows: u32,
        latent: u32,
        max_inter: u32,
        experts: u32,
        topk: u32,
        sr: ScratchRefs,
    ) void {
        if (rows <= 32) {
            p.routedW2Out(e, xm, tids, rows, latent, max_inter, experts, topk, sr);
            sync(e);
        }
        p.routedCombineBf16(e, tids, tw, norm_w, lat_norm, rows, latent, max_inter, experts, topk, sr);
    }
};
