//! Metal pipeline handles and dispatch helpers for Mistral 5 (NemoChonk).
const std = @import("std");
const mtl = @import("metal");

pub const metal_source: []const u8 = @embedFile("mistral5.metal");

pub const Ref = struct {
    buf: mtl.Buffer,
    off: usize = 0,

    pub fn at(r: Ref, bytes: usize) Ref {
        return .{ .buf = r.buf, .off = r.off + bytes };
    }
};

pub const EmbedArgs = extern struct { rows: u32, D: u32 };
pub const WideReadArgs = extern struct { rows: u32, D: u32, r0: f32, r1: f32, r2: f32, eps: f32 };
pub const WideWriteArgs = extern struct { rows: u32, D: u32, has_extra: u32, w0: f32, w1: f32, w2: f32, t0: f32, t1: f32, t2: f32 };
pub const LnArgs = extern struct { rows: u32, D: u32, x_stride: u32, y_stride: u32, eps: f32 };
pub const LinearArgs = extern struct { M: u32, N: u32, K: u32, x_stride: u32, y_stride: u32, flags: u32, clamp_scale: f32 };
pub const ConvArgs = extern struct { rows: u32, C: u32, qkv_stride: u32 };
pub const GdpArgs = extern struct { rows: u32, n_heads: u32, num_hh: u32, q_dim: u32, k_dim: u32, qkv_c: u32, db_stride: u32 };
pub const GatedNormArgs = extern struct { rows: u32, n_heads: u32, qkv_stride: u32, gate_off: u32, eps: f32 };
pub const KvStoreArgs = extern struct { rows: u32, pos: u32, qkv_stride: u32, q_dim: u32 };
pub const DsaScoreArgs = extern struct { rows: u32, pos: u32, row_off: u32, stride: u32 };
pub const DsaTopkArgs = extern struct { rows: u32, pos: u32, row_off: u32, stride: u32, topk: u32 };
pub const MqaArgs = extern struct { rows: u32, pos: u32, n_heads: u32, qkv_stride: u32, topk: u32, splits: u32, scale: f32 };
pub const RouteArgs = extern struct { rows: u32, E: u32, topk: u32, routed_scale: f32 };
pub const PlanArgs = extern struct { pairs: u32, E: u32 };
pub const Mxfp4Args = extern struct { K: u32, N: u32, topk: u32, clamp_scale: f32 };
pub const CombineArgs = extern struct { rows: u32, D: u32, topk: u32, use_where: u32, eps: f32 };

pub const lin_act: u32 = 1;
pub const lin_add: u32 = 2;

pub const Kernels = struct {
    embed_wide: mtl.Pipeline,
    wide_read_norm: mtl.Pipeline,
    wide_write: mtl.Pipeline,
    layernorm: mtl.Pipeline,
    bf16_mv_bf16_r1: mtl.Pipeline,
    bf16_mv_bf16_r4: mtl.Pipeline,
    bf16_mv_f32_r1: mtl.Pipeline,
    bf16_mv_f32_r4: mtl.Pipeline,
    bf16_mm_bf16: mtl.Pipeline,
    bf16_mm_f32: mtl.Pipeline,
    conv1d_silu: mtl.Pipeline,
    gdp_recur: mtl.Pipeline,
    rmsnorm_gated: mtl.Pipeline,
    kv_store: mtl.Pipeline,
    dsa_scores: mtl.Pipeline,
    dsa_topk: mtl.Pipeline,
    mqa_attn: mtl.Pipeline,
    mqa_split: mtl.Pipeline,
    mqa_merge: mtl.Pipeline,
    route_topk: mtl.Pipeline,
    route_plan: mtl.Pipeline,
    mxfp4_mv1_w1: mtl.Pipeline,
    mxfp4_mv1_w2: mtl.Pipeline,
    mxfp4_grp_w1: mtl.Pipeline,
    mxfp4_grp_w2: mtl.Pipeline,
    moe_combine_norm: mtl.Pipeline,

    pub fn init(device: mtl.Device, lib: mtl.Library) !Kernels {
        var k: Kernels = undefined;
        inline for (@typeInfo(Kernels).@"struct".field_names) |name| {
            @field(k, name) = try mtl.Pipeline.init(device, lib, "m5_" ++ name, false);
        }
        return k;
    }

    pub fn deinit(k: *Kernels) void {
        inline for (@typeInfo(Kernels).@"struct".field_names) |name| {
            @field(k, name).deinit();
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
        const args: LinearArgs = .{
            .M = M,
            .N = N,
            .K = K,
            .x_stride = if (x_stride == 0) K else x_stride,
            .y_stride = if (y_stride == 0) N else y_stride,
            .flags = flags,
            .clamp_scale = clamp_scale,
        };
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(y.buf, y.off, 2);
        e.setValue(args, 3);
        if (M >= 16 and N >= 64 and N % 64 == 0 and K % 32 == 0) {
            e.setPipeline(if (f32_out) k.bf16_mm_f32 else k.bf16_mm_bf16);
            e.dispatchGroups(mtl.Size.of((N + 63) / 64, (M + 31) / 32, 1), mtl.Size.of(128, 1, 1));
        } else if (M == 1) {
            e.setPipeline(if (f32_out) k.bf16_mv_f32_r1 else k.bf16_mv_bf16_r1);
            e.dispatchGroups(mtl.Size.of((N + 15) / 16, 1, 1), mtl.Size.of(128, 1, 1));
        } else {
            e.setPipeline(if (f32_out) k.bf16_mv_f32_r4 else k.bf16_mv_bf16_r4);
            e.dispatchGroups(mtl.Size.of((N + 15) / 16, (M + 3) / 4, 1), mtl.Size.of(128, 1, 1));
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
