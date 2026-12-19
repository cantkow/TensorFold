//! Metal pipeline table and typed dispatch wrappers for Muse Glimmer 1.5.
const std = @import("std");
const mtl = @import("metal");
const store = @import("store.zig");
const weights = @import("weights.zig");

pub const Ref = store.Ref;
pub const Exl3Mat = weights.Exl3Mat;

pub const Exl3RotInArgs = extern struct {
    rows: u32,
    k: u32,
};

pub const Exl3Args = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    pad: u32 = 0,
    ks: u64,
    ns: u64,
};

pub const Exl3QkvgArgs = extern struct {
    rows: u32,
    k: u32,
    nq: u32,
    nk: u32,
    nv: u32,
    ng: u32,
    ksq: u64,
    ksk: u64,
    ksv: u64,
    ksg: u64,
    ns: u64,
};

pub const Exl3GuArgs = extern struct {
    rows: u32,
    k: u32,
    ng: u32,
    nu: u32,
    ksg: u64,
    ksu: u64,
    ns: u64,
};

pub const Exl3RotOutArgs = extern struct {
    rows: u32,
    n0: u32,
    n1: u32 = 0,
    n2: u32 = 0,
    n3: u32 = 0,
};

pub const Exl3Fp16GemmArgs = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    swz: u32,
    tn: u32,
    tm: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

pub const Exl3NormRotInArgs = extern struct {
    D: u32,
    rows: u32,
    eps: f32,
};

pub const Exl3RotOutPostNormArgs = extern struct {
    D: u32,
    rows: u32,
    splits: u32,
    eps: f32,
};

pub const Exl3RotOutPostNormPreNormArgs = extern struct {
    D: u32,
    rows: u32,
    splits: u32,
    post_eps: f32,
    pre_eps: f32,
};

pub const Exl3Family = struct {
    single: [6]mtl.Pipeline, // m1, m2, m4, m8, m16, pf
    sk4: [5]mtl.Pipeline, // sk4_m1..sk4_m16
    gu: [6]mtl.Pipeline, // gu_m1..gu_pf
    qkvg: [6]mtl.Pipeline, // qkvg_m1..qkvg_pf
    deq_f16: mtl.Pipeline,

    fn init(dev: mtl.Device, lib: mtl.Library, comptime tag: []const u8) !Exl3Family {
        const s_names = [_][]const u8{
            "mg_exl3_" ++ tag ++ "_m1",  "mg_exl3_" ++ tag ++ "_m2",  "mg_exl3_" ++ tag ++ "_m4",
            "mg_exl3_" ++ tag ++ "_m8",  "mg_exl3_" ++ tag ++ "_m16", "mg_exl3_" ++ tag ++ "_pf",
        };
        const sk_names = [_][]const u8{
            "mg_exl3_" ++ tag ++ "_sk4_m1", "mg_exl3_" ++ tag ++ "_sk4_m2", "mg_exl3_" ++ tag ++ "_sk4_m4",
            "mg_exl3_" ++ tag ++ "_sk4_m8", "mg_exl3_" ++ tag ++ "_sk4_m16",
        };
        const gu_names = [_][]const u8{
            "mg_exl3_" ++ tag ++ "_gu_m1",  "mg_exl3_" ++ tag ++ "_gu_m2",  "mg_exl3_" ++ tag ++ "_gu_m4",
            "mg_exl3_" ++ tag ++ "_gu_m8",  "mg_exl3_" ++ tag ++ "_gu_m16", "mg_exl3_" ++ tag ++ "_gu_pf",
        };
        const qk_names = [_][]const u8{
            "mg_exl3_" ++ tag ++ "_qkvg_m1",  "mg_exl3_" ++ tag ++ "_qkvg_m2",  "mg_exl3_" ++ tag ++ "_qkvg_m4",
            "mg_exl3_" ++ tag ++ "_qkvg_m8",  "mg_exl3_" ++ tag ++ "_qkvg_m16", "mg_exl3_" ++ tag ++ "_qkvg_pf",
        };
        var f: Exl3Family = undefined;
        var s_n: usize = 0;
        var sk_n: usize = 0;
        var gu_n: usize = 0;
        var qk_n: usize = 0;
        errdefer {
            for (f.qkvg[0..qk_n]) |p| p.deinit();
            for (f.gu[0..gu_n]) |p| p.deinit();
            for (f.sk4[0..sk_n]) |p| p.deinit();
            for (f.single[0..s_n]) |p| p.deinit();
        }
        for (s_names, 0..) |nm, i| {
            f.single[i] = try mtl.Pipeline.init(dev, lib, nm, false);
            s_n = i + 1;
        }
        for (sk_names, 0..) |nm, i| {
            f.sk4[i] = try mtl.Pipeline.init(dev, lib, nm, false);
            sk_n = i + 1;
        }
        for (gu_names, 0..) |nm, i| {
            f.gu[i] = try mtl.Pipeline.init(dev, lib, nm, false);
            gu_n = i + 1;
        }
        for (qk_names, 0..) |nm, i| {
            f.qkvg[i] = try mtl.Pipeline.init(dev, lib, nm, false);
            qk_n = i + 1;
        }
        f.deq_f16 = try mtl.Pipeline.init(dev, lib, "mg_exl3_" ++ tag ++ "_deq_f16", false);
        return f;
    }

    fn deinit(f: *Exl3Family) void {
        f.deq_f16.deinit();
        for (&f.qkvg) |p| p.deinit();
        for (&f.gu) |p| p.deinit();
        for (&f.sk4) |p| p.deinit();
        for (&f.single) |p| p.deinit();
    }
};

pub const Exl3Pipes = struct {
    rot_in: mtl.Pipeline,
    rot_out: mtl.Pipeline,
    rot_out_sk4: mtl.Pipeline,
    rot_out_gu: mtl.Pipeline,
    rot_out_qkvg: mtl.Pipeline,
    norm_rot_in: mtl.Pipeline,
    sigmoid_rot_in: mtl.Pipeline,
    gu_swiglu_rot_in: mtl.Pipeline,
    rot_out_post_norm: mtl.Pipeline,
    rot_out_post_pre_norm: mtl.Pipeline,
    fp16_gemm_f32: mtl.Pipeline,
    fp16_gemm_nax128_f32: ?mtl.Pipeline = null,
    fp16_gemm_nax64_f32: ?mtl.Pipeline = null,
    fam: [3]Exl3Family, // index 0=k3, 1=k4, 2=k5

    pub fn init(dev: mtl.Device, lib: mtl.Library) !Exl3Pipes {
        const rot_in = try mtl.Pipeline.init(dev, lib, "mg_exl3_rot_in", false);
        errdefer rot_in.deinit();
        const rot_out = try mtl.Pipeline.init(dev, lib, "mg_exl3_rot_out", false);
        errdefer rot_out.deinit();
        const rot_out_sk4 = try mtl.Pipeline.init(dev, lib, "mg_exl3_rot_out_sk4", false);
        errdefer rot_out_sk4.deinit();
        const rot_out_gu = try mtl.Pipeline.init(dev, lib, "mg_exl3_rot_out_gu", false);
        errdefer rot_out_gu.deinit();
        const rot_out_qkvg = try mtl.Pipeline.init(dev, lib, "mg_exl3_rot_out_qkvg", false);
        errdefer rot_out_qkvg.deinit();
        const norm_rot_in = try mtl.Pipeline.init(dev, lib, "mg_rms_norm_gemma_exl3_rot_in", false);
        errdefer norm_rot_in.deinit();
        const sigmoid_rot_in = try mtl.Pipeline.init(dev, lib, "mg_sigmoid_mul_exl3_rot_in", false);
        errdefer sigmoid_rot_in.deinit();
        const gu_swiglu_rot_in = try mtl.Pipeline.init(dev, lib, "mg_exl3_rot_out_gu_swiglu_rot_in", false);
        errdefer gu_swiglu_rot_in.deinit();
        const rot_out_post_norm = try mtl.Pipeline.init(dev, lib, "mg_exl3_rot_out_post_norm_add", false);
        errdefer rot_out_post_norm.deinit();
        const rot_out_post_pre_norm = try mtl.Pipeline.init(dev, lib, "mg_exl3_rot_out_post_norm_add_pre_norm_rot_in", false);
        errdefer rot_out_post_pre_norm.deinit();
        const fp16_gemm_f32 = try mtl.Pipeline.init(dev, lib, "mg_exl3_fp16_gemm_f32", false);
        errdefer fp16_gemm_f32.deinit();
        const fp16_gemm_nax128_f32 = mtl.Pipeline.init(dev, lib, "mg_exl3_fp16_gemm_nax128_f32", false) catch null;
        errdefer if (fp16_gemm_nax128_f32) |p| p.deinit();
        const fp16_gemm_nax64_f32 = mtl.Pipeline.init(dev, lib, "mg_exl3_fp16_gemm_nax64_f32", false) catch null;
        errdefer if (fp16_gemm_nax64_f32) |p| p.deinit();
        var k3 = try Exl3Family.init(dev, lib, "k3");
        errdefer k3.deinit();
        var k4 = try Exl3Family.init(dev, lib, "k4");
        errdefer k4.deinit();
        const k5 = try Exl3Family.init(dev, lib, "k5");
        return .{
            .rot_in = rot_in,
            .rot_out = rot_out,
            .rot_out_sk4 = rot_out_sk4,
            .rot_out_gu = rot_out_gu,
            .rot_out_qkvg = rot_out_qkvg,
            .norm_rot_in = norm_rot_in,
            .sigmoid_rot_in = sigmoid_rot_in,
            .gu_swiglu_rot_in = gu_swiglu_rot_in,
            .rot_out_post_norm = rot_out_post_norm,
            .rot_out_post_pre_norm = rot_out_post_pre_norm,
            .fp16_gemm_f32 = fp16_gemm_f32,
            .fp16_gemm_nax128_f32 = fp16_gemm_nax128_f32,
            .fp16_gemm_nax64_f32 = fp16_gemm_nax64_f32,
            .fam = .{ k3, k4, k5 },
        };
    }

    pub fn deinit(p: *Exl3Pipes) void {
        for (&p.fam) |*f| f.deinit();
        if (p.fp16_gemm_nax64_f32) |x| x.deinit();
        if (p.fp16_gemm_nax128_f32) |x| x.deinit();
        p.fp16_gemm_f32.deinit();
        p.rot_out_post_pre_norm.deinit();
        p.rot_out_post_norm.deinit();
        p.gu_swiglu_rot_in.deinit();
        p.sigmoid_rot_in.deinit();
        p.norm_rot_in.deinit();
        p.rot_out_qkvg.deinit();
        p.rot_out_gu.deinit();
        p.rot_out_sk4.deinit();
        p.rot_out.deinit();
        p.rot_in.deinit();
    }

    pub fn band(rows: u32) usize {
        if (rows <= 1) return 0;
        if (rows <= 2) return 1;
        if (rows <= 4) return 2;
        if (rows <= 8) return 3;
        if (rows <= 16) return 4;
        return 5;
    }

    pub fn bitsIndex(bits: u8) usize {
        return @intCast(bits - 3);
    }
};

pub const DenseArgs = extern struct {
    K: u32,
    N: u32,
    rows: u32,
    x_stride: u32,
    y_stride: u32,
};

pub const NormArgs = extern struct {
    D: u32,
    rows: u32,
    x_stride: u32,
    y_stride: u32,
    eps: f32,
};

pub const RowMeta = extern struct {
    slot: u32,
    pos: u32,
};

pub const QkRopeArgs = extern struct {
    rows: u32,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    kv_stride_slot: u32,
    ring_mask: u32,
    eps: f32,
    qk_scale: f32,
    theta: f32,
};

pub const AttnArgs = extern struct {
    rows: u32,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    kv_stride_slot: u32,
    ring_mask: u32,
    window: u32,
    splits: u32,
    sm_scale: f32,
};

pub const SoftcapArgs = extern struct {
    vocab: u32,
    rows: u32,
    out_mult: f32,
    softcap: f32,
};

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

pub const Kernels = struct {
    gemv_bf16: [5]mtl.Pipeline,
    gemv_f32: [5]mtl.Pipeline,
    tree_gemv_bf16_r8: mtl.Pipeline,
    tree_gemv_bf16_r16: mtl.Pipeline,
    tree_gemv_f32_r8: mtl.Pipeline,
    tree_gemv_f32_r16: mtl.Pipeline,
    nax_16_bf16: ?mtl.Pipeline = null,
    nax_16_f32: ?mtl.Pipeline = null,
    nax_64_bf16: ?mtl.Pipeline = null,
    nax_64_f32: ?mtl.Pipeline = null,
    nax_128_bf16: ?mtl.Pipeline = null,
    nax_128_f32: ?mtl.Pipeline = null,
    embed_rms_norm: mtl.Pipeline,
    rms_norm_gemma: mtl.Pipeline,
    post_norm_add: mtl.Pipeline,
    rms_norm_plain: mtl.Pipeline,
    qk_norm_rope_kv: mtl.Pipeline,
    sigmoid_mul: mtl.Pipeline,
    swiglu_pipe: mtl.Pipeline,
    softcap_argmax: mtl.Pipeline,
    attn_decode_split: mtl.Pipeline,
    attn_reduce: mtl.Pipeline,
    attn_prefill: mtl.Pipeline,
    attn_prefill_nax_full: ?mtl.Pipeline = null,
    attn_prefill_nax_slide: ?mtl.Pipeline = null,
    rms_norm_plain_f16: ?mtl.Pipeline = null,
    quant_q6_nax: ?mtl.Pipeline = null,
    q6_lm_head_f32: ?mtl.Pipeline = null,
    exl3: ?Exl3Pipes = null,

    fn pipe(dev: mtl.Device, lib: mtl.Library, name: []const u8) !mtl.Pipeline {
        return mtl.Pipeline.init(dev, lib, name, false);
    }

    fn optPipe(dev: mtl.Device, lib: mtl.Library, name: []const u8) ?mtl.Pipeline {
        return mtl.Pipeline.init(dev, lib, name, false) catch null;
    }

    pub fn init(dev: mtl.Device, lib: mtl.Library) !Kernels {
        var k: Kernels = undefined;
        const bnames = [_][:0]const u8{
            "mg_bf16_gemv_bf16_r1", "mg_bf16_gemv_bf16_r2", "mg_bf16_gemv_bf16_r3",
            "mg_bf16_gemv_bf16_r4", "mg_bf16_gemv_bf16_r5",
        };
        const fnames = [_][:0]const u8{
            "mg_bf16_gemv_f32_r1", "mg_bf16_gemv_f32_r2", "mg_bf16_gemv_f32_r3",
            "mg_bf16_gemv_f32_r4", "mg_bf16_gemv_f32_r5",
        };
        for (0..5) |i| {
            k.gemv_bf16[i] = try pipe(dev, lib, bnames[i]);
            k.gemv_f32[i] = try pipe(dev, lib, fnames[i]);
        }
        k.tree_gemv_bf16_r8 = try pipe(dev, lib, "mg_bf16_tree_gemv_bf16_r8");
        k.tree_gemv_bf16_r16 = try pipe(dev, lib, "mg_bf16_tree_gemv_bf16_r16");
        k.tree_gemv_f32_r8 = try pipe(dev, lib, "mg_bf16_tree_gemv_f32_r8");
        k.tree_gemv_f32_r16 = try pipe(dev, lib, "mg_bf16_tree_gemv_f32_r16");

        k.nax_16_bf16 = optPipe(dev, lib, "mg_bf16_nax_16_bf16");
        k.nax_16_f32 = optPipe(dev, lib, "mg_bf16_nax_16_f32");
        k.nax_64_bf16 = optPipe(dev, lib, "mg_bf16_nax_64_bf16");
        k.nax_64_f32 = optPipe(dev, lib, "mg_bf16_nax_64_f32");
        k.nax_128_bf16 = optPipe(dev, lib, "mg_bf16_nax_128_bf16");
        k.nax_128_f32 = optPipe(dev, lib, "mg_bf16_nax_128_f32");

        k.embed_rms_norm = try pipe(dev, lib, "mg_embed_rms_norm");
        k.rms_norm_gemma = try pipe(dev, lib, "mg_rms_norm_gemma");
        k.post_norm_add = try pipe(dev, lib, "mg_post_norm_add");
        k.rms_norm_plain = try pipe(dev, lib, "mg_rms_norm_plain");
        k.qk_norm_rope_kv = try pipe(dev, lib, "mg_qk_norm_rope_kv");
        k.sigmoid_mul = try pipe(dev, lib, "mg_sigmoid_mul");
        k.swiglu_pipe = try pipe(dev, lib, "mg_swiglu");
        k.softcap_argmax = try pipe(dev, lib, "mg_softcap_argmax");
        k.attn_decode_split = try pipe(dev, lib, "mg_attn_decode_split");
        k.attn_reduce = try pipe(dev, lib, "mg_attn_reduce");
        k.attn_prefill = try pipe(dev, lib, "mg_attn_prefill");
        k.attn_prefill_nax_full = optPipe(dev, lib, "mg_attn_prefill_nax_full");
        k.attn_prefill_nax_slide = optPipe(dev, lib, "mg_attn_prefill_nax_slide");
        k.rms_norm_plain_f16 = optPipe(dev, lib, "mg_rms_norm_plain_f16");
        k.quant_q6_nax = optPipe(dev, lib, "mg_df_quant_q6_nax");
        k.q6_lm_head_f32 = optPipe(dev, lib, "mg_q6_nax_lm_head_f32");
        k.exl3 = Exl3Pipes.init(dev, lib) catch null;
        return k;
    }

    pub fn deinit(k: *Kernels) void {
        if (k.exl3) |*xp| xp.deinit();
        for (&k.gemv_bf16) |p| p.deinit();
        for (&k.gemv_f32) |p| p.deinit();
        k.tree_gemv_bf16_r8.deinit();
        k.tree_gemv_bf16_r16.deinit();
        k.tree_gemv_f32_r8.deinit();
        k.tree_gemv_f32_r16.deinit();
        if (k.nax_16_bf16) |p| p.deinit();
        if (k.nax_16_f32) |p| p.deinit();
        if (k.nax_64_bf16) |p| p.deinit();
        if (k.nax_64_f32) |p| p.deinit();
        if (k.nax_128_bf16) |p| p.deinit();
        if (k.nax_128_f32) |p| p.deinit();
        k.embed_rms_norm.deinit();
        k.rms_norm_gemma.deinit();
        k.post_norm_add.deinit();
        k.rms_norm_plain.deinit();
        k.qk_norm_rope_kv.deinit();
        k.sigmoid_mul.deinit();
        k.swiglu_pipe.deinit();
        k.softcap_argmax.deinit();
        k.attn_decode_split.deinit();
        k.attn_reduce.deinit();
        k.attn_prefill.deinit();
        if (k.attn_prefill_nax_full) |p| p.deinit();
        if (k.attn_prefill_nax_slide) |p| p.deinit();
        if (k.rms_norm_plain_f16) |p| p.deinit();
        if (k.quant_q6_nax) |p| p.deinit();
        if (k.q6_lm_head_f32) |p| p.deinit();
    }

    pub fn dense(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, f32_out: bool, a: DenseArgs) void {
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(y.buf, y.off, 2);
        e.setValue(a, 3);
        if (a.rows >= 64) {
            if (if (f32_out) k.nax_128_f32 else k.nax_128_bf16) |p| {
                e.setPipeline(p);
                e.dispatchGroups(mtl.Size.of(ceilDiv(a.N, 128), ceilDiv(a.rows, 128), 1), mtl.Size.of(256, 1, 1));
                return;
            }
        }
        if (a.rows >= 17) {
            if (if (f32_out) k.nax_64_f32 else k.nax_64_bf16) |p| {
                e.setPipeline(p);
                e.dispatchGroups(mtl.Size.of(ceilDiv(a.N, 64), ceilDiv(a.rows, 64), 1), mtl.Size.of(128, 1, 1));
                return;
            }
        }
        if (a.rows <= 5) {
            const p = if (f32_out) k.gemv_f32[a.rows - 1] else k.gemv_bf16[a.rows - 1];
            const cols_per_tg: u32 = if (a.rows == 1) 16 else 8;
            e.setPipeline(p);
            e.dispatchGroups(mtl.Size.of(ceilDiv(a.N, cols_per_tg), 1, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        if (a.rows <= 8) {
            e.setPipeline(if (f32_out) k.tree_gemv_f32_r8 else k.tree_gemv_bf16_r8);
            e.dispatchGroups(mtl.Size.of(ceilDiv(a.N, 4), 1, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        if (a.rows <= 16) {
            e.setPipeline(if (f32_out) k.tree_gemv_f32_r16 else k.tree_gemv_bf16_r16);
            e.dispatchGroups(mtl.Size.of(ceilDiv(a.N, 4), 1, 1), mtl.Size.of(128, 1, 1));
            return;
        }
        // Fallback when NAX is unavailable: loop gemv r5 in 5-row strides handled inside mg_bf16_gemv.
        e.setPipeline(if (f32_out) k.gemv_f32[4] else k.gemv_bf16[4]);
        e.dispatchGroups(mtl.Size.of(ceilDiv(a.N, 8), 1, 1), mtl.Size.of(128, 1, 1));
    }

    /// BF16 matmul with Metal 4 NAX for rows >= 9 (for drafter projections where rows=1..16 parity is unneeded).
    pub fn denseFast(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, f32_out: bool, a: DenseArgs) void {
        if (a.rows >= 9 and a.rows <= 16) {
            if (if (f32_out) k.nax_16_f32 else k.nax_16_bf16) |p| {
                e.setBuffer(x.buf, x.off, 0);
                e.setBuffer(w.buf, w.off, 1);
                e.setBuffer(y.buf, y.off, 2);
                e.setValue(a, 3);
                e.setPipeline(p);
                e.dispatchGroups(mtl.Size.of(ceilDiv(a.N, 64), ceilDiv(a.rows, 16), 1), mtl.Size.of(128, 1, 1));
                return;
            }
        }
        k.dense(e, x, w, y, f32_out, a);
    }

    /// Target LM head: uses Metal 4 NAX 16x64 for ALL rows 1..16 so 1-row plain decode and 16-row verify are 0-ULP identical AND fast.
    pub fn denseLmHead(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, a: DenseArgs) void {
        if (a.rows <= 16) {
            if (k.nax_16_f32) |p| {
                e.setBuffer(x.buf, x.off, 0);
                e.setBuffer(w.buf, w.off, 1);
                e.setBuffer(y.buf, y.off, 2);
                e.setValue(a, 3);
                e.setPipeline(p);
                e.dispatchGroups(mtl.Size.of(ceilDiv(a.N, 64), ceilDiv(a.rows, 16), 1), mtl.Size.of(128, 1, 1));
                return;
            }
        }
        k.dense(e, x, w, y, true, a);
    }

    pub fn rmsNormPlainF16(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y_f16: mtl.Buffer, d: u32, rows: u32, eps: f32) void {
        e.setPipeline(k.rms_norm_plain_f16.?);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(y_f16, 0, 2);
        e.setValue([2]u32{ d, rows }, 3);
        e.setValue(eps, 4);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn q6LmHeadF32(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        xh: mtl.Buffer,
        wlo: mtl.Buffer,
        whi: mtl.Buffer,
        sc: mtl.Buffer,
        y: Ref,
        rows: u32,
        vocab: u32,
        hidden: u32,
    ) void {
        const Args = extern struct { rows: u32, n: u32, k: u32, y_stride: u32 };
        e.setPipeline(k.q6_lm_head_f32.?);
        e.setBuffer(xh, 0, 0);
        e.setBuffer(wlo, 0, 1);
        e.setBuffer(whi, 0, 2);
        e.setBuffer(sc, 0, 3);
        e.setBuffer(y.buf, y.off, 4);
        e.setValue(Args{ .rows = rows, .n = vocab, .k = hidden, .y_stride = vocab }, 5);
        e.dispatchGroups(mtl.Size.of(ceilDiv(vocab, 32), ceilDiv(rows, 16), 1), mtl.Size.of(256, 1, 1));
    }

    pub fn embedRmsNorm(k: *const Kernels, e: mtl.ComputeEncoder, ids: Ref, embed: Ref, out: Ref, a: NormArgs) void {
        e.setPipeline(k.embed_rms_norm);
        e.setBuffer(ids.buf, ids.off, 0);
        e.setBuffer(embed.buf, embed.off, 1);
        e.setBuffer(out.buf, out.off, 2);
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn rmsNormGemma(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, a: NormArgs) void {
        e.setPipeline(k.rms_norm_gemma);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(y.buf, y.off, 2);
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn postNormAdd(k: *const Kernels, e: mtl.ComputeEncoder, res: Ref, upd: Ref, w: Ref, a: NormArgs) void {
        e.setPipeline(k.post_norm_add);
        e.setBuffer(res.buf, res.off, 0);
        e.setBuffer(upd.buf, upd.off, 1);
        e.setBuffer(w.buf, w.off, 2);
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn rmsNormPlain(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, a: NormArgs) void {
        e.setPipeline(k.rms_norm_plain);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(y.buf, y.off, 2);
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn qkNormRopeKv(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, k_in: Ref, v_in: Ref, k_cache: Ref, v_cache: Ref, mrows: Ref, a: QkRopeArgs) void {
        e.setPipeline(k.qk_norm_rope_kv);
        e.setBuffer(q.buf, q.off, 0);
        e.setBuffer(k_in.buf, k_in.off, 1);
        e.setBuffer(v_in.buf, v_in.off, 2);
        e.setBuffer(k_cache.buf, k_cache.off, 3);
        e.setBuffer(v_cache.buf, v_cache.off, 4);
        e.setBuffer(mrows.buf, mrows.off, 5);
        e.setValue(a, 6);
        e.dispatchGroups(mtl.Size.of(a.n_heads + a.n_kv, a.rows, 1), mtl.Size.of(64, 1, 1));
    }

    pub fn attnPrefill(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, k_cache: Ref, v_cache: Ref, mrows: Ref, out: Ref, a: AttnArgs) void {
        e.setPipeline(k.attn_prefill);
        e.setBuffer(q.buf, q.off, 0);
        e.setBuffer(k_cache.buf, k_cache.off, 1);
        e.setBuffer(v_cache.buf, v_cache.off, 2);
        e.setBuffer(mrows.buf, mrows.off, 3);
        e.setBuffer(out.buf, out.off, 4);
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of(a.n_heads, ceilDiv(a.rows, 4), 1), mtl.Size.of(128, 1, 1));
    }

    pub fn attnPrefillNaxFull(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, k_cache: Ref, v_cache: Ref, out: Ref, rows: u32, p0: u32) bool {
        const p = k.attn_prefill_nax_full orelse return false;
        const params = [2]i32{ @intCast(rows), @intCast(p0) };
        e.setPipeline(p);
        e.setBuffer(q.buf, q.off, 0);
        e.setBuffer(k_cache.buf, k_cache.off, 1);
        e.setBuffer(v_cache.buf, v_cache.off, 2);
        e.setBuffer(out.buf, out.off, 3);
        e.setValue(params, 4);
        e.dispatchGroups(mtl.Size.of(ceilDiv(rows, 32), 32, 1), mtl.Size.of(64, 1, 1));
        return true;
    }

    pub fn attnPrefillNaxSlide(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, k_cache: Ref, v_cache: Ref, out: Ref, rows: u32, p0: u32, window: u32, ring: u32) bool {
        const p = k.attn_prefill_nax_slide orelse return false;
        const params = [4]i32{ @intCast(rows), @intCast(p0), @intCast(window), @intCast(ring) };
        e.setPipeline(p);
        e.setBuffer(q.buf, q.off, 0);
        e.setBuffer(k_cache.buf, k_cache.off, 1);
        e.setBuffer(v_cache.buf, v_cache.off, 2);
        e.setBuffer(out.buf, out.off, 3);
        e.setValue(params, 4);
        e.dispatchGroups(mtl.Size.of(ceilDiv(rows, 32), 32, 1), mtl.Size.of(64, 1, 1));
        return true;
    }

    pub fn attnDecode(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, k_cache: Ref, v_cache: Ref, mrows: Ref, out: Ref, part_o: Ref, part_m: Ref, part_l: Ref, a: AttnArgs) void {
        e.setPipeline(k.attn_decode_split);
        e.setBuffer(q.buf, q.off, 0);
        e.setBuffer(k_cache.buf, k_cache.off, 1);
        e.setBuffer(v_cache.buf, v_cache.off, 2);
        e.setBuffer(mrows.buf, mrows.off, 3);
        e.setBuffer(out.buf, out.off, 4);
        e.setBuffer(part_o.buf, part_o.off, 5);
        e.setBuffer(part_m.buf, part_m.off, 6);
        e.setBuffer(part_l.buf, part_l.off, 7);
        e.setValue(a, 8);
        e.dispatchGroups(mtl.Size.of(ceilDiv(a.n_heads, 4), a.rows, a.splits), mtl.Size.of(128, 1, 1));
        if (a.splits > 1) {
            if (e.dispatchType() == .concurrent) e.barrier();
            e.setPipeline(k.attn_reduce);
            e.setBuffer(part_o.buf, part_o.off, 0);
            e.setBuffer(part_m.buf, part_m.off, 1);
            e.setBuffer(part_l.buf, part_l.off, 2);
            e.setBuffer(out.buf, out.off, 3);
            e.setValue(a, 4);
            e.dispatchGroups(mtl.Size.of(ceilDiv(a.n_heads, 4), a.rows, 1), mtl.Size.of(128, 1, 1));
        }
    }

    pub fn sigmoidMul(k: *const Kernels, e: mtl.ComputeEncoder, gate: Ref, attn: Ref, total_elems: u32) void {
        const count4 = total_elems >> 2;
        e.setPipeline(k.sigmoid_mul);
        e.setBuffer(gate.buf, gate.off, 0);
        e.setBuffer(attn.buf, attn.off, 1);
        e.setValue(count4, 2);
        e.dispatchGroups(mtl.Size.of(ceilDiv(count4, 256), 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn swiglu(k: *const Kernels, e: mtl.ComputeEncoder, gate: Ref, up: Ref, act: Ref, total_elems: u32) void {
        const count4 = total_elems >> 2;
        e.setPipeline(k.swiglu_pipe);
        e.setBuffer(gate.buf, gate.off, 0);
        e.setBuffer(up.buf, up.off, 1);
        e.setBuffer(act.buf, act.off, 2);
        e.setValue(count4, 3);
        e.dispatchGroups(mtl.Size.of(ceilDiv(count4, 256), 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn softcapArgmax(k: *const Kernels, e: mtl.ComputeEncoder, logits: Ref, tokens: Ref, a: SoftcapArgs) void {
        e.setPipeline(k.softcap_argmax);
        e.setBuffer(logits.buf, logits.off, 0);
        e.setBuffer(tokens.buf, tokens.off, 1);
        e.setValue(a, 2);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    inline fn barrier(e: mtl.ComputeEncoder) void {
        if (e.dispatchType() == .concurrent) e.barrier();
    }

    pub fn exl3RotIn(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, suh: Ref, rot: mtl.Buffer, k_dim: u32, rows: u32) void {
        const xp = &k.exl3.?;
        e.setPipeline(xp.rot_in);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(suh.buf, suh.off, 1);
        e.setBuffer(rot, 0, 2);
        e.setValue(Exl3RotInArgs{ .rows = rows, .k = k_dim }, 3);
        e.dispatchGroups(mtl.Size.of(k_dim / 128, rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn exl3DeqGemm(k: *const Kernels, e: mtl.ComputeEncoder, rot: mtl.Buffer, mat: Exl3Mat, deq: mtl.Buffer, sums: Ref, rows: u32) void {
        const xp = &k.exl3.?;
        const fam = &xp.fam[Exl3Pipes.bitsIndex(mat.bits)];
        e.setPipeline(fam.deq_f16);
        e.setBuffer(mat.trellis.buf, mat.trellis.off, 0);
        e.setBuffer(deq, 0, 1);
        e.setValue(Exl3Args{ .rows = rows, .n = mat.n, .k = mat.k, .ks = mat.ks, .ns = mat.ns }, 2);
        e.dispatchGroups(mtl.Size.of(mat.n / 32, mat.k / 64, 1), mtl.Size.of(128, 1, 1));
        barrier(e);

        if (rows >= 128) {
            if (xp.fp16_gemm_nax128_f32) |p| {
                e.setPipeline(p);
                e.setBuffer(rot, 0, 0);
                e.setBuffer(deq, 0, 1);
                e.setBuffer(sums.buf, sums.off, 2);
                e.setValue(Exl3Fp16GemmArgs{ .rows = rows, .n = mat.n, .k = mat.k, .swz = 0, .tn = ceilDiv(mat.n, 128), .tm = ceilDiv(rows, 128) }, 3);
                e.dispatchGroups(mtl.Size.of(ceilDiv(mat.n, 128), ceilDiv(rows, 128), 1), mtl.Size.of(256, 1, 1));
                return;
            }
        }
        if (xp.fp16_gemm_nax64_f32) |p| {
            e.setPipeline(p);
            e.setBuffer(rot, 0, 0);
            e.setBuffer(deq, 0, 1);
            e.setBuffer(sums.buf, sums.off, 2);
            e.setValue(Exl3Fp16GemmArgs{ .rows = rows, .n = mat.n, .k = mat.k, .swz = 0, .tn = ceilDiv(mat.n, 128), .tm = ceilDiv(rows, 64) }, 3);
            e.dispatchGroups(mtl.Size.of(ceilDiv(mat.n, 128), ceilDiv(rows, 64), 1), mtl.Size.of(256, 1, 1));
            return;
        }

        const tn = ceilDiv(mat.n, 128);
        const tm = ceilDiv(rows, 64);
        const swz: u32 = if (tm >= 4) 2 else if (tm >= 2) 1 else 0;
        const gx = tn << @intCast(swz);
        const gy = (tm + (@as(u32, 1) << @intCast(swz)) - 1) >> @intCast(swz);
        e.setPipeline(xp.fp16_gemm_f32);
        e.setBuffer(rot, 0, 0);
        e.setBuffer(deq, 0, 1);
        e.setBuffer(sums.buf, sums.off, 2);
        e.setValue(Exl3Fp16GemmArgs{ .rows = rows, .n = mat.n, .k = mat.k, .swz = swz, .tn = tn, .tm = tm }, 3);
        e.dispatchGroups(mtl.Size.of(gx, gy, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn exl3Linear(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        x: Ref,
        mat: Exl3Mat,
        y: Ref,
        rot: mtl.Buffer,
        sums: mtl.Buffer,
        deq: mtl.Buffer,
        rows: u32,
    ) void {
        const xp = &k.exl3.?;
        const fam = &xp.fam[Exl3Pipes.bitsIndex(mat.bits)];
        k.exl3RotIn(e, x, mat.suh, rot, mat.k, rows);
        barrier(e);

        if (rows >= 64 and mat.k % 256 == 0) {
            k.exl3DeqGemm(e, rot, mat, deq, .{ .buf = sums }, rows);
            barrier(e);
            e.setPipeline(xp.rot_out);
            e.setBuffer(sums, 0, 0);
            e.setBuffer(mat.svh.buf, mat.svh.off, 1);
            e.setBuffer(y.buf, y.off, 2);
            e.setValue(Exl3RotOutArgs{ .rows = rows, .n0 = mat.n }, 3);
            e.dispatchGroups(mtl.Size.of(mat.n / 128, rows, 1), mtl.Size.of(32, 1, 1));
            return;
        }

        const bnd = Exl3Pipes.band(rows);
        if (bnd < 5 and mat.k % 512 == 0 and mat.n <= 8192) {
            e.setPipeline(fam.sk4[bnd]);
            e.setBuffer(rot, 0, 0);
            e.setBuffer(mat.trellis.buf, mat.trellis.off, 1);
            e.setBuffer(sums, 0, 2);
            e.setValue(Exl3Args{ .rows = rows, .n = mat.n, .k = mat.k, .ks = mat.ks, .ns = mat.ns }, 3);
            e.dispatchGroups(mtl.Size.of(mat.n / 32, 1, 4), mtl.Size.of(256, 1, 1));
            barrier(e);
            e.setPipeline(xp.rot_out_sk4);
            e.setBuffer(sums, 0, 0);
            e.setBuffer(mat.svh.buf, mat.svh.off, 1);
            e.setBuffer(y.buf, y.off, 2);
            e.setValue(Exl3RotOutArgs{ .rows = rows, .n0 = mat.n }, 3);
            e.dispatchGroups(mtl.Size.of(mat.n / 128, rows, 1), mtl.Size.of(32, 1, 1));
            return;
        }

        const gy: u32 = if (bnd == 5) ceilDiv(rows, 32) else 1;
        e.setPipeline(fam.single[bnd]);
        e.setBuffer(rot, 0, 0);
        e.setBuffer(mat.trellis.buf, mat.trellis.off, 1);
        e.setBuffer(sums, 0, 2);
        e.setValue(Exl3Args{ .rows = rows, .n = mat.n, .k = mat.k, .ks = mat.ks, .ns = mat.ns }, 3);
        e.dispatchGroups(mtl.Size.of(mat.n / 32, gy, 1), mtl.Size.of(256, 1, 1));
        barrier(e);
        e.setPipeline(xp.rot_out);
        e.setBuffer(sums, 0, 0);
        e.setBuffer(mat.svh.buf, mat.svh.off, 1);
        e.setBuffer(y.buf, y.off, 2);
        e.setValue(Exl3RotOutArgs{ .rows = rows, .n0 = mat.n }, 3);
        e.dispatchGroups(mtl.Size.of(mat.n / 128, rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn exl3QkvgShared(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        x: Ref,
        q: Exl3Mat,
        km: Exl3Mat,
        v: Exl3Mat,
        g: Exl3Mat,
        yq: Ref,
        yk: Ref,
        yv: Ref,
        yg: Ref,
        rot: mtl.Buffer,
        sums0: mtl.Buffer,
        sums1: mtl.Buffer,
        deq: mtl.Buffer,
        rows: u32,
    ) void {
        const xp = &k.exl3.?;
        const fam = &xp.fam[Exl3Pipes.bitsIndex(q.bits)];
        k.exl3RotIn(e, x, q.suh, rot, q.k, rows);
        barrier(e);

        const sq = Ref{ .buf = sums0, .off = 0 };
        const sk = Ref{ .buf = sums0, .off = @as(usize, rows) * q.n * 4 };
        const sv = Ref{ .buf = sums0, .off = @as(usize, rows) * (q.n + km.n) * 4 };
        const sg = Ref{ .buf = sums1, .off = 0 };

        if (rows >= 64 and q.k % 256 == 0) {
            k.exl3DeqGemm(e, rot, q, deq, sq, rows);
            barrier(e);
            k.exl3DeqGemm(e, rot, km, deq, sk, rows);
            barrier(e);
            k.exl3DeqGemm(e, rot, v, deq, sv, rows);
            barrier(e);
            k.exl3DeqGemm(e, rot, g, deq, sg, rows);
            barrier(e);
        } else {
            const bnd = Exl3Pipes.band(rows);
            const gy: u32 = if (bnd == 5) ceilDiv(rows, 32) else 1;
            const tot_n = q.n + km.n + v.n + g.n;
            e.setPipeline(fam.qkvg[bnd]);
            e.setBuffer(rot, 0, 0);
            e.setBuffer(q.trellis.buf, q.trellis.off, 1);
            e.setBuffer(km.trellis.buf, km.trellis.off, 2);
            e.setBuffer(v.trellis.buf, v.trellis.off, 3);
            e.setBuffer(g.trellis.buf, g.trellis.off, 4);
            e.setBuffer(sq.buf, sq.off, 5);
            e.setBuffer(sk.buf, sk.off, 6);
            e.setBuffer(sv.buf, sv.off, 7);
            e.setBuffer(sg.buf, sg.off, 8);
            e.setValue(Exl3QkvgArgs{
                .rows = rows,
                .k = q.k,
                .nq = q.n,
                .nk = km.n,
                .nv = v.n,
                .ng = g.n,
                .ksq = q.ks,
                .ksk = km.ks,
                .ksv = v.ks,
                .ksg = g.ks,
                .ns = q.ns,
            }, 9);
            e.dispatchGroups(mtl.Size.of(tot_n / 32, gy, 1), mtl.Size.of(256, 1, 1));
            barrier(e);
        }

        const tot_n = q.n + km.n + v.n + g.n;
        e.setPipeline(xp.rot_out_qkvg);
        e.setBuffer(sq.buf, sq.off, 0);
        e.setBuffer(sk.buf, sk.off, 1);
        e.setBuffer(sv.buf, sv.off, 2);
        e.setBuffer(sg.buf, sg.off, 3);
        e.setBuffer(q.svh.buf, q.svh.off, 4);
        e.setBuffer(km.svh.buf, km.svh.off, 5);
        e.setBuffer(v.svh.buf, v.svh.off, 6);
        e.setBuffer(g.svh.buf, g.svh.off, 7);
        e.setBuffer(yq.buf, yq.off, 8);
        e.setBuffer(yk.buf, yk.off, 9);
        e.setBuffer(yv.buf, yv.off, 10);
        e.setBuffer(yg.buf, yg.off, 11);
        e.setValue(Exl3RotOutArgs{ .rows = rows, .n0 = q.n, .n1 = km.n, .n2 = v.n, .n3 = g.n }, 12);
        e.dispatchGroups(mtl.Size.of(tot_n / 128, rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn exl3GuShared(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        x: Ref,
        gate: Exl3Mat,
        up: Exl3Mat,
        yg: Ref,
        yu: Ref,
        rot: mtl.Buffer,
        sums0: mtl.Buffer,
        sums1: mtl.Buffer,
        deq: mtl.Buffer,
        rows: u32,
    ) void {
        const xp = &k.exl3.?;
        const fam = &xp.fam[Exl3Pipes.bitsIndex(gate.bits)];
        k.exl3RotIn(e, x, gate.suh, rot, gate.k, rows);
        barrier(e);

        if (rows >= 64 and gate.k % 256 == 0) {
            k.exl3DeqGemm(e, rot, gate, deq, .{ .buf = sums0 }, rows);
            barrier(e);
            k.exl3DeqGemm(e, rot, up, deq, .{ .buf = sums1 }, rows);
            barrier(e);
        } else {
            const bnd = Exl3Pipes.band(rows);
            const gy: u32 = if (bnd == 5) ceilDiv(rows, 32) else 1;
            e.setPipeline(fam.gu[bnd]);
            e.setBuffer(rot, 0, 0);
            e.setBuffer(gate.trellis.buf, gate.trellis.off, 1);
            e.setBuffer(up.trellis.buf, up.trellis.off, 2);
            e.setBuffer(sums0, 0, 3);
            e.setBuffer(sums1, 0, 4);
            e.setValue(Exl3GuArgs{
                .rows = rows,
                .k = gate.k,
                .ng = gate.n,
                .nu = up.n,
                .ksg = gate.ks,
                .ksu = up.ks,
                .ns = gate.ns,
            }, 5);
            e.dispatchGroups(mtl.Size.of((gate.n + up.n) / 32, gy, 1), mtl.Size.of(256, 1, 1));
            barrier(e);
        }

        e.setPipeline(xp.rot_out_gu);
        e.setBuffer(sums0, 0, 0);
        e.setBuffer(sums1, 0, 1);
        e.setBuffer(gate.svh.buf, gate.svh.off, 2);
        e.setBuffer(up.svh.buf, up.svh.off, 3);
        e.setBuffer(yg.buf, yg.off, 4);
        e.setBuffer(yu.buf, yu.off, 5);
        e.setValue(Exl3RotOutArgs{ .rows = rows, .n0 = gate.n, .n1 = up.n }, 6);
        e.dispatchGroups(mtl.Size.of((gate.n + up.n) / 128, rows, 1), mtl.Size.of(32, 1, 1));
    }

    /// Fused: Gemma RMSNorm(h, w, eps) -> EXL3 rot_in(suh) -> rot.
    pub fn rmsNormGemmaExl3RotIn(k: *const Kernels, e: mtl.ComputeEncoder, h: Ref, w: Ref, suh: Ref, rot: mtl.Buffer, d: u32, rows: u32, eps: f32) void {
        const xp = &k.exl3.?;
        e.setPipeline(xp.norm_rot_in);
        e.setBuffer(h.buf, h.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(suh.buf, suh.off, 2);
        e.setBuffer(rot, 0, 3);
        e.setValue(Exl3NormRotInArgs{ .D = d, .rows = rows, .eps = eps }, 4);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    /// Fused: sigmoid(gate) * attn -> EXL3 rot_in(o_suh) -> rot.
    pub fn sigmoidMulExl3RotIn(k: *const Kernels, e: mtl.ComputeEncoder, gate: Ref, attn: Ref, o_suh: Ref, rot: mtl.Buffer, q_dim: u32, rows: u32) void {
        const xp = &k.exl3.?;
        e.setPipeline(xp.sigmoid_rot_in);
        e.setBuffer(gate.buf, gate.off, 0);
        e.setBuffer(attn.buf, attn.off, 1);
        e.setBuffer(o_suh.buf, o_suh.off, 2);
        e.setBuffer(rot, 0, 3);
        e.setValue(Exl3RotInArgs{ .rows = rows, .k = q_dim }, 4);
        e.dispatchGroups(mtl.Size.of(q_dim / 128, rows, 1), mtl.Size.of(32, 1, 1));
    }

    /// Fused: EXL3 QKVG matmul from already-rotated `rot` + rot_out_qkvg -> yq, yk, yv, yg.
    pub fn exl3QkvgFromRot(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        q: Exl3Mat,
        km: Exl3Mat,
        v: Exl3Mat,
        g: Exl3Mat,
        yq: Ref,
        yk: Ref,
        yv: Ref,
        yg: Ref,
        rot: mtl.Buffer,
        sums0: mtl.Buffer,
        sums1: mtl.Buffer,
        deq: mtl.Buffer,
        rows: u32,
    ) void {
        const xp = &k.exl3.?;
        const fam = &xp.fam[Exl3Pipes.bitsIndex(q.bits)];
        const sq = Ref{ .buf = sums0, .off = 0 };
        const sk = Ref{ .buf = sums0, .off = @as(usize, rows) * q.n * 4 };
        const sv = Ref{ .buf = sums0, .off = @as(usize, rows) * (q.n + km.n) * 4 };
        const sg = Ref{ .buf = sums1, .off = 0 };

        if (rows >= 64 and q.k % 256 == 0) {
            k.exl3DeqGemm(e, rot, q, deq, sq, rows);
            barrier(e);
            k.exl3DeqGemm(e, rot, km, deq, sk, rows);
            barrier(e);
            k.exl3DeqGemm(e, rot, v, deq, sv, rows);
            barrier(e);
            k.exl3DeqGemm(e, rot, g, deq, sg, rows);
            barrier(e);
        } else {
            const bnd = Exl3Pipes.band(rows);
            const gy: u32 = if (bnd == 5) ceilDiv(rows, 32) else 1;
            const tot_n = q.n + km.n + v.n + g.n;
            e.setPipeline(fam.qkvg[bnd]);
            e.setBuffer(rot, 0, 0);
            e.setBuffer(q.trellis.buf, q.trellis.off, 1);
            e.setBuffer(km.trellis.buf, km.trellis.off, 2);
            e.setBuffer(v.trellis.buf, v.trellis.off, 3);
            e.setBuffer(g.trellis.buf, g.trellis.off, 4);
            e.setBuffer(sq.buf, sq.off, 5);
            e.setBuffer(sk.buf, sk.off, 6);
            e.setBuffer(sv.buf, sv.off, 7);
            e.setBuffer(sg.buf, sg.off, 8);
            e.setValue(Exl3QkvgArgs{
                .rows = rows,
                .k = q.k,
                .nq = q.n,
                .nk = km.n,
                .nv = v.n,
                .ng = g.n,
                .ksq = q.ks,
                .ksk = km.ks,
                .ksv = v.ks,
                .ksg = g.ks,
                .ns = q.ns,
            }, 9);
            e.dispatchGroups(mtl.Size.of(tot_n / 32, gy, 1), mtl.Size.of(256, 1, 1));
            barrier(e);
        }

        const tot_n = q.n + km.n + v.n + g.n;
        e.setPipeline(xp.rot_out_qkvg);
        e.setBuffer(sq.buf, sq.off, 0);
        e.setBuffer(sk.buf, sk.off, 1);
        e.setBuffer(sv.buf, sv.off, 2);
        e.setBuffer(sg.buf, sg.off, 3);
        e.setBuffer(q.svh.buf, q.svh.off, 4);
        e.setBuffer(km.svh.buf, km.svh.off, 5);
        e.setBuffer(v.svh.buf, v.svh.off, 6);
        e.setBuffer(g.svh.buf, g.svh.off, 7);
        e.setBuffer(yq.buf, yq.off, 8);
        e.setBuffer(yk.buf, yk.off, 9);
        e.setBuffer(yv.buf, yv.off, 10);
        e.setBuffer(yg.buf, yg.off, 11);
        e.setValue(Exl3RotOutArgs{ .rows = rows, .n0 = q.n, .n1 = km.n, .n2 = v.n, .n3 = g.n }, 12);
        e.dispatchGroups(mtl.Size.of(tot_n / 128, rows, 1), mtl.Size.of(32, 1, 1));
    }

    /// Fused: EXL3 GU matmul from already-rotated `rot` -> sums0, sums1, followed by fused rot_out_gu + swiglu + rot_in(down_suh) -> rot.
    pub fn exl3GuSwigluRotInFromRot(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        gate: Exl3Mat,
        up: Exl3Mat,
        down_suh: Ref,
        rot: mtl.Buffer,
        sums0: mtl.Buffer,
        sums1: mtl.Buffer,
        deq: mtl.Buffer,
        rows: u32,
    ) void {
        const xp = &k.exl3.?;
        const fam = &xp.fam[Exl3Pipes.bitsIndex(gate.bits)];
        if (rows >= 64 and gate.k % 256 == 0) {
            k.exl3DeqGemm(e, rot, gate, deq, .{ .buf = sums0 }, rows);
            barrier(e);
            k.exl3DeqGemm(e, rot, up, deq, .{ .buf = sums1 }, rows);
            barrier(e);
        } else {
            const bnd = Exl3Pipes.band(rows);
            const gy: u32 = if (bnd == 5) ceilDiv(rows, 32) else 1;
            e.setPipeline(fam.gu[bnd]);
            e.setBuffer(rot, 0, 0);
            e.setBuffer(gate.trellis.buf, gate.trellis.off, 1);
            e.setBuffer(up.trellis.buf, up.trellis.off, 2);
            e.setBuffer(sums0, 0, 3);
            e.setBuffer(sums1, 0, 4);
            e.setValue(Exl3GuArgs{
                .rows = rows,
                .k = gate.k,
                .ng = gate.n,
                .nu = up.n,
                .ksg = gate.ks,
                .ksu = up.ks,
                .ns = gate.ns,
            }, 5);
            e.dispatchGroups(mtl.Size.of((gate.n + up.n) / 32, gy, 1), mtl.Size.of(256, 1, 1));
            barrier(e);
        }

        e.setPipeline(xp.gu_swiglu_rot_in);
        e.setBuffer(sums0, 0, 0);
        e.setBuffer(sums1, 0, 1);
        e.setBuffer(gate.svh.buf, gate.svh.off, 2);
        e.setBuffer(up.svh.buf, up.svh.off, 3);
        e.setBuffer(down_suh.buf, down_suh.off, 4);
        e.setBuffer(rot, 0, 5);
        e.setValue(Exl3RotInArgs{ .rows = rows, .k = gate.n }, 6);
        e.dispatchGroups(mtl.Size.of(gate.n / 128, rows, 1), mtl.Size.of(32, 1, 1));
    }

    /// Fused: EXL3 matmul from already-rotated `rot` -> sums -> fused rot_out + Gemma post-norm + in-place residual add into `res`.
    pub fn exl3MatmulPostNormAddFromRot(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        mat: Exl3Mat,
        res: Ref,
        post_w: Ref,
        eps: f32,
        rot: mtl.Buffer,
        sums: mtl.Buffer,
        deq: mtl.Buffer,
        rows: u32,
    ) void {
        const xp = &k.exl3.?;
        const fam = &xp.fam[Exl3Pipes.bitsIndex(mat.bits)];
        var splits: u32 = 1;
        if (rows >= 64 and mat.k % 256 == 0) {
            k.exl3DeqGemm(e, rot, mat, deq, .{ .buf = sums }, rows);
        } else {
            const bnd = Exl3Pipes.band(rows);
            if (bnd < 5 and mat.k >= 8192 and mat.k % 512 == 0 and mat.n <= 8192) {
                splits = 4;
                e.setPipeline(fam.sk4[bnd]);
                e.setBuffer(rot, 0, 0);
                e.setBuffer(mat.trellis.buf, mat.trellis.off, 1);
                e.setBuffer(sums, 0, 2);
                e.setValue(Exl3Args{ .rows = rows, .n = mat.n, .k = mat.k, .ks = mat.ks, .ns = mat.ns }, 3);
                e.dispatchGroups(mtl.Size.of(mat.n / 32, 1, 4), mtl.Size.of(256, 1, 1));
            } else {
                const gy: u32 = if (bnd == 5) ceilDiv(rows, 32) else 1;
                e.setPipeline(fam.single[bnd]);
                e.setBuffer(rot, 0, 0);
                e.setBuffer(mat.trellis.buf, mat.trellis.off, 1);
                e.setBuffer(sums, 0, 2);
                e.setValue(Exl3Args{ .rows = rows, .n = mat.n, .k = mat.k, .ks = mat.ks, .ns = mat.ns }, 3);
                e.dispatchGroups(mtl.Size.of(mat.n / 32, gy, 1), mtl.Size.of(256, 1, 1));
            }
        }
        barrier(e);
        e.setPipeline(xp.rot_out_post_norm);
        e.setBuffer(res.buf, res.off, 0);
        e.setBuffer(sums, 0, 1);
        e.setBuffer(mat.svh.buf, mat.svh.off, 2);
        e.setBuffer(post_w.buf, post_w.off, 3);
        e.setValue(Exl3RotOutPostNormArgs{ .D = mat.n, .rows = rows, .splits = splits, .eps = eps }, 4);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    /// Fused: EXL3 matmul -> rot_out + Gemma post-norm + residual add into `res` + NEXT Gemma pre-norm + rot_in(next_suh) -> `rot`.
    pub fn exl3MatmulPostNormPreNormRotInFromRot(
        k: *const Kernels,
        e: mtl.ComputeEncoder,
        mat: Exl3Mat,
        res: Ref,
        post_w: Ref,
        post_eps: f32,
        pre_w: Ref,
        pre_eps: f32,
        next_suh: Ref,
        rot: mtl.Buffer,
        sums: mtl.Buffer,
        deq: mtl.Buffer,
        rows: u32,
    ) void {
        const xp = &k.exl3.?;
        const fam = &xp.fam[Exl3Pipes.bitsIndex(mat.bits)];
        var splits: u32 = 1;
        if (rows >= 64 and mat.k % 256 == 0) {
            k.exl3DeqGemm(e, rot, mat, deq, .{ .buf = sums }, rows);
        } else {
            const bnd = Exl3Pipes.band(rows);
            if (bnd < 5 and mat.k >= 8192 and mat.k % 512 == 0 and mat.n <= 8192) {
                splits = 4;
                e.setPipeline(fam.sk4[bnd]);
                e.setBuffer(rot, 0, 0);
                e.setBuffer(mat.trellis.buf, mat.trellis.off, 1);
                e.setBuffer(sums, 0, 2);
                e.setValue(Exl3Args{ .rows = rows, .n = mat.n, .k = mat.k, .ks = mat.ks, .ns = mat.ns }, 3);
                e.dispatchGroups(mtl.Size.of(mat.n / 32, 1, 4), mtl.Size.of(256, 1, 1));
            } else {
                const gy: u32 = if (bnd == 5) ceilDiv(rows, 32) else 1;
                e.setPipeline(fam.single[bnd]);
                e.setBuffer(rot, 0, 0);
                e.setBuffer(mat.trellis.buf, mat.trellis.off, 1);
                e.setBuffer(sums, 0, 2);
                e.setValue(Exl3Args{ .rows = rows, .n = mat.n, .k = mat.k, .ks = mat.ks, .ns = mat.ns }, 3);
                e.dispatchGroups(mtl.Size.of(mat.n / 32, gy, 1), mtl.Size.of(256, 1, 1));
            }
        }
        barrier(e);
        e.setPipeline(xp.rot_out_post_pre_norm);
        e.setBuffer(res.buf, res.off, 0);
        e.setBuffer(sums, 0, 1);
        e.setBuffer(mat.svh.buf, mat.svh.off, 2);
        e.setBuffer(post_w.buf, post_w.off, 3);
        e.setBuffer(pre_w.buf, pre_w.off, 4);
        e.setBuffer(next_suh.buf, next_suh.off, 5);
        e.setBuffer(rot, 0, 6);
        e.setValue(Exl3RotOutPostNormPreNormArgs{
            .D = mat.n,
            .rows = rows,
            .splits = splits,
            .post_eps = post_eps,
            .pre_eps = pre_eps,
        }, 7);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }
};
