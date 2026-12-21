//! Metal 4 EXL3 (4.0 bpw mcg) pipelines and dispatchers for NemoChonk dense & dead-neuron-pruned MoE.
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
    pad0: u32 = 0,
    pad1: u32 = 0,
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
    N: u32,
    K: u32,
    ks: u64,
    ns: u64,
};

pub const MoeWeight = struct {
    slab: mtl.Buffer,
    table: mtl.Buffer, // ExpertDesc[E]
    w1_suh: Ref, // shared [L] f16 across all E experts
    max_padded_i: u32,
};

pub const ScratchRefs = struct {
    x_rot: Ref,
    sums: Ref,
    deq_w: Ref,
    xp_x_rot: Ref,
    xp_x_sorted: Ref,
    xp_act_rot: Ref,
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
    k4_m: [5]?mtl.Pipeline = .{ null, null, null, null, null },
    k4_sk4_m: [5]?mtl.Pipeline = .{ null, null, null, null, null },
    k4_deq_f16: ?mtl.Pipeline = null,
    fp16_gemm_f32: ?mtl.Pipeline = null,

    xp_bucket: mtl.Pipeline,
    xp_gather_x: mtl.Pipeline,
    xp_act_rot_in: mtl.Pipeline,
    xp_w2_out: mtl.Pipeline,
    xp_w1_m1: ?mtl.Pipeline = null,
    xp_w1_m8: ?mtl.Pipeline = null,
    xp_w1_m16: ?mtl.Pipeline = null,
    xp_w1_p64: ?mtl.Pipeline = null,
    xp_w2_m1: ?mtl.Pipeline = null,
    xp_w2_m8: ?mtl.Pipeline = null,
    xp_w2_m16: ?mtl.Pipeline = null,
    xp_w2_p64: ?mtl.Pipeline = null,

    pub fn load(device: mtl.Device, lib: mtl.Library) !Pipelines {
        var p = Pipelines{
            .rot_in = try mtl.Pipeline.init(device, lib, "nc_exl3_rot_in", false),
            .rot_out = try mtl.Pipeline.init(device, lib, "nc_exl3_rot_out", false),
            .rot_out_relu2_rot_in = try mtl.Pipeline.init(device, lib, "nc_exl3_rot_out_relu2_rot_in", false),
            .xp_bucket = try mtl.Pipeline.init(device, lib, "nc_xp_exl3_bucket", false),
            .xp_gather_x = try mtl.Pipeline.init(device, lib, "nc_xp_exl3_gather_x", false),
            .xp_act_rot_in = try mtl.Pipeline.init(device, lib, "nc_xp_exl3_act_rot_in", false),
            .xp_w2_out = try mtl.Pipeline.init(device, lib, "nc_xp_exl3_w2_out", false),
        };
        const m_names = [_][]const u8{ "nc_exl3_k4_m1", "nc_exl3_k4_m2", "nc_exl3_k4_m4", "nc_exl3_k4_m8", "nc_exl3_k4_m16" };
        const sk_names = [_][]const u8{ "nc_exl3_k4_sk4_m1", "nc_exl3_k4_sk4_m2", "nc_exl3_k4_sk4_m4", "nc_exl3_k4_sk4_m8", "nc_exl3_k4_sk4_m16" };
        for (0..5) |i| {
            p.k4_m[i] = loader.loadOptionalNax(mtl.Pipeline, device, lib, m_names[i]);
            p.k4_sk4_m[i] = loader.loadOptionalNax(mtl.Pipeline, device, lib, sk_names[i]);
        }
        p.k4_deq_f16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_exl3_k4_deq_f16");
        p.fp16_gemm_f32 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_exl3_fp16_gemm_f32");

        p.xp_w1_m1 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w1_m1");
        p.xp_w1_m8 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w1_m8");
        p.xp_w1_m16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w1_m16");
        p.xp_w1_p64 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w1_p64");
        p.xp_w2_m1 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w2_m1");
        p.xp_w2_m8 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w2_m8");
        p.xp_w2_m16 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w2_m16");
        p.xp_w2_p64 = loader.loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_exl3_w2_p64");
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        p.rot_in.deinit();
        p.rot_out.deinit();
        p.rot_out_relu2_rot_in.deinit();
        for (p.k4_m) |opt| if (opt) |pl| pl.deinit();
        for (p.k4_sk4_m) |opt| if (opt) |pl| pl.deinit();
        if (p.k4_deq_f16) |pl| pl.deinit();
        if (p.fp16_gemm_f32) |pl| pl.deinit();
        p.xp_bucket.deinit();
        p.xp_gather_x.deinit();
        p.xp_act_rot_in.deinit();
        p.xp_w2_out.deinit();
        if (p.xp_w1_m1) |pl| pl.deinit();
        if (p.xp_w1_m8) |pl| pl.deinit();
        if (p.xp_w1_m16) |pl| pl.deinit();
        if (p.xp_w1_p64) |pl| pl.deinit();
        if (p.xp_w2_m1) |pl| pl.deinit();
        if (p.xp_w2_m8) |pl| pl.deinit();
        if (p.xp_w2_m16) |pl| pl.deinit();
        if (p.xp_w2_p64) |pl| pl.deinit();
    }

    fn rowBucket(rows: u32) usize {
        if (rows <= 1) return 0;
        if (rows <= 2) return 1;
        if (rows <= 4) return 2;
        if (rows <= 8) return 3;
        return 4;
    }

    fn useSk4(rows: u32, n: u32, k: u32) bool {
        return rows <= 16 and n <= 12288 and (k % 512 == 0) and k >= 2048;
    }

    fn encodeMatmul(p: *const Pipelines, e: mtl.ComputeEncoder, x_rot: Ref, w: DenseWeight, sums: Ref, deq_w: Ref, rows: u32) u32 {
        if (rows <= 16) {
            const rb = rowBucket(rows);
            const da = DenseArgs{ .rows = rows, .n = w.N, .k = w.K, .ks = w.ks, .ns = w.ns };
            if (useSk4(rows, w.N, w.K)) {
                e.setPipeline(p.k4_sk4_m[rb].?);
                e.setBuffer(x_rot.buf, x_rot.off, 0);
                e.setBuffer(w.trellis.buf, w.trellis.off, 1);
                e.setBuffer(sums.buf, sums.off, 2);
                e.setValue(da, 3);
                e.dispatchGroups(mtl.Size.of(w.N / 32, 1, 4), mtl.Size.of(256, 1, 1));
                return 4;
            }
            e.setPipeline(p.k4_m[rb].?);
            e.setBuffer(x_rot.buf, x_rot.off, 0);
            e.setBuffer(w.trellis.buf, w.trellis.off, 1);
            e.setBuffer(sums.buf, sums.off, 2);
            e.setValue(da, 3);
            e.dispatchGroups(mtl.Size.of(w.N / 32, 1, 1), mtl.Size.of(256, 1, 1));
            return 1;
        }
        // Prefill: dequantize trellis -> FP16 scratch + swizzled 64x128x128 FP16 NAX GEMM!
        const da = DenseArgs{ .rows = rows, .n = w.N, .k = w.K, .ks = w.ks, .ns = w.ns };
        e.setPipeline(p.k4_deq_f16.?);
        e.setBuffer(w.trellis.buf, w.trellis.off, 0);
        e.setBuffer(deq_w.buf, deq_w.off, 1);
        e.setValue(da, 2);
        e.dispatchGroups(mtl.Size.of(w.N / 32, (w.K / 16 + 3) / 4, 1), mtl.Size.of(128, 1, 1));
        sync(e);

        const tn: u32 = (w.N + 127) / 128;
        const tm: u32 = (rows + 63) / 64;
        const swz: u32 = if (tm >= 4) 2 else if (tm >= 2) 1 else 0;
        const ga = Fp16GemmArgs{ .rows = rows, .n = w.N, .k = w.K, .swz = swz, .tn = tn, .tm = tm };
        e.setPipeline(p.fp16_gemm_f32.?);
        e.setBuffer(x_rot.buf, x_rot.off, 0);
        e.setBuffer(deq_w.buf, deq_w.off, 1);
        e.setBuffer(sums.buf, sums.off, 2);
        e.setValue(ga, 3);
        e.dispatchGroups(mtl.Size.of(tn << @intCast(swz), (tm + (@as(u32, 1) << @intCast(swz)) - 1) >> @intCast(swz), 1), mtl.Size.of(256, 1, 1));
        return 1;
    }

    pub fn dense(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: DenseWeight, y: Ref, rows: u32, x_stride: u32, y_stride: u32, sr: ScratchRefs) void {
        e.setPipeline(p.rot_in);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.suh.buf, w.suh.off, 1);
        e.setBuffer(sr.x_rot.buf, sr.x_rot.off, 2);
        e.setValue(RotInArgs{ .rows = rows, .k = w.K, .x_stride = x_stride }, 3);
        e.dispatchGroups(mtl.Size.of(w.K / 128, rows, 1), mtl.Size.of(32, 1, 1));
        sync(e);

        const splits = p.encodeMatmul(e, sr.x_rot, w, sr.sums, sr.deq_w, rows);
        sync(e);

        e.setPipeline(p.rot_out);
        e.setBuffer(sr.sums.buf, sr.sums.off, 0);
        e.setBuffer(w.svh.buf, w.svh.off, 1);
        e.setBuffer(y.buf, y.off, 2);
        e.setValue(RotOutArgs{ .rows = rows, .n = w.N, .y_stride = y_stride, .splits = splits }, 3);
        e.dispatchGroups(mtl.Size.of(w.N / 128, rows, 1), mtl.Size.of(32, 1, 1));
    }

    /// Fused W1 -> clamped_relu2 -> W2 (eliminates intermediate BF16 DRAM round-trip).
    pub fn denseFfn(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w1: DenseWeight, w2: DenseWeight, y: Ref, rows: u32, clamp_scale: f32, sr: ScratchRefs) void {
        e.setPipeline(p.rot_in);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w1.suh.buf, w1.suh.off, 1);
        e.setBuffer(sr.x_rot.buf, sr.x_rot.off, 2);
        e.setValue(RotInArgs{ .rows = rows, .k = w1.K, .x_stride = w1.K }, 3);
        e.dispatchGroups(mtl.Size.of(w1.K / 128, rows, 1), mtl.Size.of(32, 1, 1));
        sync(e);

        const s1 = p.encodeMatmul(e, sr.x_rot, w1, sr.sums, sr.deq_w, rows);
        sync(e);

        e.setPipeline(p.rot_out_relu2_rot_in);
        e.setBuffer(sr.sums.buf, sr.sums.off, 0);
        e.setBuffer(w1.svh.buf, w1.svh.off, 1);
        e.setBuffer(w2.suh.buf, w2.suh.off, 2);
        e.setBuffer(sr.x_rot.buf, sr.x_rot.off, 3);
        e.setValue(Relu2RotArgs{ .rows = rows, .n = w1.N, .splits = s1, .clamp_scale = clamp_scale }, 4);
        e.dispatchGroups(mtl.Size.of(w1.N / 128, rows, 1), mtl.Size.of(32, 1, 1));
        sync(e);

        const s2 = p.encodeMatmul(e, sr.x_rot, w2, sr.sums, sr.deq_w, rows);
        sync(e);

        e.setPipeline(p.rot_out);
        e.setBuffer(sr.sums.buf, sr.sums.off, 0);
        e.setBuffer(w2.svh.buf, w2.svh.off, 1);
        e.setBuffer(y.buf, y.off, 2);
        e.setValue(RotOutArgs{ .rows = rows, .n = w2.N, .y_stride = w2.N, .splits = s2 }, 3);
        e.dispatchGroups(mtl.Size.of(w2.N / 128, rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn routedMoe(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        lat_in: Ref,
        xm: *const MoeWeight,
        tids: Ref,
        xp_out: Ref,
        rows: u32,
        latent: u32,
        max_inter: u32,
        experts: u32,
        topk: u32,
        clamp_scale: f32,
        sr: ScratchRefs,
    ) void {
        const pairs = rows * topk;
        const max_i = xm.max_padded_i;
        const bucketed: u32 = if (rows > 1) 1 else 0;
        const ma = MoeArgs{
            .rows = rows,
            .latent = latent,
            .max_inter = max_inter,
            .experts = experts,
            .topk = topk,
            .bucketed = bucketed,
            .clamp_scale = clamp_scale,
        };

        // 1. Rotate lat_in ONCE per token using layer's shared w1.suh!
        e.setPipeline(p.rot_in);
        e.setBuffer(lat_in.buf, lat_in.off, 0);
        e.setBuffer(xm.w1_suh.buf, xm.w1_suh.off, 1);
        e.setBuffer(sr.xp_x_rot.buf, sr.xp_x_rot.off, 2);
        e.setValue(RotInArgs{ .rows = rows, .k = latent, .x_stride = latent }, 3);
        e.dispatchGroups(mtl.Size.of(latent / 128, rows, 1), mtl.Size.of(32, 1, 1));

        if (rows == 1) {
            sync(e);
            // W1 (m1)
            e.setPipeline(p.xp_w1_m1.?);
            e.setBuffer(sr.xp_x_rot.buf, sr.xp_x_rot.off, 0);
            e.setBuffer(xm.table, 0, 1);
            e.setBuffer(tids.buf, tids.off, 2);
            e.setBuffer(sr.buckets.buf, sr.buckets.off, 3);
            e.setBuffer(sr.bcount.buf, sr.bcount.off, 4);
            e.setBuffer(sr.xp_sums.buf, sr.xp_sums.off, 5);
            e.setValue(ma, 6);
            e.dispatchGroups(mtl.Size.of(max_i / 32, topk, 1), mtl.Size.of(128, 1, 1));
            sync(e);

            // Fused W1 rot_out + zero-mask pad + clamped_relu2 + W2 rot_in
            e.setPipeline(p.xp_act_rot_in);
            e.setBuffer(sr.xp_sums.buf, sr.xp_sums.off, 0);
            e.setBuffer(xm.table, 0, 1);
            e.setBuffer(tids.buf, tids.off, 2);
            e.setBuffer(sr.bpairs.buf, sr.bpairs.off, 3);
            e.setBuffer(sr.xp_act_rot.buf, sr.xp_act_rot.off, 4);
            e.setValue(ma, 5);
            e.dispatchGroups(mtl.Size.of(max_i / 128, pairs, 1), mtl.Size.of(32, 1, 1));
            sync(e);

            // W2 (m1)
            e.setPipeline(p.xp_w2_m1.?);
            e.setBuffer(sr.xp_act_rot.buf, sr.xp_act_rot.off, 0);
            e.setBuffer(xm.table, 0, 1);
            e.setBuffer(tids.buf, tids.off, 2);
            e.setBuffer(sr.buckets.buf, sr.buckets.off, 3);
            e.setBuffer(sr.bcount.buf, sr.bcount.off, 4);
            e.setBuffer(sr.xp_sums.buf, sr.xp_sums.off, 5);
            e.setValue(ma, 6);
            e.dispatchGroups(mtl.Size.of(latent / 32, topk, 1), mtl.Size.of(256, 1, 1));
            sync(e);

            // W2 rot_out -> xp_out
            e.setPipeline(p.xp_w2_out);
            e.setBuffer(sr.xp_sums.buf, sr.xp_sums.off, 0);
            e.setBuffer(xm.table, 0, 1);
            e.setBuffer(tids.buf, tids.off, 2);
            e.setBuffer(sr.bpairs.buf, sr.bpairs.off, 3);
            e.setBuffer(xp_out.buf, xp_out.off, 4);
            e.setValue(ma, 5);
            e.dispatchGroups(mtl.Size.of(latent / 128, pairs, 1), mtl.Size.of(32, 1, 1));
            return;
        }

        // rows >= 2: bucket in parallel with rot_in!
        e.setPipeline(p.xp_bucket);
        e.setBuffer(tids.buf, tids.off, 0);
        e.setBuffer(sr.buckets.buf, sr.buckets.off, 1);
        e.setBuffer(sr.bpairs.buf, sr.bpairs.off, 2);
        e.setBuffer(sr.where.buf, sr.where.off, 3);
        e.setBuffer(sr.bcount.buf, sr.bcount.off, 4);
        e.setBuffer(sr.ind.buf, sr.ind.off, 5);
        e.setValue(ma, 6);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
        sync(e);

        // Gather rotated lat_in into bucket order
        e.setPipeline(p.xp_gather_x);
        e.setBuffer(sr.xp_x_rot.buf, sr.xp_x_rot.off, 0);
        e.setBuffer(sr.bpairs.buf, sr.bpairs.off, 1);
        e.setBuffer(sr.xp_x_sorted.buf, sr.xp_x_sorted.off, 2);
        e.setValue(ma, 3);
        e.dispatchGroups(mtl.Size.of((pairs + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
        sync(e);

        // W1 (m8 / m16 / p64)
        if (rows <= 16) {
            e.setPipeline(if (rows <= 8) p.xp_w1_m8.? else p.xp_w1_m16.?);
            e.setBuffer(sr.xp_x_sorted.buf, sr.xp_x_sorted.off, 0);
            e.setBuffer(xm.table, 0, 1);
            e.setBuffer(tids.buf, tids.off, 2);
            e.setBuffer(sr.buckets.buf, sr.buckets.off, 3);
            e.setBuffer(sr.bcount.buf, sr.bcount.off, 4);
            e.setBuffer(sr.xp_sums.buf, sr.xp_sums.off, 5);
            e.setValue(ma, 6);
            e.dispatchIndirect(sr.ind.buf, sr.ind.off + 0, mtl.Size.of(128, 1, 1));
        } else {
            e.setPipeline(p.xp_w1_p64.?);
            e.setBuffer(sr.xp_x_sorted.buf, sr.xp_x_sorted.off, 0);
            e.setBuffer(xm.table, 0, 1);
            e.setBuffer(sr.buckets.buf, sr.buckets.off, 2);
            e.setBuffer(sr.bcount.buf, sr.bcount.off, 3);
            e.setBuffer(sr.xp_sums.buf, sr.xp_sums.off, 4);
            e.setValue(ma, 5);
            e.dispatchIndirect(sr.ind.buf, sr.ind.off + 32, mtl.Size.of(128, 1, 1));
        }
        sync(e);

        // Fused W1 rot_out + mask + clamped_relu2 + W2 rot_in
        e.setPipeline(p.xp_act_rot_in);
        e.setBuffer(sr.xp_sums.buf, sr.xp_sums.off, 0);
        e.setBuffer(xm.table, 0, 1);
        e.setBuffer(tids.buf, tids.off, 2);
        e.setBuffer(sr.bpairs.buf, sr.bpairs.off, 3);
        e.setBuffer(sr.xp_act_rot.buf, sr.xp_act_rot.off, 4);
        e.setValue(ma, 5);
        e.dispatchGroups(mtl.Size.of(max_i / 128, pairs, 1), mtl.Size.of(32, 1, 1));
        sync(e);

        // W2 (m8 / m16 / p64)
        if (rows <= 16) {
            e.setPipeline(if (rows <= 8) p.xp_w2_m8.? else p.xp_w2_m16.?);
            e.setBuffer(sr.xp_act_rot.buf, sr.xp_act_rot.off, 0);
            e.setBuffer(xm.table, 0, 1);
            e.setBuffer(tids.buf, tids.off, 2);
            e.setBuffer(sr.buckets.buf, sr.buckets.off, 3);
            e.setBuffer(sr.bcount.buf, sr.bcount.off, 4);
            e.setBuffer(sr.xp_sums.buf, sr.xp_sums.off, 5);
            e.setValue(ma, 6);
            e.dispatchIndirect(sr.ind.buf, sr.ind.off + 16, mtl.Size.of(256, 1, 1));
        } else {
            e.setPipeline(p.xp_w2_p64.?);
            e.setBuffer(sr.xp_act_rot.buf, sr.xp_act_rot.off, 0);
            e.setBuffer(xm.table, 0, 1);
            e.setBuffer(sr.buckets.buf, sr.buckets.off, 2);
            e.setBuffer(sr.bcount.buf, sr.bcount.off, 3);
            e.setBuffer(sr.xp_sums.buf, sr.xp_sums.off, 4);
            e.setValue(ma, 5);
            e.dispatchIndirect(sr.ind.buf, sr.ind.off + 48, mtl.Size.of(128, 1, 1));
        }
        sync(e);

        // W2 rot_out -> unsort into xp_out[pair, L]
        e.setPipeline(p.xp_w2_out);
        e.setBuffer(sr.xp_sums.buf, sr.xp_sums.off, 0);
        e.setBuffer(xm.table, 0, 1);
        e.setBuffer(tids.buf, tids.off, 2);
        e.setBuffer(sr.bpairs.buf, sr.bpairs.off, 3);
        e.setBuffer(xp_out.buf, xp_out.off, 4);
        e.setValue(ma, 5);
        e.dispatchGroups(mtl.Size.of(latent / 128, pairs, 1), mtl.Size.of(32, 1, 1));
    }
};
