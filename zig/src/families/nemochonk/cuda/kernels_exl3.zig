// CUDA SM12.1 4.0 bpw EXL3 (mcg) dense, fused FFN, and EP=2 pruned MoE launch wrappers.
const cuda = @import("cuda");
const kt = @import("kernel_types.zig");

const Stream = cuda.Stream;
const Args = cuda.Args;
const launch = cuda.launch.launch;
const Ref = kt.Ref;
const Exl3DenseWeight = kt.Exl3DenseWeight;
const Exl3MoeWeight = kt.Exl3MoeWeight;
const Exl3ScratchRefs = kt.Exl3ScratchRefs;
const Exl3MoeScratchRefs = kt.Exl3MoeScratchRefs;

pub const Ops = struct {
    pub fn rotIn(k: anytype, s: Stream, x: Ref, suh: Ref, x_rot: Ref, rows: u32, K: u32, x_stride: u32) !void {
        var args = Args{};
        args.add(x.ptr);
        args.add(suh.ptr);
        args.add(x_rot.ptr);
        args.add(kt.Exl3RotInArgs{ .rows = rows, .k = K, .x_stride = x_stride });
        const gx = ((K >> 7) + 3) / 4;
        try launch(k.exl3_rot_in, .{ .grid = .{ .x = gx, .y = rows }, .block = .{ .x = 128 } }, s, &args);
    }

    pub fn rotOut(k: anytype, s: Stream, sums: Ref, w: Exl3DenseWeight, y: Ref, rows: u32, y_stride: u32, splits: u32) !void {
        var args = Args{};
        args.add(sums.ptr);
        if (w.bits >= 100) args.add(w.srow.ptr);
        args.add(w.svh.ptr);
        args.add(y.ptr);
        args.add(kt.Exl3RotOutArgs{ .rows = rows, .n = w.N, .y_stride = y_stride, .splits = splits });
        const gx = ((w.N >> 7) + 3) / 4;
        try launch(if (w.bits >= 100) k.fq2_rot_out else k.exl3_rot_out, .{ .grid = .{ .x = gx, .y = rows }, .block = .{ .x = 128 } }, s, &args);
    }

    pub fn rotOutF16(k: anytype, s: Stream, sums_f16: Ref, svh: Ref, y: Ref, rows: u32, N: u32, y_stride: u32) !void {
        var args = Args{};
        args.add(sums_f16.ptr);
        args.add(svh.ptr);
        args.add(y.ptr);
        args.add(kt.Exl3RotOutArgs{ .rows = rows, .n = N, .y_stride = y_stride, .splits = 1 });
        const gx = ((N >> 7) + 3) / 4;
        try launch(k.exl3_rot_out_f16, .{ .grid = .{ .x = gx, .y = rows }, .block = .{ .x = 128 } }, s, &args);
    }

    pub fn rotOutRelu2RotIn(k: anytype, s: Stream, sums: Ref, w1: Exl3DenseWeight, suh_w2: Ref, act_rot: Ref, rows: u32, splits: u32, clamp_scale: f32) !void {
        var args = Args{};
        args.add(sums.ptr);
        if (w1.bits >= 100) args.add(w1.srow.ptr);
        args.add(w1.svh.ptr);
        args.add(suh_w2.ptr);
        args.add(act_rot.ptr);
        args.add(kt.Exl3Relu2RotArgs{ .rows = rows, .n = w1.N, .splits = splits, .clamp_scale = clamp_scale });
        const gx = ((w1.N >> 7) + 3) / 4;
        try launch(if (w1.bits >= 100) k.fq2_rot_out_relu2_rot_in else k.exl3_rot_out_relu2_rot_in, .{ .grid = .{ .x = gx, .y = rows }, .block = .{ .x = 128 } }, s, &args);
    }

    pub fn rotOutRelu2RotInF16(k: anytype, s: Stream, sums_f16: Ref, svh_w1: Ref, suh_w2: Ref, act_rot: Ref, rows: u32, N: u32, clamp_scale: f32) !void {
        var args = Args{};
        args.add(sums_f16.ptr);
        args.add(svh_w1.ptr);
        args.add(suh_w2.ptr);
        args.add(act_rot.ptr);
        args.add(kt.Exl3Relu2RotArgs{ .rows = rows, .n = N, .splits = 1, .clamp_scale = clamp_scale });
        const gx = ((N >> 7) + 3) / 4;
        try launch(k.exl3_rot_out_relu2_rot_in_f16, .{ .grid = .{ .x = gx, .y = rows }, .block = .{ .x = 128 } }, s, &args);
    }

    fn chooseSplits(N: u32, K: u32) u32 {
        const std = @import("std");
        const k_tiles = K >> 4;
        if (std.c.getenv("TF_NEMOCHONK_EXL3_SPLITS")) |raw| {
            const ov = std.fmt.parseInt(u32, std.mem.span(raw), 10) catch 0;
            if (ov == 1 or ov == 2 or ov == 4) {
                return if (k_tiles >= ov * 4) ov else 1;
            }
        }
        // GB10 (48 SMs): N >= 4096 already launches >=128 CTAs (2.7+ waves) at splits=1 with 4x less sums DRAM traffic!
        if (N >= 4096) return 1;
        if (N >= 2048 and k_tiles >= 8) return 2;
        if (k_tiles >= 16) return 4;
        return 1;
    }

    fn runMatmulSmall(k: anytype, s: Stream, x_rot: Ref, w: Exl3DenseWeight, sums: Ref, rows: u32, splits: u32) !void {
        var args = Args{};
        args.add(x_rot.ptr);
        args.add(w.trellis.ptr);
        args.add(sums.ptr);
        args.add(kt.Exl3DenseArgs{ .rows = rows, .n = w.N, .k = w.K, .splits = splits, .ks = w.ks, .ns = w.ns });
        const fn_k = switch (w.bits) {
            103 => if (rows <= 4) k.fq2_k3_small_m4 else if (rows <= 8) k.fq2_k3_small_m8 else k.fq2_k3_small,
            3 => if (rows <= 4) k.exl3_k3_small_m4 else if (rows <= 8) k.exl3_k3_small_m8 else k.exl3_k3_small,
            6 => if (rows <= 4) k.exl3_k6_small_m4 else if (rows <= 8) k.exl3_k6_small_m8 else k.exl3_k6_small,
            else => if (rows <= 4) k.exl3_k4_small_m4 else if (rows <= 8) k.exl3_k4_small_m8 else k.exl3_k4_small,
        };
        try launch(fn_k, .{ .grid = .{ .x = w.N >> 5, .y = 1, .z = splits }, .block = .{ .x = 128 } }, s, &args);
    }

    fn runDequantF16(k: anytype, s: Stream, w: Exl3DenseWeight, deq_w: Ref) !void {
        var args = Args{};
        args.add(w.trellis.ptr);
        if (w.bits >= 100) args.add(w.srow.ptr);
        args.add(deq_w.ptr);
        args.add(kt.Exl3DenseArgs{ .rows = 0, .n = w.N, .k = w.K, .splits = 1, .ks = w.ks, .ns = w.ns });
        const fn_k = switch (w.bits) {
            103 => k.fq2_k3_deq_f16,
            3 => k.exl3_k3_deq_f16,
            6 => k.exl3_k6_deq_f16,
            else => k.exl3_k4_deq_f16,
        };
        try launch(fn_k, .{ .grid = .{ .x = w.N >> 4, .y = ((w.K >> 4) + 3) / 4 }, .block = .{ .x = 128 } }, s, &args);
    }

    /// Dense EXL3 projection: BF16 X[rows, x_stride] -> BF16 Y[rows, y_stride].
    pub fn dense(k: anytype, s: Stream, x: Ref, w: Exl3DenseWeight, y: Ref, scr: Exl3ScratchRefs, rows: u32, x_stride: u32, y_stride: u32) !void {
        if (rows == 0) return;
        try rotIn(k, s, x, w.suh, scr.x_rot, rows, w.K, x_stride);
        if (rows <= 16) {
            const splits = chooseSplits(w.N, w.K);
            try runMatmulSmall(k, s, scr.x_rot, w, scr.sums, rows, splits);
            try rotOut(k, s, scr.sums, w, y, rows, y_stride, splits);
            return;
        }
        // For rows <= 48, chunked EXL3 MMA avoids dequantizing 200+ MiB of FP16 weights to DRAM (5x faster short TTFT!).
        // Pad M to multiple of 8 so cuBLAS always hits the 16B-aligned SM12.1 FP16 Tensor Core path (e.g. rows=4094 -> 4096!).
        if (rows > 48) {
            if (k.cublas) |cb| {
                const m_pad: u32 = (rows + 7) & ~@as(u32, 7);
                try runDequantF16(k, s, w, scr.deq_w);
                if (cb.gemmF16ToF16(s, scr.x_rot.ptr, scr.deq_w.ptr, scr.sums.ptr, m_pad, w.N, w.K)) {
                    try rotOutF16(k, s, scr.sums, w.svh, y, rows, w.N, y_stride);
                    return;
                }
            }
        }
        // Fallback: chunk into <=16-row strips using nc_exl3_k4_small
        const splits = chooseSplits(w.N, w.K);
        var r0: u32 = 0;
        while (r0 < rows) {
            const chunk = @min(@as(u32, 16), rows - r0);
            try runMatmulSmall(k, s, scr.x_rot.at(@as(usize, r0) * w.K * 2), w, scr.sums, chunk, splits);
            try rotOut(k, s, scr.sums, w, y.at(@as(usize, r0) * y_stride * 2), chunk, y_stride, splits);
            r0 += chunk;
        }
    }

    /// Fused DenseFFN / Shared-Expert EXL3: X -> W1 -> rot_out+clamped_relu2+rot_in -> W2 -> Y.
    pub fn denseFfn(
        k: anytype,
        s: Stream,
        x: Ref,
        w1: Exl3DenseWeight,
        w2: Exl3DenseWeight,
        y: Ref,
        scr: Exl3ScratchRefs,
        act_rot: Ref,
        rows: u32,
        clamp_scale: f32,
    ) !void {
        if (rows == 0) return;
        try rotIn(k, s, x, w1.suh, scr.x_rot, rows, w1.K, w1.K);
        if (rows <= 16) {
            const sp1 = chooseSplits(w1.N, w1.K);
            try runMatmulSmall(k, s, scr.x_rot, w1, scr.sums, rows, sp1);
            try rotOutRelu2RotIn(k, s, scr.sums, w1, w2.suh, act_rot, rows, sp1, clamp_scale);
            const sp2 = chooseSplits(w2.N, w2.K);
            try runMatmulSmall(k, s, act_rot, w2, scr.sums, rows, sp2);
            try rotOut(k, s, scr.sums, w2, y, rows, w2.N, sp2);
            return;
        }
        if (rows > 48) {
            if (k.cublas) |cb| {
                const m_pad: u32 = (rows + 7) & ~@as(u32, 7);
                try runDequantF16(k, s, w1, scr.deq_w);
                if (cb.gemmF16ToF16(s, scr.x_rot.ptr, scr.deq_w.ptr, scr.sums.ptr, m_pad, w1.N, w1.K)) {
                    try rotOutRelu2RotInF16(k, s, scr.sums, w1.svh, w2.suh, act_rot, rows, w1.N, clamp_scale);
                    try runDequantF16(k, s, w2, scr.deq_w);
                    if (cb.gemmF16ToF16(s, act_rot.ptr, scr.deq_w.ptr, scr.sums.ptr, m_pad, w2.N, w2.K)) {
                        try rotOutF16(k, s, scr.sums, w2.svh, y, rows, w2.N, w2.N);
                        return;
                    }
                }
            }
        }
        // Fallback chunked by 16 rows
        const sp1 = chooseSplits(w1.N, w1.K);
        const sp2 = chooseSplits(w2.N, w2.K);
        var r0: u32 = 0;
        while (r0 < rows) {
            const chunk = @min(@as(u32, 16), rows - r0);
            try runMatmulSmall(k, s, scr.x_rot.at(@as(usize, r0) * w1.K * 2), w1, scr.sums, chunk, sp1);
            try rotOutRelu2RotIn(k, s, scr.sums, w1, w2.suh, act_rot, chunk, sp1, clamp_scale);
            try runMatmulSmall(k, s, act_rot, w2, scr.sums, chunk, sp2);
            try rotOut(k, s, scr.sums, w2, y.at(@as(usize, r0) * w2.N * 2), chunk, w2.N, sp2);
            r0 += chunk;
        }
    }

    /// EP=2 dead-neuron-pruned EXL3 routed experts: produces local partial FP32 `scr.lat_sum[rows, L]`.
    pub fn routedMoeLocal(
        k: anytype,
        s: Stream,
        lat_in: Ref,
        tids: Ref,
        tw: Ref,
        mw: *const Exl3MoeWeight,
        scr: Exl3MoeScratchRefs,
        rows: u32,
        latent: u32,
        experts: u32,
        topk: u32,
        clamp_scale: f32,
    ) !void {
        const pairs = rows * topk;
        const max_i = mw.max_padded_i;
        const ma = kt.Exl3MoeArgs{
            .rows = rows,
            .latent = latent,
            .max_inter = max_i,
            .experts = experts,
            .topk = topk,
            .e_lo = mw.e_lo,
            .e_count = mw.e_count,
            .clamp_scale = clamp_scale,
        };
        const tbl = Ref.fromBuf(mw.table);

        // 1. Rotate lat_in [rows, L] -> FP16 x_rot [rows, L] using shared w1_suh.
        try rotIn(k, s, lat_in, mw.w1_suh, scr.x_rot, rows, latent, latent);

        // 2. Bucket local pairs [e_lo, e_lo + e_count).
        {
            var args = Args{};
            args.add(tids.ptr);
            args.add(scr.buckets.ptr);
            args.add(scr.bpairs.ptr);
            args.add(scr.where.ptr);
            args.add(scr.bcount.ptr);
            args.add(ma);
            try launch(k.xp_exl3_bucket, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, s, &args);
        }

        const is_prefill = (rows > 16);

        // 3. Gather bucket-sorted FP16 x_sorted [local_pairs, L] on prefill only (decode W1 reads X_rot directly via bucket_pairs!).
        if (is_prefill) {
            var args = Args{};
            args.add(scr.x_rot.ptr);
            args.add(scr.bpairs.ptr);
            args.add(scr.bcount.ptr);
            args.add(scr.x_sorted.ptr);
            args.add(ma);
            try launch(k.xp_exl3_gather_x, .{ .grid = .{ .x = (pairs + 3) / 4 }, .block = .{ .x = 128 } }, s, &args);
        }

        const max_bkt: u32 = if (is_prefill)
            @min(mw.e_count + pairs / 64 + 16, pairs)
        else
            @min(mw.e_count, pairs);
        const bits = mw.bits;

        // 4. W1 grouped Tensor Core MMA + FWHT128 -> zero-mask -> clamped_relu2 -> W2 rot_in -> FP16 act_rot:
        //    - Prefill (rows > 16): fused 128-col p64 (bmax=64, 256 threads, 0 duplicate loads, 64 regs = 4 CTAs/SM!).
        //    - Decode (rows <= 16): high-CTA 32-col SK=8 (w1_m4/m8/m16, 240 CTAs = 5 waves!) -> L2-resident act_rot_in!
        if (is_prefill) {
            var args = Args{};
            args.add(scr.x_sorted.ptr);
            args.add(tbl.ptr);
            args.add(scr.buckets.ptr);
            args.add(scr.bcount.ptr);
            args.add(scr.act_rot.ptr);
            args.add(ma);
            const fn_w1 = switch (bits) {
                125 => k.xp_fq2_k2p5_w1_p64,
                25 => k.xp_exl3_k2p5_w1_p64,
                3 => k.xp_exl3_k3_w1_p64,
                35 => k.xp_exl3_k3p5_w1_p64,
                else => k.xp_exl3_w1_p64,
            };
            try launch(fn_w1, .{ .grid = .{ .x = (max_i + 127) >> 7, .y = max_bkt }, .block = .{ .x = 256 } }, s, &args);
        } else {
            {
                var args = Args{};
                args.add(scr.x_rot.ptr);
                args.add(tbl.ptr);
                args.add(scr.buckets.ptr);
                args.add(scr.bpairs.ptr);
                args.add(scr.bcount.ptr);
                args.add(scr.sums.ptr);
                args.add(ma);
                const w1_fn = switch (bits) {
                    125 => if (rows <= 4) k.xp_fq2_k2p5_w1_m4 else if (rows <= 8) k.xp_fq2_k2p5_w1_m8 else k.xp_fq2_k2p5_w1_m16,
                    25 => if (rows <= 4) k.xp_exl3_k2p5_w1_m4 else if (rows <= 8) k.xp_exl3_k2p5_w1_m8 else k.xp_exl3_k2p5_w1_m16,
                    3 => if (rows <= 4) k.xp_exl3_k3_w1_m4 else if (rows <= 8) k.xp_exl3_k3_w1_m8 else k.xp_exl3_k3_w1_m16,
                    35 => if (rows <= 4) k.xp_exl3_k3p5_w1_m4 else if (rows <= 8) k.xp_exl3_k3p5_w1_m8 else k.xp_exl3_k3p5_w1_m16,
                    else => if (rows <= 4) k.xp_exl3_w1_m4 else if (rows <= 8) k.xp_exl3_w1_m8 else k.xp_exl3_w1_m16,
                };
                try launch(w1_fn, .{ .grid = .{ .x = max_i >> 5, .y = max_bkt }, .block = .{ .x = 256 } }, s, &args);
            }
            {
                var args = Args{};
                args.add(scr.sums.ptr);
                args.add(tbl.ptr);
                args.add(tids.ptr);
                args.add(scr.bpairs.ptr);
                args.add(scr.bcount.ptr);
                args.add(scr.act_rot.ptr);
                args.add(ma);
                try launch(if (bits >= 100) k.xp_fq2_act_rot_in else k.xp_exl3_act_rot_in, .{ .grid = .{ .x = ((max_i >> 7) + 3) / 4, .y = pairs }, .block = .{ .x = 128 } }, s, &args);
            }
        }

        // 5. W2 grouped Tensor Core MMA + combine:
        //    - Prefill (rows > 16): fused 128-col p64 (bmax=64, 256 threads) -> xp_out -> vectorized combine_local.
        //    - Decode (rows <= 16): high-CTA 32-col SK=8 (w2_m4 / w2_m8 / w2_m16) -> L2-resident fused w2_out_combine -> lat_sum!
        if (is_prefill) {
            {
                var args = Args{};
                args.add(scr.act_rot.ptr);
                args.add(tbl.ptr);
                args.add(scr.buckets.ptr);
                args.add(scr.bcount.ptr);
                args.add(scr.xp_out.ptr);
                args.add(ma);
                const fn_w2 = switch (bits) {
                    125 => k.xp_fq2_k2p5_w2_p64,
                    25 => k.xp_exl3_k2p5_w2_p64,
                    3 => k.xp_exl3_k3_w2_p64,
                    35 => k.xp_exl3_k3p5_w2_p64,
                    else => k.xp_exl3_w2_p64,
                };
                try launch(fn_w2, .{ .grid = .{ .x = (latent + 127) >> 7, .y = max_bkt }, .block = .{ .x = 256 } }, s, &args);
            }
            {
                var args = Args{};
                args.add(scr.xp_out.ptr);
                args.add(scr.where.ptr);
                args.add(tw.ptr);
                args.add(scr.lat_sum.ptr);
                args.add(rows);
                args.add(latent);
                args.add(topk);
                try launch(k.xp_exl3_combine_local, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, s, &args);
            }
        } else {
            {
                var args = Args{};
                args.add(scr.act_rot.ptr);
                args.add(tbl.ptr);
                args.add(scr.buckets.ptr);
                args.add(scr.bcount.ptr);
                args.add(scr.sums.ptr);
                args.add(ma);
                const w2_fn = switch (bits) {
                    125 => if (rows <= 4) k.xp_fq2_k2p5_w2_m4 else if (rows <= 8) k.xp_fq2_k2p5_w2_m8 else k.xp_fq2_k2p5_w2_m16,
                    25 => if (rows <= 4) k.xp_exl3_k2p5_w2_m4 else if (rows <= 8) k.xp_exl3_k2p5_w2_m8 else k.xp_exl3_k2p5_w2_m16,
                    3 => if (rows <= 4) k.xp_exl3_k3_w2_m4 else if (rows <= 8) k.xp_exl3_k3_w2_m8 else k.xp_exl3_k3_w2_m16,
                    35 => if (rows <= 4) k.xp_exl3_k3p5_w2_m4 else if (rows <= 8) k.xp_exl3_k3p5_w2_m8 else k.xp_exl3_k3p5_w2_m16,
                    else => if (rows <= 4) k.xp_exl3_w2_m4 else if (rows <= 8) k.xp_exl3_w2_m8 else k.xp_exl3_w2_m16,
                };
                try launch(w2_fn, .{ .grid = .{ .x = latent >> 5, .y = max_bkt }, .block = .{ .x = 256 } }, s, &args);
            }
            {
                var args = Args{};
                args.add(scr.sums.ptr);
                args.add(tbl.ptr);
                args.add(tids.ptr);
                args.add(scr.where.ptr);
                args.add(tw.ptr);
                args.add(scr.lat_sum.ptr);
                args.add(ma);
                try launch(if (bits >= 100) k.xp_fq2_w2_out_combine else k.xp_exl3_w2_out_combine, .{ .grid = .{ .x = rows, .y = latent >> 7 }, .block = .{ .x = 32 } }, s, &args);
            }
        }
    }
};
