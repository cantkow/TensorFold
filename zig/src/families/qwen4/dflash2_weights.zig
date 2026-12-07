//! Weight loading, on-the-fly GPU Q8 quantization, and fused Q8 projection/head dispatch for Qwen4 DFlash2.
const std = @import("std");
const cfg = @import("config.zig");
const dc = @import("dflash2_config.zig");
const ck = @import("core").checkpoint;

pub const q8_source: []const u8 = @embedFile("../../../kernels/metal/qwen4/dflash2_q8.metal");

const q_names = [_][:0]const u8{
    "qwen4_df_quant_q8",     "qwen4_df_q8_gemv_r1",   "qwen4_df_q8_gemv_r4",   "qwen4_df_q8_gemv_r8",
    "qwen4_df_q8_ksplit_r1", "qwen4_df_q8_ksplit_r4", "qwen4_df_q8_ksplit_r8", "qwen4_df_q8_gu_silu_r8",
    "qwen4_df_q8_head_topk",
};
const QKernel = enum { quant_q8, q8_r1, q8_r4, q8_r8, q8_ks_r1, q8_ks_r4, q8_ks_r8, q8_gu_silu_r8, q8_head_topk };

const QuantArgs = extern struct { n: u32, k: u32 };
const QArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32, col_off: u32, pad0: u32 };
const HeadTopkArgs = extern struct { rows: u32, n: u32, k: u32, chunks: u32, top: u32, pad0: u32 };

pub fn q8Bytes(n: u64, k: u64) u64 {
    return n * k + n * (k / 64) * 4;
}

pub fn Weights(comptime B: type, comptime M: type) type {
    const Buf = B.Buffer;
    return struct {
        const Self = @This();
        pub const QMat = struct { wq: Buf, sc: Buf };
        pub const Conv = struct { base: Buf, proj: QMat };
        pub const Layer = struct {
            in_norm: Buf,
            post_norm: Buf,
            q_norm: Buf,
            k_norm: Buf,
            q: QMat,
            k: QMat,
            v: QMat,
            o: QMat,
            gate: QMat,
            up: QMat,
            down: QMat,
            attn_conv: Conv,
            mlp_conv: Conv,
        };
        fc: QMat,
        head: QMat,
        hidden_norm: Buf,
        norm: Buf,
        hproj: Buf,
        pred: Buf,
        succ: Buf,
        inv_freq: Buf,
        layers: [dc.max_layers]Layer,
        q_pipes: [q_names.len]M.Pipeline = undefined,
        q_pipes_made: usize = 0,
        allocs: std.ArrayList(Buf) = .empty,

        pub fn load(a: std.mem.Allocator, b: *B, gpu: anytype, model_ck: *ck.Checkpoint, target_head: Buf, c: *const dc.Config, why: *cfg.Problem) !Self {
            var w: Self = .{
                .fc = undefined,
                .head = undefined,
                .hidden_norm = undefined,
                .norm = undefined,
                .hproj = undefined,
                .pred = undefined,
                .succ = undefined,
                .inv_freq = undefined,
                .layers = undefined,
            };
            errdefer w.deinit(a, b);

            {
                const pool = M.objc.Pool.push();
                defer pool.pop();
                const lib = try M.Library.fromSource(b.device, q8_source, .{ .language = M.CompileOptions.mlx().language, .math_functions = .precise });
                defer lib.deinit();
                for (q_names, 0..) |name, i| {
                    w.q_pipes[i] = try M.Pipeline.init(b.device, lib, name, false);
                    w.q_pipes_made += 1;
                }
            }

            var freqs: [dc.head_dim / 2]f32 = undefined;
            for (&freqs, 0..) |*f, i| {
                const exp_val = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(dc.head_dim));
                f.* = @floatCast(1.0 / std.math.pow(f64, c.theta, exp_val));
            }
            w.inv_freq = try b.upload(std.mem.sliceAsBytes(&freqs));
            try w.allocs.append(a, w.inv_freq);

            const h: usize = c.hidden;
            const qw: usize = c.qWidth();
            const kvw: usize = c.kvWidth();
            const ffn: usize = c.intermediate;
            const dyn: usize = c.dynWidth();
            w.hidden_norm = try up(a, b, &w.allocs, model_ck, "hidden_norm.weight", &.{h}, why);
            w.norm = try up(a, b, &w.allocs, model_ck, "norm.weight", &.{h}, why);
            w.hproj = try up(a, b, &w.allocs, model_ck, "candidate_selector.hidden_projection.weight", &.{ c.rank, h }, why);
            w.pred = try up(a, b, &w.allocs, model_ck, "candidate_selector.predecessor_codebook", &.{ c.vocab, c.rank }, why);
            w.succ = try up(a, b, &w.allocs, model_ck, "candidate_selector.successor_codebook", &.{ c.vocab, c.rank }, why);

            var staging: std.ArrayList(Buf) = .empty;
            defer {
                for (staging.items) |x| b.release(x);
                staging.deinit(a);
            }

            const fc_bf16 = try up(a, b, &staging, model_ck, "fc.weight", &.{ h, c.tapWidth() }, why);
            const LayerStage = struct { q: Buf, k: Buf, v: Buf, o: Buf, gate: Buf, up: Buf, down: Buf, ac_p: Buf, mc_p: Buf };
            var l_stage: [dc.max_layers]LayerStage = undefined;
            var nb: [96]u8 = undefined;
            for (0..c.layers) |i| {
                w.layers[i] = .{
                    .in_norm = try upL(a, b, &w.allocs, model_ck, &nb, i, "input_layernorm.weight", &.{h}, why),
                    .post_norm = try upL(a, b, &w.allocs, model_ck, &nb, i, "post_attention_layernorm.weight", &.{h}, why),
                    .q_norm = try upL(a, b, &w.allocs, model_ck, &nb, i, "self_attn.q_norm.weight", &.{c.head_dim}, why),
                    .k_norm = try upL(a, b, &w.allocs, model_ck, &nb, i, "self_attn.k_norm.weight", &.{c.head_dim}, why),
                    .q = undefined,
                    .k = undefined,
                    .v = undefined,
                    .o = undefined,
                    .gate = undefined,
                    .up = undefined,
                    .down = undefined,
                    .attn_conv = .{
                        .base = try upL(a, b, &w.allocs, model_ck, &nb, i, "attention_conv.base_kernel", &.{ 2, c.conv, h }, why),
                        .proj = undefined,
                    },
                    .mlp_conv = .{
                        .base = try upL(a, b, &w.allocs, model_ck, &nb, i, "mlp_conv.base_kernel", &.{ 2, c.conv, h }, why),
                        .proj = undefined,
                    },
                };
                l_stage[i] = .{
                    .q = try upL(a, b, &staging, model_ck, &nb, i, "self_attn.q_proj.weight", &.{ qw, h }, why),
                    .k = try upL(a, b, &staging, model_ck, &nb, i, "self_attn.k_proj.weight", &.{ kvw, h }, why),
                    .v = try upL(a, b, &staging, model_ck, &nb, i, "self_attn.v_proj.weight", &.{ kvw, h }, why),
                    .o = try upL(a, b, &staging, model_ck, &nb, i, "self_attn.o_proj.weight", &.{ h, qw }, why),
                    .gate = try upL(a, b, &staging, model_ck, &nb, i, "mlp.gate_proj.weight", &.{ ffn, h }, why),
                    .up = try upL(a, b, &staging, model_ck, &nb, i, "mlp.up_proj.weight", &.{ ffn, h }, why),
                    .down = try upL(a, b, &staging, model_ck, &nb, i, "mlp.down_proj.weight", &.{ h, ffn }, why),
                    .ac_p = try upL(a, b, &staging, model_ck, &nb, i, "attention_conv.kernel_projection.weight", &.{ dyn, h }, why),
                    .mc_p = try upL(a, b, &staging, model_ck, &nb, i, "mlp_conv.kernel_projection.weight", &.{ dyn, h }, why),
                };
            }

            // Batch GPU Q8 quantization of drafter layers, conv projections, fc, and draft-only lm_head.
            try gpu.begin();
            errdefer gpu.discard();
            const enc = try b.commands.?.encoder();
            const qp8 = w.pipe(.quant_q8);
            w.fc = try quantizeQ8(a, b, enc, qp8, &w.allocs, fc_bf16, c.hidden, c.tapWidth(), why);
            w.head = try quantizeQ8(a, b, enc, qp8, &w.allocs, target_head, c.vocab, c.hidden, why);
            for (0..c.layers) |i| {
                const s = l_stage[i];
                w.layers[i].q = try quantizeQ8(a, b, enc, qp8, &w.allocs, s.q, c.qWidth(), c.hidden, why);
                w.layers[i].k = try quantizeQ8(a, b, enc, qp8, &w.allocs, s.k, c.kvWidth(), c.hidden, why);
                w.layers[i].v = try quantizeQ8(a, b, enc, qp8, &w.allocs, s.v, c.kvWidth(), c.hidden, why);
                w.layers[i].o = try quantizeQ8(a, b, enc, qp8, &w.allocs, s.o, c.hidden, c.qWidth(), why);
                w.layers[i].gate = try quantizeQ8(a, b, enc, qp8, &w.allocs, s.gate, c.intermediate, c.hidden, why);
                w.layers[i].up = try quantizeQ8(a, b, enc, qp8, &w.allocs, s.up, c.intermediate, c.hidden, why);
                w.layers[i].down = try quantizeQ8(a, b, enc, qp8, &w.allocs, s.down, c.hidden, c.intermediate, why);
                w.layers[i].attn_conv.proj = try quantizeQ8(a, b, enc, qp8, &w.allocs, s.ac_p, c.dynWidth(), c.hidden, why);
                w.layers[i].mlp_conv.proj = try quantizeQ8(a, b, enc, qp8, &w.allocs, s.mc_p, c.dynWidth(), c.hidden, why);
            }
            enc.barrier();
            try gpu.submit();
            try b.drain();
            return w;
        }

        pub fn deinit(w: *Self, a: std.mem.Allocator, b: *B) void {
            for (w.allocs.items) |x| b.release(x);
            w.allocs.deinit(a);
            for (w.q_pipes[0..w.q_pipes_made]) |p| p.deinit();
        }

        fn pipe(w: *const Self, k: QKernel) M.Pipeline {
            return w.q_pipes[@backingInt(k)];
        }

        pub fn projectQ8(
            w: *const Self,
            enc: M.ComputeEncoder,
            mat: QMat,
            n: u32,
            k: u32,
            x: Buf,
            x_off: usize,
            y: Buf,
            y_off: usize,
            rows: usize,
            ldy: usize,
            col_off: usize,
            barrier: bool,
        ) void {
            const args: QArgs = .{ .rows = @intCast(rows), .n = n, .k = k, .ldy = @intCast(ldy), .col_off = @intCast(col_off), .pad0 = 0 };
            const use_ks = n <= 512;
            const p = if (use_ks)
                (if (rows == 1) w.pipe(.q8_ks_r1) else if (rows <= 4) w.pipe(.q8_ks_r4) else w.pipe(.q8_ks_r8))
            else
                (if (rows == 1) w.pipe(.q8_r1) else if (rows <= 4) w.pipe(.q8_r4) else w.pipe(.q8_r8));
            enc.setPipeline(p);
            enc.setBuffer(x, x_off, 0);
            enc.setBuffer(mat.wq, 0, 1);
            enc.setBuffer(mat.sc, 0, 2);
            enc.setBuffer(y, y_off, 3);
            enc.setBytes(std.mem.asBytes(&args), 4);
            if (use_ks) {
                enc.dispatchGroups(M.Size.of(n, 1, 1), M.Size.of(128, 1, 1));
            } else if (rows == 1) {
                enc.dispatchGroups(M.Size.of((@as(usize, n) + 7) / 8, 1, 1), M.Size.of(128, 1, 1));
            } else {
                enc.dispatchGroups(M.Size.of((@as(usize, n) + 1) / 2, 1, 1), M.Size.of(64, 1, 1));
            }
            if (barrier) enc.barrier();
        }

        pub fn headTopkQ8(w: *const Self, enc: M.ComputeEncoder, n: u32, k: u32, x: Buf, x_off: usize, vout: Buf, iout: Buf, rows: u32, chunks: u32, top: u32, barrier: bool) void {
            const args: HeadTopkArgs = .{ .rows = rows, .n = n, .k = k, .chunks = chunks, .top = top, .pad0 = 0 };
            enc.setPipeline(w.pipe(.q8_head_topk));
            enc.setBuffer(x, x_off, 0);
            enc.setBuffer(w.head.wq, 0, 1);
            enc.setBuffer(w.head.sc, 0, 2);
            enc.setBuffer(vout, 0, 3);
            enc.setBuffer(iout, 0, 4);
            enc.setBytes(std.mem.asBytes(&args), 5);
            enc.dispatchGroups(M.Size.of(chunks, 1, 1), M.Size.of(256, 1, 1));
            if (barrier) enc.barrier();
        }

        pub fn guSiluQ8(w: *const Self, enc: M.ComputeEncoder, gate: QMat, up_mat: QMat, n: u32, k: u32, x: Buf, act: Buf, rows: usize, barrier: bool) void {
            const args: QArgs = .{ .rows = @intCast(rows), .n = n, .k = k, .ldy = n, .col_off = 0, .pad0 = 0 };
            enc.setPipeline(w.pipe(.q8_gu_silu_r8));
            enc.setBuffer(x, 0, 0);
            enc.setBuffer(gate.wq, 0, 1);
            enc.setBuffer(gate.sc, 0, 2);
            enc.setBuffer(up_mat.wq, 0, 3);
            enc.setBuffer(up_mat.sc, 0, 4);
            enc.setBuffer(act, 0, 5);
            enc.setBytes(std.mem.asBytes(&args), 6);
            enc.dispatchGroups(M.Size.of((@as(usize, n) + 3) / 4, 1, 1), M.Size.of(128, 1, 1));
            if (barrier) enc.barrier();
        }

        fn quantizeQ8(a: std.mem.Allocator, b: *B, enc: M.ComputeEncoder, qp: M.Pipeline, allocs: *std.ArrayList(Buf), src: Buf, n: u32, k: u32, why: *cfg.Problem) !QMat {
            if ((k & 255) != 0) return why.reject("DFlash2 Q8 quantization requires K divisible by 256");
            const wq = try b.allocate(@as(usize, n) * k);
            errdefer b.release(wq);
            try allocs.append(a, wq);
            const sc = try b.allocate(@as(usize, n) * (@as(usize, k) / 64) * 4);
            errdefer b.release(sc);
            try allocs.append(a, sc);
            const args: QuantArgs = .{ .n = n, .k = k };
            enc.setPipeline(qp);
            enc.setBuffer(src, 0, 0);
            enc.setBuffer(wq, 0, 1);
            enc.setBuffer(sc, 0, 2);
            enc.setBytes(std.mem.asBytes(&args), 3);
            enc.dispatchGroups(M.Size.of(k / 64, n, 1), M.Size.of(32, 1, 1));
            return .{ .wq = wq, .sc = sc };
        }

        fn upL(a: std.mem.Allocator, b: *B, allocs: *std.ArrayList(Buf), model_ck: *ck.Checkpoint, tmp: []u8, idx: usize, tail: []const u8, dims: []const usize, why: *cfg.Problem) !Buf {
            const name = try std.fmt.bufPrint(tmp, "layers.{d}.{s}", .{ idx, tail });
            return up(a, b, allocs, model_ck, name, dims, why);
        }

        fn up(a: std.mem.Allocator, b: *B, allocs: *std.ArrayList(Buf), model_ck: *ck.Checkpoint, name: []const u8, dims: []const usize, why: *cfg.Problem) !Buf {
            const t = model_ck.get(name) catch return why.reject(name);
            if (!t.is(.bf16, dims)) return why.reject(name);
            const dev_buf = try b.upload(t.bytes);
            errdefer b.release(dev_buf);
            try allocs.append(a, dev_buf);
            return dev_buf;
        }
    };
}
