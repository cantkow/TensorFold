//! BF16 weight loading and buffer lifetime tracking for Qwen4 external DFlash2 drafters.
const std = @import("std");
const cfg = @import("config.zig");
const dc = @import("dflash2_config.zig");
const ck = @import("core").checkpoint;

pub fn Weights(comptime B: type) type {
    const Buf = B.Buffer;
    return struct {
        const Self = @This();
        pub const Conv = struct { base: Buf, proj: Buf };
        pub const Layer = struct {
            in_norm: Buf,
            post_norm: Buf,
            q_norm: Buf,
            k_norm: Buf,
            q: Buf,
            k: Buf,
            v: Buf,
            o: Buf,
            gate: Buf,
            up: Buf,
            down: Buf,
            attn_conv: Conv,
            mlp_conv: Conv,
        };
        fc: Buf,
        hidden_norm: Buf,
        norm: Buf,
        hproj: Buf,
        pred: Buf,
        succ: Buf,
        inv_freq: Buf,
        layers: [dc.max_layers]Layer,
        allocs: std.ArrayList(Buf) = .empty,

        pub fn load(a: std.mem.Allocator, b: *B, model_ck: *ck.Checkpoint, c: *const dc.Config, why: *cfg.Problem) !Self {
            var allocs: std.ArrayList(Buf) = .empty;
            errdefer {
                for (allocs.items) |x| b.release(x);
                allocs.deinit(a);
            }
            var freqs: [dc.head_dim / 2]f32 = undefined;
            for (&freqs, 0..) |*f, i| {
                const exp_val = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(dc.head_dim));
                f.* = @floatCast(1.0 / std.math.pow(f64, c.theta, exp_val));
            }
            const inv_freq = try b.upload(std.mem.sliceAsBytes(&freqs));
            try allocs.append(a, inv_freq);

            const h: usize = c.hidden;
            const qw: usize = c.qWidth();
            const kvw: usize = c.kvWidth();
            const ffn: usize = c.intermediate;
            const dyn: usize = c.dynWidth();
            var w: Self = .{
                .fc = try up(a, b, &allocs, model_ck, "fc.weight", &.{ h, c.tapWidth() }, why),
                .hidden_norm = try up(a, b, &allocs, model_ck, "hidden_norm.weight", &.{h}, why),
                .norm = try up(a, b, &allocs, model_ck, "norm.weight", &.{h}, why),
                .hproj = try up(a, b, &allocs, model_ck, "candidate_selector.hidden_projection.weight", &.{ c.rank, h }, why),
                .pred = try up(a, b, &allocs, model_ck, "candidate_selector.predecessor_codebook", &.{ c.vocab, c.rank }, why),
                .succ = try up(a, b, &allocs, model_ck, "candidate_selector.successor_codebook", &.{ c.vocab, c.rank }, why),
                .inv_freq = inv_freq,
                .layers = undefined,
                .allocs = allocs,
            };
            var nb: [96]u8 = undefined;
            for (0..c.layers) |i| {
                w.layers[i] = .{
                    .in_norm = try upL(a, b, &w.allocs, model_ck, &nb, i, "input_layernorm.weight", &.{h}, why),
                    .post_norm = try upL(a, b, &w.allocs, model_ck, &nb, i, "post_attention_layernorm.weight", &.{h}, why),
                    .q_norm = try upL(a, b, &w.allocs, model_ck, &nb, i, "self_attn.q_norm.weight", &.{c.head_dim}, why),
                    .k_norm = try upL(a, b, &w.allocs, model_ck, &nb, i, "self_attn.k_norm.weight", &.{c.head_dim}, why),
                    .q = try upL(a, b, &w.allocs, model_ck, &nb, i, "self_attn.q_proj.weight", &.{ qw, h }, why),
                    .k = try upL(a, b, &w.allocs, model_ck, &nb, i, "self_attn.k_proj.weight", &.{ kvw, h }, why),
                    .v = try upL(a, b, &w.allocs, model_ck, &nb, i, "self_attn.v_proj.weight", &.{ kvw, h }, why),
                    .o = try upL(a, b, &w.allocs, model_ck, &nb, i, "self_attn.o_proj.weight", &.{ h, qw }, why),
                    .gate = try upL(a, b, &w.allocs, model_ck, &nb, i, "mlp.gate_proj.weight", &.{ ffn, h }, why),
                    .up = try upL(a, b, &w.allocs, model_ck, &nb, i, "mlp.up_proj.weight", &.{ ffn, h }, why),
                    .down = try upL(a, b, &w.allocs, model_ck, &nb, i, "mlp.down_proj.weight", &.{ h, ffn }, why),
                    .attn_conv = .{
                        .base = try upL(a, b, &w.allocs, model_ck, &nb, i, "attention_conv.base_kernel", &.{ 2, c.conv, h }, why),
                        .proj = try upL(a, b, &w.allocs, model_ck, &nb, i, "attention_conv.kernel_projection.weight", &.{ dyn, h }, why),
                    },
                    .mlp_conv = .{
                        .base = try upL(a, b, &w.allocs, model_ck, &nb, i, "mlp_conv.base_kernel", &.{ 2, c.conv, h }, why),
                        .proj = try upL(a, b, &w.allocs, model_ck, &nb, i, "mlp_conv.kernel_projection.weight", &.{ dyn, h }, why),
                    },
                };
            }
            return w;
        }

        pub fn deinit(w: *Self, a: std.mem.Allocator, b: *B) void {
            for (w.allocs.items) |x| b.release(x);
            w.allocs.deinit(a);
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
