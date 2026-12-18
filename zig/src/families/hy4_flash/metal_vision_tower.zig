//! Native Metal SigLIP2 vision tower weight loader and encoder for Hy4-flash.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const exl3_weights = @import("exl3_weights.zig");
const exl3_metal = @import("exl3_metal.zig");
const vis = @import("metal_vision.zig");

const vcfg = vis.vcfg;
const Config = vis.Config;
const Grid = vis.Grid;
const Ref = vis.Ref;
const Kernels = vis.Kernels;
const max_depth = vis.max_depth;
const RowArgs = vis.RowArgs;
const QkvArgs = vis.QkvArgs;
const AttnArgs = vis.AttnArgs;
const GridArgs = vis.GridArgs;
const GemmArgs = vis.GemmArgs;

const Block = struct {
    norm1_w: mtl.Buffer,
    norm1_b: mtl.Buffer,
    qkv_w: mtl.Buffer, // bf16 [3 * h, h]
    qkv_b: mtl.Buffer, // bf16 [3 * h]
    proj_w: mtl.Buffer, // bf16 [h, h]
    proj_b: mtl.Buffer, // bf16 [h]
    norm2_w: mtl.Buffer,
    norm2_b: mtl.Buffer,
    fc1_w: mtl.Buffer, // bf16 [inter_pad, h]
    fc1_b: mtl.Buffer, // bf16 [inter_pad]
    fc2_w: mtl.Buffer, // bf16 [h, inter_pad]
    fc2_b: mtl.Buffer, // bf16 [h]
};

const Scratch = struct {
    cap: usize = 0,
    px: mtl.Buffer = undefined,
    idx: mtl.Buffer = undefined,
    wts: mtl.Buffer = undefined,
    x: mtl.Buffer = undefined,
    h_norm: mtl.Buffer = undefined,
    acc: mtl.Buffer = undefined,
    q: mtl.Buffer = undefined,
    k: mtl.Buffer = undefined,
    v: mtl.Buffer = undefined,
    att: mtl.Buffer = undefined,
    mid: mtl.Buffer = undefined,

    fn ensure(s: *Scratch, device: mtl.Device, c: Config, inter_pad: usize, n: usize) !void {
        if (n <= s.cap) return;
        // Explicit `: usize` types avoid a Zig 0.17.0 ReleaseFast narrowing bug on inferred `@min` with `cap * 4 * 4`.
        const cap: usize = std.math.clamp(std.mem.alignForward(usize, n, 256), @as(usize, 256), @as(usize, vcfg.max_patches));
        const h: usize = c.hidden;
        const m: usize = c.mergedWidth();
        const m4: usize = cap / 4;
        const px_bytes: usize = cap * @as(usize, vcfg.patch_width * 2);
        const tap_bytes: usize = cap * @sizeOf([4]i32);
        const hidden_bytes: usize = cap * h * @sizeOf(u16);
        const acc_elems: usize = @max(cap * @max(@as(usize, 3) * h, inter_pad), m4 * m);
        const att_elems: usize = @max(cap * h, m4 * c.out_hidden);
        const mid_elems: usize = @max(cap * inter_pad, m4 * m);
        const sh = mtl.ResourceOptions.shared;
        const pr = mtl.ResourceOptions.private;
        var next: Scratch = .{ .cap = cap };
        next.px = try device.buffer(px_bytes, sh);
        errdefer next.px.deinit();
        next.idx = try device.buffer(tap_bytes, sh);
        errdefer next.idx.deinit();
        next.wts = try device.buffer(tap_bytes, sh);
        errdefer next.wts.deinit();
        if (next.idx.length() < tap_bytes or next.wts.length() < tap_bytes) return error.NoBuffer;
        next.x = try device.buffer(hidden_bytes, pr);
        errdefer next.x.deinit();
        next.h_norm = try device.buffer(hidden_bytes, pr);
        errdefer next.h_norm.deinit();
        next.acc = try device.buffer(acc_elems * @sizeOf(f32), pr);
        errdefer next.acc.deinit();
        next.q = try device.buffer(hidden_bytes, pr);
        errdefer next.q.deinit();
        next.k = try device.buffer(hidden_bytes, pr);
        errdefer next.k.deinit();
        next.v = try device.buffer(hidden_bytes, pr);
        errdefer next.v.deinit();
        next.att = try device.buffer(att_elems * @sizeOf(u16), pr);
        errdefer next.att.deinit();
        next.mid = try device.buffer(mid_elems * @sizeOf(u16), pr);
        s.deinit();
        s.* = next;
    }

    fn deinit(s: *Scratch) void {
        if (s.cap == 0) return;
        for ([_]mtl.Buffer{ s.px, s.idx, s.wts, s.x, s.h_norm, s.acc, s.q, s.k, s.v, s.att, s.mid }) |b| b.deinit();
        s.cap = 0;
    }
};

pub const Tower = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    c: Config,
    inter_pad: usize,
    k: Kernels,
    owned: std.ArrayList(mtl.Buffer) = .empty,
    scratch: Scratch = .{},
    patch_w: mtl.Buffer = undefined,
    patch_b: mtl.Buffer = undefined,
    pos: mtl.Buffer = undefined, // bf16 [16385, 1152] (row 0 = unused CLS)
    blocks: [max_depth]Block = undefined,
    perceive_norm_w: mtl.Buffer = undefined,
    proj0_w: mtl.Buffer = undefined, // bf16 [4608, 4608] (permuted [out, kh, kw, C])
    proj0_b: mtl.Buffer = undefined,
    proj2_w: mtl.Buffer = undefined, // bf16 [3072, 4608]
    proj2_b: mtl.Buffer = undefined,
    image_newline: mtl.Buffer = undefined, // bf16 [3072]

    fn allocWeight(t: *Tower, bytes: usize) !mtl.Buffer {
        const buf = try t.device.buffer(bytes, mtl.ResourceOptions.shared);
        errdefer buf.deinit();
        try t.owned.append(t.gpa, buf);
        return buf;
    }

    fn uploadBf16(t: *Tower, bytes: []const u8) !mtl.Buffer {
        const buf = try t.allocWeight(bytes.len);
        @memcpy(buf.contents()[0..bytes.len], bytes);
        return buf;
    }

    fn uploadTensorBf16(t: *Tower, ck: *core.Checkpoint, name: []const u8, shape: []const usize) !mtl.Buffer {
        const wt = try ck.get(name);
        if (wt.rank != shape.len) return error.BadVisionTensorShape;
        for (shape, 0..) |dim, i| if (wt.shape[i] != dim) return error.BadVisionTensorShape;
        if (wt.dtype == .bf16) return t.uploadBf16(wt.bytes);
        const bf = try exl3_metal.asBf16(t.gpa, wt);
        defer t.gpa.free(bf);
        return t.uploadBf16(bf);
    }

    fn loadBiasInto(t: *Tower, ck: *core.Checkpoint, name: []const u8, logical: usize, padded: usize, dst: mtl.Buffer, dst_off: usize) !void {
        const bt = try ck.get(name);
        if (bt.rank != 1 or (bt.shape[0] != logical and bt.shape[0] != padded)) return error.BadVisionTensorShape;
        const bf = try exl3_metal.asBf16(t.gpa, bt);
        defer t.gpa.free(bf);
        const out = dst.contents()[dst_off..][0 .. padded * 2];
        @memset(out, 0);
        @memcpy(out[0..bf.len], bf);
    }

    fn loadLinearInto(
        t: *Tower,
        ck: *core.Checkpoint,
        xk: ?*const exl3_metal.Kernels,
        prefix: []const u8,
        k_logical: usize,
        k_pad: usize,
        n_logical: usize,
        n_pad: usize,
        dst: mtl.Buffer,
        dst_off: usize,
    ) !void {
        if (exl3_weights.hasLinear(ck, prefix)) {
            const p = try exl3_weights.readLinearAllowBias(ck, prefix, k_pad, n_logical);
            if (p.geometry.n() != n_pad) return error.BadVisionTensorShape;
            if (xk) |ek| {
                if (try ek.tryDequantizeBf16(t.device, t.queue, p, dst, dst_off)) return;
            }
            const bf = try exl3_weights.dequantizeBf16RowMajor(t.gpa, p, n_pad);
            defer t.gpa.free(bf);
            @memcpy(dst.contents()[dst_off..][0 .. bf.len * 2], std.mem.sliceAsBytes(bf));
            return;
        }
        var nb: [192]u8 = undefined;
        const wname = try std.fmt.bufPrint(&nb, "{s}.weight", .{prefix});
        const wt = try ck.get(wname);
        if (wt.rank != 2 or wt.shape[0] != n_logical or wt.shape[1] != k_logical) return error.BadVisionTensorShape;
        const bf = try exl3_metal.asBf16(t.gpa, wt);
        defer t.gpa.free(bf);
        const out = dst.contents()[dst_off..][0 .. n_pad * k_pad * 2];
        @memset(out, 0);
        for (0..n_logical) |r| {
            @memcpy(out[r * k_pad * 2 ..][0 .. k_logical * 2], bf[r * k_logical * 2 ..][0 .. k_logical * 2]);
        }
    }

    pub fn load(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, dir: []const u8, c: Config, xk: ?*const exl3_metal.Kernels) !Tower {
        const t0 = mtl.clock.seconds();
        var k = try Kernels.load(device);
        errdefer k.deinit();
        var t: Tower = .{
            .gpa = gpa,
            .device = device,
            .queue = queue,
            .c = c,
            .inter_pad = std.mem.alignForward(usize, c.intermediate, 128),
            .k = k,
        };
        errdefer t.deinitWeights();

        var ck = try core.Checkpoint.openModelPrefix(gpa, io, dir, "vit.");
        defer ck.close();
        if (!ck.has("vit.embeddings.patch_embedding.weight")) return error.NoHy4Vision;

        const h = c.hidden;
        const inter = c.intermediate;
        const ip = t.inter_pad;
        const m = c.mergedWidth();
        const out_h = c.out_hidden;

        t.patch_w = try t.uploadTensorBf16(&ck, "vit.embeddings.patch_embedding.weight", &.{ h, 3, 16, 16 });
        t.patch_b = try t.uploadTensorBf16(&ck, "vit.embeddings.patch_embedding.bias", &.{h});
        t.pos = try t.uploadTensorBf16(&ck, "vit.embeddings.position_embedding.weight", &.{ vcfg.num_positions, h });

        for (0..c.depth) |i| {
            var nb: [192]u8 = undefined;
            const b = &t.blocks[i];
            b.norm1_w = try t.uploadTensorBf16(&ck, try std.fmt.bufPrint(&nb, "vit.layers.{d}.input_layernorm.weight", .{i}), &.{h});
            b.norm1_b = try t.uploadTensorBf16(&ck, try std.fmt.bufPrint(&nb, "vit.layers.{d}.input_layernorm.bias", .{i}), &.{h});
            b.qkv_w = try t.allocWeight(3 * h * h * 2);
            b.qkv_b = try t.allocWeight(3 * h * 2);
            inline for (.{ "q_proj", "k_proj", "v_proj" }, 0..) |pn, pi| {
                const pref = try std.fmt.bufPrint(&nb, "vit.layers.{d}.self_attn.{s}", .{ i, pn });
                try t.loadLinearInto(&ck, xk, pref, h, h, h, h, b.qkv_w, pi * h * h * 2);
                const bname = try std.fmt.bufPrint(&nb, "vit.layers.{d}.self_attn.{s}.bias", .{ i, pn });
                try t.loadBiasInto(&ck, bname, h, h, b.qkv_b, pi * h * 2);
            }
            b.proj_w = try t.allocWeight(h * h * 2);
            try t.loadLinearInto(&ck, xk, try std.fmt.bufPrint(&nb, "vit.layers.{d}.self_attn.o_proj", .{i}), h, h, h, h, b.proj_w, 0);
            b.proj_b = try t.uploadTensorBf16(&ck, try std.fmt.bufPrint(&nb, "vit.layers.{d}.self_attn.o_proj.bias", .{i}), &.{h});
            b.norm2_w = try t.uploadTensorBf16(&ck, try std.fmt.bufPrint(&nb, "vit.layers.{d}.post_attention_layernorm.weight", .{i}), &.{h});
            b.norm2_b = try t.uploadTensorBf16(&ck, try std.fmt.bufPrint(&nb, "vit.layers.{d}.post_attention_layernorm.bias", .{i}), &.{h});
            b.fc1_w = try t.allocWeight(ip * h * 2);
            try t.loadLinearInto(&ck, xk, try std.fmt.bufPrint(&nb, "vit.layers.{d}.mlp.dense_h_to_4h", .{i}), h, h, inter, ip, b.fc1_w, 0);
            b.fc1_b = try t.allocWeight(ip * 2);
            try t.loadBiasInto(&ck, try std.fmt.bufPrint(&nb, "vit.layers.{d}.mlp.dense_h_to_4h.bias", .{i}), inter, ip, b.fc1_b, 0);
            b.fc2_w = try t.allocWeight(h * ip * 2);
            try t.loadLinearInto(&ck, xk, try std.fmt.bufPrint(&nb, "vit.layers.{d}.mlp.dense_4h_to_h", .{i}), inter, ip, h, h, b.fc2_w, 0);
            b.fc2_b = try t.uploadTensorBf16(&ck, try std.fmt.bufPrint(&nb, "vit.layers.{d}.mlp.dense_4h_to_h.bias", .{i}), &.{h});
        }

        t.perceive_norm_w = try t.uploadTensorBf16(&ck, "vit.perceive.norm.weight", &.{h});
        const p0_t = try ck.get("vit.perceive.proj.0.weight");
        if (p0_t.rank != 4 or p0_t.shape[0] != m or p0_t.shape[1] != h or p0_t.shape[2] != 2 or p0_t.shape[3] != 2) return error.BadVisionTensorShape;
        const p0_bf = try exl3_metal.asBf16(gpa, p0_t);
        defer gpa.free(p0_bf);
        t.proj0_w = try t.allocWeight(m * m * 2);
        const p0_dst = t.proj0_w.slice(u16, m * m);
        const p0_src: []align(1) const u16 = std.mem.bytesAsSlice(u16, p0_bf);
        // Permute [out=4608, C=1152, kh=2, kw=2] -> [out=4608, kh=2, kw=2, C=1152] to match hy4_vit_merge_gather.
        for (0..m) |oc| for (0..h) |ic| for (0..4) |sub| {
            p0_dst[oc * m + sub * h + ic] = p0_src[(oc * h + ic) * 4 + sub];
        };
        t.proj0_b = try t.uploadTensorBf16(&ck, "vit.perceive.proj.0.bias", &.{m});
        t.proj2_w = try t.uploadTensorBf16(&ck, "vit.perceive.proj.2.weight", &.{ out_h, m, 1, 1 });
        t.proj2_b = try t.uploadTensorBf16(&ck, "vit.perceive.proj.2.bias", &.{out_h});
        t.image_newline = try t.uploadTensorBf16(&ck, "vit.perceive.image_newline", &.{out_h});
        if (ck.unused() != 0) return error.UnusedVisionTensors;

        var total_bytes: u64 = 0;
        for (t.owned.items) |buf| total_bytes += buf.length();
        std.log.info("hy4: loaded SigLIP2 vision tower ({d} layers, {d:.1} MiB BF16 in {d:.0} ms)", .{ c.depth, @as(f64, @floatFromInt(total_bytes)) / (1 << 20), (mtl.clock.seconds() - t0) * 1000.0 });
        return t;
    }

    fn deinitWeights(t: *Tower) void {
        t.scratch.deinit();
        for (t.owned.items) |buf| buf.deinit();
        t.owned.deinit(t.gpa);
    }

    pub fn deinit(t: *Tower) void {
        t.deinitWeights();
        t.k.deinit();
    }

    fn gemmF32(t: *const Tower, xk: ?*const exl3_metal.Kernels, e: mtl.ComputeEncoder, x: Ref, w: mtl.Buffer, y: Ref, m_rows: usize, n_cols: usize, k_cols: usize) void {
        if (xk) |ek| {
            if (ek.encodeBfGemmF32NoBarrier(e, x, w, y, @intCast(m_rows), @intCast(n_cols), @intCast(k_cols))) return;
        }
        e.setPipeline(t.k.gemm_f32);
        e.setBuffer(x.buffer, x.offset, 0);
        e.setBuffer(w, 0, 1);
        e.setBuffer(y.buffer, y.offset, 2);
        e.setValue(GemmArgs{ .m = @intCast(m_rows), .n = @intCast(n_cols), .k = @intCast(k_cols) }, 3);
        e.dispatchGroups(mtl.Size.of((n_cols + 15) / 16, (m_rows + 15) / 16, 1), mtl.Size.of(16, 16, 1));
    }

    /// Encodes `grids` (`pixels` flat across images) into `out` at `out_offset` (`bf16 [sum((gh/2)*(gw/2+1)), 3072]`).
    pub fn encode(t: *Tower, xk: ?*const exl3_metal.Kernels, pixels: []const f32, grids: []const Grid, out: mtl.Buffer, out_offset: usize) !void {
        var n: usize = 0;
        for (grids) |g| {
            if (g.h == 0 or g.w == 0 or g.h % vcfg.merge != 0 or g.w % vcfg.merge != 0) return error.BadImageGrid;
            n += @as(usize, g.h) * g.w;
        }
        if (n == 0 or n > vcfg.max_patches or pixels.len != n * vcfg.patch_width) return error.BadImagePatches;

        const c = t.c;
        const h = c.hidden;
        const heads = c.heads;
        const hd = c.headDim();
        const ip = t.inter_pad;
        const m = c.mergedWidth();
        const out_h = c.out_hidden;

        try t.scratch.ensure(t.device, c, ip, n);
        const s = &t.scratch;

        const px16 = s.px.slice(u16, n * vcfg.patch_width);
        for (px16, pixels) |*dst, v| dst.* = core.quant.convert.bf16(v);
        const idx = s.idx.slice(i32, n * 4);
        const wts = s.wts.slice(f32, n * 4);
        var p_off: usize = 0;
        for (grids) |g| {
            const len = @as(usize, g.h) * g.w;
            vcfg.positions(g.h, g.w, idx[p_off * 4 ..][0 .. len * 4], wts[p_off * 4 ..][0 .. len * 4]);
            p_off += len;
        }

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = t.queue.commandBuffer();
        const e = cb.compute(.serial);

        const r_px: Ref = .{ .buffer = s.px };
        const r_hn: Ref = .{ .buffer = s.h_norm };
        const r_acc: Ref = .{ .buffer = s.acc };
        const r_att: Ref = .{ .buffer = s.att };
        const r_mid: Ref = .{ .buffer = s.mid };

        // Patch embedding + 128x128 bilinear position embedding (skip row 0 CLS).
        t.gemmF32(xk, e, r_px, t.patch_w, r_acc, n, h, vcfg.patch_width);
        e.setPipeline(t.k.embed);
        e.setBuffer(s.acc, 0, 0);
        e.setBuffer(t.patch_b, 0, 1);
        e.setBuffer(t.pos, h * 2, 2);
        e.setBuffer(s.idx, 0, 3);
        e.setBuffer(s.wts, 0, 4);
        e.setBuffer(s.x, 0, 5);
        e.setValue(RowArgs{ .rows = @intCast(n), .d = @intCast(h) }, 6);
        e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(256, 1, 1));

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        for (t.blocks[0..c.depth]) |b| {
            // LayerNorm 1
            e.setPipeline(t.k.layernorm);
            e.setBuffer(s.x, 0, 0);
            e.setBuffer(b.norm1_w, 0, 1);
            e.setBuffer(b.norm1_b, 0, 2);
            e.setBuffer(s.h_norm, 0, 3);
            e.setValue(RowArgs{ .rows = @intCast(n), .d = @intCast(h), .eps = c.eps }, 4);
            e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(256, 1, 1));

            // QKV projection + bias + transpose
            t.gemmF32(xk, e, r_hn, b.qkv_w, r_acc, n, 3 * h, h);
            e.setPipeline(t.k.qkv);
            e.setBuffer(s.acc, 0, 0);
            e.setBuffer(b.qkv_b, 0, 1);
            e.setBuffer(s.q, 0, 2);
            e.setBuffer(s.k, 0, 3);
            e.setBuffer(s.v, 0, 4);
            e.setValue(QkvArgs{ .rows = @intCast(n), .heads = @intCast(heads), .hd = @intCast(hd) }, 5);
            e.dispatchGroups(mtl.Size.of(n, heads, 1), mtl.Size.of(128, 1, 1));

            // Bidirectional per-image attention (hd = 72)
            var s0: usize = 0;
            for (grids) |g| {
                const len = @as(usize, g.h) * g.w;
                e.setPipeline(t.k.attention72);
                e.setBuffer(s.q, 0, 0);
                e.setBuffer(s.k, 0, 1);
                e.setBuffer(s.v, 0, 2);
                e.setBuffer(s.att, 0, 3);
                e.setValue(AttnArgs{ .rows = @intCast(n), .heads = @intCast(heads), .s0 = @intCast(s0), .n = @intCast(len), .scale = scale }, 4);
                e.dispatchGroups(mtl.Size.of((len + 63) / 64, heads, 1), mtl.Size.of(64, 1, 1));
                s0 += len;
            }

            // Output projection + bias + residual
            t.gemmF32(xk, e, r_att, b.proj_w, r_acc, n, h, h);
            e.setPipeline(t.k.bias_residual);
            e.setBuffer(s.acc, 0, 0);
            e.setBuffer(b.proj_b, 0, 1);
            e.setBuffer(s.x, 0, 2);
            e.setValue(RowArgs{ .rows = @intCast(n), .d = @intCast(h) }, 3);
            e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(256, 1, 1));

            // LayerNorm 2
            e.setPipeline(t.k.layernorm);
            e.setBuffer(s.x, 0, 0);
            e.setBuffer(b.norm2_w, 0, 1);
            e.setBuffer(b.norm2_b, 0, 2);
            e.setBuffer(s.h_norm, 0, 3);
            e.setValue(RowArgs{ .rows = @intCast(n), .d = @intCast(h), .eps = c.eps }, 4);
            e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(256, 1, 1));

            // MLP fc1 + bias + exact GELU (zeroing padded tail [c.intermediate, inter_pad))
            t.gemmF32(xk, e, r_hn, b.fc1_w, r_acc, n, ip, h);
            e.setPipeline(t.k.bias_gelu);
            e.setBuffer(s.acc, 0, 0);
            e.setBuffer(b.fc1_b, 0, 1);
            e.setBuffer(s.mid, 0, 2);
            e.setValue(RowArgs{ .rows = @intCast(n), .d = @intCast(ip), .extra = @intCast(c.intermediate) }, 3);
            e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(256, 1, 1));

            // MLP fc2 + bias + residual
            t.gemmF32(xk, e, r_mid, b.fc2_w, r_acc, n, h, ip);
            e.setPipeline(t.k.bias_residual);
            e.setBuffer(s.acc, 0, 0);
            e.setBuffer(b.fc2_b, 0, 1);
            e.setBuffer(s.x, 0, 2);
            e.setValue(RowArgs{ .rows = @intCast(n), .d = @intCast(h) }, 3);
            e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(256, 1, 1));
        }

        // Per-image PatchMerger: rounded RMSNorm -> 2x2 merge -> proj0 + GELU -> proj2 -> append image_newline.
        var patch_at: usize = 0;
        var out_tok_at: usize = 0;
        for (grids) |g| {
            const len = @as(usize, g.h) * g.w;
            const mh: usize = g.h / vcfg.merge;
            const mw: usize = g.w / vcfg.merge;
            const m4 = mh * mw;

            e.setPipeline(t.k.rmsnorm);
            e.setBuffer(s.x, patch_at * h * 2, 0);
            e.setBuffer(t.perceive_norm_w, 0, 1);
            e.setBuffer(s.h_norm, 0, 2);
            e.setValue(RowArgs{ .rows = @intCast(len), .d = @intCast(h), .eps = c.eps }, 3);
            e.dispatchGroups(mtl.Size.of(len, 1, 1), mtl.Size.of(256, 1, 1));

            const d_u4 = h / 8;
            e.setPipeline(t.k.merge_gather);
            e.setBuffer(s.h_norm, 0, 0);
            e.setBuffer(s.mid, 0, 1);
            e.setValue(GridArgs{ .a = g.h, .b = g.w, .c = @intCast(d_u4) }, 2);
            e.dispatchThreads(mtl.Size.of(m4 * 4 * d_u4, 1, 1), mtl.Size.of(256, 1, 1));

            t.gemmF32(xk, e, r_mid, t.proj0_w, r_acc, m4, m, m);
            e.setPipeline(t.k.bias_gelu);
            e.setBuffer(s.acc, 0, 0);
            e.setBuffer(t.proj0_b, 0, 1);
            e.setBuffer(s.mid, 0, 2);
            e.setValue(RowArgs{ .rows = @intCast(m4), .d = @intCast(m), .extra = @intCast(m) }, 3);
            e.dispatchGroups(mtl.Size.of(m4, 1, 1), mtl.Size.of(256, 1, 1));

            t.gemmF32(xk, e, r_mid, t.proj2_w, r_acc, m4, out_h, m);
            e.setPipeline(t.k.bias_cast);
            e.setBuffer(s.acc, 0, 0);
            e.setBuffer(t.proj2_b, 0, 1);
            e.setBuffer(s.att, 0, 2);
            e.setValue(RowArgs{ .rows = @intCast(m4), .d = @intCast(out_h) }, 3);
            e.dispatchGroups(mtl.Size.of(m4, 1, 1), mtl.Size.of(256, 1, 1));

            const out_u4 = out_h / 8;
            e.setPipeline(t.k.append_newline);
            e.setBuffer(s.att, 0, 0);
            e.setBuffer(t.image_newline, 0, 1);
            e.setBuffer(out, out_offset + out_tok_at * out_h * 2, 2);
            e.setValue(GridArgs{ .a = @intCast(mh), .b = @intCast(mw), .c = @intCast(out_u4) }, 3);
            e.dispatchThreads(mtl.Size.of(mh * (mw + 1) * out_u4, 1, 1), mtl.Size.of(256, 1, 1));

            patch_at += len;
            out_tok_at += mh * (mw + 1);
        }

        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |why| {
            std.log.err("hy4: vision encode failed: {s}", .{why});
            return error.Hy4GpuFailed;
        }
    }
};
