//! Native Metal AutoencoderKLFlux2 2D VAE Decoder & Encoder for Ideogram 4.6 dev (NHWC BF16 + tiled Mid-Attn).
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const mk = @import("metal_kernels.zig");
const mvk = @import("metal_vae_kernels.zig");
const vconst = @import("vae_constants.zig");

pub const latent_shift = vconst.latent_shift;
pub const latent_scale = vconst.latent_scale;

const NormWeight = struct { w: mtl.Buffer, b: mtl.Buffer };
const ConvWeight = struct { w: mtl.Buffer, b: mtl.Buffer, c_out: usize, c_in: usize };

const ResBlock = struct {
    norm1: NormWeight,
    conv1: ConvWeight,
    norm2: NormWeight,
    conv2: ConvWeight,
    shortcut: ?ConvWeight,
};

const AttnBlock = struct {
    norm: NormWeight,
    to_q: ConvWeight,
    to_k: ConvWeight,
    to_v: ConvWeight,
    to_out: ConvWeight,
};

const UpBlock = struct { resnets: [3]ResBlock, upsample: ?ConvWeight };
const DownBlock = struct { resnets: [2]ResBlock, downsample: ?ConvWeight };

fn freeOptBuf(slot: *?mtl.Buffer) void {
    if (slot.*) |b| {
        b.deinit();
        slot.* = null;
    }
}

pub const Vae = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const mk.Kernels,
    vk: mvk.VaeKernels,
    buffers: std.ArrayList(mtl.Buffer) = .empty,
    bytes: u64 = 0,

    shift_dev: mtl.Buffer = undefined,
    scale_dev: mtl.Buffer = undefined,

    post_quant_conv: ConvWeight = undefined,
    dec_conv_in: ConvWeight = undefined,
    dec_mid_res0: ResBlock = undefined,
    dec_mid_attn: AttnBlock = undefined,
    dec_mid_res1: ResBlock = undefined,
    dec_up: [4]UpBlock = undefined,
    dec_norm_out: NormWeight = undefined,
    dec_conv_out: ConvWeight = undefined,

    quant_conv: ConvWeight = undefined,
    enc_conv_in: ConvWeight = undefined,
    enc_down: [4]DownBlock = undefined,
    enc_mid_res0: ResBlock = undefined,
    enc_mid_attn: AttnBlock = undefined,
    enc_mid_res1: ResBlock = undefined,
    enc_norm_out: NormWeight = undefined,
    enc_conv_out: ConvWeight = undefined,

    col_buf: mtl.Buffer = undefined,
    stats_buf: mtl.Buffer = undefined,
    max_work_bytes: usize = 0,
    max_pix_cap: usize = 0,
    buf_a: ?mtl.Buffer = null,
    buf_b: ?mtl.Buffer = null,
    buf_norm: ?mtl.Buffer = null,
    buf_res: ?mtl.Buffer = null,
    io_u8_dev: ?mtl.Buffer = null,
    lat_f32_dev: ?mtl.Buffer = null,

    const col_buf_bytes: usize = 256 << 20;
    const stats_buf_bytes: usize = (32 * mvk.gn_max_stripes * 2 + 32) * 4;

    fn uploadOwned(v: *Vae, bytes: []const u8) !mtl.Buffer {
        const b = try v.device.buffer(bytes.len, mtl.ResourceOptions.shared);
        errdefer b.deinit();
        @memcpy(b.contents()[0..bytes.len], bytes);
        try v.buffers.append(v.gpa, b);
        v.bytes += bytes.len;
        return b;
    }

    fn takeRaw(v: *Vae, ck: *core.Checkpoint, name: []const u8) !mtl.Buffer {
        const t = try ck.get(name);
        if (t.dtype != .bf16) return error.UnexpectedTensor;
        return v.uploadOwned(t.bytes);
    }

    fn takeNorm(v: *Vae, ck: *core.Checkpoint, prefix: []const u8) !NormWeight {
        var b0: [160]u8 = undefined;
        var b1: [160]u8 = undefined;
        return .{
            .w = try v.takeRaw(ck, try std.fmt.bufPrint(&b0, "{s}.weight", .{prefix})),
            .b = try v.takeRaw(ck, try std.fmt.bufPrint(&b1, "{s}.bias", .{prefix})),
        };
    }

    fn takeConv3x3(v: *Vae, ck: *core.Checkpoint, w_name: []const u8, b_name: []const u8, c_out: usize, c_in: usize) !ConvWeight {
        const tw = try ck.get(w_name);
        const tb = try ck.get(b_name);
        const expected = c_out * c_in * 9;
        if (tw.dtype != .bf16 or tb.dtype != .bf16 or tw.bytes.len != expected * 2 or tb.bytes.len != c_out * 2) {
            std.log.err("ideogram46 metal vae conv3x3 {s} shape mismatch", .{w_name});
            return error.UnexpectedTensor;
        }
        const src: []align(1) const u16 = @alignCast(std.mem.bytesAsSlice(u16, tw.bytes));
        const tmp = try v.gpa.alloc(u16, expected);
        defer v.gpa.free(tmp);
        for (0..c_out) |co| {
            for (0..c_in) |ci| {
                for (0..9) |tap| {
                    tmp[(co * 9 + tap) * c_in + ci] = src[(co * c_in + ci) * 9 + tap];
                }
            }
        }
        return .{
            .w = try v.uploadOwned(std.mem.sliceAsBytes(tmp)),
            .b = try v.takeRaw(ck, b_name),
            .c_out = c_out,
            .c_in = c_in,
        };
    }

    fn takeConv1x1(v: *Vae, ck: *core.Checkpoint, w_name: []const u8, b_name: []const u8, c_out: usize, c_in: usize) !ConvWeight {
        const tw = try ck.get(w_name);
        const tb = try ck.get(b_name);
        if (tw.dtype != .bf16 or tb.dtype != .bf16 or tw.bytes.len != c_out * c_in * 2 or tb.bytes.len != c_out * 2) {
            std.log.err("ideogram46 metal vae conv1x1 {s} shape mismatch", .{w_name});
            return error.UnexpectedTensor;
        }
        return .{ .w = try v.takeRaw(ck, w_name), .b = try v.takeRaw(ck, b_name), .c_out = c_out, .c_in = c_in };
    }

    fn loadResBlock(v: *Vae, ck: *core.Checkpoint, prefix: []const u8, c_in: usize, c_out: usize) !ResBlock {
        var p: [160]u8 = undefined;
        var b0: [160]u8 = undefined;
        var b1: [160]u8 = undefined;
        return .{
            .norm1 = try v.takeNorm(ck, try std.fmt.bufPrint(&p, "{s}.norm1", .{prefix})),
            .conv1 = try v.takeConv3x3(ck, try std.fmt.bufPrint(&b0, "{s}.conv1.weight", .{prefix}), try std.fmt.bufPrint(&b1, "{s}.conv1.bias", .{prefix}), c_out, c_in),
            .norm2 = try v.takeNorm(ck, try std.fmt.bufPrint(&p, "{s}.norm2", .{prefix})),
            .conv2 = try v.takeConv3x3(ck, try std.fmt.bufPrint(&b0, "{s}.conv2.weight", .{prefix}), try std.fmt.bufPrint(&b1, "{s}.conv2.bias", .{prefix}), c_out, c_out),
            .shortcut = if (c_in != c_out) try v.takeConv1x1(ck, try std.fmt.bufPrint(&b0, "{s}.conv_shortcut.weight", .{prefix}), try std.fmt.bufPrint(&b1, "{s}.conv_shortcut.bias", .{prefix}), c_out, c_in) else null,
        };
    }

    fn loadAttnBlock(v: *Vae, ck: *core.Checkpoint, prefix: []const u8, c: usize) !AttnBlock {
        var p: [160]u8 = undefined;
        var b0: [160]u8 = undefined;
        var b1: [160]u8 = undefined;
        return .{
            .norm = try v.takeNorm(ck, try std.fmt.bufPrint(&p, "{s}.group_norm", .{prefix})),
            .to_q = try v.takeConv1x1(ck, try std.fmt.bufPrint(&b0, "{s}.to_q.weight", .{prefix}), try std.fmt.bufPrint(&b1, "{s}.to_q.bias", .{prefix}), c, c),
            .to_k = try v.takeConv1x1(ck, try std.fmt.bufPrint(&b0, "{s}.to_k.weight", .{prefix}), try std.fmt.bufPrint(&b1, "{s}.to_k.bias", .{prefix}), c, c),
            .to_v = try v.takeConv1x1(ck, try std.fmt.bufPrint(&b0, "{s}.to_v.weight", .{prefix}), try std.fmt.bufPrint(&b1, "{s}.to_v.bias", .{prefix}), c, c),
            .to_out = try v.takeConv1x1(ck, try std.fmt.bufPrint(&b0, "{s}.to_out.0.weight", .{prefix}), try std.fmt.bufPrint(&b1, "{s}.to_out.0.bias", .{prefix}), c, c),
        };
    }

    pub fn load(
        gpa: std.mem.Allocator,
        io: std.Io,
        device: mtl.Device,
        queue: mtl.Queue,
        lib: mtl.Library,
        k: *const mk.Kernels,
        vae_path: []const u8,
    ) !*Vae {
        var ck: core.Checkpoint = .{ .gpa = gpa, .io = io };
        defer ck.close();
        const dir = std.fs.path.dirname(vae_path) orelse ".";
        const base = std.fs.path.basename(vae_path);
        try ck.add(dir, base);

        var vk = try mvk.VaeKernels.init(device, lib);
        errdefer vk.deinit();

        const v = try gpa.create(Vae);
        errdefer gpa.destroy(v);
        v.* = .{
            .gpa = gpa,
            .device = device,
            .queue = queue,
            .k = k,
            .vk = vk,
        };
        errdefer {
            v.freeScratch();
            for (v.buffers.items) |b| b.deinit();
            v.buffers.deinit(gpa);
        }

        const opts = mtl.ResourceOptions.shared;
        v.col_buf = try device.buffer(col_buf_bytes, opts);
        errdefer v.col_buf.deinit();
        v.stats_buf = try device.buffer(stats_buf_bytes, opts);
        errdefer v.stats_buf.deinit();

        v.shift_dev = try v.uploadOwned(std.mem.sliceAsBytes(&latent_shift));
        v.scale_dev = try v.uploadOwned(std.mem.sliceAsBytes(&latent_scale));

        v.post_quant_conv = try v.takeConv1x1(&ck, "post_quant_conv.weight", "post_quant_conv.bias", 32, 32);
        v.dec_conv_in = try v.takeConv3x3(&ck, "decoder.conv_in.weight", "decoder.conv_in.bias", 512, 32);
        v.dec_mid_res0 = try v.loadResBlock(&ck, "decoder.mid_block.resnets.0", 512, 512);
        v.dec_mid_attn = try v.loadAttnBlock(&ck, "decoder.mid_block.attentions.0", 512);
        v.dec_mid_res1 = try v.loadResBlock(&ck, "decoder.mid_block.resnets.1", 512, 512);

        const up_specs = [4]struct { ci: usize, co: usize, has_up: bool }{
            .{ .ci = 512, .co = 512, .has_up = true },
            .{ .ci = 512, .co = 512, .has_up = true },
            .{ .ci = 512, .co = 256, .has_up = true },
            .{ .ci = 256, .co = 128, .has_up = false },
        };
        var p: [160]u8 = undefined;
        var b0: [160]u8 = undefined;
        var b1: [160]u8 = undefined;
        for (up_specs, 0..) |sp, idx| {
            v.dec_up[idx] = .{
                .resnets = .{
                    try v.loadResBlock(&ck, try std.fmt.bufPrint(&p, "decoder.up_blocks.{d}.resnets.0", .{idx}), sp.ci, sp.co),
                    try v.loadResBlock(&ck, try std.fmt.bufPrint(&p, "decoder.up_blocks.{d}.resnets.1", .{idx}), sp.co, sp.co),
                    try v.loadResBlock(&ck, try std.fmt.bufPrint(&p, "decoder.up_blocks.{d}.resnets.2", .{idx}), sp.co, sp.co),
                },
                .upsample = if (sp.has_up) try v.takeConv3x3(
                    &ck,
                    try std.fmt.bufPrint(&b0, "decoder.up_blocks.{d}.upsamplers.0.conv.weight", .{idx}),
                    try std.fmt.bufPrint(&b1, "decoder.up_blocks.{d}.upsamplers.0.conv.bias", .{idx}),
                    sp.co,
                    sp.co,
                ) else null,
            };
        }
        v.dec_norm_out = try v.takeNorm(&ck, "decoder.conv_norm_out");
        v.dec_conv_out = try v.takeConv3x3(&ck, "decoder.conv_out.weight", "decoder.conv_out.bias", 3, 128);

        v.quant_conv = try v.takeConv1x1(&ck, "quant_conv.weight", "quant_conv.bias", 64, 64);
        v.enc_conv_in = try v.takeConv3x3(&ck, "encoder.conv_in.weight", "encoder.conv_in.bias", 128, 3);
        const down_specs = [4]struct { ci: usize, co: usize, has_down: bool }{
            .{ .ci = 128, .co = 128, .has_down = true },
            .{ .ci = 128, .co = 256, .has_down = true },
            .{ .ci = 256, .co = 512, .has_down = true },
            .{ .ci = 512, .co = 512, .has_down = false },
        };
        for (down_specs, 0..) |sp, idx| {
            v.enc_down[idx] = .{
                .resnets = .{
                    try v.loadResBlock(&ck, try std.fmt.bufPrint(&p, "encoder.down_blocks.{d}.resnets.0", .{idx}), sp.ci, sp.co),
                    try v.loadResBlock(&ck, try std.fmt.bufPrint(&p, "encoder.down_blocks.{d}.resnets.1", .{idx}), sp.co, sp.co),
                },
                .downsample = if (sp.has_down) try v.takeConv3x3(
                    &ck,
                    try std.fmt.bufPrint(&b0, "encoder.down_blocks.{d}.downsamplers.0.conv.weight", .{idx}),
                    try std.fmt.bufPrint(&b1, "encoder.down_blocks.{d}.downsamplers.0.conv.bias", .{idx}),
                    sp.co,
                    sp.co,
                ) else null,
            };
        }
        v.enc_mid_res0 = try v.loadResBlock(&ck, "encoder.mid_block.resnets.0", 512, 512);
        v.enc_mid_attn = try v.loadAttnBlock(&ck, "encoder.mid_block.attentions.0", 512);
        v.enc_mid_res1 = try v.loadResBlock(&ck, "encoder.mid_block.resnets.1", 512, 512);
        v.enc_norm_out = try v.takeNorm(&ck, "encoder.conv_norm_out");
        v.enc_conv_out = try v.takeConv3x3(&ck, "encoder.conv_out.weight", "encoder.conv_out.bias", 64, 512);

        try v.ensureScratch(1024, 1024);
        return v;
    }

    pub fn deinit(v: *Vae) void {
        v.freeScratch();
        v.stats_buf.deinit();
        v.col_buf.deinit();
        for (v.buffers.items) |b| b.deinit();
        v.buffers.deinit(v.gpa);
        v.vk.deinit();
        v.gpa.destroy(v);
    }

    fn freeScratch(v: *Vae) void {
        for ([_]*?mtl.Buffer{ &v.lat_f32_dev, &v.io_u8_dev, &v.buf_res, &v.buf_norm, &v.buf_b, &v.buf_a }) |s| freeOptBuf(s);
        v.max_work_bytes = 0;
        v.max_pix_cap = 0;
    }

    pub fn ensureScratch(v: *Vae, out_h: usize, out_w: usize) !void {
        const out_pix = try mk.checkedMul(out_h, out_w);
        const work_bytes = try mk.checkedMul(out_pix, 256 * 2);
        const res_bytes = try mk.checkedMul(out_pix, 128 * 2);
        const io_bytes = try mk.checkedMul(out_pix, 4);
        const lat_bytes = try mk.checkedMul(@max(out_pix / 256, 1), 512 * 4);
        const opts = mtl.ResourceOptions.shared;
        if (work_bytes > v.max_work_bytes) {
            for ([_]*?mtl.Buffer{ &v.buf_res, &v.buf_norm, &v.buf_b, &v.buf_a }) |s| freeOptBuf(s);
            v.max_work_bytes = 0;
            v.buf_a = try v.device.buffer(work_bytes, opts);
            errdefer freeOptBuf(&v.buf_a);
            v.buf_b = try v.device.buffer(work_bytes, opts);
            errdefer freeOptBuf(&v.buf_b);
            v.buf_norm = try v.device.buffer(work_bytes, opts);
            errdefer freeOptBuf(&v.buf_norm);
            v.buf_res = try v.device.buffer(res_bytes, opts);
            v.max_work_bytes = work_bytes;
        }
        if (out_pix > v.max_pix_cap) {
            freeOptBuf(&v.io_u8_dev);
            freeOptBuf(&v.lat_f32_dev);
            v.max_pix_cap = 0;
            v.io_u8_dev = try v.device.buffer(io_bytes, opts);
            errdefer freeOptBuf(&v.io_u8_dev);
            v.lat_f32_dev = try v.device.buffer(lat_bytes, opts);
            v.max_pix_cap = out_pix;
        }
    }

    fn conv1x1(v: *Vae, enc: mtl.ComputeEncoder, x: mtl.Buffer, cw: ConvWeight, out: mtl.Buffer, res: ?mtl.Buffer, n_pix: usize) !void {
        try v.k.gemmBf16(enc, x, 0, cw.w, 0, out, 0, n_pix, cw.c_out, cw.c_in);
        try v.vk.addBiasRes(enc, out, 0, cw.b, res, 0, n_pix, cw.c_out);
    }

    fn conv3x3(v: *Vae, enc: mtl.ComputeEncoder, x: mtl.Buffer, cw: ConvWeight, out: mtl.Buffer, res: ?mtl.Buffer, h: usize, w: usize) !void {
        const k_dim = 9 * cw.c_in;
        const row_bytes = w * k_dim * 2;
        const strip_h = @max(@as(usize, 1), @min(h, col_buf_bytes / row_bytes));
        var y0: usize = 0;
        while (y0 < h) {
            const sh = @min(strip_h, h - y0);
            const spix = sh * w;
            try v.vk.im2colS1(enc, x, v.col_buf, h, w, cw.c_in, y0, sh);
            const out_off = y0 * w * cw.c_out * 2;
            try v.k.gemmBf16(enc, v.col_buf, 0, cw.w, 0, out, out_off, spix, cw.c_out, k_dim);
            try v.vk.addBiasRes(enc, out, out_off, cw.b, res, out_off, spix, cw.c_out);
            y0 += sh;
        }
    }

    fn conv3x3Down2Asym(v: *Vae, enc: mtl.ComputeEncoder, x: mtl.Buffer, cw: ConvWeight, out: mtl.Buffer, h_in: usize, w_in: usize) !void {
        const h_out = h_in / 2;
        const w_out = w_in / 2;
        const k_dim = 9 * cw.c_in;
        const row_bytes = w_out * k_dim * 2;
        const strip_h = @max(@as(usize, 1), @min(h_out, col_buf_bytes / row_bytes));
        var y0: usize = 0;
        while (y0 < h_out) {
            const sh = @min(strip_h, h_out - y0);
            const spix = sh * w_out;
            try v.vk.im2colS2Asym(enc, x, v.col_buf, h_in, w_in, h_out, w_out, cw.c_in, y0, sh);
            const out_off = y0 * w_out * cw.c_out * 2;
            try v.k.gemmBf16(enc, v.col_buf, 0, cw.w, 0, out, out_off, spix, cw.c_out, k_dim);
            try v.vk.addBiasRes(enc, out, out_off, cw.b, null, 0, spix, cw.c_out);
            y0 += sh;
        }
    }

    fn runResBlock(v: *Vae, enc: mtl.ComputeEncoder, cur: mtl.Buffer, rb: ResBlock, out: mtl.Buffer, h: usize, w: usize) !void {
        const n_pix = h * w;
        if (rb.shortcut) |sc| try v.conv1x1(enc, cur, sc, v.buf_res.?, null, n_pix);
        const skip = if (rb.shortcut != null) v.buf_res.? else cur;
        try v.vk.groupNorm(enc, cur, rb.norm1.w, rb.norm1.b, v.buf_norm.?, v.stats_buf, n_pix, rb.conv1.c_in, 1e-6, true);
        try v.conv3x3(enc, v.buf_norm.?, rb.conv1, out, null, h, w);
        try v.vk.groupNorm(enc, out, rb.norm2.w, rb.norm2.b, v.buf_norm.?, v.stats_buf, n_pix, rb.conv1.c_out, 1e-6, true);
        try v.conv3x3(enc, v.buf_norm.?, rb.conv2, out, skip, h, w);
    }

    fn runMidAttn(v: *Vae, enc: mtl.ComputeEncoder, cur: mtl.Buffer, ab: AttnBlock, out: mtl.Buffer, h: usize, w: usize) !void {
        const n_pix = h * w;
        const c: usize = 512;
        const kv_bytes = std.mem.alignForward(usize, n_pix * c * 2, 16);
        try v.vk.groupNorm(enc, cur, ab.norm.w, ab.norm.b, v.buf_norm.?, v.stats_buf, n_pix, c, 1e-6, false);
        try v.conv1x1(enc, v.buf_norm.?, ab.to_q, out, null, n_pix);
        try v.conv1x1(enc, v.buf_norm.?, ab.to_k, v.buf_res.?, null, n_pix);
        try v.k.gemmBf16(enc, v.buf_norm.?, 0, ab.to_v.w, 0, v.col_buf, 0, n_pix, c, c);
        try v.vk.addBiasRes(enc, v.col_buf, 0, ab.to_v.b, null, 0, n_pix, c);
        try v.vk.transposeBf16(enc, v.col_buf, 0, v.col_buf, kv_bytes, n_pix, c);

        const scores_off = kv_bytes * 2;
        if (scores_off + 256 >= col_buf_bytes) return error.InvalidShape;
        const rem = col_buf_bytes - scores_off - 64;
        const b_q = @max(@as(usize, 32), @min(n_pix, @min(@as(usize, 512), rem / (n_pix * 6))));
        const probs_off = std.mem.alignForward(usize, scores_off + b_q * n_pix * 4, 16);
        const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(c))));

        var q0: usize = 0;
        while (q0 < n_pix) {
            const bh = @min(b_q, n_pix - q0);
            try v.k.gemmF32(enc, out, q0 * c * 2, v.buf_res.?, 0, v.col_buf, scores_off, bh, n_pix, c);
            try v.vk.softmaxRows(enc, v.col_buf, scores_off, v.col_buf, probs_off, bh, n_pix, scale);
            try v.k.gemmBf16(enc, v.col_buf, probs_off, v.col_buf, kv_bytes, v.buf_norm.?, q0 * c * 2, bh, c, n_pix);
            q0 += bh;
        }
        try v.conv1x1(enc, v.buf_norm.?, ab.to_out, out, cur, n_pix);
    }

    pub fn decodeRgb(v: *Vae, a: std.mem.Allocator, z_f32_host: []align(1) const f32, grid_h: usize, grid_w: usize) ![]u8 {
        if (grid_h == 0 or grid_w == 0) return error.InvalidShape;
        const out_h = try mk.checkedMul(grid_h, 16);
        const out_w = try mk.checkedMul(grid_w, 16);
        const n_tok = try mk.checkedMul(grid_h, grid_w);
        if (z_f32_host.len != try mk.checkedMul(n_tok, 128)) return error.InvalidShape;
        try v.ensureScratch(out_h, out_w);

        @memcpy(v.lat_f32_dev.?.contents()[0 .. z_f32_host.len * 4], std.mem.sliceAsBytes(z_f32_host));

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = v.queue.commandBuffer();
        const enc = cb.compute(.serial);

        try v.vk.unpatchify(enc, v.lat_f32_dev.?, v.scale_dev, v.shift_dev, v.buf_a.?, grid_h, grid_w);
        var cur = v.buf_a.?;
        var alt = v.buf_b.?;
        var h = grid_h * 2;
        var w = grid_w * 2;

        try v.conv1x1(enc, cur, v.post_quant_conv, alt, null, h * w);
        std.mem.swap(mtl.Buffer, &cur, &alt);
        try v.conv3x3(enc, cur, v.dec_conv_in, alt, null, h, w);
        std.mem.swap(mtl.Buffer, &cur, &alt);

        try v.runResBlock(enc, cur, v.dec_mid_res0, alt, h, w);
        std.mem.swap(mtl.Buffer, &cur, &alt);
        try v.runMidAttn(enc, cur, v.dec_mid_attn, alt, h, w);
        std.mem.swap(mtl.Buffer, &cur, &alt);
        try v.runResBlock(enc, cur, v.dec_mid_res1, alt, h, w);
        std.mem.swap(mtl.Buffer, &cur, &alt);

        for (v.dec_up) |ub| {
            for (ub.resnets) |rb| {
                try v.runResBlock(enc, cur, rb, alt, h, w);
                std.mem.swap(mtl.Buffer, &cur, &alt);
            }
            if (ub.upsample) |up| {
                try v.vk.upsample2x(enc, cur, alt, h, w, up.c_in);
                h *= 2;
                w *= 2;
                std.mem.swap(mtl.Buffer, &cur, &alt);
                try v.conv3x3(enc, cur, up, alt, null, h, w);
                std.mem.swap(mtl.Buffer, &cur, &alt);
            }
        }

        try v.vk.groupNorm(enc, cur, v.dec_norm_out.w, v.dec_norm_out.b, v.buf_norm.?, v.stats_buf, h * w, 128, 1e-6, true);
        try v.conv3x3(enc, v.buf_norm.?, v.dec_conv_out, alt, null, h, w);

        const total_rgb = h * w * 3;
        try v.vk.nhwcToU8(enc, alt, v.io_u8_dev.?, total_rgb);
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("ideogram46 metal vae decode failed: {s}", .{msg});
            return error.MetalCommandFailed;
        }
        const rgb = try a.alloc(u8, total_rgb);
        @memcpy(rgb, v.io_u8_dev.?.contents()[0..total_rgb]);
        return rgb;
    }

    pub fn encodeReference(v: *Vae, a: std.mem.Allocator, pix_bytes: []const u8, in_w: usize, in_h: usize, in_channels: usize) ![]f32 {
        if (in_h == 0 or in_w == 0 or (in_h % 32) != 0 or (in_w % 32) != 0) return error.InvalidReferenceSize;
        const n_pix = try mk.checkedMul(in_h, in_w);
        const need_bytes = try mk.checkedMul(n_pix, in_channels);
        if (pix_bytes.len < need_bytes) return error.InvalidReferenceSize;
        try v.ensureScratch(in_h, in_w);

        @memcpy(v.io_u8_dev.?.contents()[0..need_bytes], pix_bytes[0..need_bytes]);

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = v.queue.commandBuffer();
        const enc = cb.compute(.serial);

        try v.vk.u8ToNhwc(enc, v.io_u8_dev.?, v.buf_a.?, n_pix, in_channels);
        var cur = v.buf_a.?;
        var alt = v.buf_b.?;
        var h = in_h;
        var w = in_w;

        try v.conv3x3(enc, cur, v.enc_conv_in, alt, null, h, w);
        std.mem.swap(mtl.Buffer, &cur, &alt);

        for (v.enc_down) |db| {
            for (db.resnets) |rb| {
                try v.runResBlock(enc, cur, rb, alt, h, w);
                std.mem.swap(mtl.Buffer, &cur, &alt);
            }
            if (db.downsample) |ds| {
                try v.conv3x3Down2Asym(enc, cur, ds, alt, h, w);
                h /= 2;
                w /= 2;
                std.mem.swap(mtl.Buffer, &cur, &alt);
            }
        }

        try v.runResBlock(enc, cur, v.enc_mid_res0, alt, h, w);
        std.mem.swap(mtl.Buffer, &cur, &alt);
        try v.runMidAttn(enc, cur, v.enc_mid_attn, alt, h, w);
        std.mem.swap(mtl.Buffer, &cur, &alt);
        try v.runResBlock(enc, cur, v.enc_mid_res1, alt, h, w);
        std.mem.swap(mtl.Buffer, &cur, &alt);

        try v.vk.groupNorm(enc, cur, v.enc_norm_out.w, v.enc_norm_out.b, v.buf_norm.?, v.stats_buf, h * w, 512, 1e-6, true);
        try v.conv3x3(enc, v.buf_norm.?, v.enc_conv_out, alt, null, h, w);
        std.mem.swap(mtl.Buffer, &cur, &alt);
        try v.conv1x1(enc, cur, v.quant_conv, alt, null, h * w);

        const ref_gh = h / 4;
        const ref_gw = w / 4;
        const n_ref = ref_gh * ref_gw;
        try v.vk.patchifyRef(enc, alt, v.scale_dev, v.shift_dev, v.lat_f32_dev.?, ref_gh, ref_gw);
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("ideogram46 metal vae encode failed: {s}", .{msg});
            return error.MetalCommandFailed;
        }
        const ref_out = try a.alloc(f32, n_ref * 512);
        @memcpy(std.mem.sliceAsBytes(ref_out), v.lat_f32_dev.?.contents()[0 .. n_ref * 512 * 4]);
        return ref_out;
    }
};
