// Pixtral 30-layer ViT vision encoder weights, scratch, and CUDA SM12.1 forward pass for NemoChonk.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const config = @import("../config.zig");
const shards_mod = @import("shards.zig");
const kernels = @import("kernels.zig");
const kt = @import("kernel_types.zig");
const wt = @import("weight_types.zig");

const Driver = cuda.Driver;
const Stream = cuda.Stream;
const DeviceBuffer = cuda.DeviceBuffer;
const HostBuffer = cuda.HostBuffer;
const Args = cuda.Args;
const launch = cuda.launch.launch;
const Config = config.Config;
const VisionConfig = config.VisionConfig;
const Shards = shards_mod.Shards;
const Owned = wt.Owned;
const Ref = kernels.Ref;
const DenseWeight = kernels.DenseWeight;

pub const vis_patch_pad: u32 = 640; // ceil_64(3 * 14 * 14 = 588) for cuBLAS BF16 Tensor Core GEMM
pub const max_vis_patches: u32 = 12100; // 110 x 110 (1540 / 14)

pub const VisionLayerWeights = struct {
    attn_norm: Ref,
    wqkv: DenseWeight,
    wo: DenseWeight,
    ffn_norm: Ref,
    w13: DenseWeight,
    w2: DenseWeight,
};

pub const VisionWeights = struct {
    patch_conv: DenseWeight, // [VD, vis_patch_pad] BF16
    ln_pre: Ref,
    layers: []VisionLayerWeights,
    pre_proj_norm: ?Ref = null,
    patch_merger: DenseWeight,
    adapter_in: DenseWeight,
    adapter_out: DenseWeight,

    pub fn deinit(vw: *VisionWeights, gpa: std.mem.Allocator) void {
        gpa.free(vw.layers);
    }
};

pub const VisSpan = extern struct {
    at: u32,
    tokens: u32,
    src_off: u32,
};

pub const VisScratch = struct {
    d: *const Driver,
    cap_patches: u32,
    slab: DeviceBuffer,
    pixels: DeviceBuffer,
    x: DeviceBuffer,
    norm: DeviceBuffer,
    qh: DeviceBuffer,
    kh: DeviceBuffer,
    vh: DeviceBuffer,
    ao: DeviceBuffer,
    work: DeviceBuffer,
    mid: DeviceBuffer,
    h_pixels: HostBuffer,
    bytes: u64 = 0,

    fn align256(n: usize) usize {
        return (@max(n, 16) + 255) & ~@as(usize, 255);
    }

    pub fn bytesNeeded(vc: *const VisionConfig, hidden: u32, cap_patches: u32) usize {
        const N: usize = @max(cap_patches, 4);
        const VD: usize = vc.hidden;
        const VI: usize = vc.intermediate;
        const specs = [_]usize{
            N * vis_patch_pad * 2,
            N * VD * 2,
            N * VD * 2,
            N * VD * 2,
            N * VD * 2,
            N * VD * 2,
            N * VD * 2,
            N * @max(3 * VD, 2 * VI) * 2,
            N * @max(VI, @as(usize, hidden)) * 2,
        };
        var total: usize = 0;
        for (specs) |sz| total += align256(sz);
        return total;
    }

    pub fn initAliased(d: *const Driver, vc: *const VisionConfig, hidden: u32, cap_patches: u32, borrowed_slab: DeviceBuffer) !VisScratch {
        const N: usize = @max(cap_patches, 4);
        const VD: usize = vc.hidden;
        const VI: usize = vc.intermediate;
        const specs = [_]usize{
            N * vis_patch_pad * 2,
            N * VD * 2,
            N * VD * 2,
            N * VD * 2,
            N * VD * 2,
            N * VD * 2,
            N * VD * 2,
            N * @max(3 * VD, 2 * VI) * 2,
            N * @max(VI, @as(usize, hidden)) * 2,
        };
        var total: usize = 0;
        var offs: [specs.len]usize = undefined;
        for (specs, 0..) |sz, i| {
            offs[i] = total;
            total += align256(sz);
        }
        if (total > borrowed_slab.len) return error.OutOfMemory;
        const slab = DeviceBuffer{ .d = d, .ptr = borrowed_slab.ptr, .len = total, .borrowed = true };
        var h_pixels = try HostBuffer.alloc(d, N * vis_patch_pad * 2);
        errdefer h_pixels.free();
        const mk = struct {
            fn f(drv: *const Driver, base: u64, off: usize, sz: usize) DeviceBuffer {
                return .{ .d = drv, .ptr = base + off, .len = sz, .borrowed = true };
            }
        }.f;
        return .{
            .d = d,
            .cap_patches = @intCast(N),
            .slab = slab,
            .pixels = mk(d, slab.ptr, offs[0], specs[0]),
            .x = mk(d, slab.ptr, offs[1], specs[1]),
            .norm = mk(d, slab.ptr, offs[2], specs[2]),
            .qh = mk(d, slab.ptr, offs[3], specs[3]),
            .kh = mk(d, slab.ptr, offs[4], specs[4]),
            .vh = mk(d, slab.ptr, offs[5], specs[5]),
            .ao = mk(d, slab.ptr, offs[6], specs[6]),
            .work = mk(d, slab.ptr, offs[7], specs[7]),
            .mid = mk(d, slab.ptr, offs[8], specs[8]),
            .h_pixels = h_pixels,
            .bytes = total,
        };
    }

    pub fn init(d: *const Driver, vc: *const VisionConfig, hidden: u32, cap_patches: u32) !VisScratch {
        const N: usize = @max(cap_patches, 4);
        const VD: usize = vc.hidden;
        const VI: usize = vc.intermediate;
        const specs = [_]usize{
            N * vis_patch_pad * 2,
            N * VD * 2,
            N * VD * 2,
            N * VD * 2,
            N * VD * 2,
            N * VD * 2,
            N * VD * 2,
            N * @max(3 * VD, 2 * VI) * 2,
            N * @max(VI, @as(usize, hidden)) * 2,
        };
        var total: usize = 0;
        var offs: [specs.len]usize = undefined;
        for (specs, 0..) |sz, i| {
            offs[i] = total;
            total += align256(sz);
        }
        var slab = try DeviceBuffer.alloc(d, total);
        errdefer slab.free();
        var h_pixels = try HostBuffer.alloc(d, N * vis_patch_pad * 2);
        errdefer h_pixels.free();
        const mk = struct {
            fn f(drv: *const Driver, base: u64, off: usize, sz: usize) DeviceBuffer {
                return .{ .d = drv, .ptr = base + off, .len = sz, .borrowed = true };
            }
        }.f;
        return .{
            .d = d,
            .cap_patches = @intCast(N),
            .slab = slab,
            .pixels = mk(d, slab.ptr, offs[0], specs[0]),
            .x = mk(d, slab.ptr, offs[1], specs[1]),
            .norm = mk(d, slab.ptr, offs[2], specs[2]),
            .qh = mk(d, slab.ptr, offs[3], specs[3]),
            .kh = mk(d, slab.ptr, offs[4], specs[4]),
            .vh = mk(d, slab.ptr, offs[5], specs[5]),
            .ao = mk(d, slab.ptr, offs[6], specs[6]),
            .work = mk(d, slab.ptr, offs[7], specs[7]),
            .mid = mk(d, slab.ptr, offs[8], specs[8]),
            .h_pixels = h_pixels,
            .bytes = total,
        };
    }

    pub fn deinit(s: *VisScratch) void {
        s.h_pixels.free();
        if (!s.slab.borrowed) s.slab.free();
    }
};

fn fmt(buf: []u8, comptime f: []const u8, args: anytype) ![]const u8 {
    return std.fmt.bufPrint(buf, f, args);
}

fn loadBf16Tensor(gpa: std.mem.Allocator, d: *const Driver, stream: Stream, shards: *const Shards, owned: *Owned, h_stage: HostBuffer, loc: shards_mod.TensorLoc) !Ref {
    const sl = try owned.allocSlice(loc.bytes);
    const tmp = try gpa.alloc(u8, loc.bytes);
    defer gpa.free(tmp);
    try shards.readRange(loc.shard, loc.offset, tmp);
    var done: usize = 0;
    while (done < loc.bytes) {
        const ch = @min(h_stage.bytes.len, loc.bytes - done);
        try stream.synchronize();
        @memcpy(h_stage.bytes[0..ch], tmp[done..][0..ch]);
        try d.check(d.api.cuMemcpyHtoDAsync_v2(sl.ptr + done, h_stage.bytes.ptr, ch, stream.handle), "cuMemcpyHtoDAsync");
        done += ch;
    }
    try stream.synchronize();
    return .{ .ptr = sl.ptr };
}

fn loadFusedBf16(gpa: std.mem.Allocator, d: *const Driver, stream: Stream, shards: *const Shards, owned: *Owned, h_stage: HostBuffer, locs: []const shards_mod.TensorLoc, K: u32) !DenseWeight {
    var total_N: u32 = 0;
    for (locs) |l| total_N += l.shape[0];
    const total_bytes = @as(usize, total_N) * K * 2;
    const sl = try owned.allocSlice(total_bytes);
    const tmp = try gpa.alloc(u8, total_bytes);
    defer gpa.free(tmp);
    var off: usize = 0;
    for (locs) |l| {
        try shards.readRange(l.shard, l.offset, tmp[off..][0..l.bytes]);
        off += l.bytes;
    }
    var done: usize = 0;
    while (done < total_bytes) {
        const ch = @min(h_stage.bytes.len, total_bytes - done);
        try stream.synchronize();
        @memcpy(h_stage.bytes[0..ch], tmp[done..][0..ch]);
        try d.check(d.api.cuMemcpyHtoDAsync_v2(sl.ptr + done, h_stage.bytes.ptr, ch, stream.handle), "cuMemcpyHtoDAsync");
        done += ch;
    }
    try stream.synchronize();
    return .{ .bf16 = .{ .w = .{ .ptr = sl.ptr }, .N = total_N, .K = K } };
}

pub fn loadWeights(
    gpa: std.mem.Allocator,
    d: *const Driver,
    stream: Stream,
    c: *const Config,
    vc: *const VisionConfig,
    shards: *const Shards,
    owned: *Owned,
    h_stage: HostBuffer,
) !VisionWeights {
    const VD = vc.hidden;
    const VI = vc.intermediate;
    const H = c.hidden;
    const raw_pw: usize = 3 * @as(usize, vc.patch) * vc.patch;

    // Pad patch_conv [VD, 3, 14, 14] -> [VD, vis_patch_pad=640] BF16.
    const pc_loc = try shards.get("vision_encoder.patch_conv.weight", .bf16, &.{ VD, 3, vc.patch, vc.patch });
    const pc_raw = try gpa.alloc(u8, pc_loc.bytes);
    defer gpa.free(pc_raw);
    try shards.readRange(pc_loc.shard, pc_loc.offset, pc_raw);
    const pc_bytes = @as(usize, VD) * vis_patch_pad * 2;
    const pc_pad = try gpa.alloc(u8, pc_bytes);
    defer gpa.free(pc_pad);
    @memset(pc_pad, 0);
    for (0..VD) |r| {
        @memcpy(pc_pad[r * vis_patch_pad * 2 ..][0 .. raw_pw * 2], pc_raw[r * raw_pw * 2 ..][0 .. raw_pw * 2]);
    }
    const pc_sl = try owned.allocSlice(pc_bytes);
    try d.check(d.api.cuMemcpyHtoDAsync_v2(pc_sl.ptr, pc_pad.ptr, pc_bytes, stream.handle), "cuMemcpyHtoDAsync");
    try stream.synchronize();

    const ln_pre = try loadBf16Tensor(gpa, d, stream, shards, owned, h_stage, try shards.get("vision_encoder.ln_pre.weight", .bf16, &.{VD}));
    const vlayers = try gpa.alloc(VisionLayerWeights, vc.layers);
    errdefer gpa.free(vlayers);

    var b: [160]u8 = undefined;
    for (0..vc.layers) |li| {
        const wq = try shards.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.attention.wq.weight", .{li}), .bf16, &.{ VD, VD });
        const wk = try shards.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.attention.wk.weight", .{li}), .bf16, &.{ VD, VD });
        const wv = try shards.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.attention.wv.weight", .{li}), .bf16, &.{ VD, VD });
        const wo = try shards.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.attention.wo.weight", .{li}), .bf16, &.{ VD, VD });
        const w1 = try shards.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.feed_forward.w1.weight", .{li}), .bf16, &.{ VI, VD });
        const w3 = try shards.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.feed_forward.w3.weight", .{li}), .bf16, &.{ VI, VD });
        const w2 = try shards.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.feed_forward.w2.weight", .{li}), .bf16, &.{ VD, VI });
        vlayers[li] = .{
            .attn_norm = try loadBf16Tensor(gpa, d, stream, shards, owned, h_stage, try shards.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.attention_norm.weight", .{li}), .bf16, &.{VD})),
            .wqkv = try loadFusedBf16(gpa, d, stream, shards, owned, h_stage, &.{ wq, wk, wv }, VD),
            .wo = try loadFusedBf16(gpa, d, stream, shards, owned, h_stage, &.{wo}, VD),
            .ffn_norm = try loadBf16Tensor(gpa, d, stream, shards, owned, h_stage, try shards.get(try fmt(&b, "vision_encoder.transformer.layers.{d}.ffn_norm.weight", .{li}), .bf16, &.{VD})),
            .w13 = try loadFusedBf16(gpa, d, stream, shards, owned, h_stage, &.{ w1, w3 }, VD),
            .w2 = try loadFusedBf16(gpa, d, stream, shards, owned, h_stage, &.{w2}, VI),
        };
    }

    const pre_proj: ?Ref = if (vc.pre_proj_norm)
        try loadBf16Tensor(gpa, d, stream, shards, owned, h_stage, try shards.get("pre_mm_projector_norm.weight", .bf16, &.{VD}))
    else
        null;
    const merger = try loadFusedBf16(gpa, d, stream, shards, owned, h_stage, &.{try shards.get("patch_merger.merging_layer.weight", .bf16, &.{ VD, VD * 4 })}, VD * 4);
    const a_in = try loadFusedBf16(gpa, d, stream, shards, owned, h_stage, &.{try shards.get("vision_language_adapter.w_in.weight", .bf16, &.{ H, VD })}, VD);
    const a_out = try loadFusedBf16(gpa, d, stream, shards, owned, h_stage, &.{try shards.get("vision_language_adapter.w_out.weight", .bf16, &.{ H, H })}, H);

    return .{
        .patch_conv = .{ .bf16 = .{ .w = .{ .ptr = pc_sl.ptr }, .N = VD, .K = vis_patch_pad } },
        .ln_pre = ln_pre,
        .layers = vlayers,
        .pre_proj_norm = pre_proj,
        .patch_merger = merger,
        .adapter_in = a_in,
        .adapter_out = a_out,
    };
}

pub fn encodeSlotImages(
    a: std.mem.Allocator,
    s: Stream,
    k: *const kernels.Kernels,
    c: *const Config,
    vw: *const VisionWeights,
    vs: *VisScratch,
    vemb: DeviceBuffer,
    vis_spans: *std.ArrayList(VisSpan),
    vis_image_tokens: u32,
    imgs: []const lanes.stream.Image,
    prompt_len: usize,
    skip_before: u32,
) !u32 {
    const vc = &(c.vision orelse return error.NemochonkTextOnly);
    vis_spans.clearRetainingCapacity();
    const raw_pw: usize = 3 * @as(usize, vc.patch) * vc.patch;
    var emb_cursor: u32 = 0;
    var cur_base: u32 = 0;
    var cur_off: u32 = 0;
    var cur_total: u32 = 0;
    var skip_cur = false;
    var last_end: usize = 0;
    for (imgs, 0..) |im, idx| {
        if (im.at < last_end or im.at > prompt_len or im.tokens > prompt_len - im.at) return error.BadImageSpan;
        last_end = @as(usize, im.at) + im.tokens;
        if (im.pixels.len > 0) {
            if (cur_off != cur_total) return error.BadImageSpan;
            if (im.gh < 2 or im.gw < 2 or (im.gh & 1) != 0 or (im.gw & 1) != 0 or im.gh > 110 or im.gw > 110) return error.BadImagePatches;
            const n_patches: u32 = im.gh * im.gw;
            if (n_patches > vs.cap_patches or im.pixels.len != @as(usize, n_patches) * raw_pw) return error.BadImagePatches;
            const total_tok: u32 = (im.gh / 2) * (im.gw / 2);
            var img_end: usize = last_end;
            for (imgs[idx + 1 ..]) |nxt| {
                if (nxt.pixels.len > 0) break;
                img_end = @max(img_end, @as(usize, nxt.at) + nxt.tokens);
            }
            skip_cur = (img_end <= skip_before);
            if (!skip_cur) {
                if (emb_cursor + total_tok > vis_image_tokens) return error.ImageTokensExceeded;
                try encodeVisionImage(s, k, c, vc, vw, vs, vemb, emb_cursor, im.pixels, im.gh, im.gw);
                cur_base = emb_cursor;
                emb_cursor += total_tok;
            }
            cur_off = 0;
            cur_total = total_tok;
        }
        if (cur_off + im.tokens > cur_total) return error.BadImageSpan;
        if (!skip_cur) try vis_spans.append(a, .{ .at = im.at, .tokens = im.tokens, .src_off = cur_base + cur_off });
        cur_off += im.tokens;
    }
    if (cur_off != cur_total) return error.BadImageSpan;
    return emb_cursor;
}

pub fn encodeVisionImage(
    s: Stream,
    k: *const kernels.Kernels,
    c: *const Config,
    vc: *const VisionConfig,
    vw: *const VisionWeights,
    vs: *VisScratch,
    dst: DeviceBuffer,
    dst_tok_off: u32,
    pixels: []const f32,
    gh: u32,
    gw: u32,
) !void {
    const N: u32 = gh * gw;
    const tokens: u32 = (gh / 2) * (gw / 2);
    const VD: u32 = vc.hidden;
    const VI: u32 = vc.intermediate;
    const H: u32 = vc.heads;
    const D: u32 = c.hidden;
    const raw_pw: usize = 3 * @as(usize, vc.patch) * vc.patch;
    const pad_pw: usize = vis_patch_pad;

    const p_dst = vs.h_pixels.slice(u16)[0 .. @as(usize, N) * pad_pw];
    for (0..N) |r| {
        const srow = pixels[r * raw_pw .. (r + 1) * raw_pw];
        const drow = p_dst[r * pad_pw .. (r + 1) * pad_pw];
        for (0..raw_pw) |j| drow[j] = f32ToBf16(srow[j]);
        @memset(drow[raw_pw..pad_pw], 0);
    }
    try vs.d.check(vs.d.api.cuMemcpyHtoDAsync_v2(vs.pixels.ptr, p_dst.ptr, @as(usize, N) * pad_pw * 2, s.handle), "cuMemcpyHtoDAsync");

    try k.dense(s, Ref.fromBuf(vs.pixels), vw.patch_conv, Ref.fromBuf(vs.norm), false, .{
        .K = vis_patch_pad,
        .N = VD,
        .rows = N,
        .x_stride = vis_patch_pad,
        .y_stride = VD,
    });
    try visRmsNorm(k, s, Ref.fromBuf(vs.norm), vw.ln_pre, Ref.fromBuf(vs.x), N, VD, c.norm_eps);

    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(vc.head_dim)));
    for (vw.layers) |*vl| {
        try visRmsNorm(k, s, Ref.fromBuf(vs.x), vl.attn_norm, Ref.fromBuf(vs.norm), N, VD, c.norm_eps);
        try k.dense(s, Ref.fromBuf(vs.norm), vl.wqkv, Ref.fromBuf(vs.work), false, .{
            .K = VD,
            .N = 3 * VD,
            .rows = N,
            .x_stride = VD,
            .y_stride = 3 * VD,
        });
        try visRope2dPack(k, s, Ref.fromBuf(vs.work), Ref.fromBuf(vs.qh), Ref.fromBuf(vs.kh), Ref.fromBuf(vs.vh), N, H, gw, vc.rope_theta);
        try visAttn(k, s, Ref.fromBuf(vs.qh), Ref.fromBuf(vs.kh), Ref.fromBuf(vs.vh), Ref.fromBuf(vs.ao), N, H, attn_scale);
        try k.dense(s, Ref.fromBuf(vs.ao), vl.wo, Ref.fromBuf(vs.work), false, .{
            .K = VD,
            .N = VD,
            .rows = N,
            .x_stride = VD,
            .y_stride = VD,
        });
        try visAddRmsNorm(k, s, Ref.fromBuf(vs.x), Ref.fromBuf(vs.work), vl.ffn_norm, Ref.fromBuf(vs.norm), N, VD, c.norm_eps);
        try k.dense(s, Ref.fromBuf(vs.norm), vl.w13, Ref.fromBuf(vs.work), false, .{
            .K = VD,
            .N = 2 * VI,
            .rows = N,
            .x_stride = VD,
            .y_stride = 2 * VI,
        });
        try visSwiglu(k, s, Ref.fromBuf(vs.work), Ref.fromBuf(vs.mid), N, VI);
        try k.dense(s, Ref.fromBuf(vs.mid), vl.w2, Ref.fromBuf(vs.ao), false, .{
            .K = VI,
            .N = VD,
            .rows = N,
            .x_stride = VI,
            .y_stride = VD,
        });
        try visAddInplace(k, s, Ref.fromBuf(vs.x), Ref.fromBuf(vs.ao), N, VD);
    }

    const proj_in: Ref = if (vw.pre_proj_norm) |pn| blk: {
        try visRmsNorm(k, s, Ref.fromBuf(vs.x), pn, Ref.fromBuf(vs.norm), N, VD, c.norm_eps);
        break :blk Ref.fromBuf(vs.norm);
    } else Ref.fromBuf(vs.x);
    try visPatchMerge(k, s, proj_in, Ref.fromBuf(vs.work), gh, gw, VD);
    try k.dense(s, Ref.fromBuf(vs.work), vw.patch_merger, Ref.fromBuf(vs.ao), false, .{
        .K = VD * 4,
        .N = VD,
        .rows = tokens,
        .x_stride = VD * 4,
        .y_stride = VD,
    });
    try k.dense(s, Ref.fromBuf(vs.ao), vw.adapter_in, Ref.fromBuf(vs.mid), false, .{
        .K = VD,
        .N = D,
        .rows = tokens,
        .x_stride = VD,
        .y_stride = D,
    });
    try visGeluTanh(k, s, Ref.fromBuf(vs.mid), (tokens * D) / 4);
    try k.dense(s, Ref.fromBuf(vs.mid), vw.adapter_out, Ref.fromBuf(dst).at(@as(usize, dst_tok_off) * D * 2), false, .{
        .K = D,
        .N = D,
        .rows = tokens,
        .x_stride = D,
        .y_stride = D,
    });
    try s.synchronize();
}

pub fn scatterSpans(
    k: *const kernels.Kernels,
    s: Stream,
    vemb: DeviceBuffer,
    streams: Ref,
    spans: []const VisSpan,
    chunk_start: u32,
    rows: u32,
    D: u32,
) !bool {
    const chunk_end = chunk_start + rows;
    var any = false;
    for (spans) |sp| {
        const s_beg = @max(chunk_start, sp.at);
        const s_end = @min(chunk_end, sp.at + sp.tokens);
        if (s_end <= s_beg) continue;
        const count = s_end - s_beg;
        var args = Args{};
        args.add(vemb.ptr);
        args.add(streams.ptr);
        args.add(kt.VisScatterArgs{
            .count = count,
            .D = D,
            .dst_off = s_beg - chunk_start,
            .src_off = sp.src_off + (s_beg - sp.at),
        });
        try launch(k.scatter_vis_wide, .{ .grid = .{ .x = ((D >> 3) + 255) / 256, .y = count }, .block = .{ .x = 256 } }, s, &args);
        any = true;
    }
    return any;
}

fn visRmsNorm(k: *const kernels.Kernels, s: Stream, x: Ref, w: Ref, y: Ref, rows: u32, D: u32, eps: f32) !void {
    var args = Args{};
    args.add(x.ptr);
    args.add(w.ptr);
    args.add(y.ptr);
    args.add(kt.VisNormArgs{ .rows = rows, .D = D, .eps = eps });
    try launch(k.vis_rmsnorm, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, s, &args);
}

fn visAddRmsNorm(k: *const kernels.Kernels, s: Stream, x: Ref, upd: Ref, w: Ref, y: Ref, rows: u32, D: u32, eps: f32) !void {
    var args = Args{};
    args.add(x.ptr);
    args.add(upd.ptr);
    args.add(w.ptr);
    args.add(y.ptr);
    args.add(kt.VisNormArgs{ .rows = rows, .D = D, .eps = eps });
    try launch(k.vis_add_rmsnorm, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, s, &args);
}

fn visAddInplace(k: *const kernels.Kernels, s: Stream, x: Ref, upd: Ref, rows: u32, D: u32) !void {
    var args = Args{};
    args.add(x.ptr);
    args.add(upd.ptr);
    args.add(kt.VisAddArgs{ .rows = rows, .D = D });
    try launch(k.vis_add_inplace, .{ .grid = .{ .x = ((D >> 2) + 255) / 256, .y = rows }, .block = .{ .x = 256 } }, s, &args);
}

fn visRope2dPack(k: *const kernels.Kernels, s: Stream, qkv: Ref, qh: Ref, kh: Ref, vh: Ref, N: u32, H: u32, gw: u32, theta: f32) !void {
    var args = Args{};
    args.add(qkv.ptr);
    args.add(qh.ptr);
    args.add(kh.ptr);
    args.add(vh.ptr);
    args.add(kt.VisRopeArgs{ .N = N, .H = H, .gw = gw, .half_mode = 0, .theta = theta });
    try launch(k.vis_rope2d_pack, .{ .grid = .{ .x = N, .y = H }, .block = .{ .x = 64 } }, s, &args);
}

fn visAttn(k: *const kernels.Kernels, s: Stream, qh: Ref, kh: Ref, vh: Ref, out: Ref, N: u32, H: u32, scale: f32) !void {
    var args = Args{};
    args.add(qh.ptr);
    args.add(kh.ptr);
    args.add(vh.ptr);
    args.add(out.ptr);
    args.add(kt.VisAttnArgs{ .N = N, .H = H, .scale = scale });
    try launch(k.vis_attn, .{ .grid = .{ .x = (H + 3) / 4, .y = N }, .block = .{ .x = 128 } }, s, &args);
}

fn visSwiglu(k: *const kernels.Kernels, s: Stream, gate_up: Ref, out: Ref, N: u32, I: u32) !void {
    var args = Args{};
    args.add(gate_up.ptr);
    args.add(out.ptr);
    args.add(kt.VisSwigluArgs{ .N = N, .I = I });
    try launch(k.vis_swiglu, .{ .grid = .{ .x = ((I >> 2) + 255) / 256, .y = N }, .block = .{ .x = 256 } }, s, &args);
}

fn visPatchMerge(k: *const kernels.Kernels, s: Stream, x: Ref, out: Ref, gh: u32, gw: u32, D: u32) !void {
    const tokens = (gh / 2) * (gw / 2);
    var args = Args{};
    args.add(x.ptr);
    args.add(out.ptr);
    args.add(kt.VisMergeArgs{ .gh = gh, .gw = gw, .D = D });
    try launch(k.vis_patch_merge, .{ .grid = .{ .x = (D * 4 + 255) / 256, .y = tokens }, .block = .{ .x = 256 } }, s, &args);
}

fn visGeluTanh(k: *const kernels.Kernels, s: Stream, x: Ref, total4: u32) !void {
    var args = Args{};
    args.add(x.ptr);
    args.add(kt.VisGeluArgs{ .total4 = total4 });
    try launch(k.vis_gelu_tanh, .{ .grid = .{ .x = (total4 + 255) / 256 }, .block = .{ .x = 256 } }, s, &args);
}

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @intCast((u >> 16) | 0x0040);
    const r = u +% 0x7FFF +% ((u >> 16) & 1);
    return @intCast(r >> 16);
}
