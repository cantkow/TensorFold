//! Native Metal SigLIP2 vision tower, media staging, and 3D M-RoPE splice for Hy4-flash (EXL3 or F16/BF16 ViT).
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const lanes = @import("lanes");
const source = @import("kernel_sources");
const exl3_metal = @import("exl3_metal.zig");
const dense = @import("metal_dense.zig");
pub const vcfg = @import("vision_config.zig");

pub const Config = vcfg.Config;
pub const Limits = vcfg.Limits;
pub const Grid = struct { h: u32, w: u32 };
pub const max_images: usize = 64;
pub const max_depth: usize = 32;

pub const Ref = dense.Ref;

pub const RowArgs = extern struct {
    rows: u32,
    d: u32,
    extra: u32 = 0,
    eps: f32 = 0,
};

pub const QkvArgs = extern struct {
    rows: u32,
    heads: u32,
    hd: u32,
    pad: u32 = 0,
};

pub const AttnArgs = extern struct {
    rows: u32,
    heads: u32,
    s0: u32,
    n: u32,
    scale: f32,
    pad: u32 = 0,
};

pub const GridArgs = extern struct {
    a: u32,
    b: u32,
    c: u32,
    pad: u32 = 0,
};

pub const GemmArgs = extern struct {
    m: u32,
    n: u32,
    k: u32,
    pad: u32 = 0,
};

pub const Kernels = struct {
    embed: mtl.Pipeline,
    layernorm: mtl.Pipeline,
    qkv: mtl.Pipeline,
    attention72: mtl.Pipeline,
    bias_gelu: mtl.Pipeline,
    bias_residual: mtl.Pipeline,
    bias_cast: mtl.Pipeline,
    rmsnorm: mtl.Pipeline,
    merge_gather: mtl.Pipeline,
    append_newline: mtl.Pipeline,
    splice_streams: mtl.Pipeline,
    gemm_f32: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Kernels {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, source.hy4_flash_vision, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const embed = try mtl.Pipeline.init(device, lib, "hy4_vit_embed", false);
        errdefer embed.deinit();
        const layernorm = try mtl.Pipeline.init(device, lib, "hy4_vit_layernorm", false);
        errdefer layernorm.deinit();
        const qkv = try mtl.Pipeline.init(device, lib, "hy4_vit_qkv", false);
        errdefer qkv.deinit();
        const attention72 = try mtl.Pipeline.init(device, lib, "hy4_vit_attention72", false);
        errdefer attention72.deinit();
        const bias_gelu = try mtl.Pipeline.init(device, lib, "hy4_vit_bias_gelu", false);
        errdefer bias_gelu.deinit();
        const bias_residual = try mtl.Pipeline.init(device, lib, "hy4_vit_bias_residual", false);
        errdefer bias_residual.deinit();
        const bias_cast = try mtl.Pipeline.init(device, lib, "hy4_vit_bias_cast", false);
        errdefer bias_cast.deinit();
        const rmsnorm = try mtl.Pipeline.init(device, lib, "hy4_vit_rmsnorm", false);
        errdefer rmsnorm.deinit();
        const merge_gather = try mtl.Pipeline.init(device, lib, "hy4_vit_merge_gather", false);
        errdefer merge_gather.deinit();
        const append_newline = try mtl.Pipeline.init(device, lib, "hy4_vit_append_newline", false);
        errdefer append_newline.deinit();
        const splice_streams = try mtl.Pipeline.init(device, lib, "hy4_vit_splice_streams", false);
        errdefer splice_streams.deinit();
        const gemm_f32 = try mtl.Pipeline.init(device, lib, "hy4_vit_gemm_f32", false);
        return .{
            .embed = embed,
            .layernorm = layernorm,
            .qkv = qkv,
            .attention72 = attention72,
            .bias_gelu = bias_gelu,
            .bias_residual = bias_residual,
            .bias_cast = bias_cast,
            .rmsnorm = rmsnorm,
            .merge_gather = merge_gather,
            .append_newline = append_newline,
            .splice_streams = splice_streams,
            .gemm_f32 = gemm_f32,
        };
    }

    pub fn deinit(self: *const Kernels) void {
        self.gemm_f32.deinit();
        self.splice_streams.deinit();
        self.append_newline.deinit();
        self.merge_gather.deinit();
        self.rmsnorm.deinit();
        self.bias_cast.deinit();
        self.bias_residual.deinit();
        self.bias_gelu.deinit();
        self.attention72.deinit();
        self.qkv.deinit();
        self.layernorm.deinit();
        self.embed.deinit();
    }

    /// Splices `feat[src_idx[first + r]]` across all 4 iHC streams of `streams[r, 0..3]`.
    pub fn encodeSplice(self: *const Kernels, e: mtl.ComputeEncoder, feat: mtl.Buffer, src_idx: mtl.Buffer, streams: Ref, first: u32, rows: u32, hidden: u32) void {
        if (rows == 0) return;
        const hidden_u4 = hidden / 8;
        e.setPipeline(self.splice_streams);
        e.setBuffer(feat, 0, 0);
        e.setBuffer(src_idx, 0, 1);
        e.setBuffer(streams.buffer, streams.offset, 2);
        e.setValue(GridArgs{ .a = first, .b = rows, .c = hidden_u4 }, 3);
        e.dispatchThreads(mtl.Size.of(hidden_u4, rows, 1), mtl.Size.of(128, 1, 1));
    }
};

pub const Tower = @import("metal_vision_tower.zig").Tower;

pub const Vision = struct {
    pub const template_wraps = true;

    gpa: std.mem.Allocator,
    io: std.Io,
    c: Config,
    tower: Tower,
    marks: struct { open: u32, image: u32, close: u32 },
    mark_ids: [3]u32,
    limits: Limits,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, dir: []const u8, limits: Limits, xk: ?*const exl3_metal.Kernels) !*Vision {
        const c = (try Config.read(gpa, io, dir)) orelse return error.NoHy4Vision;
        if (limits.image_tokens < 2 or limits.max_images == 0 or limits.max_images > max_images) return error.BadImageLimits;
        const v = try gpa.create(Vision);
        errdefer gpa.destroy(v);
        var tower = try Tower.load(gpa, io, device, queue, dir, c, xk);
        errdefer tower.deinit();
        v.* = .{
            .gpa = gpa,
            .io = io,
            .c = c,
            .tower = tower,
            .marks = .{ .open = c.image_start, .image = c.image_token, .close = c.image_end },
            .mark_ids = .{ c.image_start, c.image_token, c.image_end },
            .limits = limits,
        };
        return v;
    }

    pub fn deinit(v: *Vision) void {
        v.tower.deinit();
        v.gpa.destroy(v);
    }

    pub fn residentBuffers(v: *const Vision, list: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
        try list.appendSlice(gpa, v.tower.owned.items);
    }

    pub fn prepare(v: *const Vision, a: std.mem.Allocator, bytes: []const u8, max_tokens: u32) !core.picture.patches.Prepared {
        return vcfg.prepare(v.io, a, bytes, v.c, @min(max_tokens, v.limits.image_tokens));
    }

    pub const explain = core.picture.patches.problem;
};

pub const KeptImage = struct {
    at: u32,
    tokens: u32,
    gh: u32,
    gw: u32,
    hash: u64,

    pub fn matches(a: KeptImage, b: lanes.stream.Image) bool {
        return a.at == b.at and a.tokens == b.tokens and a.gh == b.gh and a.gw == b.gw and a.hash == b.hash;
    }
};

pub const SeqMedia = struct {
    gpa: std.mem.Allocator,
    prompt_len: usize,
    feat_rows: usize,
    delta: i32,
    features: mtl.Buffer, // bf16 [feat_rows, out_hidden]
    src_idx: mtl.Buffer, // i32 [prompt_len]
    src_host: []i32,
    pos3_host: []i32, // planar [3, prompt_len]

    pub fn deinit(sm: *SeqMedia) void {
        sm.gpa.free(sm.pos3_host);
        sm.gpa.free(sm.src_host);
        sm.src_idx.deinit();
        sm.features.deinit();
        sm.* = undefined;
    }

    pub fn posAt(sm: *const SeqMedia, slot: usize) [3]i32 {
        return .{
            sm.pos3_host[slot],
            sm.pos3_host[sm.prompt_len + slot],
            sm.pos3_host[2 * sm.prompt_len + slot],
        };
    }

    pub fn chunkHasImage(sm: *const SeqMedia, first: usize, rows: usize) bool {
        if (first >= sm.prompt_len or rows == 0 or sm.feat_rows == 0) return false;
        const n: usize = @min(rows, sm.prompt_len - first);
        for (sm.src_host[first .. first + n]) |idx| if (idx >= 0) return true;
        return false;
    }
};

const PlaceholderPlan = struct {
    runs: [max_images]vcfg.Run = undefined,
    count: usize = 0,
    total_patches: usize = 0,
    skip_imgs: usize = 0,
    skip_feat_rows: usize = 0,
    enc_feat_rows: usize = 0,
};

fn validatePlaceholders(c: Config, max_imgs: u32, ids: []const u32, images: []const lanes.stream.Image, resumed_at: usize) !PlaceholderPlan {
    if (images.len == 0 or images.len > max_imgs or images.len > max_images) return error.BadImageCount;
    var plan: PlaceholderPlan = .{ .count = images.len };
    var prev_end: usize = 0;
    for (images, 0..) |im, i| {
        const r: vcfg.Run = .{ .at = im.at, .gh = im.gh, .gw = im.gw };
        if (r.gh == 0 or r.gw == 0 or r.gh % vcfg.merge != 0 or r.gw % vcfg.merge != 0) return error.BadImageGrid;
        if (im.tokens != r.tokens() or im.pixels.len != r.patchesCount() * vcfg.patch_width) return error.BadImagePatches;
        if (r.at == 0 or r.at <= prev_end or r.at + r.tokens() >= ids.len) return error.BadImagePlaceholders;
        if (ids[r.at - 1] != c.image_start or ids[r.at + r.tokens()] != c.image_end) return error.BadImagePlaceholders;
        for (ids[r.at..][0..r.tokens()]) |tok| if (tok != c.image_token) return error.BadImagePlaceholders;
        prev_end = r.at + r.tokens();
        plan.total_patches += r.patchesCount();
        plan.runs[i] = r;
        if (plan.skip_imgs == i and prev_end <= resumed_at) {
            plan.skip_imgs += 1;
            plan.skip_feat_rows += r.tokens();
        } else {
            plan.enc_feat_rows += r.tokens();
        }
    }
    if (plan.total_patches > vcfg.max_patches) return error.BadImageGrid;
    return plan;
}

/// Validates placeholders, computes 3D M-RoPE layout, and encodes any images not already covered by `resumed_at`.
pub fn preparePrompt(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    vis: *Vision,
    xk: ?*const exl3_metal.Kernels,
    ids: []const u32,
    images: []const lanes.stream.Image,
    resumed_at: usize,
) !SeqMedia {
    const c = vis.c;
    const plan = try validatePlaceholders(c, vis.limits.max_images, ids, images, resumed_at);

    const src_host = try gpa.alloc(i32, ids.len);
    errdefer gpa.free(src_host);
    const pos3_host = try gpa.alloc(i32, 3 * ids.len);
    errdefer gpa.free(pos3_host);
    const delta = try vcfg.layout(ids.len, plan.runs[0..plan.count], src_host, pos3_host);
    for (ids, 0..) |tok, at| {
        if (tok == c.video_token) return error.Hy4VideoUnsupported;
        if (tok == c.image_token and src_host[at] < 0) return error.BadImagePlaceholders;
    }
    if (plan.skip_feat_rows > 0) {
        const skip_i32: i32 = @intCast(plan.skip_feat_rows);
        for (src_host) |*idx| if (idx.* >= 0) {
            idx.* = if (idx.* < skip_i32) -1 else idx.* - skip_i32;
        };
    }

    const feat_bytes: usize = @max(plan.enc_feat_rows * c.out_hidden * @sizeOf(u16), @as(usize, 16));
    const features = try device.buffer(feat_bytes, mtl.ResourceOptions.private);
    errdefer features.deinit();
    const src_bytes: usize = @max(ids.len * @sizeOf(i32), @as(usize, 16));
    const src_idx = try device.buffer(src_bytes, mtl.ResourceOptions.shared);
    errdefer src_idx.deinit();
    @memcpy(src_idx.slice(i32, ids.len), src_host);

    var feat_off: usize = 0;
    for (images[plan.skip_imgs..], plan.runs[plan.skip_imgs..plan.count]) |im, r| {
        try vis.tower.encode(xk, im.pixels, &.{.{ .h = r.gh, .w = r.gw }}, features, feat_off * c.out_hidden * 2);
        feat_off += r.tokens();
    }

    return .{
        .gpa = gpa,
        .prompt_len = ids.len,
        .feat_rows = plan.enc_feat_rows,
        .delta = delta,
        .features = features,
        .src_idx = src_idx,
        .src_host = src_host,
        .pos3_host = pos3_host,
    };
}
