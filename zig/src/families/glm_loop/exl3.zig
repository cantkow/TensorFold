//! EXL3 zero-copy mmap binding, Metal pipelines, and fast decode/NAX prefill dispatch for GLM-5.4.
const std = @import("std");
const mtl = @import("metal");
const cb = @import("core_bridge");
const cfg = @import("config.zig");
const sh = @import("shards.zig");

pub const x3 = cb.exl3_projection;
pub const x3_fmt = cb.exl3_format;
pub const x3_fast = cb.exl3_fast;
pub const x3_fd = cb.exl3_fast_decode;
pub const x3_nax = cb.exl3_nax;
pub const x3_nax_i8 = cb.exl3_nax_int8;
pub const x3_to = cb.exl3_tensorops;
pub const x3_to_moe = cb.exl3_tensorops_moe;

pub const Matrix = x3.Matrix;
pub const View = x3.View;
pub const Descriptor = x3.ExpertDescriptor;

pub const nax_max_buckets: usize = 1024;
pub const nax_num_cls: usize = 8; // 0..3: h4,5,6,8 mul1; 4..7: h4,5,6,8 mcg

pub const NaxMoeArgs = extern struct {
    rows: u32,
    hidden: u32,
    moe_inter: u32,
    num_experts: u32,
    top_k: u32,
    bmax: u32,
    has_shared: u32,
    routed_scale: f32 = 1.0,
};

pub const DenseSkArgs = extern struct {
    rows: u32,
    k: u32,
    n: u32,
    k_splits: u32,
};

pub const FuseArgs = extern struct {
    rows: u32,
    dim: u32,
    sv_g_signs: u32,
    sv_u_signs: u32,
    su_d_signs: u32,
    has_bias_g: u32,
    has_bias_u: u32,
    write_norm: u32,
    eps: f32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

pub const NaxBucket = extern struct {
    expert: u32,
    offset: u32,
    count: u32,
    pad: u32,
};

pub const NaxPlan = extern struct {
    ind_g: [nax_num_cls][4]u32,
    ind_u: [nax_num_cls][4]u32,
    ind_d: [nax_num_cls][4]u32,
    total_buckets: u32,
    pairs: u32,
    bmax: u32,
    pad0: u32,
    buckets: [nax_max_buckets]NaxBucket,
    bidx_g: [nax_num_cls][nax_max_buckets]u32,
    bidx_u: [nax_num_cls][nax_max_buckets]u32,
    bidx_d: [nax_num_cls][nax_max_buckets]u32,
};

comptime {
    if (@sizeOf(NaxMoeArgs) != 32) @compileError("NaxMoeArgs ABI mismatch");
    if (@sizeOf(FuseArgs) != 48) @compileError("FuseArgs ABI mismatch");
    if (@sizeOf(NaxBucket) != 16) @compileError("NaxBucket ABI mismatch");
    if (@offsetOf(NaxPlan, "ind_u") != 128 or
        @offsetOf(NaxPlan, "ind_d") != 256 or
        @offsetOf(NaxPlan, "buckets") != 400 or
        @offsetOf(NaxPlan, "bidx_g") != 16784)
        @compileError("NaxPlan ABI mismatch");
}

pub fn naxMoeWidthCls(book: x3_fmt.Codebook, halves: u16) ?u3 {
    const h: u3 = switch (halves) {
        4 => 0,
        5 => 1,
        6 => 2,
        8 => 3,
        else => return null,
    };
    return switch (book) {
        .mul1 => h,
        .mcg => h + 4,
        .inst3 => null,
    };
}

/// K-contiguous Metal 4 NAX repacked weight view for a dense/shared/lm_head EXL3 matrix.
/// Provides 0-ULP row-invariant m8..m64 dispatch across rows=1..64 at 1.3-2.36x higher speed on M5 Ultra.
pub const NaxRepack = struct {
    buf: mtl.Buffer,
    off: usize = 0,
    kind: x3_nax.FastKind,
};

pub fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

pub const LinearMeta = struct {
    trellis: sh.TensorLoc,
    su: sh.TensorLoc,
    sv: sh.TensorLoc,
    k: u32,
    n: u32,
    halves: u16,
    codebook: x3_fmt.Codebook,
    scale_fmt: x3.ScaleFormat,
};

pub const MoeLayer = struct {
    table: ?mtl.Buffer = null, // [3 * experts] ExpertDescriptor: gate, up, down contiguous
    nax_buf: ?mtl.Buffer = null, // per-layer K-repacked routed trellises + su/sv (zero RAM doubling)
    count: u32 = 0,
    no_mul1: bool = false,
    all_h5_mcg: bool = false,
    nax_routed: bool = false,
    gate_cls_mask: u8 = 0,
    up_cls_mask: u8 = 0,
    down_cls_mask: u8 = 0,

    pub fn gateView(self: MoeLayer) View {
        return .{ .buffer = self.table.?, .offset = 0 };
    }
    pub fn upView(self: MoeLayer) View {
        return .{ .buffer = self.table.?, .offset = @as(usize, self.count) * @sizeOf(Descriptor) };
    }
    pub fn downView(self: MoeLayer) View {
        return .{ .buffer = self.table.?, .offset = 2 * @as(usize, self.count) * @sizeOf(Descriptor) };
    }
};

pub const Experts = struct {
    gpa: std.mem.Allocator,
    layers: []MoeLayer,
    total_table_bytes: u64 = 0,
    total_nax_bytes: u64 = 0,
    nax_layers_count: u32 = 0,
    mapped_shards_bytes: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, device: mtl.Device, shards: *sh.Shards, c: cfg.Config) !Experts {
        const root_pfx = if (c.multimodal) "model.language_model" else "model";
        const total_layers: usize = c.layers + c.mtp;
        const layers = try gpa.alloc(MoeLayer, total_layers);
        @memset(layers, .{});
        var e: Experts = .{ .gpa = gpa, .layers = layers };
        errdefer e.deinit();

        const seen_shards = try gpa.alloc(bool, shards.files.items.len);
        defer gpa.free(seen_shards);
        @memset(seen_shards, false);

        var pb: [256]u8 = undefined;
        for (c.dense_layers..total_layers) |l_us| {
            const l: u32 = @intCast(l_us);
            const probe = try std.fmt.bufPrint(&pb, "{s}.layers.{d}.mlp.experts.0.gate_proj.trellis", .{ root_pfx, l });
            if (shards.lookup(probe) == null) {
                if (l >= c.layers) continue;
                return error.MissingTensor;
            }
            const tbytes = 3 * @as(usize, c.experts) * @sizeOf(Descriptor);
            const table = try device.buffer(@max(tbytes, 256), mtl.ResourceOptions.shared_untracked);
            errdefer table.deinit();
            const descs = table.slice(Descriptor, 3 * @as(usize, c.experts));
            var no_mul1 = true;
            var all_h5_mcg = true;

            for (0..c.experts) |ex_us| {
                const ex: u32 = @intCast(ex_us);
                const gp = try std.fmt.bufPrint(&pb, "{s}.layers.{d}.mlp.experts.{d}.gate_proj", .{ root_pfx, l, ex });
                const gm = (try bindLinearTracked(device, shards, gp, c.moe_inter, c.hidden, seen_shards)) orelse return error.MissingTensor;
                const up = try std.fmt.bufPrint(&pb, "{s}.layers.{d}.mlp.experts.{d}.up_proj", .{ root_pfx, l, ex });
                const um = (try bindLinearTracked(device, shards, up, c.moe_inter, c.hidden, seen_shards)) orelse return error.MissingTensor;
                const dp = try std.fmt.bufPrint(&pb, "{s}.layers.{d}.mlp.experts.{d}.down_proj", .{ root_pfx, l, ex });
                const dm = (try bindLinearTracked(device, shards, dp, c.hidden, c.moe_inter, seen_shards)) orelse return error.MissingTensor;

                if (gm.codebook == .mul1 or um.codebook == .mul1 or dm.codebook == .mul1) no_mul1 = false;
                if (gm.codebook != .mcg or gm.width.halves != 5 or
                    um.codebook != .mcg or um.width.halves != 5 or
                    dm.codebook != .mcg or dm.width.halves != 5)
                {
                    all_h5_mcg = false;
                }
                descs[ex_us] = try x3.descriptor(gm);
                descs[@as(usize, c.experts) + ex_us] = try x3.descriptor(um);
                descs[2 * @as(usize, c.experts) + ex_us] = try x3.descriptor(dm);
            }
            layers[l] = .{
                .table = table,
                .count = c.experts,
                .no_mul1 = no_mul1,
                .all_h5_mcg = all_h5_mcg,
            };
            e.total_table_bytes += table.length();
        }
        for (seen_shards, 0..) |used, i| {
            if (used) e.mapped_shards_bytes += shards.files.items[i].size;
        }
        return e;
    }

    pub fn initEmpty(gpa: std.mem.Allocator, total_layers: usize) !Experts {
        const layers = try gpa.alloc(MoeLayer, total_layers);
        @memset(layers, .{});
        return .{ .gpa = gpa, .layers = layers };
    }

    pub fn deinit(self: *Experts) void {
        for (self.layers) |*ml| {
            if (ml.nax_buf) |b| b.deinit();
            ml.nax_buf = null;
            if (ml.table) |b| b.deinit();
            ml.table = null;
        }
        self.gpa.free(self.layers);
    }
};

fn readMarkerCodebook(shards: *const sh.Shards, prefix: []const u8) !x3_fmt.Codebook {
    var mb: [256]u8 = undefined;
    if (shards.lookup(try std.fmt.bufPrint(&mb, "{s}.mul1", .{prefix}))) |loc| {
        if (loc.dtype != .i32 or loc.byte_len != 4) return error.BadExl3Marker;
        var raw: [4]u8 = undefined;
        try shards.readExact(loc, &raw);
        if (std.mem.readInt(u32, &raw, .little) != x3_fmt.Mul1Mul) return error.BadExl3Marker;
        return .mul1;
    }
    if (shards.lookup(try std.fmt.bufPrint(&mb, "{s}.mcg", .{prefix}))) |loc| {
        if (loc.dtype != .i32 or loc.byte_len != 4) return error.BadExl3Marker;
        var raw: [4]u8 = undefined;
        try shards.readExact(loc, &raw);
        if (std.mem.readInt(u32, &raw, .little) != x3_fmt.McgMul) return error.BadExl3Marker;
        return .mcg;
    }
    return .inst3;
}

fn mapLoc(device: mtl.Device, shards: *sh.Shards, loc: sh.TensorLoc, seen: ?[]bool) !View {
    const buf = try shards.ensureMapped(device, loc.file_idx);
    if (seen) |s| if (loc.file_idx < s.len) {
        s[loc.file_idx] = true;
    };
    return .{ .buffer = buf, .offset = @intCast(loc.file_offset) };
}

/// Inspect one EXL3 linear projection metadata without mmap (uses header lookup + 4-byte marker pread).
pub fn inspectLinear(
    shards: *const sh.Shards,
    prefix: []const u8,
    out_dim: u32,
    in_dim: u32,
) !?LinearMeta {
    var nb: [256]u8 = undefined;
    const tloc = shards.lookup(try std.fmt.bufPrint(&nb, "{s}.trellis", .{prefix})) orelse return null;
    if (tloc.dtype != .i16 or tloc.rank != 3) return error.BadExl3Trellis;
    if (in_dim % 128 != 0 or out_dim % 128 != 0) return error.UnsupportedGlmLoopShape;
    if (tloc.shape[0] != in_dim / 16 or tloc.shape[1] != out_dim / 16) return error.TensorShape;
    const tile_words = tloc.shape[2];
    if (tile_words == 0 or (tile_words % 8) != 0) return error.BadExl3Trellis;
    const halves: u16 = std.math.cast(u16, tile_words / 8) orelse return error.BadExl3Trellis;

    const book = try readMarkerCodebook(shards, prefix);
    if ((halves % 2 != 0) and book != .mul1 and book != .mcg) return error.BadExl3Marker;

    var sf: x3.ScaleFormat = .f16;
    const su_loc: sh.TensorLoc = if (shards.lookup(try std.fmt.bufPrint(&nb, "{s}.suh", .{prefix}))) |l| blk: {
        try l.expect(.f16, &.{in_dim});
        break :blk l;
    } else if (shards.lookup(try std.fmt.bufPrint(&nb, "{s}.su", .{prefix}))) |l| blk: {
        try l.expect(.i16, &.{in_dim / 16});
        sf = .packed_signs;
        break :blk l;
    } else return error.MissingTensor;

    const sv_loc: sh.TensorLoc = if (sf == .f16) blk: {
        const l = shards.lookup(try std.fmt.bufPrint(&nb, "{s}.svh", .{prefix})) orelse return error.MissingTensor;
        try l.expect(.f16, &.{out_dim});
        break :blk l;
    } else blk: {
        const l = shards.lookup(try std.fmt.bufPrint(&nb, "{s}.sv", .{prefix})) orelse return error.MissingTensor;
        try l.expect(.i16, &.{out_dim / 16});
        break :blk l;
    };

    return .{
        .trellis = tloc,
        .su = su_loc,
        .sv = sv_loc,
        .k = in_dim,
        .n = out_dim,
        .halves = halves,
        .codebook = book,
        .scale_fmt = sf,
    };
}

/// Bind an inspected EXL3 matrix directly from zero-copy mmap'd shard buffers.
pub fn bindFromMeta(device: mtl.Device, shards: *sh.Shards, meta: LinearMeta, seen: ?[]bool) !Matrix {
    const m: Matrix = .{
        .trellis = try mapLoc(device, shards, meta.trellis, seen),
        .suh = try mapLoc(device, shards, meta.su, seen),
        .svh = try mapLoc(device, shards, meta.sv, seen),
        .k = meta.k,
        .n = meta.n,
        .width = .{ .halves = meta.halves },
        .codebook = meta.codebook,
        .suh_format = meta.scale_fmt,
        .svh_format = meta.scale_fmt,
    };
    try m.validate();
    return m;
}

/// Build an ExpertDescriptor pointing to a K-contiguous repacked trellis + copied su/sv in `nax_buf`.
pub fn naxRepackedDescriptor(
    nax_buf: mtl.Buffer,
    trellis_off: usize,
    su_off: usize,
    sv_off: usize,
    k: u32,
    halves: u16,
    book: x3_fmt.Codebook,
    sf: x3.ScaleFormat,
) Descriptor {
    const base = nax_buf.gpuAddress();
    const tile_k_stride: u64 = @as(u64, halves) * 32;
    const tile_n_stride: u64 = (@as(u64, k) / 16) * tile_k_stride;
    return .{
        .trellis = base + @as(u64, trellis_off),
        .suh = base + @as(u64, su_off),
        .svh = base + @as(u64, sv_off),
        .bias = 0,
        .tile_k_stride = tile_k_stride,
        .tile_n_stride = tile_n_stride,
        .halves = halves,
        .codebook = @backingInt(book),
        .suh_signs = @intFromBool(sf == .packed_signs),
        .svh_signs = @intFromBool(sf == .packed_signs),
        .has_bias = 0,
        .reserved = 0,
    };
}

fn bindLinearTracked(
    device: mtl.Device,
    shards: *sh.Shards,
    prefix: []const u8,
    out_dim: u32,
    in_dim: u32,
    seen: ?[]bool,
) !?Matrix {
    const meta = (try inspectLinear(shards, prefix, out_dim, in_dim)) orelse return null;
    return try bindFromMeta(device, shards, meta, seen);
}

/// Bind one EXL3 linear projection directly from zero-copy mmap'd shard buffers, or null if verbatim BF16.
pub fn bindLinear(
    device: mtl.Device,
    shards: *sh.Shards,
    prefix: []const u8,
    out_dim: u32,
    in_dim: u32,
) !?Matrix {
    return bindLinearTracked(device, shards, prefix, out_dim, in_dim, null);
}

pub const NaxMoePipes = struct {
    bucket_plan: mtl.Pipeline,
    route_bucket: mtl.Pipeline,
    route_bucket_sk: mtl.Pipeline,
    route_bucket_sk4: mtl.Pipeline,
    rot_in_gu: mtl.Pipeline,
    swiglu_rot: mtl.Pipeline,
    combine: mtl.Pipeline,
    combine_sh: mtl.Pipeline,
    combine_sh_add_rms_rot: mtl.Pipeline,
    combine_sh_add_ss: mtl.Pipeline,
    rot_in_bf16: mtl.Pipeline,
    rot_out_bf16: mtl.Pipeline,
    rot_out_add_ss_sk: mtl.Pipeline,
    rms_rot_in_part: mtl.Pipeline,
    rot_out_silu_rot_in: mtl.Pipeline,
    rot_out_silu_rot_in_sk: mtl.Pipeline,
    rot_out_rms_rot_in: mtl.Pipeline,
    rot_out_rms_rot_in_sk: mtl.Pipeline,
    rot_out_add_rms: mtl.Pipeline,
    rot_out_add_rms_sk: mtl.Pipeline,
    dense_sk8_h8_mul1: mtl.Pipeline,
    dense_sk8_h6_mul1: mtl.Pipeline,
    dense_sk8_h8_mcg: mtl.Pipeline,
    dense_sk8_h6_mcg: mtl.Pipeline,
    dense_sk4_h8_mcg: mtl.Pipeline,
    dense_sk4_h6_mcg: mtl.Pipeline,
    dense_sk8_m16_h8_mul1: mtl.Pipeline,
    dense_sk8_m16_h6_mul1: mtl.Pipeline,
    dense_sk4_m16_h8_mcg: mtl.Pipeline,
    dense_sk4_m16_h6_mcg: mtl.Pipeline,
    m1: [nax_num_cls]mtl.Pipeline,
    m8: [nax_num_cls]mtl.Pipeline,
    m16: [nax_num_cls]mtl.Pipeline,
    m1_sk4: [nax_num_cls]mtl.Pipeline,
    m8_sk4: [nax_num_cls]mtl.Pipeline,
    m16_sk4: [nax_num_cls]mtl.Pipeline,
    p64: [nax_num_cls]mtl.Pipeline,
    rot_quant_gu: ?mtl.Pipeline = null,
    swiglu_rot_i8: ?mtl.Pipeline = null,
    p64_i8_h4_mcg: ?mtl.Pipeline = null,
    p128_i8_h4_mcg: ?mtl.Pipeline = null,
    m1_sk2_h4_mcg: mtl.Pipeline,
    m8_sk2_h4_mcg: mtl.Pipeline,
    m16_sk2_h4_mcg: mtl.Pipeline,

    const cls_tags = [nax_num_cls][]const u8{
        "h4_mul1", "h5_mul1", "h6_mul1", "h8_mul1",
        "h4_mcg",  "h5_mcg",  "h6_mcg",  "h8_mcg",
    };

    const groups = .{
        .{ "m1", "gl_exl3_nax_moe_sk8_m1_" },
        .{ "m8", "gl_exl3_nax_moe_sk8_m8_" },
        .{ "m16", "gl_exl3_nax_moe_sk8_m16_" },
        .{ "m1_sk4", "gl_exl3_nax_moe_sk4_m1_" },
        .{ "m8_sk4", "gl_exl3_nax_moe_sk4_m8_" },
        .{ "m16_sk4", "gl_exl3_nax_moe_sk4_m16_" },
        .{ "p64", "gl_exl3_nax_moe_p64_" },
    };

    pub fn load(device: mtl.Device, lib: mtl.Library) !NaxMoePipes {
        @setEvalBranchQuota(20000);
        var out: NaxMoePipes = undefined;
        out.bucket_plan = try mtl.Pipeline.init(device, lib, "gl_exl3_nax_bucket_plan", false);
        errdefer out.bucket_plan.deinit();
        out.route_bucket = try mtl.Pipeline.init(device, lib, "gl_exl3_nax_route_bucket", false);
        errdefer out.route_bucket.deinit();
        out.route_bucket_sk = try mtl.Pipeline.init(device, lib, "gl_exl3_nax_route_bucket_sk", false);
        errdefer out.route_bucket_sk.deinit();
        out.route_bucket_sk4 = try mtl.Pipeline.init(device, lib, "gl_exl3_nax_route_bucket_sk4", false);
        errdefer out.route_bucket_sk4.deinit();
        out.rot_in_gu = try mtl.Pipeline.init(device, lib, "gl_exl3_nax_rot_in_gu", false);
        errdefer out.rot_in_gu.deinit();
        out.swiglu_rot = try mtl.Pipeline.init(device, lib, "gl_exl3_nax_swiglu_rot", false);
        errdefer out.swiglu_rot.deinit();
        out.combine = try mtl.Pipeline.init(device, lib, "gl_exl3_nax_combine", false);
        errdefer out.combine.deinit();
        out.combine_sh = try mtl.Pipeline.init(device, lib, "gl_exl3_nax_combine_sh", false);
        errdefer out.combine_sh.deinit();
        out.combine_sh_add_rms_rot = try mtl.Pipeline.init(device, lib, "gl_exl3_nax_combine_sh_add_rms_rot", false);
        errdefer out.combine_sh_add_rms_rot.deinit();
        out.combine_sh_add_ss = try mtl.Pipeline.init(device, lib, "gl_exl3_nax_combine_sh_add_ss", false);
        errdefer out.combine_sh_add_ss.deinit();
        out.rot_in_bf16 = try mtl.Pipeline.init(device, lib, "gl_exl3_rot_in_bf16", false);
        errdefer out.rot_in_bf16.deinit();
        out.rot_out_bf16 = try mtl.Pipeline.init(device, lib, "gl_exl3_rot_out_bf16", false);
        errdefer out.rot_out_bf16.deinit();
        out.rot_out_add_ss_sk = try mtl.Pipeline.init(device, lib, "gl_exl3_rot_out_add_ss_sk", false);
        errdefer out.rot_out_add_ss_sk.deinit();
        out.rms_rot_in_part = try mtl.Pipeline.init(device, lib, "gl_exl3_rms_rot_in_part", false);
        errdefer out.rms_rot_in_part.deinit();
        out.rot_out_silu_rot_in = try mtl.Pipeline.init(device, lib, "gl_exl3_rot_out_silu_rot_in", false);
        errdefer out.rot_out_silu_rot_in.deinit();
        out.rot_out_silu_rot_in_sk = try mtl.Pipeline.init(device, lib, "gl_exl3_rot_out_silu_rot_in_sk", false);
        errdefer out.rot_out_silu_rot_in_sk.deinit();
        out.rot_out_rms_rot_in = try mtl.Pipeline.init(device, lib, "gl_exl3_rot_out_rms_rot_in", false);
        errdefer out.rot_out_rms_rot_in.deinit();
        out.rot_out_rms_rot_in_sk = try mtl.Pipeline.init(device, lib, "gl_exl3_rot_out_rms_rot_in_sk", false);
        errdefer out.rot_out_rms_rot_in_sk.deinit();
        out.rot_out_add_rms = try mtl.Pipeline.init(device, lib, "gl_exl3_rot_out_add_rms", false);
        errdefer out.rot_out_add_rms.deinit();
        out.rot_out_add_rms_sk = try mtl.Pipeline.init(device, lib, "gl_exl3_rot_out_add_rms_sk", false);
        errdefer out.rot_out_add_rms_sk.deinit();
        out.dense_sk8_h8_mul1 = try mtl.Pipeline.init(device, lib, "gl_exl3_nax_dense_sk8_m8_h8_mul1", false);
        errdefer out.dense_sk8_h8_mul1.deinit();
        out.dense_sk8_h6_mul1 = try mtl.Pipeline.init(device, lib, "gl_exl3_nax_dense_sk8_m8_h6_mul1", false);
        errdefer out.dense_sk8_h6_mul1.deinit();
        out.dense_sk8_h8_mcg = try mtl.Pipeline.init(device, lib, "gl_exl3_nax_dense_sk8_m8_h8_mcg", false);
        errdefer out.dense_sk8_h8_mcg.deinit();
        out.dense_sk8_h6_mcg = try mtl.Pipeline.init(device, lib, "gl_exl3_nax_dense_sk8_m8_h6_mcg", false);
        errdefer out.dense_sk8_h6_mcg.deinit();
        out.dense_sk4_h8_mcg = try mtl.Pipeline.init(device, lib, "gl_exl3_nax_dense_sk4_m8_h8_mcg", false);
        errdefer out.dense_sk4_h8_mcg.deinit();
        out.dense_sk4_h6_mcg = try mtl.Pipeline.init(device, lib, "gl_exl3_nax_dense_sk4_m8_h6_mcg", false);
        errdefer out.dense_sk4_h6_mcg.deinit();
        out.dense_sk8_m16_h8_mul1 = try mtl.Pipeline.init(device, lib, "gl_exl3_nax_dense_sk8_m16_h8_mul1", false);
        errdefer out.dense_sk8_m16_h8_mul1.deinit();
        out.dense_sk8_m16_h6_mul1 = try mtl.Pipeline.init(device, lib, "gl_exl3_nax_dense_sk8_m16_h6_mul1", false);
        errdefer out.dense_sk8_m16_h6_mul1.deinit();
        out.dense_sk4_m16_h8_mcg = try mtl.Pipeline.init(device, lib, "gl_exl3_nax_dense_sk4_m16_h8_mcg", false);
        errdefer out.dense_sk4_m16_h8_mcg.deinit();
        out.dense_sk4_m16_h6_mcg = try mtl.Pipeline.init(device, lib, "gl_exl3_nax_dense_sk4_m16_h6_mcg", false);
        errdefer out.dense_sk4_m16_h6_mcg.deinit();
        out.m1_sk2_h4_mcg = try mtl.Pipeline.init(device, lib, "gl_exl3_nax_moe_sk2_m1_h4_mcg", false);
        errdefer out.m1_sk2_h4_mcg.deinit();
        out.m8_sk2_h4_mcg = try mtl.Pipeline.init(device, lib, "gl_exl3_nax_moe_sk2_m8_h4_mcg", false);
        errdefer out.m8_sk2_h4_mcg.deinit();
        out.m16_sk2_h4_mcg = try mtl.Pipeline.init(device, lib, "gl_exl3_nax_moe_sk2_m16_h4_mcg", false);
        errdefer out.m16_sk2_h4_mcg.deinit();
        out.rot_quant_gu = mtl.Pipeline.init(device, lib, "gl_exl3_nax_rot_quant_gu", false) catch null;
        errdefer if (out.rot_quant_gu) |p| p.deinit();
        out.swiglu_rot_i8 = mtl.Pipeline.init(device, lib, "gl_exl3_nax_swiglu_rot_i8", false) catch null;
        errdefer if (out.swiglu_rot_i8) |p| p.deinit();
        out.p64_i8_h4_mcg = mtl.Pipeline.init(device, lib, "gl_exl3_nax_moe_p64_i8_h4_mcg", false) catch null;
        errdefer if (out.p64_i8_h4_mcg) |p| p.deinit();
        out.p128_i8_h4_mcg = mtl.Pipeline.init(device, lib, "gl_exl3_nax_moe_p128_i8_h4_mcg", false) catch null;
        errdefer if (out.p128_i8_h4_mcg) |p| p.deinit();

        var built: usize = 0;
        errdefer {
            var idx: usize = 0;
            inline for (groups) |g| {
                const arr = &@field(out, g[0]);
                for (0..nax_num_cls) |c| {
                    if (idx < built) arr[c].deinit();
                    idx += 1;
                }
            }
        }
        var nb: [64]u8 = undefined;
        inline for (groups) |g| {
            const arr = &@field(out, g[0]);
            for (0..nax_num_cls) |c| {
                const sym = try std.fmt.bufPrintSentinel(&nb, "{s}{s}", .{ g[1], cls_tags[c] }, 0);
                arr[c] = try mtl.Pipeline.init(device, lib, sym, false);
                built += 1;
            }
        }
        return out;
    }

    pub fn deinit(self: *NaxMoePipes) void {
        inline for (groups) |g| {
            for (&@field(self.*, g[0])) |p| p.deinit();
        }
        if (self.p128_i8_h4_mcg) |p| p.deinit();
        if (self.p64_i8_h4_mcg) |p| p.deinit();
        if (self.swiglu_rot_i8) |p| p.deinit();
        if (self.rot_quant_gu) |p| p.deinit();
        self.m16_sk2_h4_mcg.deinit();
        self.m8_sk2_h4_mcg.deinit();
        self.m1_sk2_h4_mcg.deinit();
        self.dense_sk4_m16_h6_mcg.deinit();
        self.dense_sk4_m16_h8_mcg.deinit();
        self.dense_sk8_m16_h6_mul1.deinit();
        self.dense_sk8_m16_h8_mul1.deinit();
        self.dense_sk4_h6_mcg.deinit();
        self.dense_sk4_h8_mcg.deinit();
        self.dense_sk8_h6_mcg.deinit();
        self.dense_sk8_h8_mcg.deinit();
        self.dense_sk8_h6_mul1.deinit();
        self.dense_sk8_h8_mul1.deinit();
        self.rot_out_add_rms_sk.deinit();
        self.rot_out_add_rms.deinit();
        self.rot_out_rms_rot_in_sk.deinit();
        self.rot_out_rms_rot_in.deinit();
        self.rot_out_silu_rot_in_sk.deinit();
        self.rot_out_silu_rot_in.deinit();
        self.rms_rot_in_part.deinit();
        self.rot_out_add_ss_sk.deinit();
        self.rot_out_bf16.deinit();
        self.rot_in_bf16.deinit();
        self.combine_sh_add_ss.deinit();
        self.combine_sh_add_rms_rot.deinit();
        self.combine_sh.deinit();
        self.combine.deinit();
        self.swiglu_rot.deinit();
        self.rot_in_gu.deinit();
        self.route_bucket_sk4.deinit();
        self.route_bucket_sk.deinit();
        self.route_bucket.deinit();
        self.bucket_plan.deinit();
    }
};

pub const Pipes = struct {
    proj: x3.Pipelines,
    fast: x3_fast.Pipelines,
    fast_decode: ?x3_fd.Pipelines = null,
    nax: ?x3_nax.Pipelines = null,
    nax_i8: ?x3_nax_i8.Pipelines = null,
    nax_moe: ?NaxMoePipes = null,
    tensorops: ?x3_to.Pipelines = null,
    tensorops_moe: ?x3_to_moe.Pipelines = null,

    pub fn load(device: mtl.Device) !Pipes {
        return loadWithLib(device, null);
    }

    pub fn loadWithLib(device: mtl.Device, lib_opt: ?mtl.Library) !Pipes {
        var proj = try x3.Pipelines.load(device);
        errdefer proj.deinit();
        var fast = try x3_fast.Pipelines.load(device);
        errdefer fast.deinit();
        var fd: ?x3_fd.Pipelines = x3_fd.Pipelines.load(device) catch |err| switch (err) {
            error.UnsupportedExl3Simd => null,
            else => return err,
        };
        errdefer if (fd) |*q| q.deinit();
        var nax: ?x3_nax.Pipelines = if (device.tensorUnits())
            x3_nax.Pipelines.load(device) catch null
        else
            null;
        errdefer if (nax) |*q| q.deinit();
        var nax_i8: ?x3_nax_i8.Pipelines = if (device.tensorUnits())
            x3_nax_i8.Pipelines.load(device) catch null
        else
            null;
        errdefer if (nax_i8) |*q| q.deinit();
        var nax_moe: ?NaxMoePipes = if (device.tensorUnits())
            if (lib_opt) |lib| NaxMoePipes.load(device, lib) catch null else null
        else
            null;
        errdefer if (nax_moe) |*q| q.deinit();
        var to: ?x3_to.Pipelines = if (device.tensorUnits())
            x3_to.Pipelines.loadWith(device, .turbo) catch null
        else
            null;
        errdefer if (to) |*q| q.deinit();
        var tom: ?x3_to_moe.Pipelines = if (device.tensorUnits())
            x3_to_moe.Pipelines.loadWith(device, .turbo) catch null
        else
            null;
        errdefer if (tom) |*q| q.deinit();
        return .{
            .proj = proj,
            .fast = fast,
            .fast_decode = fd,
            .nax = nax,
            .nax_i8 = nax_i8,
            .nax_moe = nax_moe,
            .tensorops = to,
            .tensorops_moe = tom,
        };
    }

    pub fn deinit(p: *Pipes) void {
        if (p.tensorops_moe) |*q| q.deinit();
        if (p.tensorops) |*q| q.deinit();
        if (p.nax_moe) |*q| q.deinit();
        if (p.nax_i8) |*q| q.deinit();
        if (p.nax) |*q| q.deinit();
        if (p.fast_decode) |*q| q.deinit();
        p.fast.deinit();
        p.proj.deinit();
    }
};

/// Estimate total K-repacked bytes for all dense, shared-expert, lm_head, and MTP EXL3 projections in `model`.
pub fn estimateDenseNaxBytes(model: anytype) usize {
    const addOne = struct {
        fn f(tot: *usize, lin: anytype) void {
            const m = lin.exl3 orelse return;
            if (x3_nax.FastKind.from(m.codebook, m.width.halves) == null) return;
            const b = x3_nax.repackedBytes(m.k, m.n, m.width) catch return;
            tot.* += align256(b);
        }
    }.f;
    var tot: usize = 0;
    addOne(&tot, model.lm_head);
    for (model.layers) |*lw| {
        addOne(&tot, lw.q_a);
        addOne(&tot, lw.q_b);
        addOne(&tot, lw.o_proj);
        switch (lw.mlp) {
            .dense => |dm| {
                addOne(&tot, dm.gate);
                addOne(&tot, dm.up);
                addOne(&tot, dm.down);
            },
            .moe => |mm| if (mm.shared) |sh_w| {
                addOne(&tot, sh_w.gate);
                addOne(&tot, sh_w.up);
                addOne(&tot, sh_w.down);
            },
        }
    }
    if (model.mtp) |*mw| {
        addOne(&tot, mw.eh_proj);
        addOne(&tot, mw.layer.q_a);
        addOne(&tot, mw.layer.q_b);
        addOne(&tot, mw.layer.o_proj);
        switch (mw.layer.mlp) {
            .dense => |dm| {
                addOne(&tot, dm.gate);
                addOne(&tot, dm.up);
                addOne(&tot, dm.down);
            },
            .moe => |mm| if (mm.shared) |sh_w| {
                addOne(&tot, sh_w.gate);
                addOne(&tot, sh_w.up);
                addOne(&tot, sh_w.down);
            },
        }
    }
    return tot;
}

/// One-shot GPU K-repack of all dense, shared-expert, lm_head, and MTP EXL3 matrices into one slab buffer.
pub fn repackDenseModel(device: mtl.Device, queue: mtl.Queue, p: *const Pipes, model: anytype) !u64 {
    const nax = if (p.nax) |*np| np else return 0;
    const total = estimateDenseNaxBytes(model);
    if (total == 0) return 0;

    const slab = try device.buffer(total, mtl.ResourceOptions.shared_untracked);
    errdefer slab.deinit();

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cmd = queue.commandBufferUnretained();
    const enc = cmd.compute(.serial);
    var cur: usize = 0;

    const packOne = struct {
        fn f(np: *const x3_nax.Pipelines, e: mtl.ComputeEncoder, sb: mtl.Buffer, off: *usize, lin: anytype) !void {
            const m = lin.exl3 orelse return;
            const kind = x3_nax.FastKind.from(m.codebook, m.width.halves) orelse return;
            const b = x3_nax.repackedBytes(m.k, m.n, m.width) catch return;
            try np.encodeRepack(e, m, sb, off.*);
            lin.nax = .{ .buf = sb, .off = off.*, .kind = kind };
            off.* += align256(b);
        }
    }.f;

    try packOne(nax, enc, slab, &cur, &model.lm_head);
    for (model.layers) |*lw| {
        try packOne(nax, enc, slab, &cur, &lw.q_a);
        try packOne(nax, enc, slab, &cur, &lw.q_b);
        try packOne(nax, enc, slab, &cur, &lw.o_proj);
        switch (lw.mlp) {
            .dense => |*dm| {
                try packOne(nax, enc, slab, &cur, &dm.gate);
                try packOne(nax, enc, slab, &cur, &dm.up);
                try packOne(nax, enc, slab, &cur, &dm.down);
            },
            .moe => |*mm| if (mm.shared) |*sh_w| {
                try packOne(nax, enc, slab, &cur, &sh_w.gate);
                try packOne(nax, enc, slab, &cur, &sh_w.up);
                try packOne(nax, enc, slab, &cur, &sh_w.down);
            },
        }
    }
    if (model.mtp) |*mw| {
        try packOne(nax, enc, slab, &cur, &mw.eh_proj);
        try packOne(nax, enc, slab, &cur, &mw.layer.q_a);
        try packOne(nax, enc, slab, &cur, &mw.layer.q_b);
        try packOne(nax, enc, slab, &cur, &mw.layer.o_proj);
        switch (mw.layer.mlp) {
            .dense => |*dm| {
                try packOne(nax, enc, slab, &cur, &dm.gate);
                try packOne(nax, enc, slab, &cur, &dm.up);
                try packOne(nax, enc, slab, &cur, &dm.down);
            },
            .moe => |*mm| if (mm.shared) |*sh_w| {
                try packOne(nax, enc, slab, &cur, &sh_w.gate);
                try packOne(nax, enc, slab, &cur, &sh_w.up);
                try packOne(nax, enc, slab, &cur, &sh_w.down);
            },
        }
    }
    enc.end();
    cmd.commit();
    cmd.wait();
    if (cmd.failure()) |_| return error.MetalCommandFailed;

    if (model.nax_slab) |old| old.deinit();
    model.nax_slab = slab;
    return @intCast(cur);
}

/// Scratch bytes needed for Metal 4 NAX K-contiguous routed MoE with `slots = rows * top_k`.
pub fn naxMoeScratchBytes(hidden: usize, moe_inter: usize, slots: usize) usize {
    const plan_b = align256(@sizeOf(NaxPlan));
    const pair_b = align256(slots * 4);
    const rot_g_b = align256(slots * hidden * 2);
    const rot_gu_or_dn_b = align256(@max(2 * rot_g_b, slots * hidden * 4));
    const sum_g_b = align256(slots * moe_inter * 4);
    const act_b = align256(slots * moe_inter * 2);
    return plan_b + 2 * pair_b + rot_gu_or_dn_b + 2 * sum_g_b + act_b;
}

/// Scratch bytes needed for EXL3 decode/fallback linear, prefill NAX, and overlapped MoE launches.
pub fn scratchBytes(c: *const cfg.Config) !usize {
    return scratchBytesFor(c, 2048);
}

pub fn scratchBytesFor(c: *const cfg.Config, max_rows_arg: u32) !usize {
    const max_rows_pf: usize = @max(@as(usize, max_rows_arg), 2048);
    const max_dense_k: usize = @max(@as(usize, c.heads) * c.v_dim, @max(c.dense_inter, c.hidden * 2));
    const max_dense_n: usize = @max(@as(usize, c.heads) * (c.nope + c.rope), @max(c.dense_inter, c.hidden));
    // Cover 16-row dense fallback (including Split-K partials up to 4x) and 16-row lm_head.
    const dense_16 = (try x3_fast.partialsOffset(max_dense_k, max_dense_n, 16)) + 4 * 16 * max_dense_n * 4;
    const dense_pf = @max(
        try x3.scratchBytes(max_dense_k, max_dense_n, max_rows_pf),
        try x3_nax_i8.scratchBytes(max_dense_k, max_dense_n, max_rows_pf),
    );
    const head_16 = @max(
        try x3.scratchBytes(c.hidden, c.vocab, 16),
        try x3_fast.partialsOffset(c.hidden, c.vocab, 16),
    );
    const sh_inter: usize = c.moe_inter * @max(c.shared_experts, 1);
    const wave_2 = 2 * x3_fast.align16(8 * @max(sh_inter, c.dense_inter) * 4);
    const fast_slots: usize = 8 * @as(usize, c.topk);
    const fast_moe = (try x3_fast.moeScratchBytes(c.hidden, c.moe_inter, fast_slots)) +
        x3_fast.align16(8 * sh_inter * 4) * 2 +
        (try x3.scratchBytes(c.hidden, sh_inter, 8)) +
        x3_fast.align16(8 * c.hidden * 4) + 65536;
    const nax_moe_pf = naxMoeScratchBytes(c.hidden, c.moe_inter, max_rows_pf * @as(usize, c.topk));
    const nax_moe_16_sh = naxMoeScratchBytes(c.hidden, c.moe_inter, 16 * @as(usize, c.topk)) +
        align256(16 * c.hidden * 2) * 2 + align256(16 * sh_inter * 4) * 8 + 65536;
    return @max(@max(@max(dense_16, dense_pf), head_16), @max(@max(wave_2, fast_moe), @max(nax_moe_pf, nax_moe_16_sh)));
}

fn viewBuf(buf: mtl.Buffer, off: usize) View {
    return .{ .buffer = buf, .offset = off };
}

/// Encode one EXL3 linear projection (0-ULP NAX m8..m64 / seq_128x64 when repacked, or fast dense fallback).
pub fn encodeLinear(
    p: *const Pipes,
    enc: mtl.ComputeEncoder,
    m: Matrix,
    x: mtl.Buffer,
    x_off: usize,
    y: mtl.Buffer,
    scratch: mtl.Buffer,
    rows: u32,
    f32_out: bool,
    allow_nax: bool,
) !void {
    return encodeLinearNax(p, enc, m, null, x, x_off, y, scratch, rows, f32_out, allow_nax);
}

pub fn encodeLinearNax(
    p: *const Pipes,
    enc: mtl.ComputeEncoder,
    m: Matrix,
    nax_opt: ?NaxRepack,
    x: mtl.Buffer,
    x_off: usize,
    y: mtl.Buffer,
    scratch: mtl.Buffer,
    rows: u32,
    f32_out: bool,
    allow_nax: bool,
) !void {
    if (rows == 0) return;
    const out_fmt: x3.Output = if (f32_out) .f32 else .bf16;
    const ob: usize = if (f32_out) 4 else 2;
    const x_v = viewBuf(x, x_off);
    const y_v = viewBuf(y, 0);
    const sc_v = viewBuf(scratch, 0);

    // K-contiguous Metal 4 NAX INT8 (W*A8) dense prefill path (rows >= 512, allow_nax == true):
    // 2x NAX TOP/s with SLC-resident 32 MiB W8 chunking + fused H_128/svh epilogue. Short prompts stay FP16 NAX.
    if (allow_nax and rows >= @max(x3_nax_i8.min_rows, 512) and m.k <= x3_nax_i8.max_k and (m.k % 128) == 0 and (m.n % 128) == 0 and m.codebook != .inst3) {
        if (nax_opt) |nr| if (p.nax_i8) |*ni8| {
            const min_sc = try x3_nax_i8.minScratchBytes(m.k, rows);
            if (min_sc <= scratch.length()) {
                const rs: x3.Rows = .{ .count = rows, .x_stride = m.k, .y_stride = m.n, .output = out_fmt };
                try ni8.encode(enc, m, nr.kind, nr.buf, nr.off, x_v, y_v, sc_v, rs);
                return;
            }
        };
    }

    // K-contiguous Metal 4 NAX path: handles ALL row counts without touching raw un-repacked disk trellises.
    // Decode/verify (!allow_nax) stays in <=16-row chunks (0-ULP SK=8 m8/m16); prefill uses m8..m64 + seq_128x64.
    if (nax_opt) |nr| if (p.nax) |*np| {
        var cap: u32 = if (allow_nax) @min(rows, 2048) else @min(rows, 16);
        while (cap > 1 and (try x3.scratchBytes(m.k, m.n, cap)) > scratch.length()) {
            cap = @max(1, cap / 2);
        }
        if ((try x3.scratchBytes(m.k, m.n, cap)) <= scratch.length()) {
            const pf_mode: x3_nax.PrefillMode = if (allow_nax) .seq_128x64 else .split_k4;
            var r: u32 = 0;
            while (r < rows) : (r += cap) {
                const n = @min(cap, rows - r);
                const rs: x3.Rows = .{ .count = n, .x_stride = m.k, .y_stride = m.n, .output = out_fmt };
                const rx = viewBuf(x, x_off + @as(usize, r) * m.k * 2);
                const ry = viewBuf(y, @as(usize, r) * m.n * ob);
                const rot = sc_v;
                const sums = viewBuf(scratch, try x3.rotatedBytes(m.k, n));
                if (p.nax_moe != null and (m.k % 128) == 0) {
                    encodeRotInBf16(&p.nax_moe.?, enc, m, rx, rot, n);
                } else {
                    try x3_nax.encodeRotateIn(&p.proj, enc, m, rx, rot, rs);
                }
                enc.barrier();
                try np.encodeMatmulPrefill(enc, m, nr.kind, nr.buf, nr.off, rot, sums, n, pf_mode);
                enc.barrier();
                try x3_nax.encodeRotateOut(&p.proj, enc, m, sums, ry, rs);
                enc.barrier();
            }
            return;
        }
    };

    if (allow_nax and rows >= 16) if (p.tensorops) |*to| {
        const rs: x3.Rows = .{ .count = rows, .x_stride = m.k, .y_stride = m.n, .output = out_fmt };
        if (try x3_to.encodeDense(to, enc, m, x_v, y_v, rs)) return;
    };

    if (rows <= 8) {
        if (x3_fast.dispatch.fastHalvesIdx(m.width.halves) != null) {
            const need = try x3_fast.partialsOffset(m.k, m.n, rows);
            if (need <= scratch.length()) {
                const rs: x3.Rows = .{ .count = rows, .x_stride = m.k, .y_stride = m.n, .output = out_fmt };
                try x3_fast.encode.encodeDense(&p.fast, enc, m, x_v, y_v, sc_v, rs, .{
                    .force_narrow = (m.n <= 8192),
                });
                return;
            }
        }
        if (p.fast_decode) |*fd| {
            if (x3_fd.eligible(m, rows) and (m.n % 128) == 0) {
                try x3_fd.encodeHybrid(fd, &p.proj, enc, m, x_v, y_v, sc_v, rows, f32_out, true);
                return;
            }
        }
    }

    // Chunked Metal 3.2 fast dense fallback (handles rows > 8 when NAX off, or non-fast widths).
    const step: u32 = @min(rows, 16);
    var r: u32 = 0;
    while (r < rows) : (r += step) {
        const n = @min(step, rows - r);
        const rs: x3.Rows = .{ .count = n, .x_stride = m.k, .y_stride = m.n, .output = out_fmt };
        const rx = viewBuf(x, x_off + @as(usize, r) * m.k * 2);
        const ry = viewBuf(y, @as(usize, r) * m.n * ob);
        const need = try x3_fast.partialsOffset(m.k, m.n, n);
        if (need <= scratch.length()) {
            try x3_fast.encode.encodeDense(&p.fast, enc, m, rx, ry, sc_v, rs, .{});
        } else {
            try x3.encode(&p.proj, enc, m, rx, ry, sc_v, rs);
            enc.barrier();
        }
    }
}

/// Return the Split-K dense NAX pipeline and threadgroup width for `m` when eligible, or null.
pub fn denseSkPipeAndThr(nm: *const NaxMoePipes, m: Matrix, use_m16: bool) ?struct { pipe: mtl.Pipeline, thr: usize } {
    if ((m.k % 256) != 0 or (m.n % 32) != 0) return null;
    return switch (m.codebook) {
        .mul1 => switch (m.width.halves) {
            8 => .{ .pipe = if (use_m16) nm.dense_sk8_m16_h8_mul1 else nm.dense_sk8_h8_mul1, .thr = 256 },
            6 => .{ .pipe = if (use_m16) nm.dense_sk8_m16_h6_mul1 else nm.dense_sk8_h6_mul1, .thr = 256 },
            else => null,
        },
        .mcg => switch (m.width.halves) {
            8 => .{ .pipe = if (use_m16) nm.dense_sk4_m16_h8_mcg else nm.dense_sk4_h8_mcg, .thr = 128 },
            6 => .{ .pipe = if (use_m16) nm.dense_sk4_m16_h6_mcg else nm.dense_sk4_h6_mcg, .thr = 128 },
            else => null,
        },
        .inst3 => null,
    };
}

/// Return the Split-K dense NAX pipeline for `m` when eligible (mul1/mcg h6/h8, K divisible by 256), or null.
pub fn denseSkPipe(nm: *const NaxMoePipes, m: Matrix) ?mtl.Pipeline {
    const pt = denseSkPipeAndThr(nm, m, false) orelse return null;
    return pt.pipe;
}

/// Split-K dense Metal 4 NAX EXL3 matmul -> FP32 partials [k_splits, rows, N] (0-ULP row-invariant across rows=1..16).
pub fn encodeDenseSk(
    nm: *const NaxMoePipes,
    enc: mtl.ComputeEncoder,
    m: Matrix,
    nr: NaxRepack,
    x_rot: View,
    partials: View,
    rows: u32,
    k_splits: u32,
) bool {
    const use_m16 = rows > 8;
    const pt = denseSkPipeAndThr(nm, m, use_m16) orelse return false;
    if (rows == 0 or k_splits == 0) return false;
    const z_tiles: u32 = if (use_m16) (rows + 15) / 16 else (rows + 7) / 8;
    enc.setPipeline(pt.pipe);
    enc.setBuffer(x_rot.buffer, x_rot.offset, 0);
    enc.setBuffer(nr.buf, nr.off, 1);
    enc.setBuffer(partials.buffer, partials.offset, 2);
    enc.setValue(DenseSkArgs{ .rows = rows, .k = @intCast(m.k), .n = @intCast(m.n), .k_splits = k_splits }, 3);
    enc.dispatchGroups(.{ .width = m.n / 32, .height = k_splits, .depth = z_tiles }, .{ .width = pt.thr });
    return true;
}

/// Fast 1-SG zero-barrier EXL3 dense rot_in BF16 -> FP16 (0-ULP).
pub fn encodeRotInBf16(
    nm: *const NaxMoePipes,
    enc: mtl.ComputeEncoder,
    m: Matrix,
    x: View,
    rot: View,
    rows: u32,
) void {
    const fa: FuseArgs = .{
        .rows = rows,
        .dim = @intCast(m.k),
        .sv_g_signs = 0,
        .sv_u_signs = 0,
        .su_d_signs = @intFromBool(m.suh_format == .packed_signs),
        .has_bias_g = 0,
        .has_bias_u = 0,
        .write_norm = 0,
        .eps = 0.0,
    };
    enc.setPipeline(nm.rot_in_bf16);
    enc.setBuffer(x.buffer, x.offset, 0);
    enc.setBuffer(m.suh.buffer, m.suh.offset, 1);
    enc.setBuffer(rot.buffer, rot.offset, 2);
    enc.setValue(fa, 3);
    enc.dispatchGroups(.{ .width = m.k / 128, .height = rows, .depth = 1 }, .{ .width = 32 });
}

/// Full-GPU 2-pass split-block o_proj rot_out + residual add + post_norm RMSNorm (48*rows TGs, 0-ULP).
pub fn encodeRotOutAddRms2Pass(
    nm: *const NaxMoePipes,
    enc: mtl.ComputeEncoder,
    m: Matrix,
    sums: View,
    residual: mtl.Buffer,
    norm_w: mtl.Buffer,
    norm_w_off: usize,
    x_norm: mtl.Buffer,
    part_ss: View,
    rows: u32,
    eps: f32,
    k_splits: u32,
) void {
    const bg = m.bias orelse m.svh;
    const fa1: FuseArgs = .{
        .rows = rows,
        .dim = @intCast(m.n),
        .sv_g_signs = @intFromBool(m.svh_format == .packed_signs),
        .sv_u_signs = 0,
        .su_d_signs = 0,
        .has_bias_g = @intFromBool(m.bias != null),
        .has_bias_u = 0,
        .write_norm = 1,
        .eps = eps,
        .pad0 = k_splits,
        .pad1 = 1,
    };
    const fa2: FuseArgs = .{
        .rows = rows,
        .dim = @intCast(m.n),
        .sv_g_signs = 0,
        .sv_u_signs = 0,
        .su_d_signs = 0,
        .has_bias_g = 0,
        .has_bias_u = 0,
        .write_norm = 1,
        .eps = eps,
        .pad0 = 0,
        .pad1 = 0,
    };
    enc.setPipeline(nm.rot_out_add_ss_sk);
    enc.setBuffer(sums.buffer, sums.offset, 0);
    enc.setBuffer(m.svh.buffer, m.svh.offset, 1);
    enc.setBuffer(bg.buffer, bg.offset, 2);
    enc.setBuffer(residual, 0, 3);
    enc.setBuffer(part_ss.buffer, part_ss.offset, 4);
    enc.setValue(fa1, 5);
    enc.dispatchGroups(.{ .width = m.n / 128, .height = rows, .depth = 1 }, .{ .width = 32 });
    enc.barrier();
    enc.setPipeline(nm.rms_rot_in_part);
    enc.setBuffer(residual, 0, 0);
    enc.setBuffer(part_ss.buffer, part_ss.offset, 1);
    enc.setBuffer(norm_w, norm_w_off, 2);
    enc.setBuffer(m.svh.buffer, m.svh.offset, 3);
    enc.setBuffer(x_norm, 0, 4);
    enc.setBuffer(x_norm, 0, 5);
    enc.setValue(fa2, 6);
    enc.dispatchGroups(.{ .width = m.n / 128, .height = rows, .depth = 1 }, .{ .width = 32 });
}

/// Fast 1-SG zero-barrier EXL3 dense rot_out -> BF16 (0-ULP).
pub fn encodeRotOutBf16(
    nm: *const NaxMoePipes,
    enc: mtl.ComputeEncoder,
    m: Matrix,
    sums: View,
    out: mtl.Buffer,
    rows: u32,
) void {
    const bg = m.bias orelse m.svh;
    const fa: FuseArgs = .{
        .rows = rows,
        .dim = @intCast(m.n),
        .sv_g_signs = @intFromBool(m.svh_format == .packed_signs),
        .sv_u_signs = 0,
        .su_d_signs = 0,
        .has_bias_g = @intFromBool(m.bias != null),
        .has_bias_u = 0,
        .write_norm = 0,
        .eps = 0.0,
    };
    enc.setPipeline(nm.rot_out_bf16);
    enc.setBuffer(sums.buffer, sums.offset, 0);
    enc.setBuffer(m.svh.buffer, m.svh.offset, 1);
    enc.setBuffer(bg.buffer, bg.offset, 2);
    enc.setBuffer(out, 0, 3);
    enc.setValue(fa, 4);
    enc.dispatchGroups(.{ .width = m.n / 128, .height = rows, .depth = 1 }, .{ .width = 32 });
}

pub const CombFuseArgs = extern struct {
    sh_sv_signs: u32,
    sh_has_bias: u32,
    sh_ks: u32,
    qa_su_signs: u32,
    eps: f32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

pub const NextLayerFuse = struct {
    residual: mtl.Buffer,
    norm_w: mtl.Buffer,
    norm_w_off: usize,
    x_norm: mtl.Buffer,
    qa: Matrix,
    qa_rot: mtl.Buffer,
    eps: f32,
};

/// Fused dense/shared gate+up rot_out -> BF16 SiLU-mul -> down rot_in (no trailing barrier, 0-ULP).
pub fn encodeRotOutSiluRotIn(
    nm: *const NaxMoePipes,
    enc: mtl.ComputeEncoder,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    sums_g: View,
    sums_u: View,
    rot_d: View,
    rows: u32,
) void {
    encodeRotOutSiluRotInSk(nm, enc, gate, up, down, sums_g, sums_u, rot_d, rows, 1);
}

pub fn encodeRotOutSiluRotInSk(
    nm: *const NaxMoePipes,
    enc: mtl.ComputeEncoder,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    sums_g: View,
    sums_u: View,
    rot_d: View,
    rows: u32,
    k_splits: u32,
) void {
    const bg = gate.bias orelse gate.svh;
    const bu = up.bias orelse up.svh;
    const fa: FuseArgs = .{
        .rows = rows,
        .dim = @intCast(gate.n),
        .sv_g_signs = @intFromBool(gate.svh_format == .packed_signs),
        .sv_u_signs = @intFromBool(up.svh_format == .packed_signs),
        .su_d_signs = @intFromBool(down.suh_format == .packed_signs),
        .has_bias_g = @intFromBool(gate.bias != null),
        .has_bias_u = @intFromBool(up.bias != null),
        .write_norm = 0,
        .eps = 0.0,
        .pad0 = k_splits,
    };
    enc.setPipeline(if (k_splits > 1) nm.rot_out_silu_rot_in_sk else nm.rot_out_silu_rot_in);
    enc.setBuffer(sums_g.buffer, sums_g.offset, 0);
    enc.setBuffer(sums_u.buffer, sums_u.offset, 1);
    enc.setBuffer(gate.svh.buffer, gate.svh.offset, 2);
    enc.setBuffer(up.svh.buffer, up.svh.offset, 3);
    enc.setBuffer(down.suh.buffer, down.suh.offset, 4);
    enc.setBuffer(bg.buffer, bg.offset, 5);
    enc.setBuffer(bu.buffer, bu.offset, 6);
    enc.setBuffer(rot_d.buffer, rot_d.offset, 7);
    enc.setValue(fa, 8);
    enc.dispatchGroups(.{ .width = gate.n / 128, .height = rows, .depth = 1 }, .{ .width = 32 });
}

/// Fused q_a rot_out + q_a_layernorm (+ optional q_a_norm write) + q_b rot_in (no trailing barrier, 0-ULP).
pub fn encodeRotOutRmsRotIn(
    nm: *const NaxMoePipes,
    enc: mtl.ComputeEncoder,
    q_a: Matrix,
    q_b: Matrix,
    norm_w_buf: mtl.Buffer,
    norm_w_off: usize,
    sums_qa: View,
    q_a_norm: mtl.Buffer,
    q_b_rot: View,
    rows: u32,
    eps: f32,
    write_norm: bool,
) void {
    encodeRotOutRmsRotInSk(nm, enc, q_a, q_b, norm_w_buf, norm_w_off, sums_qa, q_a_norm, q_b_rot, rows, eps, write_norm, 1);
}

pub fn encodeRotOutRmsRotInSk(
    nm: *const NaxMoePipes,
    enc: mtl.ComputeEncoder,
    q_a: Matrix,
    q_b: Matrix,
    norm_w_buf: mtl.Buffer,
    norm_w_off: usize,
    sums_qa: View,
    q_a_norm: mtl.Buffer,
    q_b_rot: View,
    rows: u32,
    eps: f32,
    write_norm: bool,
    k_splits: u32,
) void {
    const bg = q_a.bias orelse q_a.svh;
    const fa: FuseArgs = .{
        .rows = rows,
        .dim = @intCast(q_a.n),
        .sv_g_signs = @intFromBool(q_a.svh_format == .packed_signs),
        .sv_u_signs = 0,
        .su_d_signs = @intFromBool(q_b.suh_format == .packed_signs),
        .has_bias_g = @intFromBool(q_a.bias != null),
        .has_bias_u = 0,
        .write_norm = @intFromBool(write_norm),
        .eps = eps,
        .pad0 = k_splits,
    };
    enc.setPipeline(if (k_splits > 1) nm.rot_out_rms_rot_in_sk else nm.rot_out_rms_rot_in);
    enc.setBuffer(sums_qa.buffer, sums_qa.offset, 0);
    enc.setBuffer(q_a.svh.buffer, q_a.svh.offset, 1);
    enc.setBuffer(bg.buffer, bg.offset, 2);
    enc.setBuffer(norm_w_buf, norm_w_off, 3);
    enc.setBuffer(q_b.suh.buffer, q_b.suh.offset, 4);
    enc.setBuffer(q_a_norm, 0, 5);
    enc.setBuffer(q_b_rot.buffer, q_b_rot.offset, 6);
    enc.setValue(fa, 7);
    enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 512 });
}

/// Fused o_proj rot_out + residual += bf16(o_proj) + post_norm RMSNorm -> x_norm (no trailing barrier, 0-ULP).
pub fn encodeRotOutAddRms(
    nm: *const NaxMoePipes,
    enc: mtl.ComputeEncoder,
    o_proj: Matrix,
    sums_o: View,
    residual: mtl.Buffer,
    norm_w_buf: mtl.Buffer,
    norm_w_off: usize,
    x_norm: mtl.Buffer,
    rows: u32,
    eps: f32,
) void {
    encodeRotOutAddRmsSk(nm, enc, o_proj, sums_o, residual, norm_w_buf, norm_w_off, x_norm, rows, eps, 1);
}

pub fn encodeRotOutAddRmsSk(
    nm: *const NaxMoePipes,
    enc: mtl.ComputeEncoder,
    o_proj: Matrix,
    sums_o: View,
    residual: mtl.Buffer,
    norm_w_buf: mtl.Buffer,
    norm_w_off: usize,
    x_norm: mtl.Buffer,
    rows: u32,
    eps: f32,
    k_splits: u32,
) void {
    const bg = o_proj.bias orelse o_proj.svh;
    const fa: FuseArgs = .{
        .rows = rows,
        .dim = @intCast(o_proj.n),
        .sv_g_signs = @intFromBool(o_proj.svh_format == .packed_signs),
        .sv_u_signs = 0,
        .su_d_signs = 0,
        .has_bias_g = @intFromBool(o_proj.bias != null),
        .has_bias_u = 0,
        .write_norm = 0,
        .eps = eps,
        .pad0 = k_splits,
    };
    enc.setPipeline(if (k_splits > 1) nm.rot_out_add_rms_sk else nm.rot_out_add_rms);
    enc.setBuffer(sums_o.buffer, sums_o.offset, 0);
    enc.setBuffer(o_proj.svh.buffer, o_proj.svh.offset, 1);
    enc.setBuffer(bg.buffer, bg.offset, 2);
    enc.setBuffer(residual, 0, 3);
    enc.setBuffer(norm_w_buf, norm_w_off, 4);
    enc.setBuffer(x_norm, 0, 5);
    enc.setValue(fa, 6);
    enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 512 });
}

/// Encode an EXL3 dense MLP (gate + up, unclamped BF16 SiLU-mul, down) with optional NAX repacks.
pub fn encodeDenseMlp(
    p: *const Pipes,
    enc: mtl.ComputeEncoder,
    k: anytype,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    gate_nax: ?NaxRepack,
    up_nax: ?NaxRepack,
    down_nax: ?NaxRepack,
    x: mtl.Buffer,
    mlp_g: mtl.Buffer,
    mlp_u: mtl.Buffer,
    mlp_act: mtl.Buffer,
    out: mtl.Buffer,
    scratch: mtl.Buffer,
    rows: u32,
    allow_nax: bool,
) !void {
    if (rows == 0) return;
    // Overlap gate + up K-repacked NAX stages (+ fused rot_out_silu_rot_in when down is NAX).
    // On decode (!allow_nax), chunk rows in <=16-row slices so rows=1..512 share 100% 0-ULP identical reduction order!
    if (gate_nax != null and up_nax != null and p.nax != null and (!allow_nax or rows <= 64)) {
        const chunk_cap: u32 = if (allow_nax) @min(rows, 64) else @min(rows, 16);
        const rot_b = align256(try x3.rotatedBytes(gate.k, chunk_cap));
        const sum_b = align256(try x3_nax.sumsBytes(gate.n, chunk_cap));
        if (down_nax != null and p.nax_moe != null and gate.n == up.n and gate.n == down.k and (gate.n % 128) == 0) {
            const nm = &p.nax_moe.?;
            const gu_ks: u32 = if (!allow_nax and denseSkPipe(nm, gate) != null and denseSkPipe(nm, up) != null)
                (if (gate.n <= 2048 and gate.k >= 6144) @as(u32, 4) else if (gate.n <= 6144) @as(u32, 2) else @as(u32, 1))
            else
                1;
            const rot_d_b = align256(try x3.rotatedBytes(down.k, chunk_cap));
            const sum_d_b = align256(try x3_nax.sumsBytes(down.n, chunk_cap));
            const sum_gu_b = align256(gu_ks * (try x3_nax.sumsBytes(gate.n, chunk_cap)));
            const base_s = @max(2 * rot_b, rot_d_b);
            if (@max(base_s + 2 * sum_gu_b, rot_d_b + sum_d_b) <= scratch.length()) {
                const np = &p.nax.?;
                const nr_g = gate_nax.?;
                const nr_u = up_nax.?;
                const nr_d = down_nax.?;
                var r_off: u32 = 0;
                while (r_off < rows) {
                    const take = @min(rows - r_off, chunk_cap);
                    const rs_gu: x3.Rows = .{ .count = take, .x_stride = gate.k, .y_stride = gate.n, .output = .bf16 };
                    const rs_dn: x3.Rows = .{ .count = take, .x_stride = down.k, .y_stride = down.n, .output = .bf16 };
                    const x_v = viewBuf(x, @as(usize, r_off) * gate.k * 2);
                    const out_v = viewBuf(out, @as(usize, r_off) * down.n * 2);
                    const rg = viewBuf(scratch, 0);
                    const ru = viewBuf(scratch, rot_b);
                    const sg = viewBuf(scratch, base_s);
                    const su = viewBuf(scratch, base_s + sum_gu_b);
                    const rd = viewBuf(scratch, 0);
                    const sd = viewBuf(scratch, rot_d_b);
                    if ((gate.k % 128) == 0) {
                        encodeRotInBf16(nm, enc, gate, x_v, rg, take);
                        encodeRotInBf16(nm, enc, up, x_v, ru, take);
                    } else {
                        try x3_nax.encodeRotateIn(&p.proj, enc, gate, x_v, rg, rs_gu);
                        try x3_nax.encodeRotateIn(&p.proj, enc, up, x_v, ru, rs_gu);
                    }
                    enc.barrier();
                    if (gu_ks > 1) {
                        _ = encodeDenseSk(nm, enc, gate, nr_g, rg, sg, take, gu_ks);
                        _ = encodeDenseSk(nm, enc, up, nr_u, ru, su, take, gu_ks);
                    } else {
                        try np.encodeMatmul(enc, gate, nr_g.kind, nr_g.buf, nr_g.off, rg, sg, take);
                        try np.encodeMatmul(enc, up, nr_u.kind, nr_u.buf, nr_u.off, ru, su, take);
                    }
                    enc.barrier();
                    encodeRotOutSiluRotInSk(nm, enc, gate, up, down, sg, su, rd, take, gu_ks);
                    enc.barrier();
                    if (!allow_nax and take <= 16 and encodeDenseSk(nm, enc, down, nr_d, rd, sd, take, 1)) {} else {
                        try np.encodeMatmul(enc, down, nr_d.kind, nr_d.buf, nr_d.off, rd, sd, take);
                    }
                    enc.barrier();
                    if ((down.n % 128) == 0 and out_v.offset == 0) {
                        encodeRotOutBf16(nm, enc, down, sd, out_v.buffer, take);
                    } else {
                        try x3_nax.encodeRotateOut(&p.proj, enc, down, sd, out_v, rs_dn);
                    }
                    enc.barrier();
                    r_off += take;
                }
                return;
            }
        }
        if (rows <= chunk_cap and 2 * (rot_b + sum_b) <= scratch.length()) {
            const np = &p.nax.?;
            const nr_g = gate_nax.?;
            const nr_u = up_nax.?;
            const rs: x3.Rows = .{ .count = rows, .x_stride = gate.k, .y_stride = gate.n, .output = .bf16 };
            const rg = viewBuf(scratch, 0);
            const ru = viewBuf(scratch, rot_b);
            const sg = viewBuf(scratch, 2 * rot_b);
            const su = viewBuf(scratch, 2 * rot_b + sum_b);
            try x3_nax.encodeRotateIn(&p.proj, enc, gate, viewBuf(x, 0), rg, rs);
            try x3_nax.encodeRotateIn(&p.proj, enc, up, viewBuf(x, 0), ru, rs);
            enc.barrier();
            try np.encodeMatmul(enc, gate, nr_g.kind, nr_g.buf, nr_g.off, rg, sg, rows);
            try np.encodeMatmul(enc, up, nr_u.kind, nr_u.buf, nr_u.off, ru, su, rows);
            enc.barrier();
            try x3_nax.encodeRotateOut(&p.proj, enc, gate, sg, viewBuf(mlp_g, 0), rs);
            try x3_nax.encodeRotateOut(&p.proj, enc, up, su, viewBuf(mlp_u, 0), rs);
            enc.barrier();
            try k.encodeSiluMul(enc, mlp_g, mlp_u, mlp_act, rows, @intCast(gate.n));
            enc.barrier();
            try encodeLinearNax(p, enc, down, down_nax, mlp_act, 0, out, scratch, rows, false, allow_nax);
            return;
        }
    }
    if (gate_nax == null and up_nax == null and rows <= 8 and !allow_nax and x3_fast.dispatch.fastHalvesIdx(gate.width.halves) == null) if (p.fast_decode) |*fd| {
        if (x3_fd.eligible(gate, rows) and x3_fd.eligible(up, rows) and gate.n % 128 == 0 and up.n % 128 == 0) {
            const items = [_]x3_fd.WaveItem{
                .{ .m = gate, .in = viewBuf(x, 0), .out = viewBuf(mlp_g, 0) },
                .{ .m = up, .in = viewBuf(x, 0), .out = viewBuf(mlp_u, 0) },
            };
            try x3_fd.encodeWave(fd, &p.proj, enc, &items, rows, viewBuf(scratch, 0), true);
            try k.encodeSiluMul(enc, mlp_g, mlp_u, mlp_act, rows, @intCast(gate.n));
            enc.barrier();
            try encodeLinearNax(p, enc, down, down_nax, mlp_act, 0, out, scratch, rows, false, allow_nax);
            return;
        }
    };
    try encodeLinearNax(p, enc, gate, gate_nax, x, 0, mlp_g, scratch, rows, false, allow_nax);
    try encodeLinearNax(p, enc, up, up_nax, x, 0, mlp_u, scratch, rows, false, allow_nax);
    try k.encodeSiluMul(enc, mlp_g, mlp_u, mlp_act, rows, @intCast(gate.n));
    enc.barrier();
    try encodeLinearNax(p, enc, down, down_nax, mlp_act, 0, out, scratch, rows, false, allow_nax);
}

fn planMulti(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, descriptors: View, routes: View, plan: View, a: x3_fast.FastArgs) void {
    e.setPipeline(fp.moe_multi_plan);
    e.setBuffer(routes.buffer, routes.offset, 0);
    e.setBuffer(descriptors.buffer, descriptors.offset, 1);
    e.setBuffer(plan.buffer, plan.offset, 2);
    e.setValue(a, 3);
    e.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
}

fn routedPass(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, rot: View, descriptors: View, routes: View, sums: View, a: x3_fast.FastArgs, h5_mcg: bool) void {
    const wide = x3_fast.encode.routed32_default and a.n % 32 == 0;
    e.setPipeline(if (wide) (if (h5_mcg) fp.routed_h5mcg32 else fp.routed_narrow32) else fp.routed_narrow);
    e.setBuffer(rot.buffer, rot.offset, 0);
    e.setBuffer(descriptors.buffer, descriptors.offset, 1);
    e.setBuffer(routes.buffer, routes.offset, 2);
    e.setBuffer(sums.buffer, sums.offset, 3);
    e.setValue(a, 4);
    e.setBuffer(fp.codebook_table, 0, 5);
    e.dispatchGroups(.{ .width = if (wide) a.n / 32 else a.n / 16, .height = a.rows }, .{ .width = 256 });
    e.barrier();
}

fn routedPassMulti(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, rot: View, descriptors: View, plan: View, sums: View, a: x3_fast.FastArgs) void {
    inline for (0..5) |bi| {
        e.setPipeline(fp.moe_multi_buckets[bi]);
        e.setBuffer(rot.buffer, rot.offset, 0);
        e.setBuffer(descriptors.buffer, descriptors.offset, 1);
        e.setBuffer(plan.buffer, plan.offset, 2);
        e.setBuffer(sums.buffer, sums.offset, 3);
        e.setValue(a, 4);
        e.setBuffer(fp.codebook_table, 0, 5);
        e.dispatchIndirect(plan.buffer, plan.offset + bi * 16, .{ .width = 256 });
    }
    e.barrier();
}

fn routedPassRows(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, rot: View, descriptors: View, plan: View, sums: View, a: x3_fast.FastArgs) void {
    inline for (0..4) |bi| {
        e.setPipeline(fp.moe_rows[bi]);
        e.setBuffer(rot.buffer, rot.offset, 0);
        e.setBuffer(descriptors.buffer, descriptors.offset, 1);
        e.setBuffer(plan.buffer, plan.offset, 2);
        e.setBuffer(sums.buffer, sums.offset, 3);
        e.setValue(a, 4);
        if (bi == 0) e.setBuffer(fp.codebook_table, 0, 5);
        e.dispatchIndirect(plan.buffer, plan.offset + bi * 16, .{ .width = 256 });
    }
    e.barrier();
}

fn rotateInRouted(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, x: View, rot: View, a: x3_fast.FastArgs, input_ids: View, routes: View, descriptors: View) void {
    e.setPipeline(fp.rotate_in);
    e.setBuffer(x.buffer, x.offset, 0);
    e.setBuffer(rot.buffer, rot.offset, 1);
    e.setBuffer(rot.buffer, rot.offset, 2);
    e.setValue(a, 3);
    e.setBuffer(input_ids.buffer, input_ids.offset, 4);
    e.setBuffer(routes.buffer, routes.offset, 5);
    e.setBuffer(descriptors.buffer, descriptors.offset, 6);
    const width: usize = (a.k / 128 + 3) / 4;
    e.dispatchGroups(.{ .width = width, .height = a.rows }, .{ .width = 128 });
    e.barrier();
}

fn fastMoEChunk(
    fp: *const x3_fast.Pipelines,
    enc: mtl.ComputeEncoder,
    ml: MoeLayer,
    x: View,
    picks: View,
    wts: View,
    shared_down: View,
    has_shared: bool,
    out: View,
    scratch: mtl.Buffer,
    rows: u32,
    hidden: u32,
    inter: u32,
    topk: u32,
) !void {
    const slots: usize = @as(usize, rows) * topk;
    const gu_slots: usize = slots * 2;
    const gu_part = try x3_fast.partialsOffset(hidden, inter, gu_slots);
    const dn_part = try x3_fast.partialsOffset(inter, hidden, slots);
    const plan_tail = @max(gu_part + x3_fast.moe_plan_bytes, dn_part + x3_fast.moe_plan_bytes);
    const plan_off = plan_tail - x3_fast.moe_plan_bytes;
    const routes_bytes = x3_fast.align16(gu_slots * 4);
    if (plan_tail + 2 * routes_bytes > scratch.length()) return error.ScratchTooSmall;

    const base = viewBuf(scratch, 0);
    const fused_ids = viewBuf(scratch, plan_tail);
    const fused_sources = viewBuf(scratch, plan_tail + routes_bytes);
    const gu_plan = viewBuf(scratch, plan_off);
    const dn_plan = viewBuf(scratch, plan_off + 4096);
    const rows_plans = viewBuf(scratch, plan_off);
    const rows_dn_plan = rows_plans;
    const rows_gu_plan = viewBuf(scratch, plan_off + x3_fast.moe_rows_plan_bytes);
    const gu_sums_off = try x3_fast.sumsOffset(hidden, gu_slots);
    const dn_sums_off = try x3_fast.sumsOffset(inter, slots);
    const gu_sums_gate = viewBuf(scratch, gu_sums_off);
    const gu_sums_up = viewBuf(scratch, gu_sums_off + slots * inter * 4);
    const dn_sums = viewBuf(scratch, dn_sums_off);
    const gate_desc = ml.gateView();
    const down_desc = ml.downView();
    const use_multi = rows >= 2 and gu_slots <= 128 and slots <= 128 and !ml.no_mul1;
    const use_rows = !use_multi and rows >= 2 and ml.all_h5_mcg and
        slots <= x3_fast.moe_rows_max_slots and (hidden % 32) == 0 and (inter % 32) == 0;

    x3_fast.encode.encodeGateUpRoutes(fp, enc, picks, fused_ids, fused_sources, .{
        .rows = rows,
        .picks = topk,
        .experts = ml.count,
    });

    const a_gu: x3_fast.FastArgs = .{
        .k = hidden,
        .n = inter,
        .rows = @intCast(gu_slots),
        .halves = 0,
        .codebook = 0,
        .su_signs = 0,
        .sv_signs = 0,
        .has_bias = 0,
        .output_f32 = 0,
        .input_ids = 1,
        .output_ids = 0,
        .routed = 1,
        .expert_id = 0,
        .repeat = 1,
        .indexed = 1,
        .experts = ml.count * 2,
        .splits = 1,
        .x_stride = hidden,
        .y_stride = inter,
        .tile_k_stride = 0,
        .tile_n_stride = 0,
    };
    const a_dn: x3_fast.FastArgs = .{
        .k = inter,
        .n = hidden,
        .rows = @intCast(slots),
        .halves = 0,
        .codebook = 0,
        .su_signs = 0,
        .sv_signs = 0,
        .has_bias = 0,
        .output_f32 = 0,
        .input_ids = 0,
        .output_ids = 0,
        .routed = 1,
        .expert_id = 0,
        .repeat = 1,
        .indexed = 1,
        .experts = ml.count,
        .splits = 1,
        .x_stride = inter,
        .y_stride = hidden,
        .tile_k_stride = 0,
        .tile_n_stride = 0,
    };

    if (use_multi) {
        planMulti(fp, enc, gate_desc, fused_ids, gu_plan, a_gu);
        planMulti(fp, enc, down_desc, picks, dn_plan, a_dn);
    } else if (use_rows) {
        try x3_fast.encode.encodeRowsPlan(fp, enc, picks, rows_plans, .{
            .slots = @intCast(slots),
            .experts = ml.count,
            .gu_n = inter,
            .dn_n = hidden,
        });
    }
    rotateInRouted(fp, enc, x, base, a_gu, fused_sources, fused_ids, gate_desc);

    if (use_multi)
        routedPassMulti(fp, enc, base, gate_desc, gu_plan, gu_sums_gate, a_gu)
    else if (use_rows)
        routedPassRows(fp, enc, base, gate_desc, rows_gu_plan, gu_sums_gate, a_gu)
    else
        routedPass(fp, enc, base, gate_desc, fused_ids, gu_sums_gate, a_gu, ml.all_h5_mcg);

    x3_fast.encode.encodeRotSwiGLUPreRotate(fp, enc, gu_sums_gate, gu_sums_up, wts, picks, fused_ids, gate_desc, down_desc, base, .{
        .rows = @intCast(slots),
        .k = inter,
        .weighted = 1,
        .experts = ml.count,
        .gateup_experts = ml.count * 2,
        .up_row_off = @intCast(slots),
        .act_quant = 0,
        .limit = std.math.inf(f32),
    });

    if (use_multi)
        routedPassMulti(fp, enc, base, down_desc, dn_plan, dn_sums, a_dn)
    else if (use_rows)
        routedPassRows(fp, enc, base, down_desc, rows_dn_plan, dn_sums, a_dn)
    else
        routedPass(fp, enc, base, down_desc, picks, dn_sums, a_dn, ml.all_h5_mcg);

    x3_fast.encode.encodeRotCombine(fp, enc, dn_sums, shared_down, picks, down_desc, out, .{
        .rows = rows,
        .n = hidden,
        .picks = topk,
        .experts = ml.count,
        .shared_stride = hidden,
        .y_stride = hidden,
        .has_shared = @intFromBool(has_shared),
    });
}

pub fn encodeRoutedFastChunk(
    fp: *const x3_fast.Pipelines,
    enc: mtl.ComputeEncoder,
    ml: MoeLayer,
    x: View,
    picks: View,
    wts: View,
    shared_down: View,
    has_shared: bool,
    out: View,
    scratch: mtl.Buffer,
    rows: u32,
    hidden: u32,
    inter: u32,
    topk: u32,
) !void {
    return fastMoEChunk(fp, enc, ml, x, picks, wts, shared_down, has_shared, out, scratch, rows, hidden, inter, topk);
}

fn denseFastArgs(m: Matrix, rows: u32, f32_out: bool) !x3_fast.FastArgs {
    return .{
        .k = @intCast(m.k),
        .n = @intCast(m.n),
        .rows = rows,
        .halves = m.width.halves,
        .codebook = @intCast(@backingInt(m.codebook)),
        .su_signs = @intFromBool(m.suh_format == .packed_signs),
        .sv_signs = @intFromBool(m.svh_format == .packed_signs),
        .has_bias = @intFromBool(m.bias != null),
        .output_f32 = @intFromBool(f32_out),
        .input_ids = 0,
        .output_ids = 0,
        .routed = 0,
        .expert_id = 0,
        .repeat = 1,
        .indexed = 0,
        .experts = 0,
        .splits = 1,
        .x_stride = @intCast(m.k),
        .y_stride = @intCast(m.n),
        .tile_k_stride = try m.kStride(),
        .tile_n_stride = m.nStride(),
    };
}

fn rotateInDenseNB(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, m: Matrix, x: View, rot: View, a: x3_fast.FastArgs) void {
    e.setPipeline(fp.rotate_in);
    e.setBuffer(x.buffer, x.offset, 0);
    e.setBuffer(m.suh.buffer, m.suh.offset, 1);
    e.setBuffer(rot.buffer, rot.offset, 2);
    e.setValue(a, 3);
    e.setBuffer(rot.buffer, rot.offset, 4);
    e.setBuffer(rot.buffer, rot.offset, 5);
    e.setBuffer(rot.buffer, rot.offset, 6);
    e.dispatchGroups(.{ .width = (a.k / 128 + 3) / 4, .height = a.rows }, .{ .width = 128 });
}

fn narrowSumsNB(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, m: Matrix, hi: usize, rot: View, sums: View, a: x3_fast.FastArgs) void {
    const pick = x3_fast.dispatch.fastRowPick(a.rows);
    e.setPipeline(fp.narrow[hi][pick.idx]);
    e.setBuffer(rot.buffer, rot.offset, 0);
    e.setBuffer(m.trellis.buffer, m.trellis.offset, 1);
    e.setBuffer(sums.buffer, sums.offset, 2);
    e.setValue(a, 3);
    e.setBuffer(fp.codebook_table, 0, 4);
    const h: usize = (@as(usize, a.rows) + pick.r - 1) / pick.r;
    e.dispatchGroups(.{ .width = a.n / 16, .height = h, .depth = 1 }, .{ .width = 256 });
}

fn rotateOutDenseNB(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, m: Matrix, sums: View, y: View, a: x3_fast.FastArgs) void {
    const bias = m.bias orelse m.svh;
    e.setPipeline(fp.rotate_out);
    e.setBuffer(sums.buffer, sums.offset, 0);
    e.setBuffer(m.svh.buffer, m.svh.offset, 1);
    e.setBuffer(bias.buffer, bias.offset, 2);
    e.setBuffer(y.buffer, y.offset, 3);
    e.setValue(a, 4);
    e.setBuffer(sums.buffer, sums.offset, 5);
    e.setBuffer(sums.buffer, sums.offset, 6);
    e.setBuffer(sums.buffer, sums.offset, 7);
    e.dispatchGroups(.{ .width = (a.n / 128 + 3) / 4, .height = a.rows }, .{ .width = 128 });
}

const NaxScratchLayout = struct {
    plan: View,
    bucket_pairs: View,
    pair_to_slot: View,
    x_rot_g: View,
    x_rot_u: View,
    sums_d: View,
    sums_g: View,
    sums_u: View,
    act_rot: View,
    tail: usize,
};

fn naxScratchLayout(scratch: mtl.Buffer, hidden: usize, moe_inter: usize, slots: usize) !NaxScratchLayout {
    const plan_b = align256(@sizeOf(NaxPlan));
    const pair_b = align256(slots * 4);
    const rot_g_b = align256(slots * hidden * 2);
    const rot_gu_or_dn_b = align256(@max(2 * rot_g_b, slots * hidden * 4));
    const sum_g_b = align256(slots * moe_inter * 4);
    const act_b = align256(slots * moe_inter * 2);
    const total = plan_b + 2 * pair_b + rot_gu_or_dn_b + 2 * sum_g_b + act_b;
    if (total > scratch.length()) return error.ScratchTooSmall;
    var off: usize = 0;
    const plan = viewBuf(scratch, off);
    off += plan_b;
    const bucket_pairs = viewBuf(scratch, off);
    off += pair_b;
    const pair_to_slot = viewBuf(scratch, off);
    off += pair_b;
    const x_rot_g = viewBuf(scratch, off);
    const x_rot_u = viewBuf(scratch, off + rot_g_b);
    const sums_d = x_rot_g; // x_rot_g + x_rot_u are dead after gate/up; exact size for FP32 sums_d
    off += rot_gu_or_dn_b;
    const sums_g = viewBuf(scratch, off);
    off += sum_g_b;
    const sums_u = viewBuf(scratch, off);
    off += sum_g_b;
    const act_rot = viewBuf(scratch, off);
    off += act_b;
    return .{
        .plan = plan,
        .bucket_pairs = bucket_pairs,
        .pair_to_slot = pair_to_slot,
        .x_rot_g = x_rot_g,
        .x_rot_u = x_rot_u,
        .sums_d = sums_d,
        .sums_g = sums_g,
        .sums_u = sums_u,
        .act_rot = act_rot,
        .tail = off,
    };
}

fn dispatchNaxGu(
    enc: mtl.ComputeEncoder,
    pipes_sk8: *const [nax_num_cls]mtl.Pipeline,
    pipes_sk4: *const [nax_num_cls]mtl.Pipeline,
    cls_mask: u8,
    x_rot: View,
    desc: View,
    plan: View,
    ind_base_off: usize,
    bidx_base_off: usize,
    sums: View,
    k_dim: u32,
    n_dim: u32,
) void {
    const kn_val: [2]u32 = .{ k_dim, n_dim };
    inline for (0..nax_num_cls) |ci| {
        if ((cls_mask & (@as(u8, 1) << @intCast(ci))) != 0) {
            const use_sk4 = (ci == 4);
            enc.setPipeline(if (use_sk4) pipes_sk4[ci] else pipes_sk8[ci]);
            enc.setBuffer(x_rot.buffer, x_rot.offset, 0);
            enc.setBuffer(desc.buffer, desc.offset, 1);
            enc.setBuffer(plan.buffer, plan.offset, 2);
            enc.setBuffer(plan.buffer, plan.offset + bidx_base_off + ci * (nax_max_buckets * 4), 3);
            enc.setBuffer(sums.buffer, sums.offset, 4);
            enc.setValue(kn_val, 5);
            enc.dispatchIndirect(plan.buffer, plan.offset + ind_base_off + ci * 16, .{ .width = if (use_sk4) 128 else 256 });
        }
    }
}

fn dispatchNaxDown(
    enc: mtl.ComputeEncoder,
    pipes_sk4: *const [nax_num_cls]mtl.Pipeline,
    sk2_h4_mcg: mtl.Pipeline,
    cls_mask: u8,
    x_rot: View,
    desc: View,
    plan: View,
    sums: View,
    k_dim: u32,
    n_dim: u32,
) void {
    const kn_val: [2]u32 = .{ k_dim, n_dim };
    inline for (0..nax_num_cls) |ci| {
        if ((cls_mask & (@as(u8, 1) << @intCast(ci))) != 0) {
            const use_sk2 = (ci == 4);
            enc.setPipeline(if (use_sk2) sk2_h4_mcg else pipes_sk4[ci]);
            enc.setBuffer(x_rot.buffer, x_rot.offset, 0);
            enc.setBuffer(desc.buffer, desc.offset, 1);
            enc.setBuffer(plan.buffer, plan.offset, 2);
            enc.setBuffer(plan.buffer, plan.offset + @offsetOf(NaxPlan, "bidx_d") + ci * (nax_max_buckets * 4), 3);
            enc.setBuffer(sums.buffer, sums.offset, 4);
            enc.setValue(kn_val, 5);
            enc.dispatchIndirect(plan.buffer, plan.offset + @offsetOf(NaxPlan, "ind_d") + ci * 16, .{ .width = if (use_sk2) 64 else 128 });
        }
    }
}

fn dispatchNaxP64(
    enc: mtl.ComputeEncoder,
    pipes: *const [nax_num_cls]mtl.Pipeline,
    cls_mask: u8,
    x_rot: View,
    desc: View,
    plan: View,
    ind_base_off: usize,
    bidx_base_off: usize,
    sums: View,
    k_dim: u32,
    n_dim: u32,
) void {
    const kn_val: [2]u32 = .{ k_dim, n_dim };
    inline for (0..nax_num_cls) |ci| {
        if ((cls_mask & (@as(u8, 1) << @intCast(ci))) != 0) {
            enc.setPipeline(pipes[ci]);
            enc.setBuffer(x_rot.buffer, x_rot.offset, 0);
            enc.setBuffer(desc.buffer, desc.offset, 1);
            enc.setBuffer(plan.buffer, plan.offset, 2);
            enc.setBuffer(plan.buffer, plan.offset + bidx_base_off + ci * (nax_max_buckets * 4), 3);
            enc.setBuffer(sums.buffer, sums.offset, 4);
            enc.setValue(kn_val, 5);
            enc.dispatchIndirect(plan.buffer, plan.offset + ind_base_off + ci * 16, .{ .width = 64 });
        }
    }
}

/// Standalone K-contiguous Metal 4 NAX routed MoE chunk (decode/verify default).
pub fn encodeRoutedNaxChunk(
    nm: *const NaxMoePipes,
    enc: mtl.ComputeEncoder,
    ml: MoeLayer,
    x: View,
    picks: View,
    wts: View,
    shared_down: View,
    has_shared: bool,
    out: View,
    scratch: mtl.Buffer,
    rows: u32,
    hidden: u32,
    inter: u32,
    topk: u32,
) !void {
    return encodeRoutedNaxChunkEx(nm, enc, ml, x, picks, wts, shared_down, has_shared, out, scratch, rows, hidden, inter, topk, false);
}

/// Standalone K-contiguous Metal 4 NAX routed MoE chunk (m1/m8/m16 decode + p64 grouped prefill).
pub fn encodeRoutedNaxChunkEx(
    nm: *const NaxMoePipes,
    enc: mtl.ComputeEncoder,
    ml: MoeLayer,
    x: View,
    picks: View,
    wts: View,
    shared_down: View,
    has_shared: bool,
    out: View,
    scratch: mtl.Buffer,
    rows: u32,
    hidden: u32,
    inter: u32,
    topk: u32,
    allow_nax: bool,
) !void {
    if (rows == 0) return;
    if (ml.nax_buf) |nb| enc.useResource(nb, mtl.ResourceUsage.read);
    const slots: usize = @as(usize, rows) * topk;
    const lay = try naxScratchLayout(scratch, hidden, inter, slots);
    const h4_mcg_bit: u8 = @as(u8, 1) << 4;
    const want_p128 = rows > 2048 and nm.p128_i8_h4_mcg != null;
    const i8_h4_pipe = if (want_p128) nm.p128_i8_h4_mcg else (nm.p64_i8_h4_mcg orelse nm.p128_i8_h4_mcg);
    const use_p128_i8 = allow_nax and rows >= 512 and (inter % 128) == 0 and (hidden % 128) == 0 and
        ml.gate_cls_mask == h4_mcg_bit and ml.up_cls_mask == h4_mcg_bit and ml.down_cls_mask == h4_mcg_bit and
        nm.rot_quant_gu != null and nm.swiglu_rot_i8 != null and i8_h4_pipe != null;
    const use_p64 = use_p128_i8 or (allow_nax and rows >= 512 and (inter % 64) == 0 and (hidden % 64) == 0);
    const bmax: u32 = if (use_p128_i8 and (want_p128 or nm.p64_i8_h4_mcg == null)) 128 else if (use_p64) 64 else if (rows <= 64) 8 else 16;
    const args: NaxMoeArgs = .{
        .rows = rows,
        .hidden = hidden,
        .moe_inter = inter,
        .num_experts = ml.count,
        .top_k = topk,
        .bmax = bmax,
        .has_shared = @intFromBool(has_shared),
    };
    const gate_desc = ml.gateView();
    const up_desc = ml.upView();
    const down_desc = ml.downView();

    // 1) Parallel 256-thread bucketer + mixed-BPW indirect dispatch plan (TG-resident, zero device RAW)
    enc.setPipeline(nm.bucket_plan);
    enc.setBuffer(picks.buffer, picks.offset, 0);
    enc.setBuffer(gate_desc.buffer, gate_desc.offset, 1);
    enc.setBuffer(up_desc.buffer, up_desc.offset, 2);
    enc.setBuffer(down_desc.buffer, down_desc.offset, 3);
    enc.setBuffer(lay.plan.buffer, lay.plan.offset, 4);
    enc.setBuffer(lay.bucket_pairs.buffer, lay.bucket_pairs.offset, 5);
    enc.setBuffer(lay.pair_to_slot.buffer, lay.pair_to_slot.offset, 6);
    enc.setValue(args, 7);
    enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
    enc.barrier();

    if (use_p128_i8) {
        const xq_g_off = lay.x_rot_g.offset;
        const xs_g_off = xq_g_off + align256(slots * hidden);
        const xq_u_off = lay.x_rot_u.offset;
        const xs_u_off = xq_u_off + align256(slots * hidden);
        const act_q_off = lay.act_rot.offset;
        const act_s_off = act_q_off + align256(slots * inter);
        const ci: usize = 4; // h4_mcg

        // 2) Bucket-contiguous Hadamard input rotation + dynamic INT8 quant for gate and up
        enc.setPipeline(nm.rot_quant_gu.?);
        enc.setBuffer(x.buffer, x.offset, 0);
        enc.setBuffer(picks.buffer, picks.offset, 1);
        enc.setBuffer(lay.bucket_pairs.buffer, lay.bucket_pairs.offset, 2);
        enc.setBuffer(gate_desc.buffer, gate_desc.offset, 3);
        enc.setBuffer(up_desc.buffer, up_desc.offset, 4);
        enc.setBuffer(scratch, xq_g_off, 5);
        enc.setBuffer(scratch, xs_g_off, 6);
        enc.setBuffer(scratch, xq_u_off, 7);
        enc.setBuffer(scratch, xs_u_off, 8);
        enc.setValue(args, 9);
        enc.dispatchGroups(.{ .width = slots, .height = 1, .depth = 1 }, .{ .width = 256 });
        enc.barrier();

        // 3) Routed gate + up TG-SRAM INT8 NAX (M=128 dual-acc, single bucket/expert)
        const dispatchI8 = struct {
            fn f(
                e: mtl.ComputeEncoder,
                pl: mtl.Pipeline,
                sb: mtl.Buffer,
                xq_o: usize,
                xs_o: usize,
                desc: View,
                plan: View,
                ind_off: usize,
                bidx_off: usize,
                sums: View,
                k_dim: u32,
                n_dim: u32,
            ) void {
                const kn_v: [2]u32 = .{ k_dim, n_dim };
                e.setPipeline(pl);
                e.setBuffer(sb, xq_o, 0);
                e.setBuffer(sb, xs_o, 1);
                e.setBuffer(desc.buffer, desc.offset, 2);
                e.setBuffer(plan.buffer, plan.offset, 3);
                e.setBuffer(plan.buffer, plan.offset + bidx_off, 4);
                e.setBuffer(sums.buffer, sums.offset, 5);
                e.setValue(kn_v, 6);
                e.dispatchIndirect(plan.buffer, plan.offset + ind_off, .{ .width = 256 });
            }
        }.f;
        dispatchI8(enc, i8_h4_pipe.?, scratch, xq_g_off, xs_g_off, gate_desc, lay.plan, @offsetOf(NaxPlan, "ind_g") + ci * 16, @offsetOf(NaxPlan, "bidx_g") + ci * (nax_max_buckets * 4), lay.sums_g, hidden, inter);
        dispatchI8(enc, i8_h4_pipe.?, scratch, xq_u_off, xs_u_off, up_desc, lay.plan, @offsetOf(NaxPlan, "ind_u") + ci * 16, @offsetOf(NaxPlan, "bidx_u") + ci * (nax_max_buckets * 4), lay.sums_u, hidden, inter);
        enc.barrier();

        // 4) Fused gate/up output Hadamard + weighted BF16 SwiGLU + down INT8 quant
        enc.setPipeline(nm.swiglu_rot_i8.?);
        enc.setBuffer(lay.sums_g.buffer, lay.sums_g.offset, 0);
        enc.setBuffer(lay.sums_u.buffer, lay.sums_u.offset, 1);
        enc.setBuffer(wts.buffer, wts.offset, 2);
        enc.setBuffer(picks.buffer, picks.offset, 3);
        enc.setBuffer(lay.bucket_pairs.buffer, lay.bucket_pairs.offset, 4);
        enc.setBuffer(gate_desc.buffer, gate_desc.offset, 5);
        enc.setBuffer(up_desc.buffer, up_desc.offset, 6);
        enc.setBuffer(down_desc.buffer, down_desc.offset, 7);
        enc.setBuffer(scratch, act_q_off, 8);
        enc.setBuffer(scratch, act_s_off, 9);
        enc.setValue(args, 10);
        enc.dispatchGroups(.{ .width = slots, .height = 1, .depth = 1 }, .{ .width = 256 });
        enc.barrier();

        // 5) Routed down TG-SRAM INT8 NAX -> sums_d
        dispatchI8(enc, i8_h4_pipe.?, scratch, act_q_off, act_s_off, down_desc, lay.plan, @offsetOf(NaxPlan, "ind_d") + ci * 16, @offsetOf(NaxPlan, "bidx_d") + ci * (nax_max_buckets * 4), lay.sums_d, inter, hidden);
        enc.barrier();
    } else {
        // 2) Bucket-contiguous Hadamard input rotation for gate (z=0) and up (z=1) (32 thr/block)
        enc.setPipeline(nm.rot_in_gu);
        enc.setBuffer(x.buffer, x.offset, 0);
        enc.setBuffer(picks.buffer, picks.offset, 1);
        enc.setBuffer(lay.bucket_pairs.buffer, lay.bucket_pairs.offset, 2);
        enc.setBuffer(gate_desc.buffer, gate_desc.offset, 3);
        enc.setBuffer(up_desc.buffer, up_desc.offset, 4);
        enc.setBuffer(lay.x_rot_g.buffer, lay.x_rot_g.offset, 5);
        enc.setBuffer(lay.x_rot_u.buffer, lay.x_rot_u.offset, 6);
        enc.setValue(args, 7);
        enc.dispatchGroups(.{ .width = hidden / 128, .height = slots, .depth = 1 }, .{ .width = 32 });
        enc.barrier();

        // 3) Routed gate + up concurrently across all active mixed-BPW classes -> sums_g, sums_u
        if (use_p64) {
            dispatchNaxP64(enc, &nm.p64, ml.gate_cls_mask, lay.x_rot_g, gate_desc, lay.plan, @offsetOf(NaxPlan, "ind_g"), @offsetOf(NaxPlan, "bidx_g"), lay.sums_g, hidden, inter);
            dispatchNaxP64(enc, &nm.p64, ml.up_cls_mask, lay.x_rot_u, up_desc, lay.plan, @offsetOf(NaxPlan, "ind_u"), @offsetOf(NaxPlan, "bidx_u"), lay.sums_u, hidden, inter);
        } else {
            const pipes_gu: *const [nax_num_cls]mtl.Pipeline = if (rows == 1) &nm.m1 else if (rows <= 64) &nm.m8 else &nm.m16;
            const pipes_dn: *const [nax_num_cls]mtl.Pipeline = if (rows == 1) &nm.m1_sk4 else if (rows <= 64) &nm.m8_sk4 else &nm.m16_sk4;
            dispatchNaxGu(enc, pipes_gu, pipes_dn, ml.gate_cls_mask, lay.x_rot_g, gate_desc, lay.plan, @offsetOf(NaxPlan, "ind_g"), @offsetOf(NaxPlan, "bidx_g"), lay.sums_g, hidden, inter);
            dispatchNaxGu(enc, pipes_gu, pipes_dn, ml.up_cls_mask, lay.x_rot_u, up_desc, lay.plan, @offsetOf(NaxPlan, "ind_u"), @offsetOf(NaxPlan, "bidx_u"), lay.sums_u, hidden, inter);
        }
        enc.barrier();

        // 4) Fused gate/up output Hadamard + weighted BF16 SwiGLU + down input Hadamard -> act_rot (32 thr/block)
        enc.setPipeline(nm.swiglu_rot);
        enc.setBuffer(lay.sums_g.buffer, lay.sums_g.offset, 0);
        enc.setBuffer(lay.sums_u.buffer, lay.sums_u.offset, 1);
        enc.setBuffer(wts.buffer, wts.offset, 2);
        enc.setBuffer(picks.buffer, picks.offset, 3);
        enc.setBuffer(lay.bucket_pairs.buffer, lay.bucket_pairs.offset, 4);
        enc.setBuffer(gate_desc.buffer, gate_desc.offset, 5);
        enc.setBuffer(up_desc.buffer, up_desc.offset, 6);
        enc.setBuffer(down_desc.buffer, down_desc.offset, 7);
        enc.setBuffer(lay.act_rot.buffer, lay.act_rot.offset, 8);
        enc.setValue(args, 9);
        enc.dispatchGroups(.{ .width = inter / 128, .height = slots, .depth = 1 }, .{ .width = 32 });
        enc.barrier();

        // 5) Routed down across all active mixed-BPW classes -> sums_d
        if (use_p64) {
            dispatchNaxP64(enc, &nm.p64, ml.down_cls_mask, lay.act_rot, down_desc, lay.plan, @offsetOf(NaxPlan, "ind_d"), @offsetOf(NaxPlan, "bidx_d"), lay.sums_d, inter, hidden);
        } else {
            const pipes_dn: *const [nax_num_cls]mtl.Pipeline = if (rows == 1) &nm.m1_sk4 else if (rows <= 64) &nm.m8_sk4 else &nm.m16_sk4;
            const dn_sk2 = if (rows == 1) nm.m1_sk2_h4_mcg else if (rows <= 64) nm.m8_sk2_h4_mcg else nm.m16_sk2_h4_mcg;
            dispatchNaxDown(enc, pipes_dn, dn_sk2, ml.down_cls_mask, lay.act_rot, down_desc, lay.plan, lay.sums_d, inter, hidden);
        }
        enc.barrier();
    }

    // 6) Fused down output Hadamard + ascending-expert combine + shared add -> BF16 out (32 thr/block)
    enc.setPipeline(nm.combine);
    enc.setBuffer(lay.sums_d.buffer, lay.sums_d.offset, 0);
    enc.setBuffer(shared_down.buffer, shared_down.offset, 1);
    enc.setBuffer(picks.buffer, picks.offset, 2);
    enc.setBuffer(lay.pair_to_slot.buffer, lay.pair_to_slot.offset, 3);
    enc.setBuffer(down_desc.buffer, down_desc.offset, 4);
    enc.setBuffer(out.buffer, out.offset, 5);
    enc.setValue(args, 6);
    enc.dispatchGroups(.{ .width = hidden / 128, .height = rows, .depth = 1 }, .{ .width = 32 });
    enc.barrier();
}

/// Complete GLM-5.4 K-contiguous Metal 4 NAX MoE layer (router + overlapped shared expert + routed NAX MoE).
pub fn encodeMoeNax(
    p: *const Pipes,
    nm: *const NaxMoePipes,
    enc: mtl.ComputeEncoder,
    k: anytype,
    ml: MoeLayer,
    router_w: anytype,
    router_bias: anytype,
    shared_opt: anytype,
    x_norm: mtl.Buffer,
    moe_logits: mtl.Buffer,
    moe_pick: mtl.Buffer,
    moe_wts: mtl.Buffer,
    mlp_g: mtl.Buffer,
    mlp_u: mtl.Buffer,
    mlp_act: mtl.Buffer,
    mlp_shared: mtl.Buffer,
    out_h: mtl.Buffer,
    scratch: mtl.Buffer,
    rows: u32,
    c: *const cfg.Config,
    allow_nax: bool,
) !void {
    _ = try encodeMoeNaxFused(p, nm, enc, k, ml, router_w, router_bias, shared_opt, x_norm, moe_logits, moe_pick, moe_wts, mlp_g, mlp_u, mlp_act, mlp_shared, out_h, scratch, rows, c, allow_nax, null);
}

/// Complete GLM-5.4 K-contiguous Metal 4 NAX MoE with optional fused combine+in_norm+next_qa_rot.
pub fn encodeMoeNaxFused(
    p: *const Pipes,
    nm: *const NaxMoePipes,
    enc: mtl.ComputeEncoder,
    k: anytype,
    ml: MoeLayer,
    router_w: anytype,
    router_bias: anytype,
    shared_opt: anytype,
    x_norm: mtl.Buffer,
    moe_logits: mtl.Buffer,
    moe_pick: mtl.Buffer,
    moe_wts: mtl.Buffer,
    mlp_g: mtl.Buffer,
    mlp_u: mtl.Buffer,
    mlp_act: mtl.Buffer,
    mlp_shared: mtl.Buffer,
    out_h: mtl.Buffer,
    scratch: mtl.Buffer,
    rows: u32,
    c: *const cfg.Config,
    allow_nax: bool,
    next_fuse: ?NextLayerFuse,
) !bool {
    const has_shared = shared_opt != null;
    if (ml.nax_buf) |nb| enc.useResource(nb, mtl.ResourceUsage.read);

    // 1) Overlapped 7-wave decode/verify path (rows <= 16) hiding 100% of shared NAX expert behind routed NAX MoE,
    // guaranteeing 0-ULP row-invariant parity across rows=1..16 (router sk4 + dense_sk4 shared + 2-pass full-GPU combine).
    if (rows <= 16 and has_shared and p.nax != null and ml.count <= 512 and c.topk <= 16) {
        const sh_w = shared_opt.?;
        if (sh_w.gate.exl3 != null and sh_w.up.exl3 != null and sh_w.down.exl3 != null and
            sh_w.gate.nax != null and sh_w.up.nax != null and sh_w.down.nax != null)
        {
            const w1 = sh_w.gate.exl3.?;
            const w3 = sh_w.up.exl3.?;
            const w2 = sh_w.down.exl3.?;
            const slots: usize = @as(usize, rows) * c.topk;
            if (w1.n == w3.n and w1.n == w2.k and (w1.n % 128) == 0) {
                if (naxScratchLayout(scratch, c.hidden, c.moe_inter, slots)) |lay| {
                    const sh_gu_ks: u32 = if (!allow_nax and denseSkPipe(nm, w1) != null and denseSkPipe(nm, w3) != null)
                        (if (w1.n <= 2048 and w1.k >= 6144) @as(u32, 5) else if (w1.n <= 6144) @as(u32, 2) else @as(u32, 1))
                    else
                        1;
                    const rot_h = align256(@as(usize, rows) * w1.k * 2);
                    const rot_i = align256(@as(usize, rows) * w2.k * 2);
                    const gu_stride = align256(@as(usize, sh_gu_ks) * rows * w1.n * 4);
                    const dn_stride = align256(@as(usize, rows) * w2.n * 4);
                    const sh_s_base = @max(2 * rot_h, rot_i);
                    const shared_need = @max(sh_s_base + 2 * gu_stride, rot_i + dn_stride);
                    if (lay.tail + shared_need <= scratch.length()) {
                        const np = &p.nax.?;
                        const rot_g = viewBuf(scratch, lay.tail);
                        const rot_u = viewBuf(scratch, lay.tail + rot_h);
                        const sg = viewBuf(scratch, lay.tail + sh_s_base);
                        const su = viewBuf(scratch, lay.tail + sh_s_base + gu_stride);
                        const rot_d = viewBuf(scratch, lay.tail);
                        const sd = viewBuf(scratch, lay.tail + rot_i);
                        const r_gu: x3.Rows = .{ .count = rows, .x_stride = w1.k, .y_stride = w1.n, .output = .bf16 };
                        const r_dn: x3.Rows = .{ .count = rows, .x_stride = w2.k, .y_stride = w2.n, .output = .bf16 };
                        const gate_desc = ml.gateView();
                        const up_desc = ml.upView();
                        const down_desc = ml.downView();
                        const args: NaxMoeArgs = .{
                            .rows = rows,
                            .hidden = c.hidden,
                            .moe_inter = c.moe_inter,
                            .num_experts = ml.count,
                            .top_k = c.topk,
                            .bmax = 8,
                            .has_shared = 1,
                            .routed_scale = c.routed_scale,
                        };

                        // Wave 1 (parallel): 4-SG in-TG Split-K NAX router (transposed float4 -> 32 KB L2!) + shared gate/up rotate_in
                        const use_sk4_router = ((@as(usize, 4) * rows * c.experts * 4) <= (@as(usize, slots) * c.moe_inter * 4)) and
                            try k.encodeLinearBf16Sk4M8(enc, x_norm, router_w, c.hidden, c.experts, lay.sums_g.buffer, lay.sums_g.offset, rows, 4);
                        const rk_splits = if (!use_sk4_router) @TypeOf(k.*).pickBf16SkSplits(c.hidden, c.experts) else 0;
                        const use_sk_router = !use_sk4_router and (rk_splits > 1) and
                            ((@as(usize, rk_splits) * rows * c.experts * 4) <= (@as(usize, slots) * c.moe_inter * 4)) and
                            try k.encodeLinearBf16SkM8(enc, x_norm, router_w, c.hidden, c.experts, lay.sums_g.buffer, lay.sums_g.offset, rows, rk_splits);
                        if (!use_sk4_router and !use_sk_router) {
                            try k.encodeLinearBf16F32(enc, x_norm, 0, router_w, moe_logits, rows, c.hidden, c.experts, false);
                        }
                        if ((w1.k % 128) == 0) {
                            encodeRotInBf16(nm, enc, w1, viewBuf(x_norm, 0), rot_g, rows);
                            encodeRotInBf16(nm, enc, w3, viewBuf(x_norm, 0), rot_u, rows);
                        } else {
                            try x3_nax.encodeRotateIn(&p.proj, enc, w1, viewBuf(x_norm, 0), rot_g, r_gu);
                            try x3_nax.encodeRotateIn(&p.proj, enc, w3, viewBuf(x_norm, 0), rot_u, r_gu);
                        }
                        enc.barrier();

                        // Wave 2 (parallel): fused route+bucket_plan + shared gate+up NAX (hides 1.24ms route_bucket_sk4!)
                        if (use_sk4_router) {
                            enc.setPipeline(nm.route_bucket_sk4);
                            enc.setBuffer(lay.sums_g.buffer, lay.sums_g.offset, 0);
                            enc.setBuffer(router_bias.buf, router_bias.off, 1);
                            enc.setBuffer(moe_pick, 0, 2);
                            enc.setBuffer(moe_wts, 0, 3);
                            enc.setBuffer(gate_desc.buffer, gate_desc.offset, 4);
                            enc.setBuffer(up_desc.buffer, up_desc.offset, 5);
                            enc.setBuffer(down_desc.buffer, down_desc.offset, 6);
                            enc.setBuffer(lay.plan.buffer, lay.plan.offset, 7);
                            enc.setBuffer(lay.bucket_pairs.buffer, lay.bucket_pairs.offset, 8);
                            enc.setBuffer(lay.pair_to_slot.buffer, lay.pair_to_slot.offset, 9);
                            enc.setValue(args, 10);
                        } else if (use_sk_router) {
                            enc.setPipeline(nm.route_bucket_sk);
                            enc.setBuffer(lay.sums_g.buffer, lay.sums_g.offset, 0);
                            enc.setBuffer(router_bias.buf, router_bias.off, 1);
                            enc.setBuffer(moe_pick, 0, 2);
                            enc.setBuffer(moe_wts, 0, 3);
                            enc.setBuffer(gate_desc.buffer, gate_desc.offset, 4);
                            enc.setBuffer(up_desc.buffer, up_desc.offset, 5);
                            enc.setBuffer(down_desc.buffer, down_desc.offset, 6);
                            enc.setBuffer(lay.plan.buffer, lay.plan.offset, 7);
                            enc.setBuffer(lay.bucket_pairs.buffer, lay.bucket_pairs.offset, 8);
                            enc.setBuffer(lay.pair_to_slot.buffer, lay.pair_to_slot.offset, 9);
                            enc.setValue(args, 10);
                            enc.setValue(rk_splits, 11);
                        } else {
                            enc.setPipeline(nm.route_bucket);
                            enc.setBuffer(moe_logits, 0, 0);
                            enc.setBuffer(router_bias.buf, router_bias.off, 1);
                            enc.setBuffer(moe_pick, 0, 2);
                            enc.setBuffer(moe_wts, 0, 3);
                            enc.setBuffer(gate_desc.buffer, gate_desc.offset, 4);
                            enc.setBuffer(up_desc.buffer, up_desc.offset, 5);
                            enc.setBuffer(down_desc.buffer, down_desc.offset, 6);
                            enc.setBuffer(lay.plan.buffer, lay.plan.offset, 7);
                            enc.setBuffer(lay.bucket_pairs.buffer, lay.bucket_pairs.offset, 8);
                            enc.setBuffer(lay.pair_to_slot.buffer, lay.pair_to_slot.offset, 9);
                            enc.setValue(args, 10);
                        }
                        enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
                        if (sh_gu_ks > 1) {
                            _ = encodeDenseSk(nm, enc, w1, sh_w.gate.nax.?, rot_g, sg, rows, sh_gu_ks);
                            _ = encodeDenseSk(nm, enc, w3, sh_w.up.nax.?, rot_u, su, rows, sh_gu_ks);
                        } else {
                            try np.encodeMatmul(enc, w1, sh_w.gate.nax.?.kind, sh_w.gate.nax.?.buf, sh_w.gate.nax.?.off, rot_g, sg, rows);
                            try np.encodeMatmul(enc, w3, sh_w.up.nax.?.kind, sh_w.up.nax.?.buf, sh_w.up.nax.?.off, rot_u, su, rows);
                        }
                        enc.barrier();

                        // Wave 3 (parallel): routed rot_in_gu + fused shared SwiGLU+rot_in (100% hidden!)
                        enc.setPipeline(nm.rot_in_gu);
                        enc.setBuffer(x_norm, 0, 0);
                        enc.setBuffer(moe_pick, 0, 1);
                        enc.setBuffer(lay.bucket_pairs.buffer, lay.bucket_pairs.offset, 2);
                        enc.setBuffer(gate_desc.buffer, gate_desc.offset, 3);
                        enc.setBuffer(up_desc.buffer, up_desc.offset, 4);
                        enc.setBuffer(lay.x_rot_g.buffer, lay.x_rot_g.offset, 5);
                        enc.setBuffer(lay.x_rot_u.buffer, lay.x_rot_u.offset, 6);
                        enc.setValue(args, 7);
                        enc.dispatchGroups(.{ .width = c.hidden / 128, .height = slots, .depth = 1 }, .{ .width = 32 });
                        encodeRotOutSiluRotInSk(nm, enc, w1, w3, w2, sg, su, rot_d, rows, sh_gu_ks);
                        enc.barrier();

                        // Wave 4 (parallel): routed NAX gate+up + shared NAX down (frees Wave 6 routed_dn from contention!)
                        const pipes_gu: *const [nax_num_cls]mtl.Pipeline = if (rows == 1) &nm.m1 else &nm.m8;
                        const pipes_dn: *const [nax_num_cls]mtl.Pipeline = if (rows == 1) &nm.m1_sk4 else &nm.m8_sk4;
                        dispatchNaxGu(enc, pipes_gu, pipes_dn, ml.gate_cls_mask, lay.x_rot_g, gate_desc, lay.plan, @offsetOf(NaxPlan, "ind_g"), @offsetOf(NaxPlan, "bidx_g"), lay.sums_g, c.hidden, c.moe_inter);
                        dispatchNaxGu(enc, pipes_gu, pipes_dn, ml.up_cls_mask, lay.x_rot_u, up_desc, lay.plan, @offsetOf(NaxPlan, "ind_u"), @offsetOf(NaxPlan, "bidx_u"), lay.sums_u, c.hidden, c.moe_inter);
                        if (!encodeDenseSk(nm, enc, w2, sh_w.down.nax.?, rot_d, sd, rows, 1)) {
                            try np.encodeMatmul(enc, w2, sh_w.down.nax.?.kind, sh_w.down.nax.?.buf, sh_w.down.nax.?.off, rot_d, sd, rows);
                        }
                        enc.barrier();

                        // Wave 5: fused routed SwiGLU+rot_in
                        enc.setPipeline(nm.swiglu_rot);
                        enc.setBuffer(lay.sums_g.buffer, lay.sums_g.offset, 0);
                        enc.setBuffer(lay.sums_u.buffer, lay.sums_u.offset, 1);
                        enc.setBuffer(moe_wts, 0, 2);
                        enc.setBuffer(moe_pick, 0, 3);
                        enc.setBuffer(lay.bucket_pairs.buffer, lay.bucket_pairs.offset, 4);
                        enc.setBuffer(gate_desc.buffer, gate_desc.offset, 5);
                        enc.setBuffer(up_desc.buffer, up_desc.offset, 6);
                        enc.setBuffer(down_desc.buffer, down_desc.offset, 7);
                        enc.setBuffer(lay.act_rot.buffer, lay.act_rot.offset, 8);
                        enc.setValue(args, 9);
                        enc.dispatchGroups(.{ .width = c.moe_inter / 128, .height = slots, .depth = 1 }, .{ .width = 32 });
                        enc.barrier();

                        // Wave 6: routed NAX down (SK=2 h4_mcg 64-thr / SK=4 128-thr, zero shared contention!)
                        const dn_sk2 = if (rows == 1) nm.m1_sk2_h4_mcg else nm.m8_sk2_h4_mcg;
                        dispatchNaxDown(enc, pipes_dn, dn_sk2, ml.down_cls_mask, lay.act_rot, down_desc, lay.plan, lay.sums_d, c.moe_inter, c.hidden);
                        enc.barrier();

                        // Wave 7: full-GPU 2-pass split-block combine_sh + residual add + next in_norm + qa_rot_in (48*rows TGs!)
                        const sh_bias = w2.bias orelse w2.svh;
                        if (next_fuse) |nf| if (c.hidden <= 8192 and (c.hidden % 128) == 0) {
                            const fa: CombFuseArgs = .{
                                .sh_sv_signs = @intFromBool(w2.svh_format == .packed_signs),
                                .sh_has_bias = @intFromBool(w2.bias != null),
                                .sh_ks = 1,
                                .qa_su_signs = @intFromBool(nf.qa.suh_format == .packed_signs),
                                .eps = nf.eps,
                            };
                            const rfa: FuseArgs = .{
                                .rows = rows,
                                .dim = c.hidden,
                                .sv_g_signs = 0,
                                .sv_u_signs = 0,
                                .su_d_signs = @intFromBool(nf.qa.suh_format == .packed_signs),
                                .has_bias_g = 0,
                                .has_bias_u = 0,
                                .write_norm = 1,
                                .eps = nf.eps,
                                .pad0 = 0,
                                .pad1 = 1,
                            };
                            // Pass 1 (48*rows TGs): combine_sh + residual add -> res + deterministic part_ss (in dead lay.sums_g).
                            enc.setPipeline(nm.combine_sh_add_ss);
                            enc.setBuffer(lay.sums_d.buffer, lay.sums_d.offset, 0);
                            enc.setBuffer(sd.buffer, sd.offset, 1);
                            enc.setBuffer(w2.svh.buffer, w2.svh.offset, 2);
                            enc.setBuffer(sh_bias.buffer, sh_bias.offset, 3);
                            enc.setBuffer(moe_pick, 0, 4);
                            enc.setBuffer(lay.pair_to_slot.buffer, lay.pair_to_slot.offset, 5);
                            enc.setBuffer(down_desc.buffer, down_desc.offset, 6);
                            enc.setBuffer(nf.residual, 0, 7);
                            enc.setBuffer(lay.sums_g.buffer, lay.sums_g.offset, 8);
                            enc.setValue(args, 9);
                            enc.setValue(fa, 10);
                            enc.dispatchGroups(.{ .width = c.hidden / 128, .height = rows, .depth = 1 }, .{ .width = 32 });
                            enc.barrier();
                            // Pass 2 (48*rows TGs): deterministic RMSNorm + next-layer q_a rot_in!
                            enc.setPipeline(nm.rms_rot_in_part);
                            enc.setBuffer(nf.residual, 0, 0);
                            enc.setBuffer(lay.sums_g.buffer, lay.sums_g.offset, 1);
                            enc.setBuffer(nf.norm_w, nf.norm_w_off, 2);
                            enc.setBuffer(nf.qa.suh.buffer, nf.qa.suh.offset, 3);
                            enc.setBuffer(nf.x_norm, 0, 4);
                            enc.setBuffer(nf.qa_rot, 0, 5);
                            enc.setValue(rfa, 6);
                            enc.dispatchGroups(.{ .width = c.hidden / 128, .height = rows, .depth = 1 }, .{ .width = 32 });
                            enc.barrier();
                            _ = r_dn;
                            return true;
                        };
                        const sh_meta: [2]u32 = .{ @intFromBool(w2.svh_format == .packed_signs), @intFromBool(w2.bias != null) };
                        enc.setPipeline(nm.combine_sh);
                        enc.setBuffer(lay.sums_d.buffer, lay.sums_d.offset, 0);
                        enc.setBuffer(sd.buffer, sd.offset, 1);
                        enc.setBuffer(w2.svh.buffer, w2.svh.offset, 2);
                        enc.setBuffer(sh_bias.buffer, sh_bias.offset, 3);
                        enc.setBuffer(moe_pick, 0, 4);
                        enc.setBuffer(lay.pair_to_slot.buffer, lay.pair_to_slot.offset, 5);
                        enc.setBuffer(down_desc.buffer, down_desc.offset, 6);
                        enc.setBuffer(out_h, 0, 7);
                        enc.setValue(args, 8);
                        enc.setValue(sh_meta, 9);
                        enc.dispatchGroups(.{ .width = c.hidden / 128, .height = rows, .depth = 1 }, .{ .width = 32 });
                        enc.barrier();
                        _ = r_dn;
                        return false;
                    }
                } else |_| {}
            }
        }
    }

    // 2) General NAX MoE path (prefill rows >= 9, or decode without NAX shared expert).
    // On decode (!allow_nax), use the exact same Split-K NAX router as rows<=8 for 0-ULP row parity across all widths!
    const gen_rk = if (!allow_nax) @TypeOf(k.*).pickBf16SkSplits(c.hidden, c.experts) else 0;
    const gen_use_sk = (gen_rk > 1) and
        try k.encodeLinearBf16SkM8(enc, x_norm, router_w, c.hidden, c.experts, scratch, 0, rows, gen_rk);
    if (gen_use_sk) {
        enc.barrier();
        k.encodeSkReduce(enc, scratch, 0, moe_logits, rows, c.experts, gen_rk, true);
        enc.barrier();
    } else {
        try k.encodeLinearBf16F32(enc, x_norm, 0, router_w, moe_logits, rows, c.hidden, c.experts, allow_nax);
    }
    if (shared_opt) |sh_w| {
        if (sh_w.gate.exl3 != null and sh_w.up.exl3 != null and sh_w.down.exl3 != null) {
            try encodeDenseMlp(p, enc, k, sh_w.gate.exl3.?, sh_w.up.exl3.?, sh_w.down.exl3.?, sh_w.gate.nax, sh_w.up.nax, sh_w.down.nax, x_norm, mlp_g, mlp_u, mlp_act, mlp_shared, scratch, rows, allow_nax);
        } else {
            try k.encodeLinearEx(enc, x_norm, null, sh_w.gate, mlp_g, rows, allow_nax);
            try k.encodeLinearEx(enc, x_norm, null, sh_w.up, mlp_u, rows, allow_nax);
            enc.barrier();
            try k.encodeSiluMul(enc, mlp_g, mlp_u, mlp_act, rows, sh_w.gate.out_dim);
            enc.barrier();
            try k.encodeLinearEx(enc, mlp_act, null, sh_w.down, mlp_shared, rows, allow_nax);
        }
    }
    enc.barrier();
    try k.encodeMoeRoute(enc, moe_logits, router_bias, moe_pick, moe_wts, rows, c.experts, c.topk, c.routed_scale);
    enc.barrier();

    var chunk_cap: u32 = @min(rows, 4096);
    while (chunk_cap > 1 and naxMoeScratchBytes(c.hidden, c.moe_inter, @as(usize, chunk_cap) * c.topk) > scratch.length()) {
        chunk_cap = @max(1, chunk_cap / 2);
    }
    var r_off: u32 = 0;
    while (r_off < rows) {
        const take: u32 = @min(rows - r_off, chunk_cap);
        try encodeRoutedNaxChunkEx(
            nm,
            enc,
            ml,
            viewBuf(x_norm, @as(usize, r_off) * c.hidden * 2),
            viewBuf(moe_pick, @as(usize, r_off) * c.topk * 4),
            viewBuf(moe_wts, @as(usize, r_off) * c.topk * 4),
            viewBuf(mlp_shared, @as(usize, r_off) * c.hidden * 2),
            has_shared,
            viewBuf(out_h, @as(usize, r_off) * c.hidden * 2),
            scratch,
            take,
            c.hidden,
            c.moe_inter,
            c.topk,
            allow_nax,
        );
        r_off += take;
    }
    return false;
}

/// Per-wave MoE profiling selector for TF_GLM_LOOP_PROFILE=2 (zero cost outside profiler).
pub const MoeProfStage = enum {
    full,
    router_bucket,
    shared_only,
    rot_in_gu,
    routed_gu,
    swiglu_rot,
    routed_down,
    combine,
};

/// Encode one isolated MoE sub-stage using pre-populated plan/picks/buffers (for accurate 1-CB 103L profiling).
pub fn encodeMoeNaxStage(
    p: *const Pipes,
    nm: *const NaxMoePipes,
    enc: mtl.ComputeEncoder,
    k: anytype,
    ml: MoeLayer,
    router_w: anytype,
    router_bias: anytype,
    shared_opt: anytype,
    x_norm: mtl.Buffer,
    moe_logits: mtl.Buffer,
    moe_pick: mtl.Buffer,
    moe_wts: mtl.Buffer,
    mlp_shared: mtl.Buffer,
    out_h: mtl.Buffer,
    scratch: mtl.Buffer,
    rows: u32,
    c: *const cfg.Config,
    stage: MoeProfStage,
) !void {
    if (ml.nax_buf) |nb| enc.useResource(nb, mtl.ResourceUsage.read);
    const slots: usize = @as(usize, rows) * c.topk;
    const lay = try naxScratchLayout(scratch, c.hidden, c.moe_inter, slots);
    const gate_desc = ml.gateView();
    const up_desc = ml.upView();
    const down_desc = ml.downView();
    const args: NaxMoeArgs = .{
        .rows = rows,
        .hidden = c.hidden,
        .moe_inter = c.moe_inter,
        .num_experts = ml.count,
        .top_k = c.topk,
        .bmax = 8,
        .has_shared = @intFromBool(shared_opt != null),
        .routed_scale = c.routed_scale,
    };
    switch (stage) {
        .full => return,
        .router_bucket => {
            const use_sk4_router = ((@as(usize, 4) * rows * c.experts * 4) <= (@as(usize, slots) * c.moe_inter * 4)) and
                try k.encodeLinearBf16Sk4M8(enc, x_norm, router_w, c.hidden, c.experts, lay.sums_g.buffer, lay.sums_g.offset, rows, 4);
            const rk_splits = if (!use_sk4_router) @TypeOf(k.*).pickBf16SkSplits(c.hidden, c.experts) else 0;
            const use_sk_router = !use_sk4_router and (rk_splits > 1) and
                ((@as(usize, rk_splits) * rows * c.experts * 4) <= (@as(usize, slots) * c.moe_inter * 4)) and
                try k.encodeLinearBf16SkM8(enc, x_norm, router_w, c.hidden, c.experts, lay.sums_g.buffer, lay.sums_g.offset, rows, rk_splits);
            if (!use_sk4_router and !use_sk_router) {
                try k.encodeLinearBf16F32(enc, x_norm, 0, router_w, moe_logits, rows, c.hidden, c.experts, false);
            }
            enc.barrier();
            if (use_sk4_router) {
                enc.setPipeline(nm.route_bucket_sk4);
                enc.setBuffer(lay.sums_g.buffer, lay.sums_g.offset, 0);
                enc.setBuffer(router_bias.buf, router_bias.off, 1);
                enc.setBuffer(moe_pick, 0, 2);
                enc.setBuffer(moe_wts, 0, 3);
                enc.setBuffer(gate_desc.buffer, gate_desc.offset, 4);
                enc.setBuffer(up_desc.buffer, up_desc.offset, 5);
                enc.setBuffer(down_desc.buffer, down_desc.offset, 6);
                enc.setBuffer(lay.plan.buffer, lay.plan.offset, 7);
                enc.setBuffer(lay.bucket_pairs.buffer, lay.bucket_pairs.offset, 8);
                enc.setBuffer(lay.pair_to_slot.buffer, lay.pair_to_slot.offset, 9);
                enc.setValue(args, 10);
            } else if (use_sk_router) {
                enc.setPipeline(nm.route_bucket_sk);
                enc.setBuffer(lay.sums_g.buffer, lay.sums_g.offset, 0);
                enc.setBuffer(router_bias.buf, router_bias.off, 1);
                enc.setBuffer(moe_pick, 0, 2);
                enc.setBuffer(moe_wts, 0, 3);
                enc.setBuffer(gate_desc.buffer, gate_desc.offset, 4);
                enc.setBuffer(up_desc.buffer, up_desc.offset, 5);
                enc.setBuffer(down_desc.buffer, down_desc.offset, 6);
                enc.setBuffer(lay.plan.buffer, lay.plan.offset, 7);
                enc.setBuffer(lay.bucket_pairs.buffer, lay.bucket_pairs.offset, 8);
                enc.setBuffer(lay.pair_to_slot.buffer, lay.pair_to_slot.offset, 9);
                enc.setValue(args, 10);
                enc.setValue(rk_splits, 11);
            } else {
                enc.setPipeline(nm.route_bucket);
                enc.setBuffer(moe_logits, 0, 0);
                enc.setBuffer(router_bias.buf, router_bias.off, 1);
                enc.setBuffer(moe_pick, 0, 2);
                enc.setBuffer(moe_wts, 0, 3);
                enc.setBuffer(gate_desc.buffer, gate_desc.offset, 4);
                enc.setBuffer(up_desc.buffer, up_desc.offset, 5);
                enc.setBuffer(down_desc.buffer, down_desc.offset, 6);
                enc.setBuffer(lay.plan.buffer, lay.plan.offset, 7);
                enc.setBuffer(lay.bucket_pairs.buffer, lay.bucket_pairs.offset, 8);
                enc.setBuffer(lay.pair_to_slot.buffer, lay.pair_to_slot.offset, 9);
                enc.setValue(args, 10);
            }
            enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
            enc.barrier();
        },
        .shared_only => {
            if (shared_opt) |sh_w| {
                const np = &p.nax.?;
                const w1 = sh_w.gate.exl3.?;
                const w3 = sh_w.up.exl3.?;
                const w2 = sh_w.down.exl3.?;
                const rot_h = align256(@as(usize, rows) * w1.k * 2);
                const rot_i = align256(@as(usize, rows) * w2.k * 2);
                const gu_stride = align256(@as(usize, rows) * w1.n * 4);
                const sh_s_base = @max(2 * rot_h, rot_i);
                const rot_g = viewBuf(scratch, lay.tail);
                const rot_u = viewBuf(scratch, lay.tail + rot_h);
                const sg = viewBuf(scratch, lay.tail + sh_s_base);
                const su = viewBuf(scratch, lay.tail + sh_s_base + gu_stride);
                const rot_d = viewBuf(scratch, lay.tail);
                const sd = viewBuf(scratch, lay.tail + rot_i);
                const r_gu: x3.Rows = .{ .count = rows, .x_stride = w1.k, .y_stride = w1.n, .output = .bf16 };
                const r_dn: x3.Rows = .{ .count = rows, .x_stride = w2.k, .y_stride = w2.n, .output = .bf16 };
                try x3_nax.encodeRotateIn(&p.proj, enc, w1, viewBuf(x_norm, 0), rot_g, r_gu);
                try x3_nax.encodeRotateIn(&p.proj, enc, w3, viewBuf(x_norm, 0), rot_u, r_gu);
                enc.barrier();
                try np.encodeMatmul(enc, w1, sh_w.gate.nax.?.kind, sh_w.gate.nax.?.buf, sh_w.gate.nax.?.off, rot_g, sg, rows);
                try np.encodeMatmul(enc, w3, sh_w.up.nax.?.kind, sh_w.up.nax.?.buf, sh_w.up.nax.?.off, rot_u, su, rows);
                enc.barrier();
                encodeRotOutSiluRotIn(nm, enc, w1, w3, w2, sg, su, rot_d, rows);
                enc.barrier();
                try np.encodeMatmul(enc, w2, sh_w.down.nax.?.kind, sh_w.down.nax.?.buf, sh_w.down.nax.?.off, rot_d, sd, rows);
                enc.barrier();
                try x3_nax.encodeRotateOut(&p.proj, enc, w2, sd, viewBuf(mlp_shared, 0), r_dn);
                enc.barrier();
            }
        },
        .rot_in_gu => {
            enc.setPipeline(nm.rot_in_gu);
            enc.setBuffer(x_norm, 0, 0);
            enc.setBuffer(moe_pick, 0, 1);
            enc.setBuffer(lay.bucket_pairs.buffer, lay.bucket_pairs.offset, 2);
            enc.setBuffer(gate_desc.buffer, gate_desc.offset, 3);
            enc.setBuffer(up_desc.buffer, up_desc.offset, 4);
            enc.setBuffer(lay.x_rot_g.buffer, lay.x_rot_g.offset, 5);
            enc.setBuffer(lay.x_rot_u.buffer, lay.x_rot_u.offset, 6);
            enc.setValue(args, 7);
            enc.dispatchGroups(.{ .width = c.hidden / 128, .height = slots, .depth = 1 }, .{ .width = 32 });
            enc.barrier();
        },
        .routed_gu => {
            enc.setPipeline(nm.bucket_plan);
            enc.setBuffer(moe_pick, 0, 0);
            enc.setBuffer(gate_desc.buffer, gate_desc.offset, 1);
            enc.setBuffer(up_desc.buffer, up_desc.offset, 2);
            enc.setBuffer(down_desc.buffer, down_desc.offset, 3);
            enc.setBuffer(lay.plan.buffer, lay.plan.offset, 4);
            enc.setBuffer(lay.bucket_pairs.buffer, lay.bucket_pairs.offset, 5);
            enc.setBuffer(lay.pair_to_slot.buffer, lay.pair_to_slot.offset, 6);
            enc.setValue(args, 7);
            enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
            enc.barrier();
            const pipes_gu: *const [nax_num_cls]mtl.Pipeline = if (rows == 1) &nm.m1 else &nm.m8;
            const pipes_gu4: *const [nax_num_cls]mtl.Pipeline = if (rows == 1) &nm.m1_sk4 else &nm.m8_sk4;
            dispatchNaxGu(enc, pipes_gu, pipes_gu4, ml.gate_cls_mask, lay.x_rot_g, gate_desc, lay.plan, @offsetOf(NaxPlan, "ind_g"), @offsetOf(NaxPlan, "bidx_g"), lay.sums_g, c.hidden, c.moe_inter);
            dispatchNaxGu(enc, pipes_gu, pipes_gu4, ml.up_cls_mask, lay.x_rot_u, up_desc, lay.plan, @offsetOf(NaxPlan, "ind_u"), @offsetOf(NaxPlan, "bidx_u"), lay.sums_u, c.hidden, c.moe_inter);
            enc.barrier();
        },
        .swiglu_rot => {
            enc.setPipeline(nm.swiglu_rot);
            enc.setBuffer(lay.sums_g.buffer, lay.sums_g.offset, 0);
            enc.setBuffer(lay.sums_u.buffer, lay.sums_u.offset, 1);
            enc.setBuffer(moe_wts, 0, 2);
            enc.setBuffer(moe_pick, 0, 3);
            enc.setBuffer(lay.bucket_pairs.buffer, lay.bucket_pairs.offset, 4);
            enc.setBuffer(gate_desc.buffer, gate_desc.offset, 5);
            enc.setBuffer(up_desc.buffer, up_desc.offset, 6);
            enc.setBuffer(down_desc.buffer, down_desc.offset, 7);
            enc.setBuffer(lay.act_rot.buffer, lay.act_rot.offset, 8);
            enc.setValue(args, 9);
            enc.dispatchGroups(.{ .width = c.moe_inter / 128, .height = slots, .depth = 1 }, .{ .width = 32 });
            enc.barrier();
        },
        .routed_down => {
            enc.setPipeline(nm.bucket_plan);
            enc.setBuffer(moe_pick, 0, 0);
            enc.setBuffer(gate_desc.buffer, gate_desc.offset, 1);
            enc.setBuffer(up_desc.buffer, up_desc.offset, 2);
            enc.setBuffer(down_desc.buffer, down_desc.offset, 3);
            enc.setBuffer(lay.plan.buffer, lay.plan.offset, 4);
            enc.setBuffer(lay.bucket_pairs.buffer, lay.bucket_pairs.offset, 5);
            enc.setBuffer(lay.pair_to_slot.buffer, lay.pair_to_slot.offset, 6);
            enc.setValue(args, 7);
            enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
            enc.barrier();
            const pipes_dn: *const [nax_num_cls]mtl.Pipeline = if (rows == 1) &nm.m1_sk4 else &nm.m8_sk4;
            const dn_sk2 = if (rows == 1) nm.m1_sk2_h4_mcg else nm.m8_sk2_h4_mcg;
            dispatchNaxDown(enc, pipes_dn, dn_sk2, ml.down_cls_mask, lay.act_rot, down_desc, lay.plan, lay.sums_d, c.moe_inter, c.hidden);
            enc.barrier();
        },
        .combine => {
            enc.setPipeline(nm.combine);
            enc.setBuffer(lay.sums_d.buffer, lay.sums_d.offset, 0);
            enc.setBuffer(mlp_shared, 0, 1);
            enc.setBuffer(moe_pick, 0, 2);
            enc.setBuffer(lay.pair_to_slot.buffer, lay.pair_to_slot.offset, 3);
            enc.setBuffer(down_desc.buffer, down_desc.offset, 4);
            enc.setBuffer(out_h, 0, 5);
            enc.setValue(args, 6);
            enc.dispatchGroups(.{ .width = c.hidden / 128, .height = rows, .depth = 1 }, .{ .width = 32 });
            enc.barrier();
        },
    }
}

/// Read back the total active bucket count currently in scratch plan.
pub fn readPlanBuckets(scratch: mtl.Buffer) u32 {
    const p: *const NaxPlan = @ptrCast(@alignCast(scratch.contents()));
    return p.total_buckets;
}

/// Complete GLM-5.4 EXL3 MoE layer (router + shared expert + routed experts + combine -> out_h).
/// Uses K-contiguous Metal 4 NAX MoE when repacked; otherwise overlaps shared expert behind fast MoE.
pub fn encodeMoe(
    p: *const Pipes,
    enc: mtl.ComputeEncoder,
    k: anytype,
    experts: *const Experts,
    phys: u32,
    router_w: anytype,
    router_bias: anytype,
    shared_opt: anytype,
    x_norm: mtl.Buffer,
    moe_logits: mtl.Buffer,
    moe_pick: mtl.Buffer,
    moe_wts: mtl.Buffer,
    mlp_g: mtl.Buffer,
    mlp_u: mtl.Buffer,
    mlp_act: mtl.Buffer,
    mlp_shared: mtl.Buffer,
    moe_act: mtl.Buffer,
    moe_routed: mtl.Buffer,
    out_h: mtl.Buffer,
    scratch: mtl.Buffer,
    rows: u32,
    c: *const cfg.Config,
    allow_nax: bool,
) !void {
    _ = try encodeMoeFused(p, enc, k, experts, phys, router_w, router_bias, shared_opt, x_norm, moe_logits, moe_pick, moe_wts, mlp_g, mlp_u, mlp_act, mlp_shared, moe_act, moe_routed, out_h, scratch, rows, c, allow_nax, null);
}

pub fn encodeMoeFused(
    p: *const Pipes,
    enc: mtl.ComputeEncoder,
    k: anytype,
    experts: *const Experts,
    phys: u32,
    router_w: anytype,
    router_bias: anytype,
    shared_opt: anytype,
    x_norm: mtl.Buffer,
    moe_logits: mtl.Buffer,
    moe_pick: mtl.Buffer,
    moe_wts: mtl.Buffer,
    mlp_g: mtl.Buffer,
    mlp_u: mtl.Buffer,
    mlp_act: mtl.Buffer,
    mlp_shared: mtl.Buffer,
    moe_act: mtl.Buffer,
    moe_routed: mtl.Buffer,
    out_h: mtl.Buffer,
    scratch: mtl.Buffer,
    rows: u32,
    c: *const cfg.Config,
    allow_nax: bool,
    next_fuse: ?NextLayerFuse,
) !bool {
    const ml = experts.layers[phys];
    if (ml.table == null) return error.MissingExl3Experts;
    if (ml.nax_routed) if (p.nax_moe) |*nm| {
        return try encodeMoeNaxFused(p, nm, enc, k, ml, router_w, router_bias, shared_opt, x_norm, moe_logits, moe_pick, moe_wts, mlp_g, mlp_u, mlp_act, mlp_shared, out_h, scratch, rows, c, allow_nax, next_fuse);
    };
    const has_shared = shared_opt != null;

    // 1A) Overlapped decode path for rows <= 8 when shared expert uses K-repacked NAX m8 or x3_fast narrow halves.
    if (rows <= 8 and !allow_nax and has_shared) {
        const sh_w = shared_opt.?;
        if (sh_w.gate.exl3 != null and sh_w.up.exl3 != null and sh_w.down.exl3 != null) {
            const w1 = sh_w.gate.exl3.?;
            const w3 = sh_w.up.exl3.?;
            const w2 = sh_w.down.exl3.?;
            const use_nax_sh = p.nax != null and sh_w.gate.nax != null and sh_w.up.nax != null and sh_w.down.nax != null;
            const h1 = x3_fast.dispatch.fastHalvesIdx(w1.width.halves);
            const h3 = x3_fast.dispatch.fastHalvesIdx(w3.width.halves);
            const h2 = x3_fast.dispatch.fastHalvesIdx(w2.width.halves);
            if ((use_nax_sh or (h1 != null and h3 != null and h2 != null)) and w1.n % 128 == 0 and w2.n % 128 == 0 and w1.n == w3.n) {
                const slots: usize = @as(usize, rows) * c.topk;
                const gu_slots: usize = slots * 2;
                const gu_part = try x3_fast.partialsOffset(c.hidden, c.moe_inter, gu_slots);
                const dn_part = try x3_fast.partialsOffset(c.moe_inter, c.hidden, slots);
                const plan_tail = @max(gu_part + x3_fast.moe_plan_bytes, dn_part + x3_fast.moe_plan_bytes);
                const plan_off = plan_tail - x3_fast.moe_plan_bytes;
                const routes_bytes = x3_fast.align16(gu_slots * 4);
                const fast_need = plan_tail + 2 * routes_bytes;
                const rot_h = x3_fast.align16(@as(usize, rows) * w1.k * 2);
                const rot_i = x3_fast.align16(@as(usize, rows) * w2.k * 2);
                const gu_stride = x3_fast.align16(@as(usize, rows) * w1.n * 4);
                const dn_stride = x3_fast.align16(@as(usize, rows) * w2.n * 4);
                const shared_need = @max(2 * rot_h + 2 * gu_stride, rot_i + dn_stride);
                const tail = x3_fast.align16(fast_need);
                if (tail + shared_need <= scratch.length()) {
                    const rot_g = viewBuf(scratch, tail);
                    const rot_u = viewBuf(scratch, tail + rot_h);
                    const sg = viewBuf(scratch, tail + 2 * rot_h);
                    const su = viewBuf(scratch, tail + 2 * rot_h + gu_stride);
                    const rot_d = viewBuf(scratch, tail);
                    const sd = viewBuf(scratch, tail + rot_i);
                    const base = viewBuf(scratch, 0);
                    const fused_ids = viewBuf(scratch, plan_tail);
                    const fused_sources = viewBuf(scratch, plan_tail + routes_bytes);
                    const gu_plan = viewBuf(scratch, plan_off);
                    const dn_plan = viewBuf(scratch, plan_off + 4096);
                    const rows_plans = viewBuf(scratch, plan_off);
                    const rows_dn_plan = rows_plans;
                    const rows_gu_plan = viewBuf(scratch, plan_off + x3_fast.moe_rows_plan_bytes);
                    const gu_sums_off = try x3_fast.sumsOffset(c.hidden, gu_slots);
                    const dn_sums_off = try x3_fast.sumsOffset(c.moe_inter, slots);
                    const gu_sums_gate = viewBuf(scratch, gu_sums_off);
                    const gu_sums_up = viewBuf(scratch, gu_sums_off + slots * c.moe_inter * 4);
                    const dn_sums = viewBuf(scratch, dn_sums_off);
                    const gate_desc = ml.gateView();
                    const down_desc = ml.downView();
                    const use_multi = rows >= 2 and gu_slots <= 128 and slots <= 128 and !ml.no_mul1;
                    const use_rows = !use_multi and rows >= 2 and ml.all_h5_mcg and
                        slots <= x3_fast.moe_rows_max_slots and (c.hidden % 32) == 0 and (c.moe_inter % 32) == 0;
                    const aw1 = try denseFastArgs(w1, rows, false);
                    const aw3 = try denseFastArgs(w3, rows, false);
                    const aw2 = try denseFastArgs(w2, rows, false);
                    const r_gu: x3.Rows = .{ .count = rows, .x_stride = w1.k, .y_stride = w1.n, .output = .bf16 };
                    const r_dn: x3.Rows = .{ .count = rows, .x_stride = w2.k, .y_stride = w2.n, .output = .bf16 };

                    // Wave 1 (parallel): router + shared gate/up rotate_in -> 1 barrier
                    try k.encodeLinearBf16F32(enc, x_norm, 0, router_w, moe_logits, rows, c.hidden, c.experts, false);
                    if (use_nax_sh) {
                        if (p.nax_moe != null and (w1.k % 128) == 0) {
                            encodeRotInBf16(&p.nax_moe.?, enc, w1, viewBuf(x_norm, 0), rot_g, rows);
                            encodeRotInBf16(&p.nax_moe.?, enc, w3, viewBuf(x_norm, 0), rot_u, rows);
                        } else {
                            try x3_nax.encodeRotateIn(&p.proj, enc, w1, viewBuf(x_norm, 0), rot_g, r_gu);
                            try x3_nax.encodeRotateIn(&p.proj, enc, w3, viewBuf(x_norm, 0), rot_u, r_gu);
                        }
                    } else {
                        rotateInDenseNB(&p.fast, enc, w1, viewBuf(x_norm, 0), rot_g, aw1);
                        rotateInDenseNB(&p.fast, enc, w3, viewBuf(x_norm, 0), rot_u, aw3);
                    }
                    enc.barrier();

                    // Wave 2 (parallel): moe_route + shared gate/up NAX m8 or narrow sums -> 1 barrier
                    try k.encodeMoeRoute(enc, moe_logits, router_bias, moe_pick, moe_wts, rows, c.experts, c.topk, c.routed_scale);
                    if (use_nax_sh) {
                        const nr1 = sh_w.gate.nax.?;
                        const nr3 = sh_w.up.nax.?;
                        try p.nax.?.encodeMatmul(enc, w1, nr1.kind, nr1.buf, nr1.off, rot_g, sg, rows);
                        try p.nax.?.encodeMatmul(enc, w3, nr3.kind, nr3.buf, nr3.off, rot_u, su, rows);
                    } else {
                        narrowSumsNB(&p.fast, enc, w1, h1.?, rot_g, sg, aw1);
                        narrowSumsNB(&p.fast, enc, w3, h3.?, rot_u, su, aw3);
                    }
                    enc.barrier();

                    // Wave 3 (parallel): shared gate/up rotate_out + gateup_routes (emits trailing barrier)
                    if (use_nax_sh) {
                        try x3_nax.encodeRotateOut(&p.proj, enc, w1, sg, viewBuf(mlp_g, 0), r_gu);
                        try x3_nax.encodeRotateOut(&p.proj, enc, w3, su, viewBuf(mlp_u, 0), r_gu);
                    } else {
                        rotateOutDenseNB(&p.fast, enc, w1, sg, viewBuf(mlp_g, 0), aw1);
                        rotateOutDenseNB(&p.fast, enc, w3, su, viewBuf(mlp_u, 0), aw3);
                    }
                    x3_fast.encode.encodeGateUpRoutes(&p.fast, enc, viewBuf(moe_pick, 0), fused_ids, fused_sources, .{
                        .rows = rows,
                        .picks = c.topk,
                        .experts = ml.count,
                    });

                    const a_gu: x3_fast.FastArgs = .{
                        .k = c.hidden,
                        .n = c.moe_inter,
                        .rows = @intCast(gu_slots),
                        .halves = 0,
                        .codebook = 0,
                        .su_signs = 0,
                        .sv_signs = 0,
                        .has_bias = 0,
                        .output_f32 = 0,
                        .input_ids = 1,
                        .output_ids = 0,
                        .routed = 1,
                        .expert_id = 0,
                        .repeat = 1,
                        .indexed = 1,
                        .experts = ml.count * 2,
                        .splits = 1,
                        .x_stride = c.hidden,
                        .y_stride = c.moe_inter,
                        .tile_k_stride = 0,
                        .tile_n_stride = 0,
                    };
                    const a_dn: x3_fast.FastArgs = .{
                        .k = c.moe_inter,
                        .n = c.hidden,
                        .rows = @intCast(slots),
                        .halves = 0,
                        .codebook = 0,
                        .su_signs = 0,
                        .sv_signs = 0,
                        .has_bias = 0,
                        .output_f32 = 0,
                        .input_ids = 0,
                        .output_ids = 0,
                        .routed = 1,
                        .expert_id = 0,
                        .repeat = 1,
                        .indexed = 1,
                        .experts = ml.count,
                        .splits = 1,
                        .x_stride = c.moe_inter,
                        .y_stride = c.hidden,
                        .tile_k_stride = 0,
                        .tile_n_stride = 0,
                    };

                    // Wave 4 (parallel): shared SiLU-mul + multi-row/rows plans + routed rotate_in
                    try k.encodeSiluMul(enc, mlp_g, mlp_u, mlp_act, rows, @intCast(w1.n));
                    if (use_multi) {
                        planMulti(&p.fast, enc, gate_desc, fused_ids, gu_plan, a_gu);
                        planMulti(&p.fast, enc, down_desc, viewBuf(moe_pick, 0), dn_plan, a_dn);
                    } else if (use_rows) {
                        try x3_fast.encode.encodeRowsPlan(&p.fast, enc, viewBuf(moe_pick, 0), rows_plans, .{
                            .slots = @intCast(slots),
                            .experts = ml.count,
                            .gu_n = c.moe_inter,
                            .dn_n = c.hidden,
                        });
                    }
                    rotateInRouted(&p.fast, enc, viewBuf(x_norm, 0), base, a_gu, fused_sources, fused_ids, gate_desc);

                    // Wave 5 (parallel): shared down rotate_in + routed gate/up (emits trailing barrier)
                    if (use_nax_sh) {
                        try x3_nax.encodeRotateIn(&p.proj, enc, w2, viewBuf(mlp_act, 0), rot_d, r_dn);
                    } else {
                        rotateInDenseNB(&p.fast, enc, w2, viewBuf(mlp_act, 0), rot_d, aw2);
                    }
                    if (use_multi)
                        routedPassMulti(&p.fast, enc, base, gate_desc, gu_plan, gu_sums_gate, a_gu)
                    else if (use_rows)
                        routedPassRows(&p.fast, enc, base, gate_desc, rows_gu_plan, gu_sums_gate, a_gu)
                    else
                        routedPass(&p.fast, enc, base, gate_desc, fused_ids, gu_sums_gate, a_gu, ml.all_h5_mcg);

                    // Wave 6 (parallel): shared down NAX m8 or narrow sums + fused routed SwiGLU prerotate
                    if (use_nax_sh) {
                        const nr2 = sh_w.down.nax.?;
                        try p.nax.?.encodeMatmul(enc, w2, nr2.kind, nr2.buf, nr2.off, rot_d, sd, rows);
                    } else {
                        narrowSumsNB(&p.fast, enc, w2, h2.?, rot_d, sd, aw2);
                    }
                    x3_fast.encode.encodeRotSwiGLUPreRotate(&p.fast, enc, gu_sums_gate, gu_sums_up, viewBuf(moe_wts, 0), viewBuf(moe_pick, 0), fused_ids, gate_desc, down_desc, base, .{
                        .rows = @intCast(slots),
                        .k = c.moe_inter,
                        .weighted = 1,
                        .experts = ml.count,
                        .gateup_experts = ml.count * 2,
                        .up_row_off = @intCast(slots),
                        .act_quant = 0,
                        .limit = std.math.inf(f32),
                    });

                    // Wave 7 (parallel): shared down rotate_out + routed down (emits trailing barrier)
                    if (use_nax_sh) {
                        try x3_nax.encodeRotateOut(&p.proj, enc, w2, sd, viewBuf(mlp_shared, 0), r_dn);
                    } else {
                        rotateOutDenseNB(&p.fast, enc, w2, sd, viewBuf(mlp_shared, 0), aw2);
                    }
                    if (use_multi)
                        routedPassMulti(&p.fast, enc, base, down_desc, dn_plan, dn_sums, a_dn)
                    else if (use_rows)
                        routedPassRows(&p.fast, enc, base, down_desc, rows_dn_plan, dn_sums, a_dn)
                    else
                        routedPass(&p.fast, enc, base, down_desc, viewBuf(moe_pick, 0), dn_sums, a_dn, ml.all_h5_mcg);

                    // Wave 8: fused down rotate_out + ascending-expert combine + shared add -> out_h
                    x3_fast.encode.encodeRotCombine(&p.fast, enc, dn_sums, viewBuf(mlp_shared, 0), viewBuf(moe_pick, 0), down_desc, viewBuf(out_h, 0), .{
                        .rows = rows,
                        .n = c.hidden,
                        .picks = c.topk,
                        .experts = ml.count,
                        .shared_stride = c.hidden,
                        .y_stride = c.hidden,
                        .has_shared = 1,
                    });
                    return false;
                }
            }
        }
    }

    // 1B) Overlapped fast decode fallback for rows <= 8 when shared expert is h4/h5 (e.g. 2.0 bpw MTP Layer 78).
    if (rows <= 8 and !allow_nax and has_shared) if (p.fast_decode) |*fd| {
        const sh_w = shared_opt.?;
        if (sh_w.gate.exl3 != null and sh_w.up.exl3 != null and sh_w.down.exl3 != null and
            x3_fast.dispatch.fastHalvesIdx(sh_w.gate.exl3.?.width.halves) == null)
        {
            const w1 = sh_w.gate.exl3.?;
            const w3 = sh_w.up.exl3.?;
            const w2 = sh_w.down.exl3.?;
            if (x3_fd.eligible(w1, rows) and x3_fd.eligible(w3, rows) and x3_fd.eligible(w2, rows) and
                w1.n % 128 == 0 and w2.n % 128 == 0 and w1.n == w3.n)
            {
                const slots: usize = @as(usize, rows) * c.topk;
                const gu_slots: usize = slots * 2;
                const gu_part = try x3_fast.partialsOffset(c.hidden, c.moe_inter, gu_slots);
                const dn_part = try x3_fast.partialsOffset(c.moe_inter, c.hidden, slots);
                const plan_tail = @max(gu_part + x3_fast.moe_plan_bytes, dn_part + x3_fast.moe_plan_bytes);
                const plan_off = plan_tail - x3_fast.moe_plan_bytes;
                const routes_bytes = x3_fast.align16(gu_slots * 4);
                const fast_need = plan_tail + 2 * routes_bytes;
                const gu_stride = x3_fast.align16(@as(usize, rows) * w1.n * 4);
                const shared_need = @max(2 * gu_stride, x3_fast.align16(@as(usize, rows) * w2.n * 4));
                const tail = x3_fast.align16(fast_need);
                if (tail + shared_need <= scratch.length()) {
                    const sg = viewBuf(scratch, tail);
                    const su = viewBuf(scratch, tail + gu_stride);
                    const base = viewBuf(scratch, 0);
                    const fused_ids = viewBuf(scratch, plan_tail);
                    const fused_sources = viewBuf(scratch, plan_tail + routes_bytes);
                    const gu_plan = viewBuf(scratch, plan_off);
                    const dn_plan = viewBuf(scratch, plan_off + 4096);
                    const rows_plans = viewBuf(scratch, plan_off);
                    const rows_dn_plan = rows_plans;
                    const rows_gu_plan = viewBuf(scratch, plan_off + x3_fast.moe_rows_plan_bytes);
                    const gu_sums_off = try x3_fast.sumsOffset(c.hidden, gu_slots);
                    const dn_sums_off = try x3_fast.sumsOffset(c.moe_inter, slots);
                    const gu_sums_gate = viewBuf(scratch, gu_sums_off);
                    const gu_sums_up = viewBuf(scratch, gu_sums_off + slots * c.moe_inter * 4);
                    const dn_sums = viewBuf(scratch, dn_sums_off);
                    const gate_desc = ml.gateView();
                    const down_desc = ml.downView();
                    const use_multi = rows >= 2 and gu_slots <= 128 and slots <= 128 and !ml.no_mul1;
                    const use_rows = !use_multi and rows >= 2 and ml.all_h5_mcg and
                        slots <= x3_fast.moe_rows_max_slots and (c.hidden % 32) == 0 and (c.moe_inter % 32) == 0;

                    try k.encodeLinearBf16F32(enc, x_norm, 0, router_w, moe_logits, rows, c.hidden, c.experts, false);
                    try x3_fd.encodeSums(fd, enc, w1, viewBuf(x_norm, 0), sg, rows);
                    try x3_fd.encodeSums(fd, enc, w3, viewBuf(x_norm, 0), su, rows);
                    enc.barrier();

                    try k.encodeMoeRoute(enc, moe_logits, router_bias, moe_pick, moe_wts, rows, c.experts, c.topk, c.routed_scale);
                    try x3_fd.rotateOut(&p.proj, enc, w1, sg, viewBuf(mlp_g, 0), rows, false);
                    try x3_fd.rotateOut(&p.proj, enc, w3, su, viewBuf(mlp_u, 0), rows, false);
                    enc.barrier();

                    try k.encodeSiluMul(enc, mlp_g, mlp_u, mlp_act, rows, @intCast(w1.n));
                    x3_fast.encode.encodeGateUpRoutes(&p.fast, enc, viewBuf(moe_pick, 0), fused_ids, fused_sources, .{
                        .rows = rows,
                        .picks = c.topk,
                        .experts = ml.count,
                    });

                    const a_gu: x3_fast.FastArgs = .{
                        .k = c.hidden,
                        .n = c.moe_inter,
                        .rows = @intCast(gu_slots),
                        .halves = 0,
                        .codebook = 0,
                        .su_signs = 0,
                        .sv_signs = 0,
                        .has_bias = 0,
                        .output_f32 = 0,
                        .input_ids = 1,
                        .output_ids = 0,
                        .routed = 1,
                        .expert_id = 0,
                        .repeat = 1,
                        .indexed = 1,
                        .experts = ml.count * 2,
                        .splits = 1,
                        .x_stride = c.hidden,
                        .y_stride = c.moe_inter,
                        .tile_k_stride = 0,
                        .tile_n_stride = 0,
                    };
                    const a_dn: x3_fast.FastArgs = .{
                        .k = c.moe_inter,
                        .n = c.hidden,
                        .rows = @intCast(slots),
                        .halves = 0,
                        .codebook = 0,
                        .su_signs = 0,
                        .sv_signs = 0,
                        .has_bias = 0,
                        .output_f32 = 0,
                        .input_ids = 0,
                        .output_ids = 0,
                        .routed = 1,
                        .expert_id = 0,
                        .repeat = 1,
                        .indexed = 1,
                        .experts = ml.count,
                        .splits = 1,
                        .x_stride = c.moe_inter,
                        .y_stride = c.hidden,
                        .tile_k_stride = 0,
                        .tile_n_stride = 0,
                    };

                    try x3_fd.encodeSums(fd, enc, w2, viewBuf(mlp_act, 0), sg, rows);
                    if (use_multi) {
                        planMulti(&p.fast, enc, gate_desc, fused_ids, gu_plan, a_gu);
                        planMulti(&p.fast, enc, down_desc, viewBuf(moe_pick, 0), dn_plan, a_dn);
                    } else if (use_rows) {
                        try x3_fast.encode.encodeRowsPlan(&p.fast, enc, viewBuf(moe_pick, 0), rows_plans, .{
                            .slots = @intCast(slots),
                            .experts = ml.count,
                            .gu_n = c.moe_inter,
                            .dn_n = c.hidden,
                        });
                    }
                    rotateInRouted(&p.fast, enc, viewBuf(x_norm, 0), base, a_gu, fused_sources, fused_ids, gate_desc);

                    try x3_fd.rotateOut(&p.proj, enc, w2, sg, viewBuf(mlp_shared, 0), rows, false);
                    if (use_multi)
                        routedPassMulti(&p.fast, enc, base, gate_desc, gu_plan, gu_sums_gate, a_gu)
                    else if (use_rows)
                        routedPassRows(&p.fast, enc, base, gate_desc, rows_gu_plan, gu_sums_gate, a_gu)
                    else
                        routedPass(&p.fast, enc, base, gate_desc, fused_ids, gu_sums_gate, a_gu, ml.all_h5_mcg);

                    x3_fast.encode.encodeRotSwiGLUPreRotate(&p.fast, enc, gu_sums_gate, gu_sums_up, viewBuf(moe_wts, 0), viewBuf(moe_pick, 0), fused_ids, gate_desc, down_desc, base, .{
                        .rows = @intCast(slots),
                        .k = c.moe_inter,
                        .weighted = 1,
                        .experts = ml.count,
                        .gateup_experts = ml.count * 2,
                        .up_row_off = @intCast(slots),
                        .act_quant = 0,
                        .limit = std.math.inf(f32),
                    });

                    if (use_multi)
                        routedPassMulti(&p.fast, enc, base, down_desc, dn_plan, dn_sums, a_dn)
                    else if (use_rows)
                        routedPassRows(&p.fast, enc, base, down_desc, rows_dn_plan, dn_sums, a_dn)
                    else
                        routedPass(&p.fast, enc, base, down_desc, viewBuf(moe_pick, 0), dn_sums, a_dn, ml.all_h5_mcg);

                    x3_fast.encode.encodeRotCombine(&p.fast, enc, dn_sums, viewBuf(mlp_shared, 0), viewBuf(moe_pick, 0), down_desc, viewBuf(out_h, 0), .{
                        .rows = rows,
                        .n = c.hidden,
                        .picks = c.topk,
                        .experts = ml.count,
                        .shared_stride = c.hidden,
                        .y_stride = c.hidden,
                        .has_shared = 1,
                    });
                    return false;
                }
            }
        }
    };

    // 2) General path: router + shared MLP -> route -> Metal 4 NAX MoE (prefill >= 16) or chunked fast MoE.
    try k.encodeLinearBf16F32(enc, x_norm, 0, router_w, moe_logits, rows, c.hidden, c.experts, allow_nax);
    if (shared_opt) |sh_w| {
        if (sh_w.gate.exl3 != null and sh_w.up.exl3 != null and sh_w.down.exl3 != null) {
            try encodeDenseMlp(p, enc, k, sh_w.gate.exl3.?, sh_w.up.exl3.?, sh_w.down.exl3.?, sh_w.gate.nax, sh_w.up.nax, sh_w.down.nax, x_norm, mlp_g, mlp_u, mlp_act, mlp_shared, scratch, rows, allow_nax);
        } else {
            try k.encodeLinearEx(enc, x_norm, null, sh_w.gate, mlp_g, rows, allow_nax);
            try k.encodeLinearEx(enc, x_norm, null, sh_w.up, mlp_u, rows, allow_nax);
            enc.barrier();
            try k.encodeSiluMul(enc, mlp_g, mlp_u, mlp_act, rows, sh_w.gate.out_dim);
            enc.barrier();
            try k.encodeLinearEx(enc, mlp_act, null, sh_w.down, mlp_shared, rows, allow_nax);
        }
    }
    enc.barrier();
    try k.encodeMoeRoute(enc, moe_logits, router_bias, moe_pick, moe_wts, rows, c.experts, c.topk, c.routed_scale);
    enc.barrier();

    if (allow_nax and rows >= 16) if (p.tensorops_moe) |*tom| {
        const call: x3_to_moe.Call = .{
            .scratch = .{ .act_bytes = moe_act.length(), .eout_bytes = moe_routed.length() },
            .rows = rows,
            .experts = ml.count,
            .picks = c.topk,
            .hidden = c.hidden,
            .width = c.moe_inter,
            .limit = std.math.inf(f32),
            .has_shared = has_shared,
            .act_quant = false,
        };
        if (try x3_to_moe.encodeMoE(
            tom,
            enc,
            ml.gateView(),
            ml.upView(),
            ml.downView(),
            viewBuf(moe_pick, 0),
            viewBuf(moe_wts, 0),
            viewBuf(mlp_shared, 0),
            viewBuf(x_norm, 0),
            viewBuf(moe_act, 0),
            viewBuf(moe_routed, 0),
            viewBuf(out_h, 0),
            call,
        )) return false;
    };

    // Chunked fast MoE fallback (<= 8 rows per chunk fits scratch and 128-slot multi-row plan).
    var r_off: u32 = 0;
    while (r_off < rows) {
        const take: u32 = @min(rows - r_off, 8);
        try fastMoEChunk(
            &p.fast,
            enc,
            ml,
            viewBuf(x_norm, @as(usize, r_off) * c.hidden * 2),
            viewBuf(moe_pick, @as(usize, r_off) * c.topk * 4),
            viewBuf(moe_wts, @as(usize, r_off) * c.topk * 4),
            viewBuf(mlp_shared, @as(usize, r_off) * c.hidden * 2),
            has_shared,
            viewBuf(out_h, @as(usize, r_off) * c.hidden * 2),
            scratch,
            take,
            c.hidden,
            c.moe_inter,
            c.topk,
        );
        r_off += take;
    }
    return false;
}
