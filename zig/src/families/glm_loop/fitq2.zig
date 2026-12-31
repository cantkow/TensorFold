//! FITQ 2.0 manifest loader, streaming K-contiguous GPU repacker, and Metal 4 NAX dense/MoE dispatch for GLM-5.4.
const std = @import("std");
const mtl = @import("metal");
const cb = @import("core_bridge");
const cfg = @import("config.zig");
const sh = @import("shards.zig");

pub const core_fitq = cb.fitq;
pub const nax_max_buckets: usize = 1024;
pub const nax_num_cls: usize = 2; // 0 = fq2 (code 6), 1 = any other code (0..15)

pub const Ref = struct {
    buf: mtl.Buffer,
    off: usize = 0,
};

pub fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

pub fn codeWords(code: u8) u32 {
    const tbl = [16]u32{ 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48, 64 };
    return if (code < 16) tbl[code] else 0;
}

pub fn repackedBytes(k: u32, n: u32, code: u8) !usize {
    if (k == 0 or n == 0 or (k % 16) != 0 or (n % 32) != 0 or code >= 16) return error.UnsupportedFitq2Shape;
    const n32: usize = n / 32;
    const kt: usize = k / 16;
    const step_u32: usize = 2 * @as(usize, codeWords(code));
    return n32 * kt * step_u32 * 4;
}

pub const RepackArgs = extern struct {
    n_tiles: u32,
    k_tiles: u32,
    words: u32,
    is_plain8: u32,
};

pub const DenseArgs = extern struct {
    rows: u32,
    k: u32,
    n: u32,
    code: u32,
    rot_in: u32,
    rot_out: u32,
    k_splits: u32,
    pad0: u32 = 0,
    unit: f32,
    pad1: u32 = 0,
    pad2: u32 = 0,
    pad3: u32 = 0,
};

pub const FuseArgs = extern struct {
    rows: u32,
    dim: u32,
    code: u32,
    rot_out: u32,
    k_splits: u32,
    write_norm: u32,
    code_u: u32 = 0,
    rot_out_u: u32 = 0,
    unit: f32,
    unit_u: f32 = 0.0,
    eps: f32 = 0.0,
    pad0: u32 = 0,
};

pub const Expert = extern struct {
    w_k: u64,
    s_row: u64,
    sign_out: u64,
    n32_stride: u64,
    unit: f32,
    code: u32,
    rot_out: u32,
    pad0: u32 = 0,
};

pub const NaxBucket = extern struct {
    expert: u32,
    offset: u32,
    count: u32,
    pad: u32,
};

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

pub const I8QuantArgs = extern struct {
    rows: u32,
    k: u32,
    rot_in: u32,
    pad0: u32 = 0,
};

pub const I8DecodeArgs = extern struct {
    k: u32,
    n_start: u32,
    n_count: u32,
    code: u32,
};

pub const I8MatmulArgs = extern struct {
    rows: u32,
    k: u32,
    n_start: u32,
    n_count: u32,
    n_total: u32,
    rot_out: u32,
    out_f32: u32,
    pad0: u32 = 0,
    w_scale: f32,
    pad1: u32 = 0,
    pad2: u32 = 0,
    pad3: u32 = 0,
};

comptime {
    if (@sizeOf(RepackArgs) != 16) @compileError("fitq2.RepackArgs ABI mismatch");
    if (@sizeOf(DenseArgs) != 48) @compileError("fitq2.DenseArgs ABI mismatch");
    if (@sizeOf(FuseArgs) != 48) @compileError("fitq2.FuseArgs ABI mismatch");
    if (@sizeOf(I8QuantArgs) != 16) @compileError("fitq2.I8QuantArgs ABI mismatch");
    if (@sizeOf(I8DecodeArgs) != 16) @compileError("fitq2.I8DecodeArgs ABI mismatch");
    if (@sizeOf(I8MatmulArgs) != 48) @compileError("fitq2.I8MatmulArgs ABI mismatch");
    if (@sizeOf(Expert) != 48) @compileError("fitq2.Expert ABI mismatch");
    if (@sizeOf(NaxBucket) != 16) @compileError("fitq2.NaxBucket ABI mismatch");
    if (@sizeOf(NaxMoeArgs) != 32) @compileError("fitq2.NaxMoeArgs ABI mismatch");
}

pub const Linear = struct {
    w_k: Ref,
    s_row: Ref,
    sign_in: Ref,
    sign_out: Ref,
    code: u8,
    rot_in: u16,
    rot_out: u16,
    unit: f32,
    k: u32,
    n: u32,
};

pub const ManifestRec = struct {
    kind: enum(u8) { exact, @"packed", plain8, signs },
    code: u8 = 0,
    rot_in: u16 = 1,
    rot_out: u16 = 1,
    unit: f32 = 1.0,
    sign_in_name: ?[]const u8 = null,
    payload_st: []const u8 = "",
    s_row_st: []const u8 = "",
    out_signs_st: []const u8 = "",
    bits_st: []const u8 = "",
    data_st: []const u8 = "",
};

/// Parsed view of `fitq_manifest.json` keyed by logical tensor name.
pub const Manifest = struct {
    arena: std.heap.ArenaAllocator,
    recs: std.StringHashMapUnmanaged(ManifestRec) = .empty,
    total_shard_bytes: u64 = 0,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Manifest {
        var m: Manifest = .{ .arena = std.heap.ArenaAllocator.init(gpa) };
        errdefer m.deinit();
        const a = m.arena.allocator();

        const path = try std.fs.path.join(a, &.{ dir, core_fitq.v2.manifest_filename });
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(core_fitq.v2.max_manifest_bytes));
        const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{}) catch return error.BadFitqManifest;
        if (parsed != .object) return error.BadFitqManifest;
        const fmt = parsed.object.get("format") orelse return error.BadFitqManifest;
        const ver = parsed.object.get("version") orelse return error.BadFitqManifest;
        if (fmt != .string or !std.mem.eql(u8, fmt.string, "FITQ") or ver != .integer or ver.integer != 2)
            return error.BadFitqManifest;
        if (parsed.object.get("meta")) |meta| if (meta == .object) {
            if (meta.object.get("shards")) |shs| if (shs == .array) {
                for (shs.array.items) |it| if (it == .object) {
                    if (it.object.get("bytes")) |bv| if (bv == .integer and bv.integer > 0) {
                        m.total_shard_bytes += @intCast(bv.integer);
                    };
                };
            };
        };

        const tensors = parsed.object.get("tensors") orelse return error.BadFitqManifest;
        if (tensors != .object) return error.BadFitqManifest;
        try m.recs.ensureTotalCapacity(a, @intCast(tensors.object.count()));

        for (tensors.object.keys(), tensors.object.values()) |tname, val| {
            if (val != .object) return error.BadFitqManifest;
            const obj = val.object;
            const kv = obj.get("kind") orelse return error.BadFitqManifest;
            if (kv != .string) return error.BadFitqManifest;
            const parts = obj.get("parts") orelse return error.BadFitqManifest;
            if (parts != .object) return error.BadFitqManifest;
            const po = parts.object;

            var rec: ManifestRec = .{ .kind = .exact };
            if (std.mem.eql(u8, kv.string, "exact")) {
                rec.kind = .exact;
                rec.data_st = if (po.get("data")) |v| (if (v == .string) v.string else return error.BadFitqManifest) else tname;
            } else if (std.mem.eql(u8, kv.string, "signs")) {
                rec.kind = .signs;
                rec.bits_st = if (po.get("bits")) |v| (if (v == .string) v.string else return error.BadFitqManifest) else return error.BadFitqManifest;
            } else if (std.mem.eql(u8, kv.string, "packed") or std.mem.eql(u8, kv.string, "plain8")) {
                const is_p8 = std.mem.eql(u8, kv.string, "plain8");
                rec.kind = if (is_p8) .plain8 else .@"packed";
                if (is_p8) {
                    rec.code = 15;
                    rec.unit = 1.0;
                    rec.payload_st = if (po.get("u8")) |v| (if (v == .string) v.string else return error.BadFitqManifest) else return error.BadFitqManifest;
                } else {
                    const cn = obj.get("code") orelse return error.BadFitqManifest;
                    if (cn != .string) return error.BadFitqManifest;
                    const code_e = core_fitq.v2.Code.parse(cn.string) orelse return error.UnknownFitqCode;
                    rec.code = @backingInt(code_e);
                    const uv = obj.get("unit") orelse return error.BadFitqManifest;
                    rec.unit = switch (uv) {
                        .float => |f| @floatCast(f),
                        .integer => |i| @floatFromInt(i),
                        else => return error.BadFitqManifest,
                    };
                    rec.payload_st = if (po.get("streams")) |v| (if (v == .string) v.string else return error.BadFitqManifest) else return error.BadFitqManifest;
                }
                rec.s_row_st = if (po.get("s_row")) |v| (if (v == .string) v.string else return error.BadFitqManifest) else return error.BadFitqManifest;
                if (po.get("out_signs")) |v| if (v == .string) {
                    rec.out_signs_st = v.string;
                };
                if (obj.get("rot_in")) |v| if (v == .integer and v.integer > 0) {
                    rec.rot_in = @intCast(v.integer);
                };
                if (obj.get("rot_out")) |v| if (v == .integer and v.integer > 0) {
                    rec.rot_out = @intCast(v.integer);
                };
                if (obj.get("sign_in")) |v| if (v == .string) {
                    rec.sign_in_name = v.string;
                };
            } else return error.BadFitqManifest;

            m.recs.putAssumeCapacity(tname, rec);
        }
        return m;
    }

    pub fn deinit(self: *Manifest) void {
        self.arena.deinit();
    }

    pub fn get(self: *const Manifest, name: []const u8) ?ManifestRec {
        return self.recs.get(name);
    }
};

pub const MoeLayer = struct {
    table: ?mtl.Buffer = null, // [3 * experts] Expert: gate, up, down contiguous
    nax_buf: ?mtl.Buffer = null, // per-layer K-repacked weights + s_row + sign_out + shared sign_in
    gu_sign_in: ?Ref = null,
    down_sign_in: ?Ref = null,
    count: u32 = 0,
    gate_cls_mask: u8 = 0,
    up_cls_mask: u8 = 0,
    down_cls_mask: u8 = 0,

    pub fn gateOff(self: MoeLayer) usize {
        _ = self;
        return 0;
    }
    pub fn upOff(self: MoeLayer) usize {
        return @as(usize, self.count) * @sizeOf(Expert);
    }
    pub fn downOff(self: MoeLayer) usize {
        return 2 * @as(usize, self.count) * @sizeOf(Expert);
    }
};

pub const Experts = struct {
    gpa: std.mem.Allocator,
    layers: []MoeLayer,
    total_table_bytes: u64 = 0,
    total_nax_bytes: u64 = 0,
    nax_layers_count: u32 = 0,
    mapped_shards_bytes: u64 = 0,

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

pub const RepackItem = struct {
    src_buf: mtl.Buffer,
    src_off: usize,
    dst_buf: mtl.Buffer,
    dst_off: usize,
    k: u32,
    n: u32,
    code: u8,
    file_idx: u16,
};

pub const Pipes = struct {
    repack: mtl.Pipeline,
    rot_in: mtl.Pipeline,
    rot_out_bf16: mtl.Pipeline,
    rot_out_f32: mtl.Pipeline,
    qa_norm_rot: mtl.Pipeline,
    o_add_rms: mtl.Pipeline,
    dense_rot_out_ss: mtl.Pipeline,
    rms_rot_in_part: mtl.Pipeline,
    gu_swiglu_rot: mtl.Pipeline,
    bucket_plan: mtl.Pipeline,
    route_bucket: mtl.Pipeline,
    route_bucket_sk: mtl.Pipeline,
    route_bucket_sk4: mtl.Pipeline,
    moe_swiglu_rot: mtl.Pipeline,
    moe_combine: mtl.Pipeline,
    moe_combine_sh: mtl.Pipeline,
    moe_combine_sh_add_rms_rot: mtl.Pipeline,
    moe_combine_sh_add_ss: mtl.Pipeline,
    m3_dense_sk: mtl.Pipeline,
    // Metal 4 NAX pipelines (null on Metal 3)
    dense_m8_fq2: ?mtl.Pipeline = null,
    dense_m8_fq3: ?mtl.Pipeline = null,
    dense_m8_fq4: ?mtl.Pipeline = null,
    dense_m8_fq6: ?mtl.Pipeline = null,
    dense_m8_any: ?mtl.Pipeline = null,
    dense_m8_sk4_fq2: ?mtl.Pipeline = null,
    dense_m8_sk4_fq3: ?mtl.Pipeline = null,
    dense_m8_sk4_fq4: ?mtl.Pipeline = null,
    dense_m8_sk4_fq6: ?mtl.Pipeline = null,
    dense_m8_sk2_fq3: ?mtl.Pipeline = null,
    dense_m16_fq2: ?mtl.Pipeline = null,
    dense_m16_fq3: ?mtl.Pipeline = null,
    dense_m16_fq4: ?mtl.Pipeline = null,
    dense_m16_fq6: ?mtl.Pipeline = null,
    dense_m16_any: ?mtl.Pipeline = null,
    dense_m16_sk4_fq3: ?mtl.Pipeline = null,
    dense_m16_sk4_fq6: ?mtl.Pipeline = null,
    dense_m16_sk2_fq3: ?mtl.Pipeline = null,
    dense_m64_fq2: ?mtl.Pipeline = null,
    dense_m64_fq3: ?mtl.Pipeline = null,
    dense_m64_fq4: ?mtl.Pipeline = null,
    dense_m64_fq6: ?mtl.Pipeline = null,
    dense_m64_any: ?mtl.Pipeline = null,
    moe_gu_sk8_m1_fq2: ?mtl.Pipeline = null,
    moe_gu_sk8_m8_fq2: ?mtl.Pipeline = null,
    moe_gu_sk8_m16_fq2: ?mtl.Pipeline = null,
    moe_gu_sk4_m1_fq2: ?mtl.Pipeline = null,
    moe_gu_sk4_m8_fq2: ?mtl.Pipeline = null,
    moe_gu_sk4_m16_fq2: ?mtl.Pipeline = null,
    moe_gu_sk8_m1_any: ?mtl.Pipeline = null,
    moe_gu_sk8_m8_any: ?mtl.Pipeline = null,
    moe_gu_sk8_m16_any: ?mtl.Pipeline = null,
    moe_dn_sk2_m1_fq2: ?mtl.Pipeline = null,
    moe_dn_sk2_m8_fq2: ?mtl.Pipeline = null,
    moe_dn_sk2_m16_fq2: ?mtl.Pipeline = null,
    moe_dn_sk4_m1_fq2: ?mtl.Pipeline = null,
    moe_dn_sk4_m8_fq2: ?mtl.Pipeline = null,
    moe_dn_sk4_m16_fq2: ?mtl.Pipeline = null,
    moe_dn_sk8_m8_fq2: ?mtl.Pipeline = null,
    moe_dn_sk4_m1_any: ?mtl.Pipeline = null,
    moe_dn_sk4_m8_any: ?mtl.Pipeline = null,
    moe_dn_sk4_m16_any: ?mtl.Pipeline = null,
    moe_gu_p64_fq2: ?mtl.Pipeline = null,
    moe_gu_p64_any: ?mtl.Pipeline = null,
    moe_dn_p64_fq2: ?mtl.Pipeline = null,
    moe_dn_p64_any: ?mtl.Pipeline = null,
    i8_rot_quant: ?mtl.Pipeline = null,
    i8_decode_w8: ?mtl.Pipeline = null,
    i8_mm64_4sg: ?mtl.Pipeline = null,
    i8_mm64_8sg: ?mtl.Pipeline = null,
    moe_swiglu_rot_i8: ?mtl.Pipeline = null,
    moe_gu_p64_i8_fq2: ?mtl.Pipeline = null,
    moe_dn_p64_i8_fq2: ?mtl.Pipeline = null,
    moe_gu_p128_i8_fq2: ?mtl.Pipeline = null,
    moe_dn_p128_i8_fq2: ?mtl.Pipeline = null,

    const req_table = .{
        .{ "repack", "gl_fq2_repack_n32_kcontig" },
        .{ "rot_in", "gl_fq2_rot_in_bf16" },
        .{ "rot_out_bf16", "gl_fq2_dense_rot_out_bf16" },
        .{ "rot_out_f32", "gl_fq2_dense_rot_out_f32" },
        .{ "qa_norm_rot", "gl_fq2_qa_rot_out_norm_rot_in" },
        .{ "o_add_rms", "gl_fq2_o_rot_out_add_rms" },
        .{ "dense_rot_out_ss", "gl_fq2_dense_rot_out_ss" },
        .{ "rms_rot_in_part", "gl_fq2_rms_rot_in_part" },
        .{ "gu_swiglu_rot", "gl_fq2_gu_swiglu_rot_in" },
        .{ "bucket_plan", "gl_fq2_nax_bucket_plan" },
        .{ "route_bucket", "gl_fq2_nax_route_bucket" },
        .{ "route_bucket_sk", "gl_fq2_nax_route_bucket_sk" },
        .{ "route_bucket_sk4", "gl_fq2_nax_route_bucket_sk4" },
        .{ "moe_swiglu_rot", "gl_fq2_nax_swiglu_rot" },
        .{ "moe_combine", "gl_fq2_nax_combine" },
        .{ "moe_combine_sh", "gl_fq2_nax_combine_sh" },
        .{ "moe_combine_sh_add_rms_rot", "gl_fq2_nax_combine_sh_add_rms_rot" },
        .{ "moe_combine_sh_add_ss", "gl_fq2_nax_combine_sh_add_ss" },
        .{ "m3_dense_sk", "gl_fq2_m3_dense_sk" },
    };

    const nax_table = .{
        .{ "dense_m8_fq2", "gl_fq2_nax_dense_sk8_m8_fq2" },
        .{ "dense_m8_fq3", "gl_fq2_nax_dense_sk8_m8_fq3" },
        .{ "dense_m8_fq4", "gl_fq2_nax_dense_sk8_m8_fq4" },
        .{ "dense_m8_fq6", "gl_fq2_nax_dense_sk8_m8_fq6" },
        .{ "dense_m8_any", "gl_fq2_nax_dense_sk8_m8_any" },
        .{ "dense_m8_sk4_fq2", "gl_fq2_nax_dense_sk4_m8_fq2" },
        .{ "dense_m8_sk4_fq3", "gl_fq2_nax_dense_sk4_m8_fq3" },
        .{ "dense_m8_sk4_fq4", "gl_fq2_nax_dense_sk4_m8_fq4" },
        .{ "dense_m8_sk4_fq6", "gl_fq2_nax_dense_sk4_m8_fq6" },
        .{ "dense_m8_sk2_fq3", "gl_fq2_nax_dense_sk2_m8_fq3" },
        .{ "dense_m16_fq2", "gl_fq2_nax_dense_sk8_m16_fq2" },
        .{ "dense_m16_fq3", "gl_fq2_nax_dense_sk8_m16_fq3" },
        .{ "dense_m16_fq4", "gl_fq2_nax_dense_sk8_m16_fq4" },
        .{ "dense_m16_fq6", "gl_fq2_nax_dense_sk8_m16_fq6" },
        .{ "dense_m16_any", "gl_fq2_nax_dense_sk8_m16_any" },
        .{ "dense_m16_sk4_fq3", "gl_fq2_nax_dense_sk4_m16_fq3" },
        .{ "dense_m16_sk4_fq6", "gl_fq2_nax_dense_sk4_m16_fq6" },
        .{ "dense_m16_sk2_fq3", "gl_fq2_nax_dense_sk2_m16_fq3" },
        .{ "dense_m64_fq2", "gl_fq2_nax_dense_m64_fq2" },
        .{ "dense_m64_fq3", "gl_fq2_nax_dense_m64_fq3" },
        .{ "dense_m64_fq4", "gl_fq2_nax_dense_m64_fq4" },
        .{ "dense_m64_fq6", "gl_fq2_nax_dense_m64_fq6" },
        .{ "dense_m64_any", "gl_fq2_nax_dense_m64_any" },
        .{ "moe_gu_sk8_m1_fq2", "gl_fq2_nax_moe_gu_sk8_m1_fq2" },
        .{ "moe_gu_sk8_m8_fq2", "gl_fq2_nax_moe_gu_sk8_m8_fq2" },
        .{ "moe_gu_sk8_m16_fq2", "gl_fq2_nax_moe_gu_sk8_m16_fq2" },
        .{ "moe_gu_sk4_m1_fq2", "gl_fq2_nax_moe_gu_sk4_m1_fq2" },
        .{ "moe_gu_sk4_m8_fq2", "gl_fq2_nax_moe_gu_sk4_m8_fq2" },
        .{ "moe_gu_sk4_m16_fq2", "gl_fq2_nax_moe_gu_sk4_m16_fq2" },
        .{ "moe_gu_sk8_m1_any", "gl_fq2_nax_moe_gu_sk8_m1_any" },
        .{ "moe_gu_sk8_m8_any", "gl_fq2_nax_moe_gu_sk8_m8_any" },
        .{ "moe_gu_sk8_m16_any", "gl_fq2_nax_moe_gu_sk8_m16_any" },
        .{ "moe_dn_sk2_m1_fq2", "gl_fq2_nax_moe_dn_sk2_m1_fq2" },
        .{ "moe_dn_sk2_m8_fq2", "gl_fq2_nax_moe_dn_sk2_m8_fq2" },
        .{ "moe_dn_sk2_m16_fq2", "gl_fq2_nax_moe_dn_sk2_m16_fq2" },
        .{ "moe_dn_sk4_m1_fq2", "gl_fq2_nax_moe_dn_sk4_m1_fq2" },
        .{ "moe_dn_sk4_m8_fq2", "gl_fq2_nax_moe_dn_sk4_m8_fq2" },
        .{ "moe_dn_sk4_m16_fq2", "gl_fq2_nax_moe_dn_sk4_m16_fq2" },
        .{ "moe_dn_sk8_m8_fq2", "gl_fq2_nax_moe_dn_sk8_m8_fq2" },
        .{ "moe_dn_sk4_m1_any", "gl_fq2_nax_moe_dn_sk4_m1_any" },
        .{ "moe_dn_sk4_m8_any", "gl_fq2_nax_moe_dn_sk4_m8_any" },
        .{ "moe_dn_sk4_m16_any", "gl_fq2_nax_moe_dn_sk4_m16_any" },
        .{ "moe_gu_p64_fq2", "gl_fq2_nax_moe_gu_p64_fq2" },
        .{ "moe_gu_p64_any", "gl_fq2_nax_moe_gu_p64_any" },
        .{ "moe_dn_p64_fq2", "gl_fq2_nax_moe_dn_p64_fq2" },
        .{ "moe_dn_p64_any", "gl_fq2_nax_moe_dn_p64_any" },
        .{ "i8_rot_quant", "gl_fq2_i8_rot_quant" },
        .{ "i8_decode_w8", "gl_fq2_i8_decode_w8" },
        .{ "i8_mm64_4sg", "gl_fq2_i8_mm64_4sg" },
        .{ "i8_mm64_8sg", "gl_fq2_i8_mm64_8sg" },
        .{ "moe_swiglu_rot_i8", "gl_fq2_nax_swiglu_rot_i8" },
        .{ "moe_gu_p64_i8_fq2", "gl_fq2_nax_moe_gu_p64_i8_fq2" },
        .{ "moe_dn_p64_i8_fq2", "gl_fq2_nax_moe_dn_p64_i8_fq2" },
        .{ "moe_gu_p128_i8_fq2", "gl_fq2_nax_moe_gu_p128_i8_fq2" },
        .{ "moe_dn_p128_i8_fq2", "gl_fq2_nax_moe_dn_p128_i8_fq2" },
    };

    pub fn load(device: mtl.Device, lib: mtl.Library) !Pipes {
        var p: Pipes = undefined;
        @setEvalBranchQuota(4000);
        var loaded: usize = 0;
        errdefer {
            inline for (req_table, 0..) |entry, i| {
                if (i < loaded) @field(p, entry[0]).deinit();
            }
            inline for (nax_table) |entry| {
                if (@field(p, entry[0])) |pl| pl.deinit();
            }
        }
        inline for (nax_table) |entry| @field(p, entry[0]) = null;
        inline for (req_table) |entry| {
            @field(p, entry[0]) = try mtl.Pipeline.init(device, lib, entry[1], false);
            loaded += 1;
        }
        if (device.tensorUnits()) {
            inline for (nax_table) |entry| {
                @field(p, entry[0]) = mtl.Pipeline.init(device, lib, entry[1], false) catch null;
            }
        }
        return p;
    }

    pub fn deinit(self: *Pipes) void {
        @setEvalBranchQuota(4000);
        inline for (nax_table) |entry| {
            if (@field(self, entry[0])) |pl| pl.deinit();
            @field(self, entry[0]) = null;
        }
        inline for (req_table) |entry| @field(self, entry[0]).deinit();
    }

    pub fn denseM8Pipe(self: *const Pipes, code: u8) ?mtl.Pipeline {
        return switch (code) {
            6 => self.dense_m8_fq2,
            8 => self.dense_m8_fq3,
            10 => self.dense_m8_fq4,
            14 => self.dense_m8_fq6,
            else => self.dense_m8_any,
        };
    }

    pub fn denseM16Pipe(self: *const Pipes, code: u8) ?mtl.Pipeline {
        return switch (code) {
            6 => self.dense_m16_fq2,
            8 => self.dense_m16_fq3,
            10 => self.dense_m16_fq4,
            14 => self.dense_m16_fq6,
            else => self.dense_m16_any,
        };
    }

    pub fn denseM64Pipe(self: *const Pipes, code: u8) ?mtl.Pipeline {
        return switch (code) {
            6 => self.dense_m64_fq2,
            8 => self.dense_m64_fq3,
            10 => self.dense_m64_fq4,
            14 => self.dense_m64_fq6,
            else => self.dense_m64_any,
        };
    }
};

pub fn encodeRepack(fp: *const Pipes, enc: mtl.ComputeEncoder, it: RepackItem) void {
    const n_tiles = it.n / 16;
    const k_tiles = it.k / 16;
    const args: RepackArgs = .{
        .n_tiles = n_tiles,
        .k_tiles = k_tiles,
        .words = codeWords(it.code),
        .is_plain8 = @intFromBool(it.code == 15),
    };
    enc.setPipeline(fp.repack);
    enc.setBuffer(it.src_buf, it.src_off, 0);
    enc.setBuffer(it.dst_buf, it.dst_off, 1);
    enc.setValue(args, 2);
    enc.dispatchGroups(.{ .width = n_tiles / 2, .height = k_tiles, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
}

pub fn makeExpertDesc(buf: mtl.Buffer, w_off: usize, s_off: usize, os_off: usize, k: u32, code: u8, rot_out: u16, unit: f32) Expert {
    const base = buf.gpuAddress();
    return .{
        .w_k = base + w_off,
        .s_row = base + s_off,
        .sign_out = base + os_off,
        .n32_stride = @as(u64, k / 16) * 2 * @as(u64, codeWords(code)),
        .unit = unit,
        .code = code,
        .rot_out = rot_out,
    };
}

/// Exact scratch buffer byte size for both decode/verify (rows<=16) and prefill (rows<=max_rows_arg).
pub fn scratchBytes(c: *const cfg.Config) usize {
    return scratchBytesFor(c, 2048);
}

pub fn scratchBytesFor(c: *const cfg.Config, max_rows_arg: u32) usize {
    const max_rows_pf: usize = @max(@as(usize, max_rows_arg), 2048);
    const max_rows_dec: usize = 16;
    const max_pairs_pf: usize = max_rows_pf * c.topk;
    const max_inter: usize = @max(c.dense_inter, c.moe_inter * @max(c.shared_experts, 1));
    const max_k_pf: usize = @max(@as(usize, c.heads) * c.v_dim, @max(c.hidden * 2, max_inter));
    const max_n_pf: usize = @max(@as(usize, c.heads) * (c.nope + c.rope), max_inter);
    const sh_inter: usize = c.moe_inter * @max(c.shared_experts, 1);
    // 1) Dense single linear (prefill up to 512 rows, or lm_head decode up to 16 rows)
    const dense_pf_b = align256(max_rows_pf * max_k_pf * 2) + align256(max_rows_pf * max_n_pf * 4);
    const lm_dec_b = align256(max_rows_dec * c.hidden * 2) + align256(max_rows_dec * c.vocab * 4);
    // 2) Dense MLP fused (x_rot*2 + sums_g + sums_u + act_rot + sums_d)
    const mlp_pf_b = 2 * align256(max_rows_pf * c.hidden * 2) +
        2 * align256(max_rows_pf * max_inter * 4) +
        align256(max_rows_pf * max_inter * 2) +
        align256(max_rows_pf * c.hidden * 4);
    // 3) MoE NAX scratch (plan + pairs + p2s + x_rot_moe + x_rot_sh*2 + sums_g + sums_u + act_rot + sums_d + sh)
    const plan_b = align256(@sizeOf(NaxPlan));
    const pair_b = align256(max_pairs_pf * 4);
    const xrot_b = align256(max_rows_pf * c.hidden * 2);
    const sums_gu_b = align256(max_pairs_pf * c.moe_inter * 4);
    const act_b = align256(max_pairs_pf * c.moe_inter * 2);
    const sums_dn_b = align256(max_pairs_pf * c.hidden * 4);
    const sh_b = 2 * align256(max_rows_pf * sh_inter * 4) + align256(max_rows_pf * sh_inter * 2) + align256(max_rows_pf * c.hidden * 4);
    const moe_b = plan_b + 2 * pair_b + 3 * xrot_b + 2 * sums_gu_b + act_b + sums_dn_b + sh_b;
    return @max(@max(dense_pf_b, lm_dec_b), @max(mlp_pf_b, moe_b));
}

pub fn readPlanBuckets(scratch: mtl.Buffer) u32 {
    const p: *const NaxPlan = @ptrCast(@alignCast(scratch.contents()));
    return p.total_buckets;
}

pub fn headScratchBytes(k: u32, n: u32, rows: u32) usize {
    return align256(@as(usize, rows) * k * 2) + align256(@as(usize, rows) * n * 4);
}

pub fn encodeRotIn(fp: *const Pipes, enc: mtl.ComputeEncoder, x_bf16: mtl.Buffer, x_off: usize, sign_in: Ref, y_fp16: mtl.Buffer, y_off: usize, rows: u32, k: u32, rot_in: u16) void {
    const args: DenseArgs = .{
        .rows = rows,
        .k = k,
        .n = 0,
        .code = 0,
        .rot_in = rot_in,
        .rot_out = 1,
        .k_splits = 1,
        .unit = 1.0,
    };
    enc.setPipeline(fp.rot_in);
    enc.setBuffer(x_bf16, x_off, 0);
    enc.setBuffer(sign_in.buf, sign_in.off, 1);
    enc.setBuffer(y_fp16, y_off, 2);
    enc.setValue(args, 3);
    enc.dispatchGroups(.{ .width = (k + 127) / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
}

pub fn denseKSplits(lin: Linear, rows: u32, allow_nax: bool) u32 {
    if (!allow_nax and rows <= 16 and lin.n <= 2048 and lin.k >= 6144) return 5;
    if (!allow_nax and rows <= 16 and lin.n <= 6144 and lin.k >= 16384 and lin.code == 8) return 5;
    if (!allow_nax and rows <= 16 and lin.code == 8 and lin.n >= 16384 and lin.n <= 32768 and lin.k >= 2048) return 2;
    if (!allow_nax and rows <= 16 and lin.n <= 6144 and lin.k >= 2048) return 2;
    return 1;
}

pub fn encodeDenseMatmul(fp: *const Pipes, enc: mtl.ComputeEncoder, lin: Linear, x_rot: mtl.Buffer, x_rot_off: usize, partials: mtl.Buffer, part_off: usize, rows: u32, ks: u32, allow_nax: bool) void {
    const args: DenseArgs = .{
        .rows = rows,
        .k = lin.k,
        .n = lin.n,
        .code = lin.code,
        .rot_in = lin.rot_in,
        .rot_out = lin.rot_out,
        .k_splits = ks,
        .unit = lin.unit,
    };
    if (allow_nax and rows >= 16 and ks == 1 and (lin.n % 64) == 0 and (lin.k % 32) == 0) {
        if (fp.denseM64Pipe(lin.code)) |pl| {
            enc.setPipeline(pl);
            enc.setBuffer(x_rot, x_rot_off, 0);
            enc.setBuffer(lin.w_k.buf, lin.w_k.off, 1);
            enc.setBuffer(partials, part_off, 2);
            enc.setValue(args, 3);
            enc.dispatchGroups(.{ .width = lin.n / 64, .height = (rows + 63) / 64, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            return;
        }
    }
    const use_m16 = rows > 8;
    const z_tiles: u32 = if (use_m16) (rows + 15) / 16 else (rows + 7) / 8;
    if (!allow_nax and rows <= 16 and lin.code == 8 and
        ((lin.n <= 6144 and lin.k >= 16384) or (lin.n >= 16384 and lin.n <= 32768 and ks == 2)))
    {
        if (if (use_m16) fp.dense_m16_sk2_fq3 else fp.dense_m8_sk2_fq3) |pl| {
            enc.setPipeline(pl);
            enc.setBuffer(x_rot, x_rot_off, 0);
            enc.setBuffer(lin.w_k.buf, lin.w_k.off, 1);
            enc.setBuffer(partials, part_off, 2);
            enc.setValue(args, 3);
            enc.dispatchGroups(.{ .width = lin.n / 32, .height = ks, .depth = z_tiles }, .{ .width = 64, .height = 1, .depth = 1 });
            return;
        }
    }
    if (!allow_nax and rows <= 16 and ((lin.code == 8 and lin.n > 2048) or lin.code == 14)) {
        const sk4_pl = if (lin.code == 8)
            (if (use_m16) fp.dense_m16_sk4_fq3 else fp.dense_m8_sk4_fq3)
        else
            (if (use_m16) fp.dense_m16_sk4_fq6 else fp.dense_m8_sk4_fq6);
        if (sk4_pl) |pl| {
            enc.setPipeline(pl);
            enc.setBuffer(x_rot, x_rot_off, 0);
            enc.setBuffer(lin.w_k.buf, lin.w_k.off, 1);
            enc.setBuffer(partials, part_off, 2);
            enc.setValue(args, 3);
            enc.dispatchGroups(.{ .width = lin.n / 32, .height = ks, .depth = z_tiles }, .{ .width = 128, .height = 1, .depth = 1 });
            return;
        }
    }
    if (if (use_m16) fp.denseM16Pipe(lin.code) else fp.denseM8Pipe(lin.code)) |pl| {
        enc.setPipeline(pl);
        enc.setBuffer(x_rot, x_rot_off, 0);
        enc.setBuffer(lin.w_k.buf, lin.w_k.off, 1);
        enc.setBuffer(partials, part_off, 2);
        enc.setValue(args, 3);
        enc.dispatchGroups(.{ .width = lin.n / 32, .height = ks, .depth = z_tiles }, .{ .width = 256, .height = 1, .depth = 1 });
        return;
    }
    enc.setPipeline(fp.m3_dense_sk);
    enc.setBuffer(x_rot, x_rot_off, 0);
    enc.setBuffer(lin.w_k.buf, lin.w_k.off, 1);
    enc.setBuffer(partials, part_off, 2);
    enc.setValue(args, 3);
    enc.dispatchGroups(.{ .width = lin.n / 32, .height = ks, .depth = rows }, .{ .width = 256, .height = 1, .depth = 1 });
}

pub fn encodeDenseRotOut(fp: *const Pipes, enc: mtl.ComputeEncoder, lin: Linear, partials: mtl.Buffer, part_off: usize, y_out: mtl.Buffer, y_off: usize, rows: u32, ks: u32, out_f32: bool) void {
    const args: DenseArgs = .{
        .rows = rows,
        .k = lin.k,
        .n = lin.n,
        .code = lin.code,
        .rot_in = lin.rot_in,
        .rot_out = lin.rot_out,
        .k_splits = ks,
        .unit = lin.unit,
    };
    enc.setPipeline(if (out_f32) fp.rot_out_f32 else fp.rot_out_bf16);
    enc.setBuffer(partials, part_off, 0);
    enc.setBuffer(lin.s_row.buf, lin.s_row.off, 1);
    enc.setBuffer(lin.sign_out.buf, lin.sign_out.off, 2);
    enc.setBuffer(y_out, y_off, 3);
    enc.setValue(args, 4);
    enc.dispatchGroups(.{ .width = (lin.n + 127) / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
}

pub fn i8WeightScale(code: u8, unit: f32) ?f32 {
    return switch (code) {
        6 => 0.5 * unit,
        8 => unit,
        10 => 0.5 * unit,
        14 => unit,
        15 => 1.0,
        else => null,
    };
}

pub const slc_w8_target_bytes: usize = 32 << 20;

pub fn encodeLinearI8(fp: *const Pipes, enc: mtl.ComputeEncoder, lin: Linear, x_bf16: mtl.Buffer, x_off: usize, y_out: mtl.Buffer, scratch: mtl.Buffer, rows: u32, out_f32: bool) !bool {
    const p_rq = fp.i8_rot_quant orelse return false;
    const p_dec = fp.i8_decode_w8 orelse return false;
    const p_mm4 = fp.i8_mm64_4sg orelse return false;
    const p_mm8 = fp.i8_mm64_8sg orelse return false;
    const w_scale = i8WeightScale(lin.code, lin.unit) orelse return false;
    if (rows < 512 or lin.k == 0 or lin.n == 0 or (lin.k % 128) != 0 or (lin.n % 128) != 0 or lin.k > 131_072) return false;
    const xq_b = align256(@as(usize, rows) * lin.k);
    const xs_b = align256(@as(usize, rows) * 4);
    const q_total = xq_b + xs_b;
    const min_w8 = @as(usize, 128) * lin.k;
    if (q_total + min_w8 > scratch.length()) return false;
    const avail_w8 = scratch.length() - q_total;
    const budget = @min(avail_w8, @max(slc_w8_target_bytes, min_w8));
    const cols_raw = (budget / lin.k) & ~@as(usize, 127);
    const cols_per_chunk: u32 = @intCast(@min(@as(usize, lin.n), @max(@as(usize, 128), cols_raw)));

    enc.setPipeline(p_rq);
    enc.setBuffer(x_bf16, x_off, 0);
    enc.setBuffer(lin.sign_in.buf, lin.sign_in.off, 1);
    enc.setBuffer(scratch, 0, 2);
    enc.setBuffer(scratch, xq_b, 3);
    enc.setValue(I8QuantArgs{ .rows = rows, .k = lin.k, .rot_in = lin.rot_in }, 4);
    enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    var n0: u32 = 0;
    while (n0 < lin.n) : (n0 += cols_per_chunk) {
        const nc = @min(cols_per_chunk, lin.n - n0);
        if (n0 > 0) enc.barrier();
        enc.setPipeline(p_dec);
        enc.setBuffer(lin.w_k.buf, lin.w_k.off, 0);
        enc.setBuffer(scratch, q_total, 1);
        enc.setValue(I8DecodeArgs{ .k = lin.k, .n_start = n0, .n_count = nc, .code = lin.code }, 2);
        enc.dispatchGroups(.{ .width = nc / 32, .height = lin.k / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        const tiles: usize = @as(usize, (rows + 63) / 64) * @as(usize, nc / 128);
        const use_8sg = tiles <= 128;
        enc.setPipeline(if (use_8sg) p_mm8 else p_mm4);
        enc.setBuffer(scratch, 0, 0);
        enc.setBuffer(scratch, xq_b, 1);
        enc.setBuffer(scratch, q_total, 2);
        enc.setBuffer(lin.s_row.buf, lin.s_row.off, 3);
        enc.setBuffer(lin.sign_out.buf, lin.sign_out.off, 4);
        enc.setBuffer(y_out, 0, 5);
        enc.setValue(I8MatmulArgs{
            .rows = rows,
            .k = lin.k,
            .n_start = n0,
            .n_count = nc,
            .n_total = lin.n,
            .rot_out = lin.rot_out,
            .out_f32 = @intFromBool(out_f32),
            .w_scale = w_scale,
        }, 6);
        enc.dispatchGroups(.{ .width = tiles, .height = 1, .depth = 1 }, .{ .width = if (use_8sg) 256 else 128, .height = 1, .depth = 1 });
    }
    return true;
}

pub fn encodeLinear(fp: *const Pipes, enc: mtl.ComputeEncoder, lin: Linear, x_bf16: mtl.Buffer, x_off: usize, y_out: mtl.Buffer, scratch: mtl.Buffer, rows: u32, out_f32: bool, allow_nax: bool) !void {
    if (allow_nax and rows >= 512) {
        if (try encodeLinearI8(fp, enc, lin, x_bf16, x_off, y_out, scratch, rows, out_f32)) return;
    }
    const ks = denseKSplits(lin, rows, allow_nax);
    const xrot_b = align256(@as(usize, rows) * lin.k * 2);
    const part_b = align256(@as(usize, ks) * rows * lin.n * 4);
    if (xrot_b + part_b > scratch.length()) return error.InsufficientFitq2Scratch;
    encodeRotIn(fp, enc, x_bf16, x_off, lin.sign_in, scratch, 0, rows, lin.k, lin.rot_in);
    enc.barrier();
    encodeDenseMatmul(fp, enc, lin, scratch, 0, scratch, xrot_b, rows, ks, allow_nax);
    enc.barrier();
    encodeDenseRotOut(fp, enc, lin, scratch, xrot_b, y_out, 0, rows, ks, out_f32);
}

pub fn encodeQaNormRot(
    fp: *const Pipes,
    enc: mtl.ComputeEncoder,
    qa: Linear,
    qb: Linear,
    qa_sums: mtl.Buffer,
    qa_sums_off: usize,
    qa_norm_w: Ref,
    qa_norm_out: mtl.Buffer,
    qb_rot_out: mtl.Buffer,
    qb_rot_off: usize,
    rows: u32,
    ks: u32,
    eps: f32,
    write_norm: bool,
) void {
    const args: FuseArgs = .{
        .rows = rows,
        .dim = qa.n,
        .code = qa.code,
        .rot_out = qa.rot_out,
        .k_splits = ks,
        .write_norm = @intFromBool(write_norm),
        .unit = qa.unit,
        .eps = eps,
    };
    enc.setPipeline(fp.qa_norm_rot);
    enc.setBuffer(qa_sums, qa_sums_off, 0);
    enc.setBuffer(qa.s_row.buf, qa.s_row.off, 1);
    enc.setBuffer(qa.sign_out.buf, qa.sign_out.off, 2);
    enc.setBuffer(qa_norm_w.buf, qa_norm_w.off, 3);
    enc.setBuffer(qb.sign_in.buf, qb.sign_in.off, 4);
    enc.setBuffer(qa_norm_out, 0, 5);
    enc.setBuffer(qb_rot_out, qb_rot_off, 6);
    enc.setValue(args, 7);
    enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
}

pub fn encodeOAddRms(
    fp: *const Pipes,
    enc: mtl.ComputeEncoder,
    op: Linear,
    o_sums: mtl.Buffer,
    o_sums_off: usize,
    residual: mtl.Buffer,
    post_norm_w: Ref,
    x_norm: mtl.Buffer,
    rows: u32,
    ks: u32,
    eps: f32,
) void {
    const args: FuseArgs = .{
        .rows = rows,
        .dim = op.n,
        .code = op.code,
        .rot_out = op.rot_out,
        .k_splits = ks,
        .write_norm = 0,
        .unit = op.unit,
        .eps = eps,
    };
    enc.setPipeline(fp.o_add_rms);
    enc.setBuffer(o_sums, o_sums_off, 0);
    enc.setBuffer(op.s_row.buf, op.s_row.off, 1);
    enc.setBuffer(op.sign_out.buf, op.sign_out.off, 2);
    enc.setBuffer(residual, 0, 3);
    enc.setBuffer(post_norm_w.buf, post_norm_w.off, 4);
    enc.setBuffer(x_norm, 0, 5);
    enc.setValue(args, 6);
    enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
}

pub fn encodeOAddRms2Pass(
    fp: *const Pipes,
    enc: mtl.ComputeEncoder,
    op: Linear,
    o_sums: mtl.Buffer,
    o_sums_off: usize,
    residual: mtl.Buffer,
    post_norm_w: Ref,
    x_norm: mtl.Buffer,
    part_ss: mtl.Buffer,
    part_ss_off: usize,
    rows: u32,
    ks: u32,
    eps: f32,
) void {
    const a1: FuseArgs = .{
        .rows = rows,
        .dim = op.n,
        .code = op.code,
        .rot_out = op.rot_out,
        .k_splits = ks,
        .write_norm = 1,
        .unit = op.unit,
        .eps = eps,
    };
    const a2: FuseArgs = .{
        .rows = rows,
        .dim = op.n,
        .code = 0,
        .rot_out = 0,
        .k_splits = 1,
        .write_norm = 1,
        .unit = 0.0,
        .eps = eps,
    };
    enc.setPipeline(fp.dense_rot_out_ss);
    enc.setBuffer(o_sums, o_sums_off, 0);
    enc.setBuffer(op.s_row.buf, op.s_row.off, 1);
    enc.setBuffer(op.sign_out.buf, op.sign_out.off, 2);
    enc.setBuffer(residual, 0, 3);
    enc.setBuffer(part_ss, part_ss_off, 4);
    enc.setValue(a1, 5);
    enc.dispatchGroups(.{ .width = op.n / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    enc.barrier();
    enc.setPipeline(fp.rms_rot_in_part);
    enc.setBuffer(residual, 0, 0);
    enc.setBuffer(part_ss, part_ss_off, 1);
    enc.setBuffer(post_norm_w.buf, post_norm_w.off, 2);
    enc.setBuffer(op.sign_out.buf, op.sign_out.off, 3);
    enc.setBuffer(x_norm, 0, 4);
    enc.setBuffer(x_norm, 0, 5);
    enc.setValue(a2, 6);
    enc.dispatchGroups(.{ .width = op.n / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
}

pub fn encodeGuSwigluRot(
    fp: *const Pipes,
    enc: mtl.ComputeEncoder,
    g: Linear,
    u: Linear,
    d: Linear,
    sums_g: mtl.Buffer,
    sums_g_off: usize,
    sums_u: mtl.Buffer,
    sums_u_off: usize,
    act_rot: mtl.Buffer,
    act_rot_off: usize,
    rows: u32,
    ks: u32,
) void {
    const args: FuseArgs = .{
        .rows = rows,
        .dim = g.n,
        .code = g.code,
        .rot_out = g.rot_out,
        .k_splits = ks,
        .write_norm = @intFromBool(d.rot_in == 128),
        .code_u = u.code,
        .rot_out_u = u.rot_out,
        .unit = g.unit,
        .unit_u = u.unit,
    };
    enc.setPipeline(fp.gu_swiglu_rot);
    enc.setBuffer(sums_g, sums_g_off, 0);
    enc.setBuffer(sums_u, sums_u_off, 1);
    enc.setBuffer(g.s_row.buf, g.s_row.off, 2);
    enc.setBuffer(g.sign_out.buf, g.sign_out.off, 3);
    enc.setBuffer(u.s_row.buf, u.s_row.off, 4);
    enc.setBuffer(u.sign_out.buf, u.sign_out.off, 5);
    enc.setBuffer(d.sign_in.buf, d.sign_in.off, 6);
    enc.setBuffer(act_rot, act_rot_off, 7);
    enc.setValue(args, 8);
    enc.dispatchGroups(.{ .width = (g.n + 127) / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
}

pub fn encodeDenseMlp(
    fp: *const Pipes,
    enc: mtl.ComputeEncoder,
    g: Linear,
    u: Linear,
    d: Linear,
    x_norm: mtl.Buffer,
    out_buf: mtl.Buffer,
    scratch: mtl.Buffer,
    rows: u32,
    allow_nax: bool,
) !void {
    const share_in = (g.rot_in == u.rot_in and g.sign_in.buf.id == u.sign_in.buf.id and g.sign_in.off == u.sign_in.off);
    const ks_gu = denseKSplits(g, rows, allow_nax);
    const ks_dn = denseKSplits(d, rows, allow_nax);
    const xrot_b = align256(@as(usize, rows) * g.k * 2);
    const xrot_u_off = if (share_in) 0 else xrot_b;
    const sums_g_off = if (share_in) xrot_b else 2 * xrot_b;
    const sums_gu_b = align256(@as(usize, ks_gu) * rows * g.n * 4);
    const sums_u_off = sums_g_off + sums_gu_b;
    const act_off = sums_u_off + sums_gu_b;
    const act_b = align256(@as(usize, rows) * d.k * 2);
    const sums_d_off = act_off + act_b;
    const sums_d_b = align256(@as(usize, ks_dn) * rows * d.n * 4);
    if (sums_d_off + sums_d_b > scratch.length()) return error.InsufficientFitq2Scratch;

    encodeRotIn(fp, enc, x_norm, 0, g.sign_in, scratch, 0, rows, g.k, g.rot_in);
    if (!share_in) encodeRotIn(fp, enc, x_norm, 0, u.sign_in, scratch, xrot_u_off, rows, u.k, u.rot_in);
    enc.barrier();

    encodeDenseMatmul(fp, enc, g, scratch, 0, scratch, sums_g_off, rows, ks_gu, allow_nax);
    encodeDenseMatmul(fp, enc, u, scratch, xrot_u_off, scratch, sums_u_off, rows, ks_gu, allow_nax);
    enc.barrier();

    encodeGuSwigluRot(fp, enc, g, u, d, scratch, sums_g_off, scratch, sums_u_off, scratch, act_off, rows, ks_gu);
    enc.barrier();

    encodeDenseMatmul(fp, enc, d, scratch, act_off, scratch, sums_d_off, rows, ks_dn, allow_nax);
    enc.barrier();
    encodeDenseRotOut(fp, enc, d, scratch, sums_d_off, out_buf, 0, rows, ks_dn, false);
}

pub const CombShArgs = extern struct {
    sh_code: u32,
    sh_rot_out: u32,
    sh_ks: u32,
    qa_rot_in: u32,
    sh_unit: f32,
    eps: f32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

pub const NextLayerFuse = struct {
    residual: mtl.Buffer,
    norm_w: Ref,
    x_norm: mtl.Buffer,
    qa: Linear,
    qa_rot: mtl.Buffer,
    eps: f32,
};

/// Fully overlapped Metal 4 NAX FITQ 2.0 MoE (single CB, zero host sync, 0-ULP row-invariant across rows=1..16).
pub fn encodeMoe(
    fp: *const Pipes,
    enc: mtl.ComputeEncoder,
    k: anytype,
    fe: *const Experts,
    phys: u32,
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
    allow_nax: bool,
) !void {
    _ = try encodeMoeFused(fp, enc, k, fe, phys, router_w, router_bias, shared_opt, x_norm, moe_logits, moe_pick, moe_wts, mlp_shared, out_h, scratch, rows, c, allow_nax, null);
}

/// Fully overlapped Metal 4 NAX FITQ 2.0 MoE with optional fused combine_sh+in_norm+next_qa_rot.
pub fn encodeMoeFused(
    fp: *const Pipes,
    enc: mtl.ComputeEncoder,
    k: anytype,
    fe: *const Experts,
    phys: u32,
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
    allow_nax: bool,
    next_fuse: ?NextLayerFuse,
) !bool {
    const ml = fe.layers[phys];
    const table = ml.table orelse return error.MissingFitq2MoeLayer;
    const gu_si = ml.gu_sign_in orelse return error.MissingFitq2MoeLayer;
    const dn_si = ml.down_sign_in orelse return error.MissingFitq2MoeLayer;
    if (ml.nax_buf) |nb| enc.useResource(nb, mtl.ResourceUsage.read);
    const pairs: u32 = rows * c.topk;
    const use_p128_i8 = allow_nax and rows > 2048 and (c.moe_inter % 128) == 0 and (c.hidden % 128) == 0 and
        ((ml.gate_cls_mask | ml.up_cls_mask | ml.down_cls_mask) == 1) and
        fp.i8_rot_quant != null and fp.moe_swiglu_rot_i8 != null and
        fp.moe_gu_p128_i8_fq2 != null and fp.moe_dn_p128_i8_fq2 != null;
    const use_p64_i8 = use_p128_i8 or (allow_nax and rows >= 512 and (c.moe_inter % 128) == 0 and (c.hidden % 128) == 0 and
        ((ml.gate_cls_mask | ml.up_cls_mask | ml.down_cls_mask) == 1) and
        fp.i8_rot_quant != null and fp.moe_swiglu_rot_i8 != null and
        fp.moe_gu_p64_i8_fq2 != null and fp.moe_dn_p64_i8_fq2 != null);
    const use_p64 = use_p64_i8 or (allow_nax and rows >= 512 and (c.moe_inter % 64) == 0 and (c.hidden % 64) == 0 and
        fp.moe_gu_p64_fq2 != null and fp.moe_gu_p64_any != null and
        fp.moe_dn_p64_fq2 != null and fp.moe_dn_p64_any != null);
    const bmax: u32 = if (!allow_nax and rows == 1) 1 else if (!allow_nax and rows <= 16) 8 else if (use_p128_i8) 128 else if (use_p64) 64 else 16;

    const has_sh = shared_opt != null;
    const sh_fq2 = if (shared_opt) |sw|
        (sw.gate.fitq2 != null and sw.up.fitq2 != null and sw.down.fitq2 != null)
    else
        false;
    const sh_share_in = if (sh_fq2) blk: {
        const sg = shared_opt.?.gate.fitq2.?;
        const su = shared_opt.?.up.fitq2.?;
        break :blk (sg.rot_in == su.rot_in and sg.sign_in.buf.id == su.sign_in.buf.id and sg.sign_in.off == su.sign_in.off);
    } else true;

    // Scratch layout (non-overlapping across concurrent waves)
    const plan_off: usize = 0;
    const plan_b = align256(@sizeOf(NaxPlan));
    const bp_off = plan_off + plan_b;
    const bp_b = align256(@as(usize, pairs) * 4);
    const p2s_off = bp_off + bp_b;
    const xrot_moe_off = p2s_off + bp_b;
    const xrot_b = align256(@as(usize, rows) * c.hidden * 2);
    const xrot_sh_g_off = xrot_moe_off + xrot_b;
    const xrot_sh_u_off = if (sh_share_in) xrot_sh_g_off else xrot_sh_g_off + xrot_b;
    const sums_g_off = (if (sh_share_in) xrot_sh_g_off else xrot_sh_u_off) + xrot_b;
    const sums_gu_b = align256(@as(usize, pairs) * c.moe_inter * 4);
    const sums_u_off = sums_g_off + sums_gu_b;
    const act_off = sums_u_off + sums_gu_b;
    const act_b = align256(@as(usize, pairs) * c.moe_inter * 2);
    const sums_d_off = act_off + act_b;
    const sums_d_b = align256(@as(usize, pairs) * c.hidden * 4);
    // Shared scratch sits right after sums_d_off + sums_d_b
    const sh_ks_gu: u32 = if (sh_fq2) denseKSplits(shared_opt.?.gate.fitq2.?, rows, allow_nax) else 1;
    const sh_ks_dn: u32 = if (sh_fq2) denseKSplits(shared_opt.?.down.fitq2.?, rows, allow_nax) else 1;
    const sh_sg_off = sums_d_off + sums_d_b;
    const sh_sg_b = if (sh_fq2) align256(@as(usize, sh_ks_gu) * rows * shared_opt.?.gate.fitq2.?.n * 4) else 0;
    const sh_su_off = sh_sg_off + sh_sg_b;
    const sh_act_off = sh_su_off + sh_sg_b;
    const sh_act_b = if (sh_fq2) align256(@as(usize, rows) * shared_opt.?.down.fitq2.?.k * 2) else 0;
    const sh_sd_off = sh_act_off + sh_act_b;
    const sh_sd_b = if (sh_fq2) align256(@as(usize, sh_ks_dn) * rows * shared_opt.?.down.fitq2.?.n * 4) else 0;
    if (sh_sd_off + sh_sd_b > scratch.length()) return error.InsufficientFitq2Scratch;

    const moe_args: NaxMoeArgs = .{
        .rows = rows,
        .hidden = c.hidden,
        .moe_inter = c.moe_inter,
        .num_experts = ml.count,
        .top_k = c.topk,
        .bmax = bmax,
        .has_shared = @intFromBool(has_sh),
        .routed_scale = c.routed_scale,
    };

    const can_fused_route = (!allow_nax and rows <= 16 and pairs <= 128 and ml.count <= 512 and c.topk <= 16);
    const use_router_sk4 = can_fused_route and
        ((@as(usize, 4) * rows * c.experts * 4) <= sums_gu_b) and
        try k.encodeLinearBf16Sk4M8(enc, x_norm, router_w, c.hidden, c.experts, scratch, sums_g_off, rows, 4);
    const rk_splits = if (!use_router_sk4) @TypeOf(k.*).pickBf16SkSplits(c.hidden, c.experts) else 0;
    const use_router_sk = !use_router_sk4 and can_fused_route and (rk_splits > 1) and
        ((@as(usize, rk_splits) * rows * c.experts * 4) <= sums_gu_b) and
        try k.encodeLinearBf16SkM8(enc, x_norm, router_w, c.hidden, c.experts, scratch, sums_g_off, rows, rk_splits);

    // Wave 1 (parallel): router + single routed x_rot (or INT8 XQ+XS) + shared x_rot
    const xq_moe_xs_off = xrot_moe_off + align256(@as(usize, rows) * c.hidden);
    const act_s_off = act_off + align256(@as(usize, pairs) * c.moe_inter);
    if (!use_router_sk4 and !use_router_sk) {
        try k.encodeLinearBf16F32(enc, x_norm, 0, router_w, moe_logits, rows, c.hidden, c.experts, allow_nax);
    }
    if (use_p64_i8) {
        enc.setPipeline(fp.i8_rot_quant.?);
        enc.setBuffer(x_norm, 0, 0);
        enc.setBuffer(gu_si.buf, gu_si.off, 1);
        enc.setBuffer(scratch, xrot_moe_off, 2);
        enc.setBuffer(scratch, xq_moe_xs_off, 3);
        enc.setValue(I8QuantArgs{ .rows = rows, .k = c.hidden, .rot_in = 128 }, 4);
        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    } else {
        encodeRotIn(fp, enc, x_norm, 0, gu_si, scratch, xrot_moe_off, rows, c.hidden, 128);
    }
    if (sh_fq2) {
        const sg = shared_opt.?.gate.fitq2.?;
        encodeRotIn(fp, enc, x_norm, 0, sg.sign_in, scratch, xrot_sh_g_off, rows, sg.k, sg.rot_in);
        if (!sh_share_in) {
            const su = shared_opt.?.up.fitq2.?;
            encodeRotIn(fp, enc, x_norm, 0, su.sign_in, scratch, xrot_sh_u_off, rows, su.k, su.rot_in);
        }
    }
    enc.barrier();

    // Wave 2 (parallel): route + bucket plan + shared gate+up NAX (hides 1.24ms route_bucket_sk4!)
    if (use_router_sk4) {
        enc.setPipeline(fp.route_bucket_sk4);
        enc.setBuffer(scratch, sums_g_off, 0);
        enc.setBuffer(router_bias.buf, router_bias.off, 1);
        enc.setBuffer(moe_pick, 0, 2);
        enc.setBuffer(moe_wts, 0, 3);
        enc.setBuffer(table, ml.gateOff(), 4);
        enc.setBuffer(table, ml.upOff(), 5);
        enc.setBuffer(table, ml.downOff(), 6);
        enc.setBuffer(scratch, plan_off, 7);
        enc.setBuffer(scratch, bp_off, 8);
        enc.setBuffer(scratch, p2s_off, 9);
        enc.setValue(moe_args, 10);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    } else if (use_router_sk) {
        enc.setPipeline(fp.route_bucket_sk);
        enc.setBuffer(scratch, sums_g_off, 0);
        enc.setBuffer(router_bias.buf, router_bias.off, 1);
        enc.setBuffer(moe_pick, 0, 2);
        enc.setBuffer(moe_wts, 0, 3);
        enc.setBuffer(table, ml.gateOff(), 4);
        enc.setBuffer(table, ml.upOff(), 5);
        enc.setBuffer(table, ml.downOff(), 6);
        enc.setBuffer(scratch, plan_off, 7);
        enc.setBuffer(scratch, bp_off, 8);
        enc.setBuffer(scratch, p2s_off, 9);
        enc.setValue(moe_args, 10);
        enc.setValue(rk_splits, 11);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    } else if (can_fused_route) {
        enc.setPipeline(fp.route_bucket);
        enc.setBuffer(moe_logits, 0, 0);
        enc.setBuffer(router_bias.buf, router_bias.off, 1);
        enc.setBuffer(moe_pick, 0, 2);
        enc.setBuffer(moe_wts, 0, 3);
        enc.setBuffer(table, ml.gateOff(), 4);
        enc.setBuffer(table, ml.upOff(), 5);
        enc.setBuffer(table, ml.downOff(), 6);
        enc.setBuffer(scratch, plan_off, 7);
        enc.setBuffer(scratch, bp_off, 8);
        enc.setBuffer(scratch, p2s_off, 9);
        enc.setValue(moe_args, 10);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    } else {
        try k.encodeMoeRoute(enc, moe_logits, router_bias, moe_pick, moe_wts, rows, c.experts, c.topk, c.routed_scale);
        enc.barrier();
        enc.setPipeline(fp.bucket_plan);
        enc.setBuffer(moe_pick, 0, 0);
        enc.setBuffer(table, ml.gateOff(), 1);
        enc.setBuffer(table, ml.upOff(), 2);
        enc.setBuffer(table, ml.downOff(), 3);
        enc.setBuffer(scratch, plan_off, 4);
        enc.setBuffer(scratch, bp_off, 5);
        enc.setBuffer(scratch, p2s_off, 6);
        enc.setValue(moe_args, 7);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }
    if (sh_fq2) {
        const sg = shared_opt.?.gate.fitq2.?;
        const su = shared_opt.?.up.fitq2.?;
        encodeDenseMatmul(fp, enc, sg, scratch, xrot_sh_g_off, scratch, sh_sg_off, rows, sh_ks_gu, allow_nax);
        encodeDenseMatmul(fp, enc, su, scratch, xrot_sh_u_off, scratch, sh_su_off, rows, sh_ks_gu, allow_nax);
    }
    enc.barrier();

    // Wave 3 (parallel): routed gate + up indirect NAX + shared SwiGLU + down rot_in (100% hidden!)
    const kn_gu = [4]u32{ c.hidden, c.moe_inter, c.topk, 0 };
    const gu_fq2_pipe = if (use_p64) fp.moe_gu_p64_fq2 else if (bmax == 1) fp.moe_gu_sk4_m1_fq2 else if (bmax == 8) fp.moe_gu_sk4_m8_fq2 else fp.moe_gu_sk4_m16_fq2;
    const gu_any_pipe = if (use_p64) fp.moe_gu_p64_any else if (bmax == 1) fp.moe_gu_sk8_m1_any else if (bmax == 8) fp.moe_gu_sk8_m8_any else fp.moe_gu_sk8_m16_any;
    const dn_fq2_sk2 = if (use_p64) null else if (bmax == 1) fp.moe_dn_sk2_m1_fq2 else if (bmax == 8) fp.moe_dn_sk2_m8_fq2 else fp.moe_dn_sk2_m16_fq2;
    const dn_fq2_pipe = if (use_p64) fp.moe_dn_p64_fq2 else dn_fq2_sk2 orelse (if (bmax == 1) fp.moe_dn_sk4_m1_fq2 else if (bmax == 8) fp.moe_dn_sk4_m8_fq2 else fp.moe_dn_sk4_m16_fq2);
    const dn_fq2_thr: usize = if (use_p64 or dn_fq2_sk2 != null) 64 else 128;
    const dn_any_pipe = if (use_p64) fp.moe_dn_p64_any else if (bmax == 1) fp.moe_dn_sk4_m1_any else if (bmax == 8) fp.moe_dn_sk4_m8_any else fp.moe_dn_sk4_m16_any;
    const gu_fq2_thr: usize = if (use_p64) 64 else 128;
    const gu_any_thr: usize = if (use_p64) 64 else 256;
    const dn_any_thr: usize = if (use_p64) 64 else 128;
    if (gu_fq2_pipe == null or gu_any_pipe == null or dn_fq2_pipe == null or dn_any_pipe == null) return error.MissingFitq2NaxPipelines;

    const dispatchIndirect = struct {
        fn f(
            e: mtl.ComputeEncoder,
            pl: mtl.Pipeline,
            x_buf: mtl.Buffer,
            x_off: usize,
            tbl: mtl.Buffer,
            tbl_off: usize,
            sb: mtl.Buffer,
            p_off: usize,
            bidx_off: usize,
            bp_o: usize,
            out_off: usize,
            kn: [4]u32,
            ind_off: usize,
            thr: usize,
        ) void {
            e.setPipeline(pl);
            e.setBuffer(x_buf, x_off, 0);
            e.setBuffer(tbl, tbl_off, 1);
            e.setBuffer(sb, p_off, 2);
            e.setBuffer(sb, p_off + bidx_off, 3);
            e.setBuffer(sb, bp_o, 4);
            e.setBuffer(sb, out_off, 5);
            e.setValue(kn, 6);
            e.dispatchIndirect(sb, p_off + ind_off, .{ .width = thr, .height = 1, .depth = 1 });
        }
    }.f;

    if (use_p64_i8) {
        // Wave 3 (parallel): routed gate + up INT8 NAX 64x64x64 + shared SwiGLU
        const dispatchI8 = struct {
            fn f(
                e: mtl.ComputeEncoder,
                pl: mtl.Pipeline,
                sb: mtl.Buffer,
                xq_o: usize,
                xs_o: usize,
                tbl: mtl.Buffer,
                tbl_off: usize,
                p_off: usize,
                bidx_off: usize,
                bp_o: usize,
                out_off: usize,
                kn: [4]u32,
                ind_off: usize,
            ) void {
                e.setPipeline(pl);
                e.setBuffer(sb, xq_o, 0);
                e.setBuffer(sb, xs_o, 1);
                e.setBuffer(tbl, tbl_off, 2);
                e.setBuffer(sb, p_off, 3);
                e.setBuffer(sb, p_off + bidx_off, 4);
                e.setBuffer(sb, bp_o, 5);
                e.setBuffer(sb, out_off, 6);
                e.setValue(kn, 7);
                e.dispatchIndirect(sb, p_off + ind_off, .{ .width = 256, .height = 1, .depth = 1 });
            }
        }.f;
        const pl_gu_i8 = if (use_p128_i8) fp.moe_gu_p128_i8_fq2.? else fp.moe_gu_p64_i8_fq2.?;
        const pl_dn_i8 = if (use_p128_i8) fp.moe_dn_p128_i8_fq2.? else fp.moe_dn_p64_i8_fq2.?;
        if ((ml.gate_cls_mask & 1) != 0) {
            dispatchI8(enc, pl_gu_i8, scratch, xrot_moe_off, xq_moe_xs_off, table, ml.gateOff(), plan_off, @offsetOf(NaxPlan, "bidx_g"), bp_off, sums_g_off, kn_gu, @offsetOf(NaxPlan, "ind_g"));
        }
        if ((ml.up_cls_mask & 1) != 0) {
            dispatchI8(enc, pl_gu_i8, scratch, xrot_moe_off, xq_moe_xs_off, table, ml.upOff(), plan_off, @offsetOf(NaxPlan, "bidx_u"), bp_off, sums_u_off, kn_gu, @offsetOf(NaxPlan, "ind_u"));
        }
        if (sh_fq2) {
            const sw = shared_opt.?;
            encodeGuSwigluRot(fp, enc, sw.gate.fitq2.?, sw.up.fitq2.?, sw.down.fitq2.?, scratch, sh_sg_off, scratch, sh_su_off, scratch, sh_act_off, rows, sh_ks_gu);
        }
        enc.barrier();

        // Wave 4 (parallel): routed SwiGLU + down INT8 quant + shared down NAX
        enc.setPipeline(fp.moe_swiglu_rot_i8.?);
        enc.setBuffer(scratch, sums_g_off, 0);
        enc.setBuffer(scratch, sums_u_off, 1);
        enc.setBuffer(moe_pick, 0, 2);
        enc.setBuffer(scratch, bp_off, 3);
        enc.setBuffer(table, ml.gateOff(), 4);
        enc.setBuffer(table, ml.upOff(), 5);
        enc.setBuffer(dn_si.buf, dn_si.off, 6);
        enc.setBuffer(scratch, act_off, 7);
        enc.setBuffer(scratch, act_s_off, 8);
        enc.setValue(moe_args, 9);
        enc.dispatchGroups(.{ .width = pairs, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        if (sh_fq2) {
            const sd = shared_opt.?.down.fitq2.?;
            encodeDenseMatmul(fp, enc, sd, scratch, sh_act_off, scratch, sh_sd_off, rows, sh_ks_dn, allow_nax);
        }
        enc.barrier();

        // Wave 5: routed down INT8 NAX 64x64x64 -> sums_d
        const kn_dn_i8 = [4]u32{ c.moe_inter, c.hidden, c.topk, 0 };
        if ((ml.down_cls_mask & 1) != 0) {
            dispatchI8(enc, pl_dn_i8, scratch, act_off, act_s_off, table, ml.downOff(), plan_off, @offsetOf(NaxPlan, "bidx_d"), bp_off, sums_d_off, kn_dn_i8, @offsetOf(NaxPlan, "ind_d"));
        }
        enc.barrier();
    } else {
        inline for (0..nax_num_cls) |cls| {
            const bit: u8 = @as(u8, 1) << cls;
            const pl_gu = if (cls == 0) gu_fq2_pipe.? else gu_any_pipe.?;
            const thr_gu: usize = if (cls == 0) gu_fq2_thr else gu_any_thr;
            if ((ml.gate_cls_mask & bit) != 0) {
                dispatchIndirect(
                    enc,
                    pl_gu,
                    scratch,
                    xrot_moe_off,
                    table,
                    ml.gateOff(),
                    scratch,
                    plan_off,
                    @offsetOf(NaxPlan, "bidx_g") + cls * nax_max_buckets * 4,
                    bp_off,
                    sums_g_off,
                    kn_gu,
                    @offsetOf(NaxPlan, "ind_g") + cls * 16,
                    thr_gu,
                );
            }
            if ((ml.up_cls_mask & bit) != 0) {
                dispatchIndirect(
                    enc,
                    pl_gu,
                    scratch,
                    xrot_moe_off,
                    table,
                    ml.upOff(),
                    scratch,
                    plan_off,
                    @offsetOf(NaxPlan, "bidx_u") + cls * nax_max_buckets * 4,
                    bp_off,
                    sums_u_off,
                    kn_gu,
                    @offsetOf(NaxPlan, "ind_u") + cls * 16,
                    thr_gu,
                );
            }
        }
        if (sh_fq2) {
            const sw = shared_opt.?;
            encodeGuSwigluRot(fp, enc, sw.gate.fitq2.?, sw.up.fitq2.?, sw.down.fitq2.?, scratch, sh_sg_off, scratch, sh_su_off, scratch, sh_act_off, rows, sh_ks_gu);
        }
        enc.barrier();

        // Wave 4 (parallel): routed SwiGLU + down rot_in + shared down NAX (overlaps SwiGLU with shared down).
        enc.setPipeline(fp.moe_swiglu_rot);
        enc.setBuffer(scratch, sums_g_off, 0);
        enc.setBuffer(scratch, sums_u_off, 1);
        enc.setBuffer(moe_pick, 0, 2);
        enc.setBuffer(scratch, bp_off, 3);
        enc.setBuffer(table, ml.gateOff(), 4);
        enc.setBuffer(table, ml.upOff(), 5);
        enc.setBuffer(dn_si.buf, dn_si.off, 6);
        enc.setBuffer(scratch, act_off, 7);
        enc.setValue(moe_args, 8);
        enc.dispatchGroups(.{ .width = (c.moe_inter + 127) / 128, .height = pairs, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

        if (sh_fq2) {
            const sd = shared_opt.?.down.fitq2.?;
            encodeDenseMatmul(fp, enc, sd, scratch, sh_act_off, scratch, sh_sd_off, rows, sh_ks_dn, allow_nax);
        }
        enc.barrier();

        // Wave 5: routed down indirect NAX (SK=2 64-thr for fq2 / SK=4 128-thr for any, zero shared contention!)
        const kn_dn = [4]u32{ c.moe_inter, c.hidden, c.topk, 0 };
        inline for (0..nax_num_cls) |cls| {
            const bit: u8 = @as(u8, 1) << cls;
            const pl_dn = if (cls == 0) dn_fq2_pipe.? else dn_any_pipe.?;
            const thr_dn: usize = if (cls == 0) dn_fq2_thr else dn_any_thr;
            if ((ml.down_cls_mask & bit) != 0) {
                dispatchIndirect(
                    enc,
                    pl_dn,
                    scratch,
                    act_off,
                    table,
                    ml.downOff(),
                    scratch,
                    plan_off,
                    @offsetOf(NaxPlan, "bidx_d") + cls * nax_max_buckets * 4,
                    bp_off,
                    sums_d_off,
                    kn_dn,
                    @offsetOf(NaxPlan, "ind_d") + cls * 16,
                    thr_dn,
                );
            }
        }
        enc.barrier();
    }

    // Wave 6: full-GPU 2-pass split-block combine_sh + residual add + next in_norm + qa_rot_in (48*rows TGs!)
    if (sh_fq2) {
        const sd_lin = shared_opt.?.down.fitq2.?;
        if (next_fuse) |nf| if (c.hidden <= 8192 and (c.hidden % 128) == 0) {
            const csa: CombShArgs = .{
                .sh_code = sd_lin.code,
                .sh_rot_out = sd_lin.rot_out,
                .sh_ks = sh_ks_dn,
                .qa_rot_in = nf.qa.rot_in,
                .sh_unit = sd_lin.unit,
                .eps = nf.eps,
            };
            const rfa: FuseArgs = .{
                .rows = rows,
                .dim = c.hidden,
                .code = 0,
                .rot_out = 1,
                .k_splits = 1,
                .write_norm = 1,
                .rot_out_u = nf.qa.rot_in,
                .unit = 0.0,
                .eps = nf.eps,
            };
            enc.setPipeline(fp.moe_combine_sh_add_ss);
            enc.setBuffer(scratch, sums_d_off, 0);
            enc.setBuffer(moe_pick, 0, 1);
            enc.setBuffer(moe_wts, 0, 2);
            enc.setBuffer(scratch, p2s_off, 3);
            enc.setBuffer(table, ml.downOff(), 4);
            enc.setBuffer(scratch, sh_sd_off, 5);
            enc.setBuffer(sd_lin.s_row.buf, sd_lin.s_row.off, 6);
            enc.setBuffer(sd_lin.sign_out.buf, sd_lin.sign_out.off, 7);
            enc.setBuffer(nf.residual, 0, 8);
            enc.setBuffer(scratch, sums_g_off, 9);
            enc.setValue(moe_args, 10);
            enc.setValue(csa, 11);
            enc.dispatchGroups(.{ .width = c.hidden / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();
            enc.setPipeline(fp.rms_rot_in_part);
            enc.setBuffer(nf.residual, 0, 0);
            enc.setBuffer(scratch, sums_g_off, 1);
            enc.setBuffer(nf.norm_w.buf, nf.norm_w.off, 2);
            enc.setBuffer(nf.qa.sign_in.buf, nf.qa.sign_in.off, 3);
            enc.setBuffer(nf.x_norm, 0, 4);
            enc.setBuffer(nf.qa_rot, 0, 5);
            enc.setValue(rfa, 6);
            enc.dispatchGroups(.{ .width = c.hidden / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            return true;
        };
        const csa: CombShArgs = .{
            .sh_code = sd_lin.code,
            .sh_rot_out = sd_lin.rot_out,
            .sh_ks = sh_ks_dn,
            .qa_rot_in = 1,
            .sh_unit = sd_lin.unit,
            .eps = 0.0,
        };
        enc.setPipeline(fp.moe_combine_sh);
        enc.setBuffer(scratch, sums_d_off, 0);
        enc.setBuffer(moe_pick, 0, 1);
        enc.setBuffer(moe_wts, 0, 2);
        enc.setBuffer(scratch, p2s_off, 3);
        enc.setBuffer(table, ml.downOff(), 4);
        enc.setBuffer(scratch, sh_sd_off, 5);
        enc.setBuffer(sd_lin.s_row.buf, sd_lin.s_row.off, 6);
        enc.setBuffer(sd_lin.sign_out.buf, sd_lin.sign_out.off, 7);
        enc.setBuffer(out_h, 0, 8);
        enc.setValue(moe_args, 9);
        enc.setValue(csa, 10);
        enc.dispatchGroups(.{ .width = (c.hidden + 127) / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        return false;
    }

    enc.setPipeline(fp.moe_combine);
    enc.setBuffer(scratch, sums_d_off, 0);
    enc.setBuffer(moe_pick, 0, 1);
    enc.setBuffer(moe_wts, 0, 2);
    enc.setBuffer(scratch, p2s_off, 3);
    enc.setBuffer(table, ml.downOff(), 4);
    enc.setBuffer(mlp_shared, 0, 5);
    enc.setBuffer(out_h, 0, 6);
    enc.setValue(moe_args, 7);
    enc.dispatchGroups(.{ .width = (c.hidden + 127) / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    return false;
}
