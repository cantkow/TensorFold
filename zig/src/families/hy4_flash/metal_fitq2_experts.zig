//! Hy4-flash FITQ 2.0 routed experts on Metal: zero-copy mmap store, bounds checks, decode + NAX prefill.
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");
const core = @import("core");
const sources = @import("kernel_sources");
const st = core.safetensors;

extern "c" fn pread(fd: c_int, buf: *anyopaque, count: usize, offset: i64) isize;

pub const max_slabs: usize = 8;
pub const max_experts: u32 = 512;
const max_manifest_bytes: usize = 256 << 20;

pub const Ref = struct { buffer: mtl.Buffer, offset: usize = 0 };

pub const MoeJob = extern struct {
    pair_offset: u32 = 0,
    count: u32 = 0,
    slabs_g_u_d: u32 = 0,
    codes_g_u_d: u32 = 0,
    unit_g: f32 = 0.0,
    unit_u: f32 = 0.0,
    unit_d: f32 = 0.0,
    rot_in_out: u32 = 0,
    gate_w_off: u64 = 0,
    gate_s_off: u64 = 0,
    gate_os_off: u64 = 0,
    up_w_off: u64 = 0,
    up_s_off: u64 = 0,
    up_os_off: u64 = 0,
    down_w_off: u64 = 0,
    down_s_off: u64 = 0,
    down_os_off: u64 = 0,
};

comptime {
    if (@sizeOf(MoeJob) != 104) @compileError("hy4_flash.metal_fitq2_experts.MoeJob size must be 104 bytes");
}

const RotArgs = extern struct { rows: u32, k: u32, rot_in: u32, x_stride: u32 };
const PackArgs = extern struct { rows: u32, topk: u32, experts: u32, max_active: u32 };
const MoeArgs = extern struct {
    num_jobs: u32,
    width: u32,
    inner: u32,
    topk: u32,
    limit: f32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

pub const Weights = struct {
    bufs: [max_slabs]?mtl.Buffer = @splat(null),
    slab_count: u8 = 0,
    jobs_buf: mtl.Buffer,
    gu_sign_in: ?Ref = null,
    down_sign_in: ?Ref = null,
    rot_in_gu: u16 = 128,
    rot_in_dn: u16 = 128,
    rot_out: u16 = 128,
    experts: u32 = 0,
    width: u32 = 0,
    inner: u32 = 0,
    gu_code_mask: u16 = 0,
    dn_code_mask: u16 = 0,

    pub fn guPureCode(self: Weights, code: u4) bool {
        return self.gu_code_mask == (@as(u16, 1) << code);
    }

    pub fn dnPureCode(self: Weights, code: u4) bool {
        return self.dn_code_mask == (@as(u16, 1) << code);
    }
};

const TensorLoc = struct {
    file_idx: u16,
    file_offset: u64,
    byte_len: u64,
};

const ShardFile = struct {
    path: [:0]const u8,
    size: u64 = 0,
    map: ?mtl.MappedFile = null,
    buf: ?mtl.Buffer = null,
};

const ManifestRec = struct {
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
};

const fq2_words = [15]u32{ 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48 };

fn parseCodeName(name: []const u8) ?u8 {
    const table = [_]struct { []const u8, u8 }{
        .{ "fq0p5", 0 }, .{ "fq0p75", 1 }, .{ "fq1", 2 },  .{ "fq1p25", 3 },
        .{ "fq1p5", 4 }, .{ "fq1p75", 5 }, .{ "fq2", 6 },  .{ "fq2p5", 7 },
        .{ "fq3", 8 },   .{ "fq3p5", 9 },  .{ "fq4", 10 }, .{ "fq4p5", 11 },
        .{ "fq5", 12 },  .{ "fq5p5", 13 }, .{ "fq6", 14 }, .{ "plain8", 15 },
    };
    for (table) |it| if (std.mem.eql(u8, name, it[0])) return it[1];
    return null;
}

fn preadExactFd(fd: c_int, start_off: u64, dst: []u8) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const off = std.math.cast(i64, start_off + done) orelse return error.OutOfBounds;
        const n = pread(fd, dst.ptr + done, dst.len - done, off);
        if (n < 0) {
            if (std.c.errno(n) == .INTR) continue;
            return error.ReadFailed;
        }
        if (n == 0) return error.ShortRead;
        done += @intCast(n);
    }
}

fn raiseNofileLimit() void {
    if (builtin.os.tag != .macos and builtin.os.tag != .linux) return;
    var lim: std.c.rlimit = undefined;
    if (std.c.getrlimit(.NOFILE, &lim) != 0) return;
    const want: @TypeOf(lim.cur) = @min(lim.max, 4096);
    if (lim.cur < want) {
        lim.cur = want;
        _ = std.c.setrlimit(.NOFILE, &lim);
    }
}

fn expectedPayloadBytes(code: u8, n: usize, k: usize) !usize {
    if (n == 0 or k == 0 or n % 16 != 0 or k % 16 != 0) return error.BadHy4Fitq2Shape;
    if (code == 15) return std.math.mul(usize, n, k);
    if (code >= 15) return error.UnknownFitqCode;
    const tiles = try std.math.mul(usize, k / 16, n / 16);
    return std.math.mul(usize, tiles, @as(usize, fq2_words[code]) * 4);
}

/// Zero-copy mmap store over a FITQ 2.0 manifest and safetensors shards.
pub const Store = struct {
    gpa: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    files: std.ArrayListUnmanaged(ShardFile) = .empty,
    where: std.StringHashMapUnmanaged(TensorLoc) = .empty,
    recs: std.StringHashMapUnmanaged(ManifestRec) = .empty,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !*Store {
        const path = try std.fs.path.join(gpa, &.{ dir, "fitq_manifest.json" });
        defer gpa.free(path);
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(max_manifest_bytes));
        defer gpa.free(raw);

        raiseNofileLimit();
        const self = try gpa.create(Store);
        self.* = .{ .gpa = gpa, .arena = std.heap.ArenaAllocator.init(gpa) };
        errdefer self.deinit();
        const a = self.arena.allocator();

        const raw_copy = try a.dupe(u8, raw);
        const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, raw_copy, .{}) catch return error.BadFitqManifest;
        if (parsed != .object) return error.BadFitqManifest;
        const fmt = parsed.object.get("format") orelse return error.BadFitqManifest;
        const ver = parsed.object.get("version") orelse return error.BadFitqManifest;
        if (fmt != .string or !std.mem.eql(u8, fmt.string, "FITQ") or ver != .integer or ver.integer != 2)
            return error.BadFitqManifest;

        const tensors = parsed.object.get("tensors") orelse return error.BadFitqManifest;
        if (tensors != .object) return error.BadFitqManifest;
        try self.recs.ensureTotalCapacity(a, @intCast(tensors.object.count()));

        for (tensors.object.keys(), tensors.object.values()) |tname, val| {
            if (val != .object) return error.BadFitqManifest;
            const obj = val.object;
            const kv = obj.get("kind") orelse return error.BadFitqManifest;
            if (kv != .string) return error.BadFitqManifest;

            var rec: ManifestRec = .{ .kind = .exact };
            if (std.mem.eql(u8, kv.string, "exact")) {
                rec.kind = .exact;
            } else {
                const parts = obj.get("parts") orelse return error.BadFitqManifest;
                if (parts != .object) return error.BadFitqManifest;
                const po = parts.object;
                if (std.mem.eql(u8, kv.string, "signs")) {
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
                        rec.code = parseCodeName(cn.string) orelse return error.UnknownFitqCode;
                        const uv = obj.get("unit") orelse return error.BadFitqManifest;
                        rec.unit = switch (uv) {
                            .float => |f| @floatCast(f),
                            .integer => |i| @floatFromInt(i),
                            else => return error.BadFitqManifest,
                        };
                        if (!std.math.isFinite(rec.unit) or rec.unit <= 0) return error.BadFitqManifest;
                        rec.payload_st = if (po.get("streams")) |v| (if (v == .string) v.string else return error.BadFitqManifest) else return error.BadFitqManifest;
                    }
                    rec.s_row_st = if (po.get("s_row")) |v| (if (v == .string) v.string else return error.BadFitqManifest) else return error.BadFitqManifest;
                    if (po.get("out_signs")) |v| if (v == .string) {
                        rec.out_signs_st = v.string;
                    };
                    if (obj.get("rot_in")) |v| if (v == .integer and v.integer > 0) {
                        rec.rot_in = std.math.cast(u16, v.integer) orelse return error.BadFitqManifest;
                    };
                    if (obj.get("rot_out")) |v| if (v == .integer and v.integer > 0) {
                        rec.rot_out = std.math.cast(u16, v.integer) orelse return error.BadFitqManifest;
                    };
                    if (obj.get("sign_in")) |v| if (v == .string) {
                        rec.sign_in_name = v.string;
                    };
                } else return error.BadFitqManifest;
            }
            self.recs.putAssumeCapacity(tname, rec);
        }

        const idx_path = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
        if (std.Io.Dir.cwd().readFileAlloc(io, idx_path, a, .limited(64 << 20))) |idx_bytes| {
            const idx_p = try std.json.parseFromSliceLeaky(std.json.Value, a, idx_bytes, .{});
            const wm = try st.index.weightMap(idx_p);
            var seen = std.StringHashMapUnmanaged(void).empty;
            for (wm.values()) |val| {
                const gop = try seen.getOrPut(a, val.string);
                if (!gop.found_existing) {
                    const full = try std.fs.path.joinZ(a, &.{ dir, val.string });
                    try self.addShard(a, full);
                }
            }
        } else |_| {
            const single = try std.fs.path.joinZ(a, &.{ dir, "model.safetensors" });
            try self.addShard(a, single);
        }
        return self;
    }

    fn addShard(self: *Store, a: std.mem.Allocator, path: [:0]const u8) !void {
        const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.OpenShardFailed;
        defer _ = std.c.close(fd);

        var st_buf: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st_buf) != 0) return error.StatFailed;
        const file_size: u64 = std.math.cast(u64, st_buf.size) orelse return error.BadSafetensors;
        if (file_size < 8) return error.BadSafetensors;

        var len_buf: [8]u8 = undefined;
        try preadExactFd(fd, 0, &len_buf);
        const hlen = try st.headerSize(std.mem.readInt(u64, &len_buf, .little), file_size);
        const hdr_bytes = try self.gpa.alloc(u8, hlen);
        defer self.gpa.free(hdr_bytes);
        try preadExactFd(fd, 8, hdr_bytes);

        const data_off: u64 = 8 + @as(u64, hlen);
        const data_len: usize = std.math.cast(usize, file_size - data_off) orelse return error.BadSafetensors;
        var header = try st.parseHeader(a, hdr_bytes, data_len);
        defer header.deinit(a);

        const fidx: u16 = std.math.cast(u16, self.files.items.len) orelse return error.TooManyShards;
        try self.files.append(a, .{ .path = path, .size = file_size });

        for (header.keys(), header.values()) |name, entry| {
            if (std.mem.startsWith(u8, name, "__fitq")) continue;
            const gop = try self.where.getOrPut(a, name);
            if (gop.found_existing) return error.DuplicateTensor;
            gop.value_ptr.* = .{
                .file_idx = fidx,
                .file_offset = data_off + @as(u64, entry.begin),
                .byte_len = @as(u64, entry.end - entry.begin),
            };
        }
    }

    fn ensureMapped(self: *Store, device: mtl.Device, file_idx: u16) !mtl.Buffer {
        if (file_idx >= self.files.items.len) return error.BadShardIndex;
        const f = &self.files.items[file_idx];
        if (f.buf) |b| return b;
        const map = try mtl.MappedFile.open(f.path.ptr);
        errdefer map.deinit();
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const buf = try device.bufferNoCopy(map.bytes.ptr, map.bytes.len, opts);
        f.map = map;
        f.buf = buf;
        return buf;
    }

    fn lookupSignBits(self: *Store, device: mtl.Device, sign_name: []const u8, dim: u32) !Ref {
        const srec = self.recs.get(sign_name) orelse return error.MissingTensor;
        if (srec.kind != .signs) return error.BadFitqManifest;
        const loc = self.where.get(srec.bits_st) orelse return error.MissingTensor;
        const need = ((@as(u64, dim) + 31) / 32) * 4;
        if (loc.byte_len != need or loc.file_offset % 4 != 0) return error.BadHy4Fitq2Shape;
        const buf = try self.ensureMapped(device, loc.file_idx);
        return .{ .buffer = buf, .offset = @intCast(loc.file_offset) };
    }

    fn findOrAddSlab(ids: *[max_slabs]u16, count: *usize, fidx: u16) !u8 {
        for (0..count.*) |i| if (ids[i] == fidx) return @intCast(i);
        if (count.* >= max_slabs) return error.TooManyLayerShards;
        const idx: u8 = @intCast(count.*);
        ids[count.*] = fidx;
        count.* += 1;
        return idx;
    }

    pub fn loadLayer(
        self: *Store,
        owner: anytype,
        gpa: std.mem.Allocator,
        device: mtl.Device,
        layer: u32,
        experts: u32,
        width: u32,
        inner: u32,
    ) !Weights {
        if (experts == 0 or experts > max_experts or width == 0 or inner == 0 or width % 128 != 0 or inner % 128 != 0)
            return error.BadHy4Fitq2Shape;
        const jobs_host = try gpa.alloc(MoeJob, experts);
        defer gpa.free(jobs_host);

        var shard_ids: [max_slabs]u16 = undefined;
        var n_shards: usize = 0;
        var gu_sign_in: ?Ref = null;
        var down_sign_in: ?Ref = null;
        var rot_in_gu: u16 = 1;
        var rot_in_dn: u16 = 1;
        var rot_out: u16 = 1;
        var gu_si_name: ?[]const u8 = null;
        var dn_si_name: ?[]const u8 = null;
        var gu_code_mask: u16 = 0;
        var dn_code_mask: u16 = 0;
        var nb: [224]u8 = undefined;

        for (0..experts) |e| {
            const gn = try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.gate_proj.weight", .{ layer, e });
            const grec = self.recs.get(gn) orelse return error.MissingTensor;
            const un = try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.up_proj.weight", .{ layer, e });
            const urec = self.recs.get(un) orelse return error.MissingTensor;
            const dn = try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.experts.{d}.down_proj.weight", .{ layer, e });
            const drec = self.recs.get(dn) orelse return error.MissingTensor;

            if (grec.kind != .@"packed" and grec.kind != .plain8) return error.BadFitqManifest;
            if (urec.kind != .@"packed" and urec.kind != .plain8) return error.BadFitqManifest;
            if (drec.kind != .@"packed" and drec.kind != .plain8) return error.BadFitqManifest;
            if (grec.rot_in != urec.rot_in) return error.BadHy4Fitq2Shape;
            if (grec.rot_out != urec.rot_out or grec.rot_out != drec.rot_out) return error.BadHy4Fitq2Shape;
            if ((grec.rot_out != 1 and grec.rot_out != 128) or (drec.rot_in != 1 and drec.rot_in != 128))
                return error.BadHy4Fitq2Shape;
            if (grec.rot_in != 1 and grec.rot_in != 128 and grec.rot_in != 256 and grec.rot_in != 512)
                return error.BadHy4Fitq2Shape;

            if (e == 0) {
                rot_in_gu = grec.rot_in;
                rot_in_dn = drec.rot_in;
                rot_out = grec.rot_out;
                if (rot_in_gu > 1) {
                    const sn = grec.sign_in_name orelse return error.BadFitqManifest;
                    if (!std.mem.eql(u8, sn, urec.sign_in_name orelse return error.BadFitqManifest))
                        return error.BadHy4Fitq2Shape;
                    gu_si_name = sn;
                    gu_sign_in = try self.lookupSignBits(device, sn, width);
                }
                if (rot_in_dn > 1) {
                    const sn = drec.sign_in_name orelse return error.BadFitqManifest;
                    dn_si_name = sn;
                    down_sign_in = try self.lookupSignBits(device, sn, inner);
                }
            } else {
                if (grec.rot_in != rot_in_gu or drec.rot_in != rot_in_dn or grec.rot_out != rot_out)
                    return error.BadHy4Fitq2Shape;
                if (gu_si_name) |sn| {
                    if (!std.mem.eql(u8, sn, grec.sign_in_name orelse return error.BadFitqManifest) or
                        !std.mem.eql(u8, sn, urec.sign_in_name orelse return error.BadFitqManifest))
                        return error.BadHy4Fitq2Shape;
                }
                if (dn_si_name) |sn| {
                    if (!std.mem.eql(u8, sn, drec.sign_in_name orelse return error.BadFitqManifest))
                        return error.BadHy4Fitq2Shape;
                }
            }

            const gw = self.where.get(grec.payload_st) orelse return error.MissingTensor;
            const gs = self.where.get(grec.s_row_st) orelse return error.MissingTensor;
            const gos = if (grec.rot_out > 1) (self.where.get(grec.out_signs_st) orelse return error.MissingTensor) else gw;
            const uw = self.where.get(urec.payload_st) orelse return error.MissingTensor;
            const us = self.where.get(urec.s_row_st) orelse return error.MissingTensor;
            const uos = if (urec.rot_out > 1) (self.where.get(urec.out_signs_st) orelse return error.MissingTensor) else uw;
            const dw = self.where.get(drec.payload_st) orelse return error.MissingTensor;
            const ds = self.where.get(drec.s_row_st) orelse return error.MissingTensor;
            const dos = if (drec.rot_out > 1) (self.where.get(drec.out_signs_st) orelse return error.MissingTensor) else dw;

            if (gw.byte_len != try expectedPayloadBytes(grec.code, inner, width) or gs.byte_len != @as(u64, inner) * 4)
                return error.BadHy4Fitq2Shape;
            if (uw.byte_len != try expectedPayloadBytes(urec.code, inner, width) or us.byte_len != @as(u64, inner) * 4)
                return error.BadHy4Fitq2Shape;
            if (dw.byte_len != try expectedPayloadBytes(drec.code, width, inner) or ds.byte_len != @as(u64, width) * 4)
                return error.BadHy4Fitq2Shape;
            if (grec.rot_out > 1 and (gos.byte_len != ((@as(u64, inner) + 31) / 32) * 4 or
                uos.byte_len != ((@as(u64, inner) + 31) / 32) * 4 or
                dos.byte_len != ((@as(u64, width) + 31) / 32) * 4))
                return error.BadHy4Fitq2Shape;
            if (gw.file_offset % 4 != 0 or gs.file_offset % 4 != 0 or gos.file_offset % 4 != 0 or
                uw.file_offset % 4 != 0 or us.file_offset % 4 != 0 or uos.file_offset % 4 != 0 or
                dw.file_offset % 4 != 0 or ds.file_offset % 4 != 0 or dos.file_offset % 4 != 0)
                return error.BadHy4Fitq2Shape;

            if (gw.file_idx != gs.file_idx or gw.file_idx != gos.file_idx) return error.CrossShardFitqRecord;
            if (uw.file_idx != us.file_idx or uw.file_idx != uos.file_idx) return error.CrossShardFitqRecord;
            if (dw.file_idx != ds.file_idx or dw.file_idx != dos.file_idx) return error.CrossShardFitqRecord;

            const sg = try findOrAddSlab(&shard_ids, &n_shards, gw.file_idx);
            const su = try findOrAddSlab(&shard_ids, &n_shards, uw.file_idx);
            const sd = try findOrAddSlab(&shard_ids, &n_shards, dw.file_idx);
            if (grec.code < 16) gu_code_mask |= @as(u16, 1) << @intCast(grec.code);
            if (urec.code < 16) gu_code_mask |= @as(u16, 1) << @intCast(urec.code);
            if (drec.code < 16) dn_code_mask |= @as(u16, 1) << @intCast(drec.code);

            jobs_host[e] = .{
                .slabs_g_u_d = @as(u32, sg) | (@as(u32, su) << 8) | (@as(u32, sd) << 16),
                .codes_g_u_d = @as(u32, grec.code) | (@as(u32, urec.code) << 8) | (@as(u32, drec.code) << 16),
                .unit_g = grec.unit,
                .unit_u = urec.unit,
                .unit_d = drec.unit,
                .rot_in_out = @as(u32, rot_in_dn) | (@as(u32, rot_out) << 16),
                .gate_w_off = gw.file_offset,
                .gate_s_off = gs.file_offset,
                .gate_os_off = gos.file_offset,
                .up_w_off = uw.file_offset,
                .up_s_off = us.file_offset,
                .up_os_off = uos.file_offset,
                .down_w_off = dw.file_offset,
                .down_s_off = ds.file_offset,
                .down_os_off = dos.file_offset,
            };
        }

        const jbytes = @as(usize, experts) * @sizeOf(MoeJob);
        const jb = try owner.alloc(@max(jbytes, 16));
        @memcpy(jb.contents()[0..jbytes], std.mem.sliceAsBytes(jobs_host));

        var out: Weights = .{
            .slab_count = @intCast(n_shards),
            .jobs_buf = jb,
            .gu_sign_in = gu_sign_in,
            .down_sign_in = down_sign_in,
            .rot_in_gu = rot_in_gu,
            .rot_in_dn = rot_in_dn,
            .rot_out = rot_out,
            .experts = experts,
            .width = width,
            .inner = inner,
            .gu_code_mask = gu_code_mask,
            .dn_code_mask = dn_code_mask,
        };
        for (0..n_shards) |i| out.bufs[i] = try self.ensureMapped(device, shard_ids[i]);
        return out;
    }

    pub fn deinit(self: *Store) void {
        for (self.files.items) |*f| {
            if (f.buf) |b| b.deinit();
            if (f.map) |m| m.deinit();
        }
        const gpa = self.gpa;
        self.arena.deinit();
        gpa.destroy(self);
    }
};

pub const Scratch = struct {
    x_rot: mtl.Buffer,
    jobs: mtl.Buffer,
    pairs: mtl.Buffer,
    part_gu: mtl.Buffer,
    act_rot: mtl.Buffer,
    part_dn: mtl.Buffer,
    max_rows: u32,
    picks: u32,
    width: u32,
    inner: u32,

    pub fn init(owner: anytype, rows: u32, picks: u32, width: u32, inner: u32) !Scratch {
        if (rows == 0 or picks == 0 or picks > 32 or width == 0 or inner == 0 or width % 128 != 0 or inner % 128 != 0)
            return error.BadHy4Fitq2Shape;
        const total = try std.math.mul(usize, rows, picks);
        if (total > 65535) return error.BadHy4Fitq2Shape;
        return .{
            .x_rot = try owner.alloc(try std.math.mul(usize, try std.math.mul(usize, rows, width), 2)),
            .jobs = try owner.alloc(@as(usize, @min(total, max_experts)) * @sizeOf(MoeJob)),
            .pairs = try owner.alloc(try std.math.mul(usize, total, 4)),
            .part_gu = try owner.alloc(try std.math.mul(usize, try std.math.mul(usize, 2 * total, inner), 4)),
            .act_rot = try owner.alloc(try std.math.mul(usize, try std.math.mul(usize, total, inner), 2)),
            .part_dn = try owner.alloc(try std.math.mul(usize, try std.math.mul(usize, total, width), 4)),
            .max_rows = rows,
            .picks = picks,
            .width = width,
            .inner = inner,
        };
    }
};

pub const Call = struct { rows: u32, picks: u32, width: u32, inner: u32, limit: f32, prompt: bool = false };

const Nax = struct {
    gu_c8: mtl.Pipeline,
    gu_c7: mtl.Pipeline,
    gu_any: mtl.Pipeline,
    dn_c8: mtl.Pipeline,
    dn_c7: mtl.Pipeline,
    dn_any: mtl.Pipeline,

    fn load(device: mtl.Device, lib: mtl.Library) ?Nax {
        if (!device.tensorUnits()) return null;
        const gu_c8 = mtl.Pipeline.initOptional(device, lib, "tf_hy4_nax_fitq2_moe_gu_part_c8", false) catch return null;
        errdefer gu_c8.deinit();
        const gu_c7 = mtl.Pipeline.initOptional(device, lib, "tf_hy4_nax_fitq2_moe_gu_part_c7", false) catch return null;
        errdefer gu_c7.deinit();
        const gu_any = mtl.Pipeline.initOptional(device, lib, "tf_hy4_nax_fitq2_moe_gu_part_any", false) catch return null;
        errdefer gu_any.deinit();
        const dn_c8 = mtl.Pipeline.initOptional(device, lib, "tf_hy4_nax_fitq2_moe_dn_part_c8", false) catch return null;
        errdefer dn_c8.deinit();
        const dn_c7 = mtl.Pipeline.initOptional(device, lib, "tf_hy4_nax_fitq2_moe_dn_part_c7", false) catch return null;
        errdefer dn_c7.deinit();
        const dn_any = mtl.Pipeline.initOptional(device, lib, "tf_hy4_nax_fitq2_moe_dn_part_any", false) catch return null;
        return .{ .gu_c8 = gu_c8, .gu_c7 = gu_c7, .gu_any = gu_any, .dn_c8 = dn_c8, .dn_c7 = dn_c7, .dn_any = dn_any };
    }

    fn deinit(self: Nax) void {
        self.dn_any.deinit();
        self.dn_c7.deinit();
        self.dn_c8.deinit();
        self.gu_any.deinit();
        self.gu_c7.deinit();
        self.gu_c8.deinit();
    }
};

pub const Kernels = struct {
    rot_in: mtl.Pipeline,
    pack: mtl.Pipeline,
    gu_r1_c8: mtl.Pipeline,
    gu_m4_c8: mtl.Pipeline,
    gu_r1_c7: mtl.Pipeline,
    gu_m4_c7: mtl.Pipeline,
    gu_r1_any: mtl.Pipeline,
    gu_m4_any: mtl.Pipeline,
    gu_epi: mtl.Pipeline,
    dn_r1_c8: mtl.Pipeline,
    dn_m4_c8: mtl.Pipeline,
    dn_r1_c7: mtl.Pipeline,
    dn_m4_c7: mtl.Pipeline,
    dn_r1_any: mtl.Pipeline,
    dn_m4_any: mtl.Pipeline,
    dn_epi: mtl.Pipeline,
    nax: ?Nax = null,

    pub fn load(device: mtl.Device) !Kernels {
        const lib = try mtl.Library.fromSource(device, sources.hy4_flash_fitq2, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const names = [_][:0]const u8{
            "tf_hy4_fitq2_rot_in_bf16",
            "tf_hy4_fitq2_moe_pack",
            "tf_hy4_fitq2_moe_gu_r1_c8",
            "tf_hy4_fitq2_moe_gu_m4_c8",
            "tf_hy4_fitq2_moe_gu_r1_c7",
            "tf_hy4_fitq2_moe_gu_m4_c7",
            "tf_hy4_fitq2_moe_gu_r1_any",
            "tf_hy4_fitq2_moe_gu_m4_any",
            "tf_hy4_fitq2_moe_gu_epilogue",
            "tf_hy4_fitq2_moe_dn_r1_c8",
            "tf_hy4_fitq2_moe_dn_m4_c8",
            "tf_hy4_fitq2_moe_dn_r1_c7",
            "tf_hy4_fitq2_moe_dn_m4_c7",
            "tf_hy4_fitq2_moe_dn_r1_any",
            "tf_hy4_fitq2_moe_dn_m4_any",
            "tf_hy4_fitq2_moe_dn_epilogue",
        };
        var p: [names.len]mtl.Pipeline = undefined;
        try mtl.Pipeline.loadAll(device, lib, names, &p, false);
        return .{
            .rot_in = p[0],
            .pack = p[1],
            .gu_r1_c8 = p[2],
            .gu_m4_c8 = p[3],
            .gu_r1_c7 = p[4],
            .gu_m4_c7 = p[5],
            .gu_r1_any = p[6],
            .gu_m4_any = p[7],
            .gu_epi = p[8],
            .dn_r1_c8 = p[9],
            .dn_m4_c8 = p[10],
            .dn_r1_c7 = p[11],
            .dn_m4_c7 = p[12],
            .dn_r1_any = p[13],
            .dn_m4_any = p[14],
            .dn_epi = p[15],
            .nax = Nax.load(device, lib),
        };
    }

    pub fn deinit(self: *Kernels) void {
        if (self.nax) |n| n.deinit();
        inline for (.{
            "dn_epi",    "dn_m4_any", "dn_r1_any", "dn_m4_c7", "dn_r1_c7", "dn_m4_c8", "dn_r1_c8", "gu_epi",
            "gu_m4_any", "gu_r1_any", "gu_m4_c7",  "gu_r1_c7", "gu_m4_c8", "gu_r1_c8", "pack",     "rot_in",
        }) |f| @field(self.*, f).deinit();
        self.* = undefined;
    }

    fn bindSlabs(e: mtl.ComputeEncoder, w: Weights) void {
        const fallback = w.bufs[0] orelse w.jobs_buf;
        for (0..max_slabs) |i| {
            const b = w.bufs[i] orelse fallback;
            e.setBuffer(b, 0, 8 + i);
        }
    }

    /// Runs routed experts from `x` bf16 [rows, width] and `picks` u32 [rows, picks] into `out` fp32 [pairs, width].
    pub fn run(self: *const Kernels, e: mtl.ComputeEncoder, w: Weights, s: Scratch, x: Ref, picks: Ref, out: Ref, c: Call) !void {
        try validateCall(w, s, x, picks, out, c);
        const total: u32 = c.rows * c.picks;
        const max_active: u32 = @min(total, w.experts);
        const sign_fallback: Ref = .{ .buffer = w.jobs_buf, .offset = 0 };
        const gu_si = w.gu_sign_in orelse sign_fallback;
        const dn_si = w.down_sign_in orelse sign_fallback;

        // 1. Rotate input x [rows, width] bf16 -> s.x_rot [rows, width] fp16.
        e.setPipeline(self.rot_in);
        e.setBuffer(x.buffer, x.offset, 0);
        e.setBuffer(gu_si.buffer, gu_si.offset, 1);
        e.setBuffer(s.x_rot, 0, 2);
        e.setValue(RotArgs{ .rows = c.rows, .k = c.width, .rot_in = w.rot_in_gu, .x_stride = c.width }, 3);
        const rot_gx: u32 = if (w.rot_in_gu > 1) c.width / w.rot_in_gu else (c.width + 127) / 128;
        e.dispatchGroups(mtl.Size.of(rot_gx, c.rows, 1), mtl.Size.of(128, 1, 1));

        // 2. Pack active experts -> s.jobs, s.pairs (runs concurrently with rot_in).
        e.setPipeline(self.pack);
        e.setBuffer(picks.buffer, picks.offset, 0);
        e.setBuffer(w.jobs_buf, 0, 1);
        e.setBuffer(s.jobs, 0, 2);
        e.setBuffer(s.pairs, 0, 3);
        e.setValue(PackArgs{ .rows = c.rows, .topk = c.picks, .experts = w.experts, .max_active = max_active }, 4);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();

        const args: MoeArgs = .{
            .num_jobs = max_active,
            .width = c.width,
            .inner = c.inner,
            .topk = c.picks,
            .limit = c.limit,
        };
        const use_nax = c.prompt and self.nax != null and c.inner % 64 == 0 and c.width % 64 == 0;
        const gu_c8 = w.guPureCode(8);
        const gu_c7 = w.guPureCode(7);
        const dn_c8 = w.dnPureCode(8);
        const dn_c7 = w.dnPureCode(7);

        // 3A. Gate and Up Stage 1 -> fp32 s.part_gu.
        if (use_nax) {
            const nax = self.nax.?;
            e.setPipeline(if (gu_c8) nax.gu_c8 else if (gu_c7) nax.gu_c7 else nax.gu_any);
            e.setBuffer(s.x_rot, 0, 0);
            e.setBuffer(s.jobs, 0, 1);
            e.setBuffer(s.pairs, 0, 2);
            e.setBuffer(s.part_gu, 0, 3);
            e.setValue(args, 4);
            bindSlabs(e, w);
            e.dispatchGroups(mtl.Size.of(c.inner / 64, max_active, 2), mtl.Size.of(128, 1, 1));
        } else {
            const pipe = if (c.rows == 1)
                (if (gu_c8) self.gu_r1_c8 else if (gu_c7) self.gu_r1_c7 else self.gu_r1_any)
            else
                (if (gu_c8) self.gu_m4_c8 else if (gu_c7) self.gu_m4_c7 else self.gu_m4_any);
            e.setPipeline(pipe);
            e.setBuffer(s.x_rot, 0, 0);
            e.setBuffer(s.jobs, 0, 1);
            e.setBuffer(s.pairs, 0, 2);
            e.setBuffer(s.part_gu, 0, 3);
            e.setValue(args, 4);
            bindSlabs(e, w);
            e.dispatchGroups(mtl.Size.of(c.inner / 32, max_active, 2), mtl.Size.of(256, 1, 1));
        }
        e.barrier();

        // 3B. Gate and Up epilogue: scale + FWHT-128 + Hy4 pre-SiLU clamped SwiGLU + down rot_in -> fp16 s.act_rot.
        e.setPipeline(self.gu_epi);
        e.setBuffer(s.part_gu, 0, 0);
        e.setBuffer(s.jobs, 0, 1);
        e.setBuffer(s.pairs, 0, 2);
        e.setBuffer(s.act_rot, 0, 3);
        e.setBuffer(dn_si.buffer, dn_si.offset, 4);
        e.setValue(args, 5);
        bindSlabs(e, w);
        e.dispatchGroups(mtl.Size.of(c.inner / 128, max_active, 1), mtl.Size.of(128, 1, 1));
        e.barrier();

        // 4A. Down Stage 1 -> fp32 s.part_dn.
        if (use_nax) {
            const nax = self.nax.?;
            e.setPipeline(if (dn_c8) nax.dn_c8 else if (dn_c7) nax.dn_c7 else nax.dn_any);
            e.setBuffer(s.act_rot, 0, 0);
            e.setBuffer(s.jobs, 0, 1);
            e.setBuffer(s.pairs, 0, 2);
            e.setBuffer(s.part_dn, 0, 3);
            e.setValue(args, 4);
            bindSlabs(e, w);
            e.dispatchGroups(mtl.Size.of(c.width / 64, max_active, 1), mtl.Size.of(128, 1, 1));
        } else {
            const pipe = if (c.rows == 1)
                (if (dn_c8) self.dn_r1_c8 else if (dn_c7) self.dn_r1_c7 else self.dn_r1_any)
            else
                (if (dn_c8) self.dn_m4_c8 else if (dn_c7) self.dn_m4_c7 else self.dn_m4_any);
            e.setPipeline(pipe);
            e.setBuffer(s.act_rot, 0, 0);
            e.setBuffer(s.jobs, 0, 1);
            e.setBuffer(s.pairs, 0, 2);
            e.setBuffer(s.part_dn, 0, 3);
            e.setValue(args, 4);
            bindSlabs(e, w);
            e.dispatchGroups(mtl.Size.of(c.width / 32, max_active, 1), mtl.Size.of(256, 1, 1));
        }
        e.barrier();

        // 4B. Down epilogue: scale + FWHT-128 + out_signs -> fp32 pair_outputs [pairs, width].
        e.setPipeline(self.dn_epi);
        e.setBuffer(s.part_dn, 0, 0);
        e.setBuffer(s.jobs, 0, 1);
        e.setBuffer(s.pairs, 0, 2);
        e.setBuffer(out.buffer, out.offset, 3);
        e.setValue(args, 4);
        bindSlabs(e, w);
        e.dispatchGroups(mtl.Size.of(c.width / 128, max_active, 1), mtl.Size.of(128, 1, 1));
    }
};

fn checkRange(r: Ref, bytes: usize, align_bytes: usize) !void {
    if (r.offset % align_bytes != 0 or r.offset > r.buffer.length() or bytes > r.buffer.length() - r.offset)
        return error.BadHy4Fitq2Buffer;
}

/// Fail-closed validation before any GPU dispatch: returns error with zero dispatches on malformed inputs.
pub fn validateCall(w: Weights, s: Scratch, x: Ref, picks: Ref, out: Ref, c: Call) !void {
    if (c.rows == 0 or c.picks == 0 or c.picks > 32 or w.experts == 0 or w.experts > max_experts or w.slab_count == 0 or w.slab_count > max_slabs)
        return error.BadHy4Fitq2Shape;
    if (c.width == 0 or c.inner == 0 or c.width != w.width or c.inner != w.inner or c.width % 128 != 0 or c.inner % 128 != 0)
        return error.BadHy4Fitq2Shape;
    if (!std.math.isFinite(c.limit) or c.limit < 0) return error.BadHy4Fitq2Shape;
    if (c.rows > s.max_rows or c.picks != s.picks or c.width != s.width or c.inner != s.inner)
        return error.BadHy4Fitq2Shape;
    if (w.rot_in_gu == 0 or c.width % w.rot_in_gu != 0 or (w.rot_in_gu > 1 and w.gu_sign_in == null))
        return error.BadHy4Fitq2Shape;
    if ((w.rot_in_dn != 1 and w.rot_in_dn != 128) or (w.rot_in_dn > 1 and w.down_sign_in == null))
        return error.BadHy4Fitq2Shape;
    if (w.rot_out != 1 and w.rot_out != 128) return error.BadHy4Fitq2Shape;
    const total = try std.math.mul(usize, c.rows, c.picks);
    if (total > 65535) return error.BadHy4Fitq2Shape;
    const max_active: usize = @min(total, w.experts);

    if (w.jobs_buf.length() < try std.math.mul(usize, w.experts, @sizeOf(MoeJob))) return error.BadHy4Fitq2Buffer;
    for (0..w.slab_count) |i| if (w.bufs[i] == null) return error.BadHy4Fitq2Buffer;
    if (w.gu_sign_in) |si| try checkRange(si, ((@as(usize, c.width) + 31) / 32) * 4, 4);
    if (w.down_sign_in) |si| try checkRange(si, ((@as(usize, c.inner) + 31) / 32) * 4, 4);

    try checkRange(x, try std.math.mul(usize, try std.math.mul(usize, c.rows, c.width), 2), 2);
    try checkRange(picks, try std.math.mul(usize, total, 4), 4);
    try checkRange(out, try std.math.mul(usize, try std.math.mul(usize, total, c.width), 4), 4);

    if (s.x_rot.length() < try std.math.mul(usize, try std.math.mul(usize, c.rows, c.width), 2)) return error.BadHy4Fitq2Buffer;
    if (s.jobs.length() < try std.math.mul(usize, max_active, @sizeOf(MoeJob))) return error.BadHy4Fitq2Buffer;
    if (s.pairs.length() < try std.math.mul(usize, total, 4)) return error.BadHy4Fitq2Buffer;
    if (s.part_gu.length() < try std.math.mul(usize, try std.math.mul(usize, 2 * total, c.inner), 4)) return error.BadHy4Fitq2Buffer;
    if (s.act_rot.length() < try std.math.mul(usize, try std.math.mul(usize, total, c.inner), 2)) return error.BadHy4Fitq2Buffer;
    if (s.part_dn.length() < try std.math.mul(usize, try std.math.mul(usize, total, c.width), 4)) return error.BadHy4Fitq2Buffer;
}
