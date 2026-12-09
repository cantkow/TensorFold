//! Metal EXL3 routed experts for Qwen4 MoE (5 fused dispatches/layer, compatible with native MTP drafting).
const std = @import("std");
const builtin = @import("builtin");
const cfg = @import("config.zig");
const moe_quant = @import("moe_quant.zig");
const arena = @import("arena.zig");
const st = @import("core").safetensors;
const Reader = @import("reader.zig").Reader;

const dispatch_queue_t = ?*anyopaque;
extern "c" fn dispatch_get_global_queue(identifier: isize, flags: usize) dispatch_queue_t;
extern "c" fn dispatch_apply_f(iterations: usize, queue: dispatch_queue_t, context: ?*anyopaque, work: *const fn (?*anyopaque, usize) callconv(.c) void) void;

pub const source: []const u8 = @embedFile("../../../kernels/metal/qwen4/moe_exl3.metal");
pub const nax_source: []const u8 = @embedFile("../../../kernels/metal/qwen4/moe_exl3_nax.metal");

const Args = extern struct { rows: u32, hidden: u32, num_experts: u32, top_k: u32, moe_inter: u32, has_shared: u32 };
const NaxArgs = extern struct { rows: u32, hidden: u32, num_experts: u32, top_k: u32, moe_inter: u32, use_buckets: u32 };
const ExpertDesc = extern struct {
    trellis: u64,
    su: u64,
    sv: u64,
    bias: u64 = 0,
    tile_k_stride: u64,
    tile_n_stride: u64,
    halves: u32,
    codebook: u32,
    su_signs: u32,
    sv_signs: u32,
    has_bias: u32 = 0,
    reserved: u32 = 0,
};

fn checked(t: anytype, rows: usize, width: usize, kind: arena.Kind) !u32 {
    try moe_quant.shape(t, rows, width, kind);
    return t.allocatedElements(t.buffer.length());
}

fn align16(v: usize) usize {
    return std.mem.alignForward(usize, v, 16);
}

/// True when `dir` is a Qwen4 MoE EXL3 checkpoint (`model_type == "qwen4_moe"` and `quant_method == "exl3"`).
pub fn matches(a: std.mem.Allocator, io: std.Io, dir: []const u8, tag: []const u8) bool {
    if (!std.mem.eql(u8, tag, "qwen4_exp") and !std.mem.eql(u8, tag, "qwen4_moe")) return false;
    const path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return false;
    defer a.free(path);
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20)) catch return false;
    defer a.free(text);
    var p: cfg.Problem = .{};
    var c = cfg.parse(a, text, &p) catch return false;
    defer c.deinit();
    return c.experts > 0 and c.quant.mode == .exl3;
}

/// Scratch bytes needed for EXL3 MoE intermediate rotations, FP32 dot sums, and NAX expert buckets at `rows`.
pub fn scratchBytes(c: *const cfg.Config, rows: usize) !usize {
    const pairs = try std.math.mul(usize, rows, c.top_k);
    const gu_rot = try std.math.mul(usize, pairs, c.hidden * 2);
    const gu_sums = try std.math.mul(usize, pairs, c.intermediate * 2);
    const act_rot = try std.math.mul(usize, pairs, c.intermediate * 2);
    const dn_sums = try std.math.mul(usize, pairs, c.hidden * 2);
    const buckets = align16(pairs * 16) + align16(pairs * 4) * 2 + 16;
    return align16(act_rot) + @max(align16(gu_rot) * 2 + align16(gu_sums) * 2, align16(dn_sums)) + buckets + 256;
}

const ProjInfo = struct {
    trellis: st.Entry,
    su: st.Entry,
    sv: st.Entry,
    su_name: []const u8,
    sv_name: []const u8,
    halves: u32,
    codebook: u32,
    su_signs: u32,
    sv_signs: u32,
    tile_k_stride: u64,
    tile_n_stride: u64,
};

fn inspectProj(header: st.Header, stem: []const u8, k: usize, n: usize, p: *cfg.Problem) !ProjInfo {
    var b: [256]u8 = undefined;
    const t_name = try std.fmt.bufPrint(&b, "{s}.trellis", .{stem});
    const te = header.get(t_name) orelse return p.reject(t_name);
    if (te.dtype != .i16 or te.rank != 3 or te.shape[0] != k / 16 or te.shape[1] != n / 16 or te.shape[2] == 0 or te.shape[2] % 8 != 0)
        return p.reject(t_name);
    const halves: u32 = @intCast(te.shape[2] / 8);
    if (halves < 2 or halves > 16) return p.reject(t_name);
    var sb_u: [256]u8 = undefined;
    const su_h = try std.fmt.bufPrint(&sb_u, "{s}.suh", .{stem});
    const su_s = try std.fmt.bufPrint(&b, "{s}.su", .{stem});
    const su_info = if (header.get(su_h)) |e| .{ e, su_h, false } else if (header.get(su_s)) |e| .{ e, su_s, true } else return p.reject(su_h);
    var sb_v: [256]u8 = undefined;
    const sv_h = try std.fmt.bufPrint(&sb_v, "{s}.svh", .{stem});
    const sv_s = try std.fmt.bufPrint(&b, "{s}.sv", .{stem});
    const sv_info = if (header.get(sv_h)) |e| .{ e, sv_h, false } else if (header.get(sv_s)) |e| .{ e, sv_s, true } else return p.reject(sv_h);
    const su_ok = if (su_info[2]) (su_info[0].rank == 1 and su_info[0].shape[0] == k / 16) else (su_info[0].dtype == .f16 and su_info[0].rank == 1 and su_info[0].shape[0] == k);
    const sv_ok = if (sv_info[2]) (sv_info[0].rank == 1 and sv_info[0].shape[0] == n / 16) else (sv_info[0].dtype == .f16 and sv_info[0].rank == 1 and sv_info[0].shape[0] == n);
    if (!su_ok) return p.reject(su_info[1]);
    if (!sv_ok) return p.reject(sv_info[1]);
    var cb_buf: [256]u8 = undefined;
    const cb: u32 = if (header.contains(try std.fmt.bufPrint(&cb_buf, "{s}.mul1", .{stem})))
        2
    else if (header.contains(try std.fmt.bufPrint(&cb_buf, "{s}.mcg", .{stem})))
        1
    else
        0;
    const tile_n_stride: u64 = @as(u64, te.shape[2]) * 2;
    const tile_k_stride: u64 = @as(u64, te.shape[1]) * tile_n_stride;
    return .{
        .trellis = te,
        .su = su_info[0],
        .sv = sv_info[0],
        .su_name = if (su_info[2]) "su" else "suh",
        .sv_name = if (sv_info[2]) "sv" else "svh",
        .halves = halves,
        .codebook = cb,
        .su_signs = @intFromBool(su_info[2]),
        .sv_signs = @intFromBool(sv_info[2]),
        .tile_k_stride = tile_k_stride,
        .tile_n_stride = tile_n_stride,
    };
}

pub const LruStats = struct {
    slots_used: u64 = 0,
    slots_total: u64 = 0,
    cache_bytes: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    io_ns: u64 = 0,
    resident_all: bool = true,
};

fn measureLayout(reader: *const Reader, c: *const cfg.Config, p: *cfg.Problem) !struct { weight_bytes: usize, max_expert_bytes: usize, max_proj_bytes: usize } {
    try moe_quant.geometry(c);
    const pre = reader.namespace.prefix();
    var weight_bytes: usize = 0;
    var max_expert_bytes: usize = 0;
    var max_proj_bytes: usize = 0;
    for (0..c.layers) |l| {
        var slab: usize = 0;
        for (0..c.experts) |e| {
            var exp_b: usize = 0;
            var stem: [200]u8 = undefined;
            for ([_]struct { []const u8, usize, usize }{
                .{ "gate_proj", c.hidden, c.intermediate },
                .{ "up_proj", c.hidden, c.intermediate },
                .{ "down_proj", c.intermediate, c.hidden },
            }) |spec| {
                const s = try std.fmt.bufPrint(&stem, "{s}layers.{d}.mlp.experts.{d}.{s}", .{ pre, l, e, spec[0] });
                const info = try inspectProj(reader.header, s, spec[1], spec[2], p);
                const tlen = info.trellis.end - info.trellis.begin;
                if (tlen > max_proj_bytes) max_proj_bytes = tlen;
                exp_b += align16(tlen) + align16(info.su.end - info.su.begin) + align16(info.sv.end - info.sv.begin);
            }
            exp_b = align16(exp_b);
            if (exp_b > max_expert_bytes) max_expert_bytes = exp_b;
            slab += exp_b;
        }
        weight_bytes = try std.math.add(usize, weight_bytes, align16(slab));
    }
    return .{ .weight_bytes = weight_bytes, .max_expert_bytes = max_expert_bytes, .max_proj_bytes = max_proj_bytes };
}

/// Validates and totals EXL3 expert weight, descriptor, and scratch bytes for admission.
pub fn bytes(reader: *const Reader, c: *const cfg.Config, rows: usize, p: *cfg.Problem) !usize {
    return bytesBudgeted(reader, c, rows, 0, p);
}

pub fn bytesBudgeted(reader: *const Reader, c: *const cfg.Config, rows: usize, cache_bytes: u64, p: *cfg.Problem) !usize {
    if (c.experts == 0) return 0;
    const m = try measureLayout(reader, c, p);
    const desc_per_layer = align16(try std.math.mul(usize, c.experts * 3, @sizeOf(ExpertDesc)));
    const all_desc = try std.math.mul(usize, c.layers, desc_per_layer);
    const sc = try scratchBytes(c, rows);
    if (cache_bytes == 0 or cache_bytes >= m.weight_bytes) {
        return try std.math.add(usize, try std.math.add(usize, m.weight_bytes, all_desc), sc);
    }
    const min_pool = try std.math.mul(usize, c.experts, m.max_expert_bytes);
    const pool_bytes: usize = @max(min_pool, @as(usize, @intCast(cache_bytes)));
    return try std.math.add(usize, try std.math.add(usize, pool_bytes, all_desc), sc);
}

pub fn Experts(comptime M: type) type {
    return struct {
        const Self = @This();
        const Layer = struct { slab: ?M.Buffer, gate: M.Buffer, up: M.Buffer, down: M.Buffer, nax_cb: u8 };
        const ProjLoc = struct {
            trellis: st.Location,
            su: st.Location,
            sv: st.Location,
            halves: u32,
            codebook: u32,
            su_signs: u32,
            sv_signs: u32,
            tile_k_stride: u64,
            tile_n_stride: u64,
            k_tiles: usize,
            n_tiles: usize,
            tile_b: usize,
            pair_repack: bool,
        };
        const ExpertEntry = struct {
            gate: ProjLoc,
            up: ProjLoc,
            down: ProjLoc,
            slot: i32 = -1,
        };
        const CacheSlot = struct {
            owner: i32 = -1,
            prev: i32 = -1,
            next: i32 = -1,
            pinned: bool = false,
            chunk_idx: u32 = 0,
            chunk_off: usize = 0,
        };
        const LruCache = struct {
            const page_bytes: usize = 16384;
            const max_io_workers: usize = 10;
            const ChunkMap = []align(std.heap.page_size_min) u8;
            chunks: []M.Buffer,
            chunk_maps: []ChunkMap,
            slots: []CacheSlot,
            entries: []ExpertEntry,
            tmp_trellis: []u8,
            tmp_proj_stride: usize,
            slot_bytes: usize,
            chunk_bytes: usize,
            chunk_alloc_bytes: usize,
            total_bytes: u64,
            suspended: bool = false,
            head: i32 = -1,
            tail: i32 = -1,
            used_count: u64 = 0,
            hits: u64 = 0,
            misses: u64 = 0,
            io_ns: u64 = 0,

            fn allocChunk(device: M.Device, alloc_bytes: usize) !struct { map: ChunkMap, buf: M.Buffer } {
                const map = try std.posix.mmap(null, alloc_bytes, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
                errdefer std.posix.munmap(map);
                const buf = try device.bufferNoCopy(map.ptr, map.len, M.ResourceOptions.shared);
                return .{ .map = map, .buf = buf };
            }

            fn moveToHead(c: *LruCache, id: i32) void {
                if (c.head == id) return;
                const s = &c.slots[@intCast(id)];
                if (s.prev >= 0) c.slots[@intCast(s.prev)].next = s.next;
                if (s.next >= 0) c.slots[@intCast(s.next)].prev = s.prev else c.tail = s.prev;
                s.prev = -1;
                s.next = c.head;
                if (c.head >= 0) c.slots[@intCast(c.head)].prev = id else c.tail = id;
                c.head = id;
            }

            fn findVictim(c: *const LruCache) ?i32 {
                var cur = c.tail;
                while (cur >= 0) {
                    if (!c.slots[@intCast(cur)].pinned) return cur;
                    cur = c.slots[@intCast(cur)].prev;
                }
                return null;
            }

            fn projBytes(proj: ProjLoc) usize {
                var off: usize = 0;
                off = align16(off + proj.trellis.len);
                off = align16(off + proj.su.len);
                off = align16(off + proj.sv.len);
                return off;
            }

            inline fn copyPairTile(comptime N: usize, dst: []u8, src: []const u8, k_tiles: usize, n_pairs: usize, src_ks: usize) void {
                var dst_off: usize = 0;
                for (0..n_pairs) |np| {
                    var src_off: usize = np * N;
                    for (0..k_tiles) |_| {
                        @memcpy(dst[dst_off..][0..N], src[src_off..][0..N]);
                        dst_off += N;
                        src_off += src_ks;
                    }
                }
            }

            fn loadProjInto(proj: ProjLoc, dst: []u8, off: *usize, base_gpu: u64, tmp_buf: []u8) !ExpertDesc {
                const toff = off.*;
                const tlen = proj.trellis.len;
                if (proj.pair_repack) {
                    try proj.trellis.readInto(0, tmp_buf[0..tlen]);
                    const pair_b = proj.tile_b * 2;
                    const n_pairs = proj.n_tiles / 2;
                    const src_ks = proj.n_tiles * proj.tile_b;
                    const d_slice = dst[toff..][0..tlen];
                    if (pair_b == 160) {
                        copyPairTile(160, d_slice, tmp_buf, proj.k_tiles, n_pairs, src_ks);
                    } else if (pair_b == 256) {
                        copyPairTile(256, d_slice, tmp_buf, proj.k_tiles, n_pairs, src_ks);
                    } else if (pair_b == 512) {
                        copyPairTile(512, d_slice, tmp_buf, proj.k_tiles, n_pairs, src_ks);
                    } else {
                        var dst_off: usize = 0;
                        for (0..n_pairs) |np| {
                            var src_off: usize = np * pair_b;
                            for (0..proj.k_tiles) |_| {
                                @memcpy(d_slice[dst_off..][0..pair_b], tmp_buf[src_off..][0..pair_b]);
                                dst_off += pair_b;
                                src_off += src_ks;
                            }
                        }
                    }
                } else {
                    try proj.trellis.readInto(0, dst[toff..][0..tlen]);
                }
                off.* = align16(toff + tlen);
                const uoff = off.*;
                try proj.su.readInto(0, dst[uoff..][0..proj.su.len]);
                off.* = align16(uoff + proj.su.len);
                const voff = off.*;
                try proj.sv.readInto(0, dst[voff..][0..proj.sv.len]);
                off.* = align16(voff + proj.sv.len);
                return .{
                    .trellis = base_gpu + toff,
                    .su = base_gpu + uoff,
                    .sv = base_gpu + voff,
                    .tile_k_stride = proj.tile_k_stride,
                    .tile_n_stride = proj.tile_n_stride,
                    .halves = proj.halves,
                    .codebook = proj.codebook,
                    .su_signs = proj.su_signs,
                    .sv_signs = proj.sv_signs,
                    .reserved = @intFromBool(proj.pair_repack),
                };
            }

            fn suspendChunks(c: *LruCache, b: anytype) void {
                if (c.suspended) return;
                for (c.chunks) |buf| {
                    b.release(buf);
                }
                // Wait for idle queue and remove from Metal 4 residency set BEFORE unmapping backing pages.
                if (comptime M.metal4.enabled) M.metal4.purgeDropped();
                for (c.chunk_maps) |map| {
                    std.posix.munmap(map);
                }
                for (c.entries) |*e| e.slot = -1;
                c.used_count = 0;
                c.suspended = true;
            }

            fn resumeChunks(c: *LruCache, device: M.Device, b: anytype) !void {
                if (!c.suspended) return;
                var made: usize = 0;
                errdefer {
                    for (c.chunks[0..made]) |buf| b.release(buf);
                    if (comptime M.metal4.enabled) M.metal4.purgeDropped();
                    for (c.chunk_maps[0..made]) |map| std.posix.munmap(map);
                }
                for (0..c.chunks.len) |ci| {
                    const ch = try allocChunk(device, c.chunk_alloc_bytes);
                    c.chunk_maps[ci] = ch.map;
                    c.chunks[ci] = ch.buf;
                    made += 1;
                }
                for (c.slots, 0..) |*s, si| {
                    s.owner = -1;
                    s.prev = if (si == 0) -1 else @intCast(si - 1);
                    s.next = if (si + 1 == c.slots.len) -1 else @intCast(si + 1);
                    s.pinned = false;
                }
                c.head = 0;
                c.tail = @intCast(c.slots.len - 1);
                c.used_count = 0;
                c.suspended = false;
            }

            fn deinit(c: *LruCache, a: std.mem.Allocator, b: anytype) void {
                if (!c.suspended) c.suspendChunks(b);
                a.free(c.chunks);
                a.free(c.chunk_maps);
                a.free(c.slots);
                a.free(c.entries);
                a.free(c.tmp_trellis);
            }
        };
        const NaxPipes = struct {
            bucket: M.Pipeline,
            route_bucket: M.Pipeline,
            gu: [4][5]M.Pipeline,
            down: [4][5]M.Pipeline,
            gu_fused: ?[4][2]M.Pipeline = null,
            fn load(device: M.Device) ?NaxPipes {
                if (!device.tensorUnits()) return null;
                const lib = M.Library.fromSourceNoLog(device, nax_source, M.CompileOptions.mlx()) catch return null;
                defer lib.deinit();
                const gu_names = [4][5][]const u8{
                    .{ "qwen4_moe_exl3_nax_gu_m1_mcg", "qwen4_moe_exl3_nax_gu_m8_mcg", "qwen4_moe_exl3_nax_gu_m16_mcg", "qwen4_moe_exl3_nax_gu_p32_mcg", "qwen4_moe_exl3_nax_gu_p64_mcg" },
                    .{ "qwen4_moe_exl3_nax_gu_m1_mul1", "qwen4_moe_exl3_nax_gu_m8_mul1", "qwen4_moe_exl3_nax_gu_m16_mul1", "qwen4_moe_exl3_nax_gu_p32_mul1", "qwen4_moe_exl3_nax_gu_p64_mul1" },
                    .{ "qwen4_moe_exl3_nax_gu_m1_mul1_8bpw", "qwen4_moe_exl3_nax_gu_m8_mul1_8bpw", "qwen4_moe_exl3_nax_gu_m16_mul1_8bpw", "qwen4_moe_exl3_nax_gu_p32_mul1_8bpw", "qwen4_moe_exl3_nax_gu_p64_mul1_8bpw" },
                    .{ "qwen4_moe_exl3_nax_gu_m1_mul1_2p5bpw", "qwen4_moe_exl3_nax_gu_m8_mul1_2p5bpw", "qwen4_moe_exl3_nax_gu_m16_mul1_2p5bpw", "qwen4_moe_exl3_nax_gu_p32_mul1_2p5bpw", "qwen4_moe_exl3_nax_gu_p64_mul1_2p5bpw" },
                };
                const dn_names = [4][5][]const u8{
                    .{ "qwen4_moe_exl3_nax_down_m1_mcg", "qwen4_moe_exl3_nax_down_m8_mcg", "qwen4_moe_exl3_nax_down_m16_mcg", "qwen4_moe_exl3_nax_down_p32_mcg", "qwen4_moe_exl3_nax_down_p64_mcg" },
                    .{ "qwen4_moe_exl3_nax_down_m1_mul1", "qwen4_moe_exl3_nax_down_m8_mul1", "qwen4_moe_exl3_nax_down_m16_mul1", "qwen4_moe_exl3_nax_down_p32_mul1", "qwen4_moe_exl3_nax_down_p64_mul1" },
                    .{ "qwen4_moe_exl3_nax_down_m1_mul1_8bpw", "qwen4_moe_exl3_nax_down_m8_mul1_8bpw", "qwen4_moe_exl3_nax_down_m16_mul1_8bpw", "qwen4_moe_exl3_nax_down_p32_mul1_8bpw", "qwen4_moe_exl3_nax_down_p64_mul1_8bpw" },
                    .{ "qwen4_moe_exl3_nax_down_m1_mul1_2p5bpw", "qwen4_moe_exl3_nax_down_m8_mul1_2p5bpw", "qwen4_moe_exl3_nax_down_m16_mul1_2p5bpw", "qwen4_moe_exl3_nax_down_p32_mul1_2p5bpw", "qwen4_moe_exl3_nax_down_p64_mul1_2p5bpw" },
                };
                const gf_names = [4][2][]const u8{
                    .{ "qwen4_moe_exl3_nax_gu_p32_mcg_fused", "qwen4_moe_exl3_nax_gu_p64_mcg_fused" },
                    .{ "qwen4_moe_exl3_nax_gu_p32_mul1_fused", "qwen4_moe_exl3_nax_gu_p64_mul1_fused" },
                    .{ "qwen4_moe_exl3_nax_gu_p32_mul1_8bpw_fused", "qwen4_moe_exl3_nax_gu_p64_mul1_8bpw_fused" },
                    .{ "qwen4_moe_exl3_nax_gu_p32_mul1_2p5bpw_fused", "qwen4_moe_exl3_nax_gu_p64_mul1_2p5bpw_fused" },
                };
                var out: NaxPipes = undefined;
                out.gu_fused = null;
                out.bucket = M.Pipeline.initOptional(device, lib, "qwen4_moe_exl3_bucket", false) catch return null;
                errdefer out.bucket.deinit();
                out.route_bucket = M.Pipeline.initOptional(device, lib, "qwen4_moe_exl3_route_bucket", false) catch return null;
                var loaded: usize = 0;
                errdefer {
                    for (0..loaded) |i| if (i < 20) out.gu[i / 5][i % 5].deinit() else out.down[(i - 20) / 5][(i - 20) % 5].deinit();
                    out.route_bucket.deinit();
                }
                for (0..40) |i| {
                    const name = if (i < 20) gu_names[i / 5][i % 5] else dn_names[(i - 20) / 5][(i - 20) % 5];
                    const pipe = M.Pipeline.initOptional(device, lib, name, false) catch return null;
                    if (i < 20) out.gu[i / 5][i % 5] = pipe else out.down[(i - 20) / 5][(i - 20) % 5] = pipe;
                    loaded += 1;
                    if (pipe.maxThreads() < (if (i < 20 and i % 5 < 3) @as(usize, 256) else 128)) return null;
                }
                if (out.bucket.maxThreads() < 256 or out.route_bucket.maxThreads() < 256) return null;
                var gf: [4][2]M.Pipeline = undefined;
                var lgf: usize = 0;
                for (0..8) |i| {
                    gf[i / 2][i % 2] = M.Pipeline.initOptional(device, lib, gf_names[i / 2][i % 2], false) catch break;
                    lgf += 1;
                    if (gf[i / 2][i % 2].maxThreads() < 128) break;
                } else {
                    out.gu_fused = gf;
                    return out;
                }
                for (0..lgf) |i| gf[i / 2][i % 2].deinit();
                return out;
            }
            fn deinit(n: *NaxPipes) void {
                if (n.gu_fused) |*f| for (0..4) |c| for (0..2) |m| f[c][m].deinit();
                for (0..4) |c| for (0..5) |m| {
                    n.down[c][m].deinit();
                    n.gu[c][m].deinit();
                };
                n.route_bucket.deinit();
                n.bucket.deinit();
            }
        };
        a: std.mem.Allocator,
        route: M.Pipeline,
        rot_gu_in: M.Pipeline,
        route_rot_gu_r1: M.Pipeline,
        gu_matmul: M.Pipeline,
        swiglu_rot_in: M.Pipeline,
        down_matmul: M.Pipeline,
        rot_out_combine: M.Pipeline,
        nax: ?NaxPipes = null,
        scratch: M.Buffer,
        max_rows: usize,
        layers: std.ArrayList(Layer) = .empty,
        lru: ?LruCache = null,

        pub fn isStreaming(s: *const Self) bool {
            return s.lru != null;
        }

        pub fn suspendCache(s: *Self, b: anytype) void {
            if (s.lru) |*c| c.suspendChunks(b);
        }

        pub fn resumeCache(s: *Self, device: M.Device, b: anytype) !void {
            if (s.lru) |*c| try c.resumeChunks(device, b);
        }

        pub fn stats(s: *const Self) LruStats {
            if (s.lru) |c| {
                return .{
                    .slots_used = c.used_count,
                    .slots_total = c.slots.len,
                    .cache_bytes = c.total_bytes,
                    .hits = c.hits,
                    .misses = c.misses,
                    .io_ns = c.io_ns,
                    .resident_all = false,
                };
            }
            return .{ .resident_all = true };
        }

        pub fn useWeightResources(s: *const Self, enc: M.ComputeEncoder, layer: usize) void {
            if (s.lru) |c| {
                for (c.chunks) |cb| enc.useResource(cb, M.ResourceUsage.read);
            } else if (s.layers.items[layer].slab) |slab| {
                enc.useResource(slab, M.ResourceUsage.read);
            }
        }

        pub fn ensureActive(s: *Self, layer: usize, picks_buf: M.Buffer, picks_off: usize, pairs: usize, num_experts: usize) !void {
            const c = if (s.lru) |*v| v else return;
            const picks_ptr: [*]const i32 = @ptrCast(@alignCast(picks_buf.contents() + picks_off));
            var seen: [512]bool = @splat(false);
            var active: [512]u16 = undefined;
            var active_n: usize = 0;
            for (0..pairs) |i| {
                const raw_e = picks_ptr[i];
                if (raw_e < 0) continue;
                const e: usize = @intCast(raw_e);
                if (e >= num_experts or e >= seen.len) continue;
                if (!seen[e]) {
                    seen[e] = true;
                    active[active_n] = @intCast(e);
                    active_n += 1;
                }
            }
            const layer_base = layer * num_experts;
            // Pass 1: pin cache hits so they cannot be evicted while loading misses for this layer.
            for (active[0..active_n]) |e16| {
                const idx = layer_base + e16;
                const slot_id = c.entries[idx].slot;
                if (slot_id >= 0) {
                    c.hits += 1;
                    c.slots[@intCast(slot_id)].pinned = true;
                    c.moveToHead(slot_id);
                }
            }
            // Pass 2a: reserve victim slots for all misses on the main thread (no locking during I/O).
            const l = s.layers.items[layer];
            const dg: [*]ExpertDesc = @ptrCast(@alignCast(l.gate.contents()));
            const du: [*]ExpertDesc = @ptrCast(@alignCast(l.up.contents()));
            const dd: [*]ExpertDesc = @ptrCast(@alignCast(l.down.contents()));
            const MissJob = struct {
                e: usize,
                idx: usize,
                slot_id: i32,
                dst: []u8,
                base_gpu: u64,
                up_off: usize,
                down_off: usize,
            };
            var jobs: [512]MissJob = undefined;
            var job_n: usize = 0;
            for (active[0..active_n]) |e16| {
                const e: usize = e16;
                const idx = layer_base + e;
                if (c.entries[idx].slot >= 0) continue;
                c.misses += 1;
                const victim_id = c.findVictim() orelse return error.Qwen4MemoryBudget;
                const victim = &c.slots[@intCast(victim_id)];
                if (victim.owner >= 0) {
                    c.entries[@intCast(victim.owner)].slot = -1;
                } else {
                    c.used_count += 1;
                }
                const chunk = c.chunks[victim.chunk_idx];
                victim.owner = @intCast(idx);
                victim.pinned = true;
                c.entries[idx].slot = victim_id;
                c.moveToHead(victim_id);
                const entry = &c.entries[idx];
                const up_off = LruCache.projBytes(entry.gate);
                const down_off = up_off + LruCache.projBytes(entry.up);
                jobs[job_n] = .{
                    .e = e,
                    .idx = idx,
                    .slot_id = victim_id,
                    .dst = chunk.contents()[victim.chunk_off..][0..c.slot_bytes],
                    .base_gpu = chunk.gpuAddress() + victim.chunk_off,
                    .up_off = up_off,
                    .down_off = down_off,
                };
                job_n += 1;
            }
            // Pass 2b: stream missed projections from NVMe in parallel (3 independent gate/up/down tasks per expert).
            if (job_n > 0) {
                const t0 = M.clock.seconds();
                const RunCtx = struct {
                    cache: *LruCache,
                    jobs: []const MissJob,
                    dg: [*]ExpertDesc,
                    du: [*]ExpertDesc,
                    dd: [*]ExpertDesc,
                    n_workers: usize,
                    failed: std.atomic.Value(u32) = .init(0),

                    fn runWorker(raw_ctx: ?*anyopaque, worker_id: usize) callconv(.c) void {
                        const ctx: *@This() = @ptrCast(@alignCast(raw_ctx.?));
                        const total = ctx.jobs.len * 3;
                        const nw = ctx.n_workers;
                        const start = (total * worker_id) / nw;
                        const end = (total * (worker_id + 1)) / nw;
                        const tmp_buf = ctx.cache.tmp_trellis[worker_id * ctx.cache.tmp_proj_stride ..][0..ctx.cache.tmp_proj_stride];
                        for (start..end) |task_idx| {
                            const j = ctx.jobs[task_idx / 3];
                            const kind = task_idx % 3;
                            const entry = &ctx.cache.entries[j.idx];
                            if (kind == 0) {
                                var off: usize = 0;
                                ctx.dg[j.e] = LruCache.loadProjInto(entry.gate, j.dst, &off, j.base_gpu, tmp_buf) catch {
                                    ctx.failed.store(1, .release);
                                    return;
                                };
                            } else if (kind == 1) {
                                var off: usize = j.up_off;
                                ctx.du[j.e] = LruCache.loadProjInto(entry.up, j.dst, &off, j.base_gpu, tmp_buf) catch {
                                    ctx.failed.store(1, .release);
                                    return;
                                };
                            } else {
                                var off: usize = j.down_off;
                                ctx.dd[j.e] = LruCache.loadProjInto(entry.down, j.dst, &off, j.base_gpu, tmp_buf) catch {
                                    ctx.failed.store(1, .release);
                                    return;
                                };
                            }
                        }
                    }
                };
                const total_tasks = job_n * 3;
                const use_parallel = (comptime builtin.os.tag.isDarwin()) and total_tasks >= 2;
                const nw: usize = if (use_parallel) @min(LruCache.max_io_workers, total_tasks) else 1;
                var rctx: RunCtx = .{
                    .cache = c,
                    .jobs = jobs[0..job_n],
                    .dg = dg,
                    .du = du,
                    .dd = dd,
                    .n_workers = nw,
                };
                if (use_parallel) {
                    const q = dispatch_get_global_queue(0x21, 0); // QOS_CLASS_USER_INTERACTIVE
                    dispatch_apply_f(nw, q, &rctx, RunCtx.runWorker);
                } else {
                    RunCtx.runWorker(&rctx, 0);
                }
                const dt_s = M.clock.seconds() - t0;
                if (dt_s > 0) c.io_ns += @intFromFloat(dt_s * 1e9);
                if (rctx.failed.load(.acquire) != 0) {
                    for (jobs[0..job_n]) |j| {
                        c.entries[j.idx].slot = -1;
                        c.slots[@intCast(j.slot_id)].owner = -1;
                        c.slots[@intCast(j.slot_id)].pinned = false;
                    }
                    return error.InputOutput;
                }
            }
            // Pass 3: unpin all active experts now that the layer's experts are resident.
            for (active[0..active_n]) |e16| {
                const slot_id = c.entries[layer_base + e16].slot;
                if (slot_id >= 0) c.slots[@intCast(slot_id)].pinned = false;
            }
        }

        pub fn load(a: std.mem.Allocator, reader: *Reader, g: anytype, rows: usize, p: *cfg.Problem) !Self {
            return loadBudgeted(a, reader, g, rows, 0, p);
        }

        pub fn loadBudgeted(a: std.mem.Allocator, reader: *Reader, g: anytype, rows: usize, cache_bytes: u64, p: *cfg.Problem) !Self {
            try moe_quant.geometry(g.c);
            const device = g.backend.device;
            const pool = M.objc.Pool.push();
            defer pool.pop();
            const elib = try M.Library.fromSource(device, source, M.CompileOptions.mlx());
            defer elib.deinit();
            const route = try M.Pipeline.init(device, elib, "qwen4_moe_exl3_route", false);
            errdefer route.deinit();
            const rot_gu_in = try M.Pipeline.init(device, elib, "qwen4_moe_exl3_rot_gu_in", false);
            errdefer rot_gu_in.deinit();
            const route_rot_gu_r1 = try M.Pipeline.init(device, elib, "qwen4_moe_exl3_route_rot_gu_r1", false);
            errdefer route_rot_gu_r1.deinit();
            const gu_matmul = try M.Pipeline.init(device, elib, "qwen4_moe_exl3_gu_matmul", false);
            errdefer gu_matmul.deinit();
            const swiglu_rot_in = try M.Pipeline.init(device, elib, "qwen4_moe_exl3_swiglu_rot_in", false);
            errdefer swiglu_rot_in.deinit();
            const down_matmul = try M.Pipeline.init(device, elib, "qwen4_moe_exl3_down_matmul", false);
            errdefer down_matmul.deinit();
            const rot_out_combine = try M.Pipeline.init(device, elib, "qwen4_moe_exl3_rot_out_combine", false);
            errdefer rot_out_combine.deinit();
            if (route.maxThreads() < 32 or rot_gu_in.maxThreads() < 128 or swiglu_rot_in.maxThreads() < 128 or gu_matmul.simdWidth() != 32 or gu_matmul.maxThreads() < 256 or down_matmul.maxThreads() < 128 or rot_out_combine.maxThreads() < 256) return error.Qwen4RouteThreadLimit;
            const sc_bytes = try scratchBytes(g.c, rows);
            const scratch = try device.buffer(sc_bytes, M.ResourceOptions.private);
            errdefer g.backend.release(scratch);

            var out: Self = .{
                .a = a,
                .route = route,
                .rot_gu_in = rot_gu_in,
                .route_rot_gu_r1 = route_rot_gu_r1,
                .gu_matmul = gu_matmul,
                .swiglu_rot_in = swiglu_rot_in,
                .down_matmul = down_matmul,
                .rot_out_combine = rot_out_combine,
                .nax = NaxPipes.load(device),
                .scratch = scratch,
                .max_rows = rows,
            };
            errdefer if (out.nax) |*n| n.deinit();
            errdefer out.dropLayers(g.backend);
            try out.layers.ensureTotalCapacity(a, g.c.layers);
            const pre = reader.namespace.prefix();
            const layout = try measureLayout(reader, g.c, p);

            if (cache_bytes > 0 and cache_bytes < layout.weight_bytes) {
                // Streaming GPU LRU expert cache: allocate shared Metal chunks and index on-disk locations.
                const slot_bytes = layout.max_expert_bytes;
                const min_slots = g.c.experts;
                const want_slots: usize = @max(min_slots, @as(usize, @intCast(cache_bytes)) / slot_bytes);
                const chunk_target: usize = 32 * 1024 * 1024;
                const slots_per_chunk: usize = @max(@as(usize, 1), chunk_target / slot_bytes);
                const num_chunks: usize = (want_slots + slots_per_chunk - 1) / slots_per_chunk;
                const total_slots = num_chunks * slots_per_chunk;

                const chunks = try a.alloc(M.Buffer, num_chunks);
                errdefer a.free(chunks);
                const chunk_maps = try a.alloc(LruCache.ChunkMap, num_chunks);
                errdefer a.free(chunk_maps);
                var chunks_made: usize = 0;
                errdefer {
                    for (chunks[0..chunks_made]) |cb| g.backend.release(cb);
                    if (comptime M.metal4.enabled) M.metal4.purgeDropped();
                    for (chunk_maps[0..chunks_made]) |cm| std.posix.munmap(cm);
                }
                const chunk_bytes = slots_per_chunk * slot_bytes;
                const chunk_alloc_bytes = std.mem.alignForward(usize, chunk_bytes, LruCache.page_bytes);
                for (0..num_chunks) |ci| {
                    const ch = try LruCache.allocChunk(device, chunk_alloc_bytes);
                    chunk_maps[ci] = ch.map;
                    chunks[ci] = ch.buf;
                    chunks_made += 1;
                }

                const slots = try a.alloc(CacheSlot, total_slots);
                errdefer a.free(slots);
                for (0..total_slots) |si| {
                    slots[si] = .{
                        .owner = -1,
                        .prev = if (si == 0) -1 else @intCast(si - 1),
                        .next = if (si + 1 == total_slots) -1 else @intCast(si + 1),
                        .pinned = false,
                        .chunk_idx = @intCast(si / slots_per_chunk),
                        .chunk_off = (si % slots_per_chunk) * slot_bytes,
                    };
                }

                const entries = try a.alloc(ExpertEntry, g.c.layers * g.c.experts);
                errdefer a.free(entries);
                const tmp_proj_stride = align16(@max(layout.max_proj_bytes, 16));
                const tmp_trellis = try a.alloc(u8, tmp_proj_stride * LruCache.max_io_workers);
                errdefer a.free(tmp_trellis);

                const zero_desc = try a.alloc(ExpertDesc, g.c.experts);
                defer a.free(zero_desc);
                @memset(zero_desc, std.mem.zeroes(ExpertDesc));

                for (0..g.c.layers) |l| {
                    var nax_cb: u8 = 0;
                    var nax_ok = g.c.experts <= 512;
                    for (0..g.c.experts) |e| {
                        var stem: [200]u8 = undefined;
                        var tbuf: [256]u8 = undefined;
                        const entry = &entries[l * g.c.experts + e];
                        entry.slot = -1;
                        const specs = [_]struct { []const u8, usize, usize, *ProjLoc }{
                            .{ "gate_proj", g.c.hidden, g.c.intermediate, &entry.gate },
                            .{ "up_proj", g.c.hidden, g.c.intermediate, &entry.up },
                            .{ "down_proj", g.c.intermediate, g.c.hidden, &entry.down },
                        };
                        for (specs) |spec| {
                            const s = try std.fmt.bufPrint(&stem, "{s}layers.{d}.mlp.experts.{d}.{s}", .{ pre, l, e, spec[0] });
                            const info = try inspectProj(reader.header, s, spec[1], spec[2], p);
                            const loc_t = try reader.locate(try std.fmt.bufPrint(&tbuf, "{s}.trellis", .{s}));
                            const loc_u = try reader.locate(try std.fmt.bufPrint(&tbuf, "{s}.{s}", .{ s, info.su_name }));
                            const loc_v = try reader.locate(try std.fmt.bufPrint(&tbuf, "{s}.{s}", .{ s, info.sv_name }));
                            const k_tiles: usize = spec[1] / 16;
                            const n_tiles: usize = spec[2] / 16;
                            const tile_b: usize = @intCast(info.tile_n_stride);
                            const pair_repack = (n_tiles & 1) == 0;
                            const cb_slot: u8 = if (pair_repack and info.halves == 8 and (info.codebook == 1 or info.codebook == 2))
                                @intCast(info.codebook)
                            else if (pair_repack and info.halves == 16 and info.codebook == 2)
                                3
                            else if (pair_repack and info.halves == 5 and info.codebook == 2)
                                4
                            else
                                0;
                            if (cb_slot == 0 or (nax_cb != 0 and nax_cb != cb_slot)) nax_ok = false else nax_cb = cb_slot;
                            spec[3].* = .{
                                .trellis = loc_t,
                                .su = loc_u,
                                .sv = loc_v,
                                .halves = info.halves,
                                .codebook = info.codebook,
                                .su_signs = info.su_signs,
                                .sv_signs = info.sv_signs,
                                .tile_k_stride = if (pair_repack) @as(u64, tile_b * 2) else info.tile_k_stride,
                                .tile_n_stride = if (pair_repack) @as(u64, k_tiles * tile_b * 2) else info.tile_n_stride,
                                .k_tiles = k_tiles,
                                .n_tiles = n_tiles,
                                .tile_b = tile_b,
                                .pair_repack = pair_repack,
                            };
                        }
                    }
                    const gb = try g.backend.upload(std.mem.sliceAsBytes(zero_desc));
                    errdefer g.backend.release(gb);
                    const ub = try g.backend.upload(std.mem.sliceAsBytes(zero_desc));
                    errdefer g.backend.release(ub);
                    const db = try g.backend.upload(std.mem.sliceAsBytes(zero_desc));
                    out.layers.appendAssumeCapacity(.{ .slab = null, .gate = gb, .up = ub, .down = db, .nax_cb = if (nax_ok) nax_cb else 0 });
                }

                out.lru = .{
                    .chunks = chunks,
                    .chunk_maps = chunk_maps,
                    .slots = slots,
                    .entries = entries,
                    .tmp_trellis = tmp_trellis,
                    .tmp_proj_stride = tmp_proj_stride,
                    .slot_bytes = slot_bytes,
                    .chunk_bytes = chunk_bytes,
                    .chunk_alloc_bytes = chunk_alloc_bytes,
                    .total_bytes = @as(u64, num_chunks) * chunk_alloc_bytes,
                    .head = 0,
                    .tail = @intCast(total_slots - 1),
                };
                return out;
            }

            const dg = try a.alloc(ExpertDesc, g.c.experts);
            const du = try a.alloc(ExpertDesc, g.c.experts);
            const dd = try a.alloc(ExpertDesc, g.c.experts);
            const unmapped = reader.checkpoint.isUnmapped();
            const tmp_read: []u8 = if (unmapped) try a.alloc(u8, @max(layout.max_proj_bytes, 16)) else &.{};
            defer {
                if (unmapped) a.free(tmp_read);
                a.free(dg);
                a.free(du);
                a.free(dd);
            }

            for (0..g.c.layers) |l| {
                var slab_bytes: usize = 0;
                for (0..g.c.experts) |e| {
                    var stem: [200]u8 = undefined;
                    for ([_]struct { []const u8, usize, usize }{ .{ "gate_proj", g.c.hidden, g.c.intermediate }, .{ "up_proj", g.c.hidden, g.c.intermediate }, .{ "down_proj", g.c.intermediate, g.c.hidden } }) |spec| {
                        const s = try std.fmt.bufPrint(&stem, "{s}layers.{d}.mlp.experts.{d}.{s}", .{ pre, l, e, spec[0] });
                        const info = try inspectProj(reader.header, s, spec[1], spec[2], p);
                        slab_bytes += align16(info.trellis.end - info.trellis.begin) + align16(info.su.end - info.su.begin) + align16(info.sv.end - info.sv.begin);
                    }
                }
                const host_slab = try a.alloc(u8, align16(slab_bytes));
                defer a.free(host_slab);
                @memset(host_slab, 0);
                var off: usize = 0;
                var nax_cb: u8 = 0;
                var nax_ok = g.c.experts <= 512;
                for (0..g.c.experts) |e| {
                    var stem: [200]u8 = undefined;
                    var tbuf: [256]u8 = undefined;
                    const targets = [_]struct { []const u8, usize, usize, *ExpertDesc }{
                        .{ "gate_proj", g.c.hidden, g.c.intermediate, &dg[e] },
                        .{ "up_proj", g.c.hidden, g.c.intermediate, &du[e] },
                        .{ "down_proj", g.c.intermediate, g.c.hidden, &dd[e] },
                    };
                    for (targets) |spec| {
                        const s = try std.fmt.bufPrint(&stem, "{s}layers.{d}.mlp.experts.{d}.{s}", .{ pre, l, e, spec[0] });
                        const info = try inspectProj(reader.header, s, spec[1], spec[2], p);
                        const tt_name = try std.fmt.bufPrint(&tbuf, "{s}.trellis", .{s});
                        const tt_bytes: []const u8 = if (unmapped) blk_t: {
                            const loc = try reader.locate(tt_name);
                            try loc.readInto(0, tmp_read[0..loc.len]);
                            break :blk_t tmp_read[0..loc.len];
                        } else (try reader.get(tt_name)).bytes;
                        const toff = off;
                        const k_tiles: usize = spec[1] / 16;
                        const n_tiles: usize = spec[2] / 16;
                        const tile_b: usize = @intCast(info.tile_n_stride);
                        const pair_repack = (n_tiles & 1) == 0;
                        if (pair_repack) {
                            const pair_b = tile_b * 2;
                            const n_pairs = n_tiles / 2;
                            const src_ks = n_tiles * tile_b;
                            const dst_ns = k_tiles * pair_b;
                            for (0..k_tiles) |kt| {
                                const src_row = kt * src_ks;
                                for (0..n_pairs) |np| {
                                    @memcpy(host_slab[toff + np * dst_ns + kt * pair_b ..][0..pair_b], tt_bytes[src_row + np * pair_b ..][0..pair_b]);
                                }
                            }
                        } else {
                            @memcpy(host_slab[toff..][0..tt_bytes.len], tt_bytes);
                        }
                        off = align16(toff + tt_bytes.len);
                        const su_name = try std.fmt.bufPrint(&tbuf, "{s}.{s}", .{ s, info.su_name });
                        const uoff = off;
                        if (unmapped) {
                            const loc = try reader.locate(su_name);
                            try loc.readInto(0, host_slab[uoff..][0..loc.len]);
                            off = align16(uoff + loc.len);
                        } else {
                            const tu = try reader.get(su_name);
                            @memcpy(host_slab[uoff..][0..tu.bytes.len], tu.bytes);
                            off = align16(uoff + tu.bytes.len);
                        }
                        const sv_name = try std.fmt.bufPrint(&tbuf, "{s}.{s}", .{ s, info.sv_name });
                        const voff = off;
                        if (unmapped) {
                            const loc = try reader.locate(sv_name);
                            try loc.readInto(0, host_slab[voff..][0..loc.len]);
                            off = align16(voff + loc.len);
                        } else {
                            const tv = try reader.get(sv_name);
                            @memcpy(host_slab[voff..][0..tv.bytes.len], tv.bytes);
                            off = align16(voff + tv.bytes.len);
                        }
                        const cb_slot: u8 = if (pair_repack and info.halves == 8 and (info.codebook == 1 or info.codebook == 2))
                            @intCast(info.codebook)
                        else if (pair_repack and info.halves == 16 and info.codebook == 2)
                            3
                        else if (pair_repack and info.halves == 5 and info.codebook == 2)
                            4
                        else
                            0;
                        if (cb_slot == 0 or (nax_cb != 0 and nax_cb != cb_slot)) nax_ok = false else nax_cb = cb_slot;
                        spec[3].* = .{ .trellis = toff, .su = uoff, .sv = voff, .tile_k_stride = if (pair_repack) @as(u64, tile_b * 2) else info.tile_k_stride, .tile_n_stride = if (pair_repack) @as(u64, k_tiles * tile_b * 2) else info.tile_n_stride, .halves = info.halves, .codebook = info.codebook, .su_signs = info.su_signs, .sv_signs = info.sv_signs, .reserved = @intFromBool(pair_repack) };
                    }
                }
                const slab = try g.backend.upload(host_slab);
                errdefer g.backend.release(slab);
                const base = slab.gpuAddress();
                for (0..g.c.experts) |e| {
                    inline for (.{ &dg[e], &du[e], &dd[e] }) |d| {
                        d.trellis += base;
                        d.su += base;
                        d.sv += base;
                    }
                }
                const gb = try g.backend.upload(std.mem.sliceAsBytes(dg));
                errdefer g.backend.release(gb);
                const ub = try g.backend.upload(std.mem.sliceAsBytes(du));
                errdefer g.backend.release(ub);
                const db = try g.backend.upload(std.mem.sliceAsBytes(dd));
                out.layers.appendAssumeCapacity(.{ .slab = slab, .gate = gb, .up = ub, .down = db, .nax_cb = if (nax_ok) nax_cb else 0 });
            }
            return out;
        }

        fn dropLayers(s: *Self, b: anytype) void {
            for (s.layers.items) |l| {
                inline for (.{ l.down, l.up, l.gate }) |buf| b.release(buf);
                if (l.slab) |slab| b.release(slab);
            }
            s.layers.deinit(s.a);
            if (s.lru) |*c| {
                c.deinit(s.a, b);
                s.lru = null;
            }
        }

        pub fn deinit(s: *Self, b: anytype) void {
            s.dropLayers(b);
            b.release(s.scratch);
            if (s.nax) |*n| n.deinit();
            inline for (.{ s.rot_out_combine, s.down_matmul, s.swiglu_rot_in, s.gu_matmul, s.route_rot_gu_r1, s.rot_gu_in, s.route }) |p| p.deinit();
        }

        const Offsets = struct { act: usize, xrg: usize, xru: usize, sg: usize, su: usize, sd: usize, buckets: usize, bpairs: usize, p2s: usize, bcount: usize };

        fn scratchOffsets(pairs: usize, hidden: usize, inter: usize) Offsets {
            const act_bytes = align16(pairs * inter * 2);
            const xrg = act_bytes;
            const xru = xrg + align16(pairs * hidden * 2);
            const sg = xru + align16(pairs * hidden * 2);
            const su = sg + align16(pairs * inter * 2);
            const stage1 = align16(pairs * hidden * 2) * 2 + align16(pairs * inter * 2) * 2;
            const stage2 = align16(pairs * hidden * 2);
            const buckets = act_bytes + @max(stage1, stage2);
            const bpairs = buckets + align16(pairs * 16);
            const p2s = bpairs + align16(pairs * 4);
            return .{ .act = 0, .xrg = xrg, .xru = xru, .sg = sg, .su = su, .sd = act_bytes, .buckets = buckets, .bpairs = bpairs, .p2s = p2s, .bcount = p2s + align16(pairs * 4) };
        }

        fn usesSorted(s: *const Self, layer: usize, rows: usize) bool {
            return s.nax != null and s.layers.items[layer].nax_cb != 0 and rows >= 32;
        }

        pub fn canRouteBucket(s: *const Self, g: anytype, layer: usize, rows: usize) bool {
            return s.nax != null and s.layers.items[layer].nax_cb != 0 and rows > 1 and rows <= 16 and g.c.experts <= 256 and g.c.top_k > 0 and g.c.top_k <= 8 and g.c.experts >= g.c.top_k;
        }

        pub fn encodeRouteRotGuR1(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, x: anytype, logits: anytype, picks: anytype, weights: anytype, with_barrier: bool) void {
            const pairs = g.c.top_k;
            const off = scratchOffsets(pairs, g.c.hidden, g.c.intermediate);
            const l = s.layers.items[layer];
            const args: Args = .{ .rows = 1, .hidden = @intCast(g.c.hidden), .num_experts = @intCast(g.c.experts), .top_k = @intCast(g.c.top_k), .moe_inter = @intCast(g.c.intermediate), .has_shared = 1 };
            s.useWeightResources(enc, layer);
            enc.setPipeline(s.route_rot_gu_r1);
            inline for (.{ .{ logits.buffer, logits.offset }, .{ x.buffer, x.offset }, .{ l.gate, 0 }, .{ l.up, 0 }, .{ picks.buffer, picks.offset }, .{ weights.buffer, weights.offset }, .{ s.scratch, off.xrg }, .{ s.scratch, off.xru } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setBytes(std.mem.asBytes(&args), 8);
            enc.dispatchGroups(.{ .width = g.c.hidden / 128, .height = pairs, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
            if (with_barrier) enc.barrier();
        }

        pub fn encodeRouteBucket(s: *const Self, enc: M.ComputeEncoder, g: anytype, rows: usize, logits: anytype, picks: anytype, weights: anytype, with_barrier: bool) void {
            const off = scratchOffsets(rows * g.c.top_k, g.c.hidden, g.c.intermediate);
            const nargs: NaxArgs = .{ .rows = @intCast(rows), .hidden = @intCast(g.c.hidden), .num_experts = @intCast(g.c.experts), .top_k = @intCast(g.c.top_k), .moe_inter = @intCast(g.c.intermediate), .use_buckets = 1 };
            enc.setPipeline(s.nax.?.route_bucket);
            inline for (.{ .{ logits.buffer, logits.offset }, .{ picks.buffer, picks.offset }, .{ weights.buffer, weights.offset }, .{ s.scratch, off.buckets }, .{ s.scratch, off.bpairs }, .{ s.scratch, off.bcount } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setBytes(std.mem.asBytes(&nargs), 6);
            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            if (with_barrier) enc.barrier();
        }

        pub fn encodeRotGuIn(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, x: anytype, picks: anytype, with_barrier: bool) void {
            const pairs = x.rows * g.c.top_k;
            const off = scratchOffsets(pairs, g.c.hidden, g.c.intermediate);
            const l = s.layers.items[layer];
            const sorted = s.usesSorted(layer, x.rows);
            const args: Args = .{ .rows = @intCast(x.rows), .hidden = @intCast(g.c.hidden), .num_experts = @intCast(g.c.experts), .top_k = @intCast(g.c.top_k), .moe_inter = @intCast(g.c.intermediate), .has_shared = if (sorted) 3 else 1 };
            s.useWeightResources(enc, layer);
            enc.setPipeline(s.rot_gu_in);
            inline for (.{ .{ x.buffer, x.offset }, .{ l.gate, 0 }, .{ l.up, 0 }, .{ picks.buffer, picks.offset }, .{ s.scratch, off.xrg }, .{ s.scratch, off.xru } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setBytes(std.mem.asBytes(&args), 6);
            enc.setBuffer(s.scratch, off.bpairs, 7);
            enc.dispatchGroups(.{ .width = (g.c.hidden + 511) / 512, .height = pairs, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            if (with_barrier) enc.barrier();
        }

        pub fn encodeRouteAndPreMatmul(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, x: anytype, logits: anytype, picks: anytype, weights: anytype) void {
            if (x.rows == 1 and g.c.experts <= 256) {
                s.encodeRouteRotGuR1(enc, g, layer, x, logits, picks, weights, true);
                return;
            }
            if (s.canRouteBucket(g, layer, x.rows)) {
                s.encodeRouteBucket(enc, g, x.rows, logits, picks, weights, true);
                s.encodeRotGuIn(enc, g, layer, x, picks, true);
                return;
            }
            s.encodeRoute(enc, g, x.rows, logits, picks, weights, true);
            s.encodePreMatmul(enc, g, layer, x, picks, true);
        }

        pub fn encodeRoute(s: *const Self, enc: M.ComputeEncoder, g: anytype, rows: usize, logits: anytype, picks: anytype, weights: anytype, with_barrier: bool) void {
            const args: Args = .{ .rows = @intCast(rows), .hidden = @intCast(g.c.hidden), .num_experts = @intCast(g.c.experts), .top_k = @intCast(g.c.top_k), .moe_inter = @intCast(g.c.intermediate), .has_shared = 1 };
            enc.setPipeline(s.route);
            inline for (.{ logits, picks, weights }, 0..) |t, i| enc.setBuffer(t.buffer, t.offset, i);
            enc.setBytes(std.mem.asBytes(&args), 3);
            enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            if (with_barrier) enc.barrier();
        }

        pub fn canGuFused(s: *const Self, layer: usize, rows: usize) bool {
            return rows >= 32 and s.nax != null and s.nax.?.gu_fused != null and s.layers.items[layer].nax_cb != 0;
        }
        pub fn encodePreMatmul(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, x: anytype, picks: anytype, with_barrier: bool) void {
            const rows = x.rows;
            const off = scratchOffsets(rows * g.c.top_k, g.c.hidden, g.c.intermediate);
            const l = s.layers.items[layer];
            const fused = s.canGuFused(layer, rows);
            if (s.nax) |nax| if (l.nax_cb != 0 and rows > 1) {
                const nargs: NaxArgs = .{ .rows = @intCast(rows), .hidden = @intCast(g.c.hidden), .num_experts = @intCast(g.c.experts), .top_k = @intCast(g.c.top_k), .moe_inter = @intCast(g.c.intermediate), .use_buckets = 1 };
                enc.setPipeline(nax.bucket);
                inline for (.{ .{ picks.buffer, picks.offset }, .{ s.scratch, off.buckets }, .{ s.scratch, off.bpairs }, .{ s.scratch, off.bcount }, .{ s.scratch, off.p2s } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                enc.setBytes(std.mem.asBytes(&nargs), 5);
                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                if (rows >= 32 and !fused) enc.barrier();
            };
            if (!fused) s.encodeRotGuIn(enc, g, layer, x, picks, false);
            if (with_barrier) enc.barrier();
        }
        pub fn encodeGu(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, x: anytype, picks: anytype, with_barrier: bool) void {
            const rows, const hidden, const inter = .{ x.rows, g.c.hidden, g.c.intermediate };
            const pairs = rows * g.c.top_k;
            const off = scratchOffsets(pairs, hidden, inter);
            const l = s.layers.items[layer];
            const args: Args = .{ .rows = @intCast(rows), .hidden = @intCast(hidden), .num_experts = @intCast(g.c.experts), .top_k = @intCast(g.c.top_k), .moe_inter = @intCast(inter), .has_shared = 1 };
            const nargs: NaxArgs = .{ .rows = @intCast(rows), .hidden = @intCast(hidden), .num_experts = @intCast(g.c.experts), .top_k = @intCast(g.c.top_k), .moe_inter = @intCast(inter), .use_buckets = @intFromBool(rows > 1) };
            if (s.nax != null and l.nax_cb != 0 and !(rows == 1 and l.nax_cb == 4)) {
                const mi: usize = if (rows == 1) 0 else if (rows <= 8) 1 else if (rows < 32) 2 else if (rows < 1024) 3 else 4;
                if (mi >= 3) if (s.nax.?.gu_fused) |gf| {
                    s.useWeightResources(enc, layer);
                    enc.setPipeline(gf[@as(usize, l.nax_cb - 1)][mi - 3]);
                    inline for (.{ .{ x.buffer, x.offset }, .{ l.gate, 0 }, .{ l.up, 0 }, .{ s.scratch, off.buckets }, .{ s.scratch, off.bpairs }, .{ s.scratch, off.bcount }, .{ s.scratch, off.sg }, .{ s.scratch, off.su } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                    enc.setBytes(std.mem.asBytes(&nargs), 8);
                    const bmax: usize = if (mi == 4) 64 else 32;
                    enc.dispatchGroups(.{ .width = (inter + 127) / 128, .height = @min(pairs, g.c.experts + pairs / bmax), .depth = 2 }, .{ .width = 128, .height = 1, .depth = 1 });
                    if (with_barrier) enc.barrier();
                    return;
                };
                enc.setPipeline(s.nax.?.gu[@as(usize, l.nax_cb - 1)][mi]);
                inline for (.{ .{ s.scratch, off.xrg }, .{ s.scratch, off.xru }, .{ l.gate, 0 }, .{ l.up, 0 }, .{ picks.buffer, picks.offset }, .{ s.scratch, off.buckets }, .{ s.scratch, off.bpairs }, .{ s.scratch, off.bcount }, .{ s.scratch, off.sg }, .{ s.scratch, off.su } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                enc.setBytes(std.mem.asBytes(&nargs), 10);
                if (mi >= 3) {
                    const bmax: usize = if (mi == 4) 64 else 32;
                    enc.dispatchGroups(.{ .width = (inter + 127) / 128, .height = @min(pairs, g.c.experts + pairs / bmax), .depth = 2 }, .{ .width = 128, .height = 1, .depth = 1 });
                } else {
                    enc.dispatchGroups(.{ .width = inter / 32, .height = pairs, .depth = 2 }, .{ .width = 256, .height = 1, .depth = 1 });
                }
            } else {
                enc.setPipeline(s.gu_matmul);
                inline for (.{ .{ s.scratch, off.xrg }, .{ s.scratch, off.xru }, .{ l.gate, 0 }, .{ l.up, 0 }, .{ picks.buffer, picks.offset }, .{ s.scratch, off.sg }, .{ s.scratch, off.su } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                enc.setBytes(std.mem.asBytes(&args), 7);
                enc.dispatchGroups(.{ .width = inter / 32, .height = pairs, .depth = 2 }, .{ .width = 256, .height = 1, .depth = 1 });
            }
            if (with_barrier) enc.barrier();
        }

        pub fn encodeSwigluRot(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, rows: usize, picks: anytype, with_barrier: bool) void {
            const hidden, const inter, const pairs = .{ g.c.hidden, g.c.intermediate, rows * g.c.top_k };
            const off = scratchOffsets(pairs, hidden, inter);
            const l = s.layers.items[layer];
            const sorted = s.usesSorted(layer, rows);
            const args: Args = .{ .rows = @intCast(rows), .hidden = @intCast(hidden), .num_experts = @intCast(g.c.experts), .top_k = @intCast(g.c.top_k), .moe_inter = @intCast(inter), .has_shared = if (sorted) 3 else 1 };
            enc.setPipeline(s.swiglu_rot_in);
            inline for (.{ .{ s.scratch, off.sg }, .{ s.scratch, off.su }, .{ l.gate, 0 }, .{ l.up, 0 }, .{ l.down, 0 }, .{ picks.buffer, picks.offset }, .{ s.scratch, off.act } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setBytes(std.mem.asBytes(&args), 7);
            enc.setBuffer(s.scratch, off.bpairs, 8);
            const wg_w: usize = if (rows == 1) (inter + 127) / 128 else (inter + 511) / 512;
            enc.dispatchGroups(.{ .width = wg_w, .height = pairs, .depth = 1 }, .{ .width = if (rows == 1) 32 else 128, .height = 1, .depth = 1 });
            if (with_barrier) enc.barrier();
        }

        pub fn encodeDown(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, rows: usize, picks: anytype, with_barrier: bool) void {
            const hidden, const inter, const pairs = .{ g.c.hidden, g.c.intermediate, rows * g.c.top_k };
            const off = scratchOffsets(pairs, hidden, inter);
            const l = s.layers.items[layer];
            const args: Args = .{ .rows = @intCast(rows), .hidden = @intCast(hidden), .num_experts = @intCast(g.c.experts), .top_k = @intCast(g.c.top_k), .moe_inter = @intCast(inter), .has_shared = 1 };
            const nargs: NaxArgs = .{ .rows = @intCast(rows), .hidden = @intCast(hidden), .num_experts = @intCast(g.c.experts), .top_k = @intCast(g.c.top_k), .moe_inter = @intCast(inter), .use_buckets = @intFromBool(rows > 1) };
            if (s.nax != null and l.nax_cb != 0 and !(rows == 1 and l.nax_cb == 4)) {
                const mi: usize = if (rows == 1) 0 else if (rows <= 8) 1 else if (rows < 32) 2 else if (rows < 1024) 3 else 4;
                enc.setPipeline(s.nax.?.down[@as(usize, l.nax_cb - 1)][mi]);
                inline for (.{ .{ s.scratch, off.act }, .{ l.down, 0 }, .{ picks.buffer, picks.offset }, .{ s.scratch, off.buckets }, .{ s.scratch, off.bpairs }, .{ s.scratch, off.bcount }, .{ s.scratch, off.sd } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                enc.setBytes(std.mem.asBytes(&nargs), 7);
                if (mi >= 3) {
                    const bmax: usize = if (mi == 4) 64 else 32;
                    const max_b = @min(pairs, g.c.experts + pairs / bmax);
                    enc.dispatchGroups(.{ .width = (hidden + 127) / 128, .height = max_b, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                } else {
                    enc.dispatchGroups(.{ .width = hidden / 32, .height = pairs, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                }
            } else {
                enc.setPipeline(s.down_matmul);
                inline for (.{ .{ s.scratch, off.act }, .{ l.down, 0 }, .{ picks.buffer, picks.offset }, .{ s.scratch, off.sd } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
                enc.setBytes(std.mem.asBytes(&args), 4);
                enc.dispatchGroups(.{ .width = hidden / 32, .height = pairs, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            }
            if (with_barrier) enc.barrier();
        }

        pub fn encodeCombine(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, rows: usize, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, y: anytype) void {
            const hidden, const inter, const pairs = .{ g.c.hidden, g.c.intermediate, rows * g.c.top_k };
            const off = scratchOffsets(pairs, hidden, inter);
            const l = s.layers.items[layer];
            const sorted = s.usesSorted(layer, rows);
            const args: Args = .{ .rows = @intCast(rows), .hidden = @intCast(hidden), .num_experts = @intCast(g.c.experts), .top_k = @intCast(g.c.top_k), .moe_inter = @intCast(inter), .has_shared = if (sorted) 3 else 1 };
            enc.setPipeline(s.rot_out_combine);
            inline for (.{ .{ s.scratch, off.sd }, .{ l.down, 0 }, .{ picks.buffer, picks.offset }, .{ weights.buffer, weights.offset }, .{ shared.buffer, shared.offset }, .{ shared_gate.buffer, shared_gate.offset }, .{ y.buffer, y.offset } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
            enc.setBytes(std.mem.asBytes(&args), 7);
            enc.setBuffer(s.scratch, off.p2s, 8);
            enc.dispatchGroups(.{ .width = hidden / 128, .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
        }

        pub fn encodeMatmulsAndCombine(s: *const Self, enc: M.ComputeEncoder, g: anytype, layer: usize, x: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, y: anytype) void {
            s.encodeGu(enc, g, layer, x, picks, true);
            s.encodeSwigluRot(enc, g, layer, x.rows, picks, true);
            s.encodeDown(enc, g, layer, x.rows, picks, true);
            s.encodeCombine(enc, g, layer, x.rows, shared_gate, shared, picks, weights, y);
        }
        pub fn forward(s: *Self, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, _: anytype, _: anytype, y: anytype) !void {
            if (layer >= s.layers.items.len or x.rows == 0 or x.rows > s.max_rows) return error.Qwen4RouterShape;
            _ = try checked(x, x.rows, g.c.hidden, .bf16);
            _ = try checked(logits, x.rows, g.c.experts, .bf16);
            _ = try checked(picks, x.rows, g.c.top_k, .i32);
            _ = try checked(weights, x.rows, g.c.top_k, .bf16);
            if (s.lru != null) {
                const cmd = g.backend.commands orelse return error.Qwen4CommandSessionMissing;
                const enc0 = try cmd.encoder();
                s.encodeRoute(enc0, g, x.rows, logits, picks, weights, true);
                try cmd.submit();
                try cmd.drain();
                try s.ensureActive(layer, picks.buffer, picks.offset, x.rows * g.c.top_k, g.c.experts);
                try cmd.begin();
                const enc1 = try cmd.encoder();
                s.useWeightResources(enc1, layer);
                s.encodePreMatmul(enc1, g, layer, x, picks, true);
                s.encodeMatmulsAndCombine(enc1, g, layer, x, shared_gate, shared, picks, weights, y);
                return;
            }
            const enc = try g.backend.commands.?.encoder();
            s.encodeRouteAndPreMatmul(enc, g, layer, x, logits, picks, weights);
            s.encodeMatmulsAndCombine(enc, g, layer, x, shared_gate, shared, picks, weights, y);
        }
    };
}
