//! Streaming mmap-backed GPU LRU cache and pointer-descriptor helpers for Qwen4 Metal FITQ 2.0 experts.
const std = @import("std");
const builtin = @import("builtin");
const cfg = @import("config.zig");
const core = @import("core");
const st = core.safetensors;
const fq = core.checkpoint.fitq_model.format;
const Reader = @import("reader.zig").Reader;
const v2r = @import("metal_fitq2_reader.zig");
pub const LruStats = @import("metal_exl3_lru.zig").LruStats;

const dispatch_queue_t = ?*anyopaque;
extern "c" fn dispatch_get_global_queue(identifier: isize, flags: usize) dispatch_queue_t;
extern "c" fn dispatch_apply_f(
    iterations: usize,
    queue: dispatch_queue_t,
    context: ?*anyopaque,
    work: *const fn (?*anyopaque, usize) callconv(.c) void,
) void;

pub fn align16(v: usize) usize {
    return std.mem.alignForward(usize, v, 16);
}

/// 64-bit GPU pointer descriptor matching `struct tf_fitq2_ptr_desc` in `fitq2_fast.metal`.
pub const PtrDesc = extern struct {
    payload: u64 = 0,
    s_row: u64 = 0,
    sign_out: u64 = 0,
    n: u32 = 0,
    k: u32 = 0,
    code: u32 = 0,
    rot_out: u32 = 0,
    unit: f32 = 1.0,
    pad: u32 = 0,
};

/// Fast MoE dispatch params matching `struct tf_fitq2_fast_moe_call` in `fitq2_fast.metal`.
pub const FastMoeCall = extern struct {
    tokens: u32,
    topk: u32,
    num_experts: u32,
    k: u32,
    n: u32,
    x_stride: u32,
    y_stride: u32,
    flags: u32 = 0,
};

comptime {
    if (@sizeOf(PtrDesc) != 48) @compileError("FITQ2 PtrDesc ABI size mismatch");
    if (@sizeOf(FastMoeCall) != 32) @compileError("FITQ2 FastMoeCall ABI size mismatch");
}

pub const ExpertLayout = struct {
    weight_bytes: usize = 0,
    max_expert_bytes: usize = 0,
    desc_bytes: usize = 0,
    signs_bytes: usize = 0,
    all_fast_128: bool = false,
};

pub fn measureExpertLayout(r: *const Reader, c: *const cfg.Config) !ExpertLayout {
    if (c.experts == 0) return .{};
    const index = r.checkpoint.fitq orelse return error.MissingFitq;
    const pre = r.namespace.prefix();
    var weight_bytes: usize = 0;
    var max_expert_bytes: usize = 0;
    var all_fast = true;
    for (0..c.layers) |layer| {
        var gu_sign: ?[]const u8 = null;
        var dn_sign: ?[]const u8 = null;
        for (0..c.experts) |id| {
            const g = try v2r.findExpert(index, pre, layer, id, "gate_proj", "gate");
            const u = try v2r.findExpert(index, pre, layer, id, "up_proj", "up");
            const d = try v2r.findExpert(index, pre, layer, id, "down_proj", "down");
            if (id == 0) {
                gu_sign = g.sign_in;
                dn_sign = d.sign_in;
            }
            if (g.rot_in != 128 or g.rot_out != 128 or u.rot_in != 128 or u.rot_out != 128 or
                d.rot_in != 128 or d.rot_out != 128 or
                !v2r.sameOptStr(g.sign_in, gu_sign) or !v2r.sameOptStr(u.sign_in, gu_sign) or
                !v2r.sameOptStr(d.sign_in, dn_sign) or gu_sign == null or dn_sign == null)
            {
                all_fast = false;
            }
            var exp_b: usize = 0;
            inline for (.{ g, u, d }) |rec| {
                exp_b += align16(v2r.partBytesLen(rec, v2r.payloadLogical(rec), v2r.rawPayload(rec)));
                exp_b += align16(v2r.partBytesLen(rec, "s_row", rec.parts.s_row));
                if (rec.rot_out > 1) exp_b += align16(v2r.partBytesLen(rec, "out_signs", rec.parts.out_signs));
            }
            exp_b = try v2r.alignUp(exp_b);
            if (exp_b > max_expert_bytes) max_expert_bytes = exp_b;
            weight_bytes = try std.math.add(usize, weight_bytes, exp_b);
        }
    }
    const per_layer_desc = try v2r.alignUp(try std.math.mul(usize, c.experts, @sizeOf(PtrDesc))) * 3;
    const desc_bytes = try std.math.mul(usize, c.layers, per_layer_desc);
    const signs_per_layer = try v2r.alignUp(((c.hidden + 31) / 32) * 4) + try v2r.alignUp(((c.intermediate + 31) / 32) * 4);
    const signs_bytes = try std.math.mul(usize, c.layers, signs_per_layer);
    return .{
        .weight_bytes = weight_bytes,
        .max_expert_bytes = max_expert_bytes,
        .desc_bytes = desc_bytes,
        .signs_bytes = signs_bytes,
        .all_fast_128 = all_fast,
    };
}

pub const ProjLoc = struct {
    payload: st.Location,
    s_row: st.Location,
    sign_out: st.Location,
    n: u32,
    k: u32,
    code: u32,
    rot_out: u32,
    unit: f32,
};

pub const ExpertEntry = struct {
    gate: ProjLoc,
    up: ProjLoc,
    down: ProjLoc,
    slot: i32 = -1,
};

pub const CacheSlot = struct {
    owner: i32 = -1,
    prev: i32 = -1,
    next: i32 = -1,
    pinned: bool = false,
    chunk_idx: u32 = 0,
    chunk_off: usize = 0,
};

pub fn Cache(comptime M: type) type {
    return struct {
        const Self = @This();
        pub const page_bytes: usize = 16384;
        pub const max_io_workers: usize = 10;
        pub const ChunkMap = []align(std.heap.page_size_min) u8;
        const has_m4 = @hasDecl(M, "metal4") and M.metal4.enabled;
        const has_clock = @hasDecl(M, "clock");

        chunks: []M.Buffer,
        chunk_maps: []ChunkMap,
        slots: []CacheSlot,
        entries: []ExpertEntry,
        slot_bytes: usize,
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
            const map = try std.posix.mmap(
                null,
                alloc_bytes,
                .{ .READ = true, .WRITE = true },
                .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
                -1,
                0,
            );
            errdefer std.posix.munmap(map);
            const buf = try device.bufferNoCopy(map.ptr, map.len, M.ResourceOptions.shared);
            return .{ .map = map, .buf = buf };
        }

        fn makeProjLoc(r: *const Reader, rec: *const fq.Record) !ProjLoc {
            return .{
                .payload = try v2r.locatePart(r, rec, v2r.payloadLogical(rec)),
                .s_row = try v2r.locatePart(r, rec, "s_row"),
                .sign_out = try v2r.locatePart(r, rec, "out_signs"),
                .n = @intCast(rec.shape[0]),
                .k = @intCast(rec.shape[1]),
                .code = try v2r.codeIndex(rec),
                .rot_out = @intCast(rec.rot_out),
                .unit = if (rec.kind == .plain8) 1.0 else rec.unit32(),
            };
        }

        pub fn init(
            a: std.mem.Allocator,
            r: *const Reader,
            g: anytype,
            layout: ExpertLayout,
            cache_bytes: u64,
        ) !Self {
            const device = g.backend.device;
            const c = g.c;
            const index = r.checkpoint.fitq orelse return error.MissingFitq;
            const slot_bytes = layout.max_expert_bytes;
            const want_slots: usize = @max(c.experts, @as(usize, @intCast(cache_bytes)) / slot_bytes);
            const slots_per_chunk: usize = @min(want_slots, @max(@as(usize, 1), (32 * 1024 * 1024) / slot_bytes));
            const num_chunks: usize = (want_slots + slots_per_chunk - 1) / slots_per_chunk;
            const total_slots = num_chunks * slots_per_chunk;

            const chunks = try a.alloc(M.Buffer, num_chunks);
            errdefer a.free(chunks);
            const chunk_maps = try a.alloc(ChunkMap, num_chunks);
            errdefer a.free(chunk_maps);
            var chunks_made: usize = 0;
            errdefer {
                for (chunks[0..chunks_made]) |cb| g.backend.release(cb);
                if (comptime has_m4) M.metal4.purgeDropped();
                for (chunk_maps[0..chunks_made]) |cm| std.posix.munmap(cm);
            }
            const chunk_alloc_bytes = std.mem.alignForward(usize, slots_per_chunk * slot_bytes, page_bytes);
            for (0..num_chunks) |ci| {
                const ch = try allocChunk(device, chunk_alloc_bytes);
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
            const entries = try a.alloc(ExpertEntry, c.layers * c.experts);
            errdefer a.free(entries);
            const pre = r.namespace.prefix();
            for (0..c.layers) |l| {
                for (0..c.experts) |e| {
                    const g_rec = try v2r.findExpert(index, pre, l, e, "gate_proj", "gate");
                    const u_rec = try v2r.findExpert(index, pre, l, e, "up_proj", "up");
                    const d_rec = try v2r.findExpert(index, pre, l, e, "down_proj", "down");
                    entries[l * c.experts + e] = .{
                        .gate = try makeProjLoc(r, g_rec),
                        .up = try makeProjLoc(r, u_rec),
                        .down = try makeProjLoc(r, d_rec),
                        .slot = -1,
                    };
                }
            }
            return .{
                .chunks = chunks,
                .chunk_maps = chunk_maps,
                .slots = slots,
                .entries = entries,
                .slot_bytes = slot_bytes,
                .chunk_alloc_bytes = chunk_alloc_bytes,
                .total_bytes = @as(u64, num_chunks) * chunk_alloc_bytes,
                .head = 0,
                .tail = @intCast(total_slots - 1),
            };
        }

        fn moveToHead(c: *Self, id: i32) void {
            if (c.head == id) return;
            const s = &c.slots[@intCast(id)];
            if (s.prev >= 0) c.slots[@intCast(s.prev)].next = s.next;
            if (s.next >= 0) c.slots[@intCast(s.next)].prev = s.prev else c.tail = s.prev;
            s.prev = -1;
            s.next = c.head;
            if (c.head >= 0) c.slots[@intCast(c.head)].prev = id else c.tail = id;
            c.head = id;
        }

        fn findVictim(c: *const Self) ?i32 {
            var cur = c.tail;
            while (cur >= 0) {
                if (!c.slots[@intCast(cur)].pinned) return cur;
                cur = c.slots[@intCast(cur)].prev;
            }
            return null;
        }

        fn projBytes(proj: ProjLoc) usize {
            return align16(proj.payload.len) + align16(proj.s_row.len) + align16(proj.sign_out.len);
        }

        fn loadProjInto(proj: ProjLoc, dst: []u8, off: *usize, base_gpu: u64) !PtrDesc {
            const p_off = off.*;
            try proj.payload.readInto(0, dst[p_off..][0..proj.payload.len]);
            off.* = align16(p_off + proj.payload.len);
            const s_off = off.*;
            try proj.s_row.readInto(0, dst[s_off..][0..proj.s_row.len]);
            off.* = align16(s_off + proj.s_row.len);
            const o_off = off.*;
            try proj.sign_out.readInto(0, dst[o_off..][0..proj.sign_out.len]);
            off.* = align16(o_off + proj.sign_out.len);
            return .{
                .payload = base_gpu + p_off,
                .s_row = base_gpu + s_off,
                .sign_out = base_gpu + o_off,
                .n = proj.n,
                .k = proj.k,
                .code = proj.code,
                .rot_out = proj.rot_out,
                .unit = proj.unit,
                .pad = 0,
            };
        }

        pub fn ensureActive(
            c: *Self,
            layer: usize,
            gate_buf: M.Buffer,
            up_buf: M.Buffer,
            down_buf: M.Buffer,
            picks_buf: M.Buffer,
            picks_off: usize,
            pairs: usize,
            num_experts: usize,
        ) !void {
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
            for (active[0..active_n]) |e16| {
                const slot_id = c.entries[layer_base + e16].slot;
                if (slot_id >= 0) {
                    c.hits += 1;
                    c.slots[@intCast(slot_id)].pinned = true;
                    c.moveToHead(slot_id);
                }
            }
            const dg: [*]PtrDesc = @ptrCast(@alignCast(gate_buf.contents()));
            const du: [*]PtrDesc = @ptrCast(@alignCast(up_buf.contents()));
            const dd: [*]PtrDesc = @ptrCast(@alignCast(down_buf.contents()));
            const MissJob = struct { e: usize, idx: usize, slot_id: i32, dst: []u8, base_gpu: u64, up_off: usize, down_off: usize };
            var jobs: [512]MissJob = undefined;
            var job_n: usize = 0;
            for (active[0..active_n]) |e16| {
                const e: usize = e16;
                const idx = layer_base + e;
                if (c.entries[idx].slot >= 0) continue;
                c.misses += 1;
                const victim_id = c.findVictim() orelse return error.Qwen4MemoryBudget;
                const victim = &c.slots[@intCast(victim_id)];
                if (victim.owner >= 0) c.entries[@intCast(victim.owner)].slot = -1 else c.used_count += 1;
                const chunk = c.chunks[victim.chunk_idx];
                victim.owner = @intCast(idx);
                victim.pinned = true;
                c.entries[idx].slot = victim_id;
                c.moveToHead(victim_id);
                const entry = &c.entries[idx];
                const up_off = projBytes(entry.gate);
                jobs[job_n] = .{
                    .e = e,
                    .idx = idx,
                    .slot_id = victim_id,
                    .dst = chunk.contents()[victim.chunk_off..][0..c.slot_bytes],
                    .base_gpu = chunk.gpuAddress() + victim.chunk_off,
                    .up_off = up_off,
                    .down_off = up_off + projBytes(entry.up),
                };
                job_n += 1;
            }
            if (job_n > 0) {
                const t0: f64 = if (comptime has_clock) M.clock.seconds() else 0;
                const RunCtx = struct {
                    cache: *Self,
                    jobs: []const MissJob,
                    dg: [*]PtrDesc,
                    du: [*]PtrDesc,
                    dd: [*]PtrDesc,
                    n_workers: usize,
                    failed: std.atomic.Value(u32) = .init(0),
                    fn runWorker(raw_ctx: ?*anyopaque, worker_id: usize) callconv(.c) void {
                        const ctx: *@This() = @ptrCast(@alignCast(raw_ctx.?));
                        const total = ctx.jobs.len * 3;
                        const start = (total * worker_id) / ctx.n_workers;
                        const end = (total * (worker_id + 1)) / ctx.n_workers;
                        for (start..end) |task_idx| {
                            const j = ctx.jobs[task_idx / 3];
                            const kind = task_idx % 3;
                            const entry = &ctx.cache.entries[j.idx];
                            if (kind == 0) {
                                var off: usize = 0;
                                ctx.dg[j.e] = loadProjInto(entry.gate, j.dst, &off, j.base_gpu) catch {
                                    ctx.failed.store(1, .release);
                                    return;
                                };
                            } else if (kind == 1) {
                                var off: usize = j.up_off;
                                ctx.du[j.e] = loadProjInto(entry.up, j.dst, &off, j.base_gpu) catch {
                                    ctx.failed.store(1, .release);
                                    return;
                                };
                            } else {
                                var off: usize = j.down_off;
                                ctx.dd[j.e] = loadProjInto(entry.down, j.dst, &off, j.base_gpu) catch {
                                    ctx.failed.store(1, .release);
                                    return;
                                };
                            }
                        }
                    }
                };
                const total_tasks = job_n * 3;
                const nw: usize = if (comptime builtin.os.tag.isDarwin()) (if (total_tasks >= 2) @min(max_io_workers, total_tasks) else 1) else 1;
                var rctx: RunCtx = .{ .cache = c, .jobs = jobs[0..job_n], .dg = dg, .du = du, .dd = dd, .n_workers = nw };
                if (comptime builtin.os.tag.isDarwin()) {
                    if (nw >= 2) {
                        dispatch_apply_f(nw, dispatch_get_global_queue(0x21, 0), &rctx, RunCtx.runWorker);
                    } else {
                        RunCtx.runWorker(&rctx, 0);
                    }
                } else {
                    RunCtx.runWorker(&rctx, 0);
                }
                if (comptime has_clock) {
                    const dt_s = M.clock.seconds() - t0;
                    if (dt_s > 0) c.io_ns += @intFromFloat(dt_s * 1e9);
                }
                if (rctx.failed.load(.acquire) != 0) {
                    for (jobs[0..job_n]) |j| {
                        c.entries[j.idx].slot = -1;
                        c.slots[@intCast(j.slot_id)].owner = -1;
                        c.slots[@intCast(j.slot_id)].pinned = false;
                    }
                    return error.InputOutput;
                }
            }
            for (active[0..active_n]) |e16| {
                const slot_id = c.entries[layer_base + e16].slot;
                if (slot_id >= 0) c.slots[@intCast(slot_id)].pinned = false;
            }
        }

        pub fn stats(c: *const Self) LruStats {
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

        pub fn suspendChunks(c: *Self, b: anytype) void {
            if (c.suspended) return;
            for (c.chunks) |buf| b.release(buf);
            if (comptime has_m4) M.metal4.purgeDropped();
            for (c.chunk_maps) |map| std.posix.munmap(map);
            for (c.entries) |*e| e.slot = -1;
            c.used_count = 0;
            c.suspended = true;
        }

        pub fn resumeChunks(c: *Self, device: M.Device, b: anytype) !void {
            if (!c.suspended) return;
            var made: usize = 0;
            errdefer {
                for (c.chunks[0..made]) |buf| b.release(buf);
                if (comptime has_m4) M.metal4.purgeDropped();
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

        pub fn deinit(c: *Self, a: std.mem.Allocator, b: anytype) void {
            if (!c.suspended) c.suspendChunks(b);
            a.free(c.chunks);
            a.free(c.chunk_maps);
            a.free(c.slots);
            a.free(c.entries);
        }
    };
}
