//! FITQ 2.0 Metal Qwen4 weight uploader, fast K-split dense/MoE kernels, and streaming GPU LRU cache.
const std = @import("std");
const cfg = @import("config.zig");
const core = @import("core");
const fq = core.checkpoint.fitq_model.format;
const Reader = @import("reader.zig").Reader;
const routing = @import("metal_experts.zig");
const v2r = @import("metal_fitq2_reader.zig");
const lru_mod = @import("metal_fitq2_lru.zig");

pub const openReader = v2r.openReader;
pub const measureSizing = v2r.measureSizing;
pub const Sizing = v2r.Sizing;
pub const LruStats = lru_mod.LruStats;

const kernel_source = @embedFile("../../../kernels/metal/core/fitq2_kernels.metal");
const fast_source = @embedFile("../../../kernels/metal/core/fitq2_fast.metal");

pub fn Weights(comptime M: type) type {
    const plan = M.fitq2_plan;
    const PtrDesc = lru_mod.PtrDesc;
    const FastMoeCall = lru_mod.FastMoeCall;
    const LruCache = lru_mod.Cache(M);
    const has_gpu_addr = @hasDecl(M.Buffer, "gpuAddress");
    comptime {
        if (@sizeOf(plan.Desc) != v2r.desc_size) @compileError("fitq2_plan.Desc ABI size mismatch");
    }
    return struct {
        const Self = @This();
        const FastPipes = struct {
            rot_in_128: M.Pipeline,
            dense_128_r1: M.Pipeline,
            dense_128_batch: M.Pipeline,
            dense_gu_128_r1: M.Pipeline,
            moe_gu_128: M.Pipeline,
            moe_down_128: M.Pipeline,
            fn deinit(f: FastPipes) void {
                f.moe_down_128.deinit();
                f.moe_gu_128.deinit();
                f.dense_gu_128_r1.deinit();
                f.dense_128_batch.deinit();
                f.dense_128_r1.deinit();
                f.rot_in_128.deinit();
            }
        };
        const DenseMeta = struct {
            desc_inline: plan.Desc,
            desc_prerot: plan.Desc,
            n: u32,
            k: u32,
            rot_in: u32,
            rot_out: u32,
            sign_in_off: u64,
        };
        const LayerInfo = struct {
            buf: ?M.Buffer,
            signs_buf: ?M.Buffer = null,
            gate_descs: ?M.Buffer = null,
            up_descs: ?M.Buffer = null,
            down_descs: ?M.Buffer = null,
            fused_gu: bool,
            fast_moe: bool = false,
            gu_rot_in: u32,
            gu_rot_out: u32,
            gu_sign_in_off: u64,
            down_sign_in_off: u64 = 0,
            down_rot_out: u32,
        };

        a: std.mem.Allocator,
        dequant_pipe: M.Pipeline,
        rot_in_pipe: M.Pipeline,
        dense_pipe: M.Pipeline,
        moe_pipe: M.Pipeline,
        moe_gu_swiglu_pipe: M.Pipeline,
        moe_mix_pipe: M.Pipeline,
        route_pipe: ?M.Pipeline = null,
        fast: ?FastPipes = null,
        use_fast: bool = true,
        dense_buf: M.Buffer,
        dense_descs: M.Buffer,
        dense_names: std.StringHashMapUnmanaged(u32) = .empty,
        dense_meta: []DenseMeta = &.{},
        layers: []LayerInfo = &.{},
        lru: ?LruCache = null,
        scratch: M.Buffer,
        acts_rot: ?M.Buffer = null,
        max_rows: usize,
        x_rot_off: usize,
        x_rot_bytes: usize,
        acts_off: usize,
        down_off: usize,
        gate_off: usize,
        up_off: usize,

        fn actsRotBytes(c: *const cfg.Config, rows: usize) !usize {
            if (c.experts == 0) return 0;
            const slots = try std.math.mul(usize, @max(rows, 1), c.top_k);
            return v2r.alignUp(try std.math.mul(usize, try std.math.mul(usize, slots, c.intermediate), @sizeOf(f32)));
        }

        pub fn nonExpertBytes(a: std.mem.Allocator, r: *const Reader, c: *const cfg.Config, rows: usize) !usize {
            const sz = try measureSizing(a, r, c, rows);
            const ar = try actsRotBytes(c, rows);
            const lay = try lru_mod.measureExpertLayout(r, c);
            var sum = try std.math.add(usize, sz.dense_buf, sz.dense_descs);
            sum = try std.math.add(usize, sum, sz.scratch_bytes);
            sum = try std.math.add(usize, sum, ar);
            sum = try std.math.add(usize, sum, lay.desc_bytes);
            return std.math.add(usize, sum, lay.signs_bytes);
        }

        pub fn bytes(a: std.mem.Allocator, r: *const Reader, c: *const cfg.Config, rows: usize) !usize {
            return bytesBudgeted(a, r, c, rows, 0);
        }

        pub fn bytesBudgeted(a: std.mem.Allocator, r: *const Reader, c: *const cfg.Config, rows: usize, cache_bytes: u64) !usize {
            const sz = try measureSizing(a, r, c, rows);
            const ar = try actsRotBytes(c, rows);
            const lay = try lru_mod.measureExpertLayout(r, c);
            if (c.experts == 0 or cache_bytes == 0 or cache_bytes >= lay.weight_bytes or !lay.all_fast_128) {
                var tot = try std.math.add(usize, sz.total, ar);
                tot = try std.math.add(usize, tot, lay.desc_bytes);
                return std.math.add(usize, tot, lay.signs_bytes);
            }
            const ne = try nonExpertBytes(a, r, c, rows);
            const min_pool = try std.math.mul(usize, c.experts, lay.max_expert_bytes);
            const pool_bytes: usize = @max(min_pool, @as(usize, @intCast(cache_bytes)));
            return std.math.add(usize, ne, pool_bytes);
        }

        fn putPart(r: *const Reader, dst: []u8, pos: *usize, rec: *const fq.Record, logical: []const u8, mapped: []const u8) !u64 {
            const n = v2r.partBytesLen(rec, logical, mapped);
            const off = try v2r.alignUp(pos.*);
            try v2r.readPartInto(r, rec, logical, mapped, dst[off..][0..n]);
            pos.* = off + n;
            return @intCast(off);
        }

        fn buildDesc(r: *const Reader, index: fq.Index, a: std.mem.Allocator, seen: *std.StringHashMapUnmanaged(u64), dst: []u8, pos: *usize, rec: *const fq.Record, flags: u32) !plan.Desc {
            const payload_off = try putPart(r, dst, pos, rec, v2r.payloadLogical(rec), v2r.rawPayload(rec));
            const s_row_off = try putPart(r, dst, pos, rec, "s_row", rec.parts.s_row);
            const sign_out_off: u64 = if (rec.rot_out > 1) try putPart(r, dst, pos, rec, "out_signs", rec.parts.out_signs) else 0;
            const sign_in_off: u64 = if (rec.rot_in > 1) blk: {
                const sname = rec.sign_in.?;
                if (seen.get(sname)) |existing| break :blk existing;
                const sr = index.find(sname) orelse return error.FitqMissingPart;
                const off = try putPart(r, dst, pos, sr, "bits", sr.parts.bits);
                try seen.put(a, sname, off);
                break :blk off;
            } else 0;
            const desc: plan.Desc = .{
                .payload_off = payload_off,
                .s_row_off = s_row_off,
                .sign_in_off = sign_in_off,
                .sign_out_off = sign_out_off,
                .n = @intCast(rec.shape[0]),
                .k = @intCast(rec.shape[1]),
                .code = try v2r.codeIndex(rec),
                .rot_in = @intCast(rec.rot_in),
                .rot_out = @intCast(rec.rot_out),
                .unit = if (rec.kind == .plain8) 1.0 else rec.unit32(),
                .flags = flags,
                .pad = 0,
            };
            _ = try plan.validateDesc(desc, dst.len);
            return desc;
        }

        fn loadFastPipes(device: M.Device) ?FastPipes {
            if (comptime !has_gpu_addr) return null;
            const flib = M.Library.fromSource(device, fast_source, .{ .language = M.types.languageVersion(3, 2) }) catch return null;
            defer flib.deinit();
            const rot_in = M.Pipeline.init(device, flib, "tf_metal_fitq2_rot_in_128_fast", false) catch return null;
            errdefer rot_in.deinit();
            const d_r1 = M.Pipeline.init(device, flib, "tf_metal_fitq2_dense_128_r1", false) catch return null;
            errdefer d_r1.deinit();
            const d_ba = M.Pipeline.init(device, flib, "tf_metal_fitq2_dense_128_batch", false) catch return null;
            errdefer d_ba.deinit();
            const d_gu = M.Pipeline.init(device, flib, "tf_metal_fitq2_dense_gu_128_r1", false) catch return null;
            errdefer d_gu.deinit();
            const m_gu = M.Pipeline.init(device, flib, "tf_metal_fitq2_moe_gu_128_fast", false) catch return null;
            errdefer m_gu.deinit();
            const m_dn = M.Pipeline.init(device, flib, "tf_metal_fitq2_moe_down_128_fast", false) catch return null;
            errdefer m_dn.deinit();
            if (rot_in.maxThreads() < 128 or d_r1.maxThreads() < 512 or d_ba.maxThreads() < 256 or
                d_gu.maxThreads() < 512 or m_gu.maxThreads() < 512 or m_dn.maxThreads() < 256)
            {
                m_dn.deinit();
                m_gu.deinit();
                d_gu.deinit();
                d_ba.deinit();
                d_r1.deinit();
                rot_in.deinit();
                return null;
            }
            return .{ .rot_in_128 = rot_in, .dense_128_r1 = d_r1, .dense_128_batch = d_ba, .dense_gu_128_r1 = d_gu, .moe_gu_128 = m_gu, .moe_down_128 = m_dn };
        }

        fn loadStreamingLayer(r: *const Reader, index: fq.Index, pre: []const u8, c: *const cfg.Config, device: M.Device, layer: usize) !LayerInfo {
            const g0 = try v2r.findExpert(index, pre, layer, 0, "gate_proj", "gate");
            const d0 = try v2r.findExpert(index, pre, layer, 0, "down_proj", "down");
            const gu_sr = index.find(g0.sign_in.?) orelse return error.FitqMissingPart;
            const dn_sr = index.find(d0.sign_in.?) orelse return error.FitqMissingPart;
            const gu_len = v2r.partBytesLen(gu_sr, "bits", gu_sr.parts.bits);
            const dn_len = v2r.partBytesLen(dn_sr, "bits", dn_sr.parts.bits);
            const dn_off = try v2r.alignUp(gu_len);
            const sb_len = try v2r.alignUp(dn_off + dn_len);
            const signs_buf = try device.buffer(sb_len, M.ResourceOptions.shared);
            errdefer signs_buf.deinit();
            const sraw = signs_buf.contents()[0..sb_len];
            @memset(sraw, 0);
            try v2r.readPartInto(r, gu_sr, "bits", gu_sr.parts.bits, sraw[0..gu_len]);
            try v2r.readPartInto(r, dn_sr, "bits", dn_sr.parts.bits, sraw[dn_off..][0..dn_len]);
            const db_len = try v2r.alignUp(try std.math.mul(usize, c.experts, @sizeOf(PtrDesc)));
            const g_buf = try device.buffer(db_len, M.ResourceOptions.shared);
            errdefer g_buf.deinit();
            @memset(g_buf.contents()[0..db_len], 0);
            const u_buf = try device.buffer(db_len, M.ResourceOptions.shared);
            errdefer u_buf.deinit();
            @memset(u_buf.contents()[0..db_len], 0);
            const d_buf = try device.buffer(db_len, M.ResourceOptions.shared);
            errdefer d_buf.deinit();
            @memset(d_buf.contents()[0..db_len], 0);
            return .{
                .buf = null,
                .signs_buf = signs_buf,
                .gate_descs = g_buf,
                .up_descs = u_buf,
                .down_descs = d_buf,
                .fused_gu = true,
                .fast_moe = true,
                .gu_rot_in = 128,
                .gu_rot_out = 128,
                .gu_sign_in_off = 0,
                .down_sign_in_off = dn_off,
                .down_rot_out = 128,
            };
        }

        fn loadResidentLayer(a: std.mem.Allocator, r: *const Reader, index: fq.Index, pre: []const u8, c: *const cfg.Config, device: M.Device, layer: usize, max_rows: usize, make_fast: bool) !LayerInfo {
            const e_cnt = c.experts;
            const desc_bytes = try std.math.mul(usize, try std.math.mul(usize, 3, e_cnt), v2r.desc_size);
            var size_signs: std.StringHashMapUnmanaged(void) = .empty;
            defer size_signs.deinit(a);
            var total_pos = try v2r.alignUp(desc_bytes);
            var gu_rot_in: usize = 0;
            var gu_rot_out: usize = 0;
            var gu_sign: ?[]const u8 = null;
            var dn_sign: ?[]const u8 = null;
            var fused = true;
            var fast_ok = make_fast;
            var down_rot_out: usize = 0;
            const recs = try a.alloc(*const fq.Record, 3 * e_cnt);
            defer a.free(recs);
            for (0..e_cnt) |id| {
                const g = try v2r.findExpert(index, pre, layer, id, "gate_proj", "gate");
                const u = try v2r.findExpert(index, pre, layer, id, "up_proj", "up");
                const d = try v2r.findExpert(index, pre, layer, id, "down_proj", "down");
                try v2r.validateRecordV2(index, g, c.intermediate, c.hidden);
                try v2r.validateRecordV2(index, u, c.intermediate, c.hidden);
                try v2r.validateRecordV2(index, d, c.hidden, c.intermediate);
                if (id == 0) {
                    gu_rot_in = g.rot_in;
                    gu_rot_out = g.rot_out;
                    gu_sign = g.sign_in;
                    dn_sign = d.sign_in;
                    down_rot_out = d.rot_out;
                }
                if (g.rot_in != gu_rot_in or u.rot_in != gu_rot_in or g.rot_out != gu_rot_out or u.rot_out != gu_rot_out or
                    !v2r.sameOptStr(g.sign_in, gu_sign) or !v2r.sameOptStr(u.sign_in, gu_sign))
                    fused = false;
                if (g.rot_in != 128 or g.rot_out != 128 or u.rot_in != 128 or u.rot_out != 128 or
                    d.rot_in != 128 or d.rot_out != 128 or !v2r.sameOptStr(d.sign_in, dn_sign) or dn_sign == null or gu_sign == null)
                    fast_ok = false;
                if (g.rot_out != gu_rot_out or u.rot_out != gu_rot_out or d.rot_out != down_rot_out) return error.MixedGeometry;
                recs[id] = g;
                recs[e_cnt + id] = u;
                recs[2 * e_cnt + id] = d;
                try v2r.addRecordBytes(index, a, &size_signs, &total_pos, g);
                try v2r.addRecordBytes(index, a, &size_signs, &total_pos, u);
                try v2r.addRecordBytes(index, a, &size_signs, &total_pos, d);
            }
            if (!fused) fast_ok = false;
            const buf_size = try v2r.alignUp(total_pos);
            const buf = try device.buffer(buf_size, M.ResourceOptions.shared);
            errdefer buf.deinit();
            const raw = buf.contents()[0..buf_size];
            @memset(raw, 0);
            const descs = buf.slice(plan.Desc, 3 * e_cnt);
            var seen: std.StringHashMapUnmanaged(u64) = .empty;
            defer seen.deinit(a);
            var pos = try v2r.alignUp(desc_bytes);
            const gu_flags: u32 = if (fused) plan.flag_input_rotated else 0;
            for (0..e_cnt) |id| {
                descs[id] = try buildDesc(r, index, a, &seen, raw, &pos, recs[id], gu_flags);
                descs[e_cnt + id] = try buildDesc(r, index, a, &seen, raw, &pos, recs[e_cnt + id], gu_flags);
                descs[2 * e_cnt + id] = try buildDesc(r, index, a, &seen, raw, &pos, recs[2 * e_cnt + id], plan.flag_slot_input);
            }
            const mr: u32 = @intCast(@max(max_rows, 1));
            const slots = try std.math.mul(u64, mr, c.top_k);
            const route_b = slots * @sizeOf(u32);
            const act_b = slots * c.intermediate * @sizeOf(u16);
            const dn_b = slots * c.hidden * @sizeOf(u16);
            if (fused) {
                const x_b = @as(u64, mr) * c.hidden * @sizeOf(f32);
                _ = try plan.validateMoeDispatch(descs, .{ .tokens = mr, .topk = @intCast(c.top_k), .num_experts = @intCast(e_cnt), .desc_base = 0, .desc_stride = 1, .up_desc_base = @intCast(e_cnt), .x_stride = @intCast(c.hidden), .y_stride = @intCast(c.intermediate) }, buf_size, x_b, act_b, route_b, null, true);
            } else {
                const x_b = @as(u64, mr) * c.hidden * @sizeOf(u16);
                inline for (.{ 0, e_cnt }) |base| {
                    _ = try plan.validateMoeDispatch(descs, .{ .tokens = mr, .topk = @intCast(c.top_k), .num_experts = @intCast(e_cnt), .desc_base = @intCast(base), .desc_stride = 1, .up_desc_base = 0, .x_stride = @intCast(c.hidden), .y_stride = @intCast(c.intermediate) }, buf_size, x_b, act_b, route_b, null, false);
                }
            }
            _ = try plan.validateMoeDispatch(descs, .{ .tokens = mr, .topk = @intCast(c.top_k), .num_experts = @intCast(e_cnt), .desc_base = @intCast(2 * e_cnt), .desc_stride = 1, .up_desc_base = 0, .x_stride = @intCast(c.intermediate), .y_stride = @intCast(c.hidden) }, buf_size, act_b, dn_b, route_b, null, false);

            var g_buf: ?M.Buffer = null;
            var u_buf: ?M.Buffer = null;
            var d_buf: ?M.Buffer = null;
            errdefer {
                if (d_buf) |b| b.deinit();
                if (u_buf) |b| b.deinit();
                if (g_buf) |b| b.deinit();
            }
            if (comptime has_gpu_addr) if (fast_ok) {
                const db_len = try v2r.alignUp(try std.math.mul(usize, e_cnt, @sizeOf(PtrDesc)));
                g_buf = try device.buffer(db_len, M.ResourceOptions.shared);
                u_buf = try device.buffer(db_len, M.ResourceOptions.shared);
                d_buf = try device.buffer(db_len, M.ResourceOptions.shared);
                const base_gpu = buf.gpuAddress();
                const gs = g_buf.?.slice(PtrDesc, e_cnt);
                const us = u_buf.?.slice(PtrDesc, e_cnt);
                const ds = d_buf.?.slice(PtrDesc, e_cnt);
                for (0..e_cnt) |id| {
                    const gd = descs[id];
                    const ud = descs[e_cnt + id];
                    const dd = descs[2 * e_cnt + id];
                    gs[id] = .{ .payload = base_gpu + gd.payload_off, .s_row = base_gpu + gd.s_row_off, .sign_out = base_gpu + gd.sign_out_off, .n = gd.n, .k = gd.k, .code = gd.code, .rot_out = gd.rot_out, .unit = gd.unit };
                    us[id] = .{ .payload = base_gpu + ud.payload_off, .s_row = base_gpu + ud.s_row_off, .sign_out = base_gpu + ud.sign_out_off, .n = ud.n, .k = ud.k, .code = ud.code, .rot_out = ud.rot_out, .unit = ud.unit };
                    ds[id] = .{ .payload = base_gpu + dd.payload_off, .s_row = base_gpu + dd.s_row_off, .sign_out = base_gpu + dd.sign_out_off, .n = dd.n, .k = dd.k, .code = dd.code, .rot_out = dd.rot_out, .unit = dd.unit };
                }
            };
            return .{
                .buf = buf,
                .gate_descs = g_buf,
                .up_descs = u_buf,
                .down_descs = d_buf,
                .fused_gu = fused,
                .fast_moe = fast_ok and g_buf != null,
                .gu_rot_in = @intCast(gu_rot_in),
                .gu_rot_out = @intCast(gu_rot_out),
                .gu_sign_in_off = if (fused and gu_rot_in > 1) seen.get(gu_sign.?).? else 0,
                .down_sign_in_off = if (fast_ok) seen.get(dn_sign.?).? else 0,
                .down_rot_out = @intCast(down_rot_out),
            };
        }

        pub fn load(a: std.mem.Allocator, r: *Reader, g: anytype, rows: usize, p: *cfg.Problem) !Self {
            return loadBudgeted(a, r, g, rows, 0, p);
        }

        pub fn loadBudgeted(a: std.mem.Allocator, r: *Reader, g: anytype, rows: usize, cache_bytes: u64, _: *cfg.Problem) !Self {
            const c = g.c;
            const device = g.backend.device;
            const index = r.checkpoint.fitq orelse return error.MissingFitq;
            const sz = try measureSizing(a, r, c, rows);
            const lay = try lru_mod.measureExpertLayout(r, c);
            const lib = try M.Library.fromSource(device, kernel_source, .{ .language = M.types.languageVersion(3, 2), .math_functions = .precise });
            defer lib.deinit();
            var pipes: [plan.entries.len]M.Pipeline = undefined;
            var p_ready: usize = 0;
            errdefer for (pipes[0..p_ready]) |pipe| pipe.deinit();
            for (plan.entries, 0..) |entry, i| {
                pipes[i] = try M.Pipeline.init(device, lib, entry.symbol, false);
                p_ready += 1;
                if (pipes[i].maxThreads() < plan.threads) return error.Qwen4RouteThreadLimit;
            }
            const fast = loadFastPipes(device);
            errdefer if (fast) |fp| fp.deinit();

            var route_pipe: ?M.Pipeline = null;
            errdefer if (route_pipe) |rp| rp.deinit();
            if (c.experts > 0) {
                const rlib = try M.Library.fromSource(device, @import("limits_sources.zig").moe_source, M.CompileOptions.mlx());
                defer rlib.deinit();
                const rp = try M.Pipeline.init(device, rlib, "q4_route", false);
                if (rp.maxThreads() < routing.dispatch.routeThreads().width) {
                    rp.deinit();
                    return error.Qwen4RouteThreadLimit;
                }
                route_pipe = rp;
            }
            const dense_buf = try device.buffer(sz.dense_buf, M.ResourceOptions.shared);
            errdefer dense_buf.deinit();
            @memset(dense_buf.contents()[0..sz.dense_buf], 0);
            const dense_descs = try device.buffer(sz.dense_descs, M.ResourceOptions.shared);
            errdefer dense_descs.deinit();
            @memset(dense_descs.contents()[0..sz.dense_descs], 0);
            const scratch = try g.backend.allocate(sz.scratch_bytes);
            errdefer scratch.deinit();
            const ar_bytes = try actsRotBytes(c, rows);
            const acts_rot: ?M.Buffer = if (ar_bytes > 0) try g.backend.allocate(ar_bytes) else null;
            errdefer if (acts_rot) |ar| ar.deinit();

            var dense_names: std.StringHashMapUnmanaged(u32) = .empty;
            errdefer dense_names.deinit(a);
            const dense_meta = try a.alloc(DenseMeta, sz.dense_count);
            errdefer a.free(dense_meta);
            var seen_signs: std.StringHashMapUnmanaged(u64) = .empty;
            defer seen_signs.deinit(a);
            const desc_slice: []plan.Desc = if (sz.dense_count > 0) dense_descs.slice(plan.Desc, 2 * sz.dense_count) else &.{};
            const dense_raw = dense_buf.contents()[0..sz.dense_buf];
            var dense_pos: usize = 0;
            var di: u32 = 0;
            for (index.records) |*rec| {
                if (!v2r.isCoded(rec) or v2r.isExpertName(rec.name) or v2r.isUnreadName(rec.name)) continue;
                const d_in = try buildDesc(r, index, a, &seen_signs, dense_raw, &dense_pos, rec, 0);
                var d_pre = d_in;
                d_pre.flags = plan.flag_input_rotated;
                _ = try plan.validateDesc(d_pre, dense_raw.len);
                desc_slice[2 * di] = d_in;
                desc_slice[2 * di + 1] = d_pre;
                dense_meta[di] = .{ .desc_inline = d_in, .desc_prerot = d_pre, .n = d_in.n, .k = d_in.k, .rot_in = d_in.rot_in, .rot_out = d_in.rot_out, .sign_in_off = d_in.sign_in_off };
                try dense_names.put(a, rec.name, di);
                di += 1;
            }
            const layers: []LayerInfo = if (c.experts > 0) try a.alloc(LayerInfo, c.layers) else &.{};
            errdefer if (layers.len > 0) a.free(layers);
            var l_ready: usize = 0;
            errdefer for (layers[0..l_ready]) |l| dropLayer(l);

            const use_streaming = (comptime has_gpu_addr) and c.experts > 0 and fast != null and lay.all_fast_128 and cache_bytes > 0 and cache_bytes < lay.weight_bytes;
            if (c.experts > 0 and cache_bytes > 0 and cache_bytes < lay.weight_bytes and !use_streaming) {
                std.log.warn("fitq2: streaming LRU requested ({d} MiB < {d} MiB experts) but fast_pipes={any} all_fast_128={any}", .{
                    cache_bytes >> 20,
                    lay.weight_bytes >> 20,
                    fast != null,
                    lay.all_fast_128,
                });
                return error.Qwen4MemoryBudget;
            }
            var lru: ?LruCache = null;
            errdefer if (lru) |*lc| lc.deinit(a, g.backend);
            if (use_streaming) {
                lru = try LruCache.init(a, r, g, lay, cache_bytes);
                for (layers, 0..) |*l, i| {
                    l.* = try loadStreamingLayer(r, index, r.namespace.prefix(), c, device, i);
                    l_ready += 1;
                }
            } else {
                for (layers, 0..) |*l, i| {
                    l.* = try loadResidentLayer(a, r, index, r.namespace.prefix(), c, device, i, @max(rows, 1), fast != null);
                    l_ready += 1;
                }
            }
            return .{
                .a = a,
                .dequant_pipe = pipes[0],
                .rot_in_pipe = pipes[1],
                .dense_pipe = pipes[2],
                .moe_pipe = pipes[3],
                .moe_gu_swiglu_pipe = pipes[4],
                .moe_mix_pipe = pipes[5],
                .route_pipe = route_pipe,
                .fast = fast,
                .dense_buf = dense_buf,
                .dense_descs = dense_descs,
                .dense_names = dense_names,
                .dense_meta = dense_meta,
                .layers = layers,
                .lru = lru,
                .scratch = scratch,
                .acts_rot = acts_rot,
                .max_rows = @max(rows, 1),
                .x_rot_off = sz.x_rot_off,
                .x_rot_bytes = sz.x_rot_bytes,
                .acts_off = sz.acts_off,
                .down_off = sz.down_off,
                .gate_off = sz.gate_off,
                .up_off = sz.up_off,
            };
        }

        fn dropLayer(l: LayerInfo) void {
            if (l.down_descs) |b| b.deinit();
            if (l.up_descs) |b| b.deinit();
            if (l.gate_descs) |b| b.deinit();
            if (l.signs_buf) |b| b.deinit();
            if (l.buf) |b| b.deinit();
        }

        pub fn isStreaming(s: *const Self) bool {
            return s.lru != null;
        }

        pub fn canFastMoe(s: *const Self, layer: usize, rows: usize) bool {
            return s.use_fast and s.fast != null and s.acts_rot != null and layer < s.layers.len and rows > 0 and rows <= s.max_rows and s.layers[layer].fast_moe;
        }

        pub fn suspendCache(s: *Self, b: anytype) void {
            if (s.lru) |*c| c.suspendChunks(b);
        }

        pub fn resumeCache(s: *Self, device: M.Device, b: anytype) !void {
            if (s.lru) |*c| try c.resumeChunks(device, b);
        }

        pub fn stats(s: *const Self) LruStats {
            return if (s.lru) |*c| c.stats() else .{};
        }

        pub fn deinit(s: *Self, b: anytype) void {
            if (s.lru) |*c| {
                c.deinit(s.a, b);
                s.lru = null;
            }
            for (s.layers) |l| dropLayer(l);
            if (s.layers.len > 0) s.a.free(s.layers);
            if (s.dense_meta.len > 0) s.a.free(s.dense_meta);
            s.dense_names.deinit(s.a);
            if (s.acts_rot) |ar| ar.deinit();
            s.scratch.deinit();
            s.dense_descs.deinit();
            s.dense_buf.deinit();
            if (s.route_pipe) |rp| rp.deinit();
            if (s.fast) |fp| fp.deinit();
            s.moe_mix_pipe.deinit();
            s.moe_gu_swiglu_pipe.deinit();
            s.moe_pipe.deinit();
            s.dense_pipe.deinit();
            s.rot_in_pipe.deinit();
            s.dequant_pipe.deinit();
        }

        fn encodeDenseFast(s: *Self, enc: M.ComputeEncoder, fp: FastPipes, idx: u32, meta: DenseMeta, rows: usize, y_buf: M.Buffer, y_off: usize, y_stride: usize) void {
            const call: plan.Call = .{ .tokens = @intCast(rows), .topk = 1, .num_experts = 1, .desc_base = 2 * idx + 1, .desc_stride = 1, .up_desc_base = 0, .x_stride = meta.k, .y_stride = @intCast(y_stride) };
            if (rows == 1) {
                enc.setPipeline(fp.dense_128_r1);
                enc.setBuffer(s.dense_buf, 0, 0);
                enc.setBuffer(s.dense_descs, 0, 1);
                enc.setBuffer(s.scratch, s.x_rot_off, 2);
                enc.setBuffer(y_buf, y_off, 3);
                enc.setBytes(std.mem.asBytes(&call), 4);
                enc.dispatchGroups(.{ .width = meta.n / 128, .height = 1, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
            } else {
                enc.setPipeline(fp.dense_128_batch);
                enc.setBuffer(s.dense_buf, 0, 0);
                enc.setBuffer(s.dense_descs, 0, 1);
                enc.setBuffer(s.scratch, s.x_rot_off, 2);
                enc.setBuffer(y_buf, y_off, 3);
                enc.setBytes(std.mem.asBytes(&call), 4);
                enc.dispatchGroups(.{ .width = meta.n / 128, .height = (rows + 7) / 8, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }
        }

        fn encodeRotDense(s: *Self, enc: M.ComputeEncoder, fp: FastPipes, x: anytype, k: u32, sign_in_off: u64) void {
            const rc: plan.RotCall = .{ .tokens = @intCast(x.rows), .k = k, .rot_in = 128, .x_stride = @intCast(x.width) };
            enc.setPipeline(fp.rot_in_128);
            enc.setBuffer(x.buffer, x.offset, 0);
            enc.setBuffer(s.dense_buf, @intCast(sign_in_off), 1);
            enc.setBuffer(s.scratch, s.x_rot_off, 2);
            enc.setBytes(std.mem.asBytes(&rc), 3);
            enc.dispatchGroups(.{ .width = k / 128, .height = x.rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();
        }

        pub fn projectPair(s: *Self, g: anytype, w0: anytype, w1: anytype, x: anytype, y0: anytype, y1: anytype) !bool {
            const fp = if (s.use_fast) (s.fast orelse return false) else return false;
            if (x.rows == 0 or x.rows > s.max_rows) return false;
            const idx0 = s.dense_names.get(w0.fitq_name orelse return false) orelse return false;
            const idx1 = s.dense_names.get(w1.fitq_name orelse return false) orelse return false;
            const m0 = s.dense_meta[idx0];
            const m1 = s.dense_meta[idx1];
            if (m0.rot_in != 128 or m0.rot_out != 128 or m1.rot_in != 128 or m1.rot_out != 128) return false;
            if (m0.k != m1.k or m0.sign_in_off != m1.sign_in_off or x.width != m0.k) return false;
            if (y0.rows != x.rows or y0.width != m0.n or y1.rows != x.rows or y1.width != m1.n) return error.Qwen4ProjectionShape;
            const enc = try g.encoder();
            enc.useResource(s.dense_buf, M.ResourceUsage.read);
            enc.useResource(s.dense_descs, M.ResourceUsage.read);
            s.encodeRotDense(enc, fp, x, m0.k, m0.sign_in_off);
            s.encodeDenseFast(enc, fp, idx0, m0, x.rows, y0.buffer, y0.offset, y0.width);
            s.encodeDenseFast(enc, fp, idx1, m1, x.rows, y1.buffer, y1.offset, y1.width);
            enc.barrier();
            return true;
        }

        pub fn sharedGuSwiglu(s: *Self, g: anytype, gate_m: anytype, up_m: anytype, x: anytype, act: anytype) !bool {
            const fp = if (s.use_fast) (s.fast orelse return false) else return false;
            if (x.rows != 1 or x.rows > s.max_rows) return false;
            const ig = s.dense_names.get(gate_m.fitq_name orelse return false) orelse return false;
            const iu = s.dense_names.get(up_m.fitq_name orelse return false) orelse return false;
            const mg = s.dense_meta[ig];
            const mu = s.dense_meta[iu];
            if (mg.rot_in != 128 or mg.rot_out != 128 or mu.rot_in != 128 or mu.rot_out != 128) return false;
            if (mg.k != mu.k or mg.n != mu.n or mg.sign_in_off != mu.sign_in_off or x.width != mg.k or act.width != mg.n) return false;
            const enc = try g.encoder();
            enc.useResource(s.dense_buf, M.ResourceUsage.read);
            enc.useResource(s.dense_descs, M.ResourceUsage.read);
            s.encodeRotDense(enc, fp, x, mg.k, mg.sign_in_off);
            const call: plan.Call = .{ .tokens = 1, .topk = 1, .num_experts = 1, .desc_base = 2 * ig + 1, .desc_stride = 1, .up_desc_base = 2 * iu + 1, .x_stride = mg.k, .y_stride = mg.n };
            enc.setPipeline(fp.dense_gu_128_r1);
            enc.setBuffer(s.dense_buf, 0, 0);
            enc.setBuffer(s.dense_descs, 0, 1);
            enc.setBuffer(s.scratch, s.x_rot_off, 2);
            enc.setBuffer(act.buffer, act.offset, 3);
            enc.setBytes(std.mem.asBytes(&call), 4);
            enc.dispatchGroups(.{ .width = mg.n / 128, .height = 1, .depth = 1 }, .{ .width = 512, .height = 1, .depth = 1 });
            enc.barrier();
            return true;
        }

        pub fn projectPackedMixed(s: *Self, g: anytype, comptime Bf16: type, matrices: anytype, x: anytype, out: anytype) !bool {
            const fp = if (s.use_fast) (s.fast orelse return false) else return false;
            if (x.rows == 0 or x.rows > s.max_rows) return false;
            var shared_sign: ?u64 = null;
            var total_n: usize = 0;
            for (matrices) |m| {
                if (m.params.k != @as(c_int, @intCast(x.width))) return false;
                if (m.isFitq()) {
                    const idx = s.dense_names.get(m.fitq_name orelse return false) orelse return false;
                    const meta = s.dense_meta[idx];
                    if (meta.rot_in != 128 or meta.rot_out != 128) return false;
                    if (shared_sign) |ss| {
                        if (ss != meta.sign_in_off) return false;
                    } else shared_sign = meta.sign_in_off;
                } else {
                    if (m.exl3_halves != 0 or g.bf16 == null) return false;
                    var mp = m.params;
                    mp.rows = @intCast(x.rows);
                    if (!Bf16.canHandle(mp, x.offset)) return false;
                }
                total_n += @intCast(m.params.n);
            }
            const sign_off = shared_sign orelse return false;
            if (out.rows != x.rows or out.width != total_n) return error.Qwen4ProjectionShape;
            const enc = try g.encoder();
            enc.useResource(s.dense_buf, M.ResourceUsage.read);
            enc.useResource(s.dense_descs, M.ResourceUsage.read);
            s.encodeRotDense(enc, fp, x, @intCast(x.width), sign_off);
            var col: usize = 0;
            for (matrices) |m| {
                if (m.isFitq()) {
                    const idx = s.dense_names.get(m.fitq_name.?).?;
                    s.encodeDenseFast(enc, fp, idx, s.dense_meta[idx], x.rows, out.buffer, out.offset + col * 2, out.width);
                } else {
                    var mp = m.params;
                    mp.rows = @intCast(x.rows);
                    g.bf16.?.encode(enc, mp, x.buffer, x.offset, m.weight, out.buffer, out.offset, out.width, col, false);
                }
                col += @intCast(m.params.n);
            }
            enc.barrier();
            return true;
        }

        pub fn project(s: *Self, g: anytype, w: anytype, x: anytype, y: anytype) !void {
            const name = w.fitq_name orelse return error.MissingTensor;
            const idx = s.dense_names.get(name) orelse return error.MissingTensor;
            const meta = s.dense_meta[idx];
            if (x.rows == 0 or x.width != meta.k or y.rows != x.rows or y.width != meta.n) return error.Qwen4ProjectionShape;
            const enc = try g.encoder();
            enc.useResource(s.dense_buf, M.ResourceUsage.read);
            enc.useResource(s.dense_descs, M.ResourceUsage.read);

            if (s.use_fast) if (s.fast) |fp| if (meta.rot_in == 128 and meta.rot_out == 128 and x.rows <= s.max_rows) {
                s.encodeRotDense(enc, fp, x, meta.k, meta.sign_in_off);
                s.encodeDenseFast(enc, fp, idx, meta, x.rows, y.buffer, y.offset, y.width);
                enc.barrier();
                return;
            };

            const tg = M.Size{ .width = plan.threads, .height = 1, .depth = 1 };
            const use_prerot = meta.rot_in > 1 and x.rows <= s.max_rows;
            if (use_prerot) {
                const rc: plan.RotCall = .{ .tokens = @intCast(x.rows), .k = meta.k, .rot_in = meta.rot_in, .x_stride = @intCast(x.width) };
                const rdisp = try plan.validateRotDispatch(rc, try x.bytes(), s.dense_buf.length() - meta.sign_in_off, s.x_rot_bytes);
                enc.setPipeline(s.rot_in_pipe);
                enc.setBuffer(x.buffer, x.offset, 0);
                enc.setBuffer(s.dense_buf, @intCast(meta.sign_in_off), 1);
                enc.setBuffer(s.scratch, s.x_rot_off, 2);
                enc.setBytes(std.mem.asBytes(&rdisp.call), 3);
                enc.dispatchGroups(.{ .width = rdisp.groups[0], .height = rdisp.groups[1], .depth = rdisp.groups[2] }, tg);
                enc.barrier();
                var call: plan.Call = .{ .tokens = @intCast(x.rows), .topk = 1, .num_experts = 1, .desc_base = 0, .desc_stride = 1, .up_desc_base = 0, .x_stride = meta.k, .y_stride = @intCast(y.width) };
                const ddisp = try plan.validateDenseDispatch(&.{meta.desc_prerot}, call, s.dense_buf.length(), s.x_rot_bytes, try y.bytes());
                call.desc_base = 2 * idx + 1;
                enc.setPipeline(s.dense_pipe);
                enc.setBuffer(s.dense_buf, 0, 0);
                enc.setBuffer(s.dense_descs, 0, 1);
                enc.setBuffer(s.scratch, s.x_rot_off, 2);
                enc.setBuffer(y.buffer, y.offset, 3);
                enc.setBytes(std.mem.asBytes(&call), 4);
                enc.dispatchGroups(.{ .width = ddisp.groups[0], .height = ddisp.groups[1], .depth = ddisp.groups[2] }, tg);
                enc.barrier();
                return;
            }
            var call: plan.Call = .{ .tokens = @intCast(x.rows), .topk = 1, .num_experts = 1, .desc_base = 0, .desc_stride = 1, .up_desc_base = 0, .x_stride = @intCast(x.width), .y_stride = @intCast(y.width) };
            const ddisp = try plan.validateDenseDispatch(&.{meta.desc_inline}, call, s.dense_buf.length(), try x.bytes(), try y.bytes());
            call.desc_base = 2 * idx;
            enc.setPipeline(s.dense_pipe);
            enc.setBuffer(s.dense_buf, 0, 0);
            enc.setBuffer(s.dense_descs, 0, 1);
            enc.setBuffer(x.buffer, x.offset, 2);
            enc.setBuffer(y.buffer, y.offset, 3);
            enc.setBytes(std.mem.asBytes(&call), 4);
            enc.dispatchGroups(.{ .width = ddisp.groups[0], .height = ddisp.groups[1], .depth = ddisp.groups[2] }, tg);
            enc.barrier();
        }

        pub fn encodeRoute(s: *Self, enc: M.ComputeEncoder, g: anytype, rows: usize, logits: anytype, picks: anytype, weights: anytype) !void {
            const c = g.c;
            const route: routing.Route = .{
                .width = @intCast(c.experts),
                .top = @intCast(c.top_k),
                .rows = @intCast(rows),
                .logits = try routing.checked(logits, rows, c.experts, .bf16),
                .picks = try routing.checked(picks, rows, c.top_k, .i32),
                .weights = try routing.checked(weights, rows, c.top_k, .bf16),
            };
            enc.setPipeline(s.route_pipe.?);
            inline for (.{ logits, picks, weights }, 0..) |t, i| enc.setBuffer(t.buffer, t.offset, i);
            enc.setBytes(std.mem.asBytes(&route), 3);
            const rg = routing.dispatch.routeGrid(rows);
            const rt = routing.dispatch.routeThreads();
            enc.dispatchThreads(.{ .width = rg.width, .height = rg.height, .depth = rg.depth }, .{ .width = rt.width, .height = rt.height, .depth = rt.depth });
            enc.barrier();
        }

        pub fn ensureActive(s: *Self, layer: usize, picks_buf: M.Buffer, picks_off: usize, pairs: usize, num_experts: usize) !void {
            const cache = if (s.lru) |*c| c else return;
            const L = s.layers[layer];
            try cache.ensureActive(layer, L.gate_descs.?, L.up_descs.?, L.down_descs.?, picks_buf, picks_off, pairs, num_experts);
        }

        pub fn encodeFastMoe(s: *Self, enc: M.ComputeEncoder, g: anytype, layer: usize, x: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, y: anytype) !void {
            const c = g.c;
            const rows = x.rows;
            const pairs = try std.math.mul(usize, rows, c.top_k);
            const L = s.layers[layer];
            const fp = s.fast.?;
            if (L.buf) |lb| enc.useResource(lb, M.ResourceUsage.read);
            if (s.lru) |*cache| for (cache.chunks) |ch| enc.useResource(ch, M.ResourceUsage.read);
            const sign_buf = L.signs_buf orelse L.buf.?;

            const rc: plan.RotCall = .{ .tokens = @intCast(rows), .k = @intCast(c.hidden), .rot_in = 128, .x_stride = @intCast(c.hidden) };
            enc.setPipeline(fp.rot_in_128);
            enc.setBuffer(x.buffer, x.offset, 0);
            enc.setBuffer(sign_buf, @intCast(L.gu_sign_in_off), 1);
            enc.setBuffer(s.scratch, s.x_rot_off, 2);
            enc.setBytes(std.mem.asBytes(&rc), 3);
            enc.dispatchGroups(.{ .width = c.hidden / 128, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();

            const gu_call: FastMoeCall = .{ .tokens = @intCast(rows), .topk = @intCast(c.top_k), .num_experts = @intCast(c.experts), .k = @intCast(c.hidden), .n = @intCast(c.intermediate), .x_stride = @intCast(c.hidden), .y_stride = @intCast(c.intermediate), .flags = 1 };
            enc.setPipeline(fp.moe_gu_128);
            enc.setBuffer(L.gate_descs.?, 0, 0);
            enc.setBuffer(L.up_descs.?, 0, 1);
            enc.setBuffer(s.scratch, s.x_rot_off, 2);
            enc.setBuffer(s.acts_rot.?, 0, 3);
            enc.setBuffer(picks.buffer, picks.offset, 4);
            enc.setBuffer(sign_buf, @intCast(L.down_sign_in_off), 5);
            enc.setBytes(std.mem.asBytes(&gu_call), 6);
            enc.dispatchGroups(.{ .width = c.intermediate / 128, .height = rows, .depth = c.top_k }, .{ .width = 512, .height = 1, .depth = 1 });
            enc.barrier();

            const dn_call: FastMoeCall = .{ .tokens = @intCast(rows), .topk = @intCast(c.top_k), .num_experts = @intCast(c.experts), .k = @intCast(c.intermediate), .n = @intCast(c.hidden), .x_stride = @intCast(c.intermediate), .y_stride = @intCast(c.hidden), .flags = 0 };
            enc.setPipeline(fp.moe_down_128);
            enc.setBuffer(L.down_descs.?, 0, 0);
            enc.setBuffer(s.acts_rot.?, 0, 1);
            enc.setBuffer(s.scratch, s.down_off, 2);
            enc.setBuffer(picks.buffer, picks.offset, 3);
            enc.setBytes(std.mem.asBytes(&dn_call), 4);
            enc.dispatchGroups(.{ .width = c.hidden / 128, .height = rows, .depth = c.top_k }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            const mix_disp = try plan.validateMixDispatch(.{ .hidden = @intCast(c.hidden), .topk = @intCast(c.top_k), .tokens = @intCast(rows) }, @as(u64, pairs) * c.hidden * @sizeOf(u16), try weights.bytes(), try shared.bytes(), try shared_gate.bytes(), try y.bytes());
            enc.setPipeline(s.moe_mix_pipe);
            enc.setBuffer(s.scratch, s.down_off, 0);
            enc.setBuffer(weights.buffer, weights.offset, 1);
            enc.setBuffer(shared.buffer, shared.offset, 2);
            enc.setBuffer(shared_gate.buffer, shared_gate.offset, 3);
            enc.setBuffer(y.buffer, y.offset, 4);
            enc.setBytes(std.mem.asBytes(&mix_disp.call), 5);
            enc.dispatchGroups(.{ .width = mix_disp.groups[0], .height = mix_disp.groups[1], .depth = mix_disp.groups[2] }, .{ .width = plan.threads, .height = 1, .depth = 1 });
            enc.barrier();
        }

        pub fn forward(s: *Self, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, acts: anytype, y: anytype) !void {
            _ = acts;
            const c = g.c;
            const rows = x.rows;
            if (layer >= s.layers.len or rows == 0 or rows > s.max_rows) return error.Qwen4RouterShape;
            const pairs = try std.math.mul(usize, rows, c.top_k);
            _ = try routing.checked(x, rows, c.hidden, .bf16);
            _ = try routing.checked(shared, rows, c.hidden, .bf16);
            _ = try routing.checked(shared_gate, rows, 1, .bf16);
            _ = try routing.checked(y, rows, c.hidden, .bf16);

            if (s.canFastMoe(layer, rows)) {
                const enc0 = try g.encoder();
                try s.encodeRoute(enc0, g, rows, logits, picks, weights);
                if (s.isStreaming()) {
                    const cmd = g.backend.commands orelse return error.Qwen4CommandSessionMissing;
                    const route_cb = (cmd.active orelse return error.Qwen4CommandSessionMissing).retain();
                    defer route_cb.release();
                    try g.flush();
                    try cmd.waitOnly(route_cb);
                    try s.ensureActive(layer, picks.buffer, picks.offset, pairs, c.experts);
                }
                const enc = try g.encoder();
                return s.encodeFastMoe(enc, g, layer, x, shared_gate, shared, picks, weights, y);
            }

            const L = s.layers[layer];
            const lb = L.buf orelse return error.Qwen4RoutedLayer;
            const enc = try g.encoder();
            enc.useResource(lb, M.ResourceUsage.read);
            try s.encodeRoute(enc, g, rows, logits, picks, weights);

            const tg = M.Size{ .width = plan.threads, .height = 1, .depth = 1 };
            if (L.fused_gu) {
                const rc: plan.RotCall = .{ .tokens = @intCast(rows), .k = @intCast(c.hidden), .rot_in = L.gu_rot_in, .x_stride = @intCast(c.hidden) };
                const rdisp = try plan.validateRotDispatch(rc, try x.bytes(), lb.length() - L.gu_sign_in_off, s.x_rot_bytes);
                enc.setPipeline(s.rot_in_pipe);
                enc.setBuffer(x.buffer, x.offset, 0);
                enc.setBuffer(lb, @intCast(L.gu_sign_in_off), 1);
                enc.setBuffer(s.scratch, s.x_rot_off, 2);
                enc.setBytes(std.mem.asBytes(&rdisp.call), 3);
                enc.dispatchGroups(.{ .width = rdisp.groups[0], .height = rdisp.groups[1], .depth = rdisp.groups[2] }, tg);
                enc.barrier();
                const gu_call: plan.Call = .{ .tokens = @intCast(rows), .topk = @intCast(c.top_k), .num_experts = @intCast(c.experts), .desc_base = 0, .desc_stride = 1, .up_desc_base = @intCast(c.experts), .x_stride = @intCast(c.hidden), .y_stride = @intCast(c.intermediate) };
                enc.setPipeline(s.moe_gu_swiglu_pipe);
                enc.setBuffer(lb, 0, 0);
                enc.setBuffer(lb, 0, 1);
                enc.setBuffer(s.scratch, s.x_rot_off, 2);
                enc.setBuffer(s.scratch, s.acts_off, 3);
                enc.setBuffer(picks.buffer, picks.offset, 4);
                enc.setBytes(std.mem.asBytes(&gu_call), 5);
                enc.dispatchGroups(.{ .width = c.intermediate / L.gu_rot_out, .height = rows, .depth = c.top_k }, tg);
                enc.barrier();
            } else {
                const plane_b = pairs * c.intermediate * @sizeOf(u16);
                const gu_grid = M.Size{ .width = c.intermediate / L.gu_rot_out, .height = rows, .depth = c.top_k };
                for ([_]struct { base: usize, off: usize }{ .{ .base = 0, .off = s.gate_off }, .{ .base = c.experts, .off = s.up_off } }) |p| {
                    const call: plan.Call = .{ .tokens = @intCast(rows), .topk = @intCast(c.top_k), .num_experts = @intCast(c.experts), .desc_base = @intCast(p.base), .desc_stride = 1, .up_desc_base = 0, .x_stride = @intCast(c.hidden), .y_stride = @intCast(c.intermediate) };
                    enc.setPipeline(s.moe_pipe);
                    enc.setBuffer(lb, 0, 0);
                    enc.setBuffer(lb, 0, 1);
                    enc.setBuffer(x.buffer, x.offset, 2);
                    enc.setBuffer(s.scratch, p.off, 3);
                    enc.setBuffer(picks.buffer, picks.offset, 4);
                    enc.setBytes(std.mem.asBytes(&call), 5);
                    enc.dispatchGroups(gu_grid, tg);
                    enc.barrier();
                }
                const gate_t: @TypeOf(x) = .{ .buffer = s.scratch, .offset = s.gate_off, .rows = pairs, .width = c.intermediate, .kind = .bf16, .allocation_bytes = plane_b };
                const up_t: @TypeOf(x) = .{ .buffer = s.scratch, .offset = s.up_off, .rows = pairs, .width = c.intermediate, .kind = .bf16, .allocation_bytes = plane_b };
                const act_t: @TypeOf(x) = .{ .buffer = s.scratch, .offset = s.acts_off, .rows = pairs, .width = c.intermediate, .kind = .bf16, .allocation_bytes = plane_b };
                var at: usize = 0;
                while (at < pairs) {
                    const cnt = @min(pairs - at, 128);
                    try g.swiglu(try gate_t.subRows(at, cnt), try up_t.subRows(at, cnt), try act_t.subRows(at, cnt));
                    at += cnt;
                }
                enc.barrier();
            }

            const dn_call: plan.Call = .{ .tokens = @intCast(rows), .topk = @intCast(c.top_k), .num_experts = @intCast(c.experts), .desc_base = @intCast(2 * c.experts), .desc_stride = 1, .up_desc_base = 0, .x_stride = @intCast(c.intermediate), .y_stride = @intCast(c.hidden) };
            enc.setPipeline(s.moe_pipe);
            enc.setBuffer(lb, 0, 0);
            enc.setBuffer(lb, 0, 1);
            enc.setBuffer(s.scratch, s.acts_off, 2);
            enc.setBuffer(s.scratch, s.down_off, 3);
            enc.setBuffer(picks.buffer, picks.offset, 4);
            enc.setBytes(std.mem.asBytes(&dn_call), 5);
            enc.dispatchGroups(.{ .width = c.hidden / L.down_rot_out, .height = rows, .depth = c.top_k }, tg);
            enc.barrier();

            const mix_disp = try plan.validateMixDispatch(.{ .hidden = @intCast(c.hidden), .topk = @intCast(c.top_k), .tokens = @intCast(rows) }, @as(u64, pairs) * c.hidden * @sizeOf(u16), try weights.bytes(), try shared.bytes(), try shared_gate.bytes(), try y.bytes());
            enc.setPipeline(s.moe_mix_pipe);
            enc.setBuffer(s.scratch, s.down_off, 0);
            enc.setBuffer(weights.buffer, weights.offset, 1);
            enc.setBuffer(shared.buffer, shared.offset, 2);
            enc.setBuffer(shared_gate.buffer, shared_gate.offset, 3);
            enc.setBuffer(y.buffer, y.offset, 4);
            enc.setBytes(std.mem.asBytes(&mix_disp.call), 5);
            enc.dispatchGroups(.{ .width = mix_disp.groups[0], .height = mix_disp.groups[1], .depth = mix_disp.groups[2] }, tg);
            enc.barrier();
        }
    };
}
