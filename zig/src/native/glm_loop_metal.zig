//! Native Metal adapter for GLM-5.4 (glm_loop / glm_loop_text) through TensorFold's lane host.
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");
const family = @import("glm_loop");
const metallib_mod = @import("glm_loop_metallib");
const api = @import("engine_api");
const tf = @import("tensorfold");
const lanes = tf.lanes;
const platform = @import("sys");

const M = family.backend.Metal;
const Vid = family.video.For(tf.picture);
const A = std.mem.Allocator;
const GiB: u64 = 1 << 30;
const MiB: u64 = 1 << 20;

const Gpu = struct {
    device: mtl.Device,
    queue: mtl.Queue,
    lib: mtl.Library,
    k: family.kernels.Kernels,

    fn init() !Gpu {
        const device = try mtl.Device.init();
        errdefer device.deinit();
        const queue = device.queue4() catch try device.queue();
        errdefer queue.deinit();
        const os = mtl.objc.osVersion();
        const lib = try mtl.Library.fromBytes(device, mtl.selectMetallib(metallib_mod, os.major, os.minor, device.tensorUnits()));
        errdefer lib.deinit();
        const k = try family.kernels.Kernels.init(device, lib);
        return .{ .device = device, .queue = queue, .lib = lib, .k = k };
    }

    fn deinit(g: *Gpu) void {
        g.k.deinit();
        g.lib.deinit();
        g.queue.deinit();
        g.device.deinit();
    }
};

const Host = struct {
    a: A,
    io: std.Io,
    gpu: ?Gpu = null,
    shards: ?family.shards.Shards = null,
    model: ?family.weights.Model = null,
    metal: ?*M = null,
    dflash2: ?*family.dflash2.Drafter = null,
    drafted: ?lanes.drafted.Drafted = null,
    cache: ?api.prompt_cache.Store = null,
    config: ?lanes.Config = null,
    clock: lanes.backend.WallClock = undefined,
    core: ?lanes.Engine = null,
    host: ?api.LaneHost = null,
    resident: ?mtl.resident.Resident = null,
    warm: mtl.keepalive.Target = undefined,
    started: bool = false,
    vis_markers: [3]u32 = .{ 154830, 154854, 154831 },
    video_markers: [3]u32 = .{ 154832, 154855, 154833 },

    fn close(ptr: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        if (h.started) h.host.?.stop();
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            if (h.cache) |*store| store.deinit();
            if (h.resident) |*r| r.deinit();
            if (h.core) |*core| core.deinit();
            if (h.config) |*config| config.deinit(h.a);
            if (h.drafted) |*d| d.deinit();
            if (h.dflash2) |df| df.deinit();
            if (h.metal) |m| m.deinit();
            if (h.model) |*model| model.deinit();
        }
        if (h.shards) |*shards| shards.deinit();
        if (h.gpu) |*gpu| gpu.deinit();
        h.a.destroy(h);
    }

    fn prepareImage(ctx: *anyopaque, a: A, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
        const h: *Host = @ptrCast(@alignCast(ctx));
        const vw = if (h.model.?.vision) |*v| v else return error.VisionNotLoaded;
        const vc = vw.vc;
        const pic = tf.picture;
        var rgb = try pic.decode(h.io, a, bytes);
        defer rgb.deinit(a);
        const limits = pic.effectiveLimits();
        try limits.fits(rgb.width, rgb.height);

        const p = try pic.glm5_next.prepare(a, rgb, pic.identity.ofBytes(0x474C3534, bytes), .{
            .resize = .torch,
            .values = .fused,
            .mean = vc.mean,
            .std = vc.std_dev,
            .min_tokens = vc.min_image_tokens,
            .max_tokens = @min(max_tokens, vc.max_image_tokens),
        });
        return .{ .pixels = p.pixels, .gh = p.gh, .gw = p.gw, .tokens = p.tokens, .hash = p.hash };
    }

    fn prepareVideo(ctx: *anyopaque, a: A, src: api.VideoSource, max_tokens: u32, max_frames: u32) anyerror!api.PreparedVideo {
        const h: *Host = @ptrCast(@alignCast(ctx));
        const vw = if (h.model.?.vision) |*v| v else return error.VisionNotLoaded;
        const Adapter = struct {
            src: api.VideoSource,
            fn decode(c: *anyopaque, indices: []const u32, sink: *Vid.Sink) anyerror!void {
                const self: *@This() = @ptrCast(@alignCast(c));
                const into = struct {
                    fn take(s: *anyopaque, k: usize, rgb: []const u8, w: u32, hh: u32, stride: usize) anyerror!void {
                        const g: *Vid.Sink = @ptrCast(@alignCast(s));
                        try g.take(k, rgb, w, hh, stride);
                    }
                }.take;
                try self.src.decode(self.src.ctx, indices, .{ .ctx = sink, .take = into });
            }
        };
        var ad: Adapter = .{ .src = src };
        const vs: Vid.Source = .{
            .frames = src.frames,
            .rate_num = src.rate_num,
            .rate_den = src.rate_den,
            .width = src.width,
            .height = src.height,
            .ctx = &ad,
            .decode = Adapter.decode,
        };
        const p = try Vid.prepare(a, vs, vw.vc, max_tokens, max_frames);
        const groups = try a.alloc(api.PreparedImage, p.groups.len);
        for (groups, p.groups) |*g, q| g.* = .{ .pixels = q.pixels, .gh = q.gh, .gw = q.gw, .tokens = q.tokens, .hash = q.hash };
        return .{ .groups = groups, .times = p.times };
    }

    fn healthy(ptr: *anyopaque) bool {
        const h: *Host = @ptrCast(@alignCast(ptr));
        return h.metal.?.healthy.load(.acquire);
    }

    fn snapBytes(ptr: *anyopaque, at: u32) u64 {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const m = h.metal.?;
        const extra: u64 = if (m.draft_snap) |ds| ds.bound(ds.ptr, at) else 0;
        return family.snapshot.bound(m.model.c, m.state.limits, at) + extra;
    }

    fn snapSave(ptr: *anyopaque, owner: ?*anyopaque, at: u32) !api.prompt_cache.Saved {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const stream: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.GlmLoopSnapshotOwner));
        const m = h.metal.?;
        const slot = try m.find(stream);
        if (m.state.streams[slot].pos != at or at > stream.prompt_len) return error.GlmLoopSnapshotPosition;
        const has_logits = (at == stream.prompt_len) and m.slots[slot].has_last_logits;
        const saved = try family.snapshot.save(m, slot, stream.prompt()[0..at], has_logits);
        return @as(api.prompt_cache.Saved, @ptrCast(saved));
    }

    fn snapRestore(ptr: *anyopaque, owner: ?*anyopaque, saved: api.prompt_cache.Saved) !void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const stream: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.GlmLoopSnapshotOwner));
        const snap: *const family.snapshot.Snap = @ptrCast(@alignCast(saved));
        const m = h.metal.?;
        if (m.find(stream)) |slot| {
            try family.snapshot.restore(m, slot, snap, stream.prompt(), @intCast(stream.reuse.at));
        } else |_| {
            const slot = try m.acquire(stream);
            if (stream.reuse.saved != saved) {
                try family.snapshot.restore(m, slot, snap, stream.prompt(), @intCast(stream.reuse.at));
            }
        }
    }

    fn snapDrop(ptr: *anyopaque, saved: api.prompt_cache.Saved) void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const snap: *family.snapshot.Snap = @ptrCast(@alignCast(saved));
        snap.deinit(h.a);
    }

    fn snapCharge(_: *anyopaque, saved: api.prompt_cache.Saved) u64 {
        const snap: *const family.snapshot.Snap = @ptrCast(@alignCast(saved));
        return snap.charge();
    }
};

fn defaultContext(max_pos: u32) u32 {
    return @min(max_pos, @as(u32, 65536));
}

fn requestedLanes(o: api.Open) u32 {
    return @import("automatic_lanes").bounded(o.lanes, o.lanes_fixed, 4);
}

pub fn refusal(o: api.Open) ?[]const u8 {
    if (o.tp != 1 or o.rank != 0) return "GLM-5.4: this native adapter serves one Metal device, --tp 1 and --rank 0";
    if (o.device) |id| if (id != 0) return "GLM-5.4: this native adapter serves the default Metal device only";
    if (o.slide or o.learn != null or o.learn_conversations or o.recall or o.record != null or o.spill != .off)
        return "GLM-5.4: learned states and on-disk prompt states are not implemented";
    if (o.loops != null) return "GLM-5.4: --loops override is unsupported; uses checkpoint loop_cycles";
    if (o.segments) |n| if (n != 1) return "GLM-5.4: --segments must be 1";
    const count = requestedLanes(o);
    if (count == 0 or count > 4) return "GLM-5.4: --parallel must be 1 through 4";
    if (o.keep) |n| if (n < 0) return "GLM-5.4: --checkpoint-slots must be nonnegative";
    if (o.prompt_cache_gib) |n| if (!std.math.isFinite(n) or n < 0 or n > 1024)
        return "GLM-5.4: --prompt-cache-gib must be a finite budget from 0 through 1024";
    if (o.precision != null) return "GLM-5.4: --precision is unsupported; Metal serving uses checkpoint precision";
    // Supports --kv8 / TF_GLM_LOOP_KV_MODE, --speed-up (2-Mac TB5 RDMA MoE), and --drafter (native Metal DFlash2).
    return null;
}

fn resolveKvMode(kv8: bool) !family.state.KvMode {
    if (platform.getenv("TF_GLM_LOOP_KV_MODE")) |raw| {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (s.len > 0) {
            if (std.mem.eql(u8, s, "bf16")) return .bf16;
            if (std.mem.eql(u8, s, "q8")) return .q8;
            if (std.mem.eql(u8, s, "q4")) return .q4;
            return error.InvalidGlmLoopKvMode;
        }
    }
    return if (kv8) .q8 else .bf16;
}

fn resolveDflash2Quant() !family.dflash2_weights.QuantMode {
    return family.dflash2_weights.parseQuantMode(platform.getenv("TF_GLM_LOOP_DFLASH2_QUANT"));
}

pub fn parseWiredGib(raw: ?[]const u8) !?u64 {
    const val = raw orelse return null;
    const s = std.mem.trim(u8, val, " \t\r\n");
    if (s.len == 0) return null;
    const gib = std.fmt.parseInt(u64, s, 10) catch return error.InvalidGlmLoopWiredGib;
    if (gib == 0 or gib > 4096) return error.InvalidGlmLoopWiredGib;
    return gib * GiB;
}

fn parseBoolEnv(raw: ?[]const u8, default_val: bool) bool {
    const val = raw orelse return default_val;
    const s = std.mem.trim(u8, val, " \t\r\n");
    if (s.len == 0) return default_val;
    return !(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off"));
}

fn resolveExl3NaxDense() bool {
    return parseBoolEnv(platform.getenv("TF_GLM_LOOP_EXL3_NAX_DENSE"), true);
}

fn resolveExl3NaxMoe() bool {
    return parseBoolEnv(platform.getenv("TF_GLM_LOOP_EXL3_NAX_MOE"), true);
}

fn resolveKvbMxfp8() bool {
    return parseBoolEnv(platform.getenv("TF_GLM_LOOP_KVB_MXFP8"), true);
}

fn resolveWiredGib() !?u64 {
    return parseWiredGib(platform.getenv("TF_GLM_LOOP_WIRED_GIB"));
}

fn wiredLimitBytes(device: mtl.Device, ram_bytes: u64) u64 {
    if (builtin.os.tag == .macos) {
        var mb64: u64 = 0;
        var len: usize = @sizeOf(u64);
        if (std.c.sysctlbyname("iogpu.wired_limit_mb", &mb64, &len, null, 0) == 0) {
            const mb: u64 = if (len == 4) @as(u32, @truncate(mb64)) else mb64;
            if (mb > 0) return mb * MiB;
        }
    }
    const ws = device.maxWorkingSet();
    if (ws > 0) return ws;
    return (ram_bytes * 85) / 100;
}

pub fn checkMemoryHeadroom(
    wired_limit: u64,
    est_weights: u64,
    kv_bytes: u64,
    scratch_bytes: u64,
    vision_bytes: u64,
    reserve_bytes: u64,
) !void {
    const need = est_weights +| kv_bytes +| scratch_bytes +| vision_bytes +| reserve_bytes;
    if (need > wired_limit) {
        std.log.err(
            "glm_loop: refusing start to prevent OOM (need {d:.1} GiB = weights {d:.1} + kv {d:.1} + scratch {d:.1} + vision {d:.1} + reserve {d:.1}, wired_limit {d:.1} GiB)",
            .{
                @as(f64, @floatFromInt(need)) / @as(f64, GiB),
                @as(f64, @floatFromInt(est_weights)) / @as(f64, GiB),
                @as(f64, @floatFromInt(kv_bytes)) / @as(f64, GiB),
                @as(f64, @floatFromInt(scratch_bytes)) / @as(f64, GiB),
                @as(f64, @floatFromInt(vision_bytes)) / @as(f64, GiB),
                @as(f64, @floatFromInt(reserve_bytes)) / @as(f64, GiB),
                @as(f64, @floatFromInt(wired_limit)) / @as(f64, GiB),
            },
        );
        return error.GlmLoopMemoryLimitExceeded;
    }
}

pub fn open(a: A, gpa: A, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (refusal(o)) |why| {
        problem.* = why;
        return null;
    }
    return inner(a, gpa, io, o, problem) catch |err| {
        if (err == error.OutOfMemory) return err;
        if (problem.*.len == 0) problem.* = words(null, err) orelse
            try std.fmt.allocPrint(a, "GLM-5.4: cannot open checkpoint on Metal ({s})", .{@errorName(err)});
        return null;
    };
}

fn inner(a: A, gpa: A, io: std.Io, o: api.Open, problem: *[]const u8) !api.Opened {
    const cfg_path = try std.fs.path.join(a, &.{ o.dir, "config.json" });
    const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(16 << 20));
    const proc_path = try std.fs.path.join(a, &.{ o.dir, "processor_config.json" });
    const proc_bytes: ?[]const u8 = std.Io.Dir.cwd().readFileAlloc(io, proc_path, a, .limited(4 << 20)) catch null;

    const c = try family.config.parse(gpa, cfg_bytes, proc_bytes);
    const capacity: i64 = o.context orelse @as(i64, @intCast(defaultContext(c.max_position_embeddings)));
    if (capacity < 1 or capacity > @as(i64, @intCast(c.max_position_embeddings))) {
        problem.* = "GLM-5.4: --context must be between 1 and max_position_embeddings";
        return error.GlmLoopContextLimit;
    }
    const streams = requestedLanes(o);
    const kv_mode = try resolveKvMode(o.kv8);
    const df2_quant = try resolveDflash2Quant();
    const wired_override = try resolveWiredGib();
    const load_vision = try api.visionGate(o.vision != null, c.vision != null);
    if (load_vision) {
        const vc = c.vision.?;
        const next = tf.picture.glm5_next;
        if (vc.patch_size != next.patch or vc.spatial_merge_size != next.merge or vc.temporal_patch_size != next.temporal or vc.in_channels != 3) return error.UnsupportedGlmLoopShape;
    }

    const h = try gpa.create(Host);
    h.* = .{ .a = gpa, .io = io };
    errdefer Host.close(h);

    const pool = mtl.objc.Pool.push();
    defer pool.pop();

    h.gpu = try Gpu.init();
    const gpu = &h.gpu.?;
    h.shards = try family.shards.Shards.open(gpa, io, o.dir);

    var host_ram: u64 = 0;
    var rlen: usize = @sizeOf(u64);
    const ram = if (std.c.sysctlbyname("hw.memsize", &host_ram, &rlen, null, 0) == 0 and host_ram > 0) host_ram else gpu.device.maxWorkingSet();
    const wired_limit = wiredLimitBytes(gpu.device, ram);
    const kv_bytes = family.state.State.estimateBytes(c, .{
        .slots = streams,
        .max_ctx = @intCast(capacity),
        .max_rows = family.backend.gpu_rows,
        .kv_mode = kv_mode,
    });
    const scratch_bytes = family.round.Scratch.estimateBytes(&c, family.backend.gpu_rows, @intCast(capacity));
    const vision_bytes: u64 = if (load_vision and c.vision != null) 1400 * MiB else 0;
    const drafter_dir: ?[]const u8 = if (o.drafts) o.drafter else null;
    const use_dflash2 = drafter_dir != null;
    const df2_est_bytes: u64 = if (use_dflash2) switch (df2_quant) {
        .bf16 => 4 * GiB,
        .q8 => 2 * GiB,
        .q4 => 1400 * MiB,
    } else 0;

    const explicit_cache: ?u64 = if (o.prompt_cache_gib) |g| @intFromFloat(g * GiB) else null;
    var est_weights_total: u64 = 0;

    if (c.quant == .exl3) {
        var total_shards_b: u64 = 0;
        for (h.shards.?.files.items) |f| total_shards_b += f.size;
        est_weights_total = total_shards_b + df2_est_bytes + (6 * GiB);
        try checkMemoryHeadroom(wired_limit, est_weights_total, kv_bytes + (explicit_cache orelse 0), scratch_bytes, vision_bytes, 8 * GiB);
        try gpu.k.initExl3(gpu.device, gpu.lib);
        const want_nax_dense = resolveExl3NaxDense() and gpu.device.tensorUnits();
        const want_nax_moe = resolveExl3NaxMoe() and gpu.device.tensorUnits();
        h.model = try family.weights.Model.loadExl3Streaming(
            gpa,
            gpu.device,
            gpu.queue,
            &h.shards.?,
            c,
            load_vision,
            &gpu.k.exl3.?,
            want_nax_dense,
            want_nax_moe,
        );
        const xe = h.model.?.exl3_experts.?;
        const kvb_mx_b: u64 = if (resolveKvbMxfp8() and gpu.device.tensorUnits())
            try h.model.?.quantizeKvbMxfp8(gpu.device, gpu.queue, gpu.k.quant_bf16_mxfp8)
        else
            0;
        std.log.info("glm_loop: EXL3 ready (nax_dense={d:.2} GiB, nax_moe={d}/{d} layers {d:.2} GiB, kvb_mxfp8={d:.2} GiB, mapped_shards={d:.2} GiB, resident={d:.2} GiB)", .{
            @as(f64, @floatFromInt(if (h.model.?.nax_slab) |b| b.length() else 0)) / @as(f64, GiB),
            xe.nax_layers_count,
            c.layers - c.dense_layers + c.mtp,
            @as(f64, @floatFromInt(xe.total_nax_bytes)) / @as(f64, GiB),
            @as(f64, @floatFromInt(kvb_mx_b)) / @as(f64, GiB),
            @as(f64, @floatFromInt(h.shards.?.mappedBytes())) / @as(f64, GiB),
            @as(f64, @floatFromInt(h.model.?.residentBytes())) / @as(f64, GiB),
        });
    } else if (c.quant == .fitq2) {
        var total_shards_b: u64 = 0;
        for (h.shards.?.files.items) |f| total_shards_b += f.size;
        est_weights_total = total_shards_b + df2_est_bytes + (6 * GiB);
        try checkMemoryHeadroom(wired_limit, est_weights_total, kv_bytes + (explicit_cache orelse 0), scratch_bytes, vision_bytes, 8 * GiB);
        try gpu.k.initFitq2(gpu.device, gpu.lib);
        h.model = try family.weights.Model.loadFitq2Streaming(
            gpa,
            io,
            gpu.device,
            gpu.queue,
            &h.shards.?,
            o.dir,
            c,
            load_vision,
            &gpu.k.fitq2.?,
        );
        const fe = h.model.?.fitq2_experts.?;
        const kvb_mx_b: u64 = if (resolveKvbMxfp8() and gpu.device.tensorUnits())
            try h.model.?.quantizeKvbMxfp8(gpu.device, gpu.queue, gpu.k.quant_bf16_mxfp8)
        else
            0;
        std.log.info("glm_loop: FITQ2 ready (nax_dense={d:.2} GiB, nax_moe={d}/{d} layers {d:.2} GiB, kvb_mxfp8={d:.2} GiB, mapped_shards={d:.2} GiB, resident={d:.2} GiB)", .{
            @as(f64, @floatFromInt(if (h.model.?.nax_slab) |b| b.length() else 0)) / @as(f64, GiB),
            fe.nax_layers_count,
            c.layers - c.dense_layers + c.mtp,
            @as(f64, @floatFromInt(fe.total_nax_bytes)) / @as(f64, GiB),
            @as(f64, @floatFromInt(kvb_mx_b)) / @as(f64, GiB),
            @as(f64, @floatFromInt(h.shards.?.mappedBytes())) / @as(f64, GiB),
            @as(f64, @floatFromInt(h.model.?.residentBytes())) / @as(f64, GiB),
        });
    } else {
        est_weights_total = 26 * GiB + df2_est_bytes;
        try checkMemoryHeadroom(wired_limit, est_weights_total, kv_bytes + (explicit_cache orelse 0), scratch_bytes, vision_bytes, 8 * GiB);
        const anon_cap: u64 = @min(ram / 5, @as(u64, 88) * GiB);
        const overhead: u64 = kv_bytes + (26 * GiB);
        const expert_budget: u64 = if (anon_cap > overhead) anon_cap - overhead else @min(ram / 8, 32 * GiB);

        var rdma_client: ?*family.rdma_moe.Client = null;
        errdefer if (rdma_client) |rc| rc.deinit();
        var range: family.expert_cache.ExpertCache.LayerRange = .{};
        var ep_rank0 = false;
        if (o.speed_up) |su_path| {
            const su_bytes = try std.Io.Dir.cwd().readFileAlloc(io, su_path, a, .limited(64 << 10));
            const rcfg = try family.rdma_moe.parseSpeedUpJson(a, su_bytes);
            rdma_client = try family.rdma_moe.Client.connect(gpa, rcfg, c.hidden, c.topk);
            ep_rank0 = rcfg.ep_mode;
            if (!ep_rank0) range = .{ .lo = 0, .hi = rcfg.split_layer };
        }
        h.model = if (ep_rank0)
            try family.weights.Model.loadEpRank0(gpa, gpu.device, &h.shards.?, c, load_vision)
        else
            try family.weights.Model.loadWithRange(gpa, gpu.device, &h.shards.?, c, if (rdma_client != null) 0 else expert_budget, load_vision, range);
        h.model.?.remote_moe = rdma_client;
        rdma_client = null;
    }

    const cache: u64 = explicit_cache orelse blk: {
        const headroom = wired_limit -| (est_weights_total +| kv_bytes +| scratch_bytes +| vision_bytes +| 12 * GiB);
        break :blk if (headroom >= 2 * GiB) @min(8 * GiB, headroom / 2) else 0;
    };

    h.metal = try M.initWithKvMode(gpa, &h.model.?, gpu.device, gpu.queue, &gpu.k, streams, @intCast(capacity), kv_mode);

    if (drafter_dir) |ddir| {
        h.metal.?.external_drafter = true;
        h.dflash2 = try family.dflash2.Drafter.initWithQuant(
            gpa,
            io,
            gpu.device,
            gpu.queue,
            gpu.lib,
            &gpu.k,
            &h.model.?,
            ddir,
            @intCast(capacity),
            df2_quant,
        );
        if (cache > 0) h.dflash2.?.attachSnapshot(h.metal.?);
        h.drafted = try lanes.drafted.Drafted.init(gpa, h.metal.?.backend(), h.dflash2.?.drafter());
    }

    const active_backend = if (h.drafted) |*d| d.backend() else h.metal.?.backend();
    const model_facts = if (h.drafted) |*d| d.facts(h.metal.?.facts()) else h.metal.?.facts();
    const has_mtp = !use_dflash2 and o.drafts and h.model.?.mtp != null;
    const max_drafts: u32 = if (use_dflash2) h.dflash2.?.loaded.config.depth() else if (has_mtp) family.backend.max_mtp_drafts else 0;
    h.config = try lanes.Config.init(gpa, model_facts, family.backend.window, max_drafts);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.config.?, active_backend, h.clock.clock());

    var vision_offer: ?api.Vision = null;
    if (load_vision) if (c.vision) |vc| {
        const vo = o.vision.?;
        h.vis_markers = .{ vc.image_start_token_id, vc.image_token_id, vc.image_end_token_id };
        h.video_markers = .{ vc.video_start_token_id, vc.video_token_id, vc.video_end_token_id };
        vision_offer = .{
            .ctx = h,
            .prepare = Host.prepareImage,
            .image_token = vc.image_token_id,
            .markers = &h.vis_markers,
            .part_type = "image_url",
            .wrap = .{ vc.image_start_token_id, vc.image_end_token_id },
            .image_tokens = @min(vo.image_tokens, vc.max_image_tokens),
            .max_images = vo.max_images,
            .image_share = vo.image_share,
            .video = .{
                .prepare = Host.prepareVideo,
                .video_token = vc.video_token_id,
                .group_open = vc.image_start_token_id,
                .group_close = vc.image_end_token_id,
                .markers = &h.video_markers,
                .video_tokens = vo.video_tokens,
                .max_videos = vo.max_videos,
                .max_frames = vo.max_frames,
            },
        };
    };

    const policy = if (c.quant == .fitq2 and use_dflash2) switch (kv_mode) {
        .bf16 => "GLM-5.4 native Metal FITQ 2.0 (LoopLM 106-slot dual-bank SWA MLA, BF16 KV, DFlash2)",
        .q8 => "GLM-5.4 native Metal FITQ 2.0 (LoopLM 106-slot dual-bank SWA MLA, Q8 KV, DFlash2)",
        .q4 => "GLM-5.4 native Metal FITQ 2.0 (LoopLM 106-slot dual-bank SWA MLA, Q4 WHT-32 KV, DFlash2)",
    } else if (c.quant == .fitq2) switch (kv_mode) {
        .bf16 => "GLM-5.4 native Metal FITQ 2.0 (LoopLM 106-slot dual-bank SWA MLA, BF16 KV, Metal 4 NAX)",
        .q8 => "GLM-5.4 native Metal FITQ 2.0 (LoopLM 106-slot dual-bank SWA MLA, Q8 KV, Metal 4 NAX)",
        .q4 => "GLM-5.4 native Metal FITQ 2.0 (LoopLM 106-slot dual-bank SWA MLA, Q4 WHT-32 KV, Metal 4 NAX)",
    } else if (c.quant == .exl3 and use_dflash2) switch (kv_mode) {
        .bf16 => "GLM-5.4 native Metal EXL3 (LoopLM 106-slot dual-bank SWA MLA, BF16 KV, DFlash2)",
        .q8 => "GLM-5.4 native Metal EXL3 (LoopLM 106-slot dual-bank SWA MLA, Q8 KV, DFlash2)",
        .q4 => "GLM-5.4 native Metal EXL3 (LoopLM 106-slot dual-bank SWA MLA, Q4 WHT-32 KV, DFlash2)",
    } else if (c.quant == .exl3) switch (kv_mode) {
        .bf16 => "GLM-5.4 native Metal EXL3 (LoopLM 106-slot dual-bank SWA MLA, BF16 KV, zero-copy mmap)",
        .q8 => "GLM-5.4 native Metal EXL3 (LoopLM 106-slot dual-bank SWA MLA, Q8 KV, zero-copy mmap)",
        .q4 => "GLM-5.4 native Metal EXL3 (LoopLM 106-slot dual-bank SWA MLA, Q4 WHT-32 KV, zero-copy mmap)",
    } else if (h.model.?.remote_moe != null and use_dflash2)
        "GLM-5.4 native Metal 2x M5 Ultra TB5 RDMA (official MXFP8 1x32 UE8M0, LoopLM 106-slot, DFlash2)"
    else if (h.model.?.remote_moe != null)
        "GLM-5.4 native Metal 2x M5 Ultra TB5 RDMA (official MXFP8 1x32 UE8M0, LoopLM 106-slot, 100% RAM-resident)"
    else if (use_dflash2)
        "GLM-5.4 native Metal (official MXFP8/BF16, LoopLM 106-slot dual-bank SWA MLA, DFlash2)"
    else if (h.model.?.experts.lru != null)
        "GLM-5.4 native Metal (official MXFP8 1x32 UE8M0, LoopLM 106-slot dual-bank SWA MLA, pinned loop + LRU SSD expert cache)"
    else
        "GLM-5.4 native Metal (official MXFP8/BF16, LoopLM 106-slot dual-bank SWA MLA, 100% resident)";

    h.host = api.LaneHost.init(gpa, io, &h.core.?, .{
        .name = "glm_loop",
        .lanes = streams,
        .context_window = @intCast(capacity),
        .prefill_step = family.backend.gpu_rows,
        .structures = true,
        .thinking_budget = true,
        .reasoning = true,
        .prompt_cache = cache > 0,
        .warm_turns = cache > 0,
        .plain_only = !(has_mtp or use_dflash2),
        .vision = vision_offer,
        .policy = policy,
        .draft_sources = .{ .drafter = if (use_dflash2) .{ .kind = "DFlash2", .name = o.drafter_name orelse drafter_dir.? } else null },
    });
    h.host.?.explain = .{ .text = words };
    h.host.?.health = .{ .ctx = h, .read = Host.healthy };
    if (cache > 0) {
        h.cache = api.prompt_cache.Store.init(
            gpa,
            .{ .ptr = h, .vtable = &.{ .bytes = Host.snapBytes, .save = Host.snapSave, .restore = Host.snapRestore, .drop = Host.snapDrop, .charged = Host.snapCharge } },
            .{ .chunk = family.backend.gpu_rows, .min_prompt = 256, .warm = .waits, .fork = true, .message_starts = 4, .repeat_min = 1 },
            cache,
        );
        if (o.keep) |n| h.cache.?.most = @intCast(n);
        h.host.?.cache = &h.cache.?;
        h.host.?.warm_quiet = 150 * std.time.ns_per_ms;
        h.host.?.info_.prompt_cache_capacity = .{ .budget_bytes = cache, .minimum_state_bytes = Host.snapBytes(h, 1) };
    }

    var res_list: std.ArrayList(mtl.Buffer) = .empty;
    defer res_list.deinit(gpa);
    try h.model.?.collectResidentBuffers(gpa, &res_list);
    if (h.dflash2) |df| try df.collectBuffers(gpa, &res_list);
    const res_cap: ?u64 = wired_override orelse if (c.quant == .exl3 or c.quant == .fitq2)
        @min(420 * GiB, wired_limit -| (kv_bytes + scratch_bytes + df2_est_bytes + cache + 12 * GiB))
    else if (h.model.?.remote_moe != null)
        420 * GiB
    else
        null;
    h.resident = try mtl.resident.Resident.holdUnder(gpa, io, gpu.device, gpu.queue, res_list.items, "glm_loop", res_cap);
    if (h.resident) |*r| {
        h.warm = r.target();
        try h.warm.drain();
    } else h.warm = .{ .queue = gpu.queue };
    h.host.?.keepalive_target = .{ .ctx = &h.warm, .tick = mtl.keepalive.Target.tick };
    try h.host.?.start();
    h.started = true;
    return .{ .engine = h.host.?.engine(), .close = Host.close, .ctx = h };
}

fn words(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    if (api.visionWords("this GLM-5.4 checkpoint", err)) |w| return w;
    return switch (err) {
        error.GlmLoopContextLimit => "GLM-5.4: prompt plus reply exceeds configured --context",
        error.ContextFull => "GLM-5.4: sequence length exceeds configured --context",
        error.GlmLoopMemoryLimitExceeded => "GLM-5.4: estimated weights + KV + scratch exceeds Metal wired memory limit (lower --context or use --kv8 / TF_GLM_LOOP_KV_MODE=q4)",
        error.InvalidGlmLoopKvMode => "GLM-5.4: TF_GLM_LOOP_KV_MODE must be one of bf16, q8, q4",
        error.InvalidGlmLoopDFlash2Quant => "GLM-5.4: TF_GLM_LOOP_DFLASH2_QUANT must be one of bf16, q8, q4",
        error.InvalidGlmLoopWiredGib => "GLM-5.4: TF_GLM_LOOP_WIRED_GIB must be an integer between 1 and 4096",
        error.UnsupportedGlmLoopQuantization => "GLM-5.4: Metal supports official MXFP8 (1x32 UE8M0), BF16, EXL3, and FITQ 2.0 checkpoints only",
        error.InsufficientExpertCacheBudget => "GLM-5.4: insufficient Metal memory headroom for the minimum 1-layer expert cache",
        error.NotGlmLoopDFlash2 => "GLM-5.4: --drafter directory is not a valid DFlash2DraftModel checkpoint",
        error.UnsupportedGlmLoopDFlash2 => "GLM-5.4: --drafter geometry or tap boundaries do not match this GLM-5.4 target",
        error.GlmLoopSnapshotCapacity => "GLM-5.4: cached prompt state exceeds this engine's configured --context",
        error.GlmLoopSnapshotPrefix => "GLM-5.4: cached prompt state does not match this prompt or engine",
        else => null,
    };
}

test "glm_loop_metal refusal accepts --drafter and --kv8 while rejecting slide, learn, and tp>1" {
    const t = std.testing;
    const base = api.Open{ .dir = "d", .model_type = "glm_loop" };
    try t.expect(refusal(base) == null);
    var good = base;
    good.kv8 = true;
    good.drafter = "draft";
    good.prompt_cache_gib = 8.0;
    try t.expect(refusal(good) == null);
    good.prompt_cache_gib = 0.0;
    try t.expect(refusal(good) == null);
    var bad = base;
    bad.prompt_cache_gib = -1.0;
    try t.expect(refusal(bad) != null);
    bad.prompt_cache_gib = 2048.0;
    try t.expect(refusal(bad) != null);
    bad.prompt_cache_gib = std.math.nan(f64);
    try t.expect(refusal(bad) != null);
    bad = base;
    bad.slide = true;
    try t.expectEqualStrings("GLM-5.4: learned states and on-disk prompt states are not implemented", refusal(bad).?);
    bad = base;
    bad.tp = 2;
    try t.expect(refusal(bad) != null);
    try t.expectError(error.GlmLoopMemoryLimitExceeded, checkMemoryHeadroom(230 * GiB, 178 * GiB, 94 * GiB, 1 * GiB, 1 * GiB, 8 * GiB));
    try checkMemoryHeadroom(230 * GiB, 178 * GiB, 35 * GiB, 1 * GiB, 1 * GiB, 8 * GiB);
    try t.expectEqual(@as(?u64, null), try parseWiredGib(null));
    try t.expectEqual(@as(?u64, 420 * GiB), try parseWiredGib("420"));
    try t.expectError(error.InvalidGlmLoopWiredGib, parseWiredGib("0"));
    try t.expectError(error.InvalidGlmLoopWiredGib, parseWiredGib("abc"));
}
