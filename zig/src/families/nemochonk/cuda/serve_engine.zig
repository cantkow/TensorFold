// Native CUDA SM12.1 server engine host for Mistral 5 / NemoChonk (EXL3-4bpw + LBF11 + MXFP4, TP=1/2 RoCE, Vision).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const api = @import("engine_api");
const lanes = @import("lanes");
const family = @import("root.zig");

const A = std.mem.Allocator;
const GiB: f64 = 1024.0 * 1024.0 * 1024.0;

pub const backends: []const []const u8 = &.{"cuda"};
pub const families: []const api.Family = &.{
    .{ .model_type = "mistral_large5", .formats = &.{ "exl3", "mxfp4", "mxfp8", "bf16" } },
    .{ .model_type = "nemochonk", .formats = &.{ "exl3", "mxfp4", "mxfp8", "bf16" } },
};
pub const serves: []const []const u8 = &.{
    "--context",
    "--parallel",
    "--prompt-cache-gib",
    "--checkpoint-slots",
    "--no-drafts",
    "--drafter",
    "--tp",
    "--rank",
    "--master",
    "--master-port",
    "--vision",
    "--vision-urls",
    "--vision-image-tokens",
    "--vision-max-images",
};

pub fn chip(_: A) ?[]const u8 {
    return null;
}

const Host = struct {
    a: A,
    io: std.Io,
    driver: ?cuda.Driver = null,
    ctx: ?cuda.Context = null,
    stream: ?cuda.Stream = null,
    group: ?cuda.tp_group.Group = null,
    link: ?family.tp.Link = null,
    k: ?family.kernels.Kernels = null,
    model: ?family.weights.Model = null,
    be_impl: ?*family.backend.CudaBackend = null,
    dflash2: ?*family.dflash2.Drafter = null,
    drafted: ?lanes.drafted.Drafted = null,
    config: ?lanes.Config = null,
    clock: lanes.backend.WallClock = undefined,
    core_eng: ?lanes.Engine = null,
    cache: ?api.prompt_cache.Store = null,
    host: ?api.LaneHost = null,
    started: bool = false,
    vis_markers: [3]u32 = .{ 10, 12, 13 },
    vis_max_size: u32 = 1540,
    vis_max_tokens: u32 = 4096,

    const vis_patch: u32 = 14;
    const vis_merge: u32 = 2;
    const vis_step: u32 = vis_patch * vis_merge;
    const vis_patch_width: usize = 3 * vis_patch * vis_patch;
    const clip_mean = [3]f32{ 0.48145466, 0.4578275, 0.40821073 };
    const clip_std = [3]f32{ 0.26862954, 0.26130258, 0.27577711 };

    fn roundUpStep(n: u32) u32 {
        return ((n + vis_step - 1) / vis_step) * vis_step;
    }

    fn pixtralTargetSize(height: u32, width: u32, longest_edge: u32) ![2]u32 {
        if (longest_edge < vis_step or height == 0 or width == 0) return error.ImageTooSmall;
        var h: u32 = height;
        var w: u32 = width;
        const long = @max(h, w);
        if (long > longest_edge) {
            const ratio = @as(f64, @floatFromInt(long)) / @as(f64, @floatFromInt(longest_edge));
            h = @max(1, @as(u32, @intFromFloat(@floor(@as(f64, @floatFromInt(h)) / ratio))));
            w = @max(1, @as(u32, @intFromFloat(@floor(@as(f64, @floatFromInt(w)) / ratio))));
        }
        return .{ roundUpStep(h), roundUpStep(w) };
    }

    fn prepareImage(ctx: *anyopaque, a: A, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
        const h: *Host = @ptrCast(@alignCast(ctx));
        const pic = core.picture;
        const cap = @min(max_tokens, h.vis_max_tokens);
        if (cap == 0) return error.ImageTokensExceeded;
        var rgb = try pic.decode(h.io, a, bytes);
        defer rgb.deinit(a);
        const limits = pic.effectiveLimits();
        try limits.fits(rgb.width, rgb.height);
        if (rgb.pixels.len != rgb.width * rgb.height * 3) return error.Invalid;

        var edge = (h.vis_max_size / vis_step) * vis_step;
        if (edge < vis_step) return error.ImageTooSmall;
        var size = try pixtralTargetSize(@intCast(rgb.height), @intCast(rgb.width), edge);
        var gh = size[0] / vis_patch;
        var gw = size[1] / vis_patch;
        var mh = gh / vis_merge;
        var mw = gw / vis_merge;
        if (mh * mw > cap) {
            while (mh * mw > cap and edge > vis_step) {
                edge -= vis_step;
                size = try pixtralTargetSize(@intCast(rgb.height), @intCast(rgb.width), edge);
                gh = size[0] / vis_patch;
                gw = size[1] / vis_patch;
                mh = gh / vis_merge;
                mw = gw / vis_merge;
            }
            if (mh * mw > cap) return error.ImageTokensExceeded;
        }
        const total_tok = mh * mw;
        const resized = try pic.resample.resize(a, .torch, .of(rgb.pixels, rgb.width, rgb.height), size[1], size[0]);
        defer a.free(resized);
        const lut = pic.normalize.table(.fused, 1.0 / 255.0, clip_mean, clip_std);
        const pixels = try a.alloc(f32, @as(usize, gh) * gw * vis_patch_width);
        for (0..gh) |py| for (0..gw) |px| for (0..3) |ch| for (0..vis_patch) |y| for (0..vis_patch) |x| {
            const v = resized[((py * vis_patch + y) * size[1] + px * vis_patch + x) * 3 + ch];
            pixels[(py * gw + px) * vis_patch_width + (ch * vis_patch + y) * vis_patch + x] = lut[ch][v];
        };
        const pieces = try a.alloc(api.Piece, mh);
        const brk = try a.dupe(u32, &.{h.vis_markers[1]});
        const end = try a.dupe(u32, &.{h.vis_markers[2]});
        for (0..mh) |r| {
            pieces[r] = .{
                .pixels = if (r == 0) pixels else &.{},
                .gh = if (r == 0) gh else 0,
                .gw = if (r == 0) gw else 0,
                .tokens = mw,
                .after = if (r + 1 < mh) brk else end,
            };
        }
        const bhash = pic.identity.ofBytes(0x4d355631, bytes);
        return .{
            .pixels = &.{},
            .gh = gh,
            .gw = gw,
            .tokens = total_tok,
            .hash = pic.identity.withGrid(bhash, .{ gh, gw }),
            .pieces = pieces,
        };
    }

    fn explainImage(err: anyerror) ?[]const u8 {
        return switch (err) {
            error.ImageTooSmall => "NemoChonk vision needs each image side to be at least 1 pixel",
            error.ImageTokensExceeded => "NemoChonk vision: image exceeds the per-image token budget (--vision-image-tokens)",
            else => core.picture.decoderProblem(err),
        };
    }

    fn close(ptr: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        if (h.started) {
            if (h.host) |*lh| lh.stop();
        }
        if (h.be_impl) |m| {
            if (m.model.rank == 0 and m.link != null) m.sendEnd();
        }
        if (h.cache) |*c| c.deinit();
        if (h.core_eng) |*c| c.deinit();
        if (h.config) |*cfg| cfg.deinit(h.a);
        if (h.drafted) |*dr| dr.deinit();
        if (h.dflash2) |df| df.deinit();
        if (h.be_impl) |m| m.deinit();
        if (h.link) |*l| l.deinit();
        if (h.group) |*g| g.close();
        if (h.model) |*m| m.deinit();
        if (h.k) |*k| k.deinit();
        if (h.stream) |*s| s.deinit();
        if (h.ctx) |*ctx| ctx.deinit();
        if (h.driver) |*d| d.close();
        h.a.destroy(h);
    }

    fn healthy(ptr: *anyopaque) bool {
        const h: *const Host = @ptrCast(@alignCast(ptr));
        return if (h.be_impl) |m| m.healthy.load(.acquire) else false;
    }

    fn snapBytes(ptr: *anyopaque, at: u32) u64 {
        const h: *const Host = @ptrCast(@alignCast(ptr));
        const m = h.be_impl.?;
        const df2: u64 = if (h.dflash2) |d| d.snapBytes(at) else 0;
        return family.snapshot.boundLocal(&m.model.c, m.state.local_gdp_heads, at, m.state.mtp_dsa != null, m.state.fp8_kv) + df2;
    }

    fn snapSave(ptr: *anyopaque, owner: ?*anyopaque, at: u32) !api.prompt_cache.Saved {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const stream: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NemochonkSnapshotOwner));
        const m = h.be_impl.?;
        try m.ensureCtx();
        const slot = try m.find(stream);
        if (m.state.streams[slot].pos != at or at > stream.context.items.len) return error.NemochonkSnapshotPosition;
        if (at > stream.prompt_len) {
            try m.prepareReplySnap(slot, at, stream.context.items);
        }
        const saved = try family.snapshot.save(h.a, &m.state, slot, at, m.hLastBytes(slot), m.logits(slot), m.slots[slot].last_argmax);
        errdefer saved.deinit(h.a);
        if (h.dflash2) |d| {
            saved.df2 = d.snapSave(h.a, stream, at, if (m.taps) |*ts| ts else null, slot) catch |err| {
                return err;
            };
        }
        try m.notifySnapSave(slot, at, saved);
        return @as(api.prompt_cache.Saved, @ptrCast(saved));
    }

    fn snapRestore(ptr: *anyopaque, owner: ?*anyopaque, saved: api.prompt_cache.Saved) !void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const stream: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NemochonkSnapshotOwner));
        const snap: *const family.snapshot.Snap = @ptrCast(@alignCast(saved));
        const m = h.be_impl.?;
        if (h.dflash2 != null and snap.at > 0 and snap.df2 == null and stream.drafts) return error.SnapshotIncompatible;
        try m.ensureCtx();
        const slot = m.find(stream) catch try m.acquire(stream);
        try m.notifySnapRestore(slot, snap);
        try family.snapshot.restore(&m.state, slot, snap, m.hLastBytes(slot), m.logits(slot));
        if (h.dflash2) |d| {
            if (snap.at > 0) {
                if (snap.df2) |*df2| {
                    d.snapRestore(stream, df2) catch |err| {
                        m.state.reset(slot, m.stream.handle) catch {};
                        m.stream.synchronize() catch {};
                        return err;
                    };
                }
            }
        }
        m.slots[slot].last_argmax = snap.last_argmax;
        m.slots[slot].mtp_pos = if (snap.at > 0) snap.at - 1 else 0;
        m.slots[slot].held_count = 0;
    }

    fn snapDrop(ptr: *anyopaque, saved: api.prompt_cache.Saved) void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        const snap: *const family.snapshot.Snap = @ptrCast(@alignCast(saved));
        if (h.be_impl) |m| m.notifySnapDrop(snap);
        snap.deinit(h.a);
    }

    fn snapCharge(_: *anyopaque, saved: api.prompt_cache.Saved) u64 {
        const snap: *const family.snapshot.Snap = @ptrCast(@alignCast(saved));
        return snap.charge();
    }
};

fn requestedLanes(o: api.Open) u32 {
    if (!o.lanes_fixed and o.lanes <= 0) return 1;
    const n: i64 = if (o.lanes <= 0) 1 else o.lanes;
    return @intCast(@min(n, 8));
}

pub fn refusal(o: api.Open) ?[]const u8 {
    if (o.tp != 1 and o.tp != 2 and o.tp != 4) return "NemoChonk CUDA: --tp must be 1, 2, or 4";
    if (o.rank >= o.tp) return "NemoChonk CUDA: --rank must be less than --tp";
    if (o.slide or o.learn != null or o.learn_conversations or o.recall or o.record != null or o.spill != .off)
        return "NemoChonk CUDA: learned states and on-disk prompt states are not implemented";
    if (o.loops != null) return "NemoChonk CUDA: --loops is for a looped model, not this fixed-layer graph";
    if (o.segments) |n| if (n != 1) return "NemoChonk CUDA: --segments must be 1";
    const count = requestedLanes(o);
    if (count == 0 or count > 8) return "NemoChonk CUDA: --parallel must be 1 through 8";
    if (o.keep) |n| if (n < 0) return "NemoChonk CUDA: --checkpoint-slots must be nonnegative";
    if (o.prompt_cache_gib) |n| if (!std.math.isFinite(n) or n < 0 or n > 1024)
        return "NemoChonk CUDA: --prompt-cache-gib must be a finite budget from 0 through 1024";
    return null;
}

pub fn open(a: A, gpa: A, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (!std.mem.eql(u8, o.model_type, "mistral_large5") and !std.mem.eql(u8, o.model_type, "nemochonk")) {
        problem.* = try std.fmt.allocPrint(a, "NemoChonk CUDA server only opens mistral_large5/nemochonk checkpoints, not {s}", .{o.model_type});
        return null;
    }
    if (refusal(o)) |why| {
        problem.* = why;
        return null;
    }
    return inner(a, gpa, io, o, problem) catch |err| {
        if (err == error.OutOfMemory) return err;
        if (problem.*.len == 0) problem.* = words(null, err) orelse
            try std.fmt.allocPrint(a, "NemoChonk CUDA: cannot open checkpoint ({s})", .{@errorName(err)});
        return null;
    };
}

pub fn follow(a: A, gpa: A, io: std.Io, o: api.Open, problem: *[]const u8) !bool {
    if (!std.mem.eql(u8, o.model_type, "mistral_large5") and !std.mem.eql(u8, o.model_type, "nemochonk")) {
        problem.* = try std.fmt.allocPrint(a, "NemoChonk CUDA follower only opens mistral_large5/nemochonk checkpoints, not {s}", .{o.model_type});
        return false;
    }
    if (refusal(o)) |why| {
        problem.* = why;
        return false;
    }
    _ = inner(a, gpa, io, o, problem) catch |err| {
        if (err == error.FollowerDone) return true;
        if (err == error.OutOfMemory) return err;
        if (problem.*.len == 0) problem.* = words(null, err) orelse
            try std.fmt.allocPrint(a, "NemoChonk CUDA follower failed ({s})", .{@errorName(err)});
        return false;
    };
    return true;
}

fn envBool(name: [*:0]const u8, default: bool) bool {
    const raw = std.c.getenv(name) orelse return default;
    const s = std.mem.span(raw);
    if (s.len == 0) return default;
    if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "no") or std.ascii.eqlIgnoreCase(s, "off")) return false;
    if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "yes") or std.ascii.eqlIgnoreCase(s, "on")) return true;
    return default;
}

fn envUsize(name: [*:0]const u8, default: usize) usize {
    const raw = std.c.getenv(name) orelse return default;
    const s = std.mem.span(raw);
    return std.fmt.parseInt(usize, s, 10) catch default;
}

fn inner(_: A, gpa: A, io: std.Io, o: api.Open, problem: *[]const u8) !api.Opened {
    const c = try family.config.Config.loadFromDir(gpa, io, o.dir);
    const capacity: i64 = o.context orelse 16384;
    if (capacity < 1 or capacity > @as(i64, @intCast(c.max_pos))) {
        problem.* = "NemoChonk CUDA: --context must be between 1 and max_position_embeddings";
        return error.NemochonkContextLimit;
    }
    const streams = requestedLanes(o);
    const cache: u64 = if (o.prompt_cache_gib) |g| @intFromFloat(g * GiB) else GiB;
    const load_vis = try api.visionGate(o.vision != null, c.vision != null);
    const vis_tokens: u32 = if (load_vis) o.vision.?.image_tokens else 0;

    const world: u32 = o.tp;
    const rank: u32 = o.rank;

    // Set NCCL_COMM_ID from --master / --master-port if provided
    if (world > 1) {
        const master_opt: ?[]const u8 = if (o.master.len > 0) o.master else null;
        try cuda.rendezvous.fromMaster(.{ .tp = world, .master = master_opt, .master_port = o.master_port }, cuda.rendezvous.Process{}, cuda.rendezvous.Process{});
        if (std.c.getenv("NCCL_COMM_ID") == null) return error.NoCommId;
        try cuda.tp_watch.start(io, rank, world);
        std.log.info("[tensorfold] nemochonk_cuda: rank {d} of {d} ({s})", .{ rank, world, o.launch_from });
    }

    const drafter_dir = if (o.drafts and world == 1) o.drafter else null;
    const use_dflash2 = (drafter_dir != null);
    const use_mtp = o.drafts and !use_dflash2 and envBool("TF_NEMOCHONK_MTP", c.mtp != null);
    const use_shortlist = envBool("TF_NEMOCHONK_SHORTLIST", true);
    const use_graphs = envBool("TF_NEMOCHONK_GRAPHS", true);
    const use_tp_graphs = envBool("TF_NEMOCHONK_TP_GRAPHS", true);
    const use_tree = envBool("TF_NEMOCHONK_TREE", family.tree_draft.fixedTreeShape() != 0);
    const roce_kb: usize = envUsize("TF_ROCE_MAX_KB", 4096);
    const dev_ord: c_int = @intCast(o.device orelse 0);

    const h = try gpa.create(Host);
    h.* = .{ .a = gpa, .io = io };
    errdefer Host.close(h);

    const t0 = std.Io.Clock.awake.now(io).nanoseconds;
    h.driver = try cuda.Driver.open();
    const d = &h.driver.?;
    h.ctx = try cuda.Context.init(d, dev_ord);
    h.stream = try cuda.Stream.init(d, true);
    h.k = try family.kernels.Kernels.load(gpa, d);

    if (world > 1) {
        var lib = try cuda.nccl.Library.open();
        errdefer lib.close();
        var id: cuda.nccl.UniqueId = undefined;
        if (rank == 0) {
            try lib.check(lib.api.ncclGetUniqueId(&id), "ncclGetUniqueId");
            cuda.tp_watch.sendId(&id.internal);
        } else {
            id.internal = try cuda.tp_watch.takeId(io);
        }
        var comm: cuda.nccl.Comm = null;
        try lib.check(lib.api.ncclCommInitRank(&comm, @intCast(world), id, @intCast(rank)), "ncclCommInitRank");
        _ = try cuda.peer_fabric_nccl.verify(d, &lib, comm, rank, world);
        h.group = .{ .lib = lib, .comm = comm, .rank = rank, .world = world };
        try h.group.?.openRoce(gpa, io, d, h.stream.?, roce_kb * 1024);
        const max_step_words = @max(@as(usize, family.backend.prefillRows(&c)) + 64, 4096);
        h.link = try family.tp.Link.init(gpa, d, &h.group.?, h.stream.?, max_step_words);
    }

    var sh = try family.shards.Shards.openEx(gpa, io, o.dir, load_vis and rank == 0);
    defer sh.deinit();

    h.model = try family.weights.Model.load(gpa, io, d, h.stream.?, &h.k.?, c, &sh, .{
        .load_mtp = use_mtp,
        .build_shortlist = use_shortlist and (use_mtp or use_dflash2),
        .load_vision = load_vis,
        .rank = rank,
        .world = world,
    });

    const tp_grp = family.tp.TpGroup{
        .rank = rank,
        .world = world,
        .group = if (h.group) |*g| g else null,
    };

    h.be_impl = try family.backend.CudaBackend.initEx(
        gpa,
        d,
        h.ctx.?,
        h.stream.?,
        &h.model.?,
        &h.k.?,
        streams,
        @intCast(capacity),
        use_mtp,
        use_graphs,
        tp_grp,
        if (h.link) |*l| l else null,
        vis_tokens,
    );
    const m = h.be_impl.?;
    m.graphs.allow_tp_graphs = use_tp_graphs;
    m.use_tree = use_tree;

    if (drafter_dir) |ddir| {
        h.dflash2 = try family.dflash2.Drafter.init(gpa, io, d, h.ctx.?, h.stream.?, &h.k.?, &h.model.?, ddir, .{
            .use_shortlist = use_shortlist,
            .shortlist_vocab = 65536,
            .tree_mode = true,
        });
        m.on_release = .{ .ctx = h.dflash2.?, .func = family.dflash2.Drafter.releaseStream };
        m.on_restore = .{ .ctx = h.dflash2.?, .func = family.dflash2.Drafter.restoreFromSnap };
        h.drafted = try lanes.drafted.Drafted.init(gpa, m.backend(), h.dflash2.?.drafter());
    }

    const boot_ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - t0)) / 1e6;
    const df_vram: u64 = if (h.dflash2) |df| df.fixedBytes() else 0;
    const total_vram = h.model.?.total_vram_bytes + m.state.total_bytes + m.scratch.total_bytes + df_vram;
    const has_roce = if (h.group) |g| (g.fast != null) else false;
    std.log.info("nemochonk_cuda: rank {d}/{d} ready in {d:.0} ms ({d:.2} GiB VRAM, exl3={}, fp8_kv={}, roce={}, ctx={d}, mtp={}, vision={}, graphs={})", .{
        rank,
        world,
        boot_ms,
        @as(f64, @floatFromInt(total_vram)) / GiB,
        h.model.?.has_exl3,
        m.state.fp8_kv,
        has_roce,
        capacity,
        use_mtp,
        load_vis,
        use_graphs,
    });

    if (world > 1) {
        try cuda.tp_watch.ready(io, .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 });
    }

    if (rank != 0) {
        m.follow(io, &h.link.?) catch |err| {
            std.log.err("nemochonk_cuda: rank {d} follower stopped ({s})", .{ rank, @errorName(err) });
            cuda.tp_watch.fail(@errorName(err));
            return err;
        };
        cuda.tp_watch.ended();
        std.log.info("nemochonk_cuda: rank {d} finished cleanly", .{rank});
        return error.FollowerDone;
    }

    if (h.link) |*l| l.asleep = cuda.tp_watch.open();

    const active_backend = if (h.drafted) |*dr| dr.backend() else m.backend();
    const model_facts = if (h.drafted) |*dr| dr.facts(m.facts()) else m.facts();
    const default_drafts: u32 = if (use_dflash2) family.backend.window - 1 else if (use_mtp) (if (use_tree) @as(u32, 7) else if (world >= 4 and c.hidden >= 4096) @as(u32, 5) else @as(u32, 4)) else 0;
    const max_drafts: u32 = @intCast(@min(envUsize("TF_NEMOCHONK_MAX_DRAFTS", default_drafts), family.backend.window - 1));
    h.config = try lanes.Config.init(gpa, model_facts, family.backend.window, max_drafts);
    h.clock = .{ .io = io };
    h.core_eng = lanes.Engine.init(gpa, &h.config.?, active_backend, h.clock.clock());

    const policy = if (world == 4 and h.model.?.has_exl3)
        (if (m.state.fp8_kv)
            "Mistral 5 Flash native CUDA SM12.1 TP=4+EP=4 (EXL3 pruned MoE + LBF11 + RoCE RDMA + MXFP8 KV + MTP)"
        else
            "Mistral 5 Flash native CUDA SM12.1 TP=4+EP=4 (EXL3 pruned MoE + LBF11 + RoCE RDMA + exact BF16 KV + MTP)")
    else if (world > 1 and h.model.?.has_exl3)
        (if (m.state.fp8_kv)
            "Mistral 5 Flash native CUDA SM12.1 TP=2+EP=2 (EXL3 pruned MoE + LBF11 + RoCE RDMA + MXFP8 KV + MTP)"
        else
            "Mistral 5 Flash native CUDA SM12.1 TP=2+EP=2 (EXL3 pruned MoE + LBF11 + RoCE RDMA + exact BF16 KV + MTP)")
    else if (use_dflash2)
        "Mistral 5 native CUDA SM12.1 (bit-exact LBF11 BF16 dense/head + exact BF16 KV + native MXFP4 experts + DFlash2 + CUDA Graphs)"
    else if (use_mtp)
        "Mistral 5 native CUDA SM12.1 (EXL3/LBF11 + exact BF16 KV + 32K UTF-8 MTP + CUDA Graphs)"
    else
        "Mistral 5 native CUDA SM12.1 (EXL3/LBF11 + exact BF16 KV + CUDA Graphs)";

    h.host = api.LaneHost.init(gpa, io, &h.core_eng.?, .{
        .name = "mistral_large5",
        .lanes = streams,
        .context_window = @intCast(capacity),
        .prefill_step = family.backend.prefillRows(&c),
        .structures = true,
        .thinking_budget = true,
        .reasoning = true,
        .prompt_cache = cache > 0,
        .warm_turns = cache > 0,
        .plain_only = !o.drafts,
        .policy = policy,
        .benchmark_ranks = world,
        .draft_sources = .{ .drafter = if (use_dflash2) .{ .kind = "DFlash2", .name = o.drafter_name orelse drafter_dir.? } else null },
    });
    h.host.?.explain = .{ .text = words };
    h.host.?.health = .{ .ctx = h, .read = Host.healthy };

    if (load_vis) {
        const vc = c.vision.?;
        const vo = o.vision.?;
        h.vis_markers = .{ vc.img_token, vc.img_break_token, vc.img_end_token };
        h.vis_max_size = vc.max_size;
        h.vis_max_tokens = vis_tokens;
        h.host.?.info_.vision = .{
            .ctx = h,
            .prepare = Host.prepareImage,
            .image_token = vc.img_token,
            .markers = &h.vis_markers,
            .part_type = "image_url",
            .image_tokens = vis_tokens,
            .max_images = vo.max_images,
            .image_share = vo.image_share,
            .explain = Host.explainImage,
        };
    }

    if (cache > 0) {
        h.cache = api.prompt_cache.Store.init(
            gpa,
            .{ .ptr = h, .vtable = &.{
                .bytes = Host.snapBytes,
                .save = Host.snapSave,
                .restore = Host.snapRestore,
                .drop = Host.snapDrop,
                .charged = Host.snapCharge,
            } },
            .{ .chunk = 2048, .min_prompt = 0, .warm = .on, .repeat_min = 1 },
            cache,
        );
        if (o.keep) |n| h.cache.?.most = @intCast(n);
        h.host.?.cache = &h.cache.?;
        h.host.?.info_.prompt_cache_capacity = .{
            .budget_bytes = cache,
            .minimum_state_bytes = Host.snapBytes(h, 1),
        };
    }

    try h.host.?.start();
    h.started = true;
    return .{ .engine = h.host.?.engine(), .close = Host.close, .ctx = h };
}

fn words(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.NemochonkContextLimit => "NemoChonk CUDA: prompt plus reply exceeds configured --context",
        error.ContextFull => "NemoChonk CUDA: sequence length exceeds configured --context",
        error.SnapshotIncompatible => "NemoChonk CUDA: cached prompt state is incompatible with current engine settings",
        error.NotNemochonkDFlash2 => "NemoChonk CUDA: --drafter directory is not a valid DFlash2DraftModel checkpoint",
        error.UnsupportedNemochonkDFlash2 => "NemoChonk CUDA: --drafter geometry does not match NemoChonk",
        error.NoVisionTower => "NemoChonk CUDA: this checkpoint has no vision encoder; serve without --vision",
        error.ImageTokensExceeded => "NemoChonk CUDA vision: total image tokens exceed --vision-image-tokens",
        else => null,
    };
}
