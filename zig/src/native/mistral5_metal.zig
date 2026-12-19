//! Mistral 5 (NemoChonk) on one Metal device through the shared lane host.
const std = @import("std");
const mtl = @import("metal");
const api = @import("engine_api");
const tf = @import("tensorfold");
const lanes = tf.lanes;
const family = tf.mistral5;
const cache_fit = @import("cache_fit.zig");
const A = std.mem.Allocator;
const GiB: u64 = 1 << 30;

const Host = struct {
    a: A,
    io: std.Io,
    metal: *family.backend.Metal,
    warm: mtl.keepalive.Target = undefined,
    config: lanes.Config,
    clock: lanes.backend.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,
    cache: ?api.prompt_cache.Store = null,
    startup: []const u8,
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
        const pic = tf.picture;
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
            // Shrink longest edge preserving aspect ratio until within the per-image token cap.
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
        // Emit one piece per merged row ending in [IMG_BREAK], and [IMG_END] on the final row.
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
            error.ImageTooSmall => "Mistral 5 vision needs each image side to be at least 1 pixel",
            error.ImageTokensExceeded => "Mistral 5 vision: image exceeds the per-image token budget (--vision-image-tokens)",
            else => tf.picture.decoderProblem(err),
        };
    }

    fn close(ptr: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        if (h.started) h.host.stop();
        if (h.cache) |*store| store.deinit();
        h.core.deinit();
        h.config.deinit(h.a);
        h.metal.deinit();
        h.a.free(h.startup);
        h.a.destroy(h);
    }

    fn halt(ptr: *anyopaque, reason: []const u8) void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        h.host.halt(reason);
    }

    fn healthy(ptr: *anyopaque) bool {
        const h: *Host = @ptrCast(@alignCast(ptr));
        return h.metal.healthy.load(.acquire);
    }
};

fn requestedLanes(o: api.Open) u32 {
    return @import("automatic_lanes").bounded(o.lanes, o.lanes_fixed, 8);
}

pub fn refusal(a: A, o: api.Open) !?[]const u8 {
    if (try o.slideRefusal(a, "Macs")) |why| return why;
    if (o.tp != 1 or o.rank != 0) return "Mistral 5: serves one Metal device (--tp 1 --rank 0)";
    if (o.device) |id| if (id != 0) return "Mistral 5: serves the default Metal device only";
    if (o.kv8 or o.prompt_int8) return "Mistral 5: retains BF16 caches and activations; serve without --kv-cache fp8";
    if (o.drafter != null or o.mtp_confidence != null) return "Mistral 5: external drafters and --mtp-confidence are unsupported; use built-in MTP (--mtp-drafts 0..3)";
    if (o.mtp_drafts) |n| if (n > 3) return "Mistral 5: --mtp-drafts must be 0 through 3";
    if (o.learn != null or o.learn_conversations or o.recall or o.record != null or o.spill != .off) return "Mistral 5: learned states and disk spill are not implemented";
    if (o.loops != null) return "Mistral 5: --loops is not applicable";
    if (o.speed_up != null or o.policy.len != 0) return "Mistral 5: --speed-up and --policy are unsupported";
    const count = requestedLanes(o);
    if (count == 0 or count > 8) return "Mistral 5: --parallel must be 1 through 8";
    if (o.keep) |n| if (n < 0) return "Mistral 5: --checkpoint-slots must be nonnegative";
    if (o.prompt_cache_gib) |n| if (!std.math.isFinite(n) or n < 0 or n > 1024) return "Mistral 5: --prompt-cache-gib must be a finite budget from 0 through 1024";
    return null;
}

pub fn open(a: A, gpa: A, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (try refusal(a, o)) |why| {
        problem.* = why;
        return null;
    }
    return inner(a, gpa, io, o, problem) catch |err| {
        if (err == error.OutOfMemory) return err;
        if (problem.*.len == 0) problem.* = try std.fmt.allocPrint(a, "Mistral 5: failed to open checkpoint ({s})", .{@errorName(err)});
        return null;
    };
}

fn inner(a: A, gpa: A, io: std.Io, o: api.Open, problem: *[]const u8) !api.Opened {
    const p_path = try std.fs.path.join(a, &.{ o.dir, "params.json" });
    defer a.free(p_path);
    const p_bytes = try std.Io.Dir.cwd().readFileAlloc(io, p_path, a, .limited(4 << 20));
    defer a.free(p_bytes);
    const c = try family.config.parse(a, p_bytes);

    const capacity_i: i64 = o.context orelse @min(@as(i64, c.max_position_embeddings), 131072);
    if (capacity_i < 1 or capacity_i > c.max_position_embeddings) {
        problem.* = try std.fmt.allocPrint(a, "Mistral 5: --context must be 1 through {d}", .{c.max_position_embeddings});
        return error.Mistral5ContextLimit;
    }
    const capacity: u32 = @intCast(capacity_i);
    const streams = requestedLanes(o);

    const load_vis = api.visionGate(o.vision != null, c.has_vision) catch |err| {
        if (api.visionWords("this Mistral 5 checkpoint", err)) |w| problem.* = w;
        return err;
    };
    const vis_tokens: u32 = if (o.vision) |v| v.image_tokens else 0;
    const vis_max_images: u32 = if (o.vision) |v| v.max_images else 0;
    if (load_vis and (vis_tokens == 0 or vis_tokens > capacity or vis_max_images == 0 or vis_max_images > 64)) {
        problem.* = "Mistral 5: --vision-image-tokens must be 1..context and --vision-max-images must be 1..64";
        return error.Mistral5VisionLimits;
    }
    if (o.mtp_drafts) |n| if (n > 0 and (!c.has_mtp or n > c.mtp_depth)) {
        problem.* = if (!c.has_mtp)
            "--mtp-drafts: this Mistral 5 checkpoint has no MTP head"
        else
            try std.fmt.allocPrint(a, "--mtp-drafts: this Mistral 5 checkpoint supports at most {d}", .{c.mtp_depth});
        return error.Mistral5MtpLimits;
    };
    const load_mtp = o.drafts and c.has_mtp and (o.mtp_drafts orelse c.mtp_depth) > 0;

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const m = try family.backend.Metal.initWith(gpa, io, o.dir, streams, capacity, .{
        .load_mtp = load_mtp,
        .mtp_depth = o.mtp_drafts,
        .load_vision = load_vis,
        .vis_image_tokens = vis_tokens,
    });
    errdefer m.deinit();

    var cache_why: []const u8 = "";
    const cache_plan = cache_fit.budgetBeside(
        o.prompt_cache_gib,
        o.prompt_cache_over_cap,
        m.device.maxWorkingSet() -| m.device.allocated() -| cache_fit.MARGIN,
        0,
        a,
        &cache_why,
        "",
    ) catch |err| {
        if (err == error.CacheOverCap) problem.* = cache_why;
        return err;
    };

    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    const q8_bytes: u64 = if (m.q8) |qs| qs.bytes else 0;
    const vis_sc_bytes: u64 = if (m.vis_scratch) |vs| vs.bytes else 0;
    const mode_label: []const u8 = switch (m.q8_mode) {
        .q4a_lm => "MXFP4/BF16+Q4a-lm",
        .q4a_g64 => "MXFP4/BF16+Q4a-g64",
        .q4a => "MXFP4/BF16+Q4a",
        .q4_ffn, .q4_gdp_ffn, .q4_aggr => "MXFP4/BF16+Q4",
        .q8 => "MXFP4/BF16+Q8",
        .none => "MXFP4/BF16",
    };
    const startup = try std.fmt.allocPrint(
        gpa,
        "Metal: Mistral 5 (NemoChonk) {s}; {d} stream(s), context {d}, mtp={d}, vision={s}, cache={d:.1} GiB, {d:.2} GiB weights (+{d:.2} GiB Q8), {d:.2} GiB state, {d:.2} GiB scratch",
        .{
            mode_label,
            streams,
            capacity,
            m.mtp_depth,
            if (load_vis) "on" else "off",
            @as(f64, @floatFromInt(cache_plan.budget_bytes)) / GiB,
            @as(f64, @floatFromInt(m.model.total_bytes)) / GiB,
            @as(f64, @floatFromInt(q8_bytes)) / GiB,
            @as(f64, @floatFromInt(m.state_bytes)) / GiB,
            @as(f64, @floatFromInt(m.scratch.total_bytes + vis_sc_bytes)) / GiB,
        },
    );
    errdefer gpa.free(startup);

    var config = try lanes.Config.init(gpa, m.facts(), 1 + m.mtp_depth, m.mtp_depth);
    errdefer config.deinit(gpa);

    h.* = .{
        .a = gpa,
        .io = io,
        .metal = m,
        .config = config,
        .clock = .{ .io = io },
        .core = undefined,
        .host = undefined,
        .cache = null,
        .startup = startup,
        .vis_markers = .{ c.vis_img_token, c.vis_img_break_token, c.vis_img_end_token },
        .vis_max_size = c.vis_max_size,
        .vis_max_tokens = vis_tokens,
    };
    h.core = lanes.Engine.init(gpa, &h.config, m.backend(), h.clock.clock());
    errdefer h.core.deinit();
    h.host = api.LaneHost.init(gpa, io, &h.core, .{
        .name = "mistral_large5",
        .lanes = streams,
        .context_window = capacity,
        .prefill_step = family.backend.gpu_rows,
        .structures = true,
        .thinking_budget = true,
        .reasoning = true,
        .reasoning_optional = true,
        .prompt_cache = cache_plan.budget_bytes > 0,
        .warm_turns = cache_plan.budget_bytes > 0,
        .plain_only = (m.mtp_depth == 0),
        .loop_guard = false,
        .answer_limit = false,
        .startup = h.startup,
    });
    h.host.info_.prompt_cache_plan = cache_plan;
    if (cache_plan.budget_bytes > 0) {
        const S = family.snapshot;
        const rules: api.prompt_cache.Rules = .{
            .lookahead = 1,
            .chunk = family.backend.gpu_rows,
            .warm = .on,
            .min_prompt = 0,
            .repeat_min = 1,
        };
        h.cache = api.prompt_cache.Store.init(gpa, .{
            .ptr = m,
            .vtable = &.{
                .bytes = S.snapBytes,
                .save = S.snapSave,
                .restore = S.snapRestore,
                .drop = S.snapDrop,
                .charged = S.snapCharged,
            },
        }, rules, cache_plan.budget_bytes);
        if (o.keep) |n| h.cache.?.most = @intCast(n);
        h.host.cache = &h.cache.?;
        h.host.info_.prompt_cache_capacity = .{
            .budget_bytes = cache_plan.budget_bytes,
            .minimum_state_bytes = S.snapBytes(m, 1),
        };
    }
    errdefer if (h.cache) |*store| store.deinit();
    h.host.advertiseCache(if (h.cache) |*store| store else null);
    if (load_vis) {
        h.host.info_.vision = .{
            .ctx = h,
            .prepare = Host.prepareImage,
            .image_token = c.vis_img_token,
            .markers = &h.vis_markers,
            .part_type = "image_url",
            .image_tokens = vis_tokens,
            .max_images = vis_max_images,
            .image_share = o.vision.?.image_share,
            .explain = Host.explainImage,
        };
    }
    h.host.info_.answer_limit = false;
    h.host.info_.loop_guard = false;
    h.host.health = .{ .ctx = h, .read = Host.healthy };
    h.warm = .{ .queue = m.queue, .sets = &m.resident_arr, .scratch = m.keep_buf };
    try h.warm.drain();
    h.host.keepalive_target = .{ .ctx = &h.warm, .tick = mtl.keepalive.Target.tick };
    try h.host.start();
    h.started = true;
    return .{ .engine = h.host.engine(), .close = Host.close, .halt = Host.halt, .ctx = h };
}
