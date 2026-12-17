//! Mistral 5 (NemoChonk) on one Metal device through the shared lane host.
const std = @import("std");
const mtl = @import("metal");
const api = @import("engine_api");
const tf = @import("tensorfold");
const lanes = tf.lanes;
const family = tf.mistral5;
const A = std.mem.Allocator;
const GiB: u64 = 1 << 30;

const Host = struct {
    a: A,
    metal: *family.backend.Metal,
    warm: mtl.keepalive.Target = undefined,
    config: lanes.Config,
    clock: lanes.backend.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,
    startup: []const u8,
    started: bool = false,

    fn close(ptr: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        if (h.started) h.host.stop();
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
    if (o.vision != null) return "Mistral 5: image input is not supported by this text adapter yet";
    if (o.kv8 or o.prompt_int8) return "Mistral 5: retains BF16 caches and activations; serve without --kv-cache fp8";
    if (o.drafter != null or o.mtp_drafts != null or o.mtp_confidence != null) return "Mistral 5: external drafters and MTP are not wired yet";
    if (o.learn != null or o.learn_conversations or o.recall or o.record != null or o.spill != .off) return "Mistral 5: learned states and disk spill are not implemented";
    if (o.loops != null) return "Mistral 5: --loops is not applicable";
    if (o.speed_up != null or o.policy.len != 0) return "Mistral 5: --speed-up and --policy are unsupported";
    const count = requestedLanes(o);
    if (count == 0 or count > 8) return "Mistral 5: --parallel must be 1 through 8";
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

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const m = try family.backend.Metal.init(gpa, io, o.dir, streams, capacity);
    errdefer m.deinit();

    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    const q8_bytes: u64 = if (m.q8) |qs| qs.bytes else 0;
    const mode_label: []const u8 = if (m.q8 != null) "MXFP4/BF16+Q8" else "MXFP4/BF16";
    const startup = try std.fmt.allocPrint(
        gpa,
        "Metal: Mistral 5 (NemoChonk) {s}; {d} stream(s), context {d}, {d:.2} GiB weights (+{d:.2} GiB Q8), {d:.2} GiB state, {d:.2} GiB scratch",
        .{
            mode_label,
            streams,
            capacity,
            @as(f64, @floatFromInt(m.model.total_bytes)) / GiB,
            @as(f64, @floatFromInt(q8_bytes)) / GiB,
            @as(f64, @floatFromInt(m.state_bytes)) / GiB,
            @as(f64, @floatFromInt(m.scratch.total_bytes)) / GiB,
        },
    );
    errdefer gpa.free(startup);

    var config = try lanes.Config.init(gpa, m.facts(), 1, 0);
    errdefer config.deinit(gpa);

    h.* = .{
        .a = gpa,
        .metal = m,
        .config = config,
        .clock = .{ .io = io },
        .core = undefined,
        .host = undefined,
        .startup = startup,
    };
    h.core = lanes.Engine.init(gpa, &h.config, m.backend(), h.clock.clock());
    errdefer h.core.deinit();
    h.host = api.LaneHost.init(gpa, io, &h.core, .{
        .name = "mistral_large5",
        .lanes = streams,
        .context_window = capacity,
        .prefill_step = family.backend.gpu_rows,
        .structures = false,
        .thinking_budget = false,
        .reasoning = true,
        .reasoning_optional = true,
        .prompt_cache = false,
        .plain_only = true,
        .loop_guard = false,
        .answer_limit = false,
        .startup = h.startup,
    });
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
