//! Ideogram 4.6 dev's serving host on Metal (Qwen3-VL DeepStack TE, DiT transformer and Flux.2 2D VAE resident).
const std = @import("std");
const api = @import("engine_api");
const mtl = @import("metal");
const tf = @import("tensorfold");
const id46 = @import("ideogram46_metal");
const id46_metallib = @import("ideogram46_metallib");
const tok_mod = @import("tokenizer");
const cache_fit = @import("cache_fit.zig");
const util = @import("ideogram46_metal_util.zig");
const Queue = util.Queue;
const scheduleTPairs = util.scheduleTPairs;
const fillNormalF32 = util.fillNormalF32;
const Allocator = std.mem.Allocator;

const template_before = "<|im_start|>user\n";
const template_after_t2i = "<|im_end|>\n<|im_start|>assistant\n";
const template_after_edit = "<|im_end|>\n";

const max_side: u16 = 1536;
const max_pixels: u32 = 1_572_864;
const max_steps: u32 = 50;
const max_prompt_tokens: u32 = 2048;

const max_ref_pixels: usize = 4096 * 4096;
const max_ref_tokens: usize = 20480;
const ref_patch_px: usize = 32;
const out_patch_px: usize = 16;

const llm_token_indicator: i32 = 3;
const output_image_indicator: i32 = 2;
const input_image_latent_indicator: i32 = 5;

const Job = struct {
    id: api.Id,
    request: *const api.ImageRequest,
    sink: api.Sink,
};

pub const Host = struct {
    gpa: Allocator,
    io: std.Io,
    device: mtl.Device,
    mtl_queue: mtl.Queue,
    lib: mtl.Library,
    kernels: id46.Kernels,
    encoder: *id46.Encoder,
    model: *id46.Model,
    vae: *id46.Vae,
    tokenizer: tok_mod.Tokenizer,
    before: []u32,
    after_t2i: []u32,
    after_edit: []u32,
    startup: []u8 = &.{},
    info_: api.Info = .{},
    queue: Queue = .{},
    jobs: [Queue.depth]?Job = @splat(null),
    cancelled: [Queue.depth]bool = @splat(false),
    mutex: std.Io.Mutex = .init,
    wake: std.Io.Condition = .init,
    worker: ?std.Thread = null,
    closing: bool = false,
    broken: bool = false,

    pub const vtable: api.Engine.VTable = .{
        .info = info,
        .submit = submitText,
        .submit_image = submitImage,
        .cancel = cancel,
        .status = status,
        .memory = memory,
        .drain = drain,
    };

    fn self(p: *anyopaque) *Host {
        return @ptrCast(@alignCast(p));
    }

    fn lock(h: *Host) void {
        h.mutex.lockUncancelable(h.io);
    }

    fn unlock(h: *Host) void {
        h.mutex.unlock(h.io);
    }

    fn info(p: *anyopaque) api.Info {
        return self(p).info_;
    }

    fn submitText(_: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
        return error.Closed;
    }

    fn valid(h: *const Host, r: *const api.ImageRequest) bool {
        const cap = h.info_.image.?;
        if (r.width == 0 or r.height == 0) return false;
        if (r.width % out_patch_px != 0 or r.height % out_patch_px != 0) return false;
        if (r.width > cap.max_side or r.height > cap.max_side) return false;
        if (@as(u32, r.width) * @as(u32, r.height) > cap.max_pixels) return false;
        if (r.steps < 1 or r.steps > cap.max_steps) return false;
        if (!std.math.isFinite(r.guidance) or r.guidance != 1.0) return false;
        if (r.negative.len != 0) return false;
        if (r.prompt.len == 0 or r.prompt.len > cap.max_prompt_tokens) return false;
        if (r.png.items.len != 0) return false;
        return true;
    }

    fn submitImage(p: *anyopaque, id: api.Id, r: *const api.ImageRequest, sink: api.Sink) api.ImageSubmitError!void {
        const h = self(p);
        if (!h.valid(r)) return error.InvalidRequest;
        h.lock();
        defer h.unlock();
        if (h.closing or h.broken) return error.Closed;
        if (h.queue.find(id) != null) return error.InvalidRequest;
        const slot = h.queue.admit(id) orelse return error.Busy;
        r.result.* = .{};
        h.jobs[slot] = .{ .id = id, .request = r, .sink = sink };
        h.cancelled[slot] = false;
        h.wake.signal(h.io);
    }

    fn cancel(p: *anyopaque, id: api.Id) void {
        const h = self(p);
        h.lock();
        defer h.unlock();
        if (h.queue.find(id)) |slot| h.cancelled[slot] = true;
    }

    fn status(p: *anyopaque, out: *api.Status, _: []u32) void {
        const h = self(p);
        h.lock();
        defer h.unlock();
        out.* = .{};
        out.running = @intCast(h.queue.held());
    }

    fn memory(_: *anyopaque, reset_peak: bool) ?api.Memory {
        return cache_fit.hostMemory(0, reset_peak);
    }

    pub fn stopped(h: *Host, slot: usize) bool {
        h.lock();
        defer h.unlock();
        return h.cancelled[slot] or h.closing or h.broken;
    }

    pub fn checkStop(h: *Host, slot: usize) error{Cancelled}!void {
        if (h.stopped(slot)) return error.Cancelled;
    }

    pub const CancelCtx = struct {
        host: *Host,
        slot: usize,
        fn check(ptr: *anyopaque) bool {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            return c.host.stopped(c.slot);
        }
        pub fn handle(c: *CancelCtx) id46.Model.CancelCheck {
            return .{ .ctx = c, .cancelled = check };
        }
    };

    fn run(h: *Host) void {
        while (true) {
            h.lock();
            const slot = h.queue.next() orelse {
                if (h.closing) {
                    h.unlock();
                    return;
                }
                h.wake.waitUncancelable(h.io, &h.mutex);
                h.unlock();
                continue;
            };
            const stop = h.cancelled[slot] or h.closing or h.broken;
            const broken = h.broken;
            h.unlock();
            if (stop) {
                h.finish(slot, if (broken) .failed else .cancelled, if (broken) "the picture engine failed earlier" else "");
                continue;
            }
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            h.complete(slot, h.processJob(slot));
        }
    }

    fn complete(h: *Host, slot: usize, outcome: anyerror!void) void {
        outcome catch |e| {
            if (e == error.Cancelled) {
                h.finish(slot, .cancelled, "");
                return;
            }
            h.fail(slot, e);
            return;
        };
        h.finish(slot, .stop, "");
    }

    fn processJob(h: *Host, slot: usize) !void {
        const j = h.jobs[slot].?;
        const r = j.request;
        var arena_state = std.heap.ArenaAllocator.init(h.gpa);
        defer arena_state.deinit();
        const a = arena_state.allocator();

        const is_edit = r.reference_images.len > 0;
        const after = if (is_edit) h.after_edit else h.after_t2i;
        const text_len = h.before.len + r.prompt.len + after.len;
        if (text_len > max_prompt_tokens) return error.PromptTooLong;

        const text_ids = try a.alloc(i32, text_len);
        var ti: usize = 0;
        for (h.before) |id| {
            text_ids[ti] = @intCast(id);
            ti += 1;
        }
        for (r.prompt) |id| {
            text_ids[ti] = @intCast(id);
            ti += 1;
        }
        for (after) |id| {
            text_ids[ti] = @intCast(id);
            ti += 1;
        }

        const grid_h: usize = r.height / out_patch_px;
        const grid_w: usize = r.width / out_patch_px;
        const num_img_tokens: usize = grid_h * grid_w;

        var ref_lat_all: std.ArrayList(f32) = .empty;
        var ref_grids: std.ArrayList([2]usize) = .empty;
        for (r.reference_images) |ref_bytes| {
            try h.checkStop(slot);
            var rgb = try tf.picture.decode(h.io, a, ref_bytes);
            defer rgb.deinit(a);
            const rw_f: f64 = @floatFromInt(rgb.width);
            const rh_f: f64 = @floatFromInt(rgb.height);
            var scale: f64 = @min(1.0, @sqrt(@as(f64, @floatFromInt(max_ref_pixels)) / (rw_f * rh_f)));
            scale = @min(scale, @as(f64, @floatFromInt(max_side)) / @max(rw_f, rh_f));
            const snap_w: usize = @max(ref_patch_px, @as(usize, @intFromFloat(rw_f * scale)) / ref_patch_px * ref_patch_px);
            const snap_h: usize = @max(ref_patch_px, @as(usize, @intFromFloat(rh_f * scale)) / ref_patch_px * ref_patch_px);
            const pix = if (snap_w != rgb.width or snap_h != rgb.height)
                try tf.picture.resample.resize(a, .pillow, tf.picture.resample.View.of(rgb.pixels, rgb.width, rgb.height), snap_w, snap_h)
            else
                rgb.pixels;
            const lat = try h.vae.encodeReference(a, pix, snap_w, snap_h, 3);
            try ref_lat_all.appendSlice(a, lat);
            try ref_grids.append(a, .{ snap_h / ref_patch_px, snap_w / ref_patch_px });
        }

        const num_ref: usize = ref_lat_all.items.len / id46.config.ref_in_channels;
        if (num_ref > max_ref_tokens) return error.TooManyReferenceTokens;
        const cond_len: usize = text_len + num_ref;
        const l_total: usize = cond_len + num_img_tokens;

        const ind = try a.alloc(i32, l_total);
        const pos = try a.alloc(i32, l_total * 3);

        for (0..text_len) |idx| {
            ind[idx] = llm_token_indicator;
            const p_i: i32 = @intCast(idx);
            pos[idx * 3 + 0] = p_i;
            pos[idx * 3 + 1] = p_i;
            pos[idx * 3 + 2] = p_i;
        }

        if (num_ref > 0) {
            var r_at: usize = 0;
            var next_start: isize = 0;
            var min_pos: isize = std.math.maxInt(isize);
            for (ref_grids.items) |g| {
                const gh: isize = @intCast(g[0]);
                const gw: isize = @intCast(g[1]);
                const offset: isize = next_start + 1;
                min_pos = @min(min_pos, offset);
                var rr: isize = 0;
                while (rr < gh) : (rr += 1) {
                    var cc: isize = 0;
                    while (cc < gw) : (cc += 1) {
                        const tok_idx = text_len + r_at;
                        ind[tok_idx] = input_image_latent_indicator;
                        pos[tok_idx * 3 + 0] = @intCast(offset);
                        pos[tok_idx * 3 + 1] = @intCast(rr + offset);
                        pos[tok_idx * 3 + 2] = @intCast(cc + offset);
                        r_at += 1;
                    }
                }
                next_start = offset + @max(gh, gw);
            }
            const shift: i32 = @intCast(@as(isize, @intCast(text_len)) - min_pos);
            for (0..num_ref) |k_idx| {
                const tok_idx = text_len + k_idx;
                pos[tok_idx * 3 + 0] += shift;
                pos[tok_idx * 3 + 1] += shift;
                pos[tok_idx * 3 + 2] += shift;
            }
        }

        for (0..grid_h) |gh| {
            for (0..grid_w) |gw| {
                const tok_idx = cond_len + gh * grid_w + gw;
                ind[tok_idx] = output_image_indicator;
                pos[tok_idx * 3 + 0] = id46.config.image_pos_offset;
                pos[tok_idx * 3 + 1] = id46.config.image_pos_offset + @as(i32, @intCast(gh));
                pos[tok_idx * 3 + 2] = id46.config.image_pos_offset + @as(i32, @intCast(gw));
            }
        }

        const t_pairs = try scheduleTPairs(a, r.height, r.width, r.steps);
        const z0 = try a.alloc(f32, num_img_tokens * id46.config.in_channels);
        fillNormalF32(r.seed, z0);

        try h.checkStop(slot);
        const te_buf = try h.encoder.encodeIdsDevice(text_ids);
        try h.checkStop(slot);
        try h.model.prepareStatic(
            te_buf,
            null,
            text_len,
            if (num_ref > 0) ref_lat_all.items else null,
            text_len,
            ind,
            pos,
            cond_len,
            l_total,
        );
        try h.checkStop(slot);

        const zf_got = try a.alloc(f32, num_img_tokens * id46.config.in_channels);
        var cancel_ctx: CancelCtx = .{ .host = h, .slot = slot };
        try h.model.runDiffusionCancelable(z0, t_pairs, cond_len, l_total, null, zf_got, cancel_ctx.handle());
        try h.checkStop(slot);

        const rgb = try h.vae.decodeRgb(a, zf_got, grid_h, grid_w);
        try h.checkStop(slot);
        const png_bytes = try id46.png.encode(r.alloc, rgb, r.width, r.height);
        defer r.alloc.free(png_bytes);
        try r.png.appendSlice(r.alloc, png_bytes);
        r.result.bytes = r.png.items.len;
    }

    fn finish(h: *Host, slot: usize, reason: api.Reason, message: []const u8) void {
        h.lock();
        const job = h.jobs[slot].?;
        h.jobs[slot] = null;
        h.queue.release(slot);
        h.unlock();
        job.request.result.reason = reason;
        job.sink.event(job.sink.ctx, job.id, &.{ .finished = .{ .reason = reason, .message = message } });
    }

    fn fail(h: *Host, slot: usize, e: anyerror) void {
        if (e == error.PromptTooLong or e == error.TooManyReferenceTokens or e == error.InvalidReferenceSize or e == error.Invalid or e == error.Oversized or e == error.Animated or e == error.InvalidTokenId) {
            return h.finish(slot, .failed, @errorName(e));
        }
        if (e != error.OutOfMemory and e != error.NoBuffer) {
            h.lock();
            h.broken = true;
            h.unlock();
            std.log.err("ideogram46 metal: pass failed ({s}); serving stopped", .{@errorName(e)});
        }
        h.finish(slot, .failed, @errorName(e));
    }

    fn drain(p: *anyopaque) void {
        const h = self(p);
        h.lock();
        h.closing = true;
        h.wake.signal(h.io);
        h.unlock();
        if (h.worker) |t| t.join();
        h.worker = null;
    }

    pub fn close(p: *anyopaque) void {
        const h = self(p);
        drain(p);
        h.model.deinit();
        h.vae.deinit();
        h.encoder.deinit();
        h.tokenizer.deinit();
        h.gpa.free(h.before);
        h.gpa.free(h.after_t2i);
        h.gpa.free(h.after_edit);
        if (h.startup.len > 0) h.gpa.free(h.startup);
        h.kernels.deinit();
        h.lib.deinit();
        h.mtl_queue.deinit();
        h.device.deinit();
        h.gpa.destroy(h);
    }
};

pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (tf.pipeline_registry.mossImageRefusal(o)) |why| {
        problem.* = why;
        return null;
    }
    if (id46_metallib.bytes.len == 0) {
        problem.* = "Ideogram 4.6 Metal engine was built without compiled Metal shaders";
        return null;
    }
    return openCheckpoint(gpa, io, o.dir) catch |e| {
        problem.* = switch (e) {
            error.FileNotFound => try std.fmt.allocPrint(a, "Ideogram 4.6 needs transformer/, text_encoder/, tokenizer/, vae/ and scheduler/ under {s}", .{o.dir}),
            else => try std.fmt.allocPrint(a, "cannot load Ideogram 4.6 checkpoint on Metal ({s})", .{@errorName(e)}),
        };
        return null;
    };
}

fn openCheckpoint(gpa: Allocator, io: std.Io, dir: []const u8) !api.Opened {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();

    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const te_dir = try std.fs.path.join(a, &.{ dir, "text_encoder" });
    const tok_json = try std.fs.path.join(a, &.{ dir, "tokenizer", "tokenizer.json" });
    const dit_dir = try std.fs.path.join(a, &.{ dir, "transformer" });
    const vae_path = try std.fs.path.join(a, &.{ dir, "vae", "diffusion_pytorch_model.safetensors" });

    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.* = .{
        .gpa = gpa,
        .io = io,
        .device = undefined,
        .mtl_queue = undefined,
        .lib = undefined,
        .kernels = undefined,
        .encoder = undefined,
        .model = undefined,
        .vae = undefined,
        .tokenizer = undefined,
        .before = &.{},
        .after_t2i = &.{},
        .after_edit = &.{},
    };

    h.device = try mtl.Device.init();
    errdefer h.device.deinit();
    h.mtl_queue = h.device.queue4() catch try h.device.queue();
    errdefer h.mtl_queue.deinit();
    h.lib = try mtl.Library.fromBytes(h.device, id46_metallib.bytes);
    errdefer h.lib.deinit();
    h.kernels = try id46.Kernels.init(h.device, h.lib);
    errdefer h.kernels.deinit();

    h.encoder = try id46.Encoder.load(gpa, io, h.device, h.mtl_queue, &h.kernels, te_dir);
    errdefer h.encoder.deinit();
    h.model = try id46.Model.load(gpa, io, h.device, h.mtl_queue, &h.kernels, dit_dir);
    errdefer h.model.deinit();
    h.vae = try id46.Vae.load(gpa, io, h.device, h.mtl_queue, h.lib, &h.kernels, vae_path);
    errdefer h.vae.deinit();
    h.tokenizer = try tok_mod.loadTokenizer(io, gpa, tok_json);
    errdefer h.tokenizer.deinit();

    h.before = try h.tokenizer.encode(gpa, template_before);
    errdefer gpa.free(h.before);
    h.after_t2i = try h.tokenizer.encode(gpa, template_after_t2i);
    errdefer gpa.free(h.after_t2i);
    h.after_edit = try h.tokenizer.encode(gpa, template_after_edit);
    errdefer gpa.free(h.after_edit);

    const dev_name = std.mem.span(h.device.name());
    const mode_label = if (h.kernels.hasNax()) "bf16, Metal 4 NAX" else "bf16, Metal 3";
    h.startup = try std.fmt.allocPrint(gpa, "{s}: Ideogram 4.6 dev resident ({s}); 1 picture at a time, {d} held; generations + edits", .{ dev_name, mode_label, Queue.depth });
    errdefer gpa.free(h.startup);

    h.info_ = .{
        .name = "Ideogram-4.6-dev",
        .text_generation = false,
        .lanes = 1,
        .plain_only = true,
        .image = .{
            .max_side = max_side,
            .max_pixels = max_pixels,
            .max_steps = max_steps,
            .max_prompt_tokens = max_prompt_tokens,
            .default_steps = 12,
            .default_guidance = 1.0,
            .supports_cfg = false,
            .edits = true,
        },
        .startup = h.startup,
    };
    h.worker = try std.Thread.spawn(.{}, Host.run, .{h});
    return .{ .engine = .{ .ctx = h, .vtable = &Host.vtable }, .ctx = h, .close = Host.close };
}

test {
    _ = util;
}
