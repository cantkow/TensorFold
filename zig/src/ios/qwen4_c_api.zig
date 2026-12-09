//! C ABI bridge exposing TensorFold's Metal 4 Qwen4 engine and iOS/iPadOS hardware probes to Swift.
const std = @import("std");
const builtin = @import("builtin");
const M = @import("metal");
const F = @import("qwen4").family;
const L = @import("lanes");
const Tok = @import("tokenizer");
const sys = @import("sys");
const ios_io = @import("ios_io.zig");
const vl = @import("core").qwen_vl;

/// Enable Metal 4 command queues & NAX residency tracking in zig/src/metal/metal4.zig.
pub const tf_metal4 = true;

/// Route std.debug I/O through our iOS-safe POSIX std.Io so Zig 0.17 never instantiates Io.Threaded.spawnDarwin.
pub const std_options_debug_threaded_io: ?*std.Io.Threaded = null;
pub const std_options_debug_io: std.Io = ios_io.io();

pub const std_options: std.Options = .{
    .logFn = iosLogFn,
};

fn iosLogFn(
    comptime level: std.log.Level,
    comptime scope: @EnumLiteral(),
    comptime format: []const u8,
    args: anytype,
) void {
    var buf: [1024]u8 = undefined;
    const msg = std.fmt.bufPrint(&buf, "[tf/{s}/{s}] " ++ format ++ "\n", .{ @tagName(level), @tagName(scope) } ++ args) catch return;
    _ = std.c.write(2, msg.ptr, msg.len);
}

const G = F.metal_gpu.Gpu(M);
const B = G.Storage;
const E = F.engine.Engine(G);
const D = F.metal_draw.Drawer(M, L, B);

extern "c" fn os_proc_available_memory() usize;
extern "c" fn proc_pid_rusage(pid: c_int, flavor: c_int, buffer: *anyopaque) c_int;
extern "c" fn getpid() c_int;
extern "c" fn pread(fd: c_int, buf: *anyopaque, count: usize, offset: i64) isize;
extern "c" fn malloc_zone_pressure_relief(zone: ?*anyopaque, goal: usize) usize;

fn releaseHeapPressure() void {
    if (comptime builtin.os.tag.isDarwin()) {
        _ = malloc_zone_pressure_relief(null, 0);
    }
}

fn procAvailableMemory() u64 {
    if (comptime builtin.os.tag == .ios) {
        return @intCast(os_proc_available_memory());
    }
    return sys.memory_policy.available() orelse 0;
}

fn physFootprint() u64 {
    if (comptime builtin.os.tag.isDarwin()) {
        var info: [43]u64 = undefined;
        if (proc_pid_rusage(getpid(), 4, &info) == 0) return info[9];
    }
    return 0;
}

fn physicalMemory() u64 {
    if (comptime builtin.os.tag.isDarwin()) {
        const pi = M.objc.msg(M.objc.Id, M.objc.class("NSProcessInfo"), "processInfo", .{});
        return M.objc.msg(u64, pi, "physicalMemory", .{});
    }
    return 0;
}

fn copyCStr(dst: []u8, src: []const u8) void {
    if (dst.len == 0) return;
    const n = @min(dst.len - 1, src.len);
    @memcpy(dst[0..n], src[0..n]);
    dst[n] = 0;
}

fn writeErr(err_buf: ?[*]u8, err_cap: usize, comptime fmt: []const u8, args: anytype) void {
    const p = err_buf orelse return;
    if (err_cap == 0) return;
    const slice = p[0..err_cap];
    const written = std.fmt.bufPrint(slice[0 .. err_cap - 1], fmt, args) catch slice[0 .. err_cap - 1];
    slice[written.len] = 0;
}

pub const TfIosDeviceInfo = extern struct {
    device_name: [128]u8 = @splat(0),
    arch_name: [64]u8 = @splat(0),
    gpu_generation: u32 = 0,
    has_tensor_units: u32 = 0,
    has_metal4: u32 = 0,
    os_major: i32 = 0,
    os_minor: i32 = 0,
    os_patch: i32 = 0,
    recommended_max_working_set: u64 = 0,
    max_buffer_length: u64 = 0,
    current_allocated_size: u64 = 0,
    physical_memory: u64 = 0,
    proc_available_memory: u64 = 0,
    phys_footprint: u64 = 0,
    shaders_passed: u32 = 0,
    shaders_total: u32 = 0,
    shader_compile_ms: f64 = 0,
    shader_report: [2048]u8 = @splat(0),
};

pub const TfIosMemoryRampResult = extern struct {
    target_mb: u64 = 0,
    allocated_mb: u64 = 0,
    metal_allocated_at_peak: u64 = 0,
    proc_available_before: u64 = 0,
    proc_available_at_peak: u64 = 0,
    proc_available_after: u64 = 0,
    phys_footprint_at_peak: u64 = 0,
    stopped_by_headroom: u32 = 0,
    stopped_by_alloc_fail: u32 = 0,
};

pub const TfIosNvmeBenchResult = extern struct {
    file_size_bytes: u64 = 0,
    ple_4kb_avg_us: f64 = 0,
    ple_4kb_iops: f64 = 0,
    expert_768kb_avg_ms: f64 = 0,
    expert_768kb_mb_s: f64 = 0,
    status: i32 = 0,
    error_msg: [256]u8 = @splat(0),
};

pub const TfQwen4OpenParams = extern struct {
    model_dir: [*:0]const u8,
    context_len: u32 = 8192,
    max_batch_rows: u32 = 256,
    expert_cache_mb: u32 = 0,
    use_q8_backbone: u32 = 0,
    pread_mode: u32 = 1,
};

pub const TfQwen4GenParams = extern struct {
    prompt: [*:0]const u8,
    system_prompt: ?[*:0]const u8 = null,
    max_new_tokens: u32 = 512,
    temperature: f32 = 0.7,
    top_p: f32 = 0.9,
    top_k: u32 = 20,
    presence_penalty: f32 = 0.0,
    enable_thinking: u32 = 0,
    raw_prompt: u32 = 0,
    seed: u64 = 42,
};

pub const TfQwen4Image = extern struct {
    rgb: [*]const u8,
    width: u32,
    height: u32,
    max_tokens: u32 = 0,
};

pub const TfQwen4GenStats = extern struct {
    prompt_tokens: u32 = 0,
    generated_tokens: u32 = 0,
    prefill_ms: f64 = 0,
    decode_ms: f64 = 0,
    prefill_tok_s: f64 = 0,
    decode_tok_s: f64 = 0,
    expert_cache_hits: u64 = 0,
    expert_cache_misses: u64 = 0,
    expert_io_ms: f64 = 0,
    ple_reads: u64 = 0,
    ple_io_ms: f64 = 0,
    metal_allocated_bytes: u64 = 0,
    proc_available_bytes: u64 = 0,
    phys_footprint_bytes: u64 = 0,
};

pub const TfQwen4MemoryStats = extern struct {
    metal_allocated_bytes: u64 = 0,
    proc_available_bytes: u64 = 0,
    phys_footprint_bytes: u64 = 0,
    expert_cache_slots_used: u64 = 0,
    expert_cache_slots_total: u64 = 0,
    expert_cache_bytes: u64 = 0,
    expert_cache_hits: u64 = 0,
    expert_cache_misses: u64 = 0,
    resident_all_experts: u32 = 0,
    context_capacity: u32 = 0,
    current_pos: u32 = 0,
};

pub const TfTokenCallback = ?*const fn (
    utf8_bytes: [*]const u8,
    utf8_len: usize,
    token_id: u32,
    is_thinking: u32,
    user_ctx: ?*anyopaque,
) callconv(.c) c_int;

pub const TfLoadProgressCallback = ?*const fn (
    stage: [*:0]const u8,
    progress_0_to_1: f32,
    detail: [*:0]const u8,
    user_ctx: ?*anyopaque,
) callconv(.c) void;

export fn tf_ios_probe_device(out_opt: ?*TfIosDeviceInfo, compile_shaders: c_int) callconv(.c) c_int {
    const out = out_opt orelse return -1;
    out.* = .{};
    const pool = M.objc.Pool.push();
    defer pool.pop();

    const ver = M.objc.osVersion();
    out.os_major = @intCast(ver.major);
    out.os_minor = @intCast(ver.minor);
    out.os_patch = @intCast(ver.patch);
    out.physical_memory = physicalMemory();
    out.proc_available_memory = procAvailableMemory();
    out.phys_footprint = physFootprint();

    const device = M.Device.init() catch return -2;
    defer device.deinit();

    copyCStr(&out.device_name, std.mem.span(device.name()));
    if (device.responds("architecture")) {
        if (M.objc.msg(?M.objc.Id, device.id, "architecture", .{})) |arch| {
            copyCStr(&out.arch_name, std.mem.span(M.objc.utf8(M.objc.msg(M.objc.Id, arch, "name", .{}))));
        }
    }
    out.gpu_generation = device.generation();
    out.has_tensor_units = @intFromBool(device.tensorUnits());
    out.has_metal4 = @intFromBool(device.hasMetal4());
    out.recommended_max_working_set = device.maxWorkingSet();
    out.max_buffer_length = device.maxBufferLength();
    out.current_allocated_size = device.allocated();

    if (compile_shaders != 0) {
        const t0 = M.clock.seconds();
        const opts = M.CompileOptions.mlx();
        const checks = [_]struct { name: []const u8, src: []const u8 }{
            .{ .name = "bf16_proj", .src = F.metal_bf16.source },
            .{ .name = "bf16_nax", .src = F.metal_bf16.nax_source },
            .{ .name = "q8_proj", .src = F.metal_q8.source },
            .{ .name = "moe_exl3", .src = F.metal_exl3.source },
            .{ .name = "moe_exl3_nax", .src = F.metal_exl3.nax_source },
            .{ .name = "qsa_flash_nax", .src = F.metal_attention.flash_nax_source },
            .{ .name = "gdn_fast", .src = F.metal_gdn.fast_source },
            .{ .name = "gdn_chunk_nax", .src = F.metal_gdn.chunk_nax_source },
        };
        out.shaders_total = checks.len;
        var pos: usize = 0;
        for (checks) |ck| {
            const st = M.clock.seconds();
            const ok = blk: {
                const lib = M.Library.fromSourceNoLog(device, ck.src, opts) catch break :blk false;
                lib.deinit();
                break :blk true;
            };
            const dt_ms = (M.clock.seconds() - st) * 1000.0;
            if (ok) out.shaders_passed += 1;
            const line = std.fmt.bufPrint(
                out.shader_report[pos .. out.shader_report.len - 1],
                "{s}: {s} ({d:.1} ms)\n",
                .{ ck.name, if (ok) "OK" else "FAIL", dt_ms },
            ) catch break;
            pos += line.len;
        }
        out.shader_report[pos] = 0;
        out.shader_compile_ms = (M.clock.seconds() - t0) * 1000.0;
    }
    return 0;
}

export fn tf_ios_probe_memory_ramp(
    max_mb: u64,
    min_headroom_mb: u64,
    out_opt: ?*TfIosMemoryRampResult,
) callconv(.c) c_int {
    const out = out_opt orelse return -1;
    out.* = .{};
    const pool = M.objc.Pool.push();
    defer pool.pop();

    const device = M.Device.init() catch return -2;
    defer device.deinit();

    const step_mb: u64 = 128;
    const step_bytes: usize = step_mb * 1024 * 1024;
    const cap_mb = if (max_mb == 0) 12288 else max_mb;
    const headroom_bytes = (if (min_headroom_mb < 512) @as(u64, 512) else min_headroom_mb) * 1024 * 1024;
    out.target_mb = cap_mb;
    out.proc_available_before = procAvailableMemory();

    var bufs: [256]M.Buffer = undefined;
    var count: usize = 0;
    defer {
        for (bufs[0..count]) |b| b.deinit();
    }

    while (count < bufs.len and count * step_mb < cap_mb) {
        const avail_now = procAvailableMemory();
        if (avail_now > 0 and avail_now <= headroom_bytes + step_bytes) {
            out.stopped_by_headroom = 1;
            break;
        }
        const b = device.buffer(step_bytes, M.ResourceOptions.shared) catch {
            out.stopped_by_alloc_fail = 1;
            break;
        };
        // Touch 1 byte per 16 KB page so physical pages are faulted in cleanly.
        const ptr = b.contents();
        var off: usize = 0;
        while (off < step_bytes) : (off += 16384) {
            ptr[off] = @truncate(count +% (off >> 14));
        }
        bufs[count] = b;
        count += 1;
        out.allocated_mb = count * step_mb;
        out.metal_allocated_at_peak = device.allocated();
        out.proc_available_at_peak = procAvailableMemory();
        out.phys_footprint_at_peak = physFootprint();
    }

    for (bufs[0..count]) |b| b.deinit();
    count = 0;
    out.proc_available_after = procAvailableMemory();
    return 0;
}

export fn tf_ios_probe_nvme_pread(
    scratch_dir_z: ?[*:0]const u8,
    size_mb: u32,
    out_opt: ?*TfIosNvmeBenchResult,
) callconv(.c) c_int {
    const out = out_opt orelse return -1;
    out.* = .{};
    const dir = if (scratch_dir_z) |p| std.mem.span(p) else {
        copyCStr(&out.error_msg, "null scratch_dir");
        out.status = -1;
        return -1;
    };
    const mb: usize = @max(@as(usize, 16), @min(@as(usize, 256), size_mb));
    const total_bytes: usize = mb * 1024 * 1024;
    out.file_size_bytes = total_bytes;

    var path_buf: [512]u8 = undefined;
    const path_slice = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/tf_nvme_probe.bin", .{dir}) catch {
        copyCStr(&out.error_msg, "path too long");
        out.status = -2;
        return -2;
    };
    path_buf[path_slice.len] = 0;
    const path: [:0]const u8 = path_buf[0..path_slice.len :0];

    const a = std.heap.c_allocator;
    const chunk_len: usize = 1024 * 1024;
    const chunk = a.alloc(u8, chunk_len) catch {
        copyCStr(&out.error_msg, "oom");
        out.status = -3;
        return -3;
    };
    defer a.free(chunk);
    for (chunk, 0..) |*byte, i| byte.* = @truncate(i *% 131 +% 17);

    const wfd = std.c.open(path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
    if (wfd < 0) {
        copyCStr(&out.error_msg, "open write failed");
        out.status = -4;
        return -4;
    }
    var written: usize = 0;
    while (written < total_bytes) : (written += chunk_len) {
        if (std.c.write(wfd, chunk.ptr, chunk_len) != @as(isize, @intCast(chunk_len))) {
            _ = std.c.close(wfd);
            _ = std.c.unlink(path.ptr);
            copyCStr(&out.error_msg, "write failed");
            out.status = -5;
            return -5;
        }
    }
    _ = std.c.close(wfd);
    defer _ = std.c.unlink(path.ptr);

    const rfd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (rfd < 0) {
        copyCStr(&out.error_msg, "open read failed");
        out.status = -6;
        return -6;
    }
    defer _ = std.c.close(rfd);
    // F_NOCACHE (48) on Darwin measures real uncached NVMe reads.
    _ = std.c.fcntl(rfd, 48, @as(c_int, 1));

    var rng = std.Random.DefaultPrng.init(0x5446_494F_5331);
    const rand = rng.random();

    // 1. Random 4 KB PLE-sized preads (200 iterations).
    var buf4k: [4096]u8 align(16) = undefined;
    const n4k: usize = 200;
    const max_off_4k = (total_bytes - 4096) / 4096;
    const t0 = M.clock.seconds();
    for (0..n4k) |_| {
        const off: i64 = @intCast(rand.uintLessThan(usize, max_off_4k) * 4096);
        if (pread(rfd, &buf4k, buf4k.len, off) != 4096) {
            copyCStr(&out.error_msg, "pread 4k failed");
            out.status = -7;
            return -7;
        }
    }
    const dt4k = M.clock.seconds() - t0;
    out.ple_4kb_avg_us = (dt4k * 1e6) / @as(f64, @floatFromInt(n4k));
    out.ple_4kb_iops = if (dt4k > 0) @as(f64, @floatFromInt(n4k)) / dt4k else 0;

    // 2. Random 768 KB (2bpw Qwen4 expert-sized) preads (64 iterations).
    const exp_len: usize = 768 * 1024;
    const exp_buf = a.alloc(u8, exp_len) catch {
        copyCStr(&out.error_msg, "oom exp");
        out.status = -8;
        return -8;
    };
    defer a.free(exp_buf);
    const nexp: usize = 64;
    const max_off_exp = (total_bytes - exp_len) / 4096;
    const t1 = M.clock.seconds();
    for (0..nexp) |_| {
        const off: i64 = @intCast(rand.uintLessThan(usize, max_off_exp) * 4096);
        if (pread(rfd, exp_buf.ptr, exp_len, off) != @as(isize, @intCast(exp_len))) {
            copyCStr(&out.error_msg, "pread 768k failed");
            out.status = -9;
            return -9;
        }
    }
    const dtexp = M.clock.seconds() - t1;
    out.expert_768kb_avg_ms = (dtexp * 1000.0) / @as(f64, @floatFromInt(nexp));
    out.expert_768kb_mb_s = if (dtexp > 0) (@as(f64, @floatFromInt(nexp * exp_len)) / (1024.0 * 1024.0)) / dtexp else 0;
    out.status = 0;
    return 0;
}

const Loader = struct {
    use_q8: bool,
    pub fn load(self: @This(), a: std.mem.Allocator, b: *B, c: *const F.Config, p: *F.Problem) !G {
        var g = try G.load(a, b, c, p, .hf);
        if (self.use_q8) g.enableQ8(a);
        return g;
    }
};

pub const TfQwen4Handle = struct {
    a: std.mem.Allocator,
    model_dir: []u8,
    device: M.Device,
    queue: M.Queue,
    commands: M.CommandSession,
    storage: B,
    engine: *E,
    drawer: D,
    slot: *E.Slot,
    tokenizer: Tok.Tokenizer,
    eos_ids: [8]u32 = @splat(0),
    eos_count: usize = 0,
    think_open_id: ?u32 = null,
    think_close_id: ?u32 = null,
    im_end_id: ?u32 = null,
    context_capacity: u32 = 0,
    spec_window: usize = 1,
    vision_cfg: ?vl.Config = null,
    vision_rows: ?M.Buffer = null,
    vision_rows_cap: u32 = 0,
    vision_rows_used: u32 = 0,
    vision_spans: std.ArrayList(E.State.VisionSpan) = .empty,
    vision_pos3: std.ArrayList(i32) = .empty,
    vision_frame_end: u32 = 0,
    vision_delta: i32 = 0,
    status_cb: TfLoadProgressCallback = null,
    status_ctx: ?*anyopaque = null,

    fn emitStatus(self: *const TfQwen4Handle, stage: [:0]const u8, pct: f32, detail: [:0]const u8) void {
        if (self.status_cb) |f| f(stage.ptr, pct, detail.ptr, self.status_ctx);
    }

    fn isEos(self: *const TfQwen4Handle, id: u32) bool {
        for (self.eos_ids[0..self.eos_count]) |e| if (e == id) return true;
        if (self.im_end_id) |im| if (im == id) return true;
        return false;
    }

    fn findNgramDraft(self: *const TfQwen4Handle, history: []const u32, cur_tok: u32, out_draft: []u32) usize {
        if (out_draft.len < 2 or history.len < 3) return 0;
        const max_n: usize = @min(@as(usize, 5), history.len);
        var n: usize = max_n;
        while (n >= 3) : (n -= 1) {
            const tail = history[history.len - (n - 1) .. history.len];
            var j: usize = history.len;
            while (j > n - 1) {
                j -= 1;
                if (history[j] != cur_tok) continue;
                if (!std.mem.eql(u32, history[j - (n - 1) .. j], tail)) continue;
                const period = history.len - j;
                var d: usize = 0;
                while (d < out_draft.len) : (d += 1) {
                    const src_idx = j + 1 + d;
                    const tok: u32 = if (src_idx < history.len)
                        history[src_idx]
                    else if (src_idx == history.len)
                        cur_tok
                    else
                        out_draft[d - period];
                    if (self.isEos(tok)) break;
                    out_draft[d] = tok;
                }
                if (d >= 2) return d;
                break;
            }
        }
        return 0;
    }

    fn resetVisionState(self: *TfQwen4Handle) void {
        self.vision_rows_used = 0;
        self.vision_spans.clearRetainingCapacity();
        self.vision_pos3.clearRetainingCapacity();
        self.vision_frame_end = 0;
        self.vision_delta = 0;
        self.slot.state.vision = null;
    }
};

fn readOptionalFile(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) ?[]u8 {
    const path = std.fs.path.join(a, &.{ dir, name }) catch return null;
    defer a.free(path);
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20)) catch null;
}

fn detectVisionConfig(a: std.mem.Allocator, io: std.Io, dir: []const u8, hidden: usize) ?vl.Config {
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const aa = arena_state.allocator();
    const cfg_json = readOptionalFile(aa, io, dir, "config.json") orelse return null;
    const pre_json = readOptionalFile(aa, io, dir, "preprocessor_config.json");
    const proc_json = readOptionalFile(aa, io, dir, "processor_config.json");
    const c = (vl.Config.parse(aa, cfg_json, pre_json, proc_json) catch return null) orelse return null;
    if (c.out_hidden != hidden) return null;
    // Confirm the checkpoint actually carries a vision shard/tensors before advertising vision.
    const idx_json = readOptionalFile(aa, io, dir, "model.safetensors.index.json") orelse return null;
    if (std.mem.indexOf(u8, idx_json, "\"model.visual.") == null and std.mem.indexOf(u8, idx_json, "\"vision_tower.") == null) {
        return null;
    }
    return c;
}

fn emitProgress(cb: TfLoadProgressCallback, ctx: ?*anyopaque, stage: [:0]const u8, pct: f32, detail: [:0]const u8) void {
    if (cb) |f| f(stage.ptr, pct, detail.ptr, ctx);
}

export fn tf_qwen4_open(
    params_opt: ?*const TfQwen4OpenParams,
    progress_cb: TfLoadProgressCallback,
    progress_ctx: ?*anyopaque,
    out_handle: ?*?*TfQwen4Handle,
    err_buf: ?[*]u8,
    err_cap: usize,
) callconv(.c) c_int {
    const params = params_opt orelse {
        writeErr(err_buf, err_cap, "null params", .{});
        return -1;
    };
    const out_h = out_handle orelse {
        writeErr(err_buf, err_cap, "null out_handle", .{});
        return -1;
    };
    out_h.* = null;

    const pool = M.objc.Pool.push();
    defer pool.pop();

    const a = std.heap.c_allocator;
    const dir = std.mem.span(params.model_dir);

    emitProgress(progress_cb, progress_ctx, "metal", 0.05, "Initializing Metal 4 device and command queue");
    const h = a.create(TfQwen4Handle) catch {
        writeErr(err_buf, err_cap, "out of memory allocating handle", .{});
        return -2;
    };
    errdefer a.destroy(h);

    h.a = a;
    h.model_dir = a.dupe(u8, dir) catch {
        writeErr(err_buf, err_cap, "oom model_dir", .{});
        return -2;
    };
    errdefer a.free(h.model_dir);
    h.vision_cfg = null;
    h.vision_rows = null;
    h.vision_rows_cap = 0;
    h.vision_rows_used = 0;
    h.vision_spans = .empty;
    h.vision_pos3 = .empty;
    h.vision_frame_end = 0;
    h.vision_delta = 0;
    h.status_cb = null;
    h.status_ctx = null;
    const io = ios_io.io();

    h.device = M.Device.init() catch {
        writeErr(err_buf, err_cap, "MTLCreateSystemDefaultDevice failed", .{});
        return -3;
    };
    errdefer h.device.deinit();

    h.queue = blk: {
        if (h.device.queue4()) |q| break :blk q else |_| {}
        break :blk h.device.queue() catch {
            writeErr(err_buf, err_cap, "Metal command queue creation failed", .{});
            return -4;
        };
    };
    errdefer h.queue.deinit();

    h.commands = M.CommandSession.init(a, h.queue);
    errdefer h.commands.deinit() catch {};
    h.storage = .{ .device = h.device, .queue = h.queue, .commands = &h.commands };

    emitProgress(progress_cb, progress_ctx, "tokenizer", 0.15, "Loading tokenizer.json");
    const tok_path = std.fs.path.join(a, &.{ dir, "tokenizer.json" }) catch {
        writeErr(err_buf, err_cap, "oom joining tokenizer path", .{});
        return -5;
    };
    defer a.free(tok_path);
    h.tokenizer = Tok.loadTokenizer(io, a, tok_path) catch |err| {
        writeErr(err_buf, err_cap, "tokenizer load failed: {s}", .{@errorName(err)});
        return -6;
    };
    errdefer h.tokenizer.deinit();

    h.think_open_id = h.tokenizer.specialTokenId("<think>");
    h.think_close_id = h.tokenizer.specialTokenId("</think>");
    h.im_end_id = h.tokenizer.specialTokenId("<|im_end|>");

    emitProgress(progress_cb, progress_ctx, "weights", 0.30, "Loading Qwen4 Metal 4 weights and compiling kernels");
    const ctx_len: usize = if (params.context_len == 0) 2048 else @intCast(params.context_len);
    const avail = procAvailableMemory();
    const ws = h.device.maxWorkingSet();
    const ceiling: u64 = if (avail > 0 and ws > 0) @min(avail, ws) else if (ws > 0) ws else avail;
    const tight_ios = (comptime builtin.os.tag == .ios) and ceiling > 0 and ceiling <= (4096 << 20);
    // hc_activation / hc_pointwise cap per-call rows at 128, so keep default_rows <= 128 across all devices.
    const default_rows: usize = 128;
    const max_rows: usize = if (params.max_batch_rows == 0) default_rows else @min(@as(usize, @intCast(params.max_batch_rows)), 128);
    const reserve: u64 = if (tight_ios)
        @as(u64, 512 << 20)
    else if (comptime builtin.os.tag == .ios)
        @as(u64, 768 << 20)
    else
        sys.memory_policy.margin;
    const budget: u64 = ceiling -| h.device.allocated() -| reserve;

    const expert_cache_bytes: u64 = if (params.expert_cache_mb > 0)
        @as(u64, params.expert_cache_mb) * 1024 * 1024
    else if (comptime builtin.os.tag == .ios)
        // Auto-size to fill remaining exact Jetsam headroom after backbone + KV + scratch.
        std.math.maxInt(u64)
    else
        0;

    const spec_window: usize = if (tight_ios) 3 else 5;
    var problem: F.Problem = .{};
    const opts: F.native_admission.Options = .{
        .budget = budget,
        .capacity = ctx_len,
        .streams = 1,
        .window = spec_window,
        .prefill_window = @min(ctx_len, max_rows),
        .unmapped = params.pread_mode != 0,
        .expert_cache_bytes = expert_cache_bytes,
    };
    h.engine = E.open(a, io, dir, &h.storage, opts, &problem, Loader{ .use_q8 = params.use_q8_backbone != 0 }) catch |err| {
        writeErr(err_buf, err_cap, "qwen4 open failed: {s} ({s})", .{ @errorName(err), problem.name() });
        return -7;
    };
    errdefer h.engine.close() catch {};

    h.eos_count = 0;
    for ([_][]const u8{ "<|endoftext|>", "<|im_end|>" }) |tok_name| {
        if (h.tokenizer.specialTokenId(tok_name)) |eid| {
            if (h.eos_count < h.eos_ids.len) {
                h.eos_ids[h.eos_count] = eid;
                h.eos_count += 1;
            }
        }
    }

    emitProgress(progress_cb, progress_ctx, "sampler", 0.90, "Preparing Metal sampler and stream slot");
    h.drawer = D.load(a, &h.storage, h.engine.c.vocab, spec_window, 1) catch |err| {
        writeErr(err_buf, err_cap, "drawer load failed: {s}", .{@errorName(err)});
        return -8;
    };
    errdefer h.drawer.close() catch {};

    h.slot = h.engine.lease() catch |err| {
        writeErr(err_buf, err_cap, "lease slot failed: {s}", .{@errorName(err)});
        return -9;
    };
    if (std.c.getenv("TF_QWEN4_PROFILE") != null) {
        h.engine.gpu.profile = .{ .every = 1 };
    }
    h.context_capacity = @intCast(ctx_len);
    h.spec_window = spec_window;
    h.vision_cfg = detectVisionConfig(a, io, dir, h.engine.c.hidden);
    releaseHeapPressure();

    emitProgress(progress_cb, progress_ctx, "ready", 1.0, "Model ready");
    out_h.* = h;
    return 0;
}

export fn tf_qwen4_has_vision(handle_opt: ?*TfQwen4Handle) callconv(.c) c_int {
    const h = handle_opt orelse return 0;
    return if (h.vision_cfg != null) 1 else 0;
}

export fn tf_qwen4_set_status_cb(
    handle_opt: ?*TfQwen4Handle,
    cb: TfLoadProgressCallback,
    ctx: ?*anyopaque,
) callconv(.c) void {
    const h = handle_opt orelse return;
    h.status_cb = cb;
    h.status_ctx = ctx;
}

export fn tf_qwen4_suspend_cache(handle_opt: ?*TfQwen4Handle) callconv(.c) void {
    const h = handle_opt orelse return;
    const pool = M.objc.Pool.push();
    defer pool.pop();
    h.storage.drain() catch {};
    h.engine.gpu.suspendExl3Lru();
    if (comptime M.metal4.enabled) M.metal4.purgeDropped();
    releaseHeapPressure();
}

export fn tf_qwen4_resume_cache(handle_opt: ?*TfQwen4Handle) callconv(.c) c_int {
    const h = handle_opt orelse return -1;
    const pool = M.objc.Pool.push();
    defer pool.pop();
    h.engine.gpu.resumeExl3Lru() catch return -2;
    return 0;
}

export fn tf_qwen4_reset(handle_opt: ?*TfQwen4Handle) callconv(.c) c_int {
    const h = handle_opt orelse return -1;
    const pool = M.objc.Pool.push();
    defer pool.pop();
    h.slot.state.reset() catch return -2;
    h.slot.has_logits = false;
    h.slot.rows_end = 0;
    h.slot.taps_end = 0;
    h.resetVisionState();
    return 0;
}

export fn tf_qwen4_stats(handle_opt: ?*TfQwen4Handle, out_opt: ?*TfQwen4MemoryStats) callconv(.c) c_int {
    const h = handle_opt orelse return -1;
    const out = out_opt orelse return -1;
    const es = h.engine.gpu.exl3Stats();
    out.* = .{
        .metal_allocated_bytes = h.device.allocated(),
        .proc_available_bytes = procAvailableMemory(),
        .phys_footprint_bytes = physFootprint(),
        .expert_cache_slots_used = es.slots_used,
        .expert_cache_slots_total = es.slots_total,
        .expert_cache_bytes = es.cache_bytes,
        .expert_cache_hits = es.hits,
        .expert_cache_misses = es.misses,
        .resident_all_experts = @intFromBool(es.resident_all),
        .context_capacity = h.context_capacity,
        .current_pos = @intCast(h.slot.state.pos),
    };
    return 0;
}

export fn tf_qwen4_generate(
    handle_opt: ?*TfQwen4Handle,
    params_opt: ?*const TfQwen4GenParams,
    token_cb: TfTokenCallback,
    token_ctx: ?*anyopaque,
    out_stats_opt: ?*TfQwen4GenStats,
    err_buf: ?[*]u8,
    err_cap: usize,
) callconv(.c) c_int {
    return tf_qwen4_generate_multimodal(handle_opt, params_opt, null, 0, 1, token_cb, token_ctx, out_stats_opt, err_buf, err_cap);
}

export fn tf_qwen4_generate_multimodal(
    handle_opt: ?*TfQwen4Handle,
    params_opt: ?*const TfQwen4GenParams,
    images_opt: ?[*]const TfQwen4Image,
    image_count: u32,
    reset_state: u32,
    token_cb: TfTokenCallback,
    token_ctx: ?*anyopaque,
    out_stats_opt: ?*TfQwen4GenStats,
    err_buf: ?[*]u8,
    err_cap: usize,
) callconv(.c) c_int {
    const h = handle_opt orelse {
        writeErr(err_buf, err_cap, "null handle", .{});
        return -1;
    };
    const params = params_opt orelse {
        writeErr(err_buf, err_cap, "null params", .{});
        return -1;
    };
    const pool = M.objc.Pool.push();
    defer pool.pop();

    var stats: TfQwen4GenStats = .{};
    const a = h.a;
    const io = ios_io.io();
    const user_text = std.mem.span(params.prompt);
    const sys_text = if (params.system_prompt) |sp| std.mem.span(sp) else "You are a helpful assistant.";

    // Build ChatML prompt unless raw_prompt != 0.
    const formatted = if (params.raw_prompt != 0)
        a.dupe(u8, user_text) catch {
            writeErr(err_buf, err_cap, "oom prompt", .{});
            return -2;
        }
    else if (params.enable_thinking != 0)
        std.fmt.allocPrint(
            a,
            "<|im_start|>system\n{s}<|im_end|>\n<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n<think>\n",
            .{ sys_text, user_text },
        ) catch {
            writeErr(err_buf, err_cap, "oom prompt", .{});
            return -2;
        }
    else
        std.fmt.allocPrint(
            a,
            "<|im_start|>system\n{s}<|im_end|>\n<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            .{ sys_text, user_text },
        ) catch {
            writeErr(err_buf, err_cap, "oom prompt", .{});
            return -2;
        };
    defer a.free(formatted);

    const raw_ids = h.tokenizer.encode(a, formatted) catch |err| {
        writeErr(err_buf, err_cap, "tokenize failed: {s}", .{@errorName(err)});
        return -3;
    };
    defer a.free(raw_ids);
    if (raw_ids.len == 0) {
        writeErr(err_buf, err_cap, "empty prompt", .{});
        return -4;
    }

    if (reset_state != 0) {
        h.slot.state.reset() catch |err| {
            writeErr(err_buf, err_cap, "state reset failed: {s}", .{@errorName(err)});
            return -5;
        };
        h.slot.has_logits = false;
        h.slot.rows_end = 0;
        h.slot.taps_end = 0;
        h.resetVisionState();
    }

    const base_pos: usize = h.slot.state.pos;
    var expanded_ids: std.ArrayList(u32) = .empty;
    defer expanded_ids.deinit(a);

    if (image_count > 0) {
        const imgs_ptr = images_opt orelse {
            writeErr(err_buf, err_cap, "null images pointer", .{});
            return -10;
        };
        const vc = h.vision_cfg orelse {
            writeErr(err_buf, err_cap, "vision shard not present in this model pack", .{});
            return -11;
        };
        const n_imgs: usize = @intCast(image_count);
        const preps = a.alloc(vl.geometry.Prepared, n_imgs) catch {
            writeErr(err_buf, err_cap, "oom vision preps", .{});
            return -12;
        };
        var preps_made: usize = 0;
        defer {
            for (preps[0..preps_made]) |pr| a.free(pr.pixels);
            a.free(preps);
        }
        var sum_tokens: u32 = 0;
        for (0..n_imgs) |ii| {
            const im = imgs_ptr[ii];
            const byte_len = @as(usize, im.width) * @as(usize, im.height) * 3;
            const max_tok: u32 = if (im.max_tokens == 0) 256 else @min(im.max_tokens, 512);
            const prep = vl.geometry.prepareRgb(
                a,
                .{ .width = im.width, .height = im.height, .pixels = @constCast(im.rgb[0..byte_len]) },
                @as(u64, ii + 1) * 0x9E37_79B9_7F4A_7C15,
                vc,
                max_tok,
            ) catch |err| {
                writeErr(err_buf, err_cap, "image prepare failed: {s}", .{@errorName(err)});
                return -13;
            };
            preps[ii] = prep;
            preps_made += 1;
            sum_tokens += prep.tokens;
        }

        // Allocate reusable 1024-token (~4 MiB) vision row buffer on first image.
        const need_rows = h.vision_rows_used + sum_tokens;
        if (h.vision_rows == null) {
            const cap_rows: u32 = @max(@as(u32, 1024), need_rows);
            const row_bytes = @as(usize, cap_rows) * h.engine.c.hidden * 2;
            h.vision_rows = h.device.buffer(row_bytes, M.ResourceOptions.shared) catch {
                writeErr(err_buf, err_cap, "oom vision row buffer", .{});
                return -14;
            };
            h.vision_rows_cap = cap_rows;
        }
        if (need_rows > h.vision_rows_cap) {
            writeErr(err_buf, err_cap, "image token budget exceeded (tap Clear to start a new chat)", .{});
            return -14;
        }

        // Suspend mmap-backed LRU chunks only when headroom is tight (< 480 MiB) so iPad Pro keeps its warm cache on photos.
        const avail_now = procAvailableMemory();
        const yield_lru = if (avail_now > 0) (avail_now < 480 * 1024 * 1024) else (comptime builtin.os.tag == .ios);
        if (yield_lru) {
            h.storage.drain() catch {};
            h.engine.gpu.suspendExl3Lru();
            if (comptime M.metal4.enabled) M.metal4.purgeDropped();
            releaseHeapPressure();
        }
        defer {
            if (yield_lru) {
                if (comptime M.metal4.enabled) M.metal4.purgeDropped();
                releaseHeapPressure();
                h.engine.gpu.resumeExl3Lru() catch {};
            }
        }

        const prefixes = [_][]const u8{ "model.visual.", vl.weights.prefix };
        const img_rows = a.alloc(u32, n_imgs) catch {
            writeErr(err_buf, err_cap, "oom img_rows", .{});
            return -17;
        };
        defer a.free(img_rows);
        const hidden_bytes = h.engine.c.hidden * 2;
        {
            const vpool = M.objc.Pool.push();
            defer vpool.pop();
            const vq = h.device.queue() catch {
                writeErr(err_buf, err_cap, "vision Metal queue failed", .{});
                return -16;
            };
            defer vq.deinit();

            const visProgress = struct {
                fn cb(done: u32, total: u32, raw: ?*anyopaque) void {
                    const hh: *TfQwen4Handle = @ptrCast(@alignCast(raw.?));
                    var buf: [96]u8 = undefined;
                    const s = std.fmt.bufPrint(buf[0 .. buf.len - 1], "Vision encoder: block {d}/{d}...", .{ done, total }) catch return;
                    buf[s.len] = 0;
                    const pct: f32 = if (total > 0) @as(f32, @floatFromInt(done)) / @as(f32, @floatFromInt(total)) else 0;
                    hh.emitStatus("vision", pct, buf[0..s.len :0]);
                }
            }.cb;

            for (0..n_imgs) |ii| {
                const row_start = h.vision_rows_used;
                h.emitStatus("vision", 0.0, "Vision encoder: compiling & loading block 1/27...");
                vl.Tower.encodeStreamed(
                    a,
                    io,
                    h.device,
                    vq,
                    h.model_dir,
                    &prefixes,
                    vc,
                    preps[ii].pixels,
                    preps[ii].gh,
                    preps[ii].gw,
                    .{
                        .buf = h.vision_rows.?,
                        .off = @as(usize, row_start) * hidden_bytes,
                    },
                    visProgress,
                    h,
                ) catch |err| {
                    writeErr(err_buf, err_cap, "vision encode failed: {s}", .{@errorName(err)});
                    return -18;
                };
                img_rows[ii] = row_start;
                h.vision_rows_used += preps[ii].tokens;
            }
        }
        releaseHeapPressure();

        // Expand each <|image_pad|> marker into prep.tokens image tokens and record spans.
        var img_idx: usize = 0;
        const ImgLoc = struct { at: usize, tokens: u32, mh: u32, mw: u32, row: u32 };
        var locs: std.ArrayList(ImgLoc) = .empty;
        defer locs.deinit(a);
        for (raw_ids) |tid| {
            if (tid == vc.image_token and img_idx < n_imgs) {
                const pr = preps[img_idx];
                const at_abs = base_pos + expanded_ids.items.len;
                locs.append(a, .{
                    .at = at_abs,
                    .tokens = pr.tokens,
                    .mh = pr.gh / vc.merge,
                    .mw = pr.gw / vc.merge,
                    .row = img_rows[img_idx],
                }) catch {
                    writeErr(err_buf, err_cap, "oom locs", .{});
                    return -19;
                };
                for (0..pr.tokens) |_| {
                    expanded_ids.append(a, vc.image_token) catch {
                        writeErr(err_buf, err_cap, "oom expanded_ids", .{});
                        return -19;
                    };
                }
                img_idx += 1;
            } else {
                expanded_ids.append(a, tid) catch {
                    writeErr(err_buf, err_cap, "oom expanded_ids", .{});
                    return -19;
                };
            }
        }
        if (img_idx == 0) {
            writeErr(err_buf, err_cap, "prompt missing <|image_pad|> placeholder for attached image", .{});
            return -20;
        }

        // Extend 3D M-RoPE pos3 table from previous vision_frame_end through the end of the last image.
        const last_loc = locs.items[locs.items.len - 1];
        const new_frame_end: usize = last_loc.at + last_loc.tokens;
        var pos: usize = h.vision_frame_end;
        var cur: i64 = @as(i64, @intCast(h.vision_frame_end)) + @as(i64, h.vision_delta);
        for (locs.items) |loc| {
            while (pos < loc.at) : (pos += 1) {
                const p32: i32 = @intCast(cur);
                h.vision_pos3.appendSlice(a, &.{ p32, p32, p32 }) catch return -21;
                cur += 1;
            }
            for (0..loc.tokens) |k| {
                const r_idx: i64 = @intCast(k / loc.mw);
                const c_idx: i64 = @intCast(k % loc.mw);
                h.vision_pos3.appendSlice(a, &.{
                    @intCast(cur),
                    @intCast(cur + r_idx),
                    @intCast(cur + c_idx),
                }) catch return -21;
            }
            h.vision_spans.append(a, .{
                .at = @intCast(loc.at),
                .n = loc.tokens,
                .row = loc.row,
            }) catch return -21;
            pos += loc.tokens;
            cur += @max(@as(i64, loc.mh), @as(i64, loc.mw));
        }
        h.vision_frame_end = @intCast(new_frame_end);
        h.vision_delta = @intCast(cur - @as(i64, @intCast(new_frame_end)));
        h.slot.state.vision = .{
            .rows = h.vision_rows.?,
            .spans = h.vision_spans.items,
            .pos3 = h.vision_pos3.items,
            .frame_end = h.vision_frame_end,
            .delta = h.vision_delta,
        };
    }

    // Ensure LRU cache is active before prefill/decode (e.g. if suspended during camera/photo picker).
    h.engine.gpu.resumeExl3Lru() catch |err| {
        writeErr(err_buf, err_cap, "failed to restore expert cache: {s}", .{@errorName(err)});
        return -23;
    };

    const prompt_ids: []const u32 = if (image_count > 0) expanded_ids.items else raw_ids;
    if (base_pos + prompt_ids.len + 1 >= h.context_capacity) {
        writeErr(err_buf, err_cap, "context window full ({d}/{d} tokens) - tap Clear to start a new chat", .{ base_pos + prompt_ids.len, h.context_capacity });
        return -22;
    }

    const sampling: L.Sampling = .{
        .temperature = if (params.temperature < 0) 0 else params.temperature,
        .top_p = if (params.top_p <= 0 or params.top_p > 1) 1.0 else params.top_p,
        .top_k = params.top_k,
        .seed = params.seed,
    };

    const Draw = struct {
        d: *D,
        pos: u64,
        sampling: L.Sampling,
        pub fn encode(c: @This(), _: *G, x: E.Tensor, _: []const E.Segment) !void {
            try c.d.draw(x, 0, &.{c.pos}, c.sampling, &.{});
        }
    };
    const DrawMany = struct {
        d: *D,
        positions: []const u64,
        sampling: L.Sampling,
        pub fn encode(c: @This(), _: *G, x: E.Tensor, _: []const E.Segment) !void {
            try c.d.draw(x, 0, c.positions, c.sampling, &.{});
        }
    };

    var problem: F.Problem = .{};
    const es_before = h.engine.gpu.exl3Stats();
    const raw_chunk_max: usize = @max(@as(usize, 1), h.engine.plan.rows);
    const chunk_max: usize = @min(raw_chunk_max, 128);
    const t_pre0 = M.clock.seconds();
    var off: usize = 0;
    const total_chunks = (prompt_ids.len + chunk_max - 1) / chunk_max;
    var chunk_idx: usize = 0;
    while (off < prompt_ids.len) {
        chunk_idx += 1;
        const end = @min(prompt_ids.len, off + chunk_max);
        var pbuf: [96]u8 = undefined;
        if (std.fmt.bufPrint(pbuf[0 .. pbuf.len - 1], "Prefilling chunk {d}/{d} ({d}/{d} tok)...", .{ chunk_idx, total_chunks, end, prompt_ids.len })) |s| {
            pbuf[s.len] = 0;
            h.emitStatus("prefill", @as(f32, @floatFromInt(end)) / @as(f32, @floatFromInt(prompt_ids.len)), pbuf[0..s.len :0]);
        } else |_| {}
        const is_last = (end == prompt_ids.len);
        const seg = [_]E.Segment{.{ .state = &h.slot.state, .tokens = prompt_ids[off..end] }};
        if (is_last) {
            h.engine.forwardRows(&seg, .last, Draw{ .d = &h.drawer, .pos = @intCast(base_pos + end), .sampling = sampling }, &problem) catch |err| {
                writeErr(err_buf, err_cap, "prefill failed: {s} ({s})", .{ @errorName(err), problem.name() });
                return -6;
            };
        } else {
            h.engine.forwardRows(&seg, .none, E.NoDraw{}, &problem) catch |err| {
                writeErr(err_buf, err_cap, "prefill chunk failed: {s} ({s})", .{ @errorName(err), problem.name() });
                return -6;
            };
        }
        h.engine.keep(h.slot, end - off) catch |err| {
            writeErr(err_buf, err_cap, "prefill keep failed: {s}", .{@errorName(err)});
            return -6;
        };
        off = end;
    }
    h.emitStatus("decode", 1.0, "");

    var first_tok: [1]u32 = .{0};
    h.drawer.read(0, &first_tok) catch |err| {
        writeErr(err_buf, err_cap, "read first token failed: {s}", .{@errorName(err)});
        return -7;
    };
    const t_pre1 = M.clock.seconds();
    stats.prompt_tokens = @intCast(prompt_ids.len);
    stats.prefill_ms = (t_pre1 - t_pre0) * 1000.0;
    stats.prefill_tok_s = if (t_pre1 > t_pre0) @as(f64, @floatFromInt(prompt_ids.len)) / (t_pre1 - t_pre0) else 0;

    var in_thinking = (params.enable_thinking != 0);
    var cur_tok: u32 = first_tok[0];
    const max_new: u32 = if (params.max_new_tokens == 0) 256 else params.max_new_tokens;
    const t_dec0 = M.clock.seconds();
    var gen: u32 = 0;
    const no_spec = if (std.c.getenv("TF_QWEN4_NO_SPEC")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
    const log_spec = if (std.c.getenv("TF_QWEN4_SPEC_STATS")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
    var spec_steps: u64 = 0;
    var spec_drafted: u64 = 0;
    var spec_accepted: u64 = 0;

    const emitTok = struct {
        fn call(
            handle: *TfQwen4Handle,
            alloc: std.mem.Allocator,
            tok: u32,
            thinking: *bool,
            cb_opt: TfTokenCallback,
            cb_ctx: ?*anyopaque,
        ) bool {
            var is_think_tag = false;
            if (handle.think_open_id) |tid| if (tok == tid) {
                thinking.* = true;
                is_think_tag = true;
            };
            if (handle.think_close_id) |tid| if (tok == tid) {
                thinking.* = false;
                is_think_tag = true;
            };
            if (!is_think_tag) {
                const tok_bytes_opt = handle.tokenizer.tokenBytes(alloc, tok) catch null;
                defer if (tok_bytes_opt) |tb| alloc.free(tb);
                if (cb_opt) |cb| {
                    const bytes = tok_bytes_opt orelse "";
                    if (cb(bytes.ptr, bytes.len, tok, @intFromBool(thinking.*), cb_ctx) != 0) return true;
                }
            }
            return false;
        }
    }.call;

    while (gen < max_new) {
        if (h.isEos(cur_tok)) break;
        if (emitTok(h, a, cur_tok, &in_thinking, token_cb, token_ctx)) break;
        gen += 1;
        if (gen >= max_new) break;
        const step_base_pos = h.slot.state.pos;
        if (step_base_pos + 1 >= h.context_capacity) break;

        var feed_buf: [8]u32 = undefined;
        var pos_buf: [8]u64 = undefined;
        var out_buf: [8]u32 = undefined;
        var draft_buf: [8]u32 = undefined;
        feed_buf[0] = cur_tok;
        pos_buf[0] = @intCast(step_base_pos + 1);

        var draft_n: usize = 0;
        if (!no_spec and h.spec_window >= 3) {
            const rem_gen: usize = @intCast(max_new - gen);
            const rem_ctx: usize = @as(usize, h.context_capacity) - 1 - step_base_pos;
            const max_draft: usize = @min(h.spec_window - 1, @min(rem_gen, rem_ctx));
            if (max_draft >= 2) {
                draft_n = h.findNgramDraft(h.slot.state.history(), cur_tok, draft_buf[0..max_draft]);
            }
        }

        const k_rows: usize = 1 + draft_n;
        for (0..draft_n) |i| {
            feed_buf[1 + i] = draft_buf[i];
            pos_buf[1 + i] = @intCast(step_base_pos + 2 + i);
        }
        const seg = [_]E.Segment{.{ .state = &h.slot.state, .tokens = feed_buf[0..k_rows] }};
        h.engine.forward(&seg, DrawMany{ .d = &h.drawer, .positions = pos_buf[0..k_rows], .sampling = sampling }, &problem) catch |err| {
            writeErr(err_buf, err_cap, "decode step failed: {s} ({s})", .{ @errorName(err), problem.name() });
            return -8;
        };
        h.drawer.read(0, out_buf[0..k_rows]) catch |err| {
            writeErr(err_buf, err_cap, "decode read failed: {s}", .{@errorName(err)});
            return -9;
        };

        if (draft_n == 0) {
            h.engine.keep(h.slot, 1) catch |err| {
                writeErr(err_buf, err_cap, "decode keep failed: {s}", .{@errorName(err)});
                return -8;
            };
            cur_tok = out_buf[0];
            continue;
        }

        spec_steps += 1;
        spec_drafted += draft_n;
        var matched: usize = 0;
        var stopped = false;
        while (matched < draft_n and out_buf[matched] == draft_buf[matched]) {
            const accepted_tok = draft_buf[matched];
            if (h.isEos(accepted_tok)) {
                h.engine.keep(h.slot, 1 + matched) catch |err| {
                    writeErr(err_buf, err_cap, "decode keep failed: {s}", .{@errorName(err)});
                    return -8;
                };
                spec_accepted += matched;
                stopped = true;
                break;
            }
            const canceled = emitTok(h, a, accepted_tok, &in_thinking, token_cb, token_ctx);
            gen += 1;
            matched += 1;
            if (canceled or gen >= max_new or step_base_pos + 1 + matched >= h.context_capacity) {
                h.engine.keep(h.slot, 1 + matched) catch |err| {
                    writeErr(err_buf, err_cap, "decode keep failed: {s}", .{@errorName(err)});
                    return -8;
                };
                spec_accepted += matched;
                stopped = true;
                break;
            }
        }
        if (stopped) break;
        spec_accepted += matched;
        h.engine.keep(h.slot, 1 + matched) catch |err| {
            writeErr(err_buf, err_cap, "decode keep failed: {s}", .{@errorName(err)});
            return -8;
        };
        cur_tok = out_buf[matched];
    }
    if (log_spec) {
        std.log.info("spec: window={d} steps={d} drafted={d} accepted={d} gen={d}", .{ h.spec_window, spec_steps, spec_drafted, spec_accepted, gen });
    }

    const t_dec1 = M.clock.seconds();
    const es_after = h.engine.gpu.exl3Stats();
    stats.generated_tokens = gen;
    stats.decode_ms = (t_dec1 - t_dec0) * 1000.0;
    stats.decode_tok_s = if (t_dec1 > t_dec0 and gen > 0) @as(f64, @floatFromInt(gen)) / (t_dec1 - t_dec0) else 0;
    stats.expert_cache_hits = es_after.hits -| es_before.hits;
    stats.expert_cache_misses = es_after.misses -| es_before.misses;
    stats.expert_io_ms = @as(f64, @floatFromInt(es_after.io_ns -| es_before.io_ns)) / 1e6;
    stats.metal_allocated_bytes = h.device.allocated();
    stats.proc_available_bytes = procAvailableMemory();
    stats.phys_footprint_bytes = physFootprint();

    if (out_stats_opt) |os| os.* = stats;
    return 0;
}

export fn tf_qwen4_close(handle_opt: ?*TfQwen4Handle) callconv(.c) void {
    const h = handle_opt orelse return;
    const pool = M.objc.Pool.push();
    defer pool.pop();
    const a = h.a;
    h.slot.state.vision = null;
    if (h.vision_rows) |vr| vr.deinit();
    h.vision_spans.deinit(a);
    h.vision_pos3.deinit(a);
    a.free(h.model_dir);
    h.engine.release(h.slot) catch {};
    h.drawer.close() catch {};
    h.engine.close() catch {};
    h.tokenizer.deinit();
    h.commands.deinit() catch {};
    h.queue.deinit();
    h.device.deinit();
    a.destroy(h);
}
