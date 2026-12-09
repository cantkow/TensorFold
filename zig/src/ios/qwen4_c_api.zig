//! C ABI bridge exposing TensorFold's Metal 4 Qwen4 engine and iOS/iPadOS hardware probes to Swift.
const std = @import("std");
const builtin = @import("builtin");
const M = @import("metal");
const F = @import("qwen4").family;
const L = @import("lanes");
const Tok = @import("tokenizer");
const sys = @import("sys");
const ios_io = @import("ios_io.zig");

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

    fn isEos(self: *const TfQwen4Handle, id: u32) bool {
        for (self.eos_ids[0..self.eos_count]) |e| if (e == id) return true;
        if (self.im_end_id) |im| if (im == id) return true;
        return false;
    }
};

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
    const default_rows: usize = if (comptime builtin.os.tag == .ios) 64 else 128;
    const max_rows: usize = if (params.max_batch_rows == 0) default_rows else @intCast(params.max_batch_rows);
    const avail = procAvailableMemory();
    const ws = h.device.maxWorkingSet();
    const ceiling: u64 = if (avail > 0 and ws > 0) @min(avail, ws) else if (ws > 0) ws else avail;
    const reserve: u64 = if (comptime builtin.os.tag == .ios)
        (if (ceiling <= 4 * 1024 * 1024 * 1024) @as(u64, 384 << 20) else @as(u64, 512 << 20))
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

    var problem: F.Problem = .{};
    const opts: F.native_admission.Options = .{
        .budget = budget,
        .capacity = ctx_len,
        .streams = 1,
        .window = 1,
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
    h.drawer = D.load(a, &h.storage, h.engine.c.vocab, 1, 1) catch |err| {
        writeErr(err_buf, err_cap, "drawer load failed: {s}", .{@errorName(err)});
        return -8;
    };
    errdefer h.drawer.close() catch {};

    h.slot = h.engine.lease() catch |err| {
        writeErr(err_buf, err_cap, "lease slot failed: {s}", .{@errorName(err)});
        return -9;
    };
    h.context_capacity = @intCast(ctx_len);

    emitProgress(progress_cb, progress_ctx, "ready", 1.0, "Model ready");
    out_h.* = h;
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

    const prompt_ids = h.tokenizer.encode(a, formatted) catch |err| {
        writeErr(err_buf, err_cap, "tokenize failed: {s}", .{@errorName(err)});
        return -3;
    };
    defer a.free(prompt_ids);
    if (prompt_ids.len == 0) {
        writeErr(err_buf, err_cap, "empty prompt", .{});
        return -4;
    }

    // Reset state for clean single-turn generation.
    h.slot.state.reset() catch |err| {
        writeErr(err_buf, err_cap, "state reset failed: {s}", .{@errorName(err)});
        return -5;
    };
    h.slot.has_logits = false;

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

    var problem: F.Problem = .{};
    const es_before = h.engine.gpu.exl3Stats();
    const chunk_max: usize = @max(@as(usize, 1), h.engine.plan.rows);
    const t_pre0 = M.clock.seconds();
    var off: usize = 0;
    while (off < prompt_ids.len) {
        const end = @min(prompt_ids.len, off + chunk_max);
        const is_last = (end == prompt_ids.len);
        const seg = [_]E.Segment{.{ .state = &h.slot.state, .tokens = prompt_ids[off..end] }};
        if (is_last) {
            h.engine.forwardRows(&seg, .last, Draw{ .d = &h.drawer, .pos = @intCast(end), .sampling = sampling }, &problem) catch |err| {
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

    while (gen < max_new) {
        if (h.isEos(cur_tok)) break;
        if (h.think_open_id) |tid| if (cur_tok == tid) {
            in_thinking = true;
        };
        if (h.think_close_id) |tid| if (cur_tok == tid) {
            in_thinking = false;
        };

        const tok_bytes_opt = h.tokenizer.tokenBytes(a, cur_tok) catch null;
        defer if (tok_bytes_opt) |tb| a.free(tb);
        if (token_cb) |cb| {
            const bytes = tok_bytes_opt orelse "";
            const cancel = cb(bytes.ptr, bytes.len, cur_tok, @intFromBool(in_thinking), token_ctx);
            if (cancel != 0) break;
        }
        gen += 1;
        if (gen >= max_new) break;
        if (h.slot.state.pos + 1 >= h.context_capacity) break;

        const next_pos: u64 = @intCast(h.slot.state.pos + 1);
        const feed = [_]u32{cur_tok};
        const seg = [_]E.Segment{.{ .state = &h.slot.state, .tokens = &feed }};
        h.engine.forward(&seg, Draw{ .d = &h.drawer, .pos = next_pos, .sampling = sampling }, &problem) catch |err| {
            writeErr(err_buf, err_cap, "decode step failed: {s} ({s})", .{ @errorName(err), problem.name() });
            return -8;
        };
        h.engine.keep(h.slot, 1) catch |err| {
            writeErr(err_buf, err_cap, "decode keep failed: {s}", .{@errorName(err)});
            return -8;
        };
        var out_tok: [1]u32 = .{0};
        h.drawer.read(0, &out_tok) catch |err| {
            writeErr(err_buf, err_cap, "decode read failed: {s}", .{@errorName(err)});
            return -9;
        };
        cur_tok = out_tok[0];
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
    h.engine.release(h.slot) catch {};
    h.drawer.close() catch {};
    h.engine.close() catch {};
    h.tokenizer.deinit();
    h.commands.deinit() catch {};
    h.queue.deinit();
    h.device.deinit();
    a.destroy(h);
}
