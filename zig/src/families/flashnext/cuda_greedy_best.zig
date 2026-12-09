//! Device greedy row-best reduction for plain single-stream decode (same bits as prompt.argmax).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const wt = @import("cuda_prompt_wt.zig");
const mtp = @import("cuda_mtp.zig");
const mtp_bytes = @import("cuda_mtp_bytes.zig");

const vocab = wt.vocab;
const full: core.proposal_rows.Scores = .{ .vocab = vocab, .logical = vocab, .stride = vocab };

pub const Best = struct {
    mod: cuda.Module,
    split_fns: [2]cuda.Function,
    split: cuda.DeviceBuffer,
    out: cuda.DeviceBuffer,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver) !Best {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.flashnext_mtp);
        errdefer mod.unload();
        const split_fns = .{ try mod.function("fn_row_best_max"), try mod.function("fn_row_best_sum") };
        const zeros = try gpa.alloc(u8, mtp_bytes.split_bytes);
        defer gpa.free(zeros);
        @memset(zeros, 0);
        var split = try cuda.DeviceBuffer.fromHost(d, zeros);
        errdefer split.free();
        const out = try cuda.DeviceBuffer.alloc(d, 16);
        return .{ .mod = mod, .split_fns = split_fns, .split = split, .out = out };
    }

    pub fn deinit(b: *Best) void {
        b.out.free();
        b.split.free();
        b.mod.unload();
        b.* = undefined;
    }

    pub fn launch(ctx: *const anyopaque, s: cuda.Stream, scores: u64, v: usize, ld: usize, rows: usize, out: u64) anyerror!void {
        const b: *const Best = @ptrCast(@alignCast(ctx));
        const part = b.split.ptr;
        const sums = part + mtp.round_rows * 32 * 8;
        const done = sums + mtp.round_rows * 32 * 4;
        const grid: cuda.launch.Dim3 = .{ .x = @intCast(rows), .y = 32 };
        var a: cuda.Args = .{};
        a.add(scores);
        a.add(@as(c_int, @intCast(v)));
        a.add(@as(c_longlong, @intCast(ld)));
        a.add(part);
        try cuda.launch.launch(b.split_fns[0], .{ .grid = grid, .block = .{ .x = 32 } }, s, &a);
        var c: cuda.Args = .{};
        c.add(scores);
        c.add(@as(c_int, @intCast(v)));
        c.add(@as(c_longlong, @intCast(ld)));
        c.add(part);
        c.add(sums);
        c.add(done);
        c.add(out);
        try cuda.launch.launch(b.split_fns[1], .{ .grid = grid, .block = .{ .x = 32 } }, s, &c);
    }

    pub fn read(b: *const Best, s: cuda.Stream) !u32 {
        try s.synchronize();
        var host: [4]f32 = undefined;
        try cuda.memory.download(s.d, b.out.ptr, std.mem.sliceAsBytes(&host));
        return full.pickBest(host);
    }
};
