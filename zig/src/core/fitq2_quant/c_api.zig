//! C-ABI shared library entry points for the native Metal FITQ 2.0 quantizer (`libtf_fitq2_quant.dylib`).
const std = @import("std");
const engine = @import("metal_engine.zig");

const gpa = std.heap.c_allocator;

const Fitq2Ctx = struct {
    eng: engine.Engine,
    err_buf: [512]u8 = @splat(0),

    fn setError(self: *Fitq2Ctx, comptime fmt: []const u8, args: anytype) void {
        const msg = std.fmt.bufPrint(&self.err_buf, fmt, args) catch self.err_buf[0 .. self.err_buf.len - 1];
        self.err_buf[@min(msg.len, self.err_buf.len - 1)] = 0;
    }

    fn clearError(self: *Fitq2Ctx) void {
        self.err_buf[0] = 0;
    }
};

threadlocal var global_err_buf: [512]u8 = @splat(0);

fn setGlobalError(comptime fmt: []const u8, args: anytype) void {
    const msg = std.fmt.bufPrint(&global_err_buf, fmt, args) catch global_err_buf[0 .. global_err_buf.len - 1];
    global_err_buf[@min(msg.len, global_err_buf.len - 1)] = 0;
}

/// Creates a Metal FITQ 2.0 quantizer context; returns null on failure.
pub export fn tf_fitq2_quant_create() callconv(.c) ?*anyopaque {
    global_err_buf[0] = 0;
    const ctx = gpa.create(Fitq2Ctx) catch {
        setGlobalError("OutOfMemory allocating Fitq2Ctx", .{});
        return null;
    };
    ctx.* = .{
        .eng = engine.Engine.init() catch |err| {
            gpa.destroy(ctx);
            setGlobalError("FITQ2 Metal engine init failed: {s}", .{@errorName(err)});
            return null;
        },
    };
    return @ptrCast(ctx);
}

/// Destroys a Metal FITQ 2.0 quantizer context and releases all GPU resources.
pub export fn tf_fitq2_quant_destroy(ctx_opt: ?*anyopaque) callconv(.c) void {
    const raw = ctx_opt orelse return;
    const ctx: *Fitq2Ctx = @ptrCast(@alignCast(raw));
    ctx.eng.deinit();
    gpa.destroy(ctx);
}

/// Returns u32 stream words per 16x16 tile for `code_id` (`0..14`), or 0 if invalid.
pub export fn tf_fitq2_quant_code_words(code_id: u32) callconv(.c) u32 {
    const spec = engine.specForCode(code_id) orelse return 0;
    return spec.w_total;
}

/// Encodes `n_tiles` normalized 16x16 tiles on Metal GPU; returns 0 or negative error code.
pub export fn tf_fitq2_quant_encode_tiles(
    ctx_opt: ?*anyopaque,
    x_f32_opt: ?[*]const f32,
    n_tiles_u64: u64,
    code_id: u32,
    keep: u32,
    streams_u32_out_opt: ?[*]u32,
    q_f32_out_opt: ?[*]f32,
) callconv(.c) c_int {
    const raw = ctx_opt orelse {
        setGlobalError("ctx is null", .{});
        return -1;
    };
    const ctx: *Fitq2Ctx = @ptrCast(@alignCast(raw));
    ctx.clearError();

    const x_ptr = x_f32_opt orelse {
        ctx.setError("x_f32 is null", .{});
        return -1;
    };
    const streams_ptr = streams_u32_out_opt orelse {
        ctx.setError("streams_u32_out is null", .{});
        return -1;
    };
    const spec = engine.specForCode(code_id) orelse {
        ctx.setError("invalid FITQ2 code_id {d} (expected 0..14)", .{code_id});
        return -2;
    };
    const n_tiles = std.math.cast(usize, n_tiles_u64) orelse {
        ctx.setError("n_tiles overflows usize", .{});
        return -3;
    };
    if (n_tiles == 0) return 0;

    const x_elems = std.math.mul(usize, n_tiles, 256) catch {
        ctx.setError("x element count overflow", .{});
        return -3;
    };
    const s_elems = std.math.mul(usize, n_tiles, @as(usize, spec.w_total)) catch {
        ctx.setError("streams element count overflow", .{});
        return -3;
    };
    const q_slice: ?[]f32 = if (q_f32_out_opt) |qp| qp[0..x_elems] else null;

    ctx.eng.encodeTiles(x_ptr[0..x_elems], n_tiles, code_id, keep, streams_ptr[0..s_elems], q_slice) catch |err| {
        ctx.setError("encodeTiles failed: {s}", .{@errorName(err)});
        return switch (err) {
            error.InvalidCodeId => -2,
            error.InvalidKeep, error.InvalidLength => -3,
            error.NoFinitePath => -5,
            else => -4,
        };
    };
    return 0;
}

/// Decodes `n_tiles` packed FITQ 2.0 tiles on CPU (`ctx_opt` may be null); returns 0 or negative error.
pub export fn tf_fitq2_quant_decode_tiles(
    ctx_opt: ?*anyopaque,
    streams_u32_opt: ?[*]const u32,
    n_tiles_u64: u64,
    code_id: u32,
    q_u8_out_opt: ?[*]u8,
    w_norm_f32_out_opt: ?[*]f32,
) callconv(.c) c_int {
    const ctx: ?*Fitq2Ctx = if (ctx_opt) |raw| @ptrCast(@alignCast(raw)) else null;
    if (ctx) |c| c.clearError() else global_err_buf[0] = 0;

    const streams_ptr = streams_u32_opt orelse {
        if (ctx) |c| c.setError("streams_u32 is null", .{}) else setGlobalError("streams_u32 is null", .{});
        return -1;
    };
    const spec = engine.specForCode(code_id) orelse {
        if (ctx) |c| c.setError("invalid FITQ2 code_id {d}", .{code_id}) else setGlobalError("invalid FITQ2 code_id {d}", .{code_id});
        return -2;
    };
    const n_tiles = std.math.cast(usize, n_tiles_u64) orelse {
        if (ctx) |c| c.setError("n_tiles overflows usize", .{}) else setGlobalError("n_tiles overflows usize", .{});
        return -3;
    };
    if (n_tiles == 0) return 0;

    const s_elems = std.math.mul(usize, n_tiles, @as(usize, spec.w_total)) catch return -3;
    const x_elems = std.math.mul(usize, n_tiles, 256) catch return -3;
    const q_slice: ?[]u8 = if (q_u8_out_opt) |p| p[0..x_elems] else null;
    const w_slice: ?[]f32 = if (w_norm_f32_out_opt) |p| p[0..x_elems] else null;

    engine.decodeTilesCpu(code_id, streams_ptr[0..s_elems], n_tiles, q_slice, w_slice) catch |err| {
        if (ctx) |c| c.setError("decodeTilesCpu failed: {s}", .{@errorName(err)}) else setGlobalError("decodeTilesCpu failed: {s}", .{@errorName(err)});
        return -3;
    };
    return 0;
}

/// Returns the null-terminated last error string for `ctx`, or global error when `ctx` is null.
pub export fn tf_fitq2_quant_last_error(ctx_opt: ?*const anyopaque) callconv(.c) [*:0]const u8 {
    if (ctx_opt) |raw| {
        const ctx: *const Fitq2Ctx = @ptrCast(@alignCast(raw));
        return @ptrCast(&ctx.err_buf);
    }
    return @ptrCast(&global_err_buf);
}
