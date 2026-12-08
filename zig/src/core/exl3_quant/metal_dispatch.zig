//! Metal compute encoder dispatch helpers and shader ABI argument structs for EXL3 quantization.
const mtl = @import("metal");
const params = @import("params.zig");
const metal_pipelines = @import("metal_pipelines.zig");

pub const FwhtArgs = extern struct { k: u32, n: u32, scale_mode: u32, pad: u32 = 0 };
pub const LdlqArgs = extern struct { k: u32, n: u32, block_k: u32, hat_row: u32, row_start: u32 = 0, pad: [3]u32 = .{ 0, 0, 0 } };
pub const ViterbiArgs = extern struct {
    n: u32,
    strip_row: u32,
    hat_row: u32,
    tile_n_start: u32,
    batch_tiles: u32,
    halves: u32,
    q_stride: u32,
    trellis_base: u32,
    write_deq: u32,
    codebook: u32,
    pred_pack_shift: u32,
    pad2: u32 = 0,
};

comptime {
    if (@sizeOf(FwhtArgs) != 16) @compileError("FwhtArgs ABI size mismatch");
    if (@sizeOf(ViterbiArgs) != 48) @compileError("ViterbiArgs ABI size mismatch");
    if (@sizeOf(LdlqArgs) != 32) @compileError("LdlqArgs ABI size mismatch");
}

pub fn codebookId(cb: params.Codebook) u32 {
    return switch (cb) {
        .inst3 => 0,
        .mcg => 1,
        .mul1 => 2,
    };
}

pub fn predPackShift(width: params.Width) u32 {
    const max_k = params.maxStepBits(width);
    if (max_k <= 2) return 2;
    if (max_k <= 4) return 1;
    return 0;
}

pub fn costElemBytes(width: params.Width) usize {
    return if (width.halves > 8) @sizeOf(f32) else @sizeOf(u16);
}

pub fn sramExactIndex(halves: u16) ?usize {
    return if (halves >= 8 and halves <= 16 and (halves & 1) == 0) (halves - 8) / 2 else null;
}

pub fn encodeFwhtRows(pipes: *const metal_pipelines.Pipelines, enc: mtl.ComputeEncoder, src: mtl.Buffer, dst: mtl.Buffer, scale_buf: mtl.Buffer, k: usize, n: usize, mode: u32) void {
    enc.setPipeline(pipes.fwht_rows);
    enc.setBuffer(src, 0, 0);
    enc.setBuffer(dst, 0, 1);
    enc.setBuffer(scale_buf, 0, 2);
    enc.setValue(FwhtArgs{ .k = @intCast(k), .n = @intCast(n), .scale_mode = mode }, 3);
    enc.dispatchGroups(.{ .width = n / 128, .height = k }, .{ .width = 32 });
}

pub fn encodeFwhtCols(pipes: *const metal_pipelines.Pipelines, enc: mtl.ComputeEncoder, src: mtl.Buffer, dst: mtl.Buffer, scale_buf: mtl.Buffer, k: usize, n: usize, mode: u32) void {
    enc.setPipeline(pipes.fwht_cols);
    enc.setBuffer(src, 0, 0);
    enc.setBuffer(dst, 0, 1);
    enc.setBuffer(scale_buf, 0, 2);
    enc.setValue(FwhtArgs{ .k = @intCast(k), .n = @intCast(n), .scale_mode = mode }, 3);
    enc.dispatchGroups(.{ .width = (n + 31) / 32, .height = k / 128 }, .{ .width = 256 });
}

pub fn dispatchViterbi(
    pipes: *const metal_pipelines.Pipelines,
    lut_buf: mtl.Buffer,
    cost_a_buf: ?mtl.Buffer,
    cost_b_buf: ?mtl.Buffer,
    pred_buf: mtl.Buffer,
    enc: mtl.ComputeEncoder,
    w_in: mtl.Buffer,
    w_hat: mtl.Buffer,
    trellis: mtl.Buffer,
    args: ViterbiArgs,
    fast_sram: bool,
) void {
    if (fast_sram) {
        var tg_w: usize = 256;
        const pipe = if (args.halves >= 4 and args.halves <= 7 and args.codebook == 2) blk: {
            if (args.batch_tiles <= 160) {
                tg_w = 512;
                break :blk pipes.viterbi_fast_lt4_512[args.halves - 4];
            }
            break :blk pipes.viterbi_fast_lt4_256[args.halves - 4];
        } else if (args.halves == 8) blk: {
            if (args.batch_tiles <= 64) {
                tg_w = 1024;
                break :blk pipes.viterbi_fast_k4_1024;
            } else if (args.batch_tiles <= 160) {
                tg_w = 512;
                break :blk pipes.viterbi_fast_k4_512;
            }
            break :blk pipes.viterbi_fast_k4_256;
        } else if (args.halves == 10) blk: {
            if (args.batch_tiles <= 160) {
                tg_w = 512;
                break :blk pipes.viterbi_fast_k5_512;
            }
            break :blk pipes.viterbi_fast_k5_256;
        } else if (args.halves >= 8)
            pipes.viterbi_fast_ge4
        else
            pipes.viterbi_fast;
        enc.setPipeline(pipe);
        enc.setBuffer(w_in, 0, 0);
        enc.setBuffer(w_hat, 0, 1);
        enc.setBuffer(trellis, 0, 2);
        enc.setBuffer(pred_buf, 0, 3);
        enc.setValue(args, 4);
        if (args.halves >= 4) enc.setBuffer(lut_buf, 0, 5);
        enc.dispatchGroups(.{ .width = args.batch_tiles }, .{ .width = tg_w });
        return;
    }
    if (sramExactIndex(@intCast(args.halves))) |idx| {
        enc.setPipeline(pipes.viterbi_sram[idx]);
        enc.setBuffer(w_in, 0, 0);
        enc.setBuffer(w_hat, 0, 1);
        enc.setBuffer(trellis, 0, 2);
        enc.setBuffer(pred_buf, 0, 3);
        enc.setValue(args, 4);
        enc.dispatchGroups(.{ .width = args.batch_tiles }, .{ .width = 256 });
        return;
    }
    enc.setPipeline(if (args.halves > 8) pipes.viterbi_tiles_f32 else pipes.viterbi_tiles);
    enc.setBuffer(w_in, 0, 0);
    enc.setBuffer(w_hat, 0, 1);
    enc.setBuffer(trellis, 0, 2);
    enc.setBuffer(lut_buf, 0, 3);
    enc.setBuffer(cost_a_buf.?, 0, 4);
    enc.setBuffer(cost_b_buf.?, 0, 5);
    enc.setBuffer(pred_buf, 0, 6);
    enc.setValue(args, 7);
    enc.dispatchGroups(.{ .width = args.batch_tiles }, .{ .width = 256 });
}

pub fn encodeViterbiStrip(
    pipes: *const metal_pipelines.Pipelines,
    lut_buf: mtl.Buffer,
    cost_a_buf: ?mtl.Buffer,
    cost_b_buf: ?mtl.Buffer,
    pred_buf: mtl.Buffer,
    enc: mtl.ComputeEncoder,
    w_in: mtl.Buffer,
    w_hat: mtl.Buffer,
    trellis: mtl.Buffer,
    n: usize,
    strip_row: u32,
    hat_row: u32,
    tile_row_base: usize,
    batch: usize,
    width: params.Width,
    codebook: params.Codebook,
    q_stride: usize,
    write_deq: bool,
    fast_sram: bool,
) void {
    const tiles_n = n / params.tile_dim;
    var t0: usize = 0;
    while (t0 < tiles_n) : (t0 += batch) {
        const cnt = @min(batch, tiles_n - t0);
        dispatchViterbi(pipes, lut_buf, cost_a_buf, cost_b_buf, pred_buf, enc, w_in, w_hat, trellis, .{
            .n = @intCast(n),
            .strip_row = strip_row,
            .hat_row = hat_row,
            .tile_n_start = @intCast(t0),
            .batch_tiles = @intCast(cnt),
            .halves = width.halves,
            .q_stride = @intCast(q_stride),
            .trellis_base = @intCast(tile_row_base + t0),
            .write_deq = @intFromBool(write_deq),
            .codebook = codebookId(codebook),
            .pred_pack_shift = predPackShift(width),
        }, fast_sram);
    }
}
