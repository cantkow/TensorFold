//! Metal GPU FITQ 2.0 tile encoder engine and bit-exact CPU reference tile decoder.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("fitq2_quant_sources");

pub const num_trellis_codes: u32 = 15;
pub const max_keep: u32 = 1024;
pub const default_keep: u32 = 512;

/// Shared FITQ 2.0 odd multipliers indexed by phase `t & 3` (FORMAT_2_DEV.md section 2).
pub const k0 = [4]u32{ 0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423 };
pub const k1 = [4]u32{ 0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37 };

pub const Family = enum(u8) {
    v16_lin = 0,
    v16_tern = 1,
    u4_v8 = 2,
    q2_v8 = 3,
    q2 = 4,
    q3 = 5,
    q4 = 6,
};

pub const CodeSpec = struct {
    name: []const u8,
    v: u8,
    nsteps: u8,
    l_bits: u8,
    k_s: u8,
    f_bits: u8,
    fam: Family,
    cmax: u8,
    sc: u8,
    delta: u8,
    w_c: u8,
    w_total: u8,
    centre: f32,
    unit_bits: u32,

    pub fn unit(self: CodeSpec) f32 {
        return @bitCast(self.unit_bits);
    }
};

/// Canonical 15 FITQ 2.0 trellis codes (`0=fq0p5` .. `14=fq6`), bit-exact with FORMAT_2_DEV.md.
pub const code_specs = [num_trellis_codes]CodeSpec{
    .{ .name = "fq0p5", .v = 16, .nsteps = 16, .l_bits = 32, .k_s = 8, .f_bits = 0, .fam = .v16_lin, .cmax = 3, .sc = 1, .delta = 0, .w_c = 4, .w_total = 4, .centre = 1.5, .unit_bits = 0x3F40BFF2 },
    .{ .name = "fq0p75", .v = 16, .nsteps = 16, .l_bits = 32, .k_s = 12, .f_bits = 0, .fam = .v16_tern, .cmax = 2, .sc = 1, .delta = 0, .w_c = 6, .w_total = 6, .centre = 1.0, .unit_bits = 0x3FA43882 },
    .{ .name = "fq1", .v = 8, .nsteps = 32, .l_bits = 32, .k_s = 8, .f_bits = 0, .fam = .u4_v8, .cmax = 15, .sc = 1, .delta = 0, .w_c = 8, .w_total = 8, .centre = 7.5, .unit_bits = 0x3E56958A },
    .{ .name = "fq1p25", .v = 8, .nsteps = 32, .l_bits = 32, .k_s = 10, .f_bits = 0, .fam = .q2_v8, .cmax = 30, .sc = 1, .delta = 0, .w_c = 10, .w_total = 10, .centre = 15.0, .unit_bits = 0x3E18AD25 },
    .{ .name = "fq1p5", .v = 8, .nsteps = 32, .l_bits = 32, .k_s = 12, .f_bits = 0, .fam = .q2_v8, .cmax = 30, .sc = 1, .delta = 0, .w_c = 12, .w_total = 12, .centre = 15.0, .unit_bits = 0x3E19EED5 },
    .{ .name = "fq1p75", .v = 4, .nsteps = 64, .l_bits = 32, .k_s = 7, .f_bits = 0, .fam = .q2, .cmax = 30, .sc = 1, .delta = 0, .w_c = 14, .w_total = 14, .centre = 15.0, .unit_bits = 0x3E24ED9B },
    .{ .name = "fq2", .v = 4, .nsteps = 64, .l_bits = 32, .k_s = 8, .f_bits = 0, .fam = .q3, .cmax = 45, .sc = 1, .delta = 0, .w_c = 16, .w_total = 16, .centre = 22.5, .unit_bits = 0x3E004030 },
    .{ .name = "fq2p5", .v = 4, .nsteps = 64, .l_bits = 32, .k_s = 10, .f_bits = 0, .fam = .q3, .cmax = 45, .sc = 1, .delta = 0, .w_c = 20, .w_total = 20, .centre = 22.5, .unit_bits = 0x3E05617A },
    .{ .name = "fq3", .v = 4, .nsteps = 64, .l_bits = 32, .k_s = 8, .f_bits = 1, .fam = .q2, .cmax = 30, .sc = 1, .delta = 8, .w_c = 16, .w_total = 24, .centre = 19.0, .unit_bits = 0x3E18A01C },
    .{ .name = "fq3p5", .v = 4, .nsteps = 64, .l_bits = 24, .k_s = 6, .f_bits = 2, .fam = .q2, .cmax = 30, .sc = 1, .delta = 4, .w_c = 12, .w_total = 28, .centre = 21.0, .unit_bits = 0x3E14F4B8 },
    .{ .name = "fq4", .v = 4, .nsteps = 64, .l_bits = 32, .k_s = 8, .f_bits = 2, .fam = .q3, .cmax = 45, .sc = 1, .delta = 4, .w_c = 16, .w_total = 32, .centre = 28.5, .unit_bits = 0x3DF62ACF },
    .{ .name = "fq4p5", .v = 4, .nsteps = 64, .l_bits = 32, .k_s = 10, .f_bits = 2, .fam = .q3, .cmax = 45, .sc = 1, .delta = 4, .w_c = 20, .w_total = 36, .centre = 28.5, .unit_bits = 0x3DFCE181 },
    .{ .name = "fq5", .v = 4, .nsteps = 64, .l_bits = 32, .k_s = 8, .f_bits = 3, .fam = .q3, .cmax = 45, .sc = 4, .delta = 7, .w_c = 16, .w_total = 40, .centre = 114.5, .unit_bits = 0x3D073D59 },
    .{ .name = "fq5p5", .v = 4, .nsteps = 64, .l_bits = 24, .k_s = 6, .f_bits = 4, .fam = .q3, .cmax = 45, .sc = 3, .delta = 4, .w_c = 12, .w_total = 44, .centre = 97.5, .unit_bits = 0x3D1DDC2B },
    .{ .name = "fq6", .v = 4, .nsteps = 64, .l_bits = 32, .k_s = 8, .f_bits = 4, .fam = .q4, .cmax = 60, .sc = 3, .delta = 4, .w_c = 16, .w_total = 48, .centre = 120.0, .unit_bits = 0x3D116618 },
};

pub const EncodeArgs = extern struct {
    n_tiles: u32,
    code_id: u32,
    keep: u32,
    pred_stride: u32,
    write_q: u32,
    tile_offset: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

comptime {
    if (@sizeOf(EncodeArgs) != 32) @compileError("EncodeArgs ABI size mismatch");
}

pub fn specForCode(code_id: u32) ?CodeSpec {
    if (code_id >= num_trellis_codes) return null;
    return code_specs[code_id];
}

/// Bit-exact CPU reference decoder for one 16x16 FITQ 2.0 tile (FORMAT_2_DEV.md sections 2 and 3).
pub fn decodeTileCpu(spec: CodeSpec, words: []const u32, q_out: ?[]u8, w_norm_out: ?[]f32) void {
    const w_c: usize = spec.w_c;
    const fw = words[w_c..];
    const mask_l: u64 = if (spec.l_bits == 32) 0xFFFF_FFFF else (@as(u64, 1) << @intCast(spec.l_bits)) - 1;
    const unit = spec.unit();
    const centre = spec.centre;
    const steps: usize = spec.nsteps;
    const v_step: usize = spec.v;

    for (0..steps) |t| {
        const e = @as(usize, spec.k_s) * (t + 1);
        const w = (e - 1) >> 5;
        const prev_w = if (w == 0) w_c - 1 else w - 1;
        const comb: u64 = (@as(u64, words[prev_w]) << 32) | @as(u64, words[w]);
        const sh: u6 = @intCast(32 * (w + 1) - e);
        const x: u32 = @intCast((comb >> sh) & mask_l);
        const a = x *% k0[t & 3];
        const b = x *% k1[t & 3];

        switch (spec.fam) {
            .v16_lin => {
                for (0..16) |v| {
                    const qd: u5 = @intCast(v >> 2);
                    const lane: u5 = @intCast(v & 3);
                    const qv: u8 = @intCast((a >> (8 * lane + 2 * qd)) & 3);
                    const p = t * 16 + v;
                    if (q_out) |qo| qo[p] = qv;
                    if (w_norm_out) |wo| wo[p] = (@as(f32, @floatFromInt(qv)) - centre) * unit;
                }
            },
            .v16_tern => {
                for (0..16) |v| {
                    const qd: u5 = @intCast(v >> 2);
                    const lane: u5 = @intCast(v & 3);
                    const two = (a >> (8 * lane + 2 * qd)) & 3;
                    const qv: u8 = @intCast((two & 1) + (two >> 1));
                    const p = t * 16 + v;
                    if (q_out) |qo| qo[p] = qv;
                    if (w_norm_out) |wo| wo[p] = (@as(f32, @floatFromInt(qv)) - centre) * unit;
                }
            },
            .u4_v8 => {
                for (0..8) |v| {
                    const qd: u5 = @intCast(v >> 2);
                    const lane: u5 = @intCast(v & 3);
                    const qv: u8 = @intCast((a >> (8 * lane + 4 * qd)) & 15);
                    const p = t * 8 + v;
                    if (q_out) |qo| qo[p] = qv;
                    if (w_norm_out) |wo| wo[p] = (@as(f32, @floatFromInt(qv)) - centre) * unit;
                }
            },
            .q2_v8 => {
                for (0..8) |v| {
                    const qd = v >> 2;
                    const lane: u5 = @intCast(v & 3);
                    const src = if (qd == 0) a else b;
                    const qv: u8 = @intCast(((src >> (8 * lane)) & 15) + ((src >> (8 * lane + 4)) & 15));
                    const p = t * 8 + v;
                    if (q_out) |qo| qo[p] = qv;
                    if (w_norm_out) |wo| wo[p] = (@as(f32, @floatFromInt(qv)) - centre) * unit;
                }
            },
            .q2, .q3, .q4 => {
                var cw = (a & 0x0F0F_0F0F) +% ((a >> 4) & 0x0F0F_0F0F);
                if (spec.fam == .q3 or spec.fam == .q4) cw +%= (b & 0x0F0F_0F0F);
                if (spec.fam == .q4) cw +%= ((b >> 4) & 0x0F0F_0F0F);
                const fine_word: u32 = switch (spec.f_bits) {
                    0 => 0,
                    1 => (fw[t >> 3] >> @intCast(t & 7)) & 0x0101_0101,
                    2 => (fw[t >> 2] >> @intCast(2 * (t & 3))) & 0x0303_0303,
                    3 => blk: {
                        const g = t >> 3;
                        const r = t & 7;
                        const w0 = fw[3 * g];
                        const w1 = fw[3 * g + 1];
                        const w2 = fw[3 * g + 2];
                        break :blk switch (r) {
                            0 => w0 & 0x0707_0707,
                            1 => (w0 >> 3) & 0x0707_0707,
                            2 => w1 & 0x0707_0707,
                            3 => (w1 >> 3) & 0x0707_0707,
                            4 => w2 & 0x0707_0707,
                            5 => (w2 >> 3) & 0x0707_0707,
                            6 => ((w0 >> 6) & 0x0303_0303) | ((w1 >> 4) & 0x0404_0404),
                            else => ((w1 >> 7) & 0x0101_0101) | ((w2 >> 5) & 0x0606_0606),
                        };
                    },
                    4 => (fw[t >> 1] >> @intCast(4 * (t & 1))) & 0x0F0F_0F0F,
                    else => unreachable,
                };
                const r_word = @as(u32, spec.sc) *% cw +% @as(u32, spec.delta) *% fine_word;
                for (0..v_step) |v| {
                    const qv: u8 = @truncate(r_word >> @intCast(8 * v));
                    const p = t * v_step + v;
                    if (q_out) |qo| qo[p] = qv;
                    if (w_norm_out) |wo| wo[p] = (@as(f32, @floatFromInt(qv)) - centre) * unit;
                }
            },
        }
    }
}

/// Decodes `n_tiles` tiles on CPU into optional `q_out` (`[n_tiles*256]`) and `w_norm_out` (`[n_tiles*256]`).
pub fn decodeTilesCpu(
    code_id: u32,
    streams: []const u32,
    n_tiles: usize,
    q_out: ?[]u8,
    w_norm_out: ?[]f32,
) !void {
    const spec = specForCode(code_id) orelse return error.InvalidCodeId;
    const w_total: usize = spec.w_total;
    if (streams.len < n_tiles * w_total) return error.InvalidLength;
    if (q_out) |qo| if (qo.len < n_tiles * 256) return error.InvalidLength;
    if (w_norm_out) |wo| if (wo.len < n_tiles * 256) return error.InvalidLength;
    for (0..n_tiles) |ti| {
        const ws = streams[ti * w_total ..][0..w_total];
        const qs: ?[]u8 = if (q_out) |qo| qo[ti * 256 .. ti * 256 + 256] else null;
        const wf: ?[]f32 = if (w_norm_out) |wo| wo[ti * 256 .. ti * 256 + 256] else null;
        decodeTileCpu(spec, ws, qs, wf);
    }
}

/// Reusable Metal GPU FITQ 2.0 beam-Viterbi tile encoder with persistent workspace buffers.
pub const Engine = struct {
    device: mtl.Device,
    queue: mtl.Queue,
    pipe_k128: mtl.Pipeline,
    pipe_k256: mtl.Pipeline,
    pipe_k512: mtl.Pipeline,
    pipe_k1024: mtl.Pipeline,
    x_buf: ?mtl.Buffer = null,
    streams_buf: ?mtl.Buffer = null,
    q_buf: ?mtl.Buffer = null,
    pred_buf: ?mtl.Buffer = null,
    status_buf: mtl.Buffer,

    pub fn init() !Engine {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const device = try mtl.Device.init();
        errdefer device.deinit();
        const queue = try device.queue();
        errdefer queue.deinit();
        const lib = try mtl.Library.fromSource(device, sources.fitq2_encode, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const pipe_k128 = try mtl.Pipeline.init(device, lib, "fitq2_encode_tiles_k128", false);
        errdefer pipe_k128.deinit();
        const pipe_k256 = try mtl.Pipeline.init(device, lib, "fitq2_encode_tiles_k256", false);
        errdefer pipe_k256.deinit();
        const pipe_k512 = try mtl.Pipeline.init(device, lib, "fitq2_encode_tiles_k512", false);
        errdefer pipe_k512.deinit();
        const pipe_k1024 = try mtl.Pipeline.init(device, lib, "fitq2_encode_tiles_k1024", false);
        errdefer pipe_k1024.deinit();
        const status_buf = try device.buffer(@sizeOf(u32), mtl.ResourceOptions.shared);
        errdefer status_buf.deinit();

        return .{
            .device = device,
            .queue = queue,
            .pipe_k128 = pipe_k128,
            .pipe_k256 = pipe_k256,
            .pipe_k512 = pipe_k512,
            .pipe_k1024 = pipe_k1024,
            .status_buf = status_buf,
        };
    }

    pub fn deinit(self: *Engine) void {
        if (self.x_buf) |b| b.deinit();
        if (self.streams_buf) |b| b.deinit();
        if (self.q_buf) |b| b.deinit();
        if (self.pred_buf) |b| b.deinit();
        self.status_buf.deinit();
        self.pipe_k1024.deinit();
        self.pipe_k512.deinit();
        self.pipe_k256.deinit();
        self.pipe_k128.deinit();
        self.queue.deinit();
        self.device.deinit();
        self.* = undefined;
    }

    fn ensureBuf(self: *Engine, slot: *?mtl.Buffer, bytes: usize, opts: usize) !mtl.Buffer {
        const want = @max(bytes, 256);
        if (slot.*) |b| if (b.length() >= want) return b;
        if (slot.*) |b| b.deinit();
        slot.* = null;
        const b = try self.device.buffer(want, opts);
        slot.* = b;
        return b;
    }

    /// Encodes `n_tiles` normalized 16x16 tiles on Metal GPU into `streams_out` and optional `q_out`.
    pub fn encodeTiles(
        self: *Engine,
        x_f32: []const f32,
        n_tiles: usize,
        code_id: u32,
        keep_in: u32,
        streams_out: []u32,
        q_out: ?[]f32,
    ) !void {
        const spec = specForCode(code_id) orelse return error.InvalidCodeId;
        if (n_tiles == 0) return;
        const keep = if (keep_in == 0) default_keep else keep_in;
        if (keep > max_keep) return error.InvalidKeep;

        const x_elems = try std.math.mul(usize, n_tiles, 256);
        const s_elems = try std.math.mul(usize, n_tiles, @as(usize, spec.w_total));
        if (x_f32.len < x_elems or streams_out.len < s_elems) return error.InvalidLength;
        if (q_out) |qo| if (qo.len < x_elems) return error.InvalidLength;

        const pool = mtl.objc.Pool.push();
        defer pool.pop();

        const x_bytes = try std.math.mul(usize, x_elems, @sizeOf(f32));
        const s_bytes = try std.math.mul(usize, s_elems, @sizeOf(u32));
        const q_bytes = if (q_out != null) x_bytes else 256;

        // Cap device backtrack buffer to 512 MiB per wave so huge batches never OOM.
        const max_pred_bytes: usize = 512 * 1024 * 1024;
        const per_tile_pred = @as(usize, spec.nsteps) * @as(usize, keep) * @sizeOf(u32);
        const wave_tiles = @min(n_tiles, @max(@as(usize, 1), max_pred_bytes / per_tile_pred));
        const pred_bytes = try std.math.mul(usize, wave_tiles, per_tile_pred);

        const xb = try self.ensureBuf(&self.x_buf, x_bytes, mtl.ResourceOptions.shared);
        const sb = try self.ensureBuf(&self.streams_buf, s_bytes, mtl.ResourceOptions.shared);
        const qb = try self.ensureBuf(&self.q_buf, q_bytes, mtl.ResourceOptions.shared);
        const pb = try self.ensureBuf(&self.pred_buf, pred_bytes, mtl.ResourceOptions.private);

        @memcpy(xb.slice(f32, x_elems), x_f32[0..x_elems]);
        const status_slice = self.status_buf.slice(u32, 1);
        status_slice[0] = 0;

        const pipe = if (keep <= 128)
            self.pipe_k128
        else if (keep <= 256)
            self.pipe_k256
        else if (keep <= 512)
            self.pipe_k512
        else
            self.pipe_k1024;
        const write_q: u32 = if (q_out != null) 1 else 0;

        const cmd = self.queue.commandBuffer();
        const enc = cmd.compute(.serial);
        var offset: usize = 0;
        while (offset < n_tiles) {
            const cnt = @min(wave_tiles, n_tiles - offset);
            enc.setPipeline(pipe);
            enc.setBuffer(xb, 0, 0);
            enc.setBuffer(sb, 0, 1);
            enc.setBuffer(qb, 0, 2);
            enc.setBuffer(pb, 0, 3);
            enc.setBuffer(self.status_buf, 0, 4);
            enc.setValue(EncodeArgs{
                .n_tiles = @intCast(cnt),
                .code_id = code_id,
                .keep = keep,
                .pred_stride = keep,
                .write_q = write_q,
                .tile_offset = @intCast(offset),
            }, 5);
            enc.dispatchGroups(.{ .width = cnt }, .{ .width = 256 });
            offset += cnt;
        }
        enc.end();
        cmd.commit();
        cmd.wait();
        if (cmd.failure()) |msg| {
            std.log.err("fitq2_quant Metal command buffer failed: {s}", .{msg});
            return error.MetalExecutionFailed;
        }
        if (status_slice[0] != 0) return error.NoFinitePath;

        @memcpy(streams_out[0..s_elems], sb.slice(u32, s_elems));
        if (q_out) |qo| @memcpy(qo[0..x_elems], qb.slice(f32, x_elems));
    }
};

test "FITQ 2.0 Metal encode matches CPU decode bit-for-bit across all 15 trellis codes" {
    var eng = try Engine.init();
    defer eng.deinit();

    var x: [256]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(0x2026_F172);
    const rng = prng.random();
    for (&x) |*v| v.* = @floatCast(rng.floatNorm(f64));

    var streams: [48]u32 = undefined;
    var q_gpu: [256]f32 = undefined;
    var q_u8: [256]u8 = undefined;
    var q_cpu: [256]f32 = undefined;

    for (0..num_trellis_codes) |cid| {
        const spec = code_specs[cid];
        const w_len: usize = spec.w_total;
        try eng.encodeTiles(&x, 1, @intCast(cid), 64, streams[0..w_len], &q_gpu);
        try decodeTilesCpu(@intCast(cid), streams[0..w_len], 1, &q_u8, &q_cpu);
        for (0..256) |p| {
            try std.testing.expectEqual(@as(u32, @bitCast(q_cpu[p])), @as(u32, @bitCast(q_gpu[p])));
        }
    }
}
