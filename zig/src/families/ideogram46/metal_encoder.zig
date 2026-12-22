//! Native Metal Qwen3-VL-8B DeepStack Text Encoder for Ideogram 4.6 dev (36 layers, 13 taps -> [L, 53248]).
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const mk = @import("metal_kernels.zig");

pub const vocab_size: usize = 151936;
pub const hidden: usize = 4096;
pub const intermediate: usize = 12288;
pub const layers: usize = 36;
pub const h_q: usize = 32;
pub const h_kv: usize = 8;
pub const head_dim: usize = 128;
pub const half: usize = head_dim / 2;
pub const eps: f32 = 1e-6;
pub const rope_theta: f64 = 5_000_000.0;
pub const num_taps: usize = 13;
pub const tap_layers = [num_taps]usize{ 0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35 };

const TeLayer = struct {
    in_norm: mtl.Buffer,
    post_norm: mtl.Buffer,
    q_norm: mtl.Buffer,
    k_norm: mtl.Buffer,
    qkv: mtl.Buffer,
    o_proj: mtl.Buffer,
    gate_up: mtl.Buffer,
    down_proj: mtl.Buffer,
};

fn freeOptBuf(slot: *?mtl.Buffer) void {
    if (slot.*) |b| {
        b.deinit();
        slot.* = null;
    }
}

pub const Encoder = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const mk.Kernels,
    buffers: std.ArrayList(mtl.Buffer) = .empty,
    embed_tokens: mtl.Buffer = undefined,
    blocks: [layers]TeLayer = undefined,
    bytes: u64 = 0,

    max_seq: usize = 0,
    ids_buf: ?mtl.Buffer = null,
    h_buf: ?mtl.Buffer = null,
    xn_buf: ?mtl.Buffer = null,
    qkv_buf: ?mtl.Buffer = null,
    q_buf: ?mtl.Buffer = null,
    k_buf: ?mtl.Buffer = null,
    v_buf: ?mtl.Buffer = null,
    attn_out: ?mtl.Buffer = null,
    proj_buf: ?mtl.Buffer = null,
    gu_buf: ?mtl.Buffer = null,
    act_buf: ?mtl.Buffer = null,
    rope_buf: ?mtl.Buffer = null,
    stacked_out_buf: ?mtl.Buffer = null,

    fn allocW(e: *Encoder, len: usize) !mtl.Buffer {
        const b = try e.device.buffer(len, mtl.ResourceOptions.shared);
        errdefer b.deinit();
        try e.buffers.append(e.gpa, b);
        e.bytes += len;
        return b;
    }

    fn take(e: *Encoder, ck: *core.Checkpoint, name: []const u8, shape: []const usize) !mtl.Buffer {
        const t = try ck.get(name);
        if (t.dtype != .bf16 or t.rank != shape.len or !std.mem.eql(usize, t.shape[0..t.rank], shape)) {
            std.log.err("ideogram46 metal te: {s} mismatch", .{name});
            return error.UnexpectedTensor;
        }
        const b = try e.allocW(t.bytes.len);
        @memcpy(b.contents()[0..t.bytes.len], t.bytes);
        return b;
    }

    fn takeCat(e: *Encoder, ck: *core.Checkpoint, names_list: []const []const u8, rows_list: []const usize, cols: usize) !mtl.Buffer {
        var tot_rows: usize = 0;
        for (rows_list) |r| tot_rows += r;
        const b = try e.allocW(tot_rows * cols * 2);
        const dst = b.contents();
        var off: usize = 0;
        for (names_list, rows_list) |nm, r| {
            const t = try ck.get(nm);
            const expected_bytes = r * cols * 2;
            if (t.dtype != .bf16 or t.rank != 2 or t.shape[0] != r or t.shape[1] != cols or t.bytes.len != expected_bytes) {
                std.log.err("ideogram46 metal te: fused {s} mismatch", .{nm});
                return error.UnexpectedTensor;
            }
            @memcpy(dst[off..][0..expected_bytes], t.bytes);
            off += expected_bytes;
        }
        return b;
    }

    pub fn load(
        gpa: std.mem.Allocator,
        io: std.Io,
        device: mtl.Device,
        queue: mtl.Queue,
        k: *const mk.Kernels,
        te_dir: []const u8,
    ) !*Encoder {
        var ck: core.Checkpoint = .{ .gpa = gpa, .io = io };
        defer ck.close();
        try ck.add(te_dir, "model.safetensors");

        const e = try gpa.create(Encoder);
        errdefer gpa.destroy(e);
        e.* = .{
            .gpa = gpa,
            .device = device,
            .queue = queue,
            .k = k,
        };
        errdefer {
            for (e.buffers.items) |b| b.deinit();
            e.buffers.deinit(gpa);
        }

        e.embed_tokens = try e.take(&ck, "language_model.embed_tokens.weight", &.{ vocab_size, hidden });
        var n0: [128]u8 = undefined;
        var n1: [128]u8 = undefined;
        var n2: [128]u8 = undefined;

        for (0..layers) |l| {
            e.blocks[l] = .{
                .in_norm = try e.take(&ck, try std.fmt.bufPrint(&n0, "language_model.layers.{d}.input_layernorm.weight", .{l}), &.{hidden}),
                .post_norm = try e.take(&ck, try std.fmt.bufPrint(&n0, "language_model.layers.{d}.post_attention_layernorm.weight", .{l}), &.{hidden}),
                .q_norm = try e.take(&ck, try std.fmt.bufPrint(&n0, "language_model.layers.{d}.self_attn.q_norm.weight", .{l}), &.{head_dim}),
                .k_norm = try e.take(&ck, try std.fmt.bufPrint(&n0, "language_model.layers.{d}.self_attn.k_norm.weight", .{l}), &.{head_dim}),
                .qkv = try e.takeCat(&ck, &.{
                    try std.fmt.bufPrint(&n0, "language_model.layers.{d}.self_attn.q_proj.weight", .{l}),
                    try std.fmt.bufPrint(&n1, "language_model.layers.{d}.self_attn.k_proj.weight", .{l}),
                    try std.fmt.bufPrint(&n2, "language_model.layers.{d}.self_attn.v_proj.weight", .{l}),
                }, &.{ h_q * head_dim, h_kv * head_dim, h_kv * head_dim }, hidden),
                .o_proj = try e.take(&ck, try std.fmt.bufPrint(&n0, "language_model.layers.{d}.self_attn.o_proj.weight", .{l}), &.{ hidden, hidden }),
                .gate_up = try e.takeCat(&ck, &.{
                    try std.fmt.bufPrint(&n0, "language_model.layers.{d}.mlp.gate_proj.weight", .{l}),
                    try std.fmt.bufPrint(&n1, "language_model.layers.{d}.mlp.up_proj.weight", .{l}),
                }, &.{ intermediate, intermediate }, hidden),
                .down_proj = try e.take(&ck, try std.fmt.bufPrint(&n0, "language_model.layers.{d}.mlp.down_proj.weight", .{l}), &.{ hidden, intermediate }),
            };
        }
        return e;
    }

    pub fn deinit(e: *Encoder) void {
        e.freeScratch();
        for (e.buffers.items) |b| b.deinit();
        e.buffers.deinit(e.gpa);
        e.gpa.destroy(e);
    }

    fn freeScratch(e: *Encoder) void {
        for ([_]*?mtl.Buffer{
            &e.ids_buf,  &e.h_buf,    &e.xn_buf, &e.qkv_buf, &e.q_buf,    &e.k_buf,           &e.v_buf,
            &e.attn_out, &e.proj_buf, &e.gu_buf, &e.act_buf, &e.rope_buf, &e.stacked_out_buf,
        }) |slot| freeOptBuf(slot);
        e.max_seq = 0;
    }

    fn ensureScratch(e: *Encoder, l: usize) !void {
        if (l == 0) return error.InvalidShape;
        if (l <= e.max_seq) return;
        e.freeScratch();
        errdefer e.freeScratch();
        const opts = mtl.ResourceOptions.shared;
        e.ids_buf = try e.device.buffer(try mk.checkedMul(l, 4), opts);
        e.h_buf = try e.device.buffer(try mk.checkedMul(l, hidden * 2), opts);
        e.xn_buf = try e.device.buffer(try mk.checkedMul(l, hidden * 2), opts);
        e.qkv_buf = try e.device.buffer(try mk.checkedMul(l, (h_q + 2 * h_kv) * head_dim * 2), opts);
        e.q_buf = try e.device.buffer(try mk.checkedMul(l, h_q * head_dim * 2), opts);
        e.k_buf = try e.device.buffer(try mk.checkedMul(l, h_kv * head_dim * 2), opts);
        e.v_buf = try e.device.buffer(try mk.checkedMul(l, h_kv * head_dim * 2), opts);
        e.attn_out = try e.device.buffer(try mk.checkedMul(l, hidden * 2), opts);
        e.proj_buf = try e.device.buffer(try mk.checkedMul(l, hidden * 2), opts);
        e.gu_buf = try e.device.buffer(try mk.checkedMul(l, 2 * intermediate * 2), opts);
        e.act_buf = try e.device.buffer(try mk.checkedMul(l, intermediate * 2), opts);
        e.rope_buf = try e.device.buffer(try mk.checkedMul(l, half * 4 * 2), opts);
        e.stacked_out_buf = try e.device.buffer(try mk.checkedMul(l, hidden * num_taps * 2), opts);
        e.max_seq = l;
    }

    /// Run DeepStack Qwen3-VL-8B on `ids` into `e.stacked_out_buf` and return the shared Metal buffer.
    pub fn encodeIdsDevice(e: *Encoder, ids: []align(1) const i32) !mtl.Buffer {
        const l = ids.len;
        if (l == 0) return error.InvalidShape;
        for (ids) |id| {
            if (id < 0 or @as(usize, @intCast(id)) >= vocab_size) return error.InvalidTokenId;
        }
        try e.ensureScratch(l);

        @memcpy(e.ids_buf.?.contents()[0 .. l * 4], std.mem.sliceAsBytes(ids));

        const rope_f32 = e.rope_buf.?.slice(f32, 2 * l * half);
        const cs = rope_f32[0 .. l * half];
        const sn = rope_f32[l * half .. 2 * l * half];
        var omegas: [half]f64 = undefined;
        for (0..half) |j| {
            omegas[j] = 1.0 / std.math.pow(f64, rope_theta, @as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(head_dim)));
        }
        for (0..l) |r| {
            const pos: f64 = @floatFromInt(r);
            for (0..half) |j| {
                const ang: f32 = @floatCast(pos * omegas[j]);
                cs[r * half + j] = @cos(ang);
                sn[r * half + j] = @sin(ang);
            }
        }

        const pool = mtl.objc.Pool.push();
        defer pool.pop();

        const cb = e.queue.commandBuffer();
        const enc = cb.compute(.serial);
        const scale = @as(f32, @floatCast(1.0 / @sqrt(@as(f64, head_dim))));
        const sin_off = l * half * 4;

        try e.k.embedGather(enc, e.ids_buf.?, e.embed_tokens, e.h_buf.?, l, hidden);

        var tap_idx: usize = 0;
        for (0..layers) |layer| {
            const b = e.blocks[layer];
            try e.k.rmsnorm(enc, e.h_buf.?, b.in_norm, e.xn_buf.?, l, hidden, eps);
            try e.k.gemmBf16(enc, e.xn_buf.?, 0, b.qkv, 0, e.qkv_buf.?, 0, l, (h_q + 2 * h_kv) * head_dim, hidden);
            try e.k.qwen3QkRope(enc, e.qkv_buf.?, b.q_norm, b.k_norm, e.rope_buf.?, 0, e.rope_buf.?, sin_off, e.q_buf.?, e.k_buf.?, e.v_buf.?, l, h_q, h_kv, eps);
            try e.k.attnGqa128(enc, e.q_buf.?, e.k_buf.?, e.v_buf.?, e.attn_out.?, l, h_q, h_kv, scale);
            try e.k.gemmBf16(enc, e.attn_out.?, 0, b.o_proj, 0, e.proj_buf.?, 0, l, hidden, hidden);
            try e.k.residualAdd(enc, e.h_buf.?, e.proj_buf.?, l * hidden);

            try e.k.rmsnorm(enc, e.h_buf.?, b.post_norm, e.xn_buf.?, l, hidden, eps);
            try e.k.gemmBf16(enc, e.xn_buf.?, 0, b.gate_up, 0, e.gu_buf.?, 0, l, 2 * intermediate, hidden);
            try e.k.swiglu(enc, e.gu_buf.?, e.act_buf.?, l, intermediate);
            try e.k.gemmBf16(enc, e.act_buf.?, 0, b.down_proj, 0, e.proj_buf.?, 0, l, hidden, intermediate);
            try e.k.residualAdd(enc, e.h_buf.?, e.proj_buf.?, l * hidden);

            if (tap_idx < num_taps and layer == tap_layers[tap_idx]) {
                try e.k.scatterTap(enc, e.h_buf.?, e.stacked_out_buf.?, l, hidden, num_taps, tap_idx);
                tap_idx += 1;
            }
        }
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("ideogram46 metal te command failed: {s}", .{msg});
            return error.MetalCommandFailed;
        }
        return e.stacked_out_buf.?;
    }
};
