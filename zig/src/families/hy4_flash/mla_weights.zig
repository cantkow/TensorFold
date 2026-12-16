//! Head-local BF16 K and V projections for absorbed Hy4-flash attention.
const std = @import("std");
const core = @import("core");
const loader = @import("loader.zig");

pub const latent = 512;
pub const nope = 192;
pub const rope = 64;
pub const value_width = 256;
pub const query_stride = nope + rope;
pub const absorbed_stride = latent + rope;

pub const HeadRange = struct { first: u32, count: u32 };

/// The MLA path's head range: every packed kv_b buffer and FP array is sized from at most this many heads.
pub const max_heads = 64;

/// The checkpoint's own affine kv_b rows for the selected heads (per head
pub const Packed = struct {
    bits: u8,
    words: []u8,
    scales: []u8,
    biases: []u8,

    pub fn deinit(self: Packed, a: std.mem.Allocator) void {
        a.free(self.words);
        a.free(self.scales);
        a.free(self.biases);
    }
};

pub const Weights = struct {
    key: []u16,
    value: []u16,
    packed_rows: ?Packed = null,

    pub fn deinit(self: *Weights, a: std.mem.Allocator) void {
        a.free(self.key);
        a.free(self.value);
        if (self.packed_rows) |p| p.deinit(a);
        self.* = undefined;
    }
};

const per_head = nope + value_width;
const Input = union(enum) { bf16: []const u8, f16: []const u8, fp32: []const f32 };

fn word(input: Input, at: usize) u16 {
    return switch (input) {
        .bf16 => |bytes| std.mem.readInt(u16, bytes[2 * at ..][0..2], .little),
        .f16 => |bytes| blk: {
            const h: f16 = @bitCast(std.mem.readInt(u16, bytes[2 * at ..][0..2], .little));
            break :blk core.quant.convert.bf16(@floatCast(h));
        },
        .fp32 => |elements| core.quant.convert.bf16(elements[at]),
    };
}

fn split(a: std.mem.Allocator, input: Input, count: usize) !Weights {
    const keys = try a.alloc(u16, count * nope * latent);
    errdefer a.free(keys);
    const values = try a.alloc(u16, count * value_width * latent);
    errdefer a.free(values);
    for (0..count) |head| {
        const key_start = head * per_head * latent;
        const value_start = key_start + nope * latent;
        for (keys[head * nope * latent ..][0 .. nope * latent], 0..) |*item, i| item.* = word(input, key_start + i);
        for (values[head * value_width * latent ..][0 .. value_width * latent], 0..) |*item, i| item.* = word(input, value_start + i);
    }
    return .{ .key = keys, .value = values };
}

/// Split contiguous BF16 kv_b rows for the selected heads without changing their values.
pub fn splitBf16(a: std.mem.Allocator, raw: []const u8, count: usize) !Weights {
    if (count == 0 or count > max_heads or raw.len != count * per_head * latent * 2)
        return error.BadHy4MlaWeight;
    return split(a, .{ .bf16 = raw }, count);
}

/// Split contiguous F16 kv_b rows for the selected heads, converting each entry to BF16.
pub fn splitF16(a: std.mem.Allocator, raw: []const u8, count: usize) !Weights {
    if (count == 0 or count > max_heads or raw.len != count * per_head * latent * 2)
        return error.BadHy4MlaWeight;
    return split(a, .{ .f16 = raw }, count);
}

/// Per-channel symmetric int8 kv_b weights:
/// `key` holds `[heads, 512, 192]` int8 (transposed W_UK) followed by `[heads, 512]` f32 scales;
/// `value` holds `[heads, 256, 512]` int8 (W_UV) followed by `[heads, 256]` f32 scales.
pub const Q8Weights = struct {
    key: []u8,
    value: []u8,

    pub fn deinit(self: *Q8Weights, a: std.mem.Allocator) void {
        a.free(self.key);
        a.free(self.value);
        self.* = undefined;
    }
};

fn bf16ToF32(w: u16) f32 {
    return @bitCast(@as(u32, w) << 16);
}

fn quantizeRowI8(src: []const f32, dst: []i8) f32 {
    var amax: f32 = 0.0;
    for (src) |v| amax = @max(amax, @abs(v));
    const scale = if (amax > 0.0) amax / 127.0 else 0.0;
    const inv = if (scale > 0.0) 127.0 / amax else 0.0;
    for (src, dst) |v, *d| {
        const q = @round(v * inv);
        d.* = @intFromFloat(std.math.clamp(q, -127.0, 127.0));
    }
    return scale;
}

/// On-load symmetric per-channel int8 quantization of absorbed MLA `wk` (transposed to `[H, 512, 192]`) and `wv` (`[H, 256, 512]`).
pub fn quantizeQ8(a: std.mem.Allocator, w: Weights, heads: usize) !Q8Weights {
    if (heads == 0 or heads > max_heads or w.key.len != heads * nope * latent or w.value.len != heads * value_width * latent)
        return error.BadHy4MlaWeight;
    const k_q_bytes = heads * latent * nope;
    const k_s_bytes = heads * latent * @sizeOf(f32);
    const v_q_bytes = heads * value_width * latent;
    const v_s_bytes = heads * value_width * @sizeOf(f32);

    const key = try a.alloc(u8, k_q_bytes + k_s_bytes);
    errdefer a.free(key);
    const value = try a.alloc(u8, v_q_bytes + v_s_bytes);
    errdefer a.free(value);

    var k_row: [nope]f32 = undefined;
    var v_row: [latent]f32 = undefined;
    const k_q: []i8 = @ptrCast(key[0..k_q_bytes]);
    const k_s = key[k_q_bytes..];
    const v_q: []i8 = @ptrCast(value[0..v_q_bytes]);
    const v_s = value[v_q_bytes..];

    for (0..heads) |h| {
        const src_k = w.key[h * nope * latent ..][0 .. nope * latent];
        for (0..latent) |col| {
            for (0..nope) |r| k_row[r] = bf16ToF32(src_k[r * latent + col]);
            const dst_idx = (h * latent + col) * nope;
            const sc = quantizeRowI8(&k_row, k_q[dst_idx..][0..nope]);
            std.mem.writeInt(u32, k_s[(h * latent + col) * 4 ..][0..4], @bitCast(sc), .little);
        }
        const src_v = w.value[h * value_width * latent ..][0 .. value_width * latent];
        for (0..value_width) |r| {
            for (0..latent) |c| v_row[c] = bf16ToF32(src_v[r * latent + c]);
            const dst_idx = (h * value_width + r) * latent;
            const sc = quantizeRowI8(&v_row, v_q[dst_idx..][0..latent]);
            std.mem.writeInt(u32, v_s[(h * value_width + r) * 4 ..][0..4], @bitCast(sc), .little);
        }
    }
    return .{ .key = key, .value = value };
}

/// The owning rank reads only its selected heads. DFly2 reads its own BF16 projection when sharing target KV.
pub fn read(a: std.mem.Allocator, model: *loader.Loaded, kind: loader.Attention, layer: u32, range: HeadRange) !Weights {
    const index = try model.attentionTargetLayer(kind, layer);
    const t = model.config.value.text_config;
    const shape = t.headShape(index);
    if (t.kv_lora_rank != latent or shape.non_rotary != nope or shape.rotary != rope or shape.value != value_width)
        return error.UnsupportedHy4MlaGeometry;
    if (range.count == 0 or range.count > max_heads or range.first > shape.heads or range.count > shape.heads - range.first)
        return error.BadHeadRange;
    var key_buffer: [96]u8 = undefined;
    const prefix = switch (kind) {
        .target => "model.layers",
        .draft => "model.dfly_layers",
    };
    const base = try std.fmt.bufPrint(&key_buffer, "{s}.{d}.self_attn.kv_b_proj", .{ prefix, layer });
    const from = @as(usize, range.first) * per_head;
    const to = from + @as(usize, range.count) * per_head;
    const span: core.quant.Span = .{ .from = from, .to = to };
    const rows = @as(usize, shape.heads) * per_head;
    var name: [108]u8 = undefined;
    const weight_key = try std.fmt.bufPrint(&name, "{s}.weight", .{base});
    switch (kind) {
        .draft => {
            const raw = try model.checkpoint.expect(weight_key, .bf16, &.{ rows, latent });
            const selected = try core.quant.slice.takeRows(a, raw, &.{span});
            return splitBf16(a, selected.bytes, range.count);
        },
        .target => {
            const word_count = latent * @as(usize, model.bits) / 32;
            const words = try model.checkpoint.expect(weight_key, .u32, &.{ rows, word_count });
            const scale_key = try std.fmt.bufPrint(&name, "{s}.scales", .{base});
            const scales = try model.checkpoint.expect(scale_key, .bf16, &.{ rows, latent / 64 });
            const bias_key = try std.fmt.bufPrint(&name, "{s}.biases", .{base});
            const biases = try model.checkpoint.expect(bias_key, .bf16, &.{ rows, latent / 64 });
            const w_rows = try core.quant.slice.takeRows(a, words, &.{span});
            const s_rows = try core.quant.slice.takeRows(a, scales, &.{span});
            const b_rows = try core.quant.slice.takeRows(a, biases, &.{span});
            const dequant = try core.quant.mlx.dequant(a, w_rows, s_rows, b_rows, 64);
            defer a.free(dequant);
            var out = try split(a, .{ .fp32 = dequant }, range.count);
            errdefer out.deinit(a);
            const pw = try a.dupe(u8, w_rows.bytes);
            errdefer a.free(pw);
            const ps = try a.dupe(u8, s_rows.bytes);
            errdefer a.free(ps);
            out.packed_rows = .{ .bits = model.bits, .words = pw, .scales = ps, .biases = try a.dupe(u8, b_rows.bytes) };
            return out;
        },
    }
}

test "splitBf16 enforces the MLA head range and splits one head exactly" {
    const t = std.testing;
    const a = t.allocator;
    try t.expectError(error.BadHy4MlaWeight, splitBf16(a, &.{}, 0));
    try t.expectError(error.BadHy4MlaWeight, splitBf16(a, &.{}, max_heads + 1));
    const raw = try a.alloc(u8, per_head * latent * 2);
    defer a.free(raw);
    for (0..per_head * latent) |i| std.mem.writeInt(u16, raw[2 * i ..][0..2], @truncate(i *% 7), .little);
    var w = try splitBf16(a, raw, 1);
    defer w.deinit(a);
    try t.expectEqual(nope * latent, w.key.len);
    try t.expectEqual(value_width * latent, w.value.len);
    for (w.key, 0..) |got, i| try t.expectEqual(@as(u16, @truncate(i *% 7)), got);
    for (w.value, 0..) |got, i| try t.expectEqual(@as(u16, @truncate((nope * latent + i) *% 7)), got);
}
