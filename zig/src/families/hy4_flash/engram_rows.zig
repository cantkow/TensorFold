//! Gather Hy4-flash's selected Engram rows from either the MLX affine checkpoint or EXL3 ngram_embedding sidecar.
const std = @import("std");
const core = @import("core");
const engram = @import("engram.zig");
const loader = @import("loader.zig");

const group = 32;
const head_width = 96;

/// Borrows the loader's checkpoint mapping. The large embedding table can stay in file-backed memory.
fn willNeedBytes(bytes: []const u8, row_bytes: usize, rows: []const u32) void {
    const os = @import("builtin").os.tag;
    if (os != .macos and os != .linux) return;
    if (bytes.len == 0 or row_bytes == 0) return;
    const page = std.heap.pageSize();
    const base = @intFromPtr(bytes.ptr);
    for (rows) |r| {
        const off = @as(usize, r) * row_bytes;
        if (off + row_bytes > bytes.len) continue;
        const lo = std.mem.alignBackward(usize, base + off, page);
        const hi = std.mem.alignForward(usize, base + off + row_bytes, page);
        _ = std.c.madvise(@ptrFromInt(lo), hi - lo, std.c.MADV.WILLNEED);
    }
}

fn willNeed(t: core.checkpoint_host.Tensor, spans: []const core.quant.Span) void {
    const os = @import("builtin").os.tag;
    if (os != .macos and os != .linux) return;
    if (t.shape[0] == 0 or t.bytes.len == 0) return;
    const row = t.bytes.len / t.shape[0];
    const page = std.heap.pageSize();
    for (spans) |span| {
        const lo = std.mem.alignBackward(usize, @intFromPtr(t.bytes.ptr) + span.from * row, page);
        const hi = std.mem.alignForward(usize, @intFromPtr(t.bytes.ptr) + span.to * row, page);
        _ = std.c.madvise(@ptrFromInt(lo), hi - lo, std.c.MADV.WILLNEED);
    }
}

fn adviseRandomBytes(bytes: []const u8) void {
    const os = @import("builtin").os.tag;
    if (os != .macos and os != .linux) return;
    if (bytes.len == 0) return;
    const page = std.heap.pageSize();
    const lo = std.mem.alignBackward(usize, @intFromPtr(bytes.ptr), page);
    const hi = std.mem.alignForward(usize, @intFromPtr(bytes.ptr) + bytes.len, page);
    _ = std.c.madvise(@ptrFromInt(lo), hi - lo, std.c.MADV.RANDOM);
}

pub const Exl3Trellis = struct {
    trellis_bytes: []const u8,
    head_bias: [engram.columns * head_width * 2]u8,
    rows: usize,
    row_bytes: usize,
    k_bits: u8,
};

pub const Backing = union(enum) {
    affine: core.quant.mlx.Host,
    exl3: Exl3Trellis,
};

pub const Table = struct {
    map: engram.TokenMap,
    hash: engram.Layer,
    backing: Backing,
    width: usize,

    pub fn open(model: *loader.Loaded, layer_number: u32) !Table {
        const text = model.config.value.text_config;
        if (std.mem.indexOfScalar(u32, text.engram_layer_ids, layer_number) == null) return error.UnknownEngramLayer;
        const hash = try engram.Layer.open(text, layer_number);
        const rows = try text.engramRows(layer_number);
        const width = text.engram_n_embed_per_ngram / engram.heads;
        if (width == 0 or width % group != 0) return error.BadEngramGeometry;

        var buffer: [192]u8 = undefined;
        var name = try std.fmt.bufPrint(&buffer, "model.layers.{d}.engram_layer.lookup_table", .{layer_number - 1});
        const lookup_tensor = try model.checkpoint.get(name);
        if (lookup_tensor.dtype != .i32 or lookup_tensor.rank != 1) return error.BadEngramMap;
        const map = try engram.TokenMap.open(lookup_tensor.bytes, text);

        const prefix = "model.layers.{d}.engram_layer.multi_head_embedding.embedding";
        switch (model.format) {
            .affine => {
                name = try std.fmt.bufPrint(&buffer, prefix ++ ".weight", .{layer_number - 1});
                const words = try model.checkpoint.expect(name, .u32, &.{ rows, @as(usize, width) * model.bits / 32 });
                try model.checkpoint.adviseRandom(name);
                name = try std.fmt.bufPrint(&buffer, prefix ++ ".scales", .{layer_number - 1});
                const scales = try model.checkpoint.expect(name, .bf16, &.{ rows, width / group });
                try model.checkpoint.adviseRandom(name);
                name = try std.fmt.bufPrint(&buffer, prefix ++ ".biases", .{layer_number - 1});
                const biases = try model.checkpoint.expect(name, .bf16, &.{ rows, width / group });
                try model.checkpoint.adviseRandom(name);
                return .{
                    .map = map,
                    .hash = hash,
                    .backing = .{ .affine = .{ .words = words, .scales = scales, .biases = biases, .bits = model.bits, .group = group } },
                    .width = width,
                };
            },
            .exl3 => {
                if (width != head_width) return error.BadEngramGeometry;
                const nf = if (model.ngram_file) |*f| f else return error.MissingHy4EngramTable;
                name = try std.fmt.bufPrint(&buffer, prefix ++ ".trellis", .{layer_number - 1});
                const trellis = (try nf.tensor(name)) orelse return error.MissingHy4EngramTable;
                if (trellis.dtype != .i16 or trellis.rank != 2 or trellis.shape[0] != rows or trellis.shape[1] < 2)
                    return error.BadEngramGeometry;
                const words_per_row = trellis.shape[1];
                const total_bits = (words_per_row - 1) * 16;
                if (total_bits % head_width != 0) return error.BadEngramGeometry;
                const k_bits_usize = total_bits / head_width;
                if (k_bits_usize == 0 or k_bits_usize > 8) return error.BadEngramGeometry;
                const row_bytes = words_per_row * 2;
                if (trellis.bytes.len != rows * row_bytes) return error.BadEngramGeometry;
                adviseRandomBytes(trellis.bytes);

                name = try std.fmt.bufPrint(&buffer, prefix ++ ".head_bias", .{layer_number - 1});
                const hb = (try nf.tensor(name)) orelse return error.MissingHy4EngramTable;
                if (!hb.is(.f16, &.{ engram.columns, head_width })) return error.BadEngramGeometry;
                var head_bias: [engram.columns * head_width * 2]u8 = undefined;
                @memcpy(&head_bias, hb.bytes);

                // Validate sidecar hash metadata matches config-derived engram.Layer.
                name = try std.fmt.bufPrint(&buffer, prefix ++ ".head_offsets", .{layer_number - 1});
                if (try nf.tensor(name)) |ho| {
                    if (!ho.is(.i64, &.{engram.columns})) return error.BadEngramGeometry;
                    for (0..engram.columns) |h| {
                        const v = std.mem.readInt(i64, ho.bytes[h * 8 ..][0..8], .little);
                        if (v != @as(i64, hash.offsets[h])) return error.BadEngramGeometry;
                    }
                }
                name = try std.fmt.bufPrint(&buffer, prefix ++ ".head_vocab_sizes", .{layer_number - 1});
                if (try nf.tensor(name)) |hv| {
                    if (!hv.is(.i64, &.{engram.columns})) return error.BadEngramGeometry;
                    for (0..engram.columns) |h| {
                        const v = std.mem.readInt(i64, hv.bytes[h * 8 ..][0..8], .little);
                        if (v != @as(i64, hash.primes[h])) return error.BadEngramGeometry;
                    }
                }
                name = try std.fmt.bufPrint(&buffer, prefix ++ ".layer_multipliers", .{layer_number - 1});
                if (try nf.tensor(name)) |lm| {
                    if (!lm.is(.i64, &.{engram.order})) return error.BadEngramGeometry;
                    for (0..engram.order) |o| {
                        const v = std.mem.readInt(i64, lm.bytes[o * 8 ..][0..8], .little);
                        if (v != @as(i64, @intCast(hash.multipliers[o]))) return error.BadEngramGeometry;
                    }
                }
                return .{
                    .map = map,
                    .hash = hash,
                    .backing = .{ .exl3 = .{
                        .trellis_bytes = trellis.bytes,
                        .head_bias = head_bias,
                        .rows = rows,
                        .row_bytes = row_bytes,
                        .k_bits = @intCast(k_bits_usize),
                    } },
                    .width = width,
                };
            },
        }
    }

    pub fn isExl3(self: Table) bool {
        return self.backing == .exl3;
    }

    /// The table rows a token window reads, one a column (the gather's spans).
    pub fn windowRows(self: Table, window: [engram.order]u32) [engram.columns]u32 {
        return self.hash.hash(self.map, window);
    }

    pub fn elementsPerToken(self: Table) usize {
        return engram.columns * self.width;
    }

    /// Each window is current token first, then older tokens, padded by the caller for a new stream.
    pub fn gather(self: Table, a: std.mem.Allocator, windows: []const [engram.order]u32, output: []u16) !void {
        const cells = try std.math.mul(usize, windows.len, self.elementsPerToken());
        if (output.len != cells) return error.BadEngramOutput;
        if (windows.len == 0) return;

        switch (self.backing) {
            .affine => |aff| {
                const spans = try a.alloc(core.quant.Span, windows.len * engram.columns);
                defer a.free(spans);
                for (windows, 0..) |window, token| {
                    for (self.hash.hash(self.map, window), 0..) |row, head| {
                        const index: usize = row;
                        spans[token * engram.columns + head] = .{ .from = index, .to = index + 1 };
                    }
                }
                // Ask for every row's pages at once (asynchronous read-ahead)
                for ([_]core.checkpoint_host.Tensor{ aff.words, aff.scales, aff.biases }) |t| willNeed(t, spans);
                const words = try core.quant.slice.takeRows(a, aff.words, spans);
                defer a.free(words.bytes);
                const scales = try core.quant.slice.takeRows(a, aff.scales, spans);
                defer a.free(scales.bytes);
                const biases = try core.quant.slice.takeRows(a, aff.biases, spans);
                defer a.free(biases.bytes);
                const values = try core.quant.mlx.dequant(a, words, scales, biases, group);
                defer a.free(values);
                for (output, values) |*word, v| word.* = core.quant.convert.bf16(v);
            },
            .exl3 => |ex| {
                const row_ids = try a.alloc(u32, windows.len * engram.columns);
                defer a.free(row_ids);
                for (windows, 0..) |window, token| {
                    const hashed = self.hash.hash(self.map, window);
                    @memcpy(row_ids[token * engram.columns ..][0..engram.columns], &hashed);
                }
                willNeedBytes(ex.trellis_bytes, ex.row_bytes, row_ids);
                var decoded: [head_width]f16 = undefined;
                for (0..windows.len) |token| {
                    for (0..engram.columns) |head| {
                        const row_idx: usize = row_ids[token * engram.columns + head];
                        if (row_idx >= ex.rows) return error.BadEngramRow;
                        const packed_row = ex.trellis_bytes[row_idx * ex.row_bytes ..][0..ex.row_bytes];
                        const bias = ex.head_bias[head * head_width * 2 ..][0 .. head_width * 2];
                        if (ex.k_bits == 8) {
                            try core.exl3_ngram.decode8(packed_row, bias, &decoded);
                        } else {
                            try core.exl3_ngram.decodeK(packed_row, bias, &decoded, ex.k_bits);
                        }
                        const dst = output[(token * engram.columns + head) * head_width ..][0..head_width];
                        for (dst, decoded) |*d, v| d.* = core.quant.convert.bf16(@floatCast(v));
                    }
                }
            },
        }
    }
};
