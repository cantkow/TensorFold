//! Backend-neutral placement keeps lexical tables mapped and uploads each projection in its stored weight format.
const std = @import("std");
const cfg = @import("config.zig");
const schema = @import("weights.zig");
const Reader = @import("reader.zig").Reader;
const wo = @import("core").weight_only;
const st = @import("core").safetensors;
const quant = @import("core").quant;
const embed = @import("input_embedding.zig");

pub fn centeredNorm(name: []const u8) bool {
    for ([_][]const u8{ ".pre_fc_norm_embedding.weight", ".pre_fc_norm_hidden.weight", ".hc_norm.weight", ".q_norm.weight", ".k_norm.weight", ".q_layernorm.weight", ".k_layernorm.weight", ".norm_key.weight", ".norm_query.weight", ".norm_conv.weight" }) |tail|
        if (std.mem.endsWith(u8, name, tail)) return true;
    return false;
}

/// B.upload finishes its host copy before returning. The owner drains all inference work before releasing buffers.
pub fn Placed(comptime B: type) type {
    return struct {
        const Self = @This();
        pub const Matrix = struct {
            weight: B.Buffer,
            scales: B.Buffer,
            biases: B.Buffer,
            params: wo.Params,
        };
        const CachedPle = struct {
            shards: [][]const u8,
            locs: ?[]st.Location = null,
            rows_per_shard: usize,
            cols: usize,
            is_bf16: bool,
            scale: f32,
            fp8_lut: [256]u16,
        };
        const CachedEmbed = struct {
            bytes: []const u8,
            loc: ?st.Location = null,
            rows: usize,
            cols: usize,
        };
        a: std.mem.Allocator,
        storage: std.heap.ArenaAllocator,
        backend: *B,
        reader: *Reader,
        c: *const cfg.Config,
        matrices: std.StringHashMapUnmanaged(Matrix) = .empty,
        vectors: std.StringHashMapUnmanaged(B.Buffer) = .empty,
        ple_cache: std.StringHashMapUnmanaged(CachedPle) = .empty,
        embed_cache: std.StringHashMapUnmanaged(CachedEmbed) = .empty,
        allocations: std.ArrayList(B.Buffer) = .empty,
        dummy: B.Buffer = undefined,
        bytes: u64 = 0,
        dry: bool = true,
        input: embed.Held(B) = .{},
        embedding_bytes: embed.Bytes = .{},
        /// The text model, or the MTP draft head (whose tensors plain decoding never places).
        pub const Part = enum { model, mtp };
        fn walk(self: *Self, part: Part, problem: *cfg.Problem) !void {
            const r = self.reader;
            return switch (part) {
                .model => schema.walkLayout(self.c, r.namespace, r.stats.packed_ple, r.stats.shared_expert, self, problem),
                .mtp => schema.walkMtp(self.c, self, problem),
            };
        }
        pub fn measure(a: std.mem.Allocator, reader: *Reader, c: *const cfg.Config, problem: *cfg.Problem) !u64 {
            return measurePart(a, reader, c, .model, problem);
        }
        pub fn measurePart(a: std.mem.Allocator, reader: *Reader, c: *const cfg.Config, part: Part, problem: *cfg.Problem) !u64 {
            var out: Self = .{ .a = a, .storage = .init(a), .backend = undefined, .reader = reader, .c = c };
            defer out.storage.deinit();
            try out.addBytes(4);
            try out.walk(part, problem);
            return out.bytes;
        }
        pub fn open(a: std.mem.Allocator, backend: *B, reader: *Reader, c: *const cfg.Config, budget: u64, problem: *cfg.Problem) !Self {
            return openFor(a, backend, reader, c, budget, .auto, problem);
        }
        pub fn measureFor(a: std.mem.Allocator, reader: *Reader, c: *const cfg.Config, mode: embed.Residency, problem: *cfg.Problem) !embed.Summary {
            if (comptime !@hasDecl(B, "Mapped")) if (mode == .host) return problem.reject("--embedding-residency host: backend has no mapped-host storage");
            const embedding = try embed.measure(B, reader, c, mode, problem);
            const extra = if (mode == .device and !c.tie_embeddings) embedding.device else 0;
            return .{ .device = try std.math.add(u64, try measure(a, reader, c, problem), extra), .embedding = embedding };
        }
        pub fn openFor(a: std.mem.Allocator, backend: *B, reader: *Reader, c: *const cfg.Config, budget: u64, mode: embed.Residency, problem: *cfg.Problem) !Self {
            return openPartFor(a, backend, reader, c, .model, budget, mode, problem);
        }
        pub fn openPart(a: std.mem.Allocator, backend: *B, reader: *Reader, c: *const cfg.Config, part: Part, budget: u64, problem: *cfg.Problem) !Self {
            return openPartFor(a, backend, reader, c, part, budget, .auto, problem);
        }
        fn openPartFor(a: std.mem.Allocator, backend: *B, reader: *Reader, c: *const cfg.Config, part: Part, budget: u64, mode: embed.Residency, problem: *cfg.Problem) !Self {
            var out: Self = .{ .a = a, .storage = .init(a), .backend = backend, .reader = reader, .c = c };
            errdefer out.drop();
            if (part == .model) {
                out.embedding_bytes = try embed.measure(B, reader, c, mode, problem);
                if (comptime !@hasDecl(B, "Mapped")) if (mode == .host) return problem.reject("--embedding-residency host: backend has no mapped-host storage");
            }
            // The whole path is counted before the first device allocation, including widened scalar vectors.
            try out.addBytes(4);
            try out.walk(part, problem);
            const added = part == .model and mode == .device and !c.tie_embeddings;
            if (added) try out.addBytes((try embed.weight(reader)).bytes.len);
            if (out.bytes > budget) return error.Qwen4WeightsDoNotFit;
            const expected = out.bytes;
            out.bytes = 0;
            out.dry = false;
            out.dummy = try out.put(&.{ 0, 0, 0, 0 });
            try out.walk(part, problem);
            if (part == .model) {
                var key: [256]u8 = undefined;
                const tied: ?B.Buffer = if (c.tie_embeddings) out.matrices.get(try std.fmt.bufPrint(&key, "{s}embed_tokens", .{reader.namespace.prefix()})).?.weight else null;
                out.input = try embed.Held(B).open(backend, reader, mode, tied, problem);
                if (added) try out.addBytes((try embed.weight(reader)).bytes.len);
            }
            if (out.bytes != expected) return error.Qwen4PlacementChanged;
            return out;
        }
        fn stack(self: *Self, name: []const u8, want: schema.Want) !void {
            const t = try self.reader.get(name);
            const experts = want.shape.dims[0];
            const rows = want.shape.dims[1];
            const k = want.shape.dims[2];
            const fused = rows == 2 * self.c.intermediate and k == self.c.hidden;
            const parts: usize = if (fused) 2 else 1;
            const n = rows / parts;
            const bytes = n * k * 2;
            if (t.bytes.len != experts * parts * bytes) return error.Qwen4ExpertStackShape;
            const mem = self.storage.allocator();
            for (0..experts) |e| for (0..parts) |j| {
                const slice = t.bytes[(e * parts + j) * bytes ..][0..bytes];
                if (self.dry) {
                    try self.addBytes(bytes);
                    continue;
                }
                const key = if (fused) try std.fmt.allocPrint(mem, "{s}.{d}.{s}", .{ name, e, if (j == 0) "gate" else "up" }) else try std.fmt.allocPrint(mem, "{s}.{d}", .{ name, e });
                const p: wo.Params = .{ .rows = 1, .n = @intCast(n), .k = @intCast(k), .format = .bf16, .group = 64, .scale_kind = .bf16, .global_scale = 1 };
                _ = try wo.validate(p);
                try self.matrices.put(mem, key, .{ .weight = try self.put(slice), .scales = self.dummy, .biases = self.dummy, .params = p });
            };
        }
        fn addBytes(self: *Self, len: usize) !void {
            self.bytes = try std.math.add(u64, self.bytes, try B.allocationBytes(len));
        }
        fn put(self: *Self, bytes: []const u8) !B.Buffer {
            try self.addBytes(bytes.len);
            const buffer = try self.backend.upload(bytes);
            errdefer self.backend.release(buffer);
            try self.allocations.append(self.a, buffer);
            return buffer;
        }
        fn tensor(self: *Self, name: []const u8, tail: []const u8) !st.Tensor {
            var buf: [320]u8 = undefined;
            return self.reader.get(try std.fmt.bufPrint(&buf, "{s}.{s}", .{ name, tail }));
        }
        fn locateTail(self: *Self, name: []const u8, tail: []const u8) !st.Location {
            var buf: [320]u8 = undefined;
            return self.reader.locate(try std.fmt.bufPrint(&buf, "{s}.{s}", .{ name, tail }));
        }
        fn raw(self: *Self, name: []const u8, tail: []const u8) !B.Buffer {
            if (self.reader.checkpoint.isUnmapped()) {
                const loc = try self.locateTail(name, tail);
                if (self.dry) {
                    try self.addBytes(loc.len);
                    return undefined;
                }
                const bytes = try loc.readAlloc(self.a);
                defer self.a.free(bytes);
                return self.put(bytes);
            }
            const t = try self.tensor(name, tail);
            if (self.dry) {
                try self.addBytes(t.bytes.len);
                return undefined;
            }
            return self.put(t.bytes);
        }
        pub fn take(self: *Self, name: []const u8, want: schema.Want) !void {
            if (want.role == .integer_vector or want.role == .fp8_table or want.role == .bf16_table or want.role == .table_scale) return;
            if (want.role == .expert_stack) return self.stack(name, want);
            if (want.role == .embedding and !(self.c.tie_embeddings and std.mem.endsWith(u8, name, "embed_tokens"))) return;
            const mem = self.storage.allocator();
            if (want.role != .matrix and want.role != .embedding) {
                const unmapped = self.reader.checkpoint.isUnmapped();
                const dtype = if (unmapped) (try self.reader.locate(name)).dtype else (try self.reader.get(name)).dtype;
                const byte_len = if (unmapped) (try self.reader.locate(name)).len else (try self.reader.get(name)).bytes.len;
                const count = byte_len / dtype.size();
                const bytes = try std.math.mul(usize, count, 4);
                if (self.dry) return self.addBytes(bytes);
                const raw_bytes = if (unmapped) try (try self.reader.locate(name)).readAlloc(self.a) else null;
                defer if (raw_bytes) |rb| self.a.free(rb);
                const src_bytes: []const u8 = raw_bytes orelse (try self.reader.get(name)).bytes;
                const widened = try mem.alloc(f32, count);
                for (widened, 0..) |*v, i| v.* = switch (dtype) {
                    .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, src_bytes[2 * i ..][0..2], .little)) << 16),
                    .f32 => @bitCast(std.mem.readInt(u32, src_bytes[4 * i ..][0..4], .little)),
                    else => return error.Qwen4VectorStorage,
                };
                // These HF names store gamma, while the shared native kernels read the prepared F32 multiplier.
                if (centeredNorm(name) and self.c.norm_weights == .hf_gamma) for (widened) |*v| {
                    v.* = 1 + v.*;
                };
                const key = try mem.dupe(u8, name);
                try self.vectors.put(mem, key, try self.put(std.mem.sliceAsBytes(widened)));
                return;
            }
            const recipe = want.recipe;
            const scale = switch (recipe.format) {
                .bf16 => self.dummy,
                .mlx4, .mlx8 => try self.raw(name, "scales"),
                .fp8 => self.dummy,
                .nvfp4 => try self.raw(name, "weight_scale"),
            };
            const biases = if (recipe.format == .mlx4 or recipe.format == .mlx8) try self.raw(name, "biases") else self.dummy;
            const weight = try self.raw(name, "weight");
            if (self.dry) return;
            const kind: wo.Scale = if (recipe.format == .mlx4 or recipe.format == .mlx8) switch ((try self.locateTail(name, "scales")).dtype) {
                .bf16 => .bf16,
                .f16 => .f16,
                .f32 => .f32,
                else => return error.Qwen4ScaleStorage,
            } else .bf16;
            const global: f32 = if (recipe.format == .fp8 or recipe.format == .nvfp4) blk: {
                const tail = if (recipe.format == .fp8) "weight_scale" else "weight_scale_2";
                if (self.reader.checkpoint.isUnmapped()) {
                    const loc = try self.locateTail(name, tail);
                    var b4: [4]u8 = undefined;
                    try loc.readInto(0, &b4);
                    break :blk @bitCast(std.mem.readInt(u32, &b4, .little));
                }
                const t = try self.tensor(name, tail);
                break :blk @bitCast(std.mem.readInt(u32, t.bytes[0..4], .little));
            } else 1;
            const p: wo.Params = .{
                .rows = 1,
                .n = @intCast(want.shape.dims[0]),
                .k = @intCast(want.shape.dims[1]),
                .format = @fromBackingInt(@intCast(@backingInt(recipe.format))),
                .group = if (recipe.format == .mlx4 or recipe.format == .mlx8) @intCast(recipe.group) else 64,
                .scale_kind = kind,
                .global_scale = global,
            };
            _ = try wo.validate(p);
            try self.matrices.put(mem, try mem.dupe(u8, name), .{ .weight = weight, .scales = scale, .biases = biases, .params = p });
        }
        /// Batched parallel PLE table lookup for prefill (8 threads when rows >= 256, single CachedPle fetch).
        pub fn lookupPleBatch(self: *Self, name: []const u8, ids_all: []const usize, rows: usize, heads: usize, width: usize, out: []u16, problem: *cfg.Problem) !void {
            if (rows == 0) return;
            if (self.c.experts > 0 and std.mem.endsWith(u8, name, ".ngram_embedding")) {
                // Ensure ple_cache entry is populated once before spawning workers.
                try self.lookup(name, ids_all[0], out[0..width], problem);
                const cached = self.ple_cache.get(name) orelse return error.Qwen4MoeTableShardShape;
                if (cached.cols != width) return error.Qwen4MoeTableShardShape;
                const n_shards = if (cached.locs) |ls| ls.len else cached.shards.len;
                for (ids_all) |id| if (id / cached.rows_per_shard >= n_shards) return error.Qwen4LookupShape;
                const ple_dim = heads * width;
                if (cached.locs != null) {
                    // Unmapped pread() path: zero virtual address space, ~2 KB/token direct NVMe reads.
                    for (0..rows) |r| for (0..heads) |j| {
                        try self.lookup(name, ids_all[r * heads + j], out[r * ple_dim + j * width ..][0..width], problem);
                    };
                    return;
                }
                const Worker = struct {
                    cached: CachedPle,
                    ids: []const usize,
                    out: []u16,
                    heads: usize,
                    width: usize,
                    ple_dim: usize,
                    r0: usize,
                    r1: usize,
                    fn run(ctx: @This()) void {
                        const esz: usize = if (ctx.cached.is_bf16) 2 else 1;
                        const row_b = ctx.width * esz;
                        const rps = ctx.cached.rows_per_shard;
                        const lut = &ctx.cached.fp8_lut;
                        for (ctx.r0..ctx.r1) |r| {
                            const id_row = ctx.ids[r * ctx.heads ..][0..ctx.heads];
                            const dst_row = ctx.out[r * ctx.ple_dim ..][0..ctx.ple_dim];
                            for (id_row, 0..) |id, j| {
                                if (j + 2 < ctx.heads) {
                                    const nid = id_row[j + 2];
                                    const nsh = ctx.cached.shards[nid / rps];
                                    @prefetch(nsh.ptr + (nid % rps) * row_b, .{ .rw = .read, .locality = 0, .cache = .data });
                                }
                                const shard_id = id / rps;
                                const start = (id % rps) * row_b;
                                const src = ctx.cached.shards[shard_id][start..][0..row_b];
                                const dst = dst_row[j * ctx.width ..][0..ctx.width];
                                if (ctx.cached.is_bf16) {
                                    @memcpy(std.mem.sliceAsBytes(dst), src);
                                } else {
                                    var k: usize = 0;
                                    while (k + 4 <= ctx.width) : (k += 4) {
                                        dst[k] = lut[src[k]];
                                        dst[k + 1] = lut[src[k + 1]];
                                        dst[k + 2] = lut[src[k + 2]];
                                        dst[k + 3] = lut[src[k + 3]];
                                    }
                                    while (k < ctx.width) : (k += 1) dst[k] = lut[src[k]];
                                }
                            }
                        }
                    }
                };
                if (rows >= 256) {
                    var threads: [23]std.Thread = undefined;
                    var spawned: usize = 0;
                    const n_workers: usize = @min(@as(usize, 24), @max(@as(usize, 8), std.Thread.getCpuCount() catch 8));
                    const chunk = (rows + n_workers - 1) / n_workers;
                    for (1..n_workers) |wi| {
                        const r0 = wi * chunk;
                        if (r0 >= rows) break;
                        const r1 = @min(rows, r0 + chunk);
                        threads[spawned] = std.Thread.spawn(.{}, Worker.run, .{Worker{
                            .cached = cached,
                            .ids = ids_all,
                            .out = out,
                            .heads = heads,
                            .width = width,
                            .ple_dim = ple_dim,
                            .r0 = r0,
                            .r1 = r1,
                        }}) catch break;
                        spawned += 1;
                    }
                    const first_end = if (spawned > 0) @min(rows, chunk) else rows;
                    Worker.run(.{ .cached = cached, .ids = ids_all, .out = out, .heads = heads, .width = width, .ple_dim = ple_dim, .r0 = 0, .r1 = first_end });
                    if (spawned < n_workers - 1 and first_end < rows) {
                        const tail_start = (spawned + 1) * chunk;
                        if (tail_start < rows) Worker.run(.{ .cached = cached, .ids = ids_all, .out = out, .heads = heads, .width = width, .ple_dim = ple_dim, .r0 = tail_start, .r1 = rows });
                    }
                    for (threads[0..spawned]) |t| t.join();
                    return;
                }
                Worker.run(.{ .cached = cached, .ids = ids_all, .out = out, .heads = heads, .width = width, .ple_dim = ple_dim, .r0 = 0, .r1 = rows });
                return;
            }
            const ple_dim = heads * width;
            for (0..rows) |r| for (0..heads) |j| {
                try self.lookup(name, ids_all[r * heads + j], out[r * ple_dim + j * width ..][0..width], problem);
            };
        }
        /// Batched parallel BF16 token embedding lookup + stream broadcast for prefill.
        pub fn lookupEmbedBatch(self: *Self, name: []const u8, tokens: []const u32, hidden: usize, streams: usize, out: []u16, problem: *cfg.Problem) !void {
            if (tokens.len == 0) return;
            try self.lookup(name, tokens[0], out[0..hidden], problem);
            for (1..streams) |s| @memcpy(out[s * hidden ..][0..hidden], out[0..hidden]);
            if (tokens.len == 1) return;
            if (self.embed_cache.get(name)) |cached| {
                if (cached.loc == null) {
                    for (tokens) |tok| if (tok >= cached.rows) return error.TokenOutOfRange;
                const Worker = struct {
                    bytes: []const u8,
                    tokens: []const u32,
                    out: []u16,
                    hidden: usize,
                    streams: usize,
                    r0: usize,
                    r1: usize,
                    fn run(ctx: @This()) void {
                        const row_b = ctx.hidden * 2;
                        for (ctx.r0..ctx.r1) |r| {
                            const src = ctx.bytes[ctx.tokens[r] * row_b ..][0..row_b];
                            const dst0 = ctx.out[r * ctx.streams * ctx.hidden ..][0..ctx.hidden];
                            @memcpy(std.mem.sliceAsBytes(dst0), src);
                            for (1..ctx.streams) |s| @memcpy(ctx.out[(r * ctx.streams + s) * ctx.hidden ..][0..ctx.hidden], dst0);
                        }
                    }
                };
                if (tokens.len >= 256) {
                    var threads: [7]std.Thread = undefined;
                    var spawned: usize = 0;
                    const n_workers: usize = 8;
                    const chunk = (tokens.len + n_workers - 1) / n_workers;
                    for (1..n_workers) |wi| {
                        const r0 = wi * chunk;
                        if (r0 >= tokens.len) break;
                        const r1 = @min(tokens.len, r0 + chunk);
                        threads[spawned] = std.Thread.spawn(.{}, Worker.run, .{Worker{
                            .bytes = cached.bytes,
                            .tokens = tokens,
                            .out = out,
                            .hidden = hidden,
                            .streams = streams,
                            .r0 = r0,
                            .r1 = r1,
                        }}) catch break;
                        spawned += 1;
                    }
                    const first_end = if (spawned > 0) @min(tokens.len, chunk) else tokens.len;
                    Worker.run(.{ .bytes = cached.bytes, .tokens = tokens, .out = out, .hidden = hidden, .streams = streams, .r0 = 1, .r1 = first_end });
                    if (spawned < n_workers - 1 and first_end < tokens.len) {
                        const tail_start = (spawned + 1) * chunk;
                        if (tail_start < tokens.len) Worker.run(.{ .bytes = cached.bytes, .tokens = tokens, .out = out, .hidden = hidden, .streams = streams, .r0 = tail_start, .r1 = tokens.len });
                    }
                    for (threads[0..spawned]) |t| t.join();
                    return;
                }
                Worker.run(.{ .bytes = cached.bytes, .tokens = tokens, .out = out, .hidden = hidden, .streams = streams, .r0 = 1, .r1 = tokens.len });
                return;
                }
            }
            for (tokens[1..], 1..) |token, r| {
                const first = out[r * streams * hidden ..][0..hidden];
                try self.lookup(name, token, first, problem);
                for (1..streams) |s| @memcpy(out[(r * streams + s) * hidden ..][0..hidden], first);
            }
        }
        /// The checkpoint's row is a lookup, not a projection: only the selected row is decoded and staged.
        pub fn lookup(self: *Self, name: []const u8, id: usize, out: []u16, problem: *cfg.Problem) !void {
            if (self.c.experts > 0 and std.mem.endsWith(u8, name, ".ngram_embedding")) {
                const cached = self.ple_cache.get(name) orelse blk: {
                    const unmapped = self.reader.checkpoint.isUnmapped();
                    const first = try self.locateTail(name, "shard_0.weight");
                    if (first.rank != 2 or first.shape[0] == 0 or first.shape[1] != out.len) return error.Qwen4MoeTableShardShape;
                    const is_bf16 = self.reader.stats.packed_ple == .bf16;
                    const scale: f32 = if (is_bf16) 1 else sc_blk: {
                        if (unmapped) {
                            const sloc = try self.locateTail(name, "weight_scale");
                            var sb: [4]u8 = undefined;
                            try sloc.readInto(0, sb[0..@min(4, sloc.len)]);
                            break :sc_blk switch (sloc.dtype) {
                                .f32 => @bitCast(std.mem.readInt(u32, sb[0..4], .little)),
                                .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, sb[0..2], .little)) << 16),
                                .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, sb[0..2], .little)))),
                                else => return error.Qwen4ScaleStorage,
                            };
                        }
                        break :sc_blk scalar(try self.tensor(name, "weight_scale"), 0);
                    };
                    if (!is_bf16 and (!std.math.isFinite(scale) or scale <= 0)) return error.Qwen4ScaleStorage;
                    const mem = self.storage.allocator();
                    var buf: [96]u8 = undefined;
                    var shards: [][]const u8 = &.{};
                    var locs_opt: ?[]st.Location = null;
                    if (unmapped) {
                        const locs = try mem.alloc(st.Location, self.c.ngram_parts);
                        for (0..self.c.ngram_parts) |s| {
                            const ploc = try self.locateTail(name, try std.fmt.bufPrint(&buf, "shard_{d}.weight", .{s}));
                            if (ploc.rank != 2 or ploc.shape[0] != first.shape[0] or ploc.shape[1] != out.len) return error.Qwen4MoeTableShardShape;
                            if (is_bf16 and ploc.dtype != .bf16) return error.Qwen4MoeTableShardShape;
                            if (!is_bf16 and ploc.dtype != .f8_e4m3) return error.Qwen4MoeTableShardShape;
                            locs[s] = ploc;
                        }
                        locs_opt = locs;
                    } else {
                        shards = try mem.alloc([]const u8, self.c.ngram_parts);
                        for (0..self.c.ngram_parts) |s| {
                            const part = try self.tensor(name, try std.fmt.bufPrint(&buf, "shard_{d}.weight", .{s}));
                            if (part.rank != 2 or part.shape[0] != first.shape[0] or part.shape[1] != out.len) return error.Qwen4MoeTableShardShape;
                            if (is_bf16 and part.dtype != .bf16) return error.Qwen4MoeTableShardShape;
                            if (!is_bf16 and part.dtype != .f8_e4m3) return error.Qwen4MoeTableShardShape;
                            shards[s] = part.bytes;
                        }
                    }
                    var lut: [256]u16 = @splat(0);
                    if (!is_bf16) for (&lut, 0..) |*dst, code| {
                        dst.* = quant.convert.bf16(@as(f32, @floatCast(quant.fp8.e4m3(@intCast(code)))) * scale);
                    };
                    const entry: CachedPle = .{ .shards = shards, .locs = locs_opt, .rows_per_shard = first.shape[0], .cols = first.shape[1], .is_bf16 = is_bf16, .scale = scale, .fp8_lut = lut };
                    try self.ple_cache.put(mem, try mem.dupe(u8, name), entry);
                    break :blk entry;
                };
                if (cached.cols != out.len) return error.Qwen4MoeTableShardShape;
                const shard_id = id / cached.rows_per_shard;
                const esz: usize = if (cached.is_bf16) 2 else 1;
                const width = try std.math.mul(usize, out.len, esz);
                const start = try std.math.mul(usize, id % cached.rows_per_shard, width);
                if (cached.locs) |locs| {
                    if (shard_id >= locs.len) return error.Qwen4LookupShape;
                    var row_stack: [4096]u8 = undefined;
                    const row_buf = if (width <= row_stack.len) row_stack[0..width] else try self.a.alloc(u8, width);
                    defer if (width > row_stack.len) self.a.free(row_buf);
                    try locs[shard_id].readInto(@intCast(start), row_buf);
                    if (cached.is_bf16) {
                        for (out, 0..) |*v, i| v.* = std.mem.readInt(u16, row_buf[i * 2 ..][0..2], .little);
                        return;
                    }
                    for (out, row_buf) |*v, code| v.* = cached.fp8_lut[code];
                    return;
                }
                if (shard_id >= cached.shards.len) return error.Qwen4LookupShape;
                const bytes = cached.shards[shard_id];
                if (start > bytes.len or width > bytes.len - start) return error.Qwen4MoeTableShardShape;
                const row = bytes[start..][0..width];
                if (cached.is_bf16) {
                    for (out, 0..) |*v, i| v.* = std.mem.readInt(u16, row[i * 2 ..][0..2], .little);
                    return;
                }
                for (out, row) |*v, code| v.* = cached.fp8_lut[code];
                return;
            }
            if (self.embed_cache.get(name)) |cached| {
                if (id >= cached.rows) return error.TokenOutOfRange;
                if (out.len != cached.cols) return error.Qwen4LookupShape;
                if (cached.loc) |loc| {
                    const row_b = cached.cols * 2;
                    try loc.readInto(@intCast(id * row_b), std.mem.sliceAsBytes(out));
                    return;
                }
                for (out, 0..) |*v, i| v.* = std.mem.readInt(u16, cached.bytes[2 * (id * cached.cols + i) ..][0..2], .little);
                return;
            }
            if (self.reader.checkpoint.isUnmapped()) {
                const loc = try self.locateTail(name, "weight");
                if (loc.rank != 2) return error.Qwen4LookupShape;
                if (id >= loc.shape[0]) return error.TokenOutOfRange;
                const recipe = try self.c.quant.of(name, problem);
                if (recipe.format != .bf16 or loc.shape[1] != out.len) return error.Qwen4LookupShape;
                const mem = self.storage.allocator();
                try self.embed_cache.put(mem, try mem.dupe(u8, name), .{ .bytes = &.{}, .loc = loc, .rows = loc.shape[0], .cols = out.len });
                try loc.readInto(@intCast(id * out.len * 2), std.mem.sliceAsBytes(out));
                return;
            }
            const w = try self.tensor(name, "weight");
            if (w.rank != 2) return error.Qwen4LookupShape;
            if (id >= w.shape[0]) return error.TokenOutOfRange;
            const recipe = try self.c.quant.of(name, problem);
            const width = out.len;
            const stored_width = switch (recipe.format) {
                .bf16, .fp8 => w.shape[1],
                .mlx4 => try std.math.mul(usize, w.shape[1], 8),
                .mlx8 => try std.math.mul(usize, w.shape[1], 4),
                .nvfp4 => try std.math.mul(usize, w.shape[1], 2),
            };
            if (width != stored_width) return error.Qwen4LookupShape;
            if (recipe.format == .bf16) {
                if (w.rank != 2 or w.shape[1] != width) return error.Qwen4LookupShape;
                const mem = self.storage.allocator();
                try self.embed_cache.put(mem, try mem.dupe(u8, name), .{ .bytes = w.bytes, .rows = w.shape[0], .cols = width });
                for (out, 0..) |*v, i| v.* = std.mem.readInt(u16, w.bytes[2 * (id * width + i) ..][0..2], .little);
                return;
            }
            const bits: usize = if (recipe.format == .mlx4) 4 else 8;
            const s = if (recipe.format == .mlx4 or recipe.format == .mlx8) try self.tensor(name, "scales") else try self.tensor(name, "weight_scale");
            const b: ?st.Tensor = if (recipe.format == .mlx4 or recipe.format == .mlx8) try self.tensor(name, "biases") else null;
            const global: f32 = if (recipe.format == .fp8 or recipe.format == .nvfp4) blk: {
                const t = try self.tensor(name, if (recipe.format == .fp8) "weight_scale" else "weight_scale_2");
                break :blk @bitCast(std.mem.readInt(u32, t.bytes[0..4], .little));
            } else 1;
            for (out, 0..) |*value, i| {
                const at = id * width + i;
                const decoded: f32 = switch (recipe.format) {
                    .bf16 => unreachable,
                    .mlx4, .mlx8 => blk: {
                        const code = (w.bytes[at * bits / 8] >> @as(u3, @intCast((at * bits) % 8))) & (if (bits == 4) @as(u8, 15) else 255);
                        const g = id * (width / recipe.group) + i / recipe.group;
                        break :blk @mulAdd(f32, @floatFromInt(code), scalar(s, g), scalar(b.?, g));
                    },
                    .fp8 => @as(f32, @floatCast(quant.fp8.e4m3(w.bytes[at]))) * global,
                    .nvfp4 => blk: {
                        const code: u4 = @truncate(w.bytes[at / 2] >> @as(u3, @intCast((at % 2) * 4)));
                        break :blk (@as(f32, @floatCast(quant.nvfp4.e2m1(code))) * @as(f32, @floatCast(quant.fp8.e4m3(s.bytes[id * (width / 16) + i / 16])))) * global;
                    },
                };
                value.* = quant.convert.bf16(decoded);
            }
        }
        /// A failed drain retains every allocation and mapping owner for a retry or explicit engine teardown.
        pub fn close(self: *Self) !void {
            try self.backend.drain();
            self.drop();
        }
        /// Only an owner that has proved completion, or has queued no work, may release the borrowed views.
        pub fn deinitDrained(self: *Self) void {
            self.drop();
        }
        fn drop(self: *Self) void {
            self.input.drop(self.backend);
            for (self.allocations.items) |buffer| self.backend.release(buffer);
            self.allocations.deinit(self.a);
            self.storage.deinit();
            self.* = undefined;
        }
    };
}
fn scalar(t: st.Tensor, at: usize) f32 {
    return switch (t.dtype) {
        .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, t.bytes[2 * at ..][0..2], .little)) << 16),
        .f16 => @as(f16, @bitCast(std.mem.readInt(u16, t.bytes[2 * at ..][0..2], .little))),
        .f32 => @bitCast(std.mem.readInt(u32, t.bytes[4 * at ..][0..4], .little)),
        else => unreachable,
    };
}
