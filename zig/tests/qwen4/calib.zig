//! Native Metal Hessian collector for Qwen4-MoE routed experts (layer H_in and per-expert H_down).
const std = @import("std");
const M = @import("metal");
const F = @import("qwen4").family;
const G = F.metal_gpu.Gpu(M);
const B = G.Storage;
const E = F.engine.Engine(G);

extern "c" fn @"cblas_dsyrk$NEWLAPACK"(
    order: c_int,
    uplo: c_int,
    trans: c_int,
    n: c_int,
    k: c_int,
    alpha: f64,
    a: [*]const f64,
    lda: c_int,
    beta: f64,
    c: [*]f64,
    ldc: c_int,
) void;

extern "c" fn @"cblas_dger$NEWLAPACK"(
    order: c_int,
    m: c_int,
    n: c_int,
    alpha: f64,
    x: [*]const f64,
    incx: c_int,
    y: [*]const f64,
    incy: c_int,
    a: [*]f64,
    lda: c_int,
) void;

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

fn f64FromBf16(w: u16) f64 {
    const f: f32 = @bitCast(@as(u32, w) << 16);
    return @floatCast(f);
}

const LayerCap = struct {
    x_buf: B.Buffer,
    picks_buf: B.Buffer,
    act_buf: B.Buffer,
    rows: usize = 0,
    pairs: usize = 0,
};

const Collector = struct {
    a: std.mem.Allocator,
    layers: usize,
    hidden: usize,
    num_experts: usize,
    top_k: usize,
    moe_inter: usize,
    window: usize,
    caps: []LayerCap,
    h_in: []f64,
    h_down: []f64,
    down_counts: []u64,
    total_tokens: u64 = 0,

    fn init(a: std.mem.Allocator, storage: *B, c: *const F.Config, window: usize) !*Collector {
        const self = try a.create(Collector);
        errdefer a.destroy(self);
        const layers = c.layers;
        const hidden = c.hidden;
        const ne = c.num_experts;
        const top_k = c.num_experts_per_tok;
        const inter = c.moe_intermediate;
        const caps = try a.alloc(LayerCap, layers);
        errdefer a.free(caps);
        var built: usize = 0;
        errdefer for (caps[0..built]) |cap| {
            storage.release(cap.x_buf);
            storage.release(cap.picks_buf);
            storage.release(cap.act_buf);
        };
        for (0..layers) |l| {
            caps[l] = .{
                .x_buf = try storage.allocate(window * hidden * 2),
                .picks_buf = try storage.allocate(window * top_k * 4),
                .act_buf = try storage.allocate(window * top_k * inter * 2),
            };
            built += 1;
        }
        const h_in = try a.alloc(f64, layers * hidden * hidden);
        errdefer a.free(h_in);
        @memset(h_in, 0.0);
        const h_down = try a.alloc(f64, layers * ne * inter * inter);
        errdefer a.free(h_down);
        @memset(h_down, 0.0);
        const down_counts = try a.alloc(u64, layers * ne);
        errdefer a.free(down_counts);
        @memset(down_counts, 0);
        self.* = .{
            .a = a,
            .layers = layers,
            .hidden = hidden,
            .num_experts = ne,
            .top_k = top_k,
            .moe_inter = inter,
            .window = window,
            .caps = caps,
            .h_in = h_in,
            .h_down = h_down,
            .down_counts = down_counts,
        };
        return self;
    }

    fn deinit(self: *Collector, storage: *B) void {
        for (self.caps) |cap| {
            storage.release(cap.x_buf);
            storage.release(cap.picks_buf);
            storage.release(cap.act_buf);
        }
        self.a.free(self.caps);
        self.a.free(self.h_in);
        self.a.free(self.h_down);
        self.a.free(self.down_counts);
        self.a.destroy(self);
    }

    fn record(
        ctx_ptr: *anyopaque,
        backend: *B,
        layer: usize,
        x_buf: M.Buffer,
        x_off: usize,
        picks_buf: M.Buffer,
        picks_off: usize,
        act_buf: M.Buffer,
        act_off: usize,
        rows: usize,
        pairs: usize,
    ) !void {
        const self: *Collector = @ptrCast(@alignCast(ctx_ptr));
        const cap = &self.caps[layer];
        cap.rows = rows;
        cap.pairs = pairs;
        try backend.copy(cap.x_buf, 0, x_buf, x_off, rows * self.hidden * 2);
        try backend.copy(cap.picks_buf, 0, picks_buf, picks_off, pairs * 4);
        try backend.copy(cap.act_buf, 0, act_buf, act_off, pairs * self.moe_inter * 2);
    }

    fn accumulateChunk(self: *Collector, rows: usize) !void {
        self.total_tokens += rows;
        const cpus = std.Thread.getCpuCount() catch 1;
        const nt = @min(@min(cpus, 16), self.layers);
        const Ctx = struct { col: *Collector };
        const worker = struct {
            fn run(c: Ctx, tid: usize, n_t: usize) void {
                const col = c.col;
                const h_dim = col.hidden;
                const inter = col.moe_inter;
                const ne = col.num_experts;
                const max_rows = col.window;
                const max_pairs = col.window * col.top_k;
                const x_f64 = col.a.alloc(f64, max_rows * h_dim) catch return;
                defer col.a.free(x_f64);
                const act_f64 = col.a.alloc(f64, max_pairs * inter) catch return;
                defer col.a.free(act_f64);
                const grp_buf = col.a.alloc(f64, max_pairs * inter) catch return;
                defer col.a.free(grp_buf);
                const counts = col.a.alloc(usize, ne) catch return;
                defer col.a.free(counts);
                const starts = col.a.alloc(usize, ne) catch return;
                defer col.a.free(starts);
                const cursor = col.a.alloc(usize, ne) catch return;
                defer col.a.free(cursor);

                var l: usize = tid;
                while (l < col.layers) : (l += n_t) {
                    const cap = &col.caps[l];
                    const r_cnt = cap.rows;
                    const p_cnt = cap.pairs;
                    if (r_cnt == 0) continue;

                    const x_raw = cap.x_buf.contents()[0 .. r_cnt * h_dim * 2];
                    for (0..r_cnt * h_dim) |i| {
                        x_f64[i] = f64FromBf16(std.mem.readInt(u16, x_raw[2 * i ..][0..2], .little));
                    }
                    const hin_ptr = col.h_in[l * h_dim * h_dim ..].ptr;
                    @"cblas_dsyrk$NEWLAPACK"(101, 121, 112, @intCast(h_dim), @intCast(r_cnt), 1.0, x_f64.ptr, @intCast(h_dim), 1.0, hin_ptr, @intCast(h_dim));

                    const picks_raw = cap.picks_buf.contents()[0 .. p_cnt * 4];
                    const act_raw = cap.act_buf.contents()[0 .. p_cnt * inter * 2];
                    @memset(counts, 0);
                    for (0..p_cnt) |p| {
                        const eid = std.mem.readInt(u32, picks_raw[4 * p ..][0..4], .little);
                        if (eid < ne) counts[eid] += 1;
                    }
                    var off: usize = 0;
                    for (0..ne) |e| {
                        starts[e] = off;
                        cursor[e] = off;
                        off += counts[e];
                    }
                    for (0..p_cnt) |p| {
                        const eid = std.mem.readInt(u32, picks_raw[4 * p ..][0..4], .little);
                        if (eid >= ne) continue;
                        const dst_row = cursor[eid];
                        cursor[eid] = dst_row + 1;
                        const dst = grp_buf[dst_row * inter ..][0..inter];
                        const src_off = p * inter * 2;
                        for (0..inter) |j| {
                            dst[j] = f64FromBf16(std.mem.readInt(u16, act_raw[src_off + 2 * j ..][0..2], .little));
                        }
                    }
                    const l_down_base = l * ne * inter * inter;
                    for (0..ne) |e| {
                        const ec = counts[e];
                        if (ec == 0) continue;
                        col.down_counts[l * ne + e] += ec;
                        const hd_ptr = col.h_down[l_down_base + e * inter * inter ..].ptr;
                        const g_ptr = grp_buf[starts[e] * inter ..].ptr;
                        if (ec == 1) {
                            @"cblas_dger$NEWLAPACK"(101, @intCast(inter), @intCast(inter), 1.0, g_ptr, 1, g_ptr, 1, hd_ptr, @intCast(inter));
                        } else {
                            @"cblas_dsyrk$NEWLAPACK"(101, 121, 112, @intCast(inter), @intCast(ec), 1.0, g_ptr, @intCast(inter), 1.0, hd_ptr, @intCast(inter));
                        }
                    }
                }
            }
        }.run;

        var threads: [16]std.Thread = undefined;
        var spawned: usize = 0;
        for (1..nt) |tid| {
            threads[spawned] = std.Thread.spawn(.{}, worker, .{ Ctx{ .col = self }, tid, nt }) catch {
                for (tid..nt) |rem| worker(Ctx{ .col = self }, rem, nt);
                break;
            };
            spawned += 1;
        }
        worker(Ctx{ .col = self }, 0, nt);
        for (threads[0..spawned]) |t| t.join();
    }

    fn writeAll(self: *Collector, io: std.Io, out_dir: []const u8) !void {
        try std.Io.Dir.cwd().createDirPath(io, out_dir);
        const h_dim = self.hidden;
        const inter = self.moe_inter;
        const ne = self.num_experts;
        const inv_tok = 1.0 / @as(f64, @floatFromInt(@max(self.total_tokens, 1)));
        const mean_down = try self.a.alloc(f64, inter * inter);
        defer self.a.free(mean_down);
        var hdr: [20]u8 = undefined;
        @memcpy(hdr[0..8], "TFEXL3H1");
        std.mem.writeInt(u32, hdr[8..12], @intCast(h_dim), .little);
        std.mem.writeInt(u64, hdr[12..20], self.total_tokens, .little);

        var min_cnt: u64 = std.math.maxInt(u64);
        var max_cnt: u64 = 0;
        var shrunk: usize = 0;

        for (0..self.layers) |l| {
            const hin = self.h_in[l * h_dim * h_dim ..][0 .. h_dim * h_dim];
            for (0..h_dim) |r| {
                hin[r * h_dim + r] *= inv_tok;
                for (r + 1..h_dim) |c| {
                    const v = hin[r * h_dim + c] * inv_tok;
                    hin[r * h_dim + c] = v;
                    hin[c * h_dim + r] = v;
                }
            }
            var pbuf: [512]u8 = undefined;
            const gu_path = try std.fmt.bufPrint(&pbuf, "{s}/layer_{d:0>2}_gate_up.h.bin", .{ out_dir, l });
            {
                const f = try std.Io.Dir.cwd().createFile(io, gu_path, .{});
                defer f.close(io);
                try f.writeStreamingAll(io, &hdr);
                try f.writeStreamingAll(io, std.mem.sliceAsBytes(hin));
            }

            @memset(mean_down, 0.0);
            var sum_cnt: u64 = 0;
            const l_down = self.h_down[l * ne * inter * inter ..][0 .. ne * inter * inter];
            for (0..ne) |e| {
                const ec = self.down_counts[l * ne + e];
                min_cnt = @min(min_cnt, ec);
                max_cnt = @max(max_cnt, ec);
                sum_cnt += ec;
                const hd = l_down[e * inter * inter ..][0 .. inter * inter];
                for (0..inter) |r| {
                    for (r + 1..inter) |c| {
                        // Symmetrize upper -> lower (dger writes full, dsyrk writes upper).
                        hd[c * inter + r] = hd[r * inter + c];
                    }
                }
                for (mean_down, hd) |*m, v| m.* += v;
            }
            const inv_sum = 1.0 / @as(f64, @floatFromInt(@max(sum_cnt, 1)));
            for (mean_down) |*m| m.* *= inv_sum;

            const min_target: f64 = 32.0;
            for (0..ne) |e| {
                const ec = self.down_counts[l * ne + e];
                const hd = l_down[e * inter * inter ..][0 .. inter * inter];
                if (ec >= 32) {
                    const inv_e = 1.0 / @as(f64, @floatFromInt(ec));
                    for (hd) |*v| v.* *= inv_e;
                } else {
                    shrunk += 1;
                    const w_mean = min_target - @as(f64, @floatFromInt(ec));
                    const inv_t = 1.0 / min_target;
                    for (hd, mean_down) |*v, m| v.* = (v.* + w_mean * m) * inv_t;
                }
            }
            const dn_path = try std.fmt.bufPrint(&pbuf, "{s}/layer_{d:0>2}_down.bin", .{ out_dir, l });
            const fd = try std.Io.Dir.cwd().createFile(io, dn_path, .{});
            defer fd.close(io);
            try fd.writeStreamingAll(io, std.mem.sliceAsBytes(l_down));
        }
        std.debug.print("calib: wrote {d} layers to {s} (tokens={d}, down_cnt min={d} max={d}, shrunk={d})\n", .{
            self.layers, out_dir, self.total_tokens, min_cnt, max_cnt, shrunk,
        });
    }
};

fn readSequences(a: std.mem.Allocator, io: std.Io, path: []const u8) ![][]u32 {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(256 << 20));
    defer a.free(raw);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .array => |arr| arr.items,
        .object => |obj| if (obj.get("sequences")) |s| s.array.items else return error.InvalidTokensJson,
        else => return error.InvalidTokensJson,
    };
    if (root.len == 0) return error.EmptyTokens;
    if (root[0] == .integer) {
        const seqs = try a.alloc([]u32, 1);
        seqs[0] = try a.alloc(u32, root.len);
        for (root, 0..) |v, i| seqs[0][i] = @intCast(v.integer);
        return seqs;
    }
    const seqs = try a.alloc([]u32, root.len);
    for (root, 0..) |item, si| {
        const arr = item.array.items;
        seqs[si] = try a.alloc(u32, arr.len);
        for (arr, 0..) |v, i| seqs[si][i] = @intCast(v.integer);
    }
    return seqs;
}

pub fn run(a: std.mem.Allocator, io: std.Io, dir: []const u8, tok_path: []const u8, out_dir: []const u8, streams_req: usize, comptime Session: type) !void {
    const pool = M.objc.Pool.push();
    defer pool.pop();
    const seqs = try readSequences(a, io, tok_path);
    defer {
        for (seqs) |s| a.free(s);
        a.free(seqs);
    }
    var max_seq: usize = 0;
    var total_toks: usize = 0;
    for (seqs) |sq| {
        max_seq = @max(max_seq, sq.len);
        total_toks += sq.len;
    }
    const window: usize = 16;
    const streams: usize = @max(@as(usize, 1), @min(@as(usize, 8), @min(streams_req, seqs.len)));
    const max_rows = window * streams;
    const s = try Session.initStreams(a, io, dir, @max(max_seq + 16, 64), window, streams);
    defer s.deinit(a);
    if (!s.engine.c.is_moe) return error.ExpectedMoeModel;

    const col = try Collector.init(a, &s.storage, &s.engine.c, max_rows);
    defer col.deinit(&s.storage);
    s.engine.gpu.moe_calib = .{ .ctx = col, .record = Collector.record };
    defer s.engine.gpu.moe_calib = null;

    var p: F.Problem = .{};
    const t0 = nowNs();
    var done_toks: usize = 0;
    var si: usize = 0;
    var slots: [8]*E.Slot = undefined;
    var segs: [8]E.Segment = undefined;
    var pos: [8]usize = undefined;
    var step_n: [8]usize = undefined;

    while (si < seqs.len) {
        const batch = @min(streams, seqs.len - si);
        for (0..batch) |bi| {
            slots[bi] = try s.engine.lease();
            pos[bi] = 0;
        }
        defer for (0..batch) |bi| s.engine.release(slots[bi]) catch {};

        while (true) {
            var active: usize = 0;
            var batch_toks: usize = 0;
            for (0..batch) |bi| {
                const seq = seqs[si + bi];
                if (pos[bi] >= seq.len) continue;
                const n = @min(window, seq.len - pos[bi]);
                segs[active] = .{ .state = &slots[bi].state, .tokens = seq[pos[bi] .. pos[bi] + n] };
                step_n[bi] = n;
                batch_toks += n;
                active += 1;
            }
            if (active == 0) break;
            try s.engine.forward(segs[0..active], E.NoDraw{}, &p);
            try s.storage.drain();
            try col.accumulateChunk(batch_toks);
            for (0..batch) |bi| {
                const seq = seqs[si + bi];
                if (pos[bi] >= seq.len) continue;
                try s.engine.keep(slots[bi], step_n[bi]);
                pos[bi] += step_n[bi];
            }
            done_toks += batch_toks;
        }
        si += batch;
        const dt = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;
        std.debug.print("[calib] seq {d}/{d} ({d}/{d} toks, streams={d}) elapsed={d:.1}s ({d:.1} tok/s)\n", .{
            si, seqs.len, done_toks, total_toks, streams, dt, @as(f64, @floatFromInt(done_toks)) / @max(dt, 1e-6),
        });
    }
    try col.writeAll(io, out_dir);
}
