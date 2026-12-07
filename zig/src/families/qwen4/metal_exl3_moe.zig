//! Safetensors-backed Qwen4 routed experts for Metal: fused EXL3 slabs and BF16 stacked experts.
const std = @import("std");
const cfg = @import("config.zig");
const arena = @import("arena.zig");
const moe_quant = @import("moe_quant.zig");
const metal_experts = @import("metal_experts.zig");
const reader_mod = @import("reader.zig");
const core = @import("core");
const st = core.safetensors;
const Moe = @import("moe_metal.zig");
const MoeExl3 = @import("moe_exl3_metal.zig");

const has_exl3 = @hasDecl(core, "exl3_projection");
const Exl3 = if (has_exl3) core.exl3_projection else struct {
    pub const ExpertDescriptor = extern struct { pad: [72]u8 };
};

pub const ExpertLayout = enum { stacked_bf16, stacked_bf16_weight, per_expert_exl3, per_expert_bf16 };

pub const Exl3Header = struct {
    halves: u8,
    codebook: u8,
    suh_packed: bool,
    has_bias: bool,
};

const Exl3Meta = struct {
    k: usize,
    n: usize,
    halves: u8,
    codebook: u8,
    suh_packed: bool,
    has_bias: bool,
    trellis_off: usize,
    suh_off: usize,
    svh_off: usize,
    bias_off: usize,
};

fn align16(v: usize) !usize {
    return (try std.math.add(usize, v, 15)) & ~@as(usize, 15);
}

fn same(e: st.Entry, dtype: st.DType, dims: []const usize) bool {
    if (e.dtype != dtype or e.rank != dims.len) return false;
    for (dims, 0..) |d, i| if (e.shape[i] != d) return false;
    var nbytes: usize = dtype.size();
    for (dims) |d| nbytes = std.math.mul(usize, nbytes, d) catch return false;
    return e.end >= e.begin and e.end - e.begin == nbytes;
}

pub fn expertLayout(name: []const u8, map: st.Header) ?ExpertLayout {
    var b: [320]u8 = undefined;
    if (map.contains(std.fmt.bufPrint(&b, "{s}.gate_up_proj", .{name}) catch return null)) return .stacked_bf16;
    if (map.contains(std.fmt.bufPrint(&b, "{s}.gate_up_proj.weight", .{name}) catch return null)) return .stacked_bf16_weight;
    if (map.contains(std.fmt.bufPrint(&b, "{s}.0.gate_proj.trellis", .{name}) catch return null)) return .per_expert_exl3;
    if (map.contains(std.fmt.bufPrint(&b, "{s}.0.gate_proj.weight", .{name}) catch return null)) return .per_expert_bf16;
    return null;
}

pub fn exl3Info(name: []const u8, n: usize, k: usize, map: st.Header, p: *cfg.Problem) !Exl3Header {
    if (k == 0 or n == 0 or k % 128 != 0 or n % 128 != 0) return p.reject(name);
    var b: [320]u8 = undefined;
    const t_name = try std.fmt.bufPrint(&b, "{s}.trellis", .{name});
    const te = map.get(t_name) orelse return p.reject(t_name);
    if (te.dtype != .i16 or te.rank != 3 or te.shape[0] != k / 16 or te.shape[1] != n / 16 or te.shape[2] % 8 != 0)
        return p.reject(t_name);
    const halves_u = te.shape[2] / 8;
    if (halves_u < 2 or halves_u > 16) return p.reject(t_name);
    if (!same(te, .i16, &.{ k / 16, n / 16, te.shape[2] })) return p.reject(t_name);
    const has_mul1 = map.contains(try std.fmt.bufPrint(&b, "{s}.mul1", .{name}));
    const has_mcg = map.contains(try std.fmt.bufPrint(&b, "{s}.mcg", .{name}));
    if (has_mul1 and has_mcg) return p.reject(name);
    const cb: u8 = if (has_mul1) 2 else if (has_mcg) 1 else 0;
    if ((halves_u & 1) == 1 and (cb != 2 or halves_u > 7)) return p.reject(t_name);
    if (has_mul1) {
        const me = map.get(try std.fmt.bufPrint(&b, "{s}.mul1", .{name})).?;
        if (me.dtype != .i32 or me.end - me.begin != 4) return p.reject(name);
    } else if (has_mcg) {
        const me = map.get(try std.fmt.bufPrint(&b, "{s}.mcg", .{name})).?;
        if (me.dtype != .i32 or me.end - me.begin != 4) return p.reject(name);
    }
    const suh_packed = blk: {
        if (map.get(try std.fmt.bufPrint(&b, "{s}.suh", .{name}))) |suh| {
            const svh = map.get(try std.fmt.bufPrint(&b, "{s}.svh", .{name})) orelse return p.reject(name);
            if (!same(suh, .f16, &.{k}) or !same(svh, .f16, &.{n})) return p.reject(name);
            break :blk false;
        }
        const su = map.get(try std.fmt.bufPrint(&b, "{s}.su", .{name})) orelse return p.reject(name);
        const sv = map.get(try std.fmt.bufPrint(&b, "{s}.sv", .{name})) orelse return p.reject(name);
        if (!same(su, .i16, &.{k / 16}) or !same(sv, .i16, &.{n / 16})) return p.reject(name);
        break :blk true;
    };
    const has_bias = if (map.get(try std.fmt.bufPrint(&b, "{s}.bias", .{name}))) |be| blk: {
        if (!same(be, .f16, &.{n})) return p.reject(name);
        break :blk true;
    } else false;
    return .{ .halves = @intCast(halves_u), .codebook = cb, .suh_packed = suh_packed, .has_bias = has_bias };
}

fn layerPrefix(buf: *[320]u8, r: *const reader_mod.Reader, layer: usize) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}layers.{d}.mlp.experts", .{ r.namespace.prefix(), layer });
}

pub fn matches(r: *const reader_mod.Reader, c: *const cfg.Config) bool {
    if (c.experts == 0 or c.layers == 0) return false;
    var b: [320]u8 = undefined;
    const pre = layerPrefix(&b, r, 0) catch return false;
    return expertLayout(pre, r.header) != null;
}

fn exl3ScratchSizes(c: *const cfg.Config, rows: usize) !struct { rot_each: usize, sums_each: usize, sums_base: usize, total: usize } {
    const pairs = try std.math.mul(usize, rows, c.top_k);
    const rot_each = try align16(try std.math.mul(usize, try std.math.mul(usize, pairs, c.hidden), 2));
    const sums_d_bytes = try align16(try std.math.mul(usize, try std.math.mul(usize, pairs, c.hidden), 4));
    const sums_base = @max(try std.math.mul(usize, rot_each, 2), sums_d_bytes);
    const sums_each = try align16(try std.math.mul(usize, try std.math.mul(usize, pairs, c.intermediate), 4));
    const total = try std.math.add(usize, sums_base, try std.math.mul(usize, sums_each, 2));
    return .{ .rot_each = rot_each, .sums_each = sums_each, .sums_base = sums_base, .total = total };
}

fn packSlice(r: *reader_mod.Reader, dst: ?[]u8, off: *usize, name: []const u8, tail: []const u8) !usize {
    var b: [320]u8 = undefined;
    const full = try std.fmt.bufPrint(&b, "{s}.{s}", .{ name, tail });
    const t = try r.get(full);
    const at = try align16(off.*);
    const end = try std.math.add(usize, at, t.bytes.len);
    if (dst) |buf| @memcpy(buf[at..end], t.bytes);
    off.* = end;
    return at;
}

fn packEntry(r: *reader_mod.Reader, dst: ?[]u8, off: *usize, prefix: []const u8, n: usize, k: usize, p: *cfg.Problem) !Exl3Meta {
    const info = try exl3Info(prefix, n, k, r.header, p);
    const t_off = try packSlice(r, dst, off, prefix, "trellis");
    const su_off = try packSlice(r, dst, off, prefix, if (info.suh_packed) "su" else "suh");
    const sv_off = try packSlice(r, dst, off, prefix, if (info.suh_packed) "sv" else "svh");
    const b_off = if (info.has_bias) try packSlice(r, dst, off, prefix, "bias") else 0;
    return .{
        .k = k,
        .n = n,
        .halves = info.halves,
        .codebook = info.codebook,
        .suh_packed = info.suh_packed,
        .has_bias = info.has_bias,
        .trellis_off = t_off,
        .suh_off = su_off,
        .svh_off = sv_off,
        .bias_off = b_off,
    };
}

pub fn bytes(r: *reader_mod.Reader, c: *const cfg.Config, rows: usize, p: *cfg.Problem) !usize {
    try moe_quant.geometry(c);
    var total: usize = 0;
    var has_any_exl3 = false;
    var lb: [320]u8 = undefined;
    var eb: [320]u8 = undefined;
    for (0..c.layers) |layer| {
        const pre = try layerPrefix(&lb, r, layer);
        const layout = expertLayout(pre, r.header) orelse return p.reject(pre);
        switch (layout) {
            .stacked_bf16, .stacked_bf16_weight => {
                const sfx: []const u8 = if (layout == .stacked_bf16) "" else ".weight";
                const gu_name = try std.fmt.bufPrint(&eb, "{s}.gate_up_proj{s}", .{ pre, sfx });
                const gu = r.header.get(gu_name) orelse return p.reject(gu_name);
                if (!same(gu, .bf16, &.{ c.experts, 2 * c.intermediate, c.hidden })) return p.reject(gu_name);
                const dn_name = try std.fmt.bufPrint(&eb, "{s}.down_proj{s}", .{ pre, sfx });
                const dn = r.header.get(dn_name) orelse return p.reject(dn_name);
                if (!same(dn, .bf16, &.{ c.experts, c.hidden, c.intermediate })) return p.reject(dn_name);
                total = try std.math.add(usize, total, (gu.end - gu.begin) + (dn.end - dn.begin));
            },
            .per_expert_bf16 => {
                const gu_row = try std.math.mul(usize, try std.math.mul(usize, c.intermediate, c.hidden), 2);
                const gu_bytes = try std.math.mul(usize, c.experts, try std.math.mul(usize, 2, gu_row));
                const dn_bytes = try std.math.mul(usize, c.experts, try std.math.mul(usize, try std.math.mul(usize, c.hidden, c.intermediate), 2));
                total = try std.math.add(usize, total, try std.math.add(usize, gu_bytes, dn_bytes));
            },
            .per_expert_exl3 => {
                has_any_exl3 = true;
                var slab: usize = 0;
                for (0..c.experts) |ei| {
                    _ = try packEntry(r, null, &slab, try std.fmt.bufPrint(&eb, "{s}.{d}.gate_proj", .{ pre, ei }), c.intermediate, c.hidden, p);
                    _ = try packEntry(r, null, &slab, try std.fmt.bufPrint(&eb, "{s}.{d}.up_proj", .{ pre, ei }), c.intermediate, c.hidden, p);
                    _ = try packEntry(r, null, &slab, try std.fmt.bufPrint(&eb, "{s}.{d}.down_proj", .{ pre, ei }), c.hidden, c.intermediate, p);
                }
                const desc_bytes = try std.math.mul(usize, try std.math.mul(usize, 3, c.experts), @sizeOf(Exl3.ExpertDescriptor));
                total = try std.math.add(usize, total, try std.math.add(usize, slab, desc_bytes));
            },
        }
    }
    if (has_any_exl3) {
        const sc = try exl3ScratchSizes(c, rows);
        total = try std.math.add(usize, total, sc.total);
    }
    return total;
}

fn checked(t: anytype, rows: usize, width: usize, kind: arena.Kind) !u32 {
    try moe_quant.shape(t, rows, width, kind);
    return t.allocatedElements(t.buffer.length());
}

pub fn Experts(comptime M: type) type {
    const MoeK = Moe.Kernels(M);
    const Exl3K = MoeExl3.Kernels(M);
    return struct {
        const Self = @This();
        const Layer = union(enum) {
            bf16_stacked: struct { gate_up: M.Buffer, down: M.Buffer },
            exl3_slab: struct { slab: M.Buffer, gate: M.Buffer, up: M.Buffer, down: M.Buffer },
        };
        a: std.mem.Allocator,
        route: M.Pipeline,
        mix: M.Pipeline,
        moe_bf16: ?MoeK = null,
        moe_exl3: ?Exl3K = null,
        scratch: ?M.Buffer = null,
        max_rows: usize,
        layers: std.ArrayList(Layer) = .empty,

        fn buildDescriptors(a: std.mem.Allocator, b: anytype, slab: M.Buffer, metas: []const Exl3Meta) !M.Buffer {
            if (comptime !has_exl3) return error.Qwen4Exl3Unavailable;
            const descs = try a.alloc(Exl3.ExpertDescriptor, metas.len);
            defer a.free(descs);
            for (metas, 0..) |m, i| {
                descs[i] = try Exl3.descriptor(.{
                    .trellis = .{ .buffer = slab, .offset = m.trellis_off },
                    .suh = .{ .buffer = slab, .offset = m.suh_off },
                    .svh = .{ .buffer = slab, .offset = m.svh_off },
                    .bias = if (m.has_bias) .{ .buffer = slab, .offset = m.bias_off } else null,
                    .k = m.k,
                    .n = m.n,
                    .width = .{ .halves = m.halves },
                    .codebook = switch (m.codebook) {
                        0 => .inst3,
                        1 => .mcg,
                        2 => .mul1,
                        else => return error.Qwen4Exl3Codebook,
                    },
                    .suh_format = if (m.suh_packed) .packed_signs else .f16,
                    .svh_format = if (m.suh_packed) .packed_signs else .f16,
                });
            }
            return b.upload(std.mem.sliceAsBytes(descs));
        }

        pub fn load(a: std.mem.Allocator, r: *reader_mod.Reader, g: anytype, rows: usize, p: *cfg.Problem) !Self {
            const c = g.c;
            try moe_quant.geometry(c);
            const device = g.backend.device;
            const lib = try M.Library.fromSource(device, @import("limits_sources.zig").moe_source, M.CompileOptions.mlx());
            defer lib.deinit();
            const route = try M.Pipeline.init(device, lib, "q4_route", false);
            errdefer route.deinit();
            const mix = try M.Pipeline.init(device, lib, "q4_mix", false);
            errdefer mix.deinit();
            if (route.maxThreads() < 1 or mix.maxThreads() < 128) return error.Qwen4RouteThreadLimit;
            var out: Self = .{ .a = a, .route = route, .mix = mix, .max_rows = rows };
            errdefer out.deinit(g.backend);
            try out.layers.ensureTotalCapacity(a, c.layers);
            var lb: [320]u8 = undefined;
            var eb: [320]u8 = undefined;
            for (0..c.layers) |layer| {
                const pre = try layerPrefix(&lb, r, layer);
                const layout = expertLayout(pre, r.header) orelse return p.reject(pre);
                switch (layout) {
                    .stacked_bf16, .stacked_bf16_weight => {
                        if (out.moe_bf16 == null) out.moe_bf16 = try MoeK.load(device);
                        const sfx: []const u8 = if (layout == .stacked_bf16) "" else ".weight";
                        const gu_t = try r.get(try std.fmt.bufPrint(&eb, "{s}.gate_up_proj{s}", .{ pre, sfx }));
                        const dn_t = try r.get(try std.fmt.bufPrint(&eb, "{s}.down_proj{s}", .{ pre, sfx }));
                        const gu = try g.backend.upload(gu_t.bytes);
                        errdefer g.backend.release(gu);
                        const dn = try g.backend.upload(dn_t.bytes);
                        out.layers.appendAssumeCapacity(.{ .bf16_stacked = .{ .gate_up = gu, .down = dn } });
                    },
                    .per_expert_bf16 => {
                        if (out.moe_bf16 == null) out.moe_bf16 = try MoeK.load(device);
                        const gu_row = try std.math.mul(usize, try std.math.mul(usize, c.intermediate, c.hidden), 2);
                        const gu_bytes = try std.math.mul(usize, c.experts, try std.math.mul(usize, 2, gu_row));
                        const dn_row = try std.math.mul(usize, try std.math.mul(usize, c.hidden, c.intermediate), 2);
                        const dn_bytes = try std.math.mul(usize, c.experts, dn_row);
                        const gu_host = try a.alloc(u8, gu_bytes);
                        defer a.free(gu_host);
                        const dn_host = try a.alloc(u8, dn_bytes);
                        defer a.free(dn_host);
                        for (0..c.experts) |ei| {
                            const gt = try r.get(try std.fmt.bufPrint(&eb, "{s}.{d}.gate_proj.weight", .{ pre, ei }));
                            const ut = try r.get(try std.fmt.bufPrint(&eb, "{s}.{d}.up_proj.weight", .{ pre, ei }));
                            const dt = try r.get(try std.fmt.bufPrint(&eb, "{s}.{d}.down_proj.weight", .{ pre, ei }));
                            @memcpy(gu_host[ei * 2 * gu_row ..][0..gu_row], gt.bytes);
                            @memcpy(gu_host[ei * 2 * gu_row + gu_row ..][0..gu_row], ut.bytes);
                            @memcpy(dn_host[ei * dn_row ..][0..dn_row], dt.bytes);
                        }
                        const gu = try g.backend.upload(gu_host);
                        errdefer g.backend.release(gu);
                        const dn = try g.backend.upload(dn_host);
                        out.layers.appendAssumeCapacity(.{ .bf16_stacked = .{ .gate_up = gu, .down = dn } });
                    },
                    .per_expert_exl3 => {
                        if (comptime !has_exl3) return error.Qwen4Exl3Unavailable;
                        if (out.moe_exl3 == null) out.moe_exl3 = try Exl3K.load(device);
                        if (out.scratch == null) {
                            const sc = try exl3ScratchSizes(c, rows);
                            out.scratch = try g.backend.allocate(sc.total);
                        }
                        var total: usize = 0;
                        for (0..c.experts) |ei| {
                            _ = try packEntry(r, null, &total, try std.fmt.bufPrint(&eb, "{s}.{d}.gate_proj", .{ pre, ei }), c.intermediate, c.hidden, p);
                            _ = try packEntry(r, null, &total, try std.fmt.bufPrint(&eb, "{s}.{d}.up_proj", .{ pre, ei }), c.intermediate, c.hidden, p);
                            _ = try packEntry(r, null, &total, try std.fmt.bufPrint(&eb, "{s}.{d}.down_proj", .{ pre, ei }), c.hidden, c.intermediate, p);
                        }
                        const host_slab = try a.alloc(u8, total);
                        defer a.free(host_slab);
                        @memset(host_slab, 0);
                        const gate_m = try a.alloc(Exl3Meta, c.experts);
                        defer a.free(gate_m);
                        const up_m = try a.alloc(Exl3Meta, c.experts);
                        defer a.free(up_m);
                        const down_m = try a.alloc(Exl3Meta, c.experts);
                        defer a.free(down_m);
                        var off: usize = 0;
                        for (0..c.experts) |ei| {
                            gate_m[ei] = try packEntry(r, host_slab, &off, try std.fmt.bufPrint(&eb, "{s}.{d}.gate_proj", .{ pre, ei }), c.intermediate, c.hidden, p);
                            up_m[ei] = try packEntry(r, host_slab, &off, try std.fmt.bufPrint(&eb, "{s}.{d}.up_proj", .{ pre, ei }), c.intermediate, c.hidden, p);
                            down_m[ei] = try packEntry(r, host_slab, &off, try std.fmt.bufPrint(&eb, "{s}.{d}.down_proj", .{ pre, ei }), c.hidden, c.intermediate, p);
                        }
                        const slab = try g.backend.upload(host_slab);
                        errdefer g.backend.release(slab);
                        const gate = try buildDescriptors(a, g.backend, slab, gate_m);
                        errdefer g.backend.release(gate);
                        const up = try buildDescriptors(a, g.backend, slab, up_m);
                        errdefer g.backend.release(up);
                        const down = try buildDescriptors(a, g.backend, slab, down_m);
                        out.layers.appendAssumeCapacity(.{ .exl3_slab = .{ .slab = slab, .gate = gate, .up = up, .down = down } });
                    },
                }
            }
            return out;
        }

        pub fn deinit(s: *Self, b: anytype) void {
            for (s.layers.items) |l| switch (l) {
                .bf16_stacked => |st_exp| {
                    b.release(st_exp.down);
                    b.release(st_exp.gate_up);
                },
                .exl3_slab => |sl| {
                    b.release(sl.down);
                    b.release(sl.up);
                    b.release(sl.gate);
                    b.release(sl.slab);
                },
            };
            s.layers.deinit(s.a);
            if (s.scratch) |buf| b.release(buf);
            if (s.moe_exl3) |*k| k.deinit();
            if (s.moe_bf16) |*k| k.deinit();
            s.mix.deinit();
            s.route.deinit();
        }

        pub fn forward(s: *Self, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
            const c = g.c;
            const rows = x.rows;
            const hidden = c.hidden;
            const top = c.top_k;
            if (layer >= s.layers.items.len) return error.Qwen4RouterShape;
            _ = try checked(x, rows, hidden, .bf16);
            _ = try checked(acts, rows, try std.math.mul(usize, top, c.intermediate), .bf16);
            const route: metal_experts.Route = .{
                .width = @intCast(c.experts),
                .top = @intCast(top),
                .rows = @intCast(rows),
                .logits = try checked(logits, rows, c.experts, .bf16),
                .picks = try checked(picks, rows, top, .i32),
                .weights = try checked(weights, rows, top, .bf16),
            };
            const mix: metal_experts.Mix = .{
                .width = @intCast(hidden),
                .rows = route.rows,
                .experts = try checked(expert_out, rows, try std.math.mul(usize, top, hidden), .bf16),
                .weights = route.weights,
                .shared = try checked(shared, rows, hidden, .bf16),
                .gate = try checked(shared_gate, rows, 1, .bf16),
                .out = try checked(y, rows, hidden, .bf16),
            };
            const args: Moe.Args = .{
                .rows = @intCast(rows),
                .hidden = @intCast(hidden),
                .num_experts = @intCast(c.experts),
                .top_k = @intCast(top),
                .moe_inter = @intCast(c.intermediate),
                .has_shared = 1,
            };
            const enc = try g.backend.commands.?.encoder();
            switch (s.layers.items[layer]) {
                .exl3_slab => |sl| {
                    if (rows > s.max_rows) return error.Qwen4BatchRows;
                    const me = &(s.moe_exl3 orelse return error.Qwen4Exl3Unavailable);
                    const sc_buf = s.scratch orelse return error.Qwen4Exl3Unavailable;
                    const sc = try exl3ScratchSizes(c, rows);
                    const V = Exl3K.View;
                    const x_rot_g: V = .{ .buffer = sc_buf, .offset = 0, .len = sc.rot_each };
                    const x_rot_u: V = .{ .buffer = sc_buf, .offset = sc.rot_each, .len = sc.rot_each };
                    const sums_d: V = .{ .buffer = sc_buf, .offset = 0, .len = sc.sums_base };
                    const sums_g: V = .{ .buffer = sc_buf, .offset = sc.sums_base, .len = sc.sums_each };
                    const sums_u: V = .{ .buffer = sc_buf, .offset = sc.sums_base + sc.sums_each, .len = sc.sums_each };
                    me.encodeRoute(enc, args, .{ .buffer = logits.buffer, .offset = logits.offset }, .{ .buffer = picks.buffer, .offset = picks.offset }, .{ .buffer = weights.buffer, .offset = weights.offset });
                    enc.useResource(sl.slab, M.ResourceUsage.read);
                    me.encodeRotGuIn(enc, args, .{ .buffer = x.buffer, .offset = x.offset }, .{ .buffer = sl.gate }, .{ .buffer = sl.up }, .{ .buffer = picks.buffer, .offset = picks.offset }, x_rot_g, x_rot_u);
                    me.encodeGuMatmul(enc, args, x_rot_g, x_rot_u, .{ .buffer = sl.gate }, .{ .buffer = sl.up }, .{ .buffer = picks.buffer, .offset = picks.offset }, sums_g, sums_u);
                    me.encodeSwigluRotIn(enc, args, sums_g, sums_u, .{ .buffer = sl.gate }, .{ .buffer = sl.up }, .{ .buffer = sl.down }, .{ .buffer = picks.buffer, .offset = picks.offset }, .{ .buffer = acts.buffer, .offset = acts.offset });
                    me.encodeDownMatmul(enc, args, .{ .buffer = acts.buffer, .offset = acts.offset }, .{ .buffer = sl.down }, .{ .buffer = picks.buffer, .offset = picks.offset }, sums_d);
                    me.encodeRotOutCombine(enc, args, sums_d, .{ .buffer = sl.down }, .{ .buffer = picks.buffer, .offset = picks.offset }, .{ .buffer = weights.buffer, .offset = weights.offset }, .{ .buffer = shared.buffer, .offset = shared.offset }, .{ .buffer = shared_gate.buffer, .offset = shared_gate.offset }, .{ .buffer = y.buffer, .offset = y.offset });
                },
                .bf16_stacked => |st_exp| {
                    enc.setPipeline(s.route);
                    inline for (.{ logits, picks, weights }, 0..) |t, i| enc.setBuffer(t.buffer, t.offset, i);
                    enc.setBytes(std.mem.asBytes(&route), 3);
                    enc.dispatchThreads(.{ .width = rows }, .{ .width = 1 });
                    enc.barrier();
                    const mk = &(s.moe_bf16 orelse return error.Qwen4RoutedLayer);
                    mk.encodeBf16GateUpSwiglu(enc, args, .{ .buffer = x.buffer, .offset = x.offset, .len = try x.bytes() }, .{ .buffer = st_exp.gate_up, .len = st_exp.gate_up.length() }, .{ .buffer = picks.buffer, .offset = picks.offset, .len = try picks.bytes() }, .{ .buffer = acts.buffer, .offset = acts.offset, .len = try acts.bytes() });
                    mk.encodeBf16Down(enc, args, .{ .buffer = acts.buffer, .offset = acts.offset, .len = try acts.bytes() }, .{ .buffer = st_exp.down, .len = st_exp.down.length() }, .{ .buffer = picks.buffer, .offset = picks.offset, .len = try picks.bytes() }, .{ .buffer = expert_out.buffer, .offset = expert_out.offset, .len = try expert_out.bytes() });
                    if (g.moe_calib) |cb| {
                        try cb.record(cb.ctx, g.backend, layer, x.buffer, x.offset, picks.buffer, picks.offset, acts.buffer, acts.offset, rows, rows * top);
                    }
                    const enc2 = try g.backend.commands.?.encoder();
                    enc2.setPipeline(s.mix);
                    inline for (.{ expert_out, weights, shared, shared_gate, y }, 0..) |t, i| enc2.setBuffer(t.buffer, t.offset, i);
                    enc2.setBytes(std.mem.asBytes(&mix), 5);
                    enc2.dispatchThreads(.{ .width = x.width, .height = rows }, .{ .width = 128 });
                    enc2.barrier();
                },
            }
        }
    };
}
