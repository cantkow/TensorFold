//! Metal EXL3 routed experts for Qwen4 MoE (5 fused dispatches/layer, compatible with native MTP drafting).
const std = @import("std");
const cfg = @import("config.zig");
const moe_quant = @import("moe_quant.zig");
const arena = @import("arena.zig");
const st = @import("core").safetensors;
const Reader = @import("reader.zig").Reader;

pub const source: []const u8 = @embedFile("../../../kernels/metal/qwen4/moe_exl3.metal");

const Args = extern struct { rows: u32, hidden: u32, num_experts: u32, top_k: u32, moe_inter: u32, has_shared: u32 };
const ExpertDesc = extern struct {
    trellis: u64,
    su: u64,
    sv: u64,
    bias: u64 = 0,
    tile_k_stride: u64,
    tile_n_stride: u64,
    halves: u32,
    codebook: u32,
    su_signs: u32,
    sv_signs: u32,
    has_bias: u32 = 0,
    reserved: u32 = 0,
};

fn checked(t: anytype, rows: usize, width: usize, kind: arena.Kind) !u32 {
    try moe_quant.shape(t, rows, width, kind);
    return t.allocatedElements(t.buffer.length());
}

fn align16(v: usize) usize {
    return std.mem.alignForward(usize, v, 16);
}

/// True when `dir` is a Qwen4 MoE EXL3 checkpoint (`model_type == "qwen4_moe"` and `quant_method == "exl3"`).
pub fn matches(a: std.mem.Allocator, io: std.Io, dir: []const u8, tag: []const u8) bool {
    if (!std.mem.eql(u8, tag, "qwen4_exp") and !std.mem.eql(u8, tag, "qwen4_moe")) return false;
    const path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return false;
    defer a.free(path);
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20)) catch return false;
    defer a.free(text);
    var p: cfg.Problem = .{};
    var c = cfg.parse(a, text, &p) catch return false;
    defer c.deinit();
    return c.experts > 0 and c.quant.mode == .exl3;
}

/// Scratch bytes needed for EXL3 MoE intermediate rotations and FP32 dot sums at `rows`.
pub fn scratchBytes(c: *const cfg.Config, rows: usize) !usize {
    const pairs = try std.math.mul(usize, rows, c.top_k);
    const gu_rot = try std.math.mul(usize, pairs, c.hidden * 2);
    const gu_sums = try std.math.mul(usize, pairs, c.intermediate * 4);
    const act_rot = try std.math.mul(usize, pairs, c.intermediate * 2);
    const dn_sums = try std.math.mul(usize, pairs, c.hidden * 4);
    const stage1 = align16(gu_rot) * 2 + align16(gu_sums) * 2;
    const stage2 = align16(dn_sums);
    return align16(act_rot) + @max(stage1, stage2) + 256;
}

const ProjInfo = struct {
    trellis: st.Entry,
    su: st.Entry,
    sv: st.Entry,
    su_name: []const u8,
    sv_name: []const u8,
    halves: u32,
    codebook: u32,
    su_signs: u32,
    sv_signs: u32,
    tile_k_stride: u64,
    tile_n_stride: u64,
};

fn inspectProj(header: st.Header, stem: []const u8, k: usize, n: usize, p: *cfg.Problem) !ProjInfo {
    var b: [256]u8 = undefined;
    const t_name = try std.fmt.bufPrint(&b, "{s}.trellis", .{stem});
    const te = header.get(t_name) orelse return p.reject(t_name);
    if (te.dtype != .i16 or te.rank != 3 or te.shape[0] != k / 16 or te.shape[1] != n / 16 or te.shape[2] == 0 or te.shape[2] % 8 != 0)
        return p.reject(t_name);
    const halves: u32 = @intCast(te.shape[2] / 8);
    if (halves < 2 or halves > 16) return p.reject(t_name);
    var sb_u: [256]u8 = undefined;
    const su_h = try std.fmt.bufPrint(&sb_u, "{s}.suh", .{stem});
    const su_s = try std.fmt.bufPrint(&b, "{s}.su", .{stem});
    const su_info = if (header.get(su_h)) |e| .{ e, su_h, false } else if (header.get(su_s)) |e| .{ e, su_s, true } else return p.reject(su_h);
    var sb_v: [256]u8 = undefined;
    const sv_h = try std.fmt.bufPrint(&sb_v, "{s}.svh", .{stem});
    const sv_s = try std.fmt.bufPrint(&b, "{s}.sv", .{stem});
    const sv_info = if (header.get(sv_h)) |e| .{ e, sv_h, false } else if (header.get(sv_s)) |e| .{ e, sv_s, true } else return p.reject(sv_h);
    const su_ok = if (su_info[2]) (su_info[0].rank == 1 and su_info[0].shape[0] == k / 16) else (su_info[0].dtype == .f16 and su_info[0].rank == 1 and su_info[0].shape[0] == k);
    const sv_ok = if (sv_info[2]) (sv_info[0].rank == 1 and sv_info[0].shape[0] == n / 16) else (sv_info[0].dtype == .f16 and sv_info[0].rank == 1 and sv_info[0].shape[0] == n);
    if (!su_ok) return p.reject(su_info[1]);
    if (!sv_ok) return p.reject(sv_info[1]);
    var cb_buf: [256]u8 = undefined;
    const cb: u32 = if (header.contains(try std.fmt.bufPrint(&cb_buf, "{s}.mul1", .{stem})))
        2
    else if (header.contains(try std.fmt.bufPrint(&cb_buf, "{s}.mcg", .{stem})))
        1
    else
        0;
    const tile_n_stride: u64 = @as(u64, te.shape[2]) * 2;
    const tile_k_stride: u64 = @as(u64, te.shape[1]) * tile_n_stride;
    return .{
        .trellis = te,
        .su = su_info[0],
        .sv = sv_info[0],
        .su_name = if (su_info[2]) "su" else "suh",
        .sv_name = if (sv_info[2]) "sv" else "svh",
        .halves = halves,
        .codebook = cb,
        .su_signs = @intFromBool(su_info[2]),
        .sv_signs = @intFromBool(sv_info[2]),
        .tile_k_stride = tile_k_stride,
        .tile_n_stride = tile_n_stride,
    };
}

/// Validates and totals EXL3 expert weight, descriptor, and scratch bytes for admission.
pub fn bytes(reader: *const Reader, c: *const cfg.Config, rows: usize, p: *cfg.Problem) !usize {
    if (c.experts == 0) return 0;
    try moe_quant.geometry(c);
    const pre = reader.namespace.prefix();
    var total: usize = try scratchBytes(c, rows);
    const desc_per_layer = try std.math.mul(usize, c.experts * 3, @sizeOf(ExpertDesc));
    for (0..c.layers) |l| {
        var slab: usize = 0;
        for (0..c.experts) |e| {
            var stem: [200]u8 = undefined;
            for ([_]struct { []const u8, usize, usize }{
                .{ "gate_proj", c.hidden, c.intermediate },
                .{ "up_proj", c.hidden, c.intermediate },
                .{ "down_proj", c.intermediate, c.hidden },
            }) |spec| {
                const s = try std.fmt.bufPrint(&stem, "{s}layers.{d}.mlp.experts.{d}.{s}", .{ pre, l, e, spec[0] });
                const info = try inspectProj(reader.header, s, spec[1], spec[2], p);
                slab += align16(info.trellis.end - info.trellis.begin) + align16(info.su.end - info.su.begin) + align16(info.sv.end - info.sv.begin);
            }
        }
        total = try std.math.add(usize, total, align16(slab) + align16(desc_per_layer));
    }
    return total;
}

pub fn Experts(comptime M: type) type {
    return struct {
        const Self = @This();
        const Layer = struct { slab: M.Buffer, gate: M.Buffer, up: M.Buffer, down: M.Buffer };
        a: std.mem.Allocator,
        route: M.Pipeline,
        rot_gu_in: M.Pipeline,
        gu_matmul: M.Pipeline,
        swiglu_rot_in: M.Pipeline,
        down_matmul: M.Pipeline,
        rot_out_combine: M.Pipeline,
        scratch: M.Buffer,
        max_rows: usize,
        layers: std.ArrayList(Layer) = .empty,

        pub fn load(a: std.mem.Allocator, reader: *Reader, g: anytype, rows: usize, p: *cfg.Problem) !Self {
            try moe_quant.geometry(g.c);
            const device = g.backend.device;
            const pool = M.objc.Pool.push();
            defer pool.pop();
            const elib = try M.Library.fromSource(device, source, M.CompileOptions.mlx());
            defer elib.deinit();
            const route = try M.Pipeline.init(device, elib, "qwen4_moe_exl3_route", false);
            errdefer route.deinit();
            const rot_gu_in = try M.Pipeline.init(device, elib, "qwen4_moe_exl3_rot_gu_in", false);
            errdefer rot_gu_in.deinit();
            const gu_matmul = try M.Pipeline.init(device, elib, "qwen4_moe_exl3_gu_matmul", false);
            errdefer gu_matmul.deinit();
            const swiglu_rot_in = try M.Pipeline.init(device, elib, "qwen4_moe_exl3_swiglu_rot_in", false);
            errdefer swiglu_rot_in.deinit();
            const down_matmul = try M.Pipeline.init(device, elib, "qwen4_moe_exl3_down_matmul", false);
            errdefer down_matmul.deinit();
            const rot_out_combine = try M.Pipeline.init(device, elib, "qwen4_moe_exl3_rot_out_combine", false);
            errdefer rot_out_combine.deinit();
            if (route.maxThreads() < 32 or gu_matmul.simdWidth() != 32 or gu_matmul.maxThreads() < 128) return error.Qwen4RouteThreadLimit;
            const sc_bytes = try scratchBytes(g.c, rows);
            const scratch = try g.backend.allocate(sc_bytes);
            errdefer g.backend.release(scratch);

            var out: Self = .{
                .a = a,
                .route = route,
                .rot_gu_in = rot_gu_in,
                .gu_matmul = gu_matmul,
                .swiglu_rot_in = swiglu_rot_in,
                .down_matmul = down_matmul,
                .rot_out_combine = rot_out_combine,
                .scratch = scratch,
                .max_rows = rows,
            };
            errdefer out.dropLayers(g.backend);
            try out.layers.ensureTotalCapacity(a, g.c.layers);
            const pre = reader.namespace.prefix();
            const dg = try a.alloc(ExpertDesc, g.c.experts);
            defer a.free(dg);
            const du = try a.alloc(ExpertDesc, g.c.experts);
            defer a.free(du);
            const dd = try a.alloc(ExpertDesc, g.c.experts);
            defer a.free(dd);

            for (0..g.c.layers) |l| {
                var slab_bytes: usize = 0;
                for (0..g.c.experts) |e| {
                    var stem: [200]u8 = undefined;
                    for ([_]struct { []const u8, usize, usize }{
                        .{ "gate_proj", g.c.hidden, g.c.intermediate },
                        .{ "up_proj", g.c.hidden, g.c.intermediate },
                        .{ "down_proj", g.c.intermediate, g.c.hidden },
                    }) |spec| {
                        const s = try std.fmt.bufPrint(&stem, "{s}layers.{d}.mlp.experts.{d}.{s}", .{ pre, l, e, spec[0] });
                        const info = try inspectProj(reader.header, s, spec[1], spec[2], p);
                        slab_bytes += align16(info.trellis.end - info.trellis.begin) + align16(info.su.end - info.su.begin) + align16(info.sv.end - info.sv.begin);
                    }
                }
                const host_slab = try a.alloc(u8, align16(slab_bytes));
                defer a.free(host_slab);
                @memset(host_slab, 0);
                var off: usize = 0;
                for (0..g.c.experts) |e| {
                    var stem: [200]u8 = undefined;
                    var tbuf: [256]u8 = undefined;
                    const targets = [_]struct { []const u8, usize, usize, *ExpertDesc }{
                        .{ "gate_proj", g.c.hidden, g.c.intermediate, &dg[e] },
                        .{ "up_proj", g.c.hidden, g.c.intermediate, &du[e] },
                        .{ "down_proj", g.c.intermediate, g.c.hidden, &dd[e] },
                    };
                    for (targets) |spec| {
                        const s = try std.fmt.bufPrint(&stem, "{s}layers.{d}.mlp.experts.{d}.{s}", .{ pre, l, e, spec[0] });
                        const info = try inspectProj(reader.header, s, spec[1], spec[2], p);
                        const tt = try reader.get(try std.fmt.bufPrint(&tbuf, "{s}.trellis", .{s}));
                        const toff = off;
                        const k_tiles: usize = spec[1] / 16;
                        const n_tiles: usize = spec[2] / 16;
                        const tile_b: usize = @intCast(info.tile_n_stride);
                        const pair_repack = (n_tiles & 1) == 0;
                        if (pair_repack) {
                            const pair_b = tile_b * 2;
                            const n_pairs = n_tiles / 2;
                            const src_ks = n_tiles * tile_b;
                            const dst_ns = k_tiles * pair_b;
                            for (0..k_tiles) |kt| {
                                const src_row = kt * src_ks;
                                for (0..n_pairs) |np| {
                                    @memcpy(host_slab[toff + np * dst_ns + kt * pair_b ..][0..pair_b], tt.bytes[src_row + np * pair_b ..][0..pair_b]);
                                }
                            }
                        } else {
                            @memcpy(host_slab[toff..][0..tt.bytes.len], tt.bytes);
                        }
                        off = align16(toff + tt.bytes.len);
                        const tu = try reader.get(try std.fmt.bufPrint(&tbuf, "{s}.{s}", .{ s, info.su_name }));
                        const uoff = off;
                        @memcpy(host_slab[uoff..][0..tu.bytes.len], tu.bytes);
                        off = align16(uoff + tu.bytes.len);
                        const tv = try reader.get(try std.fmt.bufPrint(&tbuf, "{s}.{s}", .{ s, info.sv_name }));
                        const voff = off;
                        @memcpy(host_slab[voff..][0..tv.bytes.len], tv.bytes);
                        off = align16(voff + tv.bytes.len);
                        spec[3].* = .{
                            .trellis = toff,
                            .su = uoff,
                            .sv = voff,
                            .tile_k_stride = if (pair_repack) @as(u64, tile_b * 2) else info.tile_k_stride,
                            .tile_n_stride = if (pair_repack) @as(u64, k_tiles * tile_b * 2) else info.tile_n_stride,
                            .halves = info.halves,
                            .codebook = info.codebook,
                            .su_signs = info.su_signs,
                            .sv_signs = info.sv_signs,
                            .reserved = @intFromBool(pair_repack),
                        };
                    }
                }
                const slab = try g.backend.upload(host_slab);
                errdefer g.backend.release(slab);
                const base = slab.gpuAddress();
                for (0..g.c.experts) |e| {
                    inline for (.{ &dg[e], &du[e], &dd[e] }) |d| {
                        d.trellis += base;
                        d.su += base;
                        d.sv += base;
                    }
                }
                const gb = try g.backend.upload(std.mem.sliceAsBytes(dg));
                errdefer g.backend.release(gb);
                const ub = try g.backend.upload(std.mem.sliceAsBytes(du));
                errdefer g.backend.release(ub);
                const db = try g.backend.upload(std.mem.sliceAsBytes(dd));
                out.layers.appendAssumeCapacity(.{ .slab = slab, .gate = gb, .up = ub, .down = db });
            }
            return out;
        }

        fn dropLayers(s: *Self, b: anytype) void {
            for (s.layers.items) |l| {
                b.release(l.down);
                b.release(l.up);
                b.release(l.gate);
                b.release(l.slab);
            }
            s.layers.deinit(s.a);
        }

        pub fn deinit(s: *Self, b: anytype) void {
            s.dropLayers(b);
            b.release(s.scratch);
            s.rot_out_combine.deinit();
            s.down_matmul.deinit();
            s.swiglu_rot_in.deinit();
            s.gu_matmul.deinit();
            s.rot_gu_in.deinit();
            s.route.deinit();
        }

        pub fn forward(s: *Self, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared: anytype, picks: anytype, weights: anytype, _: anytype, _: anytype, y: anytype) !void {
            const rows = x.rows;
            if (layer >= s.layers.items.len or rows == 0 or rows > s.max_rows) return error.Qwen4RouterShape;
            const hidden = g.c.hidden;
            const inter = g.c.intermediate;
            const top = g.c.top_k;
            const pairs = try std.math.mul(usize, rows, top);
            _ = try checked(x, rows, hidden, .bf16);
            _ = try checked(logits, rows, g.c.experts, .bf16);
            _ = try checked(picks, rows, top, .i32);
            _ = try checked(weights, rows, top, .bf16);
            const args: Args = .{
                .rows = @intCast(rows),
                .hidden = @intCast(hidden),
                .num_experts = @intCast(g.c.experts),
                .top_k = @intCast(top),
                .moe_inter = @intCast(inter),
                .has_shared = 1,
            };
            const act_off: usize = 0;
            const act_bytes = align16(pairs * inter * 2);
            const xrg_off = act_bytes;
            const xru_off = xrg_off + align16(pairs * hidden * 2);
            const sg_off = xru_off + align16(pairs * hidden * 2);
            const su_off = sg_off + align16(pairs * inter * 4);
            const sd_off = act_bytes;
            const l = s.layers.items[layer];

            const enc = try g.backend.commands.?.encoder();
            enc.setPipeline(s.route);
            inline for (.{ logits, picks, weights }, 0..) |t, i| enc.setBuffer(t.buffer, t.offset, i);
            enc.setBytes(std.mem.asBytes(&args), 3);
            enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();

            enc.useResource(l.slab, M.ResourceUsage.read);
            enc.setPipeline(s.rot_gu_in);
            enc.setBuffer(x.buffer, x.offset, 0);
            enc.setBuffer(l.gate, 0, 1);
            enc.setBuffer(l.up, 0, 2);
            enc.setBuffer(picks.buffer, picks.offset, 3);
            enc.setBuffer(s.scratch, xrg_off, 4);
            enc.setBuffer(s.scratch, xru_off, 5);
            enc.setBytes(std.mem.asBytes(&args), 6);
            enc.dispatchGroups(.{ .width = hidden / 128, .height = pairs, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(s.gu_matmul);
            enc.setBuffer(s.scratch, xrg_off, 0);
            enc.setBuffer(s.scratch, xru_off, 1);
            enc.setBuffer(l.gate, 0, 2);
            enc.setBuffer(l.up, 0, 3);
            enc.setBuffer(picks.buffer, picks.offset, 4);
            enc.setBuffer(s.scratch, sg_off, 5);
            enc.setBuffer(s.scratch, su_off, 6);
            enc.setBytes(std.mem.asBytes(&args), 7);
            enc.dispatchGroups(.{ .width = inter / 32, .height = pairs, .depth = 2 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(s.swiglu_rot_in);
            enc.setBuffer(s.scratch, sg_off, 0);
            enc.setBuffer(s.scratch, su_off, 1);
            enc.setBuffer(l.gate, 0, 2);
            enc.setBuffer(l.up, 0, 3);
            enc.setBuffer(l.down, 0, 4);
            enc.setBuffer(picks.buffer, picks.offset, 5);
            enc.setBuffer(s.scratch, act_off, 6);
            enc.setBytes(std.mem.asBytes(&args), 7);
            enc.dispatchGroups(.{ .width = inter / 128, .height = pairs, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(s.down_matmul);
            enc.setBuffer(s.scratch, act_off, 0);
            enc.setBuffer(l.down, 0, 1);
            enc.setBuffer(picks.buffer, picks.offset, 2);
            enc.setBuffer(s.scratch, sd_off, 3);
            enc.setBytes(std.mem.asBytes(&args), 4);
            enc.dispatchGroups(.{ .width = hidden / 32, .height = pairs, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(s.rot_out_combine);
            enc.setBuffer(s.scratch, sd_off, 0);
            enc.setBuffer(l.down, 0, 1);
            enc.setBuffer(picks.buffer, picks.offset, 2);
            enc.setBuffer(weights.buffer, weights.offset, 3);
            enc.setBuffer(shared.buffer, shared.offset, 4);
            enc.setBuffer(shared_gate.buffer, shared_gate.offset, 5);
            enc.setBuffer(y.buffer, y.offset, 6);
            enc.setBytes(std.mem.asBytes(&args), 7);
            enc.dispatchGroups(.{ .width = hidden / 128, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();
        }
    };
}
