//! EXL3 zero-copy mmap binding, Metal pipelines, and fast decode/NAX prefill dispatch for GLM-5.4.
const std = @import("std");
const mtl = @import("metal");
const cb = @import("core_bridge");
const cfg = @import("config.zig");
const sh = @import("shards.zig");

pub const x3 = cb.exl3_projection;
pub const x3_fmt = cb.exl3_format;
pub const x3_fast = cb.exl3_fast;
pub const x3_fd = cb.exl3_fast_decode;
pub const x3_nax = cb.exl3_nax;
pub const x3_to = cb.exl3_tensorops;
pub const x3_to_moe = cb.exl3_tensorops_moe;

pub const Matrix = x3.Matrix;
pub const View = x3.View;
pub const Descriptor = x3.ExpertDescriptor;

/// K-contiguous Metal 4 NAX repacked weight view for a dense/shared/lm_head EXL3 matrix.
/// Provides 0-ULP row-invariant m8..m64 dispatch across rows=1..64 at 1.3-2.36x higher speed on M5 Ultra.
pub const NaxRepack = struct {
    buf: mtl.Buffer,
    off: usize = 0,
    kind: x3_nax.FastKind,
};

fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

pub const MoeLayer = struct {
    table: ?mtl.Buffer = null, // [3 * experts] ExpertDescriptor: gate, up, down contiguous
    count: u32 = 0,
    no_mul1: bool = false,
    all_h5_mcg: bool = false,

    pub fn gateView(self: MoeLayer) View {
        return .{ .buffer = self.table.?, .offset = 0 };
    }
    pub fn upView(self: MoeLayer) View {
        return .{ .buffer = self.table.?, .offset = @as(usize, self.count) * @sizeOf(Descriptor) };
    }
    pub fn downView(self: MoeLayer) View {
        return .{ .buffer = self.table.?, .offset = 2 * @as(usize, self.count) * @sizeOf(Descriptor) };
    }
};

pub const Experts = struct {
    gpa: std.mem.Allocator,
    layers: []MoeLayer,
    total_table_bytes: u64 = 0,
    mapped_shards_bytes: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, device: mtl.Device, shards: *sh.Shards, c: cfg.Config) !Experts {
        const root_pfx = if (c.multimodal) "model.language_model" else "model";
        const total_layers: usize = c.layers + c.mtp;
        const layers = try gpa.alloc(MoeLayer, total_layers);
        @memset(layers, .{});
        var e: Experts = .{ .gpa = gpa, .layers = layers };
        errdefer e.deinit();

        const seen_shards = try gpa.alloc(bool, shards.files.items.len);
        defer gpa.free(seen_shards);
        @memset(seen_shards, false);

        var pb: [256]u8 = undefined;
        for (c.dense_layers..total_layers) |l_us| {
            const l: u32 = @intCast(l_us);
            const probe = try std.fmt.bufPrint(&pb, "{s}.layers.{d}.mlp.experts.0.gate_proj.trellis", .{ root_pfx, l });
            if (shards.lookup(probe) == null) {
                if (l >= c.layers) continue;
                return error.MissingTensor;
            }
            const tbytes = 3 * @as(usize, c.experts) * @sizeOf(Descriptor);
            const table = try device.buffer(@max(tbytes, 256), mtl.ResourceOptions.shared_untracked);
            errdefer table.deinit();
            const descs = table.slice(Descriptor, 3 * @as(usize, c.experts));
            var no_mul1 = true;
            var all_h5_mcg = true;

            for (0..c.experts) |ex_us| {
                const ex: u32 = @intCast(ex_us);
                const gp = try std.fmt.bufPrint(&pb, "{s}.layers.{d}.mlp.experts.{d}.gate_proj", .{ root_pfx, l, ex });
                const gm = (try bindLinearTracked(device, shards, gp, c.moe_inter, c.hidden, seen_shards)) orelse return error.MissingTensor;
                const up = try std.fmt.bufPrint(&pb, "{s}.layers.{d}.mlp.experts.{d}.up_proj", .{ root_pfx, l, ex });
                const um = (try bindLinearTracked(device, shards, up, c.moe_inter, c.hidden, seen_shards)) orelse return error.MissingTensor;
                const dp = try std.fmt.bufPrint(&pb, "{s}.layers.{d}.mlp.experts.{d}.down_proj", .{ root_pfx, l, ex });
                const dm = (try bindLinearTracked(device, shards, dp, c.hidden, c.moe_inter, seen_shards)) orelse return error.MissingTensor;

                if (gm.codebook == .mul1 or um.codebook == .mul1 or dm.codebook == .mul1) no_mul1 = false;
                if (gm.codebook != .mcg or gm.width.halves != 5 or
                    um.codebook != .mcg or um.width.halves != 5 or
                    dm.codebook != .mcg or dm.width.halves != 5)
                {
                    all_h5_mcg = false;
                }
                descs[ex_us] = try x3.descriptor(gm);
                descs[@as(usize, c.experts) + ex_us] = try x3.descriptor(um);
                descs[2 * @as(usize, c.experts) + ex_us] = try x3.descriptor(dm);
            }
            layers[l] = .{
                .table = table,
                .count = c.experts,
                .no_mul1 = no_mul1,
                .all_h5_mcg = all_h5_mcg,
            };
            e.total_table_bytes += table.length();
        }
        for (seen_shards, 0..) |used, i| {
            if (used) e.mapped_shards_bytes += shards.files.items[i].size;
        }
        return e;
    }

    pub fn deinit(self: *Experts) void {
        for (self.layers) |*ml| {
            if (ml.table) |b| b.deinit();
            ml.table = null;
        }
        self.gpa.free(self.layers);
    }
};

fn readMarkerCodebook(shards: *const sh.Shards, prefix: []const u8) !x3_fmt.Codebook {
    var mb: [256]u8 = undefined;
    if (shards.lookup(try std.fmt.bufPrint(&mb, "{s}.mul1", .{prefix}))) |loc| {
        if (loc.dtype != .i32 or loc.byte_len != 4) return error.BadExl3Marker;
        var raw: [4]u8 = undefined;
        try shards.readExact(loc, &raw);
        if (std.mem.readInt(u32, &raw, .little) != x3_fmt.Mul1Mul) return error.BadExl3Marker;
        return .mul1;
    }
    if (shards.lookup(try std.fmt.bufPrint(&mb, "{s}.mcg", .{prefix}))) |loc| {
        if (loc.dtype != .i32 or loc.byte_len != 4) return error.BadExl3Marker;
        var raw: [4]u8 = undefined;
        try shards.readExact(loc, &raw);
        if (std.mem.readInt(u32, &raw, .little) != x3_fmt.McgMul) return error.BadExl3Marker;
        return .mcg;
    }
    return .inst3;
}

fn mapLoc(device: mtl.Device, shards: *sh.Shards, loc: sh.TensorLoc, seen: ?[]bool) !View {
    const buf = try shards.ensureMapped(device, loc.file_idx);
    if (seen) |s| if (loc.file_idx < s.len) {
        s[loc.file_idx] = true;
    };
    return .{ .buffer = buf, .offset = @intCast(loc.file_offset) };
}

fn bindLinearTracked(
    device: mtl.Device,
    shards: *sh.Shards,
    prefix: []const u8,
    out_dim: u32,
    in_dim: u32,
    seen: ?[]bool,
) !?Matrix {
    var nb: [256]u8 = undefined;
    const tloc = shards.lookup(try std.fmt.bufPrint(&nb, "{s}.trellis", .{prefix})) orelse return null;
    if (tloc.dtype != .i16 or tloc.rank != 3) return error.BadExl3Trellis;
    if (in_dim % 128 != 0 or out_dim % 128 != 0) return error.UnsupportedGlmLoopShape;
    if (tloc.shape[0] != in_dim / 16 or tloc.shape[1] != out_dim / 16) return error.TensorShape;
    const tile_words = tloc.shape[2];
    if (tile_words == 0 or (tile_words % 8) != 0) return error.BadExl3Trellis;
    const halves: u16 = std.math.cast(u16, tile_words / 8) orelse return error.BadExl3Trellis;

    const book = try readMarkerCodebook(shards, prefix);
    if ((halves % 2 != 0) and book != .mul1 and book != .mcg) return error.BadExl3Marker;

    var sf: x3.ScaleFormat = .f16;
    const su_loc: sh.TensorLoc = if (shards.lookup(try std.fmt.bufPrint(&nb, "{s}.suh", .{prefix}))) |l| blk: {
        try l.expect(.f16, &.{in_dim});
        break :blk l;
    } else if (shards.lookup(try std.fmt.bufPrint(&nb, "{s}.su", .{prefix}))) |l| blk: {
        try l.expect(.i16, &.{in_dim / 16});
        sf = .packed_signs;
        break :blk l;
    } else return error.MissingTensor;

    const sv_loc: sh.TensorLoc = if (sf == .f16) blk: {
        const l = shards.lookup(try std.fmt.bufPrint(&nb, "{s}.svh", .{prefix})) orelse return error.MissingTensor;
        try l.expect(.f16, &.{out_dim});
        break :blk l;
    } else blk: {
        const l = shards.lookup(try std.fmt.bufPrint(&nb, "{s}.sv", .{prefix})) orelse return error.MissingTensor;
        try l.expect(.i16, &.{out_dim / 16});
        break :blk l;
    };

    const m: Matrix = .{
        .trellis = try mapLoc(device, shards, tloc, seen),
        .suh = try mapLoc(device, shards, su_loc, seen),
        .svh = try mapLoc(device, shards, sv_loc, seen),
        .k = in_dim,
        .n = out_dim,
        .width = .{ .halves = halves },
        .codebook = book,
        .suh_format = sf,
        .svh_format = sf,
    };
    try m.validate();
    return m;
}

/// Bind one EXL3 linear projection directly from zero-copy mmap'd shard buffers, or null if verbatim BF16.
pub fn bindLinear(
    device: mtl.Device,
    shards: *sh.Shards,
    prefix: []const u8,
    out_dim: u32,
    in_dim: u32,
) !?Matrix {
    return bindLinearTracked(device, shards, prefix, out_dim, in_dim, null);
}

pub const Pipes = struct {
    proj: x3.Pipelines,
    fast: x3_fast.Pipelines,
    fast_decode: ?x3_fd.Pipelines = null,
    nax: ?x3_nax.Pipelines = null,
    tensorops: ?x3_to.Pipelines = null,
    tensorops_moe: ?x3_to_moe.Pipelines = null,

    pub fn load(device: mtl.Device) !Pipes {
        var proj = try x3.Pipelines.load(device);
        errdefer proj.deinit();
        var fast = try x3_fast.Pipelines.load(device);
        errdefer fast.deinit();
        var fd: ?x3_fd.Pipelines = x3_fd.Pipelines.load(device) catch |err| switch (err) {
            error.UnsupportedExl3Simd => null,
            else => return err,
        };
        errdefer if (fd) |*q| q.deinit();
        var nax: ?x3_nax.Pipelines = if (device.tensorUnits())
            x3_nax.Pipelines.load(device) catch null
        else
            null;
        errdefer if (nax) |*q| q.deinit();
        var to: ?x3_to.Pipelines = if (device.tensorUnits())
            x3_to.Pipelines.loadWith(device, .turbo) catch null
        else
            null;
        errdefer if (to) |*q| q.deinit();
        var tom: ?x3_to_moe.Pipelines = if (device.tensorUnits())
            x3_to_moe.Pipelines.loadWith(device, .turbo) catch null
        else
            null;
        errdefer if (tom) |*q| q.deinit();
        return .{
            .proj = proj,
            .fast = fast,
            .fast_decode = fd,
            .nax = nax,
            .tensorops = to,
            .tensorops_moe = tom,
        };
    }

    pub fn deinit(p: *Pipes) void {
        if (p.tensorops_moe) |*q| q.deinit();
        if (p.tensorops) |*q| q.deinit();
        if (p.nax) |*q| q.deinit();
        if (p.fast_decode) |*q| q.deinit();
        p.fast.deinit();
        p.proj.deinit();
    }
};

/// Estimate total K-repacked bytes for all dense, shared-expert, lm_head, and MTP EXL3 projections in `model`.
pub fn estimateDenseNaxBytes(model: anytype) usize {
    const addOne = struct {
        fn f(tot: *usize, lin: anytype) void {
            const m = lin.exl3 orelse return;
            if (x3_nax.FastKind.from(m.codebook, m.width.halves) == null) return;
            const b = x3_nax.repackedBytes(m.k, m.n, m.width) catch return;
            tot.* += align256(b);
        }
    }.f;
    var tot: usize = 0;
    addOne(&tot, model.lm_head);
    for (model.layers) |*lw| {
        addOne(&tot, lw.q_a);
        addOne(&tot, lw.q_b);
        addOne(&tot, lw.o_proj);
        switch (lw.mlp) {
            .dense => |dm| {
                addOne(&tot, dm.gate);
                addOne(&tot, dm.up);
                addOne(&tot, dm.down);
            },
            .moe => |mm| if (mm.shared) |sh_w| {
                addOne(&tot, sh_w.gate);
                addOne(&tot, sh_w.up);
                addOne(&tot, sh_w.down);
            },
        }
    }
    if (model.mtp) |*mw| {
        addOne(&tot, mw.eh_proj);
        addOne(&tot, mw.layer.q_a);
        addOne(&tot, mw.layer.q_b);
        addOne(&tot, mw.layer.o_proj);
        switch (mw.layer.mlp) {
            .dense => |dm| {
                addOne(&tot, dm.gate);
                addOne(&tot, dm.up);
                addOne(&tot, dm.down);
            },
            .moe => |mm| if (mm.shared) |sh_w| {
                addOne(&tot, sh_w.gate);
                addOne(&tot, sh_w.up);
                addOne(&tot, sh_w.down);
            },
        }
    }
    return tot;
}

/// One-shot GPU K-repack of all dense, shared-expert, lm_head, and MTP EXL3 matrices into one slab buffer.
pub fn repackDenseModel(device: mtl.Device, queue: mtl.Queue, p: *const Pipes, model: anytype) !u64 {
    const nax = if (p.nax) |*np| np else return 0;
    const total = estimateDenseNaxBytes(model);
    if (total == 0) return 0;

    const slab = try device.buffer(total, mtl.ResourceOptions.shared_untracked);
    errdefer slab.deinit();

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cmd = queue.commandBufferUnretained();
    const enc = cmd.compute(.serial);
    var cur: usize = 0;

    const packOne = struct {
        fn f(np: *const x3_nax.Pipelines, e: mtl.ComputeEncoder, sb: mtl.Buffer, off: *usize, lin: anytype) !void {
            const m = lin.exl3 orelse return;
            const kind = x3_nax.FastKind.from(m.codebook, m.width.halves) orelse return;
            const b = x3_nax.repackedBytes(m.k, m.n, m.width) catch return;
            try np.encodeRepack(e, m, sb, off.*);
            lin.nax = .{ .buf = sb, .off = off.*, .kind = kind };
            off.* += align256(b);
        }
    }.f;

    try packOne(nax, enc, slab, &cur, &model.lm_head);
    for (model.layers) |*lw| {
        try packOne(nax, enc, slab, &cur, &lw.q_a);
        try packOne(nax, enc, slab, &cur, &lw.q_b);
        try packOne(nax, enc, slab, &cur, &lw.o_proj);
        switch (lw.mlp) {
            .dense => |*dm| {
                try packOne(nax, enc, slab, &cur, &dm.gate);
                try packOne(nax, enc, slab, &cur, &dm.up);
                try packOne(nax, enc, slab, &cur, &dm.down);
            },
            .moe => |*mm| if (mm.shared) |*sh_w| {
                try packOne(nax, enc, slab, &cur, &sh_w.gate);
                try packOne(nax, enc, slab, &cur, &sh_w.up);
                try packOne(nax, enc, slab, &cur, &sh_w.down);
            },
        }
    }
    if (model.mtp) |*mw| {
        try packOne(nax, enc, slab, &cur, &mw.eh_proj);
        try packOne(nax, enc, slab, &cur, &mw.layer.q_a);
        try packOne(nax, enc, slab, &cur, &mw.layer.q_b);
        try packOne(nax, enc, slab, &cur, &mw.layer.o_proj);
        switch (mw.layer.mlp) {
            .dense => |*dm| {
                try packOne(nax, enc, slab, &cur, &dm.gate);
                try packOne(nax, enc, slab, &cur, &dm.up);
                try packOne(nax, enc, slab, &cur, &dm.down);
            },
            .moe => |*mm| if (mm.shared) |*sh_w| {
                try packOne(nax, enc, slab, &cur, &sh_w.gate);
                try packOne(nax, enc, slab, &cur, &sh_w.up);
                try packOne(nax, enc, slab, &cur, &sh_w.down);
            },
        }
    }
    enc.end();
    cmd.commit();
    cmd.wait();
    if (cmd.failure()) |_| return error.MetalCommandFailed;

    if (model.nax_slab) |old| old.deinit();
    model.nax_slab = slab;
    return @intCast(cur);
}

/// Scratch bytes needed for EXL3 decode/fallback linear and overlapped MoE launches.
pub fn scratchBytes(c: *const cfg.Config) !usize {
    const max_dense_k: usize = @max(@as(usize, c.heads) * c.v_dim, @max(c.dense_inter, c.hidden * 2));
    const max_dense_n: usize = @max(@as(usize, c.heads) * (c.nope + c.rope), @max(c.dense_inter, c.hidden));
    // Cover 16-row dense fallback (including Split-K partials up to 4x) and 16-row lm_head.
    const dense_16 = (try x3_fast.partialsOffset(max_dense_k, max_dense_n, 16)) + 4 * 16 * max_dense_n * 4;
    const head_16 = @max(
        try x3.scratchBytes(c.hidden, c.vocab, 16),
        try x3_fast.partialsOffset(c.hidden, c.vocab, 16),
    );
    const sh_inter: usize = c.moe_inter * @max(c.shared_experts, 1);
    const wave_2 = 2 * x3_fast.align16(8 * @max(sh_inter, c.dense_inter) * 4);
    const fast_slots: usize = 8 * @as(usize, c.topk);
    const fast_moe = (try x3_fast.moeScratchBytes(c.hidden, c.moe_inter, fast_slots)) +
        x3_fast.align16(8 * sh_inter * 4) * 2 +
        (try x3.scratchBytes(c.hidden, sh_inter, 8)) +
        x3_fast.align16(8 * c.hidden * 4) + 65536;
    return @max(@max(dense_16, head_16), @max(wave_2, fast_moe));
}

fn viewBuf(buf: mtl.Buffer, off: usize) View {
    return .{ .buffer = buf, .offset = off };
}

/// Encode one EXL3 linear projection (0-ULP NAX m8..m64 when repacked, TensorOps prefill, or fast dense r1..r8).
pub fn encodeLinear(
    p: *const Pipes,
    enc: mtl.ComputeEncoder,
    m: Matrix,
    x: mtl.Buffer,
    x_off: usize,
    y: mtl.Buffer,
    scratch: mtl.Buffer,
    rows: u32,
    f32_out: bool,
    allow_nax: bool,
) !void {
    return encodeLinearNax(p, enc, m, null, x, x_off, y, scratch, rows, f32_out, allow_nax);
}

pub fn encodeLinearNax(
    p: *const Pipes,
    enc: mtl.ComputeEncoder,
    m: Matrix,
    nax_opt: ?NaxRepack,
    x: mtl.Buffer,
    x_off: usize,
    y: mtl.Buffer,
    scratch: mtl.Buffer,
    rows: u32,
    f32_out: bool,
    allow_nax: bool,
) !void {
    if (rows == 0) return;
    const out_fmt: x3.Output = if (f32_out) .f32 else .bf16;
    const x_v = viewBuf(x, x_off);
    const y_v = viewBuf(y, 0);
    const sc_v = viewBuf(scratch, 0);

    // 0-ULP row-invariant Metal 4 NAX K-contiguous fast path (rows=1..64 all share identical SK=8 order).
    if (nax_opt) |nr| if (p.nax) |*np| {
        const cap: u32 = if (allow_nax) 64 else 16;
        if (rows <= cap) {
            const need = try x3.scratchBytes(m.k, m.n, rows);
            if (need <= scratch.length()) {
                const rs: x3.Rows = .{ .count = rows, .x_stride = m.k, .y_stride = m.n, .output = out_fmt };
                try np.encode(&p.proj, enc, m, nr.kind, nr.buf, nr.off, x_v, y_v, sc_v, rs);
                return;
            }
        }
    };

    if (allow_nax and rows >= 16) if (p.tensorops) |*to| {
        const rs: x3.Rows = .{ .count = rows, .x_stride = m.k, .y_stride = m.n, .output = out_fmt };
        if (try x3_to.encodeDense(to, enc, m, x_v, y_v, rs)) return;
    };

    if (rows <= 8) {
        if (x3_fast.dispatch.fastHalvesIdx(m.width.halves) != null) {
            const need = try x3_fast.partialsOffset(m.k, m.n, rows);
            if (need <= scratch.length()) {
                const rs: x3.Rows = .{ .count = rows, .x_stride = m.k, .y_stride = m.n, .output = out_fmt };
                try x3_fast.encode.encodeDense(&p.fast, enc, m, x_v, y_v, sc_v, rs, .{
                    .force_narrow = (m.n <= 8192),
                });
                return;
            }
        }
        if (p.fast_decode) |*fd| {
            if (x3_fd.eligible(m, rows) and (m.n % 128) == 0) {
                try x3_fd.encodeHybrid(fd, &p.proj, enc, m, x_v, y_v, sc_v, rows, f32_out, true);
                return;
            }
        }
    }

    // Chunked Metal 3.2 fast dense fallback (handles rows > 8 when NAX off, or non-fast widths).
    const ob: usize = if (f32_out) 4 else 2;
    const step: u32 = @min(rows, 16);
    var r: u32 = 0;
    while (r < rows) : (r += step) {
        const n = @min(step, rows - r);
        const rs: x3.Rows = .{ .count = n, .x_stride = m.k, .y_stride = m.n, .output = out_fmt };
        const rx = viewBuf(x, x_off + @as(usize, r) * m.k * 2);
        const ry = viewBuf(y, @as(usize, r) * m.n * ob);
        if (nax_opt) |nr| if (p.nax) |*np| {
            const need = try x3.scratchBytes(m.k, m.n, n);
            if (need <= scratch.length()) {
                try np.encode(&p.proj, enc, m, nr.kind, nr.buf, nr.off, rx, ry, sc_v, rs);
                continue;
            }
        };
        const need = try x3_fast.partialsOffset(m.k, m.n, n);
        if (need <= scratch.length()) {
            try x3_fast.encode.encodeDense(&p.fast, enc, m, rx, ry, sc_v, rs, .{});
        } else {
            try x3.encode(&p.proj, enc, m, rx, ry, sc_v, rs);
            enc.barrier();
        }
    }
}

/// Encode an EXL3 dense MLP (gate + up, unclamped BF16 SiLU-mul, down) with optional NAX repacks.
pub fn encodeDenseMlp(
    p: *const Pipes,
    enc: mtl.ComputeEncoder,
    k: anytype,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    gate_nax: ?NaxRepack,
    up_nax: ?NaxRepack,
    down_nax: ?NaxRepack,
    x: mtl.Buffer,
    mlp_g: mtl.Buffer,
    mlp_u: mtl.Buffer,
    mlp_act: mtl.Buffer,
    out: mtl.Buffer,
    scratch: mtl.Buffer,
    rows: u32,
    allow_nax: bool,
) !void {
    if (rows == 0) return;
    if (gate_nax == null and up_nax == null and rows <= 8 and !allow_nax and x3_fast.dispatch.fastHalvesIdx(gate.width.halves) == null) if (p.fast_decode) |*fd| {
        if (x3_fd.eligible(gate, rows) and x3_fd.eligible(up, rows) and gate.n % 128 == 0 and up.n % 128 == 0) {
            const items = [_]x3_fd.WaveItem{
                .{ .m = gate, .in = viewBuf(x, 0), .out = viewBuf(mlp_g, 0) },
                .{ .m = up, .in = viewBuf(x, 0), .out = viewBuf(mlp_u, 0) },
            };
            try x3_fd.encodeWave(fd, &p.proj, enc, &items, rows, viewBuf(scratch, 0), true);
            try k.encodeSiluMul(enc, mlp_g, mlp_u, mlp_act, rows, @intCast(gate.n));
            enc.barrier();
            try encodeLinearNax(p, enc, down, down_nax, mlp_act, 0, out, scratch, rows, false, allow_nax);
            return;
        }
    };
    try encodeLinearNax(p, enc, gate, gate_nax, x, 0, mlp_g, scratch, rows, false, allow_nax);
    try encodeLinearNax(p, enc, up, up_nax, x, 0, mlp_u, scratch, rows, false, allow_nax);
    try k.encodeSiluMul(enc, mlp_g, mlp_u, mlp_act, rows, @intCast(gate.n));
    enc.barrier();
    try encodeLinearNax(p, enc, down, down_nax, mlp_act, 0, out, scratch, rows, false, allow_nax);
}

fn planMulti(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, descriptors: View, routes: View, plan: View, a: x3_fast.FastArgs) void {
    e.setPipeline(fp.moe_multi_plan);
    e.setBuffer(routes.buffer, routes.offset, 0);
    e.setBuffer(descriptors.buffer, descriptors.offset, 1);
    e.setBuffer(plan.buffer, plan.offset, 2);
    e.setValue(a, 3);
    e.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
}

fn routedPass(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, rot: View, descriptors: View, routes: View, sums: View, a: x3_fast.FastArgs, h5_mcg: bool) void {
    const wide = x3_fast.encode.routed32_default and a.n % 32 == 0;
    e.setPipeline(if (wide) (if (h5_mcg) fp.routed_h5mcg32 else fp.routed_narrow32) else fp.routed_narrow);
    e.setBuffer(rot.buffer, rot.offset, 0);
    e.setBuffer(descriptors.buffer, descriptors.offset, 1);
    e.setBuffer(routes.buffer, routes.offset, 2);
    e.setBuffer(sums.buffer, sums.offset, 3);
    e.setValue(a, 4);
    e.setBuffer(fp.codebook_table, 0, 5);
    e.dispatchGroups(.{ .width = if (wide) a.n / 32 else a.n / 16, .height = a.rows }, .{ .width = 256 });
    e.barrier();
}

fn routedPassMulti(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, rot: View, descriptors: View, plan: View, sums: View, a: x3_fast.FastArgs) void {
    inline for (0..5) |bi| {
        e.setPipeline(fp.moe_multi_buckets[bi]);
        e.setBuffer(rot.buffer, rot.offset, 0);
        e.setBuffer(descriptors.buffer, descriptors.offset, 1);
        e.setBuffer(plan.buffer, plan.offset, 2);
        e.setBuffer(sums.buffer, sums.offset, 3);
        e.setValue(a, 4);
        e.setBuffer(fp.codebook_table, 0, 5);
        e.dispatchIndirect(plan.buffer, plan.offset + bi * 16, .{ .width = 256 });
    }
    e.barrier();
}

fn routedPassRows(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, rot: View, descriptors: View, plan: View, sums: View, a: x3_fast.FastArgs) void {
    inline for (0..4) |bi| {
        e.setPipeline(fp.moe_rows[bi]);
        e.setBuffer(rot.buffer, rot.offset, 0);
        e.setBuffer(descriptors.buffer, descriptors.offset, 1);
        e.setBuffer(plan.buffer, plan.offset, 2);
        e.setBuffer(sums.buffer, sums.offset, 3);
        e.setValue(a, 4);
        if (bi == 0) e.setBuffer(fp.codebook_table, 0, 5);
        e.dispatchIndirect(plan.buffer, plan.offset + bi * 16, .{ .width = 256 });
    }
    e.barrier();
}

fn rotateInRouted(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, x: View, rot: View, a: x3_fast.FastArgs, input_ids: View, routes: View, descriptors: View) void {
    e.setPipeline(fp.rotate_in);
    e.setBuffer(x.buffer, x.offset, 0);
    e.setBuffer(rot.buffer, rot.offset, 1);
    e.setBuffer(rot.buffer, rot.offset, 2);
    e.setValue(a, 3);
    e.setBuffer(input_ids.buffer, input_ids.offset, 4);
    e.setBuffer(routes.buffer, routes.offset, 5);
    e.setBuffer(descriptors.buffer, descriptors.offset, 6);
    const width: usize = (a.k / 128 + 3) / 4;
    e.dispatchGroups(.{ .width = width, .height = a.rows }, .{ .width = 128 });
    e.barrier();
}

fn fastMoEChunk(
    fp: *const x3_fast.Pipelines,
    enc: mtl.ComputeEncoder,
    ml: MoeLayer,
    x: View,
    picks: View,
    wts: View,
    shared_down: View,
    has_shared: bool,
    out: View,
    scratch: mtl.Buffer,
    rows: u32,
    hidden: u32,
    inter: u32,
    topk: u32,
) !void {
    const slots: usize = @as(usize, rows) * topk;
    const gu_slots: usize = slots * 2;
    const gu_part = try x3_fast.partialsOffset(hidden, inter, gu_slots);
    const dn_part = try x3_fast.partialsOffset(inter, hidden, slots);
    const plan_tail = @max(gu_part + x3_fast.moe_plan_bytes, dn_part + x3_fast.moe_plan_bytes);
    const plan_off = plan_tail - x3_fast.moe_plan_bytes;
    const routes_bytes = x3_fast.align16(gu_slots * 4);
    if (plan_tail + 2 * routes_bytes > scratch.length()) return error.ScratchTooSmall;

    const base = viewBuf(scratch, 0);
    const fused_ids = viewBuf(scratch, plan_tail);
    const fused_sources = viewBuf(scratch, plan_tail + routes_bytes);
    const gu_plan = viewBuf(scratch, plan_off);
    const dn_plan = viewBuf(scratch, plan_off + 4096);
    const rows_plans = viewBuf(scratch, plan_off);
    const rows_dn_plan = rows_plans;
    const rows_gu_plan = viewBuf(scratch, plan_off + x3_fast.moe_rows_plan_bytes);
    const gu_sums_off = try x3_fast.sumsOffset(hidden, gu_slots);
    const dn_sums_off = try x3_fast.sumsOffset(inter, slots);
    const gu_sums_gate = viewBuf(scratch, gu_sums_off);
    const gu_sums_up = viewBuf(scratch, gu_sums_off + slots * inter * 4);
    const dn_sums = viewBuf(scratch, dn_sums_off);
    const gate_desc = ml.gateView();
    const down_desc = ml.downView();
    const use_multi = rows >= 2 and gu_slots <= 128 and slots <= 128 and !ml.no_mul1;
    const use_rows = !use_multi and rows >= 2 and ml.all_h5_mcg and
        slots <= x3_fast.moe_rows_max_slots and (hidden % 32) == 0 and (inter % 32) == 0;

    x3_fast.encode.encodeGateUpRoutes(fp, enc, picks, fused_ids, fused_sources, .{
        .rows = rows,
        .picks = topk,
        .experts = ml.count,
    });

    const a_gu: x3_fast.FastArgs = .{
        .k = hidden,
        .n = inter,
        .rows = @intCast(gu_slots),
        .halves = 0,
        .codebook = 0,
        .su_signs = 0,
        .sv_signs = 0,
        .has_bias = 0,
        .output_f32 = 0,
        .input_ids = 1,
        .output_ids = 0,
        .routed = 1,
        .expert_id = 0,
        .repeat = 1,
        .indexed = 1,
        .experts = ml.count * 2,
        .splits = 1,
        .x_stride = hidden,
        .y_stride = inter,
        .tile_k_stride = 0,
        .tile_n_stride = 0,
    };
    const a_dn: x3_fast.FastArgs = .{
        .k = inter,
        .n = hidden,
        .rows = @intCast(slots),
        .halves = 0,
        .codebook = 0,
        .su_signs = 0,
        .sv_signs = 0,
        .has_bias = 0,
        .output_f32 = 0,
        .input_ids = 0,
        .output_ids = 0,
        .routed = 1,
        .expert_id = 0,
        .repeat = 1,
        .indexed = 1,
        .experts = ml.count,
        .splits = 1,
        .x_stride = inter,
        .y_stride = hidden,
        .tile_k_stride = 0,
        .tile_n_stride = 0,
    };

    if (use_multi) {
        planMulti(fp, enc, gate_desc, fused_ids, gu_plan, a_gu);
        planMulti(fp, enc, down_desc, picks, dn_plan, a_dn);
    } else if (use_rows) {
        try x3_fast.encode.encodeRowsPlan(fp, enc, picks, rows_plans, .{
            .slots = @intCast(slots),
            .experts = ml.count,
            .gu_n = inter,
            .dn_n = hidden,
        });
    }
    rotateInRouted(fp, enc, x, base, a_gu, fused_sources, fused_ids, gate_desc);

    if (use_multi)
        routedPassMulti(fp, enc, base, gate_desc, gu_plan, gu_sums_gate, a_gu)
    else if (use_rows)
        routedPassRows(fp, enc, base, gate_desc, rows_gu_plan, gu_sums_gate, a_gu)
    else
        routedPass(fp, enc, base, gate_desc, fused_ids, gu_sums_gate, a_gu, ml.all_h5_mcg);

    x3_fast.encode.encodeRotSwiGLUPreRotate(fp, enc, gu_sums_gate, gu_sums_up, wts, picks, fused_ids, gate_desc, down_desc, base, .{
        .rows = @intCast(slots),
        .k = inter,
        .weighted = 1,
        .experts = ml.count,
        .gateup_experts = ml.count * 2,
        .up_row_off = @intCast(slots),
        .act_quant = 0,
        .limit = std.math.inf(f32),
    });

    if (use_multi)
        routedPassMulti(fp, enc, base, down_desc, dn_plan, dn_sums, a_dn)
    else if (use_rows)
        routedPassRows(fp, enc, base, down_desc, rows_dn_plan, dn_sums, a_dn)
    else
        routedPass(fp, enc, base, down_desc, picks, dn_sums, a_dn, ml.all_h5_mcg);

    x3_fast.encode.encodeRotCombine(fp, enc, dn_sums, shared_down, picks, down_desc, out, .{
        .rows = rows,
        .n = hidden,
        .picks = topk,
        .experts = ml.count,
        .shared_stride = hidden,
        .y_stride = hidden,
        .has_shared = @intFromBool(has_shared),
    });
}

fn denseFastArgs(m: Matrix, rows: u32, f32_out: bool) !x3_fast.FastArgs {
    return .{
        .k = @intCast(m.k),
        .n = @intCast(m.n),
        .rows = rows,
        .halves = m.width.halves,
        .codebook = @intCast(@backingInt(m.codebook)),
        .su_signs = @intFromBool(m.suh_format == .packed_signs),
        .sv_signs = @intFromBool(m.svh_format == .packed_signs),
        .has_bias = @intFromBool(m.bias != null),
        .output_f32 = @intFromBool(f32_out),
        .input_ids = 0,
        .output_ids = 0,
        .routed = 0,
        .expert_id = 0,
        .repeat = 1,
        .indexed = 0,
        .experts = 0,
        .splits = 1,
        .x_stride = @intCast(m.k),
        .y_stride = @intCast(m.n),
        .tile_k_stride = try m.kStride(),
        .tile_n_stride = m.nStride(),
    };
}

fn rotateInDenseNB(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, m: Matrix, x: View, rot: View, a: x3_fast.FastArgs) void {
    e.setPipeline(fp.rotate_in);
    e.setBuffer(x.buffer, x.offset, 0);
    e.setBuffer(m.suh.buffer, m.suh.offset, 1);
    e.setBuffer(rot.buffer, rot.offset, 2);
    e.setValue(a, 3);
    e.setBuffer(rot.buffer, rot.offset, 4);
    e.setBuffer(rot.buffer, rot.offset, 5);
    e.setBuffer(rot.buffer, rot.offset, 6);
    e.dispatchGroups(.{ .width = (a.k / 128 + 3) / 4, .height = a.rows }, .{ .width = 128 });
}

fn narrowSumsNB(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, m: Matrix, hi: usize, rot: View, sums: View, a: x3_fast.FastArgs) void {
    const pick = x3_fast.dispatch.fastRowPick(a.rows);
    e.setPipeline(fp.narrow[hi][pick.idx]);
    e.setBuffer(rot.buffer, rot.offset, 0);
    e.setBuffer(m.trellis.buffer, m.trellis.offset, 1);
    e.setBuffer(sums.buffer, sums.offset, 2);
    e.setValue(a, 3);
    e.setBuffer(fp.codebook_table, 0, 4);
    const h: usize = (@as(usize, a.rows) + pick.r - 1) / pick.r;
    e.dispatchGroups(.{ .width = a.n / 16, .height = h, .depth = 1 }, .{ .width = 256 });
}

fn rotateOutDenseNB(fp: *const x3_fast.Pipelines, e: mtl.ComputeEncoder, m: Matrix, sums: View, y: View, a: x3_fast.FastArgs) void {
    const bias = m.bias orelse m.svh;
    e.setPipeline(fp.rotate_out);
    e.setBuffer(sums.buffer, sums.offset, 0);
    e.setBuffer(m.svh.buffer, m.svh.offset, 1);
    e.setBuffer(bias.buffer, bias.offset, 2);
    e.setBuffer(y.buffer, y.offset, 3);
    e.setValue(a, 4);
    e.setBuffer(sums.buffer, sums.offset, 5);
    e.setBuffer(sums.buffer, sums.offset, 6);
    e.setBuffer(sums.buffer, sums.offset, 7);
    e.dispatchGroups(.{ .width = (a.n / 128 + 3) / 4, .height = a.rows }, .{ .width = 128 });
}

/// Complete GLM-5.4 EXL3 MoE layer (router + shared expert + routed experts + combine -> out_h).
/// Decode (rows <= 8) overlaps shared expert behind router and routed gate/up/down; prefill (>= 16) uses NAX.
pub fn encodeMoe(
    p: *const Pipes,
    enc: mtl.ComputeEncoder,
    k: anytype,
    experts: *const Experts,
    phys: u32,
    router_w: anytype,
    router_bias: anytype,
    shared_opt: anytype,
    x_norm: mtl.Buffer,
    moe_logits: mtl.Buffer,
    moe_pick: mtl.Buffer,
    moe_wts: mtl.Buffer,
    mlp_g: mtl.Buffer,
    mlp_u: mtl.Buffer,
    mlp_act: mtl.Buffer,
    mlp_shared: mtl.Buffer,
    moe_act: mtl.Buffer,
    moe_routed: mtl.Buffer,
    out_h: mtl.Buffer,
    scratch: mtl.Buffer,
    rows: u32,
    c: *const cfg.Config,
    allow_nax: bool,
) !void {
    const ml = experts.layers[phys];
    if (ml.table == null) return error.MissingExl3Experts;
    const has_shared = shared_opt != null;

    // 1A) Overlapped decode path for rows <= 8 when shared expert uses K-repacked NAX m8 or x3_fast narrow halves.
    if (rows <= 8 and !allow_nax and has_shared) {
        const sh_w = shared_opt.?;
        if (sh_w.gate.exl3 != null and sh_w.up.exl3 != null and sh_w.down.exl3 != null) {
            const w1 = sh_w.gate.exl3.?;
            const w3 = sh_w.up.exl3.?;
            const w2 = sh_w.down.exl3.?;
            const use_nax_sh = p.nax != null and sh_w.gate.nax != null and sh_w.up.nax != null and sh_w.down.nax != null;
            const h1 = x3_fast.dispatch.fastHalvesIdx(w1.width.halves);
            const h3 = x3_fast.dispatch.fastHalvesIdx(w3.width.halves);
            const h2 = x3_fast.dispatch.fastHalvesIdx(w2.width.halves);
            if ((use_nax_sh or (h1 != null and h3 != null and h2 != null)) and w1.n % 128 == 0 and w2.n % 128 == 0 and w1.n == w3.n) {
                const slots: usize = @as(usize, rows) * c.topk;
                const gu_slots: usize = slots * 2;
                const gu_part = try x3_fast.partialsOffset(c.hidden, c.moe_inter, gu_slots);
                const dn_part = try x3_fast.partialsOffset(c.moe_inter, c.hidden, slots);
                const plan_tail = @max(gu_part + x3_fast.moe_plan_bytes, dn_part + x3_fast.moe_plan_bytes);
                const plan_off = plan_tail - x3_fast.moe_plan_bytes;
                const routes_bytes = x3_fast.align16(gu_slots * 4);
                const fast_need = plan_tail + 2 * routes_bytes;
                const rot_h = x3_fast.align16(@as(usize, rows) * w1.k * 2);
                const rot_i = x3_fast.align16(@as(usize, rows) * w2.k * 2);
                const gu_stride = x3_fast.align16(@as(usize, rows) * w1.n * 4);
                const dn_stride = x3_fast.align16(@as(usize, rows) * w2.n * 4);
                const shared_need = @max(2 * rot_h + 2 * gu_stride, rot_i + dn_stride);
                const tail = x3_fast.align16(fast_need);
                if (tail + shared_need <= scratch.length()) {
                    const rot_g = viewBuf(scratch, tail);
                    const rot_u = viewBuf(scratch, tail + rot_h);
                    const sg = viewBuf(scratch, tail + 2 * rot_h);
                    const su = viewBuf(scratch, tail + 2 * rot_h + gu_stride);
                    const rot_d = viewBuf(scratch, tail);
                    const sd = viewBuf(scratch, tail + rot_i);
                    const base = viewBuf(scratch, 0);
                    const fused_ids = viewBuf(scratch, plan_tail);
                    const fused_sources = viewBuf(scratch, plan_tail + routes_bytes);
                    const gu_plan = viewBuf(scratch, plan_off);
                    const dn_plan = viewBuf(scratch, plan_off + 4096);
                    const rows_plans = viewBuf(scratch, plan_off);
                    const rows_dn_plan = rows_plans;
                    const rows_gu_plan = viewBuf(scratch, plan_off + x3_fast.moe_rows_plan_bytes);
                    const gu_sums_off = try x3_fast.sumsOffset(c.hidden, gu_slots);
                    const dn_sums_off = try x3_fast.sumsOffset(c.moe_inter, slots);
                    const gu_sums_gate = viewBuf(scratch, gu_sums_off);
                    const gu_sums_up = viewBuf(scratch, gu_sums_off + slots * c.moe_inter * 4);
                    const dn_sums = viewBuf(scratch, dn_sums_off);
                    const gate_desc = ml.gateView();
                    const down_desc = ml.downView();
                    const use_multi = rows >= 2 and gu_slots <= 128 and slots <= 128 and !ml.no_mul1;
                    const use_rows = !use_multi and rows >= 2 and ml.all_h5_mcg and
                        slots <= x3_fast.moe_rows_max_slots and (c.hidden % 32) == 0 and (c.moe_inter % 32) == 0;
                    const aw1 = try denseFastArgs(w1, rows, false);
                    const aw3 = try denseFastArgs(w3, rows, false);
                    const aw2 = try denseFastArgs(w2, rows, false);
                    const r_gu: x3.Rows = .{ .count = rows, .x_stride = w1.k, .y_stride = w1.n, .output = .bf16 };
                    const r_dn: x3.Rows = .{ .count = rows, .x_stride = w2.k, .y_stride = w2.n, .output = .bf16 };

                    // Wave 1 (parallel): router + shared gate/up rotate_in -> 1 barrier
                    try k.encodeLinearBf16F32(enc, x_norm, 0, router_w, moe_logits, rows, c.hidden, c.experts, false);
                    if (use_nax_sh) {
                        try x3_nax.encodeRotateIn(&p.proj, enc, w1, viewBuf(x_norm, 0), rot_g, r_gu);
                        try x3_nax.encodeRotateIn(&p.proj, enc, w3, viewBuf(x_norm, 0), rot_u, r_gu);
                    } else {
                        rotateInDenseNB(&p.fast, enc, w1, viewBuf(x_norm, 0), rot_g, aw1);
                        rotateInDenseNB(&p.fast, enc, w3, viewBuf(x_norm, 0), rot_u, aw3);
                    }
                    enc.barrier();

                    // Wave 2 (parallel): moe_route + shared gate/up NAX m8 or narrow sums -> 1 barrier
                    try k.encodeMoeRoute(enc, moe_logits, router_bias, moe_pick, moe_wts, rows, c.experts, c.topk, c.routed_scale);
                    if (use_nax_sh) {
                        const nr1 = sh_w.gate.nax.?;
                        const nr3 = sh_w.up.nax.?;
                        try p.nax.?.encodeMatmul(enc, w1, nr1.kind, nr1.buf, nr1.off, rot_g, sg, rows);
                        try p.nax.?.encodeMatmul(enc, w3, nr3.kind, nr3.buf, nr3.off, rot_u, su, rows);
                    } else {
                        narrowSumsNB(&p.fast, enc, w1, h1.?, rot_g, sg, aw1);
                        narrowSumsNB(&p.fast, enc, w3, h3.?, rot_u, su, aw3);
                    }
                    enc.barrier();

                    // Wave 3 (parallel): shared gate/up rotate_out + gateup_routes (emits trailing barrier)
                    if (use_nax_sh) {
                        try x3_nax.encodeRotateOut(&p.proj, enc, w1, sg, viewBuf(mlp_g, 0), r_gu);
                        try x3_nax.encodeRotateOut(&p.proj, enc, w3, su, viewBuf(mlp_u, 0), r_gu);
                    } else {
                        rotateOutDenseNB(&p.fast, enc, w1, sg, viewBuf(mlp_g, 0), aw1);
                        rotateOutDenseNB(&p.fast, enc, w3, su, viewBuf(mlp_u, 0), aw3);
                    }
                    x3_fast.encode.encodeGateUpRoutes(&p.fast, enc, viewBuf(moe_pick, 0), fused_ids, fused_sources, .{
                        .rows = rows,
                        .picks = c.topk,
                        .experts = ml.count,
                    });

                    const a_gu: x3_fast.FastArgs = .{
                        .k = c.hidden,
                        .n = c.moe_inter,
                        .rows = @intCast(gu_slots),
                        .halves = 0,
                        .codebook = 0,
                        .su_signs = 0,
                        .sv_signs = 0,
                        .has_bias = 0,
                        .output_f32 = 0,
                        .input_ids = 1,
                        .output_ids = 0,
                        .routed = 1,
                        .expert_id = 0,
                        .repeat = 1,
                        .indexed = 1,
                        .experts = ml.count * 2,
                        .splits = 1,
                        .x_stride = c.hidden,
                        .y_stride = c.moe_inter,
                        .tile_k_stride = 0,
                        .tile_n_stride = 0,
                    };
                    const a_dn: x3_fast.FastArgs = .{
                        .k = c.moe_inter,
                        .n = c.hidden,
                        .rows = @intCast(slots),
                        .halves = 0,
                        .codebook = 0,
                        .su_signs = 0,
                        .sv_signs = 0,
                        .has_bias = 0,
                        .output_f32 = 0,
                        .input_ids = 0,
                        .output_ids = 0,
                        .routed = 1,
                        .expert_id = 0,
                        .repeat = 1,
                        .indexed = 1,
                        .experts = ml.count,
                        .splits = 1,
                        .x_stride = c.moe_inter,
                        .y_stride = c.hidden,
                        .tile_k_stride = 0,
                        .tile_n_stride = 0,
                    };

                    // Wave 4 (parallel): shared SiLU-mul + multi-row/rows plans + routed rotate_in
                    try k.encodeSiluMul(enc, mlp_g, mlp_u, mlp_act, rows, @intCast(w1.n));
                    if (use_multi) {
                        planMulti(&p.fast, enc, gate_desc, fused_ids, gu_plan, a_gu);
                        planMulti(&p.fast, enc, down_desc, viewBuf(moe_pick, 0), dn_plan, a_dn);
                    } else if (use_rows) {
                        try x3_fast.encode.encodeRowsPlan(&p.fast, enc, viewBuf(moe_pick, 0), rows_plans, .{
                            .slots = @intCast(slots),
                            .experts = ml.count,
                            .gu_n = c.moe_inter,
                            .dn_n = c.hidden,
                        });
                    }
                    rotateInRouted(&p.fast, enc, viewBuf(x_norm, 0), base, a_gu, fused_sources, fused_ids, gate_desc);

                    // Wave 5 (parallel): shared down rotate_in + routed gate/up (emits trailing barrier)
                    if (use_nax_sh) {
                        try x3_nax.encodeRotateIn(&p.proj, enc, w2, viewBuf(mlp_act, 0), rot_d, r_dn);
                    } else {
                        rotateInDenseNB(&p.fast, enc, w2, viewBuf(mlp_act, 0), rot_d, aw2);
                    }
                    if (use_multi)
                        routedPassMulti(&p.fast, enc, base, gate_desc, gu_plan, gu_sums_gate, a_gu)
                    else if (use_rows)
                        routedPassRows(&p.fast, enc, base, gate_desc, rows_gu_plan, gu_sums_gate, a_gu)
                    else
                        routedPass(&p.fast, enc, base, gate_desc, fused_ids, gu_sums_gate, a_gu, ml.all_h5_mcg);

                    // Wave 6 (parallel): shared down NAX m8 or narrow sums + fused routed SwiGLU prerotate
                    if (use_nax_sh) {
                        const nr2 = sh_w.down.nax.?;
                        try p.nax.?.encodeMatmul(enc, w2, nr2.kind, nr2.buf, nr2.off, rot_d, sd, rows);
                    } else {
                        narrowSumsNB(&p.fast, enc, w2, h2.?, rot_d, sd, aw2);
                    }
                    x3_fast.encode.encodeRotSwiGLUPreRotate(&p.fast, enc, gu_sums_gate, gu_sums_up, viewBuf(moe_wts, 0), viewBuf(moe_pick, 0), fused_ids, gate_desc, down_desc, base, .{
                        .rows = @intCast(slots),
                        .k = c.moe_inter,
                        .weighted = 1,
                        .experts = ml.count,
                        .gateup_experts = ml.count * 2,
                        .up_row_off = @intCast(slots),
                        .act_quant = 0,
                        .limit = std.math.inf(f32),
                    });

                    // Wave 7 (parallel): shared down rotate_out + routed down (emits trailing barrier)
                    if (use_nax_sh) {
                        try x3_nax.encodeRotateOut(&p.proj, enc, w2, sd, viewBuf(mlp_shared, 0), r_dn);
                    } else {
                        rotateOutDenseNB(&p.fast, enc, w2, sd, viewBuf(mlp_shared, 0), aw2);
                    }
                    if (use_multi)
                        routedPassMulti(&p.fast, enc, base, down_desc, dn_plan, dn_sums, a_dn)
                    else if (use_rows)
                        routedPassRows(&p.fast, enc, base, down_desc, rows_dn_plan, dn_sums, a_dn)
                    else
                        routedPass(&p.fast, enc, base, down_desc, viewBuf(moe_pick, 0), dn_sums, a_dn, ml.all_h5_mcg);

                    // Wave 8: fused down rotate_out + ascending-expert combine + shared add -> out_h
                    x3_fast.encode.encodeRotCombine(&p.fast, enc, dn_sums, viewBuf(mlp_shared, 0), viewBuf(moe_pick, 0), down_desc, viewBuf(out_h, 0), .{
                        .rows = rows,
                        .n = c.hidden,
                        .picks = c.topk,
                        .experts = ml.count,
                        .shared_stride = c.hidden,
                        .y_stride = c.hidden,
                        .has_shared = 1,
                    });
                    return;
                }
            }
        }
    }

    // 1B) Overlapped fast decode fallback for rows <= 8 when shared expert is h4/h5 (e.g. 2.0 bpw MTP Layer 78).
    if (rows <= 8 and !allow_nax and has_shared) if (p.fast_decode) |*fd| {
        const sh_w = shared_opt.?;
        if (sh_w.gate.exl3 != null and sh_w.up.exl3 != null and sh_w.down.exl3 != null and
            x3_fast.dispatch.fastHalvesIdx(sh_w.gate.exl3.?.width.halves) == null)
        {
            const w1 = sh_w.gate.exl3.?;
            const w3 = sh_w.up.exl3.?;
            const w2 = sh_w.down.exl3.?;
            if (x3_fd.eligible(w1, rows) and x3_fd.eligible(w3, rows) and x3_fd.eligible(w2, rows) and
                w1.n % 128 == 0 and w2.n % 128 == 0 and w1.n == w3.n)
            {
                const slots: usize = @as(usize, rows) * c.topk;
                const gu_slots: usize = slots * 2;
                const gu_part = try x3_fast.partialsOffset(c.hidden, c.moe_inter, gu_slots);
                const dn_part = try x3_fast.partialsOffset(c.moe_inter, c.hidden, slots);
                const plan_tail = @max(gu_part + x3_fast.moe_plan_bytes, dn_part + x3_fast.moe_plan_bytes);
                const plan_off = plan_tail - x3_fast.moe_plan_bytes;
                const routes_bytes = x3_fast.align16(gu_slots * 4);
                const fast_need = plan_tail + 2 * routes_bytes;
                const gu_stride = x3_fast.align16(@as(usize, rows) * w1.n * 4);
                const shared_need = @max(2 * gu_stride, x3_fast.align16(@as(usize, rows) * w2.n * 4));
                const tail = x3_fast.align16(fast_need);
                if (tail + shared_need <= scratch.length()) {
                    const sg = viewBuf(scratch, tail);
                    const su = viewBuf(scratch, tail + gu_stride);
                    const base = viewBuf(scratch, 0);
                    const fused_ids = viewBuf(scratch, plan_tail);
                    const fused_sources = viewBuf(scratch, plan_tail + routes_bytes);
                    const gu_plan = viewBuf(scratch, plan_off);
                    const dn_plan = viewBuf(scratch, plan_off + 4096);
                    const rows_plans = viewBuf(scratch, plan_off);
                    const rows_dn_plan = rows_plans;
                    const rows_gu_plan = viewBuf(scratch, plan_off + x3_fast.moe_rows_plan_bytes);
                    const gu_sums_off = try x3_fast.sumsOffset(c.hidden, gu_slots);
                    const dn_sums_off = try x3_fast.sumsOffset(c.moe_inter, slots);
                    const gu_sums_gate = viewBuf(scratch, gu_sums_off);
                    const gu_sums_up = viewBuf(scratch, gu_sums_off + slots * c.moe_inter * 4);
                    const dn_sums = viewBuf(scratch, dn_sums_off);
                    const gate_desc = ml.gateView();
                    const down_desc = ml.downView();
                    const use_multi = rows >= 2 and gu_slots <= 128 and slots <= 128 and !ml.no_mul1;
                    const use_rows = !use_multi and rows >= 2 and ml.all_h5_mcg and
                        slots <= x3_fast.moe_rows_max_slots and (c.hidden % 32) == 0 and (c.moe_inter % 32) == 0;

                    try k.encodeLinearBf16F32(enc, x_norm, 0, router_w, moe_logits, rows, c.hidden, c.experts, false);
                    try x3_fd.encodeSums(fd, enc, w1, viewBuf(x_norm, 0), sg, rows);
                    try x3_fd.encodeSums(fd, enc, w3, viewBuf(x_norm, 0), su, rows);
                    enc.barrier();

                    try k.encodeMoeRoute(enc, moe_logits, router_bias, moe_pick, moe_wts, rows, c.experts, c.topk, c.routed_scale);
                    try x3_fd.rotateOut(&p.proj, enc, w1, sg, viewBuf(mlp_g, 0), rows, false);
                    try x3_fd.rotateOut(&p.proj, enc, w3, su, viewBuf(mlp_u, 0), rows, false);
                    enc.barrier();

                    try k.encodeSiluMul(enc, mlp_g, mlp_u, mlp_act, rows, @intCast(w1.n));
                    x3_fast.encode.encodeGateUpRoutes(&p.fast, enc, viewBuf(moe_pick, 0), fused_ids, fused_sources, .{
                        .rows = rows,
                        .picks = c.topk,
                        .experts = ml.count,
                    });

                    const a_gu: x3_fast.FastArgs = .{
                        .k = c.hidden,
                        .n = c.moe_inter,
                        .rows = @intCast(gu_slots),
                        .halves = 0,
                        .codebook = 0,
                        .su_signs = 0,
                        .sv_signs = 0,
                        .has_bias = 0,
                        .output_f32 = 0,
                        .input_ids = 1,
                        .output_ids = 0,
                        .routed = 1,
                        .expert_id = 0,
                        .repeat = 1,
                        .indexed = 1,
                        .experts = ml.count * 2,
                        .splits = 1,
                        .x_stride = c.hidden,
                        .y_stride = c.moe_inter,
                        .tile_k_stride = 0,
                        .tile_n_stride = 0,
                    };
                    const a_dn: x3_fast.FastArgs = .{
                        .k = c.moe_inter,
                        .n = c.hidden,
                        .rows = @intCast(slots),
                        .halves = 0,
                        .codebook = 0,
                        .su_signs = 0,
                        .sv_signs = 0,
                        .has_bias = 0,
                        .output_f32 = 0,
                        .input_ids = 0,
                        .output_ids = 0,
                        .routed = 1,
                        .expert_id = 0,
                        .repeat = 1,
                        .indexed = 1,
                        .experts = ml.count,
                        .splits = 1,
                        .x_stride = c.moe_inter,
                        .y_stride = c.hidden,
                        .tile_k_stride = 0,
                        .tile_n_stride = 0,
                    };

                    try x3_fd.encodeSums(fd, enc, w2, viewBuf(mlp_act, 0), sg, rows);
                    if (use_multi) {
                        planMulti(&p.fast, enc, gate_desc, fused_ids, gu_plan, a_gu);
                        planMulti(&p.fast, enc, down_desc, viewBuf(moe_pick, 0), dn_plan, a_dn);
                    } else if (use_rows) {
                        try x3_fast.encode.encodeRowsPlan(&p.fast, enc, viewBuf(moe_pick, 0), rows_plans, .{
                            .slots = @intCast(slots),
                            .experts = ml.count,
                            .gu_n = c.moe_inter,
                            .dn_n = c.hidden,
                        });
                    }
                    rotateInRouted(&p.fast, enc, viewBuf(x_norm, 0), base, a_gu, fused_sources, fused_ids, gate_desc);

                    try x3_fd.rotateOut(&p.proj, enc, w2, sg, viewBuf(mlp_shared, 0), rows, false);
                    if (use_multi)
                        routedPassMulti(&p.fast, enc, base, gate_desc, gu_plan, gu_sums_gate, a_gu)
                    else if (use_rows)
                        routedPassRows(&p.fast, enc, base, gate_desc, rows_gu_plan, gu_sums_gate, a_gu)
                    else
                        routedPass(&p.fast, enc, base, gate_desc, fused_ids, gu_sums_gate, a_gu, ml.all_h5_mcg);

                    x3_fast.encode.encodeRotSwiGLUPreRotate(&p.fast, enc, gu_sums_gate, gu_sums_up, viewBuf(moe_wts, 0), viewBuf(moe_pick, 0), fused_ids, gate_desc, down_desc, base, .{
                        .rows = @intCast(slots),
                        .k = c.moe_inter,
                        .weighted = 1,
                        .experts = ml.count,
                        .gateup_experts = ml.count * 2,
                        .up_row_off = @intCast(slots),
                        .act_quant = 0,
                        .limit = std.math.inf(f32),
                    });

                    if (use_multi)
                        routedPassMulti(&p.fast, enc, base, down_desc, dn_plan, dn_sums, a_dn)
                    else if (use_rows)
                        routedPassRows(&p.fast, enc, base, down_desc, rows_dn_plan, dn_sums, a_dn)
                    else
                        routedPass(&p.fast, enc, base, down_desc, viewBuf(moe_pick, 0), dn_sums, a_dn, ml.all_h5_mcg);

                    x3_fast.encode.encodeRotCombine(&p.fast, enc, dn_sums, viewBuf(mlp_shared, 0), viewBuf(moe_pick, 0), down_desc, viewBuf(out_h, 0), .{
                        .rows = rows,
                        .n = c.hidden,
                        .picks = c.topk,
                        .experts = ml.count,
                        .shared_stride = c.hidden,
                        .y_stride = c.hidden,
                        .has_shared = 1,
                    });
                    return;
                }
            }
        }
    };

    // 2) General path: router + shared MLP -> route -> Metal 4 NAX MoE (prefill >= 16) or chunked fast MoE.
    try k.encodeLinearBf16F32(enc, x_norm, 0, router_w, moe_logits, rows, c.hidden, c.experts, allow_nax);
    if (shared_opt) |sh_w| {
        if (sh_w.gate.exl3 != null and sh_w.up.exl3 != null and sh_w.down.exl3 != null) {
            try encodeDenseMlp(p, enc, k, sh_w.gate.exl3.?, sh_w.up.exl3.?, sh_w.down.exl3.?, sh_w.gate.nax, sh_w.up.nax, sh_w.down.nax, x_norm, mlp_g, mlp_u, mlp_act, mlp_shared, scratch, rows, allow_nax);
        } else {
            try k.encodeLinearEx(enc, x_norm, null, sh_w.gate, mlp_g, rows, allow_nax);
            try k.encodeLinearEx(enc, x_norm, null, sh_w.up, mlp_u, rows, allow_nax);
            enc.barrier();
            try k.encodeSiluMul(enc, mlp_g, mlp_u, mlp_act, rows, sh_w.gate.out_dim);
            enc.barrier();
            try k.encodeLinearEx(enc, mlp_act, null, sh_w.down, mlp_shared, rows, allow_nax);
        }
    }
    enc.barrier();
    try k.encodeMoeRoute(enc, moe_logits, router_bias, moe_pick, moe_wts, rows, c.experts, c.topk, c.routed_scale);
    enc.barrier();

    if (allow_nax and rows >= 16) if (p.tensorops_moe) |*tom| {
        const call: x3_to_moe.Call = .{
            .scratch = .{ .act_bytes = moe_act.length(), .eout_bytes = moe_routed.length() },
            .rows = rows,
            .experts = ml.count,
            .picks = c.topk,
            .hidden = c.hidden,
            .width = c.moe_inter,
            .limit = std.math.inf(f32),
            .has_shared = has_shared,
            .act_quant = false,
        };
        if (try x3_to_moe.encodeMoE(
            tom,
            enc,
            ml.gateView(),
            ml.upView(),
            ml.downView(),
            viewBuf(moe_pick, 0),
            viewBuf(moe_wts, 0),
            viewBuf(mlp_shared, 0),
            viewBuf(x_norm, 0),
            viewBuf(moe_act, 0),
            viewBuf(moe_routed, 0),
            viewBuf(out_h, 0),
            call,
        )) return;
    };

    // Chunked fast MoE fallback (<= 8 rows per chunk fits scratch and 128-slot multi-row plan).
    var r_off: u32 = 0;
    while (r_off < rows) {
        const take: u32 = @min(rows - r_off, 8);
        try fastMoEChunk(
            &p.fast,
            enc,
            ml,
            viewBuf(x_norm, @as(usize, r_off) * c.hidden * 2),
            viewBuf(moe_pick, @as(usize, r_off) * c.topk * 4),
            viewBuf(moe_wts, @as(usize, r_off) * c.topk * 4),
            viewBuf(mlp_shared, @as(usize, r_off) * c.hidden * 2),
            has_shared,
            viewBuf(out_h, @as(usize, r_off) * c.hidden * 2),
            scratch,
            take,
            c.hidden,
            c.moe_inter,
            c.topk,
        );
        r_off += take;
    }
}
