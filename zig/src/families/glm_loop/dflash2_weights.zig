//! Zero-copy safetensors mmap loader and optional GPU load-time Q8/Q4 quantization for GLM-5.4 DFlash2 drafters.
const std = @import("std");
const mtl = @import("metal");
const st = @import("core_bridge").safetensors;
const gl_cfg = @import("config.zig");
const wt = @import("weights.zig");
const cfg = @import("dflash2_config.zig");
const dk = @import("dflash2_kernels.zig");

const Ref = wt.Ref;

pub const QuantMode = enum(u8) {
    bf16 = 0,
    q8 = 1,
    q4 = 2,
};

pub fn parseQuantMode(raw: ?[]const u8) !QuantMode {
    const val = raw orelse return .bf16;
    const s = std.mem.trim(u8, val, " \t\r\n");
    if (s.len == 0 or std.mem.eql(u8, s, "bf16")) return .bf16;
    if (std.mem.eql(u8, s, "q8")) return .q8;
    if (std.mem.eql(u8, s, "q4")) return .q4;
    return error.InvalidGlmLoopDFlash2Quant;
}

pub const LinearW = struct {
    mode: QuantMode = .bf16,
    w: Ref,
    s: ?Ref = null, // half [N, K/32] for q8, half2 [N, K/32] for q4

    pub fn bf16(ref: Ref) LinearW {
        return .{ .mode = .bf16, .w = ref, .s = null };
    }
};

const Entry = struct {
    offset: usize,
    bytes: usize,
    dtype: st.DType,
    shape: [4]u32,
    rank: u8,
};

const ShardFile = struct {
    path: [:0]const u8,
    map: mtl.MappedFile,
    buffer: mtl.Buffer,
    entries: std.StringHashMapUnmanaged(Entry),
};

pub const ConvW = struct {
    base: Ref, // [2, conv, hidden] BF16
    proj: LinearW, // [dyn, hidden] BF16/Q8/Q4
};

pub const LayerW = struct {
    in_norm: Ref, // [hidden] BF16
    post_norm: Ref, // [hidden] BF16
    q_norm: Ref, // [head_dim] BF16
    k_norm: Ref, // [head_dim] BF16
    q_proj: LinearW, // [q_w, hidden]
    k_proj: LinearW, // [kv_w, hidden]
    v_proj: LinearW, // [kv_w, hidden]
    o_proj: LinearW, // [hidden, q_w]
    gate_proj: LinearW, // [inter, hidden]
    up_proj: LinearW, // [inter, hidden]
    down_proj: LinearW, // [hidden, inter]
    attn_conv: ConvW,
    mlp_conv: ConvW,
};

pub const Weights = struct {
    fc: LinearW, // [hidden, tap_count * hidden]
    hidden_norm: Ref, // [hidden] BF16
    norm: Ref, // [hidden] BF16
    hproj: LinearW, // [rank, hidden]
    pred_cb: Ref, // [vocab, rank] BF16
    succ_cb: Ref, // [vocab, rank] BF16
    layers: [cfg.max_layers]LayerW = undefined,
};

pub const QuantizedPack = struct {
    weights: Weights,
    quant_buf: mtl.Buffer,
    bf16_buf: mtl.Buffer,

    pub fn deinit(self: *QuantizedPack) void {
        self.quant_buf.deinit();
        self.bf16_buf.deinit();
    }
};

pub const Loaded = struct {
    gpa: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    config: cfg.Config,
    quant_mode: QuantMode = .bf16,
    files: std.ArrayList(ShardFile) = .empty,
    quant_buf: ?mtl.Buffer = null,
    bf16_buf: ?mtl.Buffer = null,
    inv_freq_buf: mtl.Buffer,
    weights: Weights,

    pub fn buffers(l: *const Loaded, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        for (l.files.items) |f| try out.append(a, f.buffer);
        if (l.quant_buf) |b| try out.append(a, b);
        if (l.bf16_buf) |b| try out.append(a, b);
        try out.append(a, l.inv_freq_buf);
    }

    pub fn fixedBytes(l: *const Loaded) u64 {
        var total: u64 = l.inv_freq_buf.length();
        for (l.files.items) |f| total += f.map.size;
        if (l.quant_buf) |b| total += b.length();
        if (l.bf16_buf) |b| total += b.length();
        return total;
    }

    pub fn deinit(l: *Loaded) void {
        l.inv_freq_buf.deinit();
        if (l.quant_buf) |b| b.deinit();
        if (l.bf16_buf) |b| b.deinit();
        for (l.files.items) |*f| {
            f.buffer.deinit();
            f.map.deinit();
        }
        l.files.deinit(l.gpa);
        l.arena.deinit();
    }
};

fn align256(v: usize) usize {
    return (v + 255) & ~@as(usize, 255);
}

fn parseHeader(a: std.mem.Allocator, bytes: []const u8) !std.StringHashMapUnmanaged(Entry) {
    if (bytes.len < 8) return error.BadSafetensors;
    const hlen = try st.headerSize(std.mem.readInt(u64, bytes[0..8], .little), bytes.len);
    const data = 8 + hlen;
    if (data % 8 != 0) return error.MisalignedShard;
    var hdr = try st.parseHeader(a, bytes[8..data], bytes.len - data);
    defer hdr.deinit(a);
    var out: std.StringHashMapUnmanaged(Entry) = .empty;
    for (hdr.keys(), hdr.values()) |key, val| {
        if (val.rank > 4) return error.BadSafetensors;
        var e = Entry{
            .offset = data + val.begin,
            .bytes = val.end - val.begin,
            .dtype = val.dtype,
            .shape = .{ 1, 1, 1, 1 },
            .rank = val.rank,
        };
        for (val.shape[0..val.rank], 0..) |dim, i| {
            e.shape[i] = std.math.cast(u32, dim) orelse return error.BadSafetensors;
        }
        if (e.offset % 2 != 0) return error.MisalignedTensor;
        const slot = try out.getOrPut(a, try a.dupe(u8, key));
        if (slot.found_existing) return error.DuplicateTensor;
        slot.value_ptr.* = e;
    }
    return out;
}

fn openShardFiles(gpa: std.mem.Allocator, a: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8) !std.ArrayList(ShardFile) {
    var list: std.ArrayList(ShardFile) = .empty;
    errdefer {
        for (list.items) |*f| {
            f.buffer.deinit();
            f.map.deinit();
        }
        list.deinit(gpa);
    }

    var paths: std.ArrayList([:0]const u8) = .empty;
    defer paths.deinit(a);

    const idx_path = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
    if (std.Io.Dir.cwd().readFileAlloc(io, idx_path, a, .limited(st.index.max_bytes))) |idx_text| {
        const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, idx_text, .{});
        const wmap = try st.index.weightMap(parsed);
        var seen = std.StringHashMapUnmanaged(void){};
        for (wmap.values()) |v| {
            const gop = try seen.getOrPut(a, v.string);
            if (!gop.found_existing) try paths.append(a, try std.fs.path.joinZ(a, &.{ dir, v.string }));
        }
    } else |err| switch (err) {
        error.FileNotFound => try paths.append(a, try std.fs.path.joinZ(a, &.{ dir, "model.safetensors" })),
        else => return err,
    }

    for (paths.items) |path| {
        const map = try mtl.MappedFile.open(path);
        errdefer map.deinit();
        const entries = try parseHeader(a, map.bytes[0..map.size]);
        const buf = try device.bufferNoCopy(map.bytes.ptr, map.bytes.len, mtl.ResourceOptions.shared_untracked);
        errdefer buf.deinit();
        try list.append(gpa, .{ .path = path, .map = map, .buffer = buf, .entries = entries });
    }
    return list;
}

const Found = struct { ref: Ref, entry: Entry };

fn lookup(files: []const ShardFile, name: []const u8) ?Found {
    for (files) |f| {
        if (f.entries.get(name)) |e| {
            return .{ .ref = .{ .buf = f.buffer, .off = e.offset }, .entry = e };
        }
    }
    return null;
}

fn getBf16(files: []const ShardFile, name: []const u8, shape: []const u32) !Ref {
    const found = lookup(files, name) orelse blk: {
        var b: [192]u8 = undefined;
        const alt = try std.fmt.bufPrint(&b, "model.{s}", .{name});
        break :blk lookup(files, alt) orelse {
            std.log.err("glm_loop dflash2: missing tensor {s}", .{name});
            return error.MissingTensor;
        };
    };
    const e = found.entry;
    if (e.dtype != .bf16 or e.rank != shape.len) {
        std.log.err("glm_loop dflash2: dtype/rank mismatch for {s}", .{name});
        return error.TensorShape;
    }
    var expect_elems: usize = 1;
    for (shape, 0..) |dim, i| {
        if (e.shape[i] != dim) {
            std.log.err("glm_loop dflash2: shape mismatch for {s}", .{name});
            return error.TensorShape;
        }
        expect_elems = try std.math.mul(usize, expect_elems, dim);
    }
    const expect_bytes = try std.math.mul(usize, expect_elems, 2);
    if (e.bytes != expect_bytes) return error.TensorShape;
    return found.ref;
}

fn layerBf16(files: []const ShardFile, i: usize, suffix: []const u8, shape: []const u32) !Ref {
    var b: [160]u8 = undefined;
    const name = try std.fmt.bufPrint(&b, "layers.{d}.{s}", .{ i, suffix });
    return getBf16(files, name, shape);
}

pub fn buildInvFreqBuf(device: mtl.Device, head_dim: u32, theta: f64) !mtl.Buffer {
    const pairs = head_dim / 2;
    const buf = try device.buffer(@max(@as(usize, pairs) * 4, 256), mtl.ResourceOptions.shared);
    errdefer buf.deinit();
    const s = buf.slice(f32, pairs);
    for (0..pairs) |i| {
        const exp = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(head_dim));
        s[i] = @floatCast(1.0 / std.math.pow(f64, theta, exp));
    }
    return buf;
}

/// GPU load-time quantization of all DFlash2 linear weights (BF16 -> Q8 or Q4 + compact BF16 norms/codebooks).
pub fn quantizeWeights(
    device: mtl.Device,
    queue: mtl.Queue,
    pipes: *const dk.Pipelines,
    c: *const cfg.Config,
    src: Weights,
    mode: QuantMode,
) !QuantizedPack {
    if (mode == .bf16) return error.InvalidGlmLoopDFlash2Quant;

    const h = c.hidden;
    const tw = c.tapWidth();
    const qw = c.qWidth();
    const kvw = c.kvWidth();
    const inter = c.intermediate;
    const dyn = c.dynWidth();
    const conv_base_b: usize = 2 * @as(usize, c.conv) * h * 2;
    const cb_b: usize = @as(usize, c.vocab) * c.rank * 2;

    const Plan = struct {
        q_tot: usize = 0,
        b_tot: usize = 0,
        mode: QuantMode,

        fn addBf16(self: *@This(), bytes: usize) usize {
            const off = self.b_tot;
            self.b_tot += align256(bytes);
            return off;
        }

        fn addLin(self: *@This(), n: u32, k: u32) struct { q_off: usize, s_off: usize, quant: bool } {
            if ((k % 32) != 0) {
                return .{ .q_off = self.addBf16(@as(usize, n) * k * 2), .s_off = 0, .quant = false };
            }
            const q_bytes: usize = switch (self.mode) {
                .q8 => @as(usize, n) * k,
                .q4 => @as(usize, n) * (k / 2),
                .bf16 => unreachable,
            };
            const s_bytes: usize = switch (self.mode) {
                .q8 => @as(usize, n) * (k / 32) * 2,
                .q4 => @as(usize, n) * (k / 32) * 4,
                .bf16 => unreachable,
            };
            const q_off = self.q_tot;
            self.q_tot += align256(q_bytes);
            const s_off = self.q_tot;
            self.q_tot += align256(s_bytes);
            return .{ .q_off = q_off, .s_off = s_off, .quant = true };
        }
    };

    var pl: Plan = .{ .mode = mode };
    const fc_p = pl.addLin(h, tw);
    const hproj_p = pl.addLin(c.rank, h);
    const hnorm_off = pl.addBf16(@as(usize, h) * 2);
    const norm_off = pl.addBf16(@as(usize, h) * 2);
    const pred_off = pl.addBf16(cb_b);
    const succ_off = pl.addBf16(cb_b);

    const LayerPlan = struct {
        in_norm: usize,
        post_norm: usize,
        q_norm: usize,
        k_norm: usize,
        attn_base: usize,
        mlp_base: usize,
        q: @TypeOf(fc_p),
        k: @TypeOf(fc_p),
        v: @TypeOf(fc_p),
        o: @TypeOf(fc_p),
        gate: @TypeOf(fc_p),
        up: @TypeOf(fc_p),
        down: @TypeOf(fc_p),
        attn_proj: @TypeOf(fc_p),
        mlp_proj: @TypeOf(fc_p),
    };
    var lps: [cfg.max_layers]LayerPlan = undefined;
    for (0..c.layers) |i| {
        lps[i] = .{
            .in_norm = pl.addBf16(@as(usize, h) * 2),
            .post_norm = pl.addBf16(@as(usize, h) * 2),
            .q_norm = pl.addBf16(@as(usize, c.head_dim) * 2),
            .k_norm = pl.addBf16(@as(usize, c.head_dim) * 2),
            .attn_base = pl.addBf16(conv_base_b),
            .mlp_base = pl.addBf16(conv_base_b),
            .q = pl.addLin(qw, h),
            .k = pl.addLin(kvw, h),
            .v = pl.addLin(kvw, h),
            .o = pl.addLin(h, qw),
            .gate = pl.addLin(inter, h),
            .up = pl.addLin(inter, h),
            .down = pl.addLin(h, inter),
            .attn_proj = pl.addLin(dyn, h),
            .mlp_proj = pl.addLin(dyn, h),
        };
    }

    const quant_buf = try device.buffer(@max(pl.q_tot, 256), mtl.ResourceOptions.shared);
    errdefer quant_buf.deinit();
    const bf16_buf = try device.buffer(@max(pl.b_tot, 256), mtl.ResourceOptions.shared);
    errdefer bf16_buf.deinit();

    const copyBf16 = struct {
        fn f(dst_buf: mtl.Buffer, dst_off: usize, sref: Ref, bytes: usize) Ref {
            @memcpy(dst_buf.contents()[dst_off .. dst_off + bytes], sref.buf.contents()[sref.off .. sref.off + bytes]);
            return .{ .buf = dst_buf, .off = dst_off };
        }
    }.f;

    const encLin = struct {
        fn f(
            p: *const dk.Pipelines,
            e: mtl.ComputeEncoder,
            qbuf: mtl.Buffer,
            bbuf: mtl.Buffer,
            src_w: LinearW,
            slot: @TypeOf(fc_p),
            n: u32,
            k: u32,
            m: QuantMode,
        ) !LinearW {
            if (!slot.quant) {
                return LinearW.bf16(copyBf16(bbuf, slot.q_off, src_w.w, @as(usize, n) * k * 2));
            }
            const qref: Ref = .{ .buf = qbuf, .off = slot.q_off };
            const sref: Ref = .{ .buf = qbuf, .off = slot.s_off };
            switch (m) {
                .q8 => try p.encodeQuantQ8(e, src_w.w, qref, sref, n, k),
                .q4 => try p.encodeQuantQ4(e, src_w.w, qref, sref, n, k),
                .bf16 => unreachable,
            }
            return .{ .mode = m, .w = qref, .s = sref };
        }
    }.f;

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBufferUnretained();
    const e = cb.compute(.concurrent);
    var enc_open = true;
    errdefer if (enc_open) e.end();

    var dst: Weights = .{
        .fc = try encLin(pipes, e, quant_buf, bf16_buf, src.fc, fc_p, h, tw, mode),
        .hidden_norm = copyBf16(bf16_buf, hnorm_off, src.hidden_norm, @as(usize, h) * 2),
        .norm = copyBf16(bf16_buf, norm_off, src.norm, @as(usize, h) * 2),
        .hproj = try encLin(pipes, e, quant_buf, bf16_buf, src.hproj, hproj_p, c.rank, h, mode),
        .pred_cb = copyBf16(bf16_buf, pred_off, src.pred_cb, cb_b),
        .succ_cb = copyBf16(bf16_buf, succ_off, src.succ_cb, cb_b),
    };
    for (0..c.layers) |i| {
        const L = src.layers[i];
        const lp = lps[i];
        dst.layers[i] = .{
            .in_norm = copyBf16(bf16_buf, lp.in_norm, L.in_norm, @as(usize, h) * 2),
            .post_norm = copyBf16(bf16_buf, lp.post_norm, L.post_norm, @as(usize, h) * 2),
            .q_norm = copyBf16(bf16_buf, lp.q_norm, L.q_norm, @as(usize, c.head_dim) * 2),
            .k_norm = copyBf16(bf16_buf, lp.k_norm, L.k_norm, @as(usize, c.head_dim) * 2),
            .q_proj = try encLin(pipes, e, quant_buf, bf16_buf, L.q_proj, lp.q, qw, h, mode),
            .k_proj = try encLin(pipes, e, quant_buf, bf16_buf, L.k_proj, lp.k, kvw, h, mode),
            .v_proj = try encLin(pipes, e, quant_buf, bf16_buf, L.v_proj, lp.v, kvw, h, mode),
            .o_proj = try encLin(pipes, e, quant_buf, bf16_buf, L.o_proj, lp.o, h, qw, mode),
            .gate_proj = try encLin(pipes, e, quant_buf, bf16_buf, L.gate_proj, lp.gate, inter, h, mode),
            .up_proj = try encLin(pipes, e, quant_buf, bf16_buf, L.up_proj, lp.up, inter, h, mode),
            .down_proj = try encLin(pipes, e, quant_buf, bf16_buf, L.down_proj, lp.down, h, inter, mode),
            .attn_conv = .{
                .base = copyBf16(bf16_buf, lp.attn_base, L.attn_conv.base, conv_base_b),
                .proj = try encLin(pipes, e, quant_buf, bf16_buf, L.attn_conv.proj, lp.attn_proj, dyn, h, mode),
            },
            .mlp_conv = .{
                .base = copyBf16(bf16_buf, lp.mlp_base, L.mlp_conv.base, conv_base_b),
                .proj = try encLin(pipes, e, quant_buf, bf16_buf, L.mlp_conv.proj, lp.mlp_proj, dyn, h, mode),
            },
        };
    }

    e.end();
    enc_open = false;
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GlmLoopGpuFailed;

    return .{ .weights = dst, .quant_buf = quant_buf, .bf16_buf = bf16_buf };
}

pub fn load(
    gpa: std.mem.Allocator,
    io: std.Io,
    device: mtl.Device,
    target_cfg: *const gl_cfg.Config,
    dir: []const u8,
) !Loaded {
    return loadWithQuant(gpa, io, device, null, null, target_cfg, dir, .bf16);
}

pub fn loadWithQuant(
    gpa: std.mem.Allocator,
    io: std.Io,
    device: mtl.Device,
    queue: ?mtl.Queue,
    pipes: ?*const dk.Pipelines,
    target_cfg: *const gl_cfg.Config,
    dir: []const u8,
    quant_mode: QuantMode,
) !Loaded {
    const c = try cfg.loadFromDir(gpa, io, dir, target_cfg);
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();

    var files = try openShardFiles(gpa, a, io, device, dir);
    errdefer {
        for (files.items) |*f| {
            f.buffer.deinit();
            f.map.deinit();
        }
        files.deinit(gpa);
    }

    const fs = files.items;
    const h = c.hidden;
    const qw = c.qWidth();
    const kvw = c.kvWidth();
    const inter = c.intermediate;
    const dyn = c.dynWidth();

    var w: Weights = .{
        .fc = LinearW.bf16(try getBf16(fs, "fc.weight", &.{ h, c.tapWidth() })),
        .hidden_norm = try getBf16(fs, "hidden_norm.weight", &.{h}),
        .norm = try getBf16(fs, "norm.weight", &.{h}),
        .hproj = LinearW.bf16(try getBf16(fs, "candidate_selector.hidden_projection.weight", &.{ c.rank, h })),
        .pred_cb = try getBf16(fs, "candidate_selector.predecessor_codebook", &.{ c.vocab, c.rank }),
        .succ_cb = try getBf16(fs, "candidate_selector.successor_codebook", &.{ c.vocab, c.rank }),
    };

    for (0..c.layers) |i| {
        w.layers[i] = .{
            .in_norm = try layerBf16(fs, i, "input_layernorm.weight", &.{h}),
            .post_norm = try layerBf16(fs, i, "post_attention_layernorm.weight", &.{h}),
            .q_norm = try layerBf16(fs, i, "self_attn.q_norm.weight", &.{c.head_dim}),
            .k_norm = try layerBf16(fs, i, "self_attn.k_norm.weight", &.{c.head_dim}),
            .q_proj = LinearW.bf16(try layerBf16(fs, i, "self_attn.q_proj.weight", &.{ qw, h })),
            .k_proj = LinearW.bf16(try layerBf16(fs, i, "self_attn.k_proj.weight", &.{ kvw, h })),
            .v_proj = LinearW.bf16(try layerBf16(fs, i, "self_attn.v_proj.weight", &.{ kvw, h })),
            .o_proj = LinearW.bf16(try layerBf16(fs, i, "self_attn.o_proj.weight", &.{ h, qw })),
            .gate_proj = LinearW.bf16(try layerBf16(fs, i, "mlp.gate_proj.weight", &.{ inter, h })),
            .up_proj = LinearW.bf16(try layerBf16(fs, i, "mlp.up_proj.weight", &.{ inter, h })),
            .down_proj = LinearW.bf16(try layerBf16(fs, i, "mlp.down_proj.weight", &.{ h, inter })),
            .attn_conv = .{
                .base = try layerBf16(fs, i, "attention_conv.base_kernel", &.{ 2, c.conv, h }),
                .proj = LinearW.bf16(try layerBf16(fs, i, "attention_conv.kernel_projection.weight", &.{ dyn, h })),
            },
            .mlp_conv = .{
                .base = try layerBf16(fs, i, "mlp_conv.base_kernel", &.{ 2, c.conv, h }),
                .proj = LinearW.bf16(try layerBf16(fs, i, "mlp_conv.kernel_projection.weight", &.{ dyn, h })),
            },
        };
    }

    var quant_buf: ?mtl.Buffer = null;
    var bf16_buf: ?mtl.Buffer = null;
    errdefer if (quant_buf) |b| b.deinit();
    errdefer if (bf16_buf) |b| b.deinit();
    if (quant_mode != .bf16) {
        const q = queue orelse return error.InvalidGlmLoopDFlash2Quant;
        const p = pipes orelse return error.InvalidGlmLoopDFlash2Quant;
        const pack = try quantizeWeights(device, q, p, &c, w, quant_mode);
        w = pack.weights;
        quant_buf = pack.quant_buf;
        bf16_buf = pack.bf16_buf;
        // Release original BF16 safetensors mappings now that quantized weights are materialized.
        for (files.items) |*f| {
            f.buffer.deinit();
            f.map.deinit();
        }
        files.clearAndFree(gpa);
    }

    const inv_freq_buf = try buildInvFreqBuf(device, c.head_dim, c.theta);
    return .{
        .gpa = gpa,
        .arena = arena,
        .config = c,
        .quant_mode = quant_mode,
        .files = files,
        .quant_buf = quant_buf,
        .bf16_buf = bf16_buf,
        .inv_freq_buf = inv_freq_buf,
        .weights = w,
    };
}

test "glm_loop dflash2_weights: parseQuantMode accepts bf16, q8, q4 and refuses invalid strings" {
    const t = std.testing;
    try t.expectEqual(QuantMode.bf16, try parseQuantMode(null));
    try t.expectEqual(QuantMode.bf16, try parseQuantMode(""));
    try t.expectEqual(QuantMode.bf16, try parseQuantMode("  bf16 \n"));
    try t.expectEqual(QuantMode.q8, try parseQuantMode("q8"));
    try t.expectEqual(QuantMode.q4, try parseQuantMode("q4"));
    try t.expectError(error.InvalidGlmLoopDFlash2Quant, parseQuantMode("int2"));
}
