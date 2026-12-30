//! Resident non-expert weights, loop damp gates, vision weights, EXL3 zero-copy bindings, and ExpertCache.
const std = @import("std");
const mtl = @import("metal");
const st = @import("core_bridge").safetensors;
const cfg = @import("config.zig");
const sh = @import("shards.zig");
const ec = @import("expert_cache.zig");
const x3_gl = @import("exl3.zig");
const fq2_gl = @import("fitq2.zig");
const ep_split = @import("ep_split.zig");
const rdma = @import("rdma_moe.zig");

pub const Ref = struct {
    buf: mtl.Buffer,
    off: usize = 0,
};

pub const LinearW = struct {
    w: Ref,
    s: ?Ref = null, // non-null for MXFP8 (1x32 UE8M0)
    exl3: ?x3_gl.Matrix = null, // non-null for EXL3 trellis
    nax: ?x3_gl.NaxRepack = null, // optional K-repacked Metal 4 NAX dense view (0-ULP m8..m64)
    fitq2: ?fq2_gl.Linear = null, // non-null for FITQ 2.0 K-repacked dense view
    out_dim: u32,
    in_dim: u32,
};

pub const IndexerW = struct {
    wq_b: LinearW,
    wk: LinearW,
    k_norm_w: Ref,
    k_norm_b: Ref,
    weights_proj: Ref,
};

pub const DenseMlpW = struct {
    gate: LinearW,
    up: LinearW,
    down: LinearW,
};

pub const MoeMlpW = struct {
    router_w: Ref,
    router_bias: Ref, // F32 [experts]
    shared: ?DenseMlpW = null,
};

pub const MlpW = union(enum) {
    dense: DenseMlpW,
    moe: MoeMlpW,
};

pub const LayerW = struct {
    in_norm: Ref,
    post_norm: Ref,
    q_a: LinearW,
    q_a_norm: Ref,
    q_b: LinearW,
    kv_a: LinearW,
    kv_a_norm: Ref,
    kv_b: LinearW,
    o_proj: LinearW,
    indexer: ?IndexerW = null,
    mlp: MlpW,
};

pub const MtpW = struct {
    enorm: Ref,
    hnorm: Ref,
    eh_proj: LinearW,
    shared_head_norm: Ref,
    layer: LayerW,
};

pub const LoopGateW = struct {
    weight: Ref, // BF16 [1, hidden]
    bias: Ref, // BF16 [1]
};

pub const VisBlockW = struct {
    norm1: Ref,
    norm2: Ref,
    qkv_w: Ref,
    qkv_b: Ref,
    proj_w: Ref,
    proj_b: Ref,
    q_norm: Ref,
    k_norm: Ref,
    gate_w: Ref,
    gate_b: Ref,
    up_w: Ref,
    up_b: Ref,
    down_w: Ref,
    down_b: Ref,
};

pub const VisionW = struct {
    vc: cfg.VisionConfig,
    buf: mtl.Buffer,
    patch_w: Ref,
    patch_b: Ref,
    blocks: []VisBlockW,
    post_norm: Ref,
    down_w: Ref,
    down_b: Ref,
    merger_proj: Ref,
    merger_norm_w: Ref,
    merger_norm_b: Ref,
    merger_gate: Ref,
    merger_up: Ref,
    merger_down: Ref,

    pub fn deinit(self: *VisionW, gpa: std.mem.Allocator) void {
        gpa.free(self.blocks);
        self.buf.deinit();
    }
};

const Arena = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    slabs: std.ArrayListUnmanaged(mtl.Buffer) = .empty,
    cur_off: usize = 0,
    cur_cap: usize = 0,
    total_bytes: u64 = 0,

    const align_bytes: usize = 256;
    const default_slab_bytes: usize = 1 << 30; // 1 GiB slabs, well under any maxBufferLength

    fn alignUp(v: usize) usize {
        return (v + align_bytes - 1) & ~(align_bytes - 1);
    }

    fn allocRef(self: *Arena, byte_len: usize) !Ref {
        const need = alignUp(@max(byte_len, 16));
        if (self.slabs.items.len == 0 or self.cur_off + need > self.cur_cap) {
            const cap = @max(default_slab_bytes, need);
            const buf = try self.device.buffer(cap, mtl.ResourceOptions.shared);
            errdefer buf.deinit();
            try self.slabs.append(self.gpa, buf);
            self.cur_off = 0;
            self.cur_cap = cap;
            self.total_bytes += cap;
        }
        const ref: Ref = .{ .buf = self.slabs.items[self.slabs.items.len - 1], .off = self.cur_off };
        self.cur_off += need;
        return ref;
    }

    fn loadRaw(self: *Arena, shards: *const sh.Shards, loc: sh.TensorLoc) !Ref {
        const len: usize = @intCast(loc.byte_len);
        const ref = try self.allocRef(len);
        try shards.readExact(loc, ref.buf.contents()[ref.off .. ref.off + len]);
        return ref;
    }

    fn loadAsF32(self: *Arena, shards: *const sh.Shards, loc: sh.TensorLoc, count: usize) !Ref {
        const ref = try self.allocRef(count * 4);
        const dst = @as([*]f32, @ptrCast(@alignCast(ref.buf.contents() + ref.off)))[0..count];
        if (loc.dtype == .f32) {
            try shards.readExact(loc, std.mem.sliceAsBytes(dst));
            return ref;
        }
        if (loc.dtype == .bf16) {
            const tmp = try self.gpa.alloc(u16, count);
            defer self.gpa.free(tmp);
            try shards.readExact(loc, std.mem.sliceAsBytes(tmp));
            for (tmp, 0..) |b, i| dst[i] = @bitCast(@as(u32, b) << 16);
            return ref;
        }
        return error.TensorShape;
    }

    fn deinit(self: *Arena) void {
        for (self.slabs.items) |b| b.deinit();
        self.slabs.deinit(self.gpa);
    }
};

fn loadLinear(
    arena: *Arena,
    shards: *sh.Shards,
    quant: cfg.QuantKind,
    base_name: []const u8,
    out_dim: u32,
    in_dim: u32,
) !LinearW {
    var wb: [256]u8 = undefined;
    const wn = try std.fmt.bufPrint(&wb, "{s}.weight", .{base_name});
    if (quant == .exl3) {
        if (try x3_gl.bindLinear(arena.device, shards, base_name, out_dim, in_dim)) |xm| {
            return .{
                .w = .{ .buf = xm.trellis.buffer, .off = xm.trellis.offset },
                .s = null,
                .exl3 = xm,
                .out_dim = out_dim,
                .in_dim = in_dim,
            };
        }
        const wloc = try shards.get(wn, .bf16, &.{ out_dim, in_dim });
        return .{ .w = try arena.loadRaw(shards, wloc), .s = null, .exl3 = null, .out_dim = out_dim, .in_dim = in_dim };
    }
    if (quant == .mxfp8) {
        var sb: [256]u8 = undefined;
        const sn = try std.fmt.bufPrint(&sb, "{s}.weight_scale_inv", .{base_name});
        const wloc = try shards.get(wn, .f8_e4m3, &.{ out_dim, in_dim });
        const sloc = try shards.get(sn, .u8, &.{ out_dim, in_dim / 32 });
        return .{
            .w = try arena.loadRaw(shards, wloc),
            .s = try arena.loadRaw(shards, sloc),
            .out_dim = out_dim,
            .in_dim = in_dim,
        };
    }
    const wloc = try shards.get(wn, .bf16, &.{ out_dim, in_dim });
    return .{
        .w = try arena.loadRaw(shards, wloc),
        .s = null,
        .out_dim = out_dim,
        .in_dim = in_dim,
    };
}

fn loadBf16(arena: *Arena, shards: *const sh.Shards, name: []const u8, shape: []const u32) !Ref {
    const loc = try shards.get(name, .bf16, shape);
    return try arena.loadRaw(shards, loc);
}

pub fn loadVision(gpa: std.mem.Allocator, device: mtl.Device, shards: *const sh.Shards, vc: cfg.VisionConfig) !VisionW {
    var total: usize = 0;
    const addAligned = struct {
        fn f(cur: *usize, bytes: usize) usize {
            const off = cur.*;
            cur.* += (bytes + 255) & ~@as(usize, 255);
            return off;
        }
    }.f;
    const pw_loc = try shards.get("model.visual.patch_embed.proj.weight", .bf16, &.{
        vc.hidden_size, vc.in_channels, vc.temporal_patch_size, vc.patch_size, vc.patch_size,
    });
    const pb_loc = try shards.get("model.visual.patch_embed.proj.bias", .bf16, &.{vc.hidden_size});
    const pn_loc = try shards.get("model.visual.post_layernorm.weight", .bf16, &.{vc.hidden_size});
    const dw_loc = try shards.get("model.visual.downsample.weight", .bf16, &.{
        vc.out_hidden_size, vc.hidden_size, vc.spatial_merge_size, vc.spatial_merge_size,
    });
    const db_loc = try shards.get("model.visual.downsample.bias", .bf16, &.{vc.out_hidden_size});
    const mp_loc = try shards.get("model.visual.merger.proj.weight", .bf16, &.{ vc.out_hidden_size, vc.out_hidden_size });
    const mnw_loc = try shards.get("model.visual.merger.post_projection_norm.weight", .bf16, &.{vc.out_hidden_size});
    const mnb_loc = try shards.get("model.visual.merger.post_projection_norm.bias", .bf16, &.{vc.out_hidden_size});
    const mg_loc = try shards.get("model.visual.merger.gate_proj.weight", .bf16, &.{ vc.projection_intermediate_size, vc.out_hidden_size });
    const mu_loc = try shards.get("model.visual.merger.up_proj.weight", .bf16, &.{ vc.projection_intermediate_size, vc.out_hidden_size });
    const md_loc = try shards.get("model.visual.merger.down_proj.weight", .bf16, &.{ vc.out_hidden_size, vc.projection_intermediate_size });
    const BlockLocs = struct {
        n1: sh.TensorLoc,
        n2: sh.TensorLoc,
        qkv_w: sh.TensorLoc,
        qkv_b: sh.TensorLoc,
        proj_w: sh.TensorLoc,
        proj_b: sh.TensorLoc,
        qn: sh.TensorLoc,
        kn: sh.TensorLoc,
        gw: sh.TensorLoc,
        gb: sh.TensorLoc,
        uw: sh.TensorLoc,
        ub: sh.TensorLoc,
        dw: sh.TensorLoc,
        db: sh.TensorLoc,
    };
    const bl = try gpa.alloc(BlockLocs, vc.depth);
    defer gpa.free(bl);
    var nb: [160]u8 = undefined;
    for (0..vc.depth) |b| {
        const H = vc.hidden_size;
        const I = vc.intermediate_size;
        const hd = vc.headDim();
        bl[b] = .{
            .n1 = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.norm1.weight", .{b}), .bf16, &.{H}),
            .n2 = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.norm2.weight", .{b}), .bf16, &.{H}),
            .qkv_w = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.attn.qkv.weight", .{b}), .bf16, &.{ 3 * H, H }),
            .qkv_b = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.attn.qkv.bias", .{b}), .bf16, &.{3 * H}),
            .proj_w = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.attn.proj.weight", .{b}), .bf16, &.{ H, H }),
            .proj_b = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.attn.proj.bias", .{b}), .bf16, &.{H}),
            .qn = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.attn.q_norm.weight", .{b}), .bf16, &.{hd}),
            .kn = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.attn.k_norm.weight", .{b}), .bf16, &.{hd}),
            .gw = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.mlp.gate_proj.weight", .{b}), .bf16, &.{ I, H }),
            .gb = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.mlp.gate_proj.bias", .{b}), .bf16, &.{I}),
            .uw = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.mlp.up_proj.weight", .{b}), .bf16, &.{ I, H }),
            .ub = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.mlp.up_proj.bias", .{b}), .bf16, &.{I}),
            .dw = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.mlp.down_proj.weight", .{b}), .bf16, &.{ H, I }),
            .db = try shards.get(try std.fmt.bufPrint(&nb, "model.visual.blocks.{d}.mlp.down_proj.bias", .{b}), .bf16, &.{H}),
        };
    }
    const pw_off = addAligned(&total, @intCast(pw_loc.byte_len));
    const pb_off = addAligned(&total, @intCast(pb_loc.byte_len));
    const pn_off = addAligned(&total, @intCast(pn_loc.byte_len));
    const dw_off = addAligned(&total, @intCast(dw_loc.byte_len));
    const db_off = addAligned(&total, @intCast(db_loc.byte_len));
    const mp_off = addAligned(&total, @intCast(mp_loc.byte_len));
    const mnw_off = addAligned(&total, @intCast(mnw_loc.byte_len));
    const mnb_off = addAligned(&total, @intCast(mnb_loc.byte_len));
    const mg_off = addAligned(&total, @intCast(mg_loc.byte_len));
    const mu_off = addAligned(&total, @intCast(mu_loc.byte_len));
    const md_off = addAligned(&total, @intCast(md_loc.byte_len));
    const blocks = try gpa.alloc(VisBlockW, vc.depth);
    errdefer gpa.free(blocks);
    for (bl, 0..) |loc, b| {
        blocks[b] = .{
            .norm1 = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.n1.byte_len)) },
            .norm2 = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.n2.byte_len)) },
            .qkv_w = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.qkv_w.byte_len)) },
            .qkv_b = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.qkv_b.byte_len)) },
            .proj_w = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.proj_w.byte_len)) },
            .proj_b = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.proj_b.byte_len)) },
            .q_norm = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.qn.byte_len)) },
            .k_norm = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.kn.byte_len)) },
            .gate_w = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.gw.byte_len)) },
            .gate_b = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.gb.byte_len)) },
            .up_w = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.uw.byte_len)) },
            .up_b = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.ub.byte_len)) },
            .down_w = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.dw.byte_len)) },
            .down_b = .{ .buf = undefined, .off = addAligned(&total, @intCast(loc.db.byte_len)) },
        };
    }
    const buf = try device.buffer(@max(total, 256), mtl.ResourceOptions.shared);
    errdefer buf.deinit();
    const base = buf.contents();
    const rd = struct {
        fn copy(s: *const sh.Shards, l: sh.TensorLoc, dst: [*]u8, off: usize) !void {
            const len: usize = @intCast(l.byte_len);
            try s.readExact(l, dst[off .. off + len]);
        }
    }.copy;
    try rd(shards, pw_loc, base, pw_off);
    try rd(shards, pb_loc, base, pb_off);
    try rd(shards, pn_loc, base, pn_off);
    try rd(shards, dw_loc, base, dw_off);
    try rd(shards, db_loc, base, db_off);
    try rd(shards, mp_loc, base, mp_off);
    try rd(shards, mnw_loc, base, mnw_off);
    try rd(shards, mnb_loc, base, mnb_off);
    try rd(shards, mg_loc, base, mg_off);
    try rd(shards, mu_loc, base, mu_off);
    try rd(shards, md_loc, base, md_off);
    for (bl, 0..) |loc, b| {
        const dst = &blocks[b];
        inline for (.{
            .{ "norm1", "n1" },      .{ "norm2", "n2" },      .{ "qkv_w", "qkv_w" }, .{ "qkv_b", "qkv_b" },
            .{ "proj_w", "proj_w" }, .{ "proj_b", "proj_b" }, .{ "q_norm", "qn" },   .{ "k_norm", "kn" },
            .{ "gate_w", "gw" },     .{ "gate_b", "gb" },     .{ "up_w", "uw" },     .{ "up_b", "ub" },
            .{ "down_w", "dw" },     .{ "down_b", "db" },
        }) |pair| {
            @field(dst.*, pair[0]).buf = buf;
            try rd(shards, @field(loc, pair[1]), base, @field(dst.*, pair[0]).off);
        }
    }
    return .{
        .vc = vc,
        .buf = buf,
        .patch_w = .{ .buf = buf, .off = pw_off },
        .patch_b = .{ .buf = buf, .off = pb_off },
        .blocks = blocks,
        .post_norm = .{ .buf = buf, .off = pn_off },
        .down_w = .{ .buf = buf, .off = dw_off },
        .down_b = .{ .buf = buf, .off = db_off },
        .merger_proj = .{ .buf = buf, .off = mp_off },
        .merger_norm_w = .{ .buf = buf, .off = mnw_off },
        .merger_norm_b = .{ .buf = buf, .off = mnb_off },
        .merger_gate = .{ .buf = buf, .off = mg_off },
        .merger_up = .{ .buf = buf, .off = mu_off },
        .merger_down = .{ .buf = buf, .off = md_off },
    };
}

fn loadLayer(
    arena: *Arena,
    shards: *sh.Shards,
    c: cfg.Config,
    root_pfx: []const u8,
    l: u32,
    has_indexer: bool,
    is_moe: bool,
) !LayerW {
    var nb: [256]u8 = undefined;
    var bp: [256]u8 = undefined;
    const lpfx = try std.fmt.bufPrint(&nb, "{s}.layers.{d}", .{ root_pfx, l });
    const qk_dim = c.nope + c.rope;
    const kvb_out = c.heads * (c.nope + c.v_dim);
    var indexer: ?IndexerW = null;
    if (has_indexer) {
        indexer = .{
            .wq_b = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.self_attn.indexer.wq_b", .{lpfx}), c.i_heads * c.i_dim, c.q_lora),
            .wk = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.self_attn.indexer.wk", .{lpfx}), c.i_dim, c.hidden),
            .k_norm_w = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.indexer.k_norm.weight", .{lpfx}), &.{c.i_dim}),
            .k_norm_b = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.indexer.k_norm.bias", .{lpfx}), &.{c.i_dim}),
            .weights_proj = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.indexer.weights_proj.weight", .{lpfx}), &.{ c.i_heads, c.hidden }),
        };
    }
    const mlp: MlpW = if (!is_moe) .{ .dense = .{
        .gate = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.mlp.gate_proj", .{lpfx}), c.dense_inter, c.hidden),
        .up = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.mlp.up_proj", .{lpfx}), c.dense_inter, c.hidden),
        .down = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.mlp.down_proj", .{lpfx}), c.hidden, c.dense_inter),
    } } else blk: {
        const rw = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.mlp.gate.weight", .{lpfx}), &.{ c.experts, c.hidden });
        const rb_loc = shards.lookup(try std.fmt.bufPrint(&bp, "{s}.mlp.gate.e_score_correction_bias", .{lpfx})) orelse return error.MissingTensor;
        try rb_loc.expectAny(&.{c.experts});
        const rb = try arena.loadAsF32(shards, rb_loc, c.experts);
        var sh_w: ?DenseMlpW = null;
        if (c.shared_experts > 0) {
            const sinter = c.moe_inter * c.shared_experts;
            sh_w = .{
                .gate = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.mlp.shared_experts.gate_proj", .{lpfx}), sinter, c.hidden),
                .up = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.mlp.shared_experts.up_proj", .{lpfx}), sinter, c.hidden),
                .down = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.mlp.shared_experts.down_proj", .{lpfx}), c.hidden, sinter),
            };
        }
        break :blk .{ .moe = .{ .router_w = rw, .router_bias = rb, .shared = sh_w } };
    };
    return .{
        .in_norm = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.input_layernorm.weight", .{lpfx}), &.{c.hidden}),
        .post_norm = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.post_attention_layernorm.weight", .{lpfx}), &.{c.hidden}),
        .q_a = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.self_attn.q_a_proj", .{lpfx}), c.q_lora, c.hidden),
        .q_a_norm = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.q_a_layernorm.weight", .{lpfx}), &.{c.q_lora}),
        .q_b = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.self_attn.q_b_proj", .{lpfx}), c.heads * qk_dim, c.q_lora),
        .kv_a = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.self_attn.kv_a_proj_with_mqa", .{lpfx}), c.kv_lora + c.rope, c.hidden),
        .kv_a_norm = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.kv_a_layernorm.weight", .{lpfx}), &.{c.kv_lora}),
        .kv_b = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.self_attn.kv_b_proj", .{lpfx}), kvb_out, c.kv_lora),
        .o_proj = try loadLinear(arena, shards, c.quant, try std.fmt.bufPrint(&bp, "{s}.self_attn.o_proj", .{lpfx}), c.hidden, c.heads * c.v_dim),
        .indexer = indexer,
        .mlp = mlp,
    };
}

const RepackItem = struct {
    src: x3_gl.Matrix,
    dst_buf: mtl.Buffer,
    dst_off: usize,
    file_idx: u16,
};

fn flushRepackBatch(
    queue: mtl.Queue,
    nax: *const x3_gl.x3_nax.Pipelines,
    shards: *sh.Shards,
    batch: *std.ArrayListUnmanaged(RepackItem),
    shard_refs: []u32,
    keep_mapped: []const bool,
) !void {
    if (batch.items.len == 0) return;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cmd = queue.commandBufferUnretained();
    const enc = cmd.compute(.serial);
    for (batch.items) |it| {
        try nax.encodeRepack(enc, it.src, it.dst_buf, it.dst_off);
    }
    enc.end();
    cmd.commit();
    cmd.wait();
    if (cmd.failure()) |_| return error.MetalCommandFailed;
    for (batch.items) |it| {
        if (it.file_idx < shard_refs.len and shard_refs[it.file_idx] > 0) {
            shard_refs[it.file_idx] -= 1;
            if (shard_refs[it.file_idx] == 0 and !keep_mapped[it.file_idx]) {
                shards.releaseMapped(it.file_idx);
            }
        }
    }
    batch.clearRetainingCapacity();
}

fn scanLinearStream(
    shards: *const sh.Shards,
    base_name: []const u8,
    out_dim: u32,
    in_dim: u32,
    repack_dense: bool,
    keep_mapped: []bool,
    shard_refs: []u32,
    total_nax_bytes: *usize,
) !void {
    const meta = (try x3_gl.inspectLinear(shards, base_name, out_dim, in_dim)) orelse return;
    if (repack_dense and x3_gl.x3_nax.FastKind.from(meta.codebook, meta.halves) != null) {
        shard_refs[meta.trellis.file_idx] += 1;
        const rep_b = try x3_gl.x3_nax.repackedBytes(meta.k, meta.n, .{ .halves = meta.halves });
        total_nax_bytes.* += x3_gl.align256(rep_b);
    } else {
        keep_mapped[meta.trellis.file_idx] = true;
        keep_mapped[meta.su.file_idx] = true;
        keep_mapped[meta.sv.file_idx] = true;
    }
}

fn scanLayerStream(
    shards: *const sh.Shards,
    c: cfg.Config,
    root_pfx: []const u8,
    l: u32,
    has_indexer: bool,
    is_moe: bool,
    repack_dense: bool,
    keep_mapped: []bool,
    shard_refs: []u32,
    total_nax_bytes: *usize,
) !void {
    var nb: [256]u8 = undefined;
    var bp: [256]u8 = undefined;
    const lpfx = try std.fmt.bufPrint(&nb, "{s}.layers.{d}", .{ root_pfx, l });
    const qk_dim = c.nope + c.rope;
    const kvb_out = c.heads * (c.nope + c.v_dim);
    try scanLinearStream(shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.q_a_proj", .{lpfx}), c.q_lora, c.hidden, repack_dense, keep_mapped, shard_refs, total_nax_bytes);
    try scanLinearStream(shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.q_b_proj", .{lpfx}), c.heads * qk_dim, c.q_lora, repack_dense, keep_mapped, shard_refs, total_nax_bytes);
    try scanLinearStream(shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.kv_a_proj_with_mqa", .{lpfx}), c.kv_lora + c.rope, c.hidden, repack_dense, keep_mapped, shard_refs, total_nax_bytes);
    try scanLinearStream(shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.kv_b_proj", .{lpfx}), kvb_out, c.kv_lora, repack_dense, keep_mapped, shard_refs, total_nax_bytes);
    try scanLinearStream(shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.o_proj", .{lpfx}), c.hidden, c.heads * c.v_dim, repack_dense, keep_mapped, shard_refs, total_nax_bytes);
    if (has_indexer) {
        try scanLinearStream(shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.indexer.wq_b", .{lpfx}), c.i_heads * c.i_dim, c.q_lora, repack_dense, keep_mapped, shard_refs, total_nax_bytes);
        try scanLinearStream(shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.indexer.wk", .{lpfx}), c.i_dim, c.hidden, repack_dense, keep_mapped, shard_refs, total_nax_bytes);
    }
    if (!is_moe) {
        try scanLinearStream(shards, try std.fmt.bufPrint(&bp, "{s}.mlp.gate_proj", .{lpfx}), c.dense_inter, c.hidden, repack_dense, keep_mapped, shard_refs, total_nax_bytes);
        try scanLinearStream(shards, try std.fmt.bufPrint(&bp, "{s}.mlp.up_proj", .{lpfx}), c.dense_inter, c.hidden, repack_dense, keep_mapped, shard_refs, total_nax_bytes);
        try scanLinearStream(shards, try std.fmt.bufPrint(&bp, "{s}.mlp.down_proj", .{lpfx}), c.hidden, c.dense_inter, repack_dense, keep_mapped, shard_refs, total_nax_bytes);
    } else if (c.shared_experts > 0) {
        const sinter = c.moe_inter * c.shared_experts;
        try scanLinearStream(shards, try std.fmt.bufPrint(&bp, "{s}.mlp.shared_experts.gate_proj", .{lpfx}), sinter, c.hidden, repack_dense, keep_mapped, shard_refs, total_nax_bytes);
        try scanLinearStream(shards, try std.fmt.bufPrint(&bp, "{s}.mlp.shared_experts.up_proj", .{lpfx}), sinter, c.hidden, repack_dense, keep_mapped, shard_refs, total_nax_bytes);
        try scanLinearStream(shards, try std.fmt.bufPrint(&bp, "{s}.mlp.shared_experts.down_proj", .{lpfx}), c.hidden, sinter, repack_dense, keep_mapped, shard_refs, total_nax_bytes);
    }
}

fn loadLinearStream(
    gpa: std.mem.Allocator,
    arena: *Arena,
    shards: *sh.Shards,
    base_name: []const u8,
    out_dim: u32,
    in_dim: u32,
    nax_slab: ?mtl.Buffer,
    nax_cur: *usize,
    repack_dense: bool,
    batch: *std.ArrayListUnmanaged(RepackItem),
) !LinearW {
    if (try x3_gl.inspectLinear(shards, base_name, out_dim, in_dim)) |meta| {
        if (repack_dense and nax_slab != null) {
            if (x3_gl.x3_nax.FastKind.from(meta.codebook, meta.halves)) |kind| {
                const su_ref = try arena.loadRaw(shards, meta.su);
                const sv_ref = try arena.loadRaw(shards, meta.sv);
                const src_buf = try shards.ensureMapped(arena.device, meta.trellis.file_idx);
                const src_m: x3_gl.Matrix = .{
                    .trellis = .{ .buffer = src_buf, .offset = @intCast(meta.trellis.file_offset) },
                    .suh = .{ .buffer = su_ref.buf, .offset = su_ref.off },
                    .svh = .{ .buffer = sv_ref.buf, .offset = sv_ref.off },
                    .k = meta.k,
                    .n = meta.n,
                    .width = .{ .halves = meta.halves },
                    .codebook = meta.codebook,
                    .suh_format = meta.scale_fmt,
                    .svh_format = meta.scale_fmt,
                };
                try src_m.validate();
                const rep_b = try x3_gl.x3_nax.repackedBytes(meta.k, meta.n, .{ .halves = meta.halves });
                const dst_off = nax_cur.*;
                nax_cur.* += x3_gl.align256(rep_b);
                try batch.append(gpa, .{
                    .src = src_m,
                    .dst_buf = nax_slab.?,
                    .dst_off = dst_off,
                    .file_idx = meta.trellis.file_idx,
                });
                var dst_m = src_m;
                dst_m.trellis = .{ .buffer = nax_slab.?, .offset = dst_off };
                return .{
                    .w = .{ .buf = nax_slab.?, .off = dst_off },
                    .s = null,
                    .exl3 = dst_m,
                    .nax = .{ .buf = nax_slab.?, .off = dst_off, .kind = kind },
                    .out_dim = out_dim,
                    .in_dim = in_dim,
                };
            }
        }
        const xm = try x3_gl.bindFromMeta(arena.device, shards, meta, null);
        return .{
            .w = .{ .buf = xm.trellis.buffer, .off = xm.trellis.offset },
            .s = null,
            .exl3 = xm,
            .out_dim = out_dim,
            .in_dim = in_dim,
        };
    }
    var wb: [256]u8 = undefined;
    const wn = try std.fmt.bufPrint(&wb, "{s}.weight", .{base_name});
    const wloc = try shards.get(wn, .bf16, &.{ out_dim, in_dim });
    return .{ .w = try arena.loadRaw(shards, wloc), .s = null, .exl3 = null, .out_dim = out_dim, .in_dim = in_dim };
}

fn loadLayerStream(
    gpa: std.mem.Allocator,
    arena: *Arena,
    shards: *sh.Shards,
    c: cfg.Config,
    root_pfx: []const u8,
    l: u32,
    has_indexer: bool,
    is_moe: bool,
    nax_slab: ?mtl.Buffer,
    nax_cur: *usize,
    repack_dense: bool,
    batch: *std.ArrayListUnmanaged(RepackItem),
) !LayerW {
    var nb: [256]u8 = undefined;
    var bp: [256]u8 = undefined;
    const lpfx = try std.fmt.bufPrint(&nb, "{s}.layers.{d}", .{ root_pfx, l });
    const qk_dim = c.nope + c.rope;
    const kvb_out = c.heads * (c.nope + c.v_dim);
    var indexer: ?IndexerW = null;
    if (has_indexer) {
        indexer = .{
            .wq_b = try loadLinearStream(gpa, arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.indexer.wq_b", .{lpfx}), c.i_heads * c.i_dim, c.q_lora, nax_slab, nax_cur, repack_dense, batch),
            .wk = try loadLinearStream(gpa, arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.indexer.wk", .{lpfx}), c.i_dim, c.hidden, nax_slab, nax_cur, repack_dense, batch),
            .k_norm_w = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.indexer.k_norm.weight", .{lpfx}), &.{c.i_dim}),
            .k_norm_b = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.indexer.k_norm.bias", .{lpfx}), &.{c.i_dim}),
            .weights_proj = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.indexer.weights_proj.weight", .{lpfx}), &.{ c.i_heads, c.hidden }),
        };
    }
    const mlp: MlpW = if (!is_moe) .{ .dense = .{
        .gate = try loadLinearStream(gpa, arena, shards, try std.fmt.bufPrint(&bp, "{s}.mlp.gate_proj", .{lpfx}), c.dense_inter, c.hidden, nax_slab, nax_cur, repack_dense, batch),
        .up = try loadLinearStream(gpa, arena, shards, try std.fmt.bufPrint(&bp, "{s}.mlp.up_proj", .{lpfx}), c.dense_inter, c.hidden, nax_slab, nax_cur, repack_dense, batch),
        .down = try loadLinearStream(gpa, arena, shards, try std.fmt.bufPrint(&bp, "{s}.mlp.down_proj", .{lpfx}), c.hidden, c.dense_inter, nax_slab, nax_cur, repack_dense, batch),
    } } else blk: {
        const rw = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.mlp.gate.weight", .{lpfx}), &.{ c.experts, c.hidden });
        const rb_loc = shards.lookup(try std.fmt.bufPrint(&bp, "{s}.mlp.gate.e_score_correction_bias", .{lpfx})) orelse return error.MissingTensor;
        try rb_loc.expectAny(&.{c.experts});
        const rb = try arena.loadAsF32(shards, rb_loc, c.experts);
        var sh_w: ?DenseMlpW = null;
        if (c.shared_experts > 0) {
            const sinter = c.moe_inter * c.shared_experts;
            sh_w = .{
                .gate = try loadLinearStream(gpa, arena, shards, try std.fmt.bufPrint(&bp, "{s}.mlp.shared_experts.gate_proj", .{lpfx}), sinter, c.hidden, nax_slab, nax_cur, repack_dense, batch),
                .up = try loadLinearStream(gpa, arena, shards, try std.fmt.bufPrint(&bp, "{s}.mlp.shared_experts.up_proj", .{lpfx}), sinter, c.hidden, nax_slab, nax_cur, repack_dense, batch),
                .down = try loadLinearStream(gpa, arena, shards, try std.fmt.bufPrint(&bp, "{s}.mlp.shared_experts.down_proj", .{lpfx}), c.hidden, sinter, nax_slab, nax_cur, repack_dense, batch),
            };
        }
        break :blk .{ .moe = .{ .router_w = rw, .router_bias = rb, .shared = sh_w } };
    };
    return .{
        .in_norm = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.input_layernorm.weight", .{lpfx}), &.{c.hidden}),
        .post_norm = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.post_attention_layernorm.weight", .{lpfx}), &.{c.hidden}),
        .q_a = try loadLinearStream(gpa, arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.q_a_proj", .{lpfx}), c.q_lora, c.hidden, nax_slab, nax_cur, repack_dense, batch),
        .q_a_norm = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.q_a_layernorm.weight", .{lpfx}), &.{c.q_lora}),
        .q_b = try loadLinearStream(gpa, arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.q_b_proj", .{lpfx}), c.heads * qk_dim, c.q_lora, nax_slab, nax_cur, repack_dense, batch),
        .kv_a = try loadLinearStream(gpa, arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.kv_a_proj_with_mqa", .{lpfx}), c.kv_lora + c.rope, c.hidden, nax_slab, nax_cur, repack_dense, batch),
        .kv_a_norm = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.kv_a_layernorm.weight", .{lpfx}), &.{c.kv_lora}),
        .kv_b = try loadLinearStream(gpa, arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.kv_b_proj", .{lpfx}), kvb_out, c.kv_lora, nax_slab, nax_cur, repack_dense, batch),
        .o_proj = try loadLinearStream(gpa, arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.o_proj", .{lpfx}), c.hidden, c.heads * c.v_dim, nax_slab, nax_cur, repack_dense, batch),
        .indexer = indexer,
        .mlp = mlp,
    };
}

fn loadMoeLayerStream(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    shards: *sh.Shards,
    root_pfx: []const u8,
    l: u32,
    c: cfg.Config,
    use_nax: bool,
    batch: *std.ArrayListUnmanaged(RepackItem),
    ex_out: *x3_gl.Experts,
) !void {
    var pb: [256]u8 = undefined;
    const probe = try std.fmt.bufPrint(&pb, "{s}.layers.{d}.mlp.experts.0.gate_proj.trellis", .{ root_pfx, l });
    if (shards.lookup(probe) == null) {
        if (l >= c.layers) return;
        return error.MissingTensor;
    }
    const ne: usize = c.experts;
    const tbytes = 3 * ne * @sizeOf(x3_gl.Descriptor);
    const table = try device.buffer(@max(tbytes, 256), mtl.ResourceOptions.shared_untracked);
    errdefer table.deinit();
    const descs = table.slice(x3_gl.Descriptor, 3 * ne);

    if (!use_nax) {
        var no_mul1 = true;
        var all_h5_mcg = true;
        for (0..ne) |ex_us| {
            const ex: u32 = @intCast(ex_us);
            const gm = (try x3_gl.bindLinear(device, shards, try std.fmt.bufPrint(&pb, "{s}.layers.{d}.mlp.experts.{d}.gate_proj", .{ root_pfx, l, ex }), c.moe_inter, c.hidden)) orelse return error.MissingTensor;
            const um = (try x3_gl.bindLinear(device, shards, try std.fmt.bufPrint(&pb, "{s}.layers.{d}.mlp.experts.{d}.up_proj", .{ root_pfx, l, ex }), c.moe_inter, c.hidden)) orelse return error.MissingTensor;
            const dm = (try x3_gl.bindLinear(device, shards, try std.fmt.bufPrint(&pb, "{s}.layers.{d}.mlp.experts.{d}.down_proj", .{ root_pfx, l, ex }), c.hidden, c.moe_inter)) orelse return error.MissingTensor;
            if (gm.codebook == .mul1 or um.codebook == .mul1 or dm.codebook == .mul1) no_mul1 = false;
            if (gm.codebook != .mcg or gm.width.halves != 5 or um.codebook != .mcg or um.width.halves != 5 or dm.codebook != .mcg or dm.width.halves != 5) all_h5_mcg = false;
            descs[ex_us] = try x3_gl.x3.descriptor(gm);
            descs[ne + ex_us] = try x3_gl.x3.descriptor(um);
            descs[2 * ne + ex_us] = try x3_gl.x3.descriptor(dm);
        }
        ex_out.layers[l] = .{ .table = table, .count = c.experts, .no_mul1 = no_mul1, .all_h5_mcg = all_h5_mcg };
        ex_out.total_table_bytes += table.length();
        return;
    }

    const metas = try gpa.alloc(x3_gl.LinearMeta, 3 * ne);
    defer gpa.free(metas);
    var total_b: usize = 0;
    for (0..ne) |ex_us| {
        const ex: u32 = @intCast(ex_us);
        const gm = (try x3_gl.inspectLinear(shards, try std.fmt.bufPrint(&pb, "{s}.layers.{d}.mlp.experts.{d}.gate_proj", .{ root_pfx, l, ex }), c.moe_inter, c.hidden)) orelse return error.MissingTensor;
        const um = (try x3_gl.inspectLinear(shards, try std.fmt.bufPrint(&pb, "{s}.layers.{d}.mlp.experts.{d}.up_proj", .{ root_pfx, l, ex }), c.moe_inter, c.hidden)) orelse return error.MissingTensor;
        const dm = (try x3_gl.inspectLinear(shards, try std.fmt.bufPrint(&pb, "{s}.layers.{d}.mlp.experts.{d}.down_proj", .{ root_pfx, l, ex }), c.hidden, c.moe_inter)) orelse return error.MissingTensor;
        metas[ex_us] = gm;
        metas[ne + ex_us] = um;
        metas[2 * ne + ex_us] = dm;
        for ([_]x3_gl.LinearMeta{ gm, um, dm }) |m| {
            const rb = try x3_gl.x3_nax.repackedBytes(m.k, m.n, .{ .halves = m.halves });
            total_b += x3_gl.align256(rb) + x3_gl.align256(@intCast(m.su.byte_len)) + x3_gl.align256(@intCast(m.sv.byte_len));
        }
    }

    const layer_buf = try device.buffer(@max(total_b, 256), mtl.ResourceOptions.shared_untracked);
    errdefer layer_buf.deinit();
    const base_ptr = layer_buf.contents();
    var off: usize = 0;
    var gmask: u8 = 0;
    var umask: u8 = 0;
    var dmask: u8 = 0;
    for (metas, 0..) |m, idx| {
        const rb = try x3_gl.x3_nax.repackedBytes(m.k, m.n, .{ .halves = m.halves });
        const t_off = off;
        off += x3_gl.align256(rb);
        const su_off = off;
        const su_len: usize = @intCast(m.su.byte_len);
        try shards.readExact(m.su, base_ptr[su_off .. su_off + su_len]);
        off += x3_gl.align256(su_len);
        const sv_off = off;
        const sv_len: usize = @intCast(m.sv.byte_len);
        try shards.readExact(m.sv, base_ptr[sv_off .. sv_off + sv_len]);
        off += x3_gl.align256(sv_len);

        const src_buf = try shards.ensureMapped(device, m.trellis.file_idx);
        const src_m: x3_gl.Matrix = .{
            .trellis = .{ .buffer = src_buf, .offset = @intCast(m.trellis.file_offset) },
            .suh = .{ .buffer = layer_buf, .offset = su_off },
            .svh = .{ .buffer = layer_buf, .offset = sv_off },
            .k = m.k,
            .n = m.n,
            .width = .{ .halves = m.halves },
            .codebook = m.codebook,
            .suh_format = m.scale_fmt,
            .svh_format = m.scale_fmt,
        };
        try src_m.validate();
        try batch.append(gpa, .{
            .src = src_m,
            .dst_buf = layer_buf,
            .dst_off = t_off,
            .file_idx = m.trellis.file_idx,
        });
        descs[idx] = x3_gl.naxRepackedDescriptor(layer_buf, t_off, su_off, sv_off, m.k, m.halves, m.codebook, m.scale_fmt);
        const cls = x3_gl.naxMoeWidthCls(m.codebook, m.halves) orelse return error.UnsupportedExl3Width;
        const bit: u8 = @as(u8, 1) << cls;
        if (idx < ne) gmask |= bit else if (idx < 2 * ne) umask |= bit else dmask |= bit;
    }

    ex_out.layers[l] = .{
        .table = table,
        .nax_buf = layer_buf,
        .count = c.experts,
        .nax_routed = true,
        .gate_cls_mask = gmask,
        .up_cls_mask = umask,
        .down_cls_mask = dmask,
    };
    ex_out.total_table_bytes += table.length();
    ex_out.total_nax_bytes += layer_buf.length();
    ex_out.nax_layers_count += 1;
}

fn flushFitq2RepackBatch(
    queue: mtl.Queue,
    fp: *const fq2_gl.Pipes,
    shards: *sh.Shards,
    batch: *std.ArrayListUnmanaged(fq2_gl.RepackItem),
    shard_refs: []u32,
    keep_mapped: []const bool,
) !void {
    if (batch.items.len == 0) return;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cmd = queue.commandBufferUnretained();
    const enc = cmd.compute(.serial);
    for (batch.items) |it| fq2_gl.encodeRepack(fp, enc, it);
    enc.end();
    cmd.commit();
    cmd.wait();
    if (cmd.failure()) |_| return error.MetalCommandFailed;
    for (batch.items) |it| {
        if (it.file_idx < shard_refs.len and shard_refs[it.file_idx] > 0) {
            shard_refs[it.file_idx] -= 1;
            if (shard_refs[it.file_idx] == 0 and !keep_mapped[it.file_idx]) {
                shards.releaseMapped(it.file_idx);
            }
        }
    }
    batch.clearRetainingCapacity();
}

fn scanFitq2Linear(
    manifest: *const fq2_gl.Manifest,
    shards: *const sh.Shards,
    base_name: []const u8,
    out_dim: u32,
    in_dim: u32,
    shard_refs: []u32,
    total_nax_bytes: *usize,
) !void {
    var wb: [256]u8 = undefined;
    const wn = try std.fmt.bufPrint(&wb, "{s}.weight", .{base_name});
    const rec = manifest.get(wn) orelse return;
    if (rec.kind == .exact) return;
    if (rec.kind != .@"packed" and rec.kind != .plain8) return error.BadFitqManifest;
    const p_loc = shards.lookup(rec.payload_st) orelse return error.MissingTensor;
    shard_refs[p_loc.file_idx] += 1;
    const rep_b = try fq2_gl.repackedBytes(in_dim, out_dim, rec.code);
    total_nax_bytes.* += fq2_gl.align256(rep_b);
}

fn scanFitq2Layer(
    manifest: *const fq2_gl.Manifest,
    shards: *const sh.Shards,
    c: cfg.Config,
    root_pfx: []const u8,
    l: u32,
    has_indexer: bool,
    is_moe: bool,
    shard_refs: []u32,
    total_nax_bytes: *usize,
) !void {
    var nb: [256]u8 = undefined;
    var bp: [256]u8 = undefined;
    const lpfx = try std.fmt.bufPrint(&nb, "{s}.layers.{d}", .{ root_pfx, l });
    const qk_dim = c.nope + c.rope;
    const kvb_out = c.heads * (c.nope + c.v_dim);
    try scanFitq2Linear(manifest, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.q_a_proj", .{lpfx}), c.q_lora, c.hidden, shard_refs, total_nax_bytes);
    try scanFitq2Linear(manifest, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.q_b_proj", .{lpfx}), c.heads * qk_dim, c.q_lora, shard_refs, total_nax_bytes);
    try scanFitq2Linear(manifest, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.kv_a_proj_with_mqa", .{lpfx}), c.kv_lora + c.rope, c.hidden, shard_refs, total_nax_bytes);
    try scanFitq2Linear(manifest, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.kv_b_proj", .{lpfx}), kvb_out, c.kv_lora, shard_refs, total_nax_bytes);
    try scanFitq2Linear(manifest, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.o_proj", .{lpfx}), c.hidden, c.heads * c.v_dim, shard_refs, total_nax_bytes);
    if (has_indexer) {
        try scanFitq2Linear(manifest, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.indexer.wq_b", .{lpfx}), c.i_heads * c.i_dim, c.q_lora, shard_refs, total_nax_bytes);
        try scanFitq2Linear(manifest, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.indexer.wk", .{lpfx}), c.i_dim, c.hidden, shard_refs, total_nax_bytes);
    }
    if (!is_moe) {
        try scanFitq2Linear(manifest, shards, try std.fmt.bufPrint(&bp, "{s}.mlp.gate_proj", .{lpfx}), c.dense_inter, c.hidden, shard_refs, total_nax_bytes);
        try scanFitq2Linear(manifest, shards, try std.fmt.bufPrint(&bp, "{s}.mlp.up_proj", .{lpfx}), c.dense_inter, c.hidden, shard_refs, total_nax_bytes);
        try scanFitq2Linear(manifest, shards, try std.fmt.bufPrint(&bp, "{s}.mlp.down_proj", .{lpfx}), c.hidden, c.dense_inter, shard_refs, total_nax_bytes);
    } else if (c.shared_experts > 0) {
        const sinter = c.moe_inter * c.shared_experts;
        try scanFitq2Linear(manifest, shards, try std.fmt.bufPrint(&bp, "{s}.mlp.shared_experts.gate_proj", .{lpfx}), sinter, c.hidden, shard_refs, total_nax_bytes);
        try scanFitq2Linear(manifest, shards, try std.fmt.bufPrint(&bp, "{s}.mlp.shared_experts.up_proj", .{lpfx}), sinter, c.hidden, shard_refs, total_nax_bytes);
        try scanFitq2Linear(manifest, shards, try std.fmt.bufPrint(&bp, "{s}.mlp.shared_experts.down_proj", .{lpfx}), c.hidden, sinter, shard_refs, total_nax_bytes);
    }
}

fn loadFitq2Sign(
    gpa: std.mem.Allocator,
    arena: *Arena,
    shards: *const sh.Shards,
    manifest: *const fq2_gl.Manifest,
    sign_cache: *std.StringHashMapUnmanaged(Ref),
    sign_name: []const u8,
) !Ref {
    if (sign_cache.get(sign_name)) |cached| return cached;
    const srec = manifest.get(sign_name) orelse return error.MissingTensor;
    if (srec.kind != .signs) return error.BadFitqManifest;
    const loc = shards.lookup(srec.bits_st) orelse return error.MissingTensor;
    const ref = try arena.loadRaw(shards, loc);
    try sign_cache.put(gpa, sign_name, ref);
    return ref;
}

fn loadFitq2LinearStream(
    gpa: std.mem.Allocator,
    arena: *Arena,
    shards: *sh.Shards,
    manifest: *const fq2_gl.Manifest,
    sign_cache: *std.StringHashMapUnmanaged(Ref),
    base_name: []const u8,
    out_dim: u32,
    in_dim: u32,
    nax_slab: ?mtl.Buffer,
    nax_cur: *usize,
    batch: *std.ArrayListUnmanaged(fq2_gl.RepackItem),
) !LinearW {
    var wb: [256]u8 = undefined;
    const wn = try std.fmt.bufPrint(&wb, "{s}.weight", .{base_name});
    if (manifest.get(wn)) |rec| {
        if (rec.kind == .@"packed" or rec.kind == .plain8) {
            const slab = nax_slab orelse return error.UnsupportedFitq2Shape;
            const p_loc = shards.lookup(rec.payload_st) orelse return error.MissingTensor;
            const s_loc = shards.lookup(rec.s_row_st) orelse return error.MissingTensor;
            try s_loc.expect(.f32, &.{out_dim});
            const s_ref = try arena.loadRaw(shards, s_loc);
            const si_ref = if (rec.rot_in > 1)
                try loadFitq2Sign(gpa, arena, shards, manifest, sign_cache, rec.sign_in_name orelse return error.BadFitqManifest)
            else
                s_ref;
            const so_ref = if (rec.rot_out > 1)
                try arena.loadRaw(shards, shards.lookup(rec.out_signs_st) orelse return error.MissingTensor)
            else
                s_ref;

            const src_buf = try shards.ensureMapped(arena.device, p_loc.file_idx);
            const rep_b = try fq2_gl.repackedBytes(in_dim, out_dim, rec.code);
            const dst_off = nax_cur.*;
            nax_cur.* += fq2_gl.align256(rep_b);
            try batch.append(gpa, .{
                .src_buf = src_buf,
                .src_off = @intCast(p_loc.file_offset),
                .dst_buf = slab,
                .dst_off = dst_off,
                .k = in_dim,
                .n = out_dim,
                .code = rec.code,
                .file_idx = p_loc.file_idx,
            });
            return .{
                .w = .{ .buf = slab, .off = dst_off },
                .s = null,
                .fitq2 = .{
                    .w_k = .{ .buf = slab, .off = dst_off },
                    .s_row = .{ .buf = s_ref.buf, .off = s_ref.off },
                    .sign_in = .{ .buf = si_ref.buf, .off = si_ref.off },
                    .sign_out = .{ .buf = so_ref.buf, .off = so_ref.off },
                    .code = rec.code,
                    .rot_in = rec.rot_in,
                    .rot_out = rec.rot_out,
                    .unit = rec.unit,
                    .k = in_dim,
                    .n = out_dim,
                },
                .out_dim = out_dim,
                .in_dim = in_dim,
            };
        }
    }
    const wloc = try shards.get(wn, .bf16, &.{ out_dim, in_dim });
    return .{ .w = try arena.loadRaw(shards, wloc), .s = null, .fitq2 = null, .out_dim = out_dim, .in_dim = in_dim };
}

fn loadFitq2LayerStream(
    gpa: std.mem.Allocator,
    arena: *Arena,
    shards: *sh.Shards,
    manifest: *const fq2_gl.Manifest,
    sign_cache: *std.StringHashMapUnmanaged(Ref),
    c: cfg.Config,
    root_pfx: []const u8,
    l: u32,
    has_indexer: bool,
    is_moe: bool,
    nax_slab: ?mtl.Buffer,
    nax_cur: *usize,
    batch: *std.ArrayListUnmanaged(fq2_gl.RepackItem),
) !LayerW {
    var nb: [256]u8 = undefined;
    var bp: [256]u8 = undefined;
    const lpfx = try std.fmt.bufPrint(&nb, "{s}.layers.{d}", .{ root_pfx, l });
    const qk_dim = c.nope + c.rope;
    const kvb_out = c.heads * (c.nope + c.v_dim);
    var indexer: ?IndexerW = null;
    if (has_indexer) {
        indexer = .{
            .wq_b = try loadFitq2LinearStream(gpa, arena, shards, manifest, sign_cache, try std.fmt.bufPrint(&bp, "{s}.self_attn.indexer.wq_b", .{lpfx}), c.i_heads * c.i_dim, c.q_lora, nax_slab, nax_cur, batch),
            .wk = try loadFitq2LinearStream(gpa, arena, shards, manifest, sign_cache, try std.fmt.bufPrint(&bp, "{s}.self_attn.indexer.wk", .{lpfx}), c.i_dim, c.hidden, nax_slab, nax_cur, batch),
            .k_norm_w = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.indexer.k_norm.weight", .{lpfx}), &.{c.i_dim}),
            .k_norm_b = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.indexer.k_norm.bias", .{lpfx}), &.{c.i_dim}),
            .weights_proj = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.indexer.weights_proj.weight", .{lpfx}), &.{ c.i_heads, c.hidden }),
        };
    }
    const mlp: MlpW = if (!is_moe) .{ .dense = .{
        .gate = try loadFitq2LinearStream(gpa, arena, shards, manifest, sign_cache, try std.fmt.bufPrint(&bp, "{s}.mlp.gate_proj", .{lpfx}), c.dense_inter, c.hidden, nax_slab, nax_cur, batch),
        .up = try loadFitq2LinearStream(gpa, arena, shards, manifest, sign_cache, try std.fmt.bufPrint(&bp, "{s}.mlp.up_proj", .{lpfx}), c.dense_inter, c.hidden, nax_slab, nax_cur, batch),
        .down = try loadFitq2LinearStream(gpa, arena, shards, manifest, sign_cache, try std.fmt.bufPrint(&bp, "{s}.mlp.down_proj", .{lpfx}), c.hidden, c.dense_inter, nax_slab, nax_cur, batch),
    } } else blk: {
        const rw = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.mlp.gate.weight", .{lpfx}), &.{ c.experts, c.hidden });
        const rb_loc = shards.lookup(try std.fmt.bufPrint(&bp, "{s}.mlp.gate.e_score_correction_bias", .{lpfx})) orelse return error.MissingTensor;
        try rb_loc.expectAny(&.{c.experts});
        const rb = try arena.loadAsF32(shards, rb_loc, c.experts);
        var sh_w: ?DenseMlpW = null;
        if (c.shared_experts > 0) {
            const sinter = c.moe_inter * c.shared_experts;
            sh_w = .{
                .gate = try loadFitq2LinearStream(gpa, arena, shards, manifest, sign_cache, try std.fmt.bufPrint(&bp, "{s}.mlp.shared_experts.gate_proj", .{lpfx}), sinter, c.hidden, nax_slab, nax_cur, batch),
                .up = try loadFitq2LinearStream(gpa, arena, shards, manifest, sign_cache, try std.fmt.bufPrint(&bp, "{s}.mlp.shared_experts.up_proj", .{lpfx}), sinter, c.hidden, nax_slab, nax_cur, batch),
                .down = try loadFitq2LinearStream(gpa, arena, shards, manifest, sign_cache, try std.fmt.bufPrint(&bp, "{s}.mlp.shared_experts.down_proj", .{lpfx}), c.hidden, sinter, nax_slab, nax_cur, batch),
            };
        }
        break :blk .{ .moe = .{ .router_w = rw, .router_bias = rb, .shared = sh_w } };
    };
    return .{
        .in_norm = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.input_layernorm.weight", .{lpfx}), &.{c.hidden}),
        .post_norm = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.post_attention_layernorm.weight", .{lpfx}), &.{c.hidden}),
        .q_a = try loadFitq2LinearStream(gpa, arena, shards, manifest, sign_cache, try std.fmt.bufPrint(&bp, "{s}.self_attn.q_a_proj", .{lpfx}), c.q_lora, c.hidden, nax_slab, nax_cur, batch),
        .q_a_norm = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.q_a_layernorm.weight", .{lpfx}), &.{c.q_lora}),
        .q_b = try loadFitq2LinearStream(gpa, arena, shards, manifest, sign_cache, try std.fmt.bufPrint(&bp, "{s}.self_attn.q_b_proj", .{lpfx}), c.heads * qk_dim, c.q_lora, nax_slab, nax_cur, batch),
        .kv_a = try loadFitq2LinearStream(gpa, arena, shards, manifest, sign_cache, try std.fmt.bufPrint(&bp, "{s}.self_attn.kv_a_proj_with_mqa", .{lpfx}), c.kv_lora + c.rope, c.hidden, nax_slab, nax_cur, batch),
        .kv_a_norm = try loadBf16(arena, shards, try std.fmt.bufPrint(&bp, "{s}.self_attn.kv_a_layernorm.weight", .{lpfx}), &.{c.kv_lora}),
        .kv_b = try loadFitq2LinearStream(gpa, arena, shards, manifest, sign_cache, try std.fmt.bufPrint(&bp, "{s}.self_attn.kv_b_proj", .{lpfx}), kvb_out, c.kv_lora, nax_slab, nax_cur, batch),
        .o_proj = try loadFitq2LinearStream(gpa, arena, shards, manifest, sign_cache, try std.fmt.bufPrint(&bp, "{s}.self_attn.o_proj", .{lpfx}), c.hidden, c.heads * c.v_dim, nax_slab, nax_cur, batch),
        .indexer = indexer,
        .mlp = mlp,
    };
}

fn loadFitq2MoeLayerStream(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    shards: *sh.Shards,
    manifest: *const fq2_gl.Manifest,
    root_pfx: []const u8,
    l: u32,
    c: cfg.Config,
    batch: *std.ArrayListUnmanaged(fq2_gl.RepackItem),
    fe_out: *fq2_gl.Experts,
) !void {
    var pb: [256]u8 = undefined;
    const probe = try std.fmt.bufPrint(&pb, "{s}.layers.{d}.mlp.experts.0.gate_proj.weight", .{ root_pfx, l });
    if (manifest.get(probe) == null) {
        if (l >= c.layers) return;
        return error.MissingTensor;
    }
    const ne: usize = c.experts;
    const ItemSpec = struct {
        rec: fq2_gl.ManifestRec,
        p_loc: sh.TensorLoc,
        s_loc: sh.TensorLoc,
        os_loc: ?sh.TensorLoc,
        k: u32,
        n: u32,
        rep_b: usize,
    };
    const specs = try gpa.alloc(ItemSpec, 3 * ne);
    defer gpa.free(specs);

    var gu_si_name: ?[]const u8 = null;
    var dn_si_name: ?[]const u8 = null;
    var total_b: usize = 0;

    for (0..ne) |ex_us| {
        const ex: u32 = @intCast(ex_us);
        const roles = [3]struct { suffix: []const u8, k: u32, n: u32, idx: usize }{
            .{ .suffix = "gate_proj.weight", .k = c.hidden, .n = c.moe_inter, .idx = ex_us },
            .{ .suffix = "up_proj.weight", .k = c.hidden, .n = c.moe_inter, .idx = ne + ex_us },
            .{ .suffix = "down_proj.weight", .k = c.moe_inter, .n = c.hidden, .idx = 2 * ne + ex_us },
        };
        for (roles) |role| {
            const nm = try std.fmt.bufPrint(&pb, "{s}.layers.{d}.mlp.experts.{d}.{s}", .{ root_pfx, l, ex, role.suffix });
            const rec = manifest.get(nm) orelse return error.MissingTensor;
            if (rec.kind != .@"packed" and rec.kind != .plain8) return error.BadFitqManifest;
            if (rec.rot_in != 128) return error.UnsupportedFitq2Shape;
            const sname = rec.sign_in_name orelse return error.BadFitqManifest;
            if (role.idx < 2 * ne) {
                if (gu_si_name) |prev| {
                    if (!std.mem.eql(u8, prev, sname)) return error.UnsupportedFitq2Shape;
                } else gu_si_name = sname;
            } else {
                if (dn_si_name) |prev| {
                    if (!std.mem.eql(u8, prev, sname)) return error.UnsupportedFitq2Shape;
                } else dn_si_name = sname;
            }
            const p_loc = shards.lookup(rec.payload_st) orelse return error.MissingTensor;
            const s_loc = shards.lookup(rec.s_row_st) orelse return error.MissingTensor;
            try s_loc.expect(.f32, &.{role.n});
            const os_loc = if (rec.rot_out > 1) (shards.lookup(rec.out_signs_st) orelse return error.MissingTensor) else null;
            const rep_b = try fq2_gl.repackedBytes(role.k, role.n, rec.code);
            total_b += fq2_gl.align256(rep_b) + fq2_gl.align256(@intCast(s_loc.byte_len));
            if (os_loc) |ol| total_b += fq2_gl.align256(@intCast(ol.byte_len));
            specs[role.idx] = .{ .rec = rec, .p_loc = p_loc, .s_loc = s_loc, .os_loc = os_loc, .k = role.k, .n = role.n, .rep_b = rep_b };
        }
    }

    const gu_srec = manifest.get(gu_si_name orelse return error.BadFitqManifest) orelse return error.MissingTensor;
    const dn_srec = manifest.get(dn_si_name orelse return error.BadFitqManifest) orelse return error.MissingTensor;
    if (gu_srec.kind != .signs or dn_srec.kind != .signs) return error.BadFitqManifest;
    const gu_si_loc = shards.lookup(gu_srec.bits_st) orelse return error.MissingTensor;
    const dn_si_loc = shards.lookup(dn_srec.bits_st) orelse return error.MissingTensor;
    total_b += fq2_gl.align256(@intCast(gu_si_loc.byte_len)) + fq2_gl.align256(@intCast(dn_si_loc.byte_len));

    const tbytes = 3 * ne * @sizeOf(fq2_gl.Expert);
    const table = try device.buffer(@max(tbytes, 256), mtl.ResourceOptions.shared_untracked);
    errdefer table.deinit();
    const descs = table.slice(fq2_gl.Expert, 3 * ne);

    const layer_buf = try device.buffer(@max(total_b, 256), mtl.ResourceOptions.shared_untracked);
    errdefer layer_buf.deinit();
    const base_ptr = layer_buf.contents();
    var off: usize = 0;

    const gu_si_off = off;
    const gu_si_len: usize = @intCast(gu_si_loc.byte_len);
    try shards.readExact(gu_si_loc, base_ptr[gu_si_off .. gu_si_off + gu_si_len]);
    off += fq2_gl.align256(gu_si_len);

    const dn_si_off = off;
    const dn_si_len: usize = @intCast(dn_si_loc.byte_len);
    try shards.readExact(dn_si_loc, base_ptr[dn_si_off .. dn_si_off + dn_si_len]);
    off += fq2_gl.align256(dn_si_len);

    var gmask: u8 = 0;
    var umask: u8 = 0;
    var dmask: u8 = 0;
    for (specs, 0..) |sp, idx| {
        const w_off = off;
        off += fq2_gl.align256(sp.rep_b);
        const s_off = off;
        const s_len: usize = @intCast(sp.s_loc.byte_len);
        try shards.readExact(sp.s_loc, base_ptr[s_off .. s_off + s_len]);
        off += fq2_gl.align256(s_len);
        var os_off = s_off;
        if (sp.os_loc) |ol| {
            os_off = off;
            const os_len: usize = @intCast(ol.byte_len);
            try shards.readExact(ol, base_ptr[os_off .. os_off + os_len]);
            off += fq2_gl.align256(os_len);
        }
        const src_buf = try shards.ensureMapped(device, sp.p_loc.file_idx);
        try batch.append(gpa, .{
            .src_buf = src_buf,
            .src_off = @intCast(sp.p_loc.file_offset),
            .dst_buf = layer_buf,
            .dst_off = w_off,
            .k = sp.k,
            .n = sp.n,
            .code = sp.rec.code,
            .file_idx = sp.p_loc.file_idx,
        });
        descs[idx] = fq2_gl.makeExpertDesc(layer_buf, w_off, s_off, os_off, sp.k, sp.rec.code, sp.rec.rot_out, sp.rec.unit);
        const cls: u3 = if (sp.rec.code == 6) 0 else 1;
        const bit: u8 = @as(u8, 1) << cls;
        if (idx < ne) gmask |= bit else if (idx < 2 * ne) umask |= bit else dmask |= bit;
    }

    fe_out.layers[l] = .{
        .table = table,
        .nax_buf = layer_buf,
        .gu_sign_in = .{ .buf = layer_buf, .off = gu_si_off },
        .down_sign_in = .{ .buf = layer_buf, .off = dn_si_off },
        .count = c.experts,
        .gate_cls_mask = gmask,
        .up_cls_mask = umask,
        .down_cls_mask = dmask,
    };
    fe_out.total_table_bytes += table.length();
    fe_out.total_nax_bytes += layer_buf.length();
    fe_out.nax_layers_count += 1;
}

pub const Model = struct {
    gpa: std.mem.Allocator,
    c: cfg.Config,
    arena: Arena,
    embed: Ref,
    lm_head: LinearW,
    norm: Ref,
    loop_gates: [cfg.max_cycles]LoopGateW = undefined,
    layers: []LayerW,
    mtp: ?MtpW = null,
    experts: ec.ExpertCache,
    exl3_experts: ?x3_gl.Experts = null,
    fitq2_experts: ?fq2_gl.Experts = null,
    nax_slab: ?mtl.Buffer = null,
    kvb_mxfp8_buf: ?mtl.Buffer = null,
    remote_moe: ?*rdma.Client = null,
    vision: ?VisionW = null,
    inv_freq_buf: mtl.Buffer,
    axis_map_buf: mtl.Buffer,

    pub fn load(
        gpa: std.mem.Allocator,
        device: mtl.Device,
        shards: *sh.Shards,
        c: cfg.Config,
        expert_budget_bytes: u64,
        include_vision: bool,
    ) !Model {
        return loadWithRange(gpa, device, shards, c, expert_budget_bytes, include_vision, .{});
    }

    pub fn loadEpRank0(
        gpa: std.mem.Allocator,
        device: mtl.Device,
        shards: *sh.Shards,
        c: cfg.Config,
        include_vision: bool,
    ) !Model {
        return loadEx(gpa, device, shards, c, 0, include_vision, .{}, true);
    }

    pub fn loadWithRange(
        gpa: std.mem.Allocator,
        device: mtl.Device,
        shards: *sh.Shards,
        c: cfg.Config,
        expert_budget_bytes: u64,
        include_vision: bool,
        range: ec.ExpertCache.LayerRange,
    ) !Model {
        return loadEx(gpa, device, shards, c, expert_budget_bytes, include_vision, range, false);
    }

    pub fn loadExl3(
        gpa: std.mem.Allocator,
        device: mtl.Device,
        shards: *sh.Shards,
        c: cfg.Config,
        include_vision: bool,
    ) !Model {
        return loadEx(gpa, device, shards, c, 0, include_vision, .{}, false);
    }

    /// Zero-RAM-doubling streaming EXL3 loader: repacks dense/shared/lm_head and routed MoE layers on GPU
    /// layer by layer into K-contiguous Metal 4 NAX buffers and unmaps each shard as soon as repacked.
    pub fn loadExl3Streaming(
        gpa: std.mem.Allocator,
        device: mtl.Device,
        queue: mtl.Queue,
        shards: *sh.Shards,
        c: cfg.Config,
        include_vision: bool,
        xp: *const x3_gl.Pipes,
        repack_dense: bool,
        repack_moe: bool,
    ) !Model {
        if (c.quant != .exl3 or !repack_moe or !device.tensorUnits() or xp.nax == null or xp.nax_moe == null) {
            var m = try loadExl3(gpa, device, shards, c, include_vision);
            errdefer m.deinit();
            if (repack_dense and device.tensorUnits() and xp.nax != null) {
                _ = try m.repackExl3Dense(device, queue, xp);
            }
            return m;
        }
        const nax = &xp.nax.?;
        const root_pfx = if (c.multimodal) "model.language_model" else "model";
        const total_layers: usize = c.layers + c.mtp;
        const nfiles = shards.files.items.len;

        const keep_mapped = try gpa.alloc(bool, nfiles);
        defer gpa.free(keep_mapped);
        @memset(keep_mapped, false);
        const shard_refs = try gpa.alloc(u32, nfiles);
        defer gpa.free(shard_refs);
        @memset(shard_refs, 0);
        const moe_layer_nax = try gpa.alloc(bool, total_layers);
        defer gpa.free(moe_layer_nax);
        @memset(moe_layer_nax, false);

        // Pass 1 (zero mmap): count per-shard trellis refs and compute exact dense NAX slab size.
        var total_dense_nax: usize = 0;
        var nb: [256]u8 = undefined;
        try scanLinearStream(shards, "lm_head", c.vocab, c.hidden, repack_dense, keep_mapped, shard_refs, &total_dense_nax);
        for (0..c.layers) |l_us| {
            const l: u32 = @intCast(l_us);
            try scanLayerStream(shards, c, root_pfx, l, c.full_indexer.isSet(l), c.isMoe(l), repack_dense, keep_mapped, shard_refs, &total_dense_nax);
        }
        var has_mtp = false;
        if (c.mtp > 0) {
            const mtp_l = c.layers;
            const p_bf = try std.fmt.bufPrint(&nb, "{s}.layers.{d}.eh_proj.weight", .{ root_pfx, mtp_l });
            var pb_x3: [256]u8 = undefined;
            const p_x3 = try std.fmt.bufPrint(&pb_x3, "{s}.layers.{d}.eh_proj.trellis", .{ root_pfx, mtp_l });
            if (shards.lookup(p_bf) != null or shards.lookup(p_x3) != null) {
                has_mtp = true;
                var bp: [256]u8 = undefined;
                try scanLinearStream(shards, try std.fmt.bufPrint(&bp, "{s}.layers.{d}.eh_proj", .{ root_pfx, mtp_l }), c.hidden, c.hidden * 2, repack_dense, keep_mapped, shard_refs, &total_dense_nax);
                try scanLayerStream(shards, c, root_pfx, mtp_l, true, true, repack_dense, keep_mapped, shard_refs, &total_dense_nax);
            }
        }
        for (c.dense_layers..total_layers) |l_us| {
            const l: u32 = @intCast(l_us);
            const probe = try std.fmt.bufPrint(&nb, "{s}.layers.{d}.mlp.experts.0.gate_proj.trellis", .{ root_pfx, l });
            if (shards.lookup(probe) == null) {
                if (l >= c.layers) continue;
                return error.MissingTensor;
            }
            var all_ok = true;
            for (0..c.experts) |ex_us| {
                const ex: u32 = @intCast(ex_us);
                const gm = (try x3_gl.inspectLinear(shards, try std.fmt.bufPrint(&nb, "{s}.layers.{d}.mlp.experts.{d}.gate_proj", .{ root_pfx, l, ex }), c.moe_inter, c.hidden)) orelse return error.MissingTensor;
                const um = (try x3_gl.inspectLinear(shards, try std.fmt.bufPrint(&nb, "{s}.layers.{d}.mlp.experts.{d}.up_proj", .{ root_pfx, l, ex }), c.moe_inter, c.hidden)) orelse return error.MissingTensor;
                const dm = (try x3_gl.inspectLinear(shards, try std.fmt.bufPrint(&nb, "{s}.layers.{d}.mlp.experts.{d}.down_proj", .{ root_pfx, l, ex }), c.hidden, c.moe_inter)) orelse return error.MissingTensor;
                if (x3_gl.naxMoeWidthCls(gm.codebook, gm.halves) == null or
                    x3_gl.naxMoeWidthCls(um.codebook, um.halves) == null or
                    x3_gl.naxMoeWidthCls(dm.codebook, dm.halves) == null)
                {
                    all_ok = false;
                    break;
                }
            }
            moe_layer_nax[l] = all_ok;
            for (0..c.experts) |ex_us| {
                const ex: u32 = @intCast(ex_us);
                const gm = (try x3_gl.inspectLinear(shards, try std.fmt.bufPrint(&nb, "{s}.layers.{d}.mlp.experts.{d}.gate_proj", .{ root_pfx, l, ex }), c.moe_inter, c.hidden)) orelse return error.MissingTensor;
                const um = (try x3_gl.inspectLinear(shards, try std.fmt.bufPrint(&nb, "{s}.layers.{d}.mlp.experts.{d}.up_proj", .{ root_pfx, l, ex }), c.moe_inter, c.hidden)) orelse return error.MissingTensor;
                const dm = (try x3_gl.inspectLinear(shards, try std.fmt.bufPrint(&nb, "{s}.layers.{d}.mlp.experts.{d}.down_proj", .{ root_pfx, l, ex }), c.hidden, c.moe_inter)) orelse return error.MissingTensor;
                for ([_]x3_gl.LinearMeta{ gm, um, dm }) |m| {
                    if (all_ok) {
                        shard_refs[m.trellis.file_idx] += 1;
                    } else {
                        keep_mapped[m.trellis.file_idx] = true;
                        keep_mapped[m.su.file_idx] = true;
                        keep_mapped[m.sv.file_idx] = true;
                    }
                }
            }
        }

        // Pass 2: streaming load + GPU K-repack + immediate shard unmap on zero remaining refs.
        var arena: Arena = .{ .gpa = gpa, .device = device };
        errdefer arena.deinit();
        const nax_slab: ?mtl.Buffer = if (total_dense_nax > 0)
            try device.buffer(total_dense_nax, mtl.ResourceOptions.shared_untracked)
        else
            null;
        errdefer if (nax_slab) |b| b.deinit();
        var nax_cur: usize = 0;

        var batch: std.ArrayListUnmanaged(RepackItem) = .empty;
        defer batch.deinit(gpa);

        const embed = try loadBf16(&arena, shards, try std.fmt.bufPrint(&nb, "{s}.embed_tokens.weight", .{root_pfx}), &.{ c.vocab, c.hidden });
        const lm_head = try loadLinearStream(gpa, &arena, shards, "lm_head", c.vocab, c.hidden, nax_slab, &nax_cur, repack_dense, &batch);
        try flushRepackBatch(queue, nax, shards, &batch, shard_refs, keep_mapped);
        const norm = try loadBf16(&arena, shards, try std.fmt.bufPrint(&nb, "{s}.norm.weight", .{root_pfx}), &.{c.hidden});

        var loop_gates: [cfg.max_cycles]LoopGateW = undefined;
        for (0..c.loop_cycles) |r| {
            const wn_root = try std.fmt.bufPrint(&nb, "loop_region_gate_1_{d}.weight", .{r});
            const wloc = shards.lookup(wn_root) orelse
                shards.lookup(try std.fmt.bufPrint(&nb, "{s}.loop_region_gate_1_{d}.weight", .{ root_pfx, r })) orelse
                return error.MissingTensor;
            try wloc.expect(.bf16, &.{ 1, c.hidden });
            const bn_root = try std.fmt.bufPrint(&nb, "loop_region_gate_1_{d}.bias", .{r});
            const bloc = shards.lookup(bn_root) orelse
                shards.lookup(try std.fmt.bufPrint(&nb, "{s}.loop_region_gate_1_{d}.bias", .{ root_pfx, r })) orelse
                return error.MissingTensor;
            try bloc.expect(.bf16, &.{1});
            loop_gates[r] = .{
                .weight = try arena.loadRaw(shards, wloc),
                .bias = try arena.loadRaw(shards, bloc),
            };
        }

        const layers = try gpa.alloc(LayerW, c.layers);
        errdefer gpa.free(layers);
        var exl3_experts = try x3_gl.Experts.initEmpty(gpa, total_layers);
        errdefer exl3_experts.deinit();

        for (0..c.layers) |l_us| {
            const l: u32 = @intCast(l_us);
            layers[l] = try loadLayerStream(gpa, &arena, shards, c, root_pfx, l, c.full_indexer.isSet(l), c.isMoe(l), nax_slab, &nax_cur, repack_dense, &batch);
            if (c.isMoe(l)) {
                try loadMoeLayerStream(gpa, device, shards, root_pfx, l, c, moe_layer_nax[l], &batch, &exl3_experts);
            }
            try flushRepackBatch(queue, nax, shards, &batch, shard_refs, keep_mapped);
        }

        var mtp_w: ?MtpW = null;
        if (has_mtp) {
            const mtp_l = c.layers;
            var bp: [256]u8 = undefined;
            const lpfx = try std.fmt.bufPrint(&nb, "{s}.layers.{d}", .{ root_pfx, mtp_l });
            mtp_w = .{
                .enorm = try loadBf16(&arena, shards, try std.fmt.bufPrint(&bp, "{s}.enorm.weight", .{lpfx}), &.{c.hidden}),
                .hnorm = try loadBf16(&arena, shards, try std.fmt.bufPrint(&bp, "{s}.hnorm.weight", .{lpfx}), &.{c.hidden}),
                .eh_proj = try loadLinearStream(gpa, &arena, shards, try std.fmt.bufPrint(&bp, "{s}.eh_proj", .{lpfx}), c.hidden, c.hidden * 2, nax_slab, &nax_cur, repack_dense, &batch),
                .shared_head_norm = try loadBf16(&arena, shards, try std.fmt.bufPrint(&bp, "{s}.shared_head.norm.weight", .{lpfx}), &.{c.hidden}),
                .layer = try loadLayerStream(gpa, &arena, shards, c, root_pfx, mtp_l, true, true, nax_slab, &nax_cur, repack_dense, &batch),
            };
            try loadMoeLayerStream(gpa, device, shards, root_pfx, mtp_l, c, moe_layer_nax[mtp_l], &batch, &exl3_experts);
            try flushRepackBatch(queue, nax, shards, &batch, shard_refs, keep_mapped);
        }

        shards.releaseUnpinnedMapped(keep_mapped);
        exl3_experts.mapped_shards_bytes = shards.mappedBytes();

        var vis: ?VisionW = null;
        if (include_vision) if (c.vision) |vc| {
            vis = try loadVision(gpa, device, shards, vc);
        };
        errdefer if (vis) |*v| v.deinit(gpa);

        const pairs = c.rope / 2;
        const inv_buf = try device.buffer(@as(usize, pairs) * 4, mtl.ResourceOptions.shared);
        errdefer inv_buf.deinit();
        const inv_slice = inv_buf.slice(f32, pairs);
        for (0..pairs) |i| {
            const exp = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(c.rope));
            inv_slice[i] = @floatCast(1.0 / std.math.pow(f64, c.rope_theta, exp));
        }
        const axis_map = try c.buildMropeAxisMap();
        const axis_buf = try device.buffer(@as(usize, pairs) * 4, mtl.ResourceOptions.shared);
        errdefer axis_buf.deinit();
        @memcpy(axis_buf.slice(u32, pairs), axis_map[0..pairs]);

        const experts: ec.ExpertCache = .{
            .gpa = gpa,
            .c = c,
            .layout = .{ .quant = .exl3, .hidden = c.hidden, .inter = c.moe_inter, .gate_w_off = 0, .gate_s_off = 0, .up_w_off = 0, .up_s_off = 0, .down_w_off = 0, .down_s_off = 0, .slot_bytes = 0 },
            .shards = shards,
        };

        return .{
            .gpa = gpa,
            .c = c,
            .arena = arena,
            .embed = embed,
            .lm_head = lm_head,
            .norm = norm,
            .loop_gates = loop_gates,
            .layers = layers,
            .mtp = mtp_w,
            .experts = experts,
            .exl3_experts = exl3_experts,
            .nax_slab = nax_slab,
            .vision = vis,
            .inv_freq_buf = inv_buf,
            .axis_map_buf = axis_buf,
        };
    }

    /// Zero-RAM-doubling streaming FITQ 2.0 loader: repacks dense/shared/lm_head and routed MoE layers on GPU
    /// layer by layer into K-contiguous N=32 Metal 4 NAX buffers and unmaps each shard as soon as repacked.
    pub fn loadFitq2Streaming(
        gpa: std.mem.Allocator,
        io: std.Io,
        device: mtl.Device,
        queue: mtl.Queue,
        shards: *sh.Shards,
        dir: []const u8,
        c: cfg.Config,
        include_vision: bool,
        fp: *const fq2_gl.Pipes,
    ) !Model {
        var manifest = try fq2_gl.Manifest.load(gpa, io, dir);
        defer manifest.deinit();

        const root_pfx = if (c.multimodal) "model.language_model" else "model";
        const total_layers: usize = c.layers + c.mtp;
        const nfiles = shards.files.items.len;

        const keep_mapped = try gpa.alloc(bool, nfiles);
        defer gpa.free(keep_mapped);
        @memset(keep_mapped, false);
        const shard_refs = try gpa.alloc(u32, nfiles);
        defer gpa.free(shard_refs);
        @memset(shard_refs, 0);

        // Pass 1 (zero mmap): count per-shard payload refs and compute exact dense NAX slab size.
        var total_dense_nax: usize = 0;
        var nb: [256]u8 = undefined;
        try scanFitq2Linear(&manifest, shards, "lm_head", c.vocab, c.hidden, shard_refs, &total_dense_nax);
        for (0..c.layers) |l_us| {
            const l: u32 = @intCast(l_us);
            try scanFitq2Layer(&manifest, shards, c, root_pfx, l, c.full_indexer.isSet(l), c.isMoe(l), shard_refs, &total_dense_nax);
        }
        var has_mtp = false;
        if (c.mtp > 0) {
            const mtp_l = c.layers;
            const p_wt = try std.fmt.bufPrint(&nb, "{s}.layers.{d}.eh_proj.weight", .{ root_pfx, mtp_l });
            if (manifest.get(p_wt) != null or shards.lookup(p_wt) != null) {
                has_mtp = true;
                var bp: [256]u8 = undefined;
                try scanFitq2Linear(&manifest, shards, try std.fmt.bufPrint(&bp, "{s}.layers.{d}.eh_proj", .{ root_pfx, mtp_l }), c.hidden, c.hidden * 2, shard_refs, &total_dense_nax);
                try scanFitq2Layer(&manifest, shards, c, root_pfx, mtp_l, true, true, shard_refs, &total_dense_nax);
            }
        }
        for (c.dense_layers..total_layers) |l_us| {
            const l: u32 = @intCast(l_us);
            const probe = try std.fmt.bufPrint(&nb, "{s}.layers.{d}.mlp.experts.0.gate_proj.weight", .{ root_pfx, l });
            if (manifest.get(probe) == null) {
                if (l >= c.layers) continue;
                return error.MissingTensor;
            }
            for (0..c.experts) |ex_us| {
                const ex: u32 = @intCast(ex_us);
                for ([_][]const u8{ "gate_proj.weight", "up_proj.weight", "down_proj.weight" }) |suf| {
                    const nm = try std.fmt.bufPrint(&nb, "{s}.layers.{d}.mlp.experts.{d}.{s}", .{ root_pfx, l, ex, suf });
                    const rec = manifest.get(nm) orelse return error.MissingTensor;
                    const p_loc = shards.lookup(rec.payload_st) orelse return error.MissingTensor;
                    shard_refs[p_loc.file_idx] += 1;
                }
            }
        }

        // Pass 2: streaming load + GPU K-repack + immediate shard unmap on zero remaining refs.
        var arena: Arena = .{ .gpa = gpa, .device = device };
        errdefer arena.deinit();
        const nax_slab: ?mtl.Buffer = if (total_dense_nax > 0)
            try device.buffer(total_dense_nax, mtl.ResourceOptions.shared_untracked)
        else
            null;
        errdefer if (nax_slab) |b| b.deinit();
        var nax_cur: usize = 0;

        var sign_cache: std.StringHashMapUnmanaged(Ref) = .empty;
        defer sign_cache.deinit(gpa);
        var batch: std.ArrayListUnmanaged(fq2_gl.RepackItem) = .empty;
        defer batch.deinit(gpa);

        const embed = try loadBf16(&arena, shards, try std.fmt.bufPrint(&nb, "{s}.embed_tokens.weight", .{root_pfx}), &.{ c.vocab, c.hidden });
        const lm_head = try loadFitq2LinearStream(gpa, &arena, shards, &manifest, &sign_cache, "lm_head", c.vocab, c.hidden, nax_slab, &nax_cur, &batch);
        try flushFitq2RepackBatch(queue, fp, shards, &batch, shard_refs, keep_mapped);
        const norm = try loadBf16(&arena, shards, try std.fmt.bufPrint(&nb, "{s}.norm.weight", .{root_pfx}), &.{c.hidden});

        var loop_gates: [cfg.max_cycles]LoopGateW = undefined;
        for (0..c.loop_cycles) |r| {
            const wn_root = try std.fmt.bufPrint(&nb, "loop_region_gate_1_{d}.weight", .{r});
            const wloc = shards.lookup(wn_root) orelse
                shards.lookup(try std.fmt.bufPrint(&nb, "{s}.loop_region_gate_1_{d}.weight", .{ root_pfx, r })) orelse
                return error.MissingTensor;
            try wloc.expect(.bf16, &.{ 1, c.hidden });
            const bn_root = try std.fmt.bufPrint(&nb, "loop_region_gate_1_{d}.bias", .{r});
            const bloc = shards.lookup(bn_root) orelse
                shards.lookup(try std.fmt.bufPrint(&nb, "{s}.loop_region_gate_1_{d}.bias", .{ root_pfx, r })) orelse
                return error.MissingTensor;
            try bloc.expect(.bf16, &.{1});
            loop_gates[r] = .{
                .weight = try arena.loadRaw(shards, wloc),
                .bias = try arena.loadRaw(shards, bloc),
            };
        }

        const layers = try gpa.alloc(LayerW, c.layers);
        errdefer gpa.free(layers);
        var fitq2_experts = try fq2_gl.Experts.initEmpty(gpa, total_layers);
        errdefer fitq2_experts.deinit();

        for (0..c.layers) |l_us| {
            const l: u32 = @intCast(l_us);
            layers[l] = try loadFitq2LayerStream(gpa, &arena, shards, &manifest, &sign_cache, c, root_pfx, l, c.full_indexer.isSet(l), c.isMoe(l), nax_slab, &nax_cur, &batch);
            if (c.isMoe(l)) {
                try loadFitq2MoeLayerStream(gpa, device, shards, &manifest, root_pfx, l, c, &batch, &fitq2_experts);
            }
            try flushFitq2RepackBatch(queue, fp, shards, &batch, shard_refs, keep_mapped);
        }

        var mtp_w: ?MtpW = null;
        if (has_mtp) {
            const mtp_l = c.layers;
            var bp: [256]u8 = undefined;
            const lpfx = try std.fmt.bufPrint(&nb, "{s}.layers.{d}", .{ root_pfx, mtp_l });
            mtp_w = .{
                .enorm = try loadBf16(&arena, shards, try std.fmt.bufPrint(&bp, "{s}.enorm.weight", .{lpfx}), &.{c.hidden}),
                .hnorm = try loadBf16(&arena, shards, try std.fmt.bufPrint(&bp, "{s}.hnorm.weight", .{lpfx}), &.{c.hidden}),
                .eh_proj = try loadFitq2LinearStream(gpa, &arena, shards, &manifest, &sign_cache, try std.fmt.bufPrint(&bp, "{s}.eh_proj", .{lpfx}), c.hidden, c.hidden * 2, nax_slab, &nax_cur, &batch),
                .shared_head_norm = try loadBf16(&arena, shards, try std.fmt.bufPrint(&bp, "{s}.shared_head.norm.weight", .{lpfx}), &.{c.hidden}),
                .layer = try loadFitq2LayerStream(gpa, &arena, shards, &manifest, &sign_cache, c, root_pfx, mtp_l, true, true, nax_slab, &nax_cur, &batch),
            };
            try loadFitq2MoeLayerStream(gpa, device, shards, &manifest, root_pfx, mtp_l, c, &batch, &fitq2_experts);
            try flushFitq2RepackBatch(queue, fp, shards, &batch, shard_refs, keep_mapped);
        }

        shards.releaseUnpinnedMapped(keep_mapped);
        fitq2_experts.mapped_shards_bytes = shards.mappedBytes();

        var vis: ?VisionW = null;
        if (include_vision) if (c.vision) |vc| {
            vis = try loadVision(gpa, device, shards, vc);
        };
        errdefer if (vis) |*v| v.deinit(gpa);

        const pairs = c.rope / 2;
        const inv_buf = try device.buffer(@as(usize, pairs) * 4, mtl.ResourceOptions.shared);
        errdefer inv_buf.deinit();
        const inv_slice = inv_buf.slice(f32, pairs);
        for (0..pairs) |i| {
            const exp = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(c.rope));
            inv_slice[i] = @floatCast(1.0 / std.math.pow(f64, c.rope_theta, exp));
        }
        const axis_map = try c.buildMropeAxisMap();
        const axis_buf = try device.buffer(@as(usize, pairs) * 4, mtl.ResourceOptions.shared);
        errdefer axis_buf.deinit();
        @memcpy(axis_buf.slice(u32, pairs), axis_map[0..pairs]);

        const experts: ec.ExpertCache = .{
            .gpa = gpa,
            .c = c,
            .layout = .{ .quant = .fitq2, .hidden = c.hidden, .inter = c.moe_inter, .gate_w_off = 0, .gate_s_off = 0, .up_w_off = 0, .up_s_off = 0, .down_w_off = 0, .down_s_off = 0, .slot_bytes = 0 },
            .shards = shards,
        };

        return .{
            .gpa = gpa,
            .c = c,
            .arena = arena,
            .embed = embed,
            .lm_head = lm_head,
            .norm = norm,
            .loop_gates = loop_gates,
            .layers = layers,
            .mtp = mtp_w,
            .experts = experts,
            .fitq2_experts = fitq2_experts,
            .nax_slab = nax_slab,
            .vision = vis,
            .inv_freq_buf = inv_buf,
            .axis_map_buf = axis_buf,
        };
    }

    fn loadEx(
        gpa: std.mem.Allocator,
        device: mtl.Device,
        shards: *sh.Shards,
        c: cfg.Config,
        expert_budget_bytes: u64,
        include_vision: bool,
        range: ec.ExpertCache.LayerRange,
        ep_rank0: bool,
    ) !Model {
        var arena: Arena = .{ .gpa = gpa, .device = device };
        errdefer arena.deinit();

        const root_pfx = if (c.multimodal) "model.language_model" else "model";
        var nb: [256]u8 = undefined;

        const embed_name = try std.fmt.bufPrint(&nb, "{s}.embed_tokens.weight", .{root_pfx});
        const embed: Ref = if (c.quant == .exl3) blk: {
            const loc = try shards.get(embed_name, .bf16, &.{ c.vocab, c.hidden });
            const buf = try shards.ensureMapped(device, loc.file_idx);
            break :blk .{ .buf = buf, .off = @intCast(loc.file_offset) };
        } else try loadBf16(&arena, shards, embed_name, &.{ c.vocab, c.hidden });
        const lm_head = if (c.quant == .exl3)
            try loadLinear(&arena, shards, .exl3, "lm_head", c.vocab, c.hidden)
        else
            LinearW{
                .w = try loadBf16(&arena, shards, "lm_head.weight", &.{ c.vocab, c.hidden }),
                .out_dim = c.vocab,
                .in_dim = c.hidden,
            };
        const norm = try loadBf16(&arena, shards, try std.fmt.bufPrint(&nb, "{s}.norm.weight", .{root_pfx}), &.{c.hidden});

        var loop_gates: [cfg.max_cycles]LoopGateW = undefined;
        for (0..c.loop_cycles) |r| {
            const wn_root = try std.fmt.bufPrint(&nb, "loop_region_gate_1_{d}.weight", .{r});
            const wloc = shards.lookup(wn_root) orelse
                shards.lookup(try std.fmt.bufPrint(&nb, "{s}.loop_region_gate_1_{d}.weight", .{ root_pfx, r })) orelse
                return error.MissingTensor;
            try wloc.expect(.bf16, &.{ 1, c.hidden });
            const bn_root = try std.fmt.bufPrint(&nb, "loop_region_gate_1_{d}.bias", .{r});
            const bloc = shards.lookup(bn_root) orelse
                shards.lookup(try std.fmt.bufPrint(&nb, "{s}.loop_region_gate_1_{d}.bias", .{ root_pfx, r })) orelse
                return error.MissingTensor;
            try bloc.expect(.bf16, &.{1});
            loop_gates[r] = .{
                .weight = try arena.loadRaw(shards, wloc),
                .bias = try arena.loadRaw(shards, bloc),
            };
        }

        const layers = try gpa.alloc(LayerW, c.layers);
        errdefer gpa.free(layers);

        for (0..c.layers) |l_us| {
            const l: u32 = @intCast(l_us);
            layers[l] = try loadLayer(&arena, shards, c, root_pfx, l, c.full_indexer.isSet(l), c.isMoe(l));
        }

        var mtp_w: ?MtpW = null;
        if (c.mtp > 0) {
            const mtp_l = c.layers;
            const probe_bf16 = try std.fmt.bufPrint(&nb, "{s}.layers.{d}.eh_proj.weight", .{ root_pfx, mtp_l });
            var pb_x3: [256]u8 = undefined;
            const probe_x3 = try std.fmt.bufPrint(&pb_x3, "{s}.layers.{d}.eh_proj.trellis", .{ root_pfx, mtp_l });
            if (shards.lookup(probe_bf16) != null or shards.lookup(probe_x3) != null) {
                var bp: [256]u8 = undefined;
                const lpfx = try std.fmt.bufPrint(&nb, "{s}.layers.{d}", .{ root_pfx, mtp_l });
                mtp_w = .{
                    .enorm = try loadBf16(&arena, shards, try std.fmt.bufPrint(&bp, "{s}.enorm.weight", .{lpfx}), &.{c.hidden}),
                    .hnorm = try loadBf16(&arena, shards, try std.fmt.bufPrint(&bp, "{s}.hnorm.weight", .{lpfx}), &.{c.hidden}),
                    .eh_proj = try loadLinear(&arena, shards, if (c.quant == .exl3) .exl3 else .bf16, try std.fmt.bufPrint(&bp, "{s}.eh_proj", .{lpfx}), c.hidden, c.hidden * 2),
                    .shared_head_norm = try loadBf16(&arena, shards, try std.fmt.bufPrint(&bp, "{s}.shared_head.norm.weight", .{lpfx}), &.{c.hidden}),
                    .layer = try loadLayer(&arena, shards, c, root_pfx, mtp_l, true, true),
                };
            }
        }

        var vis: ?VisionW = null;
        if (include_vision) if (c.vision) |vc| {
            vis = try loadVision(gpa, device, shards, vc);
        };
        errdefer if (vis) |*v| v.deinit(gpa);

        const pairs = c.rope / 2;
        const inv_buf = try device.buffer(@as(usize, pairs) * 4, mtl.ResourceOptions.shared);
        errdefer inv_buf.deinit();
        const inv_slice = inv_buf.slice(f32, pairs);
        for (0..pairs) |i| {
            const exp = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(c.rope));
            inv_slice[i] = @floatCast(1.0 / std.math.pow(f64, c.rope_theta, exp));
        }
        const axis_map = try c.buildMropeAxisMap();
        const axis_buf = try device.buffer(@as(usize, pairs) * 4, mtl.ResourceOptions.shared);
        errdefer axis_buf.deinit();
        @memcpy(axis_buf.slice(u32, pairs), axis_map[0..pairs]);

        var exl3_experts: ?x3_gl.Experts = null;
        errdefer if (exl3_experts) |*xe| xe.deinit();
        var experts: ec.ExpertCache = undefined;
        if (c.quant == .exl3) {
            exl3_experts = try x3_gl.Experts.init(gpa, device, shards, c);
            experts = .{
                .gpa = gpa,
                .c = c,
                .layout = .{ .quant = .exl3, .hidden = c.hidden, .inter = c.moe_inter, .gate_w_off = 0, .gate_s_off = 0, .up_w_off = 0, .up_s_off = 0, .down_w_off = 0, .down_s_off = 0, .slot_bytes = 0 },
                .shards = shards,
            };
        } else {
            experts = if (ep_rank0) try ep_split.initRank0(gpa, device, shards, c) else try ec.ExpertCache.initRange(gpa, device, shards, c, expert_budget_bytes, range);
        }
        errdefer experts.deinit();

        if (experts.lru != null) shards.setNoCache(true);

        return .{
            .gpa = gpa,
            .c = c,
            .arena = arena,
            .embed = embed,
            .lm_head = lm_head,
            .norm = norm,
            .loop_gates = loop_gates,
            .layers = layers,
            .mtp = mtp_w,
            .experts = experts,
            .exl3_experts = exl3_experts,
            .vision = vis,
            .inv_freq_buf = inv_buf,
            .axis_map_buf = axis_buf,
        };
    }

    pub fn deinit(self: *Model) void {
        if (self.remote_moe) |rm| rm.deinit();
        if (self.kvb_mxfp8_buf) |b| b.deinit();
        if (self.nax_slab) |b| b.deinit();
        if (self.fitq2_experts) |*fe| fe.deinit();
        if (self.exl3_experts) |*xe| xe.deinit();
        self.experts.deinit();
        self.axis_map_buf.deinit();
        self.inv_freq_buf.deinit();
        if (self.vision) |*v| v.deinit(self.gpa);
        self.gpa.free(self.layers);
        self.arena.deinit();
    }

    pub fn repackExl3Dense(self: *Model, device: mtl.Device, queue: mtl.Queue, xp: *const x3_gl.Pipes) !u64 {
        return x3_gl.repackDenseModel(device, queue, xp, self);
    }

    /// One-shot GPU conversion of verbatim BF16 MLA/indexer projections (kv_b, kv_a, indexer.wq_b, indexer.wk)
    /// to exact OCP MXFP8 (E4M3FN + UE8M0 1x32), halving their DRAM bandwidth and resident footprint.
    pub fn quantizeKvbMxfp8(self: *Model, device: mtl.Device, queue: mtl.Queue, quant_pipe: mtl.Pipeline) !u64 {
        const MxQuantArgs = extern struct { rows: u32, K: u32, scale_cols: u32, pad0: u32 = 0 };
        var total: usize = 0;
        const addNeed = struct {
            fn f(tot: *usize, lin: LinearW) void {
                if (lin.exl3 != null or lin.fitq2 != null or lin.s != null or (lin.in_dim % 32) != 0 or (lin.out_dim % 16) != 0) return;
                tot.* += x3_gl.align256(@as(usize, lin.out_dim) * lin.in_dim);
                tot.* += x3_gl.align256(@as(usize, lin.out_dim) * (lin.in_dim / 32));
            }
        }.f;
        for (self.layers) |lw| {
            addNeed(&total, lw.kv_b);
            addNeed(&total, lw.kv_a);
            if (lw.indexer) |ix| {
                addNeed(&total, ix.wq_b);
                addNeed(&total, ix.wk);
            }
        }
        if (self.mtp) |mw| {
            addNeed(&total, mw.layer.kv_b);
            addNeed(&total, mw.layer.kv_a);
            if (mw.layer.indexer) |ix| {
                addNeed(&total, ix.wq_b);
                addNeed(&total, ix.wk);
            }
        }
        if (total == 0) return 0;

        const buf = try device.buffer(total, mtl.ResourceOptions.shared_untracked);
        errdefer buf.deinit();

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cmd = queue.commandBufferUnretained();
        const enc = cmd.compute(.concurrent);
        var cur: usize = 0;

        const Item = struct { lin: *LinearW, w_off: usize, s_off: usize };
        var items: std.ArrayListUnmanaged(Item) = .empty;
        defer items.deinit(self.gpa);

        const queueOne = struct {
            fn f(
                gpa: std.mem.Allocator,
                list: *std.ArrayListUnmanaged(Item),
                e: mtl.ComputeEncoder,
                pipe: mtl.Pipeline,
                dst_buf: mtl.Buffer,
                off: *usize,
                lin: *LinearW,
            ) !void {
                if (lin.exl3 != null or lin.fitq2 != null or lin.s != null or (lin.in_dim % 32) != 0 or (lin.out_dim % 16) != 0) return;
                const sc: u32 = lin.in_dim / 32;
                const w_off = off.*;
                off.* += x3_gl.align256(@as(usize, lin.out_dim) * lin.in_dim);
                const s_off = off.*;
                off.* += x3_gl.align256(@as(usize, lin.out_dim) * sc);
                e.setPipeline(pipe);
                e.setBuffer(lin.w.buf, lin.w.off, 0);
                e.setBuffer(dst_buf, w_off, 1);
                e.setBuffer(dst_buf, s_off, 2);
                e.setValue(MxQuantArgs{ .rows = lin.out_dim, .K = lin.in_dim, .scale_cols = sc }, 3);
                e.dispatchGroups(.{ .width = (@as(usize, sc) + 7) / 8, .height = lin.out_dim, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                try list.append(gpa, .{ .lin = lin, .w_off = w_off, .s_off = s_off });
            }
        }.f;

        for (self.layers) |*lw| {
            try queueOne(self.gpa, &items, enc, quant_pipe, buf, &cur, &lw.kv_b);
            try queueOne(self.gpa, &items, enc, quant_pipe, buf, &cur, &lw.kv_a);
            if (lw.indexer) |*ix| {
                try queueOne(self.gpa, &items, enc, quant_pipe, buf, &cur, &ix.wq_b);
                try queueOne(self.gpa, &items, enc, quant_pipe, buf, &cur, &ix.wk);
            }
        }
        if (self.mtp) |*mw| {
            try queueOne(self.gpa, &items, enc, quant_pipe, buf, &cur, &mw.layer.kv_b);
            try queueOne(self.gpa, &items, enc, quant_pipe, buf, &cur, &mw.layer.kv_a);
            if (mw.layer.indexer) |*ix| {
                try queueOne(self.gpa, &items, enc, quant_pipe, buf, &cur, &ix.wq_b);
                try queueOne(self.gpa, &items, enc, quant_pipe, buf, &cur, &ix.wk);
            }
        }
        enc.end();
        cmd.commit();
        cmd.wait();
        if (cmd.failure()) |_| return error.MetalCommandFailed;

        for (items.items) |it| {
            it.lin.w = .{ .buf = buf, .off = it.w_off };
            it.lin.s = .{ .buf = buf, .off = it.s_off };
        }
        if (self.kvb_mxfp8_buf) |old| old.deinit();
        self.kvb_mxfp8_buf = buf;
        return @intCast(cur);
    }

    pub fn residentBytes(self: *const Model) u64 {
        var tot = self.arena.total_bytes + self.experts.total_gpu_bytes;
        if (self.exl3_experts) |xe| tot += xe.total_table_bytes + xe.total_nax_bytes + self.experts.shards.mappedBytes();
        if (self.fitq2_experts) |fe| tot += fe.total_table_bytes + fe.total_nax_bytes + self.experts.shards.mappedBytes();
        if (self.nax_slab) |b| tot += b.length();
        if (self.kvb_mxfp8_buf) |b| tot += b.length();
        if (self.vision) |v| tot += v.buf.length();
        return tot;
    }

    pub fn collectResidentBuffers(self: *const Model, gpa: std.mem.Allocator, out: *std.ArrayList(mtl.Buffer)) !void {
        for (self.arena.slabs.items) |b| try out.append(gpa, b);
        if (self.nax_slab) |b| try out.append(gpa, b);
        if (self.kvb_mxfp8_buf) |b| try out.append(gpa, b);
        if (self.vision) |v| try out.append(gpa, v.buf);
        try out.append(gpa, self.inv_freq_buf);
        try out.append(gpa, self.axis_map_buf);
        if (self.experts.cross_buf) |b| try out.append(gpa, b);
        for (self.experts.slabs) |mb| if (mb) |b| try out.append(gpa, b);
        for (self.experts.pinned) |pl| if (pl.jobs_buf) |b| try out.append(gpa, b);
        if (self.exl3_experts) |xe| for (xe.layers) |ml| {
            if (ml.table) |b| try out.append(gpa, b);
            if (ml.nax_buf) |b| try out.append(gpa, b);
        };
        if (self.fitq2_experts) |fe| for (fe.layers) |ml| {
            if (ml.table) |b| try out.append(gpa, b);
            if (ml.nax_buf) |b| try out.append(gpa, b);
        };
        for (self.experts.shards.files.items) |f| if (f.buf) |b| try out.append(gpa, b);
    }
};
