//! Muse Glimmer 1.5 DFlash-2 speculative drafter (BF16 zero-copy Metal 4).
const std = @import("std");
const mtl = @import("metal");
const config = @import("config.zig");
const store = @import("store.zig");
const shards_mod = @import("shards.zig");
const kernels = @import("kernels.zig");

const Ref = store.Ref;
pub const topk_chunks: u32 = 256;
pub const topk_k: u32 = 16;

pub const DConfig = struct {
    layers: u32 = 5,
    hidden: u32 = 6656,
    intermediate: u32 = 19968,
    n_heads: u32 = 32,
    n_kv: u32 = 8,
    head_dim: u32 = 128,
    vocab: u32 = 202048,
    sliding_window: u32 = 2048,
    rms_norm_eps: f32 = 1e-5,
    rope_theta: f32 = 500000.0,
    block_size: u32 = 16,
    mask_token_id: u32 = 201818,
    conv_k: u32 = 2,
    conv_g: u32 = 16,
    sel_rank: u32 = 256,
    sel_top_k: u32 = 16,
    taps: [8]u32 = @splat(0),
    ntaps: u32 = 0,

    pub fn qDim(c: DConfig) u32 {
        return c.n_heads * c.head_dim;
    }

    pub fn kvDim(c: DConfig) u32 {
        return c.n_kv * c.head_dim;
    }

    pub fn convGroups(c: DConfig) u32 {
        return c.hidden / c.conv_g;
    }

    pub fn convDynDim(c: DConfig) u32 {
        return 2 * c.conv_k * c.convGroups();
    }

    pub fn tapIndexOf(c: DConfig, layer: usize) ?u32 {
        for (c.taps[0..c.ntaps], 0..) |t, i| {
            if (t == layer) return @intCast(i);
        }
        return null;
    }

    pub fn parse(a: std.mem.Allocator, text: []const u8) !DConfig {
        const parsed = try std.json.parseFromSlice(std.json.Value, a, text, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadDrafterConfig;
        const top = parsed.value.object;
        const arch = blk: {
            const arr = top.get("architectures") orelse break :blk "";
            if (arr == .array and arr.array.items.len > 0 and arr.array.items[0] == .string) break :blk arr.array.items[0].string;
            break :blk "";
        };
        if (!std.mem.eql(u8, arch, "DFlash2DraftModel")) return error.NotDFlash2;
        const df: ?std.json.ObjectMap = if (top.get("dflash_config")) |v| (if (v == .object) v.object else null) else null;

        var c = DConfig{
            .layers = try needU32(top, "num_hidden_layers"),
            .hidden = try needU32(top, "hidden_size"),
            .intermediate = try needU32(top, "intermediate_size"),
            .n_heads = try needU32(top, "num_attention_heads"),
            .n_kv = try needU32(top, "num_key_value_heads"),
            .head_dim = optU32(top, "head_dim") orelse 128,
            .vocab = try needU32(top, "vocab_size"),
            .sliding_window = optU32(top, "sliding_window") orelse 2048,
            .rms_norm_eps = optF32(top, "rms_norm_eps") orelse 1e-5,
            .block_size = pickU32(df, top, "block_size") orelse 16,
            .mask_token_id = pickU32(df, top, "mask_token_id") orelse return error.MissingMaskToken,
            .conv_k = pickU32(df, top, "conv_kernel_size") orelse 2,
            .conv_g = pickU32(df, top, "conv_group_size") orelse 16,
            .sel_rank = pickU32(df, top, "selector_rank") orelse 256,
            .sel_top_k = pickU32(df, top, "selector_top_k") orelse 16,
        };
        if (top.get("rope_parameters")) |rp| if (rp == .object) {
            if (optF32(rp.object, "rope_theta")) |th| c.rope_theta = th;
        };
        if (optF32(top, "rope_theta")) |th| c.rope_theta = th;

        const ids = (if (df) |d| d.get("target_layer_ids") else null) orelse top.get("target_layer_ids") orelse return error.MissingTapIds;
        if (ids != .array or ids.array.items.len == 0 or ids.array.items.len > c.taps.len) return error.BadTapIds;
        for (ids.array.items, 0..) |v, i| {
            if (v != .integer or v.integer < 0) return error.BadTapIds;
            c.taps[i] = @intCast(v.integer);
            c.ntaps += 1;
        }
        if (c.head_dim != 128 or c.sel_rank != 256 or c.sel_top_k != 16) return error.UnsupportedDrafterGeometry;
        if (c.block_size < 2 or c.block_size > 16) return error.UnsupportedDrafterBlock;
        if (c.hidden % c.conv_g != 0) return error.UnsupportedDrafterGeometry;
        return c;
    }

    pub fn loadFromDir(a: std.mem.Allocator, io: std.Io, dir: []const u8) !DConfig {
        const path = try std.fs.path.join(a, &.{ dir, "config.json" });
        defer a.free(path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(4 << 20));
        defer a.free(text);
        return parse(a, text);
    }
};

pub const DLayer = struct {
    in_norm: Ref,
    post_norm: Ref,
    q_norm: Ref,
    k_norm: Ref,
    q_proj: Ref,
    k_proj: Ref,
    v_proj: Ref,
    o_proj: Ref,
    mlp_gate: Ref,
    mlp_up: Ref,
    mlp_down: Ref,
    aconv_proj: Ref,
    aconv_base: Ref,
    mconv_proj: Ref,
    mconv_base: Ref,
};

pub const DfTapArgs = extern struct { rows: u32, hidden: u32, ntaps: u32, tap_idx: u32 };
pub const DfEmbedArgs = extern struct { hidden: u32, block: u32, anchor_tok: u32, mask_tok: u32 };
pub const DfQkRopeArgs = extern struct {
    rows: u32,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    ring_size: u32,
    ring_mask: u32,
    slot: u32,
    pos0: u32,
    mode: u32,
    eps: f32,
    theta: f32,
};
pub const DfConvArgs = extern struct { rows: u32, width: u32, block: u32, groups: u32, taps: u32 };
pub const DfAttnArgs = extern struct {
    rows: u32,
    n_heads: u32,
    n_kv: u32,
    slot: u32,
    pos0: u32,
    window: u32,
    ring_size: u32,
    ring_mask: u32,
    sm_scale: f32,
};
pub const DfTopkP1Args = extern struct { vocab: u32, rows: u32, chunks: u32, out_mult: f32, softcap: f32 };
pub const DfTopkP2Args = extern struct { rows: u32, n: u32, k: u32 };
pub const DfWalkArgs = extern struct { slots: u32, rank: u32, top: u32, vocab: u32, anchor_tok: u32 };

pub const DfQ6QuantArgs = extern struct { n: u32, k: u32 };
pub const DfQ6MatArgs = extern struct { rows: u32, n: u32, k: u32, y_stride: u32 };
pub const DfQ6QkvArgs = extern struct { rows: u32, k: u32, nq: u32, nk: u32, nv: u32 };
pub const DfQ6GuArgs = extern struct { rows: u32, k: u32, ng: u32, nu: u32 };
pub const DfQ6HeadArgs = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    chunks: u32,
    top: u32,
    out_mult: f32,
    softcap: f32,
    pad: u32 = 0,
};

pub const DfQ6Pipes = struct {
    bf16_to_f16: mtl.Pipeline,
    conv_prep_f16: mtl.Pipeline,
    swiglu_f16: mtl.Pipeline,
    rms_norm_bf16_f16: mtl.Pipeline,
    quant: mtl.Pipeline,
    mat_m16: mtl.Pipeline,
    qkv_m16: mtl.Pipeline,
    gu_m16: mtl.Pipeline,
    head_topk_m16: mtl.Pipeline,
    q4_quant: mtl.Pipeline,
    q4_mat_m16: mtl.Pipeline,
    q4_qkv_m16: mtl.Pipeline,
    q4_gu_m16: mtl.Pipeline,

    pub fn init(dev: mtl.Device, lib: mtl.Library) !DfQ6Pipes {
        const bf16_to_f16 = try mtl.Pipeline.init(dev, lib, "mg_df_bf16_to_f16", false);
        errdefer bf16_to_f16.deinit();
        const conv_prep_f16 = try mtl.Pipeline.init(dev, lib, "mg_df_conv_prep_f16", false);
        errdefer conv_prep_f16.deinit();
        const swiglu_f16 = try mtl.Pipeline.init(dev, lib, "mg_df_swiglu_f16", false);
        errdefer swiglu_f16.deinit();
        const rms_norm_bf16_f16 = try mtl.Pipeline.init(dev, lib, "mg_df_rms_norm_bf16_f16", false);
        errdefer rms_norm_bf16_f16.deinit();
        const quant = try mtl.Pipeline.init(dev, lib, "mg_df_quant_q6_nax", false);
        errdefer quant.deinit();
        const mat_m16 = try mtl.Pipeline.init(dev, lib, "mg_df_q6_nax_m16", false);
        errdefer mat_m16.deinit();
        const qkv_m16 = try mtl.Pipeline.init(dev, lib, "mg_df_q6_nax_qkv_m16", false);
        errdefer qkv_m16.deinit();
        const gu_m16 = try mtl.Pipeline.init(dev, lib, "mg_df_q6_nax_gu_m16", false);
        errdefer gu_m16.deinit();
        const head_topk_m16 = try mtl.Pipeline.init(dev, lib, "mg_df_q6_nax_head_topk_m16", false);
        errdefer head_topk_m16.deinit();
        const q4_quant = try mtl.Pipeline.init(dev, lib, "mg_df_quant_q4_nax", false);
        errdefer q4_quant.deinit();
        const q4_mat_m16 = try mtl.Pipeline.init(dev, lib, "mg_df_q4_nax_m16", false);
        errdefer q4_mat_m16.deinit();
        const q4_qkv_m16 = try mtl.Pipeline.init(dev, lib, "mg_df_q4_nax_qkv_m16", false);
        errdefer q4_qkv_m16.deinit();
        const q4_gu_m16 = try mtl.Pipeline.init(dev, lib, "mg_df_q4_nax_gu_m16", false);
        return .{
            .bf16_to_f16 = bf16_to_f16,
            .conv_prep_f16 = conv_prep_f16,
            .swiglu_f16 = swiglu_f16,
            .rms_norm_bf16_f16 = rms_norm_bf16_f16,
            .quant = quant,
            .mat_m16 = mat_m16,
            .qkv_m16 = qkv_m16,
            .gu_m16 = gu_m16,
            .head_topk_m16 = head_topk_m16,
            .q4_quant = q4_quant,
            .q4_mat_m16 = q4_mat_m16,
            .q4_qkv_m16 = q4_qkv_m16,
            .q4_gu_m16 = q4_gu_m16,
        };
    }

    pub fn deinit(p: *DfQ6Pipes) void {
        p.q4_gu_m16.deinit();
        p.q4_qkv_m16.deinit();
        p.q4_mat_m16.deinit();
        p.q4_quant.deinit();
        p.head_topk_m16.deinit();
        p.gu_m16.deinit();
        p.qkv_m16.deinit();
        p.mat_m16.deinit();
        p.quant.deinit();
        p.rms_norm_bf16_f16.deinit();
        p.swiglu_f16.deinit();
        p.conv_prep_f16.deinit();
        p.bf16_to_f16.deinit();
    }
};

pub const Q4Mat = struct {
    wlo: mtl.Buffer,
    sc: mtl.Buffer,
    mn: mtl.Buffer,
    n: u32,
    k: u32,

    pub fn alloc(dev: mtl.Device, n: u32, k: u32) !Q4Mat {
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const n_tiles: usize = (n + 31) / 32;
        const k_groups: usize = k / 64;
        const tiles: usize = n_tiles * k_groups;
        const wlo = try dev.buffer(tiles * 64 * 16, opts);
        errdefer wlo.deinit();
        const sc = try dev.buffer(tiles * 8 * 8, opts);
        errdefer sc.deinit();
        const mn = try dev.buffer(tiles * 8 * 8, opts);
        return .{ .wlo = wlo, .sc = sc, .mn = mn, .n = n, .k = k };
    }

    pub fn deinit(m: *Q4Mat) void {
        m.mn.deinit();
        m.sc.deinit();
        m.wlo.deinit();
    }

    pub fn appendBuffers(m: *const Q4Mat, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        try out.appendSlice(a, &.{ m.wlo, m.sc, m.mn });
    }
};

pub const Q4Layer = struct {
    q: Q4Mat,
    k: Q4Mat,
    v: Q4Mat,
    o: Q4Mat,
    gate: Q4Mat,
    up: Q4Mat,
    down: Q4Mat,

    pub fn deinit(l: *Q4Layer) void {
        l.down.deinit();
        l.up.deinit();
        l.gate.deinit();
        l.o.deinit();
        l.v.deinit();
        l.k.deinit();
        l.q.deinit();
    }

    pub fn appendBuffers(l: *const Q4Layer, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        try l.q.appendBuffers(out, a);
        try l.k.appendBuffers(out, a);
        try l.v.appendBuffers(out, a);
        try l.o.appendBuffers(out, a);
        try l.gate.appendBuffers(out, a);
        try l.up.appendBuffers(out, a);
        try l.down.appendBuffers(out, a);
    }
};

pub const Q6Mat = struct {
    wlo: mtl.Buffer,
    whi: mtl.Buffer,
    sc: mtl.Buffer,
    n: u32,
    k: u32,

    pub fn alloc(dev: mtl.Device, n: u32, k: u32) !Q6Mat {
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const n_tiles: usize = (n + 31) / 32;
        const k_groups: usize = k / 64;
        const tiles: usize = n_tiles * k_groups;
        const wlo = try dev.buffer(tiles * 64 * 16, opts);
        errdefer wlo.deinit();
        const whi = try dev.buffer(tiles * 32 * 16, opts);
        errdefer whi.deinit();
        const sc = try dev.buffer(tiles * 8 * 8, opts);
        return .{ .wlo = wlo, .whi = whi, .sc = sc, .n = n, .k = k };
    }

    pub fn deinit(m: *Q6Mat) void {
        m.sc.deinit();
        m.whi.deinit();
        m.wlo.deinit();
    }

    pub fn appendBuffers(m: *const Q6Mat, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        try out.appendSlice(a, &.{ m.wlo, m.whi, m.sc });
    }
};

pub const Q6Layer = struct {
    q: Q6Mat,
    k: Q6Mat,
    v: Q6Mat,
    o: Q6Mat,
    gate: Q6Mat,
    up: Q6Mat,
    down: Q6Mat,

    pub fn deinit(l: *Q6Layer) void {
        l.down.deinit();
        l.up.deinit();
        l.gate.deinit();
        l.o.deinit();
        l.v.deinit();
        l.k.deinit();
        l.q.deinit();
    }

    pub fn appendBuffers(l: *const Q6Layer, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        try l.q.appendBuffers(out, a);
        try l.k.appendBuffers(out, a);
        try l.v.appendBuffers(out, a);
        try l.o.appendBuffers(out, a);
        try l.gate.appendBuffers(out, a);
        try l.up.appendBuffers(out, a);
        try l.down.appendBuffers(out, a);
    }
};

pub const Q6State = struct {
    fc: Q4Mat,
    lm_head: Q6Mat,
    layers: []Q4Layer,
    xh: mtl.Buffer,

    pub fn deinit(s: *Q6State, a: std.mem.Allocator) void {
        s.xh.deinit();
        for (s.layers) |*l| l.deinit();
        a.free(s.layers);
        s.lm_head.deinit();
        s.fc.deinit();
    }
};

pub const DfPipelines = struct {
    tap: mtl.Pipeline,
    block_embed: mtl.Pipeline,
    qk_norm_rope_kv: mtl.Pipeline,
    conv_prep: mtl.Pipeline,
    conv_finish_add: mtl.Pipeline,
    attn: mtl.Pipeline,
    softcap_topk_p1: mtl.Pipeline,
    topk_p2: mtl.Pipeline,
    walk: mtl.Pipeline,
    q6: ?DfQ6Pipes = null,

    pub fn init(dev: mtl.Device, lib: mtl.Library) !DfPipelines {
        return .{
            .tap = try mtl.Pipeline.init(dev, lib, "mg_df_tap", false),
            .block_embed = try mtl.Pipeline.init(dev, lib, "mg_df_block_embed", false),
            .qk_norm_rope_kv = try mtl.Pipeline.init(dev, lib, "mg_df_qk_norm_rope_kv", false),
            .conv_prep = try mtl.Pipeline.init(dev, lib, "mg_df_conv_prep", false),
            .conv_finish_add = try mtl.Pipeline.init(dev, lib, "mg_df_conv_finish_add", false),
            .attn = try mtl.Pipeline.init(dev, lib, "mg_df_attn", false),
            .softcap_topk_p1 = try mtl.Pipeline.init(dev, lib, "mg_df_softcap_topk_p1", false),
            .topk_p2 = try mtl.Pipeline.init(dev, lib, "mg_df_topk_p2", false),
            .walk = try mtl.Pipeline.init(dev, lib, "mg_df_walk", false),
            .q6 = DfQ6Pipes.init(dev, lib) catch null,
        };
    }

    pub fn deinit(p: *DfPipelines) void {
        if (p.q6) |*q| q.deinit();
        p.tap.deinit();
        p.block_embed.deinit();
        p.qk_norm_rope_kv.deinit();
        p.conv_prep.deinit();
        p.conv_finish_add.deinit();
        p.attn.deinit();
        p.softcap_topk_p1.deinit();
        p.topk_p2.deinit();
        p.walk.deinit();
    }
};

const st_bridge = @import("core_bridge").safetensors;

const DfTensorEntry = struct {
    offset: usize,
    dtype: st_bridge.DType,
    shape: [3]u32,
    rank: u8,
};

pub const Drafter = struct {
    a: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    c: DConfig,
    slots: u32,
    ring_size: u32,
    map: mtl.MappedFile,
    weight_buf: mtl.Buffer,
    pipes: DfPipelines,

    fc: Ref,
    hidden_norm: Ref,
    norm: Ref,
    sel_proj: Ref,
    pred_cb: Ref,
    succ_cb: Ref,
    layers: []DLayer,

    kc: []mtl.Buffer,
    vc: []mtl.Buffer,

    // Scratch buffers
    taps_buf: mtl.Buffer,
    ctx_raw: mtl.Buffer,
    ctx: mtl.Buffer,
    k_tmp: mtl.Buffer,
    v_tmp: mtl.Buffer,
    x: mtl.Buffer,
    h: mtl.Buffer,
    dyn: mtl.Buffer,
    c16: mtl.Buffer,
    q: mtl.Buffer,
    a_out: mtl.Buffer,
    o: mtl.Buffer,
    mlp_gate: mtl.Buffer,
    mlp_up: mtl.Buffer,
    mlp_act: mtl.Buffer,
    logits: mtl.Buffer,
    p1_v: mtl.Buffer,
    p1_i: mtl.Buffer,
    uv: mtl.Buffer,
    ui: mtl.Buffer,
    sg_h: mtl.Buffer,
    out_drafts: mtl.Buffer,
    q6: ?Q6State = null,

    pub fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        device: mtl.Device,
        lib: mtl.Library,
        target_cfg: config.Config,
        dir: []const u8,
        slots: u32,
        max_rows: u32,
        ring_size: u32,
    ) !*Drafter {
        const dr = try gpa.create(Drafter);
        errdefer gpa.destroy(dr);
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const aa = arena.allocator();

        const c = try DConfig.loadFromDir(aa, io, dir);
        if (c.hidden != target_cfg.hidden or c.vocab != target_cfg.vocab) return error.DrafterTargetMismatch;
        for (c.taps[0..c.ntaps]) |t| if (t >= target_cfg.layers) return error.DrafterTapOutOfRange;

        const st_path = try std.fs.path.joinZ(aa, &.{ dir, "model.safetensors" });
        var map = try mtl.MappedFile.open(st_path);
        errdefer map.deinit();
        const weight_buf = try device.bufferNoCopy(map.bytes.ptr, map.bytes.len, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        errdefer weight_buf.deinit();

        const bytes = map.bytes[0..map.size];
        if (bytes.len < 8) return error.BadSafetensors;
        const hlen = try st_bridge.headerSize(std.mem.readInt(u64, bytes[0..8], .little), bytes.len);
        const data_off = 8 + hlen;
        const hdr = try st_bridge.parseHeader(aa, bytes[8..data_off], bytes.len - data_off);

        var entries = std.StringHashMapUnmanaged(DfTensorEntry){};
        for (hdr.keys(), hdr.values()) |key, val| {
            if (val.rank > 3 or val.dtype != .bf16) continue;
            var e = DfTensorEntry{ .offset = data_off + val.begin, .dtype = val.dtype, .shape = .{ 1, 1, 1 }, .rank = val.rank };
            for (val.shape[0..val.rank], 0..) |d, i| e.shape[i] = std.math.cast(u32, d) orelse return error.BadSafetensors;
            try entries.put(aa, key, e);
        }

        const lookup = struct {
            fn get(ent: *const std.StringHashMapUnmanaged(DfTensorEntry), buf: mtl.Buffer, name: []const u8, shape: []const u32) !Ref {
                const e = ent.get(name) orelse {
                    std.log.err("muse_glimmer dflash2: missing tensor {s}", .{name});
                    return error.MissingDrafterTensor;
                };
                if (e.rank != shape.len or !std.mem.eql(u32, e.shape[0..e.rank], shape)) {
                    std.log.err("muse_glimmer dflash2: shape mismatch for {s}: got {any}, want {any}", .{ name, e.shape[0..e.rank], shape });
                    return error.DrafterTensorShape;
                }
                return .{ .buf = buf, .off = e.offset };
            }
        }.get;

        const H = c.hidden;
        const I = c.intermediate;
        const Q = c.qDim();
        const KV = c.kvDim();
        const V = c.vocab;
        const DYN = c.convDynDim();

        const fc = try lookup(&entries, weight_buf, "fc.weight", &.{ H, c.ntaps * H });
        const hidden_norm = try lookup(&entries, weight_buf, "hidden_norm.weight", &.{H});
        const norm = try lookup(&entries, weight_buf, "norm.weight", &.{H});
        const sel_proj = try lookup(&entries, weight_buf, "candidate_selector.hidden_projection.weight", &.{ c.sel_rank, H });
        const pred_cb = try lookup(&entries, weight_buf, "candidate_selector.predecessor_codebook", &.{ V, c.sel_rank });
        const succ_cb = try lookup(&entries, weight_buf, "candidate_selector.successor_codebook", &.{ V, c.sel_rank });

        const layers = try gpa.alloc(DLayer, c.layers);
        errdefer gpa.free(layers);
        var nb: [160]u8 = undefined;
        for (0..c.layers) |li| {
            layers[li] = .{
                .in_norm = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.input_layernorm.weight", .{li}), &.{H}),
                .post_norm = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.post_attention_layernorm.weight", .{li}), &.{H}),
                .q_norm = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_norm.weight", .{li}), &.{c.head_dim}),
                .k_norm = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_norm.weight", .{li}), &.{c.head_dim}),
                .q_proj = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_proj.weight", .{li}), &.{ Q, H }),
                .k_proj = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj.weight", .{li}), &.{ KV, H }),
                .v_proj = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj.weight", .{li}), &.{ KV, H }),
                .o_proj = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.o_proj.weight", .{li}), &.{ H, Q }),
                .mlp_gate = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.gate_proj.weight", .{li}), &.{ I, H }),
                .mlp_up = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.up_proj.weight", .{li}), &.{ I, H }),
                .mlp_down = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.down_proj.weight", .{li}), &.{ H, I }),
                .aconv_proj = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.kernel_projection.weight", .{li}), &.{ DYN, H }),
                .aconv_base = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.base_kernel", .{li}), &.{ 2, c.conv_k, H }),
                .mconv_proj = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.kernel_projection.weight", .{li}), &.{ DYN, H }),
                .mconv_base = try lookup(&entries, weight_buf, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.base_kernel", .{li}), &.{ 2, c.conv_k, H }),
            };
        }

        var pipes = try DfPipelines.init(device, lib);
        errdefer pipes.deinit();

        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const kv_row: usize = @as(usize, KV) * 2;
        const kc = try gpa.alloc(mtl.Buffer, c.layers);
        errdefer gpa.free(kc);
        const vc = try gpa.alloc(mtl.Buffer, c.layers);
        errdefer gpa.free(vc);
        var built: usize = 0;
        errdefer for (0..built) |i| {
            kc[i].deinit();
            vc[i].deinit();
        };
        const cache_bytes = @as(usize, slots) * ring_size * kv_row;
        while (built < c.layers) : (built += 1) {
            kc[built] = try device.buffer(cache_bytes, opts);
            errdefer kc[built].deinit();
            vc[built] = try device.buffer(cache_bytes, opts);
        }

        const R: usize = @max(max_rows, c.block_size);
        const B: usize = c.block_size;
        const B1: usize = B - 1;

        const taps_buf = try device.buffer(R * c.ntaps * H * 2, opts);
        errdefer taps_buf.deinit();
        const ctx_raw = try device.buffer(R * H * 2, opts);
        errdefer ctx_raw.deinit();
        const ctx = try device.buffer(R * H * 2, opts);
        errdefer ctx.deinit();
        const k_tmp = try device.buffer(R * KV * 2, opts);
        errdefer k_tmp.deinit();
        const v_tmp = try device.buffer(R * KV * 2, opts);
        errdefer v_tmp.deinit();
        const x = try device.buffer(B * H * 2, opts);
        errdefer x.deinit();
        const h = try device.buffer(B * H * 2, opts);
        errdefer h.deinit();
        const dyn = try device.buffer(B * DYN * 2, opts);
        errdefer dyn.deinit();
        const c16 = try device.buffer(B * H * 2, opts);
        errdefer c16.deinit();
        const q = try device.buffer(B * Q * 2, opts);
        errdefer q.deinit();
        const a_out = try device.buffer(B * Q * 2, opts);
        errdefer a_out.deinit();
        const o = try device.buffer(B * H * 2, opts);
        errdefer o.deinit();
        const mlp_gate = try device.buffer(B * I * 2, opts);
        errdefer mlp_gate.deinit();
        const mlp_up = try device.buffer(B * I * 2, opts);
        errdefer mlp_up.deinit();
        const mlp_act = try device.buffer(B * I * 2, opts);
        errdefer mlp_act.deinit();
        const logits = try device.buffer(B1 * V * 4, opts);
        errdefer logits.deinit();
        const p1_v = try device.buffer(B1 * topk_chunks * topk_k * 4, opts);
        errdefer p1_v.deinit();
        const p1_i = try device.buffer(B1 * topk_chunks * topk_k * 4, opts);
        errdefer p1_i.deinit();
        const uv = try device.buffer(B1 * topk_k * 4, opts);
        errdefer uv.deinit();
        const ui = try device.buffer(B1 * topk_k * 4, opts);
        errdefer ui.deinit();
        const sg_h = try device.buffer(B1 * c.sel_rank * 2, opts);
        errdefer sg_h.deinit();
        const out_drafts = try device.buffer(B1 * 4, opts);
        errdefer out_drafts.deinit();

        dr.* = .{
            .a = gpa,
            .arena = arena,
            .c = c,
            .slots = slots,
            .ring_size = ring_size,
            .map = map,
            .weight_buf = weight_buf,
            .pipes = pipes,
            .fc = fc,
            .hidden_norm = hidden_norm,
            .norm = norm,
            .sel_proj = sel_proj,
            .pred_cb = pred_cb,
            .succ_cb = succ_cb,
            .layers = layers,
            .kc = kc,
            .vc = vc,
            .taps_buf = taps_buf,
            .ctx_raw = ctx_raw,
            .ctx = ctx,
            .k_tmp = k_tmp,
            .v_tmp = v_tmp,
            .x = x,
            .h = h,
            .dyn = dyn,
            .c16 = c16,
            .q = q,
            .a_out = a_out,
            .o = o,
            .mlp_gate = mlp_gate,
            .mlp_up = mlp_up,
            .mlp_act = mlp_act,
            .logits = logits,
            .p1_v = p1_v,
            .p1_i = p1_i,
            .uv = uv,
            .ui = ui,
            .sg_h = sg_h,
            .out_drafts = out_drafts,
        };
        return dr;
    }

    pub fn buffers(dr: *const Drafter, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        try out.append(a, dr.weight_buf);
        try out.appendSlice(a, dr.kc);
        try out.appendSlice(a, dr.vc);
        try out.appendSlice(a, &.{
            dr.taps_buf, dr.ctx_raw, dr.ctx,      dr.k_tmp, dr.v_tmp,
            dr.x,        dr.h,       dr.dyn,      dr.c16,   dr.q,
            dr.a_out,    dr.o,       dr.mlp_gate, dr.mlp_up, dr.mlp_act,
            dr.logits,   dr.p1_v,    dr.p1_i,     dr.uv,    dr.ui,
            dr.sg_h,     dr.out_drafts,
        });
        if (dr.q6) |*q6| {
            try q6.fc.appendBuffers(out, a);
            try q6.lm_head.appendBuffers(out, a);
            for (q6.layers) |*l| try l.appendBuffers(out, a);
            try out.append(a, q6.xh);
        }
    }

    /// Expose quantized Q6 lm_head so target Metal backend can share the exact same 1.05 GiB buffer.
    pub fn q6LmHead(dr: *const Drafter) ?Q6Mat {
        return if (dr.q6) |q6| q6.lm_head else null;
    }

    /// One-time GPU quantization: asymmetric Q4 NAX for 5 drafter layers + fc (1.48 GiB), Q6 NAX for shared lm_head (1.05 GiB).
    pub fn buildQ6(dr: *Drafter, device: mtl.Device, queue: mtl.Queue, target_lm_head: Ref) !void {
        const qp = dr.pipes.q6 orelse return;
        if (dr.q6 != null) return;
        const c = dr.c;
        const H = c.hidden;
        const I = c.intermediate;
        const Q = c.qDim();
        const KV = c.kvDim();
        const tap_k = c.ntaps * H;
        if (H % 64 != 0 or I % 64 != 0 or Q % 64 != 0 or KV % 32 != 0 or c.vocab % 32 != 0) return;

        var fc_q = try Q4Mat.alloc(device, H, tap_k);
        errdefer fc_q.deinit();
        var lm_q = try Q6Mat.alloc(device, c.vocab, H);
        errdefer lm_q.deinit();
        const q_layers = try dr.a.alloc(Q4Layer, c.layers);
        var built: usize = 0;
        errdefer {
            for (q_layers[0..built]) |*l| l.deinit();
            dr.a.free(q_layers);
        }
        for (q_layers) |*ql| {
            ql.q = try Q4Mat.alloc(device, Q, H);
            errdefer ql.q.deinit();
            ql.k = try Q4Mat.alloc(device, KV, H);
            errdefer ql.k.deinit();
            ql.v = try Q4Mat.alloc(device, KV, H);
            errdefer ql.v.deinit();
            ql.o = try Q4Mat.alloc(device, H, Q);
            errdefer ql.o.deinit();
            ql.gate = try Q4Mat.alloc(device, I, H);
            errdefer ql.gate.deinit();
            ql.up = try Q4Mat.alloc(device, I, H);
            errdefer ql.up.deinit();
            ql.down = try Q4Mat.alloc(device, H, I);
            built += 1;
        }
        const max_k: usize = @max(I, tap_k);
        const xh = try device.buffer(@as(usize, c.block_size) * max_k * 2, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        errdefer xh.deinit();

        const encodeQuantQ6 = struct {
            fn go(e: mtl.ComputeEncoder, pipe: mtl.Pipeline, src: Ref, dst: Q6Mat) void {
                e.setPipeline(pipe);
                e.setBuffer(src.buf, src.off, 0);
                e.setBuffer(dst.wlo, 0, 1);
                e.setBuffer(dst.whi, 0, 2);
                e.setBuffer(dst.sc, 0, 3);
                e.setValue(DfQ6QuantArgs{ .n = dst.n, .k = dst.k }, 4);
                e.dispatchGroups(mtl.Size.of(dst.k / 64, ceilDiv(dst.n, 32), 1), mtl.Size.of(32, 1, 1));
            }
        }.go;

        const encodeQuantQ4 = struct {
            fn go(e: mtl.ComputeEncoder, pipe: mtl.Pipeline, src: Ref, dst: Q4Mat) void {
                e.setPipeline(pipe);
                e.setBuffer(src.buf, src.off, 0);
                e.setBuffer(dst.wlo, 0, 1);
                e.setBuffer(dst.sc, 0, 2);
                e.setBuffer(dst.mn, 0, 3);
                e.setValue(DfQ6QuantArgs{ .n = dst.n, .k = dst.k }, 4);
                e.dispatchGroups(mtl.Size.of(dst.k / 64, ceilDiv(dst.n, 32), 1), mtl.Size.of(32, 1, 1));
            }
        }.go;

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBufferUnretained();
        const enc = cb.compute(.concurrent);
        encodeQuantQ4(enc, qp.q4_quant, dr.fc, fc_q);
        encodeQuantQ6(enc, qp.quant, target_lm_head, lm_q);
        for (dr.layers, q_layers) |*lay, ql| {
            encodeQuantQ4(enc, qp.q4_quant, lay.q_proj, ql.q);
            encodeQuantQ4(enc, qp.q4_quant, lay.k_proj, ql.k);
            encodeQuantQ4(enc, qp.q4_quant, lay.v_proj, ql.v);
            encodeQuantQ4(enc, qp.q4_quant, lay.o_proj, ql.o);
            encodeQuantQ4(enc, qp.q4_quant, lay.mlp_gate, ql.gate);
            encodeQuantQ4(enc, qp.q4_quant, lay.mlp_up, ql.up);
            encodeQuantQ4(enc, qp.q4_quant, lay.mlp_down, ql.down);
        }
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.MuseGlimmerQ6QuantFailed;

        dr.q6 = .{ .fc = fc_q, .lm_head = lm_q, .layers = q_layers, .xh = xh };
    }

    pub fn deinit(dr: *Drafter) void {
        if (dr.q6) |*q6| q6.deinit(dr.a);
        dr.out_drafts.deinit();
        dr.sg_h.deinit();
        dr.ui.deinit();
        dr.uv.deinit();
        dr.p1_i.deinit();
        dr.p1_v.deinit();
        dr.logits.deinit();
        dr.mlp_act.deinit();
        dr.mlp_up.deinit();
        dr.mlp_gate.deinit();
        dr.o.deinit();
        dr.a_out.deinit();
        dr.q.deinit();
        dr.c16.deinit();
        dr.dyn.deinit();
        dr.h.deinit();
        dr.x.deinit();
        dr.v_tmp.deinit();
        dr.k_tmp.deinit();
        dr.ctx.deinit();
        dr.ctx_raw.deinit();
        dr.taps_buf.deinit();
        for (dr.kc) |b| b.deinit();
        for (dr.vc) |b| b.deinit();
        dr.a.free(dr.kc);
        dr.a.free(dr.vc);
        dr.pipes.deinit();
        dr.a.free(dr.layers);
        dr.weight_buf.deinit();
        dr.map.deinit();
        dr.arena.deinit();
        dr.a.destroy(dr);
    }

    inline fn sync(e: mtl.ComputeEncoder) void {
        if (e.dispatchType() == .concurrent) e.barrier();
    }

    fn ceilDiv(a: u32, b: u32) u32 {
        return (a + b - 1) / b;
    }

    pub fn encodeTap(dr: *const Drafter, e: mtl.ComputeEncoder, h_ref: Ref, rows: u32, tap_idx: u32) void {
        const H4 = dr.c.hidden >> 2;
        e.setPipeline(dr.pipes.tap);
        e.setBuffer(h_ref.buf, h_ref.off, 0);
        e.setBuffer(dr.taps_buf, 0, 1);
        e.setValue(DfTapArgs{ .rows = rows, .hidden = dr.c.hidden, .ntaps = dr.c.ntaps, .tap_idx = tap_idx }, 2);
        e.dispatchGroups(mtl.Size.of(ceilDiv(H4, 64), ceilDiv(rows, 4), 1), mtl.Size.of(64, 4, 1));
    }

    fn bf16ToF16(qp: *const DfQ6Pipes, e: mtl.ComputeEncoder, src: Ref, dst: mtl.Buffer, elems: u32) void {
        const count4 = elems >> 2;
        e.setPipeline(qp.bf16_to_f16);
        e.setBuffer(src.buf, src.off, 0);
        e.setBuffer(dst, 0, 1);
        e.setValue(count4, 2);
        e.dispatchGroups(mtl.Size.of(ceilDiv(count4, 256), 1, 1), mtl.Size.of(256, 1, 1));
    }

    fn q6Mat(qp: *const DfQ6Pipes, e: mtl.ComputeEncoder, xh: mtl.Buffer, w: Q4Mat, y: mtl.Buffer, rows: u32) void {
        e.setPipeline(qp.q4_mat_m16);
        e.setBuffer(xh, 0, 0);
        e.setBuffer(w.wlo, 0, 1);
        e.setBuffer(w.sc, 0, 2);
        e.setBuffer(w.mn, 0, 3);
        e.setBuffer(y, 0, 4);
        e.setValue(DfQ6MatArgs{ .rows = rows, .n = w.n, .k = w.k, .y_stride = w.n }, 5);
        e.dispatchGroups(mtl.Size.of(ceilDiv(w.n, 32), 1, 1), mtl.Size.of(256, 1, 1));
    }

    fn q6Qkv(qp: *const DfQ6Pipes, e: mtl.ComputeEncoder, xh: mtl.Buffer, q: Q4Mat, km: Q4Mat, v: Q4Mat, yq: mtl.Buffer, yk: mtl.Buffer, yv: mtl.Buffer, rows: u32) void {
        e.setPipeline(qp.q4_qkv_m16);
        e.setBuffer(xh, 0, 0);
        e.setBuffer(q.wlo, 0, 1);
        e.setBuffer(q.sc, 0, 2);
        e.setBuffer(q.mn, 0, 3);
        e.setBuffer(km.wlo, 0, 4);
        e.setBuffer(km.sc, 0, 5);
        e.setBuffer(km.mn, 0, 6);
        e.setBuffer(v.wlo, 0, 7);
        e.setBuffer(v.sc, 0, 8);
        e.setBuffer(v.mn, 0, 9);
        e.setBuffer(yq, 0, 10);
        e.setBuffer(yk, 0, 11);
        e.setBuffer(yv, 0, 12);
        e.setValue(DfQ6QkvArgs{ .rows = rows, .k = q.k, .nq = q.n, .nk = km.n, .nv = v.n }, 13);
        e.dispatchGroups(mtl.Size.of((q.n + km.n + v.n) / 32, 1, 1), mtl.Size.of(256, 1, 1));
    }

    fn q6Gu(qp: *const DfQ6Pipes, e: mtl.ComputeEncoder, xh: mtl.Buffer, g: Q4Mat, u: Q4Mat, yg: mtl.Buffer, yu: mtl.Buffer, rows: u32) void {
        e.setPipeline(qp.q4_gu_m16);
        e.setBuffer(xh, 0, 0);
        e.setBuffer(g.wlo, 0, 1);
        e.setBuffer(g.sc, 0, 2);
        e.setBuffer(g.mn, 0, 3);
        e.setBuffer(u.wlo, 0, 4);
        e.setBuffer(u.sc, 0, 5);
        e.setBuffer(u.mn, 0, 6);
        e.setBuffer(yg, 0, 7);
        e.setBuffer(yu, 0, 8);
        e.setValue(DfQ6GuArgs{ .rows = rows, .k = g.k, .ng = g.n, .nu = u.n }, 9);
        e.dispatchGroups(mtl.Size.of((g.n + u.n) / 32, 1, 1), mtl.Size.of(256, 1, 1));
    }

    /// Project tapped target residuals -> hidden_norm -> 5 layers' context K/V into ring cache.
    pub fn encodeContextUpdate(dr: *const Drafter, k: *const kernels.Kernels, e: mtl.ComputeEncoder, mrows: Ref, rows: u32) void {
        const c = dr.c;
        const H = c.hidden;
        const KV = c.kvDim();
        const ring_mask = dr.ring_size - 1;
        const use_q6 = (rows <= c.block_size and dr.q6 != null and dr.pipes.q6 != null);

        if (use_q6) {
            const qp = &dr.pipes.q6.?;
            const q6 = &dr.q6.?;
            bf16ToF16(qp, e, .{ .buf = dr.taps_buf }, q6.xh, rows * c.ntaps * H);
            sync(e);
            q6Mat(qp, e, q6.xh, q6.fc, dr.ctx_raw, rows);
            sync(e);
            e.setPipeline(qp.rms_norm_bf16_f16);
            e.setBuffer(dr.ctx_raw, 0, 0);
            e.setBuffer(dr.hidden_norm.buf, dr.hidden_norm.off, 1);
            e.setBuffer(dr.ctx, 0, 2);
            e.setBuffer(q6.xh, 0, 3);
            e.setValue([2]u32{ H, rows }, 4);
            e.setValue(c.rms_norm_eps, 5);
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
            sync(e);
        } else {
            k.denseFast(e, .{ .buf = dr.taps_buf }, dr.fc, .{ .buf = dr.ctx_raw }, false, .{
                .K = c.ntaps * H,
                .N = H,
                .rows = rows,
                .x_stride = c.ntaps * H,
                .y_stride = H,
            });
            sync(e);

            k.rmsNormPlain(e, .{ .buf = dr.ctx_raw }, dr.hidden_norm, .{ .buf = dr.ctx }, .{
                .D = H,
                .rows = rows,
                .x_stride = H,
                .y_stride = H,
                .eps = c.rms_norm_eps,
            });
            sync(e);
        }

        for (dr.layers, 0..) |*lay, li| {
            if (use_q6) {
                const ql = &dr.q6.?.layers[li];
                q6Gu(&dr.pipes.q6.?, e, dr.q6.?.xh, ql.k, ql.v, dr.k_tmp, dr.v_tmp, rows);
                sync(e);
            } else {
                k.denseFast(e, .{ .buf = dr.ctx }, lay.k_proj, .{ .buf = dr.k_tmp }, false, .{ .K = H, .N = KV, .rows = rows, .x_stride = H, .y_stride = KV });
                k.denseFast(e, .{ .buf = dr.ctx }, lay.v_proj, .{ .buf = dr.v_tmp }, false, .{ .K = H, .N = KV, .rows = rows, .x_stride = H, .y_stride = KV });
                sync(e);
            }

            e.setPipeline(dr.pipes.qk_norm_rope_kv);
            e.setBuffer(dr.q, 0, 0);
            e.setBuffer(dr.k_tmp, 0, 1);
            e.setBuffer(dr.v_tmp, 0, 2);
            e.setBuffer(lay.q_norm.buf, lay.q_norm.off, 3);
            e.setBuffer(lay.k_norm.buf, lay.k_norm.off, 4);
            e.setBuffer(dr.kc[li], 0, 5);
            e.setBuffer(dr.vc[li], 0, 6);
            e.setBuffer(mrows.buf, mrows.off, 7);
            e.setValue(DfQkRopeArgs{
                .rows = rows,
                .n_heads = c.n_heads,
                .n_kv = c.n_kv,
                .head_dim = c.head_dim,
                .ring_size = dr.ring_size,
                .ring_mask = ring_mask,
                .slot = 0,
                .pos0 = 0,
                .mode = 0,
                .eps = c.rms_norm_eps,
                .theta = c.rope_theta,
            }, 8);
            e.dispatchGroups(mtl.Size.of(c.n_kv, rows, 1), mtl.Size.of(64, 1, 1));
            sync(e);
        }
    }

    /// Run one 16-row DFlash-2 draft block (anchor at pos0, 15 mask slots) -> 15 drafts in dr.out_drafts.
    pub fn encodeDraft(
        dr: *const Drafter,
        k: *const kernels.Kernels,
        e: mtl.ComputeEncoder,
        target_embed: Ref,
        target_lm_head: Ref,
        out_mult: f32,
        softcap: f32,
        slot: u32,
        anchor_tok: u32,
        pos0: u32,
    ) void {
        const c = dr.c;
        const B = c.block_size;
        const B1 = B - 1;
        const H = c.hidden;
        const I = c.intermediate;
        const Q = c.qDim();
        const KV = c.kvDim();
        const DYN = c.convDynDim();
        const ring_mask = dr.ring_size - 1;
        const sm_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));

        // 1. Raw block embed (row 0 = anchor_tok, rows 1..B-1 = mask_token_id) -> dr.x
        {
            const H4 = H >> 2;
            e.setPipeline(dr.pipes.block_embed);
            e.setBuffer(target_embed.buf, target_embed.off, 0);
            e.setBuffer(dr.x, 0, 1);
            e.setValue(DfEmbedArgs{ .hidden = H, .block = B, .anchor_tok = anchor_tok, .mask_tok = c.mask_token_id }, 2);
            e.dispatchGroups(mtl.Size.of(ceilDiv(H4, 64), ceilDiv(B, 4), 1), mtl.Size.of(64, 4, 1));
            sync(e);
        }

        const use_q6 = (dr.q6 != null and dr.pipes.q6 != null);

        // 2. Five DFlash-2 layers
        for (dr.layers, 0..) |*lay, li| {
            // Attention pre-norm -> dr.h
            k.rmsNormPlain(e, .{ .buf = dr.x }, lay.in_norm, .{ .buf = dr.h }, .{ .D = H, .rows = B, .x_stride = H, .y_stride = H, .eps = c.rms_norm_eps });
            sync(e);

            // Attention dynamic conv prep + Q, K, V
            k.denseFast(e, .{ .buf = dr.h }, lay.aconv_proj, .{ .buf = dr.dyn }, false, .{ .K = H, .N = DYN, .rows = B, .x_stride = H, .y_stride = DYN });
            sync(e);
            if (use_q6) {
                const qp = &dr.pipes.q6.?;
                const q6 = &dr.q6.?;
                const ql = &q6.layers[li];
                e.setPipeline(qp.conv_prep_f16);
                e.setBuffer(dr.h, 0, 0);
                e.setBuffer(dr.dyn, 0, 1);
                e.setBuffer(lay.aconv_base.buf, lay.aconv_base.off, 2);
                e.setBuffer(q6.xh, 0, 3);
                e.setValue([4]u32{ B, H, c.convGroups(), c.conv_k }, 4);
                e.dispatchGroups(mtl.Size.of(ceilDiv(H, 64), ceilDiv(B, 4), 1), mtl.Size.of(64, 4, 1));
                sync(e);
                q6Qkv(qp, e, q6.xh, ql.q, ql.k, ql.v, dr.q, dr.k_tmp, dr.v_tmp, B);
                sync(e);
            } else {
                e.setPipeline(dr.pipes.conv_prep);
                e.setBuffer(dr.h, 0, 0);
                e.setBuffer(dr.dyn, 0, 1);
                e.setBuffer(lay.aconv_base.buf, lay.aconv_base.off, 2);
                e.setBuffer(dr.c16, 0, 3);
                e.setValue(DfConvArgs{ .rows = B, .width = H, .block = B, .groups = c.convGroups(), .taps = c.conv_k }, 4);
                e.dispatchGroups(mtl.Size.of(ceilDiv(H, 64), ceilDiv(B, 4), 1), mtl.Size.of(64, 4, 1));
                sync(e);
                k.denseFast(e, .{ .buf = dr.c16 }, lay.q_proj, .{ .buf = dr.q }, false, .{ .K = H, .N = Q, .rows = B, .x_stride = H, .y_stride = Q });
                k.denseFast(e, .{ .buf = dr.c16 }, lay.k_proj, .{ .buf = dr.k_tmp }, false, .{ .K = H, .N = KV, .rows = B, .x_stride = H, .y_stride = KV });
                k.denseFast(e, .{ .buf = dr.c16 }, lay.v_proj, .{ .buf = dr.v_tmp }, false, .{ .K = H, .N = KV, .rows = B, .x_stride = H, .y_stride = KV });
                sync(e);
            }

            // QK-norm + RoPE + draft K/V store at pos0..pos0+B-1
            e.setPipeline(dr.pipes.qk_norm_rope_kv);
            e.setBuffer(dr.q, 0, 0);
            e.setBuffer(dr.k_tmp, 0, 1);
            e.setBuffer(dr.v_tmp, 0, 2);
            e.setBuffer(lay.q_norm.buf, lay.q_norm.off, 3);
            e.setBuffer(lay.k_norm.buf, lay.k_norm.off, 4);
            e.setBuffer(dr.kc[li], 0, 5);
            e.setBuffer(dr.vc[li], 0, 6);
            e.setBuffer(dr.out_drafts, 0, 7); // unused in mode=1
            e.setValue(DfQkRopeArgs{
                .rows = B,
                .n_heads = c.n_heads,
                .n_kv = c.n_kv,
                .head_dim = c.head_dim,
                .ring_size = dr.ring_size,
                .ring_mask = ring_mask,
                .slot = slot,
                .pos0 = pos0,
                .mode = 1,
                .eps = c.rms_norm_eps,
                .theta = c.rope_theta,
            }, 8);
            e.dispatchGroups(mtl.Size.of(c.n_heads + c.n_kv, B, 1), mtl.Size.of(64, 1, 1));
            sync(e);

            // Non-causal sliding-window GQA attention
            e.setPipeline(dr.pipes.attn);
            e.setBuffer(dr.q, 0, 0);
            e.setBuffer(dr.kc[li], 0, 1);
            e.setBuffer(dr.vc[li], 0, 2);
            e.setBuffer(dr.a_out, 0, 3);
            e.setValue(DfAttnArgs{
                .rows = B,
                .n_heads = c.n_heads,
                .n_kv = c.n_kv,
                .slot = slot,
                .pos0 = pos0,
                .window = c.sliding_window,
                .ring_size = dr.ring_size,
                .ring_mask = ring_mask,
                .sm_scale = sm_scale,
            }, 4);
            e.dispatchGroups(mtl.Size.of(c.n_heads, B, 1), mtl.Size.of(128, 1, 1));
            sync(e);

            // O projection -> dr.o, then conv finish + residual add into dr.x
            if (use_q6) {
                const qp = &dr.pipes.q6.?;
                const q6 = &dr.q6.?;
                bf16ToF16(qp, e, .{ .buf = dr.a_out }, q6.xh, B * Q);
                sync(e);
                q6Mat(qp, e, q6.xh, q6.layers[li].o, dr.o, B);
                sync(e);
            } else {
                k.denseFast(e, .{ .buf = dr.a_out }, lay.o_proj, .{ .buf = dr.o }, false, .{ .K = Q, .N = H, .rows = B, .x_stride = Q, .y_stride = H });
                sync(e);
            }
            e.setPipeline(dr.pipes.conv_finish_add);
            e.setBuffer(dr.x, 0, 0);
            e.setBuffer(dr.o, 0, 1);
            e.setBuffer(dr.dyn, 0, 2);
            e.setBuffer(lay.aconv_base.buf, lay.aconv_base.off, 3);
            e.setValue(DfConvArgs{ .rows = B, .width = H, .block = B, .groups = c.convGroups(), .taps = c.conv_k }, 4);
            e.dispatchGroups(mtl.Size.of(ceilDiv(H, 64), ceilDiv(B, 4), 1), mtl.Size.of(64, 4, 1));
            sync(e);

            // MLP pre-norm -> dr.h
            k.rmsNormPlain(e, .{ .buf = dr.x }, lay.post_norm, .{ .buf = dr.h }, .{ .D = H, .rows = B, .x_stride = H, .y_stride = H, .eps = c.rms_norm_eps });
            sync(e);

            // MLP dynamic conv prep + Gate/Up + SwiGLU + Down
            k.denseFast(e, .{ .buf = dr.h }, lay.mconv_proj, .{ .buf = dr.dyn }, false, .{ .K = H, .N = DYN, .rows = B, .x_stride = H, .y_stride = DYN });
            sync(e);
            if (use_q6) {
                const qp = &dr.pipes.q6.?;
                const q6 = &dr.q6.?;
                const ql = &q6.layers[li];
                e.setPipeline(qp.conv_prep_f16);
                e.setBuffer(dr.h, 0, 0);
                e.setBuffer(dr.dyn, 0, 1);
                e.setBuffer(lay.mconv_base.buf, lay.mconv_base.off, 2);
                e.setBuffer(q6.xh, 0, 3);
                e.setValue([4]u32{ B, H, c.convGroups(), c.conv_k }, 4);
                e.dispatchGroups(mtl.Size.of(ceilDiv(H, 64), ceilDiv(B, 4), 1), mtl.Size.of(64, 4, 1));
                sync(e);
                q6Gu(qp, e, q6.xh, ql.gate, ql.up, dr.mlp_gate, dr.mlp_up, B);
                sync(e);
                const count4 = (B * I) >> 2;
                e.setPipeline(qp.swiglu_f16);
                e.setBuffer(dr.mlp_gate, 0, 0);
                e.setBuffer(dr.mlp_up, 0, 1);
                e.setBuffer(q6.xh, 0, 2);
                e.setValue(count4, 3);
                e.dispatchGroups(mtl.Size.of(ceilDiv(count4, 256), 1, 1), mtl.Size.of(256, 1, 1));
                sync(e);
                q6Mat(qp, e, q6.xh, ql.down, dr.o, B);
                sync(e);
            } else {
                e.setPipeline(dr.pipes.conv_prep);
                e.setBuffer(dr.h, 0, 0);
                e.setBuffer(dr.dyn, 0, 1);
                e.setBuffer(lay.mconv_base.buf, lay.mconv_base.off, 2);
                e.setBuffer(dr.c16, 0, 3);
                e.setValue(DfConvArgs{ .rows = B, .width = H, .block = B, .groups = c.convGroups(), .taps = c.conv_k }, 4);
                e.dispatchGroups(mtl.Size.of(ceilDiv(H, 64), ceilDiv(B, 4), 1), mtl.Size.of(64, 4, 1));
                sync(e);
                k.denseFast(e, .{ .buf = dr.c16 }, lay.mlp_gate, .{ .buf = dr.mlp_gate }, false, .{ .K = H, .N = I, .rows = B, .x_stride = H, .y_stride = I });
                k.denseFast(e, .{ .buf = dr.c16 }, lay.mlp_up, .{ .buf = dr.mlp_up }, false, .{ .K = H, .N = I, .rows = B, .x_stride = H, .y_stride = I });
                sync(e);
                k.swiglu(e, .{ .buf = dr.mlp_gate }, .{ .buf = dr.mlp_up }, .{ .buf = dr.mlp_act }, B * I);
                sync(e);
                k.denseFast(e, .{ .buf = dr.mlp_act }, lay.mlp_down, .{ .buf = dr.o }, false, .{ .K = I, .N = H, .rows = B, .x_stride = I, .y_stride = H });
                sync(e);
            }
            e.setPipeline(dr.pipes.conv_finish_add);
            e.setBuffer(dr.x, 0, 0);
            e.setBuffer(dr.o, 0, 1);
            e.setBuffer(dr.dyn, 0, 2);
            e.setBuffer(lay.mconv_base.buf, lay.mconv_base.off, 3);
            e.setValue(DfConvArgs{ .rows = B, .width = H, .block = B, .groups = c.convGroups(), .taps = c.conv_k }, 4);
            e.dispatchGroups(mtl.Size.of(ceilDiv(H, 64), ceilDiv(B, 4), 1), mtl.Size.of(64, 4, 1));
            sync(e);
        }

        // 3-5. Final norm + shared LM head + softcap + chunk Top-16, concurrently with CandidateSelector hidden_projection
        if (use_q6) {
            const qp = &dr.pipes.q6.?;
            const q6 = &dr.q6.?;
            e.setPipeline(qp.rms_norm_bf16_f16);
            e.setBuffer(dr.x, @as(usize, H) * 2, 0);
            e.setBuffer(dr.norm.buf, dr.norm.off, 1);
            e.setBuffer(dr.h, 0, 2);
            e.setBuffer(q6.xh, 0, 3);
            e.setValue([2]u32{ H, B1 }, 4);
            e.setValue(c.rms_norm_eps, 5);
            e.dispatchGroups(mtl.Size.of(B1, 1, 1), mtl.Size.of(256, 1, 1));
            sync(e);

            k.denseFast(e, .{ .buf = dr.h }, dr.sel_proj, .{ .buf = dr.sg_h }, false, .{ .K = H, .N = c.sel_rank, .rows = B1, .x_stride = H, .y_stride = c.sel_rank });
            e.setPipeline(qp.head_topk_m16);
            e.setBuffer(q6.xh, 0, 0);
            e.setBuffer(q6.lm_head.wlo, 0, 1);
            e.setBuffer(q6.lm_head.whi, 0, 2);
            e.setBuffer(q6.lm_head.sc, 0, 3);
            e.setBuffer(dr.p1_v, 0, 4);
            e.setBuffer(dr.p1_i, 0, 5);
            e.setValue(DfQ6HeadArgs{
                .rows = B1,
                .n = c.vocab,
                .k = H,
                .chunks = topk_chunks,
                .top = topk_k,
                .out_mult = out_mult,
                .softcap = softcap,
            }, 6);
            e.dispatchGroups(mtl.Size.of(topk_chunks, 1, 1), mtl.Size.of(128, 1, 1));
            sync(e);
        } else {
            k.rmsNormPlain(e, .{ .buf = dr.x, .off = @as(usize, H) * 2 }, dr.norm, .{ .buf = dr.h }, .{
                .D = H,
                .rows = B1,
                .x_stride = H,
                .y_stride = H,
                .eps = c.rms_norm_eps,
            });
            sync(e);

            k.denseFast(e, .{ .buf = dr.h }, target_lm_head, .{ .buf = dr.logits }, true, .{ .K = H, .N = c.vocab, .rows = B1, .x_stride = H, .y_stride = c.vocab });
            k.denseFast(e, .{ .buf = dr.h }, dr.sel_proj, .{ .buf = dr.sg_h }, false, .{ .K = H, .N = c.sel_rank, .rows = B1, .x_stride = H, .y_stride = c.sel_rank });
            sync(e);

            e.setPipeline(dr.pipes.softcap_topk_p1);
            e.setBuffer(dr.logits, 0, 0);
            e.setBuffer(dr.p1_v, 0, 1);
            e.setBuffer(dr.p1_i, 0, 2);
            e.setValue(DfTopkP1Args{ .vocab = c.vocab, .rows = B1, .chunks = topk_chunks, .out_mult = out_mult, .softcap = softcap }, 3);
            e.dispatchGroups(mtl.Size.of(topk_chunks, B1, 1), mtl.Size.of(256, 1, 1));
            sync(e);
        }

        e.setPipeline(dr.pipes.topk_p2);
        e.setBuffer(dr.p1_v, 0, 0);
        e.setBuffer(dr.p1_i, 0, 1);
        e.setBuffer(dr.uv, 0, 2);
        e.setBuffer(dr.ui, 0, 3);
        e.setValue(DfTopkP2Args{ .rows = B1, .n = topk_chunks * topk_k, .k = topk_k }, 4);
        e.dispatchGroups(mtl.Size.of(B1, 1, 1), mtl.Size.of(256, 1, 1));
        sync(e);

        // 6. CandidateSelector greedy walk -> dr.out_drafts[0..B1]
        e.setPipeline(dr.pipes.walk);
        e.setBuffer(dr.uv, 0, 0);
        e.setBuffer(dr.ui, 0, 1);
        e.setBuffer(dr.sg_h, 0, 2);
        e.setBuffer(dr.pred_cb.buf, dr.pred_cb.off, 3);
        e.setBuffer(dr.succ_cb.buf, dr.succ_cb.off, 4);
        e.setBuffer(dr.out_drafts, 0, 5);
        e.setValue(DfWalkArgs{ .slots = B1, .rank = c.sel_rank, .top = c.sel_top_k, .vocab = c.vocab, .anchor_tok = anchor_tok }, 6);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    }
};

fn optU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |n| std.math.cast(u32, n),
        else => null,
    };
}

fn needU32(obj: std.json.ObjectMap, key: []const u8) !u32 {
    return optU32(obj, key) orelse error.MissingField;
}

fn pickU32(df: ?std.json.ObjectMap, top: std.json.ObjectMap, key: []const u8) ?u32 {
    if (df) |d| if (optU32(d, key)) |v| return v;
    return optU32(top, key);
}

fn optF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |n| @floatFromInt(n),
        else => null,
    };
}
