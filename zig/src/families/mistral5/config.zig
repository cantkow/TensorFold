//! Mistral 5 (NemoChonk) architecture config parsed from params.json.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const FfnKind = enum(u8) { none, dense, moe };

pub const BlockSpec = struct {
    mixer_sublayer: u32,
    ffn_sublayer: u32, // same as mixer_sublayer for moe, mixer_sublayer + 1 for dense
    is_full_attn: bool, // '*' = DSA sparse MQA, 'M' = Gated DeltaProduct (GDP)
    attn_idx: u32, // index among full-attention (or gdp) layers
    ffn_kind: FfnKind,
    moe_idx: u32,
    has_indexer: bool,
};

pub const Config = struct {
    dim: u32 = 3072,
    n_sublayers: u32 = 72,
    head_dim: u32 = 256,
    hidden_dim: u32 = 12288,
    n_heads: u32 = 16,
    n_kv_heads: u32 = 1,
    norm_eps: f32 = 1e-5,
    vocab_size: u32 = 262144,
    max_position_embeddings: u32 = 1048576,
    clamp_scale: f32 = 16.0,

    // DSA sparse MQA
    dsa_topk: u32 = 2048,
    dsa_n_heads: u32 = 4,
    dsa_head_dim: u32 = 128,
    dsa_norm_eps: f32 = 1e-6,

    // MoE
    num_experts: u32 = 512,
    num_experts_per_tok: u32 = 10,
    routed_scale: f32 = 3.16,
    expert_hidden_dim: u32 = 4096,
    expert_latent_dim: u32 = 768,
    num_shared_experts: u32 = 1,
    router_bias_in_logit: bool = false,

    // GDP linear attention
    gdp_n_heads: u32 = 24,
    gdp_qk_head_dim: u32 = 128,
    gdp_v_head_dim: u32 = 64,
    gdp_conv_kernel: u32 = 4,
    gdp_num_householder: u32 = 3,
    gdp_decay_lower_bound: f32 = -std.math.inf(f32),

    // Wide residual
    num_residuals: u32 = 3,
    max_forget: f32 = 0.1,

    // Multi-Token Prediction (MTP) drafter
    has_mtp: bool = false,
    mtp_n_layers: u32 = 0,
    mtp_depth: u32 = 0,
    mtp_dsa_topk: u32 = 2048,
    mtp_shortcut_moe: bool = false,

    // Pixtral-style vision encoder + 2x2 patch-merge projector
    has_vision: bool = false,
    vis_hidden: u32 = 2048,
    vis_layers: u32 = 30,
    vis_heads: u32 = 16,
    vis_head_dim: u32 = 128,
    vis_intermediate: u32 = 6144,
    vis_patch: u32 = 14,
    vis_max_size: u32 = 1540,
    vis_merge: u32 = 2,
    vis_rope_theta: f32 = 10000.0,
    vis_img_token: u32 = 10,
    vis_img_break_token: u32 = 12,
    vis_img_end_token: u32 = 13,
    vis_pre_proj_norm: bool = true,
    vis_gelu_tanh: bool = true,

    // Derived counts
    n_blocks: u32 = 0,
    n_gdp: u32 = 0,
    n_full_attn: u32 = 0,
    n_moe: u32 = 0,
    n_dense: u32 = 0,
    blocks: [128]BlockSpec = undefined,

    pub fn blockSlice(c: *const Config) []const BlockSpec {
        return c.blocks[0..c.n_blocks];
    }

    pub fn gdpQDim(c: *const Config) u32 {
        return c.gdp_n_heads * c.gdp_qk_head_dim;
    }

    pub fn gdpKDim(c: *const Config) u32 {
        return c.gdp_n_heads * c.gdp_num_householder * c.gdp_qk_head_dim;
    }

    pub fn gdpVDim(c: *const Config) u32 {
        return c.gdp_n_heads * c.gdp_num_householder * c.gdp_v_head_dim;
    }

    pub fn gdpQkvDim(c: *const Config) u32 {
        return c.gdpQDim() + c.gdpKDim() + c.gdpVDim();
    }

    pub fn gdpOutDim(c: *const Config) u32 {
        return c.gdp_n_heads * c.gdp_v_head_dim;
    }

    pub fn kvBytesPerToken(c: *const Config) u64 {
        // Per full-attention layer: K (head_dim bf16) + V (head_dim bf16) + indexer K (dsa_head_dim bf16)
        const per_layer: u64 = (@as(u64, c.n_kv_heads) * c.head_dim * 2 + c.dsa_head_dim) * 2;
        return per_layer * c.n_full_attn;
    }

    pub fn stateBytesPerSlot(c: *const Config) u64 {
        const ssm: u64 = @as(u64, c.n_gdp) * c.gdp_n_heads * c.gdp_v_head_dim * c.gdp_qk_head_dim * 4;
        const conv: u64 = @as(u64, c.n_gdp) * c.gdpQkvDim() * (c.gdp_conv_kernel - 1) * 2;
        return ssm + conv;
    }
};

fn reqU32(obj: std.json.ObjectMap, key: []const u8) !u32 {
    const v = obj.get(key) orelse return error.BadMistral5Config;
    if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return error.BadMistral5Config;
    return @intCast(v.integer);
}

fn reqF32(obj: std.json.ObjectMap, key: []const u8) !f32 {
    const v = obj.get(key) orelse return error.BadMistral5Config;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => error.BadMistral5Config,
    };
}

fn reqObj(obj: std.json.ObjectMap, key: []const u8) !std.json.ObjectMap {
    const v = obj.get(key) orelse return error.BadMistral5Config;
    return if (v == .object) v.object else error.BadMistral5Config;
}

fn reqStr(obj: std.json.ObjectMap, key: []const u8) ![]const u8 {
    const v = obj.get(key) orelse return error.BadMistral5Config;
    return if (v == .string) v.string else error.BadMistral5Config;
}

pub fn parse(a: Allocator, bytes: []const u8) !Config {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), bytes, .{});
    if (doc != .object) return error.BadMistral5Config;
    const o = doc.object;

    var c = Config{};
    c.dim = try reqU32(o, "dim");
    c.n_sublayers = try reqU32(o, "n_layers");
    c.head_dim = try reqU32(o, "head_dim");
    c.hidden_dim = try reqU32(o, "hidden_dim");
    c.n_heads = try reqU32(o, "n_heads");
    c.n_kv_heads = try reqU32(o, "n_kv_heads");
    c.norm_eps = try reqF32(o, "norm_eps");
    c.vocab_size = try reqU32(o, "vocab_size");
    c.max_position_embeddings = if (o.get("max_position_embeddings")) |v| (if (v == .integer and v.integer > 0) @intCast(v.integer) else 1048576) else 1048576;
    c.clamp_scale = try reqF32(o, "squared_relu_tanh_clamp_scale");

    if (!std.mem.eql(u8, try reqStr(o, "ffn_type"), "squared_relu")) return error.UnsupportedMistral5Config;
    if (!std.mem.eql(u8, try reqStr(o, "nope"), "nope")) return error.UnsupportedMistral5Config;
    if (o.get("tied_embeddings")) |v| if (v == .bool and v.bool) return error.UnsupportedMistral5Config;

    const dsa = try reqObj(o, "dsa");
    c.dsa_topk = try reqU32(dsa, "topk");
    c.dsa_n_heads = try reqU32(dsa, "n_heads");
    c.dsa_head_dim = try reqU32(dsa, "head_dim");
    c.dsa_norm_eps = try reqF32(dsa, "norm_eps");

    const moe = try reqObj(o, "moe");
    c.num_experts = try reqU32(moe, "num_experts");
    c.num_experts_per_tok = try reqU32(moe, "num_experts_per_tok");
    c.routed_scale = try reqF32(moe, "routed_scale");
    c.expert_hidden_dim = try reqU32(moe, "expert_hidden_dim");
    c.expert_latent_dim = try reqU32(moe, "expert_latent_dim");
    c.num_shared_experts = try reqU32(moe, "num_shared_experts");
    if (!std.mem.eql(u8, try reqStr(moe, "renorm_strategy"), "NORMALIZED_SIGMOID")) return error.UnsupportedMistral5Config;
    const bias_space = try reqStr(moe, "router_bias_space");
    if (std.mem.eql(u8, bias_space, "score")) {
        c.router_bias_in_logit = false;
    } else if (std.mem.eql(u8, bias_space, "logit")) {
        c.router_bias_in_logit = true;
    } else return error.UnsupportedMistral5Config;
    if (moe.get("shortcut_moe_pos1")) |v| if (v != .bool or !v.bool) return error.UnsupportedMistral5Config;
    if (moe.get("expert_latent_rms_norm")) |v| if (v != .bool or !v.bool) return error.UnsupportedMistral5Config;

    const gdp = try reqObj(o, "gdp");
    c.gdp_n_heads = try reqU32(gdp, "n_qk_heads");
    if (try reqU32(gdp, "n_v_heads") != c.gdp_n_heads) return error.UnsupportedMistral5Config;
    c.gdp_qk_head_dim = try reqU32(gdp, "qk_head_dim");
    c.gdp_v_head_dim = try reqU32(gdp, "v_head_dim");
    c.gdp_conv_kernel = try reqU32(gdp, "conv_kernel_size");
    c.gdp_num_householder = try reqU32(gdp, "num_householder");
    if (gdp.get("decay")) |dv| if (dv == .object) {
        if (dv.object.get("activation")) |av| if (av != .string or !std.mem.eql(u8, av.string, "softplus")) return error.UnsupportedMistral5Config;
        if (dv.object.get("lower_bound")) |lb| switch (lb) {
            .null => c.gdp_decay_lower_bound = -std.math.inf(f32),
            .float => |f| c.gdp_decay_lower_bound = @floatCast(f),
            .integer => |iv| c.gdp_decay_lower_bound = @floatFromInt(iv),
            else => return error.BadMistral5Config,
        };
    };
    if (c.gdp_conv_kernel != 4 or c.gdp_qk_head_dim != 128 or c.gdp_v_head_dim != 64) return error.UnsupportedMistral5Config;

    const res = try reqObj(o, "residual");
    const wr = try reqObj(res, "wide_residual");
    c.num_residuals = try reqU32(wr, "num_residuals");
    const ret = try reqObj(wr, "retention");
    c.max_forget = try reqF32(ret, "max_forget");
    if (c.num_residuals != 3) return error.UnsupportedMistral5Config;

    if (c.head_dim != 256 or c.n_kv_heads != 1 or c.n_heads == 0 or c.n_heads % 16 != 0) return error.UnsupportedMistral5Config;
    if (c.dsa_n_heads == 0 or c.dsa_n_heads > 16 or c.dsa_head_dim != 128) return error.UnsupportedMistral5Config;
    if (c.num_shared_experts != 1 or c.dim == 0 or c.dim % 256 != 0 or c.dim > 8192) return error.UnsupportedMistral5Config;
    if (c.expert_latent_dim == 0 or c.expert_latent_dim % 256 != 0 or c.expert_latent_dim > 2048) return error.UnsupportedMistral5Config;
    if (c.expert_hidden_dim == 0 or c.expert_hidden_dim % 256 != 0) return error.UnsupportedMistral5Config;
    if (c.num_experts > 1024 or c.num_experts_per_tok == 0 or c.num_experts_per_tok > 32) return error.UnsupportedMistral5Config;
    if (c.dsa_topk == 0 or c.dsa_topk > 8192) return error.UnsupportedMistral5Config;

    const pat = try reqStr(o, "hybrid_layer_pattern");
    if (pat.len != c.n_sublayers) return error.BadMistral5Config;
    var i: usize = 0;
    while (i < pat.len) : (i += 1) {
        const ch = pat[i];
        if (ch == 'M' or ch == '*') {
            if (c.n_blocks >= c.blocks.len) return error.UnsupportedMistral5Config;
            const is_full = (ch == '*');
            const idx = if (is_full) c.n_full_attn else c.n_gdp;
            if (is_full) c.n_full_attn += 1 else c.n_gdp += 1;
            c.blocks[c.n_blocks] = .{
                .mixer_sublayer = @intCast(i),
                .ffn_sublayer = @intCast(i),
                .is_full_attn = is_full,
                .attn_idx = idx,
                .ffn_kind = .none,
                .moe_idx = 0,
                .has_indexer = is_full,
            };
            c.n_blocks += 1;
        } else if (ch == '-' or ch == 'E') {
            if (c.n_blocks == 0 or c.blocks[c.n_blocks - 1].ffn_kind != .none) return error.BadMistral5Config;
            const b = &c.blocks[c.n_blocks - 1];
            if (ch == '-') {
                b.ffn_kind = .dense;
                b.ffn_sublayer = @intCast(i);
                c.n_dense += 1;
            } else {
                b.ffn_kind = .moe;
                // Megatron/Mistral consolidated checkpoints place MoE weights under the paired mixer sublayer index.
                b.ffn_sublayer = b.mixer_sublayer;
                b.moe_idx = c.n_moe;
                c.n_moe += 1;
            }
        } else return error.BadMistral5Config;
    }

    if (o.get("mtp")) |mv| if (mv == .object) {
        const mo = mv.object;
        const nl = try reqU32(mo, "n_layers");
        const depth = try reqU32(mo, "depth");
        const is_moe = if (mo.get("is_moe")) |v| (v == .bool and v.bool) else false;
        const sc_moe = if (mo.get("shortcut_moe")) |v| (v == .bool and v.bool) else false;
        if (nl == 1 and depth >= 1 and depth <= 8 and is_moe) {
            c.has_mtp = true;
            c.mtp_n_layers = nl;
            c.mtp_depth = depth;
            c.mtp_shortcut_moe = sc_moe;
            if (mo.get("dsa")) |dv| if (dv == .object) {
                c.mtp_dsa_topk = if (dv.object.get("topk")) |_| try reqU32(dv.object, "topk") else c.dsa_topk;
            };
        }
    };

    if (o.get("vision_encoder")) |vv| if (vv == .object) {
        const vo = vv.object;
        const vh = try reqU32(vo, "hidden_size");
        const vl = try reqU32(vo, "num_hidden_layers");
        const vheads = try reqU32(vo, "num_attention_heads");
        const vi = try reqU32(vo, "intermediate_size");
        const vp = try reqU32(vo, "patch_size");
        const vm = if (vo.get("spatial_merge_size")) |_| try reqU32(vo, "spatial_merge_size") else 2;
        const vmax = if (vo.get("max_image_size")) |_| try reqU32(vo, "max_image_size") else try reqU32(vo, "image_size");
        if (vheads > 0 and vh % vheads == 0 and vp == 14 and vm == 2 and vh / vheads == 128 and vh % 256 == 0 and vi % 256 == 0 and vmax >= 28 and vmax <= 1540) {
            c.has_vision = true;
            c.vis_hidden = vh;
            c.vis_layers = vl;
            c.vis_heads = vheads;
            c.vis_head_dim = vh / vheads;
            c.vis_intermediate = vi;
            c.vis_patch = vp;
            c.vis_max_size = vmax;
            c.vis_merge = vm;
            c.vis_rope_theta = if (vo.get("rope_theta")) |_| try reqF32(vo, "rope_theta") else 10000.0;
            c.vis_img_token = if (vo.get("image_token_id")) |_| try reqU32(vo, "image_token_id") else 10;
            c.vis_img_break_token = if (vo.get("image_break_token_id")) |_| try reqU32(vo, "image_break_token_id") else 12;
            c.vis_img_end_token = if (vo.get("image_end_token_id")) |_| try reqU32(vo, "image_end_token_id") else 13;
            c.vis_pre_proj_norm = if (vo.get("add_pre_mm_projector_layer_norm")) |v| (v == .bool and v.bool) else true;
            c.vis_gelu_tanh = if (vo.get("projector_gelu_tanh_approximate")) |v| (v == .bool and v.bool) else true;
        }
    };

    return c;
}

/// Fast check for a consolidated Mistral 5 (NemoChonk) folder without config.json.
pub fn present(io: std.Io, dir: []const u8) bool {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const p_path = std.fmt.bufPrint(&buf, "{s}/params.json", .{dir}) catch return false;
    var tbuf: [std.fs.max_path_bytes]u8 = undefined;
    const t_path = std.fmt.bufPrint(&tbuf, "{s}/tekken.json", .{dir}) catch return false;
    std.Io.Dir.cwd().access(io, t_path, .{}) catch return false;
    var file = std.Io.Dir.cwd().openFile(io, p_path, .{}) catch return false;
    defer file.close(io);
    var head: [8192]u8 = undefined;
    const n = file.readPositionalAll(io, &head, 0) catch return false;
    const slice = head[0..n];
    return std.mem.indexOf(u8, slice, "\"hybrid_layer_pattern\"") != null and
        std.mem.indexOf(u8, slice, "\"wide_residual\"") != null and
        std.mem.indexOf(u8, slice, "\"gdp\"") != null;
}
