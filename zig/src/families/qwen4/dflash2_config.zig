//! Qwen4 external DFlash2 draft model config validation against the admitted Qwen4 target.
const std = @import("std");
const cfg = @import("config.zig");

pub const max_layers = 8;
pub const max_taps = 8;
pub const max_block = 16;
pub const head_dim: u32 = 128;

pub const Config = struct {
    causal: bool = true,
    hidden: u32 = 2048,
    intermediate: u32 = 6144,
    layers: u32 = 5,
    vocab: u32 = 248320,
    heads: u32 = 16,
    kv_heads: u32 = 2,
    head_dim: u32 = head_dim,
    target_layers: u32 = 40,
    block: u32 = 8,
    mask: u32 = 248077,
    window: u32 = 2048,
    group: u32 = 16,
    conv: u32 = 2,
    rank: u32 = 256,
    topk: u32 = 16,
    eps: f32 = 1e-6,
    theta: f64 = 10000000,
    taps: [max_taps]u32 = .{ 19, 23, 27, 31, 35, 0, 0, 0 },
    tap_count: u32 = 5,

    pub fn tapIds(c: *const Config) []const u32 {
        return c.taps[0..c.tap_count];
    }
    pub fn qWidth(c: *const Config) u32 {
        return c.heads * c.head_dim;
    }
    pub fn kvWidth(c: *const Config) u32 {
        return c.kv_heads * c.head_dim;
    }
    pub fn tapWidth(c: *const Config) u32 {
        return c.hidden * c.tap_count;
    }
    pub fn dynWidth(c: *const Config) u32 {
        return 2 * c.conv * (c.hidden / c.group);
    }
    pub fn ring(c: *const Config) u32 {
        return std.mem.alignForward(u32, c.window + c.block, 128);
    }
    pub fn depth(c: *const Config) u32 {
        return c.block - 1;
    }
};

fn obj(v: std.json.Value) !std.json.ObjectMap {
    return if (v == .object) v.object else error.BadDraftConfig;
}
fn uintField(o: std.json.ObjectMap, k: []const u8) !u32 {
    const v = o.get(k) orelse return error.BadDraftConfig;
    if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return error.BadDraftConfig;
    return @intCast(v.integer);
}
fn numField(o: std.json.ObjectMap, k: []const u8) !f64 {
    const v = o.get(k) orelse return error.BadDraftConfig;
    const out: f64 = switch (v) {
        .integer => |n| @floatFromInt(n),
        .float => |n| n,
        else => return error.BadDraftConfig,
    };
    return if (std.math.isFinite(out)) out else error.BadDraftConfig;
}
fn strField(o: std.json.ObjectMap, k: []const u8, want: []const u8) !void {
    const v = o.get(k) orelse return error.BadDraftConfig;
    if (v != .string or !std.mem.eql(u8, v.string, want)) return error.BadDraftConfig;
}
fn boolField(o: std.json.ObjectMap, k: []const u8, want: bool) !void {
    const v = o.get(k) orelse return error.BadDraftConfig;
    if (v != .bool or v.bool != want) return error.BadDraftConfig;
}

/// Parse and validate a DFlash2DraftModel config.json against the admitted Qwen4 target config.
pub fn parse(gpa: std.mem.Allocator, raw: []const u8, target: *const cfg.Config) !Config {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, raw, .{}) catch return error.BadDraftConfig;
    defer parsed.deinit();
    const o = try obj(parsed.value);
    const d = try obj(o.get("dflash_config") orelse return error.BadDraftConfig);
    const arch = o.get("architectures") orelse return error.BadDraftConfig;
    if (arch != .array or arch.array.items.len != 1 or arch.array.items[0] != .string or
        !std.mem.eql(u8, arch.array.items[0].string, "DFlash2DraftModel")) return error.BadDraftConfig;
    try strField(o, "model_type", "qwen3");
    try strField(o, "dtype", "bfloat16");
    try strField(o, "hidden_act", "silu");
    try boolField(o, "attention_bias", false);
    try boolField(o, "tie_word_embeddings", false);
    try boolField(o, "use_sliding_window", true);
    if (o.get("has_embed_tokens")) |v| if (v != .bool or v.bool) return error.BadDraftConfig;
    if (o.get("use_gemma_norm")) |v| if (v != .bool or v.bool) return error.BadDraftConfig;
    if (o.get("attention_sink_bias")) |v| if (v != .bool or v.bool) return error.BadDraftConfig;
    if (d.get("attention_sink_bias")) |v| if (v != .bool or v.bool) return error.BadDraftConfig;
    if (d.get("attention_mode")) |v| if (v != .string or !std.mem.eql(u8, v.string, "gqa")) return error.BadDraftConfig;
    if (d.get("output_multiplier")) |v| {
        const mult: f64 = switch (v) {
            .integer => |n| @floatFromInt(n),
            .float => |n| n,
            else => return error.BadDraftConfig,
        };
        if (mult != 1.0) return error.BadDraftConfig;
    }
    for ([_][]const u8{ "projector_type", "attention_value_scale", "final_logit_softcapping" }) |k| {
        if (d.get(k)) |v| if (v != .null) return error.BadDraftConfig;
    }
    if (try numField(o, "attention_dropout") != 0) return error.BadDraftConfig;
    const is_causal = o.get("is_causal") orelse return error.BadDraftConfig;
    if (is_causal != .bool) return error.BadDraftConfig;
    const rope = try obj(o.get("rope_parameters") orelse return error.BadDraftConfig);
    try strField(rope, "rope_type", "default");
    if (rope.get("use_fope")) |v| if (v != .bool or v.bool) return error.BadDraftConfig;
    if (rope.get("partial_rotary_factor")) |v| {
        const f: f64 = switch (v) {
            .integer => |n| @floatFromInt(n),
            .float => |n| n,
            else => return error.BadDraftConfig,
        };
        if (f != 1.0) return error.BadDraftConfig;
    }
    if (o.get("is_neox_style")) |v| if (v != .bool or !v.bool) return error.BadDraftConfig;
    if (o.get("rope_is_neox_style")) |v| if (v != .bool or !v.bool) return error.BadDraftConfig;
    if (o.get("num_target_layers")) |v| if (v != .null) {
        if (v != .integer or v.integer != @as(i64, @intCast(target.layers))) return error.DraftForAnotherTarget;
    };
    if (d.get("num_target_layers")) |v| if (v != .null) {
        if (v != .integer or v.integer != @as(i64, @intCast(target.layers))) return error.DraftForAnotherTarget;
    };

    var c = Config{
        .causal = is_causal.bool,
        .hidden = try uintField(o, "hidden_size"),
        .intermediate = try uintField(o, "intermediate_size"),
        .layers = try uintField(o, "num_hidden_layers"),
        .vocab = try uintField(o, "vocab_size"),
        .heads = try uintField(o, "num_attention_heads"),
        .kv_heads = try uintField(o, "num_key_value_heads"),
        .head_dim = try uintField(o, "head_dim"),
        .target_layers = @intCast(target.layers),
        .block = try uintField(d, "block_size"),
        .mask = try uintField(d, "mask_token_id"),
        .window = try uintField(o, "sliding_window"),
        .group = try uintField(d, "conv_group_size"),
        .conv = try uintField(d, "conv_kernel_size"),
        .rank = try uintField(d, "selector_rank"),
        .topk = try uintField(d, "selector_top_k"),
        .eps = @floatCast(try numField(o, "rms_norm_eps")),
        .theta = try numField(rope, "rope_theta"),
        .taps = @splat(0),
        .tap_count = 0,
    };
    const taps = d.get("target_layer_ids") orelse return error.BadDraftConfig;
    if (taps != .array or taps.array.items.len == 0 or taps.array.items.len > max_taps) return error.BadDraftConfig;
    c.tap_count = @intCast(taps.array.items.len);
    for (taps.array.items, 0..) |v, i| {
        if (v != .integer or v.integer < 0 or v.integer >= @as(i64, @intCast(target.layers))) return error.BadDraftConfig;
        const id: u32 = @intCast(v.integer);
        for (c.taps[0..i]) |prev| if (prev == id) return error.BadDraftConfig;
        c.taps[i] = id;
    }
    const types = o.get("layer_types") orelse return error.BadDraftConfig;
    if (types != .array or types.array.items.len != c.layers) return error.BadDraftConfig;
    for (types.array.items) |v| if (v != .string or !std.mem.eql(u8, v.string, "sliding_attention")) return error.BadDraftConfig;

    if (c.hidden != target.hidden or c.vocab != target.vocab) return error.DraftForAnotherTarget;
    if (c.layers == 0 or c.layers > max_layers or c.head_dim != head_dim) return error.BadDraftConfig;
    if (c.heads == 0 or c.kv_heads == 0 or c.heads % c.kv_heads != 0 or c.heads / c.kv_heads > 16) return error.BadDraftConfig;
    if (c.hidden % 64 != 0 or c.intermediate == 0 or c.intermediate % 64 != 0) return error.BadDraftConfig;
    if (c.group == 0 or c.hidden % c.group != 0 or c.conv != 2) return error.BadDraftConfig;
    if ((c.block != 8 and c.block != 16) or c.window < c.block or c.mask >= c.vocab) return error.BadDraftConfig;
    if (c.rank != 256 or c.topk == 0 or c.topk > 32 or c.topk > c.vocab) return error.BadDraftConfig;
    if (!std.math.isFinite(c.eps) or c.eps <= 0 or !std.math.isFinite(c.theta) or c.theta <= 0) return error.BadDraftConfig;
    if (o.get("block_size")) |v| if (v != .integer or v.integer != c.block) return error.BadDraftConfig;
    if (o.get("draft_vocab_size")) |v| if (v != .integer or v.integer != c.vocab) return error.BadDraftConfig;
    return c;
}

test "qwen4 dflash2 config: published RadixArk Qwen4-35B-A3B-Dflash2 profile parses and refuses mismatches" {
    const a = std.testing.allocator;
    const raw =
        \\{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","dtype":"bfloat16","hidden_act":"silu",
        \\"hidden_size":2048,"intermediate_size":6144,"num_hidden_layers":5,"vocab_size":248320,"draft_vocab_size":248320,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,"num_target_layers":null,"block_size":8,
        \\"is_causal":true,"attention_bias":false,"tie_word_embeddings":false,"has_embed_tokens":false,
        \\"use_gemma_norm":false,"attention_sink_bias":false,"attention_dropout":0.0,"use_sliding_window":true,
        \\"sliding_window":2048,"max_window_layers":5,"rms_norm_eps":1e-6,"rope_theta":10000000,
        \\"partial_rotary_factor":1.0,"is_neox_style":true,"rope_is_neox_style":true,
        \\"rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":1.0,"use_fope":false},
        \\"layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
        \\"dflash_config":{"block_size":8,"mask_token_id":248077,"num_target_layers":null,"attention_mode":"gqa",
        \\"conv_group_size":16,"conv_kernel_size":2,"selector_rank":256,"selector_top_k":16,"output_multiplier":1.0,
        \\"projector_type":null,"attention_value_scale":null,"final_logit_softcapping":null,"attention_sink_bias":false,
        \\"target_layer_ids":[19,23,27,31,35]}}
    ;
    var problem: cfg.Problem = .{};
    var target = try cfg.parse(a, @embedFile("fixtures/native-dense.json"), &problem);
    defer target.deinit();
    target.hidden = 2048;
    target.vocab = 248320;
    target.layers = 40;
    const c = try parse(a, raw, &target);
    try std.testing.expect(c.causal);
    try std.testing.expectEqual(@as(u32, 8), c.block);
    try std.testing.expectEqual(@as(u32, 7), c.depth());
    try std.testing.expectEqual(@as(u32, 512), c.dynWidth());
    try std.testing.expectEqual(@as(u32, 2176), c.ring());
    try std.testing.expectEqualSlices(u32, &.{ 19, 23, 27, 31, 35 }, c.tapIds());

    target.hidden = 4096;
    try std.testing.expectError(error.DraftForAnotherTarget, parse(a, raw, &target));
    target.hidden = 2048;
    target.layers = 32;
    try std.testing.expectError(error.BadDraftConfig, parse(a, raw, &target));
}
