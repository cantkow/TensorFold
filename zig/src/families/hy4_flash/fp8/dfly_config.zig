//! Admission for the fixed CUDA DFly2 and DFly2.1 graphs; checkpoint metadata cannot silently change operators.
const std = @import("std");

pub const layers = [_]usize{ 25, 29, 33, 37, 41 };
pub const mask_token: u32 = 120009;
pub const drafts: usize = 5;
pub const target_topk: usize = 2048;
pub const lc_rank: usize = 128;
pub const lc_width: usize = 3072;

pub const Spec = struct {
    v21: bool = false,
    lc_rank: usize = 0,
    lc_width: usize = 0,
    lc_slots: usize = 0,
};

fn fail(why: anytype, field: []const u8) error{UnsupportedDraftConfig} {
    why.set("{s}: not supported by Hy4-flash's built-in CUDA DFly2/DFly2.1 graph", .{field});
    return error.UnsupportedDraftConfig;
}

fn integer(top: std.json.ObjectMap, key: []const u8, expected: usize, why: anytype) !void {
    const value = top.get(key) orelse return fail(why, key);
    if (value != .integer or value.integer != expected) return fail(why, key);
}

fn flagOpt(top: std.json.ObjectMap, key: []const u8, default: bool, why: anytype) !bool {
    const value = top.get(key) orelse return default;
    if (value != .bool) return fail(why, key);
    return value.bool;
}

fn sources(top: std.json.ObjectMap, key: []const u8, why: anytype) !void {
    const value = top.get(key) orelse return fail(why, key);
    if (value != .array or value.array.items.len != layers.len) return fail(why, key);
    for (value.array.items, layers) |entry, expected| {
        if (entry != .integer or entry.integer != expected) return fail(why, key);
    }
}

/// True when `top` carries full DFly2.1 logit-correction metadata (Hy4.1 checkpoints).
pub fn isFullV21(top: std.json.ObjectMap) bool {
    const fusion = top.get("dfly_mtp_fusion") orelse return false;
    if (fusion != .string or !std.mem.eql(u8, fusion.string, "fuse012")) return false;
    const lc = top.get("dfly_enable_logit_correction") orelse return false;
    if (lc != .bool or !lc.bool) return false;
    const hc = top.get("dfly_enable_hidden_correction") orelse return false;
    if (hc != .bool or hc.bool) return false;
    return top.get("dfly_logit_correction_rank") != null and top.get("dfly_logit_correction_num_slots") != null;
}

pub fn check(top: std.json.ObjectMap, c: anytype, why: anytype) !Spec {
    const count = top.get("dfly_num_hidden_layers") orelse return .{};
    if (count != .integer or count.integer < 0) return fail(why, "dfly_num_hidden_layers");
    if (count.integer == 0) return .{};
    try integer(top, "dfly_num_hidden_layers", layers.len, why);
    try integer(top, "dfly_mask_token_id", mask_token, why);
    try integer(top, "dfly_target_index_topk", target_topk, why);
    try sources(top, "dfly_target_kv_layers", why);
    try sources(top, "dfly_target_index_layer", why);
    const fusion = top.get("dfly_mtp_fusion") orelse return fail(why, "dfly_mtp_fusion");
    if (fusion != .string) return fail(why, "dfly_mtp_fusion");
    var spec: Spec = .{};
    if (std.mem.eql(u8, fusion.string, "slot0")) {
        if (!try flagOpt(top, "dfly_enable_hidden_correction", false, why)) return fail(why, "dfly_enable_hidden_correction");
        if (try flagOpt(top, "dfly_enable_logit_correction", false, why)) return fail(why, "dfly_enable_logit_correction");
    } else if (std.mem.eql(u8, fusion.string, "fuse012")) {
        if (try flagOpt(top, "dfly_enable_hidden_correction", false, why)) return fail(why, "dfly_enable_hidden_correction");
        if (!try flagOpt(top, "dfly_enable_logit_correction", false, why)) return fail(why, "dfly_enable_logit_correction");
        if (!try flagOpt(top, "dfly_sample_from_anchor", false, why)) return fail(why, "dfly_sample_from_anchor");
        if (try flagOpt(top, "dfly_has_own_lm_head", false, why)) return fail(why, "dfly_has_own_lm_head");
        try integer(top, "dfly_logit_correction_rank", lc_rank, why);
        try integer(top, "dfly_logit_correction_intermediate_size", lc_width, why);
        const slots_v = top.get("dfly_logit_correction_num_slots") orelse return fail(why, "dfly_logit_correction_num_slots");
        if (slots_v != .integer or slots_v.integer < drafts or slots_v.integer > 16) return fail(why, "dfly_logit_correction_num_slots");
        spec = .{
            .v21 = true,
            .lc_rank = lc_rank,
            .lc_width = lc_width,
            .lc_slots = @intCast(slots_v.integer),
        };
    } else {
        return fail(why, "dfly_mtp_fusion");
    }
    if (top.get("dfly_context_local_window")) |window| {
        if (window != .null and (window != .integer or window.integer != 0)) return fail(why, "dfly_context_local_window");
    }
    if (top.get("dfly_intermediate_size")) |width| {
        if (width != .integer or width.integer != 9216) return fail(why, "dfly_intermediate_size");
    }
    if (top.get("speculative_config")) |sc| {
        if (sc != .object) return fail(why, "speculative_config");
        try integer(sc.object, "num_speculative_tokens", drafts, why);
        const method = sc.object.get("method") orelse return fail(why, "speculative_config.method");
        if (method != .string or !std.mem.eql(u8, method.string, "dfly")) return fail(why, "speculative_config.method");
    }
    if (c.hidden != 3072 or c.q_lora != 1024 or c.kv_lora != 512 or c.vocab <= mask_token or
        c.indexed.count != 32 or c.indexed.nope != 192 or c.indexed.rope != 64 or c.indexed.v != 256 or
        c.indexed.theta != 10_000_000 or c.index_groups != 512 or c.index_ratio != 4)
        return fail(why, "dfly_target_geometry");
    for (layers) |layer| {
        if (layer >= c.layers or c.kind[layer] != .indexed) return fail(why, "dfly_target_kv_layers");
    }
    return spec;
}
