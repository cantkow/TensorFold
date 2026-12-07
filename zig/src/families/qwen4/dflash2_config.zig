//! Configuration parser for Qwen4 causal DFlash2 drafters (`DFlash2DraftModel`).
const std = @import("std");
const cfg = @import("config.zig");

pub const max_layers = 8;
pub const max_taps = 5;
pub const max_block = 8;

pub const Config = struct {
    layers: u32,
    hidden: u32,
    inter: u32,
    vocab: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    window: u32,
    block: u32,
    mask: u32,
    group: u32,
    rank: u32,
    top_k: u32,
    causal: bool,
    eps: f32,
    theta: f32,
    taps: [max_taps]u32,
    tap_count: u32,

    pub fn ring(c: *const Config) u32 {
        return std.mem.alignForward(u32, c.window + c.block, 128);
    }

    pub fn parse(a: std.mem.Allocator, io: std.Io, dir: []const u8, target: *const cfg.Config, why: *cfg.Problem) !Config {
        const path = try std.fs.path.join(a, &.{ dir, "config.json" });
        defer a.free(path);
        const raw = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20)) catch return why.reject("drafter config.json");
        defer a.free(raw);
        var doc = std.json.parseFromSlice(std.json.Value, a, raw, .{}) catch return why.reject("drafter config.json");
        defer doc.deinit();
        if (doc.value != .object) return why.reject("drafter config.json");
        const o = doc.value.object;
        const arch = o.get("architectures") orelse return why.reject("drafter architectures");
        if (arch != .array or arch.array.items.len != 1 or arch.array.items[0] != .string or !std.mem.eql(u8, arch.array.items[0].string, "DFlash2DraftModel"))
            return why.reject("DFlash2DraftModel required");
        const dc_v = o.get("dflash_config") orelse return why.reject("dflash_config");
        if (dc_v != .object) return why.reject("dflash_config");
        const dc = dc_v.object;
        const taps_v = dc.get("target_layer_ids") orelse return why.reject("target_layer_ids");
        if (taps_v != .array or taps_v.array.items.len == 0 or taps_v.array.items.len > max_taps) return why.reject("target_layer_ids");
        var taps: [max_taps]u32 = @splat(0);
        for (taps_v.array.items, 0..) |v, i| {
            if (v != .integer or v.integer < 0 or @as(usize, @intCast(v.integer)) + 1 >= target.layers) return why.reject("target_layer_ids");
            taps[i] = @intCast(v.integer);
        }
        const c: Config = .{
            .layers = try reqInt(o, "num_hidden_layers", why),
            .hidden = try reqInt(o, "hidden_size", why),
            .inter = try reqInt(o, "intermediate_size", why),
            .vocab = try reqInt(o, "vocab_size", why),
            .heads = try reqInt(o, "num_attention_heads", why),
            .kv_heads = try reqInt(o, "num_key_value_heads", why),
            .head_dim = try reqInt(o, "head_dim", why),
            .window = try reqInt(o, "sliding_window", why),
            .block = try reqInt(dc, "block_size", why),
            .mask = try reqInt(dc, "mask_token_id", why),
            .group = try reqInt(dc, "conv_group_size", why),
            .rank = try reqInt(dc, "selector_rank", why),
            .top_k = try reqInt(dc, "selector_top_k", why),
            .causal = if (o.get("is_causal")) |v| (v == .bool and v.bool) else false,
            .eps = try optFlt(o, "rms_norm_eps", null, why),
            .theta = try optFlt(o, "rope_theta", 1e7, why),
            .taps = taps,
            .tap_count = @intCast(taps_v.array.items.len),
        };
        if (c.layers > max_layers or c.hidden != target.hidden or c.vocab != target.vocab or c.head_dim != 128 or
            c.block < 2 or c.block > max_block or c.rank != 256 or c.top_k > 32 or c.heads % c.kv_heads != 0 or c.hidden % c.group != 0)
            return why.reject("unsupported DFlash2 geometry");
        return c;
    }

    fn reqInt(m: std.json.ObjectMap, k: []const u8, w: *cfg.Problem) !u32 {
        const v = m.get(k) orelse return w.reject(k);
        if (v != .integer or v.integer <= 0) return w.reject(k);
        return @intCast(v.integer);
    }

    fn optFlt(m: std.json.ObjectMap, k: []const u8, def: ?f32, w: *cfg.Problem) !f32 {
        const v = m.get(k) orelse return def orelse w.reject(k);
        return switch (v) {
            .integer => |i| @floatFromInt(i),
            .float => |x| @floatCast(x),
            else => def orelse w.reject(k),
        };
    }
};
