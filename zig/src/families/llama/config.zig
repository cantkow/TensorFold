//! Llama (model_type llama) admission: dense GQA, 128-wide heads, default RoPE; `qualified` checkpoints only.
const std = @import("std");
const rope_yarn = @import("../../core/rope_yarn.zig");

pub const head_dim = 128;
pub const max_layers = 128;
pub const max_eos = 4;
/// Query heads a key head at most: a decode attention threadgroup holds a simdgroup each.
pub const max_group = 32;

pub const Error = error{
    BadLlamaConfig,
    BadLlamaContext,
    BadLlamaEos,
    UnsupportedLlamaGeometry,
    UnsupportedLlamaRotary,
    UnsupportedLlamaPrecision,
    UnqualifiedLlamaCheckpoint,
} || std.json.ParseError(std.json.Scanner);

/// What a qualified checkpoint was checked for: served on its own, or drafting for a served one.
pub const Role = enum { served, drafter };

/// The projections' storage: bf16, compressed-tensors int4 g32, TFQ5, or EXL3 (1.5..8.0 bpw Trellis).
pub const Weights = enum { bf16, int4_g32, tfq5, exl3 };

/// Smooth Llama-3 RoPE scaling parameters (HF `rope_type: "llama3"`).
pub const Llama3Rope = struct {
    factor: f64,
    low_freq_factor: f64,
    high_freq_factor: f64,
    original_max_position_embeddings: f64,
};

/// Static YaRN RoPE scaling parameters (HF `rope_type: "yarn"`).
pub const Yarn = struct { factor: f64, trained: usize };

/// Admission records for geometry-validated TFQ5, EXL3, and BF16 Qwen2 checkpoints.
pub const tfq5_qualified: Qualified = .{ .name = "TFQ5-Dense", .role = .served, .weights = .tfq5, .drafted = false, .hidden = 0, .intermediate = 0, .layers = 0, .heads = 0, .kv_heads = 0, .vocab = 0, .theta = 0, .context = 0 };
pub const exl3_qualified: Qualified = .{ .name = "EXL3-Dense", .role = .served, .weights = .exl3, .drafted = false, .hidden = 0, .intermediate = 0, .layers = 0, .heads = 0, .kv_heads = 0, .vocab = 0, .theta = 0, .context = 0 };
pub const qwen2_bf16_qualified: Qualified = .{ .name = "Qwen2-BF16", .role = .served, .weights = .bf16, .drafted = false, .hidden = 0, .intermediate = 0, .layers = 0, .heads = 0, .kv_heads = 0, .vocab = 0, .theta = 0, .context = 0 };

/// A checkpoint checked on the device, by the geometry and weights its config names.
pub const Qualified = struct {
    name: []const u8,
    role: Role,
    weights: Weights,
    drafted: bool, // served with --drafter: its drafts were measured to pay on the device; otherwise refused by name
    hidden: usize,
    intermediate: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    vocab: usize,
    theta: f64,
    context: usize,
};

/// The checkpoints the family serves; another `llama` checkpoint is refused until it has been checked the same way.
pub const qualified = [_]Qualified{
    .{ .name = "Nanbeige4.3-33B", .role = .served, .weights = .bf16, .drafted = true, .hidden = 7168, .intermediate = 22016, .layers = 52, .heads = 56, .kv_heads = 8, .vocab = 166912, .theta = 120000000, .context = 524288 },
    .{ .name = "Nanbeige4.3-33B-INT4", .role = .served, .weights = .int4_g32, .drafted = false, .hidden = 7168, .intermediate = 22016, .layers = 52, .heads = 56, .kv_heads = 8, .vocab = 166912, .theta = 120000000, .context = 524288 },
    // its drafts are checked by the served model's windows, its own logits not against HF
    .{ .name = "Nanbeige4.1-3B", .role = .drafter, .weights = .bf16, .drafted = false, .hidden = 2560, .intermediate = 10496, .layers = 32, .heads = 20, .kv_heads = 4, .vocab = 166144, .theta = 70000000, .context = 262144 },
};

/// Weights a group of the int4 projections: one bf16 scale and one 4-bit zero point each.
pub const int4_group = 32;

/// Attention's score scale, 1 / sqrt(head_dim).
pub fn headScale() f32 {
    return 1.0 / @sqrt(@as(f32, head_dim));
}

pub const Config = struct {
    hidden: usize,
    intermediate: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    vocab: usize,
    eps: f32,
    theta: f64,
    context: usize,
    weights: Weights = .bf16,
    is_qwen2: bool = false,
    tie_word_embeddings: bool = false,
    attention_bias: bool = false,
    llama3_rope: ?Llama3Rope = null,
    yarn: ?Yarn = null,
    eos: [max_eos]u32 = @splat(0),
    eos_count: usize = 0,

    pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
        const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 22));
        defer gpa.free(bytes);
        const c = if (hasTfq5Dense(gpa, io, dir))
            try parseTfq5(gpa, bytes)
        else if (hasExl3Config(gpa, bytes))
            try parseExl3(gpa, bytes)
        else if (isQwen2Config(gpa, bytes))
            try parseQwen2Bf16(gpa, bytes)
        else
            try parse(gpa, bytes);
        _ = try c.qualification();
        return c;
    }

    /// The qualified checkpoint this config names.
    pub fn qualification(c: Config) Error!*const Qualified {
        if (c.weights == .tfq5) return &tfq5_qualified;
        if (c.weights == .exl3) return &exl3_qualified;
        if (c.is_qwen2 and c.weights == .bf16) return &qwen2_bf16_qualified;
        for (&qualified) |*q| {
            if (c.weights == q.weights and c.hidden == q.hidden and c.intermediate == q.intermediate and c.layers == q.layers and c.heads == q.heads and
                c.kv_heads == q.kv_heads and c.vocab == q.vocab and c.theta == q.theta and c.context == q.context) return q;
        }
        return error.UnqualifiedLlamaCheckpoint;
    }

    pub fn queryWidth(c: Config) usize {
        return c.heads * head_dim;
    }

    pub fn kvWidth(c: Config) usize {
        return c.kv_heads * head_dim;
    }

    /// The q, k and v projections' outputs side by side in a row.
    pub fn qkvWidth(c: Config) usize {
        return c.queryWidth() + 2 * c.kvWidth();
    }

    /// Query heads a key head.
    pub fn group(c: Config) usize {
        return c.heads / c.kv_heads;
    }

    /// 1 / sqrt(head_dim), the attention scale.
    pub fn scale(_: Config) f32 {
        return headScale();
    }

    pub fn isEos(c: Config, token: u32) bool {
        for (c.eos[0..c.eos_count]) |e| if (e == token) return true;
        return false;
    }

    /// RoPE inverse frequencies [head_dim / 2] as fp32: HF's 1 / theta^(2i / head_dim), YaRN, or llama3 scaling.
    pub fn inverseFrequencies(c: Config, out: []f32) void {
        if (c.yarn) |y| {
            @memcpy(out, &rope_yarn.yarnOf(head_dim, c.theta, y.factor, y.trained).freq);
            return;
        }
        for (out, 0..) |*f, i| {
            const e: f64 = @as(f64, @floatFromInt(2 * i)) / @as(f64, head_dim);
            const inv_freq = 1.0 / std.math.pow(f64, c.theta, e);
            if (c.llama3_rope) |r| {
                const wavelen = 2.0 * std.math.pi / inv_freq;
                const high_wavelen = r.original_max_position_embeddings / r.high_freq_factor;
                const low_wavelen = r.original_max_position_embeddings / r.low_freq_factor;
                if (wavelen < high_wavelen) {
                    f.* = @floatCast(inv_freq);
                } else if (wavelen > low_wavelen) {
                    f.* = @floatCast(inv_freq / r.factor);
                } else {
                    const smooth = (r.original_max_position_embeddings / wavelen - r.low_freq_factor) / (r.high_freq_factor - r.low_freq_factor);
                    f.* = @floatCast((1.0 - smooth) * inv_freq / r.factor + smooth * inv_freq);
                }
            } else {
                f.* = @floatCast(inv_freq);
            }
        }
    }

    /// Factor cosines and sines carry before bf16 rounding: YaRN's 0.1 ln(factor) + 1, else 1.
    pub fn ropeScale(c: Config) f32 {
        const y = c.yarn orelse return 1.0;
        return rope_yarn.yarnOf(head_dim, c.theta, y.factor, y.trained).scale;
    }
};

fn object(v: std.json.Value) Error!std.json.ObjectMap {
    return if (v == .object) v.object else error.BadLlamaConfig;
}

fn number(v: std.json.Value) Error!f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => error.BadLlamaConfig,
    };
}

fn integer(o: std.json.ObjectMap, key: []const u8) Error!i64 {
    const v = o.get(key) orelse return error.BadLlamaConfig;
    return if (v == .integer) v.integer else error.BadLlamaConfig;
}

/// `key`'s integer, or `default` when absent.
fn integerOr(o: std.json.ObjectMap, key: []const u8, default: i64) Error!i64 {
    if (o.get(key) == null) return default;
    return integer(o, key);
}

fn isString(v: ?std.json.Value, expected: []const u8) bool {
    const s = v orelse return false;
    return s == .string and std.mem.eql(u8, s.string, expected);
}

/// `key` is true (absent: false).
fn isTrue(o: std.json.ObjectMap, key: []const u8) bool {
    const v = o.get(key) orelse return false;
    return v == .bool and v.bool;
}

/// A positive dimension.
fn size(o: std.json.ObjectMap, key: []const u8) Error!usize {
    const v = try integer(o, key);
    return if (v > 0) @intCast(v) else error.UnsupportedLlamaGeometry;
}

/// rope_scaling: absent, null, or the default type by either name.
fn rotary(o: std.json.ObjectMap) Error!void {
    const v = o.get("rope_scaling") orelse return;
    if (v == .null) return;
    const r = try object(v);
    const kind = r.get("rope_type") orelse r.get("type") orelse return error.UnsupportedLlamaRotary;
    if (!isString(kind, "default")) return error.UnsupportedLlamaRotary;
}

fn eosIds(v: std.json.Value, c: *Config) Error!void {
    switch (v) {
        .integer => |i| {
            if (i < 0 or i >= c.vocab or c.eos_count == c.eos.len) return error.BadLlamaEos;
            c.eos[c.eos_count] = @intCast(i);
            c.eos_count += 1;
        },
        .array => |a| for (a.items) |x| try eosIds(x, c),
        else => return error.BadLlamaEos,
    }
}

/// `o[key]` is JSON null, or absent.
fn isNull(o: std.json.ObjectMap, key: []const u8) bool {
    const v = o.get(key) orelse return true;
    return v == .null;
}

/// quantization_config: compressed-tensors' static asymmetric int4 g32 on every Linear but the head and embedding.
fn packQuantized(v: std.json.Value) Error!Weights {
    const bad = error.UnsupportedLlamaPrecision;
    const q = object(v) catch return bad;
    if (!isString(q.get("quant_method"), "compressed-tensors") or !isString(q.get("format"), "pack-quantized")) return bad;
    if (!isNull(q, "kv_cache_scheme")) return bad;
    if (q.get("quantization_status")) |s| if (!isString(s, "compressed")) return bad;
    const ignore = q.get("ignore") orelse return bad;
    if (ignore != .array or ignore.array.items.len != 2) return bad;
    var head = false;
    var embed = false;
    for (ignore.array.items) |x| {
        if (isString(x, "lm_head")) head = true else if (isString(x, "model.embed_tokens")) embed = true else return bad;
    }
    if (!head or !embed) return bad;
    const groups = object(q.get("config_groups") orelse return bad) catch return bad;
    if (groups.count() != 1) return bad;
    const g = object(groups.values()[0]) catch return bad;
    const targets = g.get("targets") orelse return bad;
    if (targets != .array or targets.array.items.len != 1 or !isString(targets.array.items[0], "Linear")) return bad;
    if (!isNull(g, "input_activations") or !isNull(g, "output_activations")) return bad;
    const w = object(g.get("weights") orelse return bad) catch return bad;
    const bits = integer(w, "num_bits") catch return bad;
    const group = integer(w, "group_size") catch return bad;
    if (bits != 4 or group != int4_group or !isString(w.get("type"), "int") or !isString(w.get("strategy"), "group")) return bad;
    const symmetric = w.get("symmetric") orelse return bad;
    if (symmetric != .bool or symmetric.bool or isTrue(w, "dynamic")) return bad;
    if (!isNull(w, "actorder") or !isNull(w, "block_structure")) return bad;
    if (w.get("zp_dtype")) |z| if (!isString(z, "torch.int8")) return bad;
    return .int4_g32;
}

pub fn parse(gpa: std.mem.Allocator, bytes: []const u8) Error!Config {
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
    defer parsed.deinit();
    const root = try object(parsed.value);
    if (!isString(root.get("model_type"), "llama")) return error.BadLlamaConfig;
    if (isTrue(root, "attention_bias") or isTrue(root, "mlp_bias") or isTrue(root, "tie_word_embeddings")) return error.UnsupportedLlamaGeometry;
    if (root.get("hidden_act")) |act| if (!isString(act, "silu")) return error.UnsupportedLlamaGeometry;
    for ([_][]const u8{ "torch_dtype", "dtype" }) |key| if (root.get(key)) |d| if (!isString(d, "bfloat16")) return error.UnsupportedLlamaPrecision;
    if (root.get("quantization") != null) return error.UnsupportedLlamaPrecision;
    const weights: Weights = if (root.get("quantization_config")) |q| try packQuantized(q) else .bf16;
    var c: Config = .{
        .hidden = try size(root, "hidden_size"),
        .intermediate = try size(root, "intermediate_size"),
        .layers = try size(root, "num_hidden_layers"),
        .heads = try size(root, "num_attention_heads"),
        .kv_heads = 0,
        .vocab = try size(root, "vocab_size"),
        .eps = @floatCast(try number(root.get("rms_norm_eps") orelse return error.BadLlamaConfig)),
        .theta = try number(root.get("rope_theta") orelse .{ .float = 10000.0 }),
        .context = 0,
        .weights = weights,
    };
    const kv_heads = try integerOr(root, "num_key_value_heads", @intCast(c.heads));
    if (kv_heads < 1 or kv_heads > c.heads) return error.UnsupportedLlamaGeometry;
    c.kv_heads = @intCast(kv_heads);
    if (try integerOr(root, "head_dim", @intCast(c.hidden / c.heads)) != head_dim) return error.UnsupportedLlamaGeometry;
    if (c.heads % c.kv_heads != 0 or c.group() > max_group) return error.UnsupportedLlamaGeometry;
    // the tensor-unit GEMM steps k by 256s; the row kernels read eight values a lane over 256
    if (c.hidden % 256 != 0 or c.intermediate % 256 != 0 or c.layers > max_layers) return error.UnsupportedLlamaGeometry;
    if (!(c.eps > 0) or !(c.theta > 0)) return error.BadLlamaConfig;
    try rotary(root);
    const context = try integer(root, "max_position_embeddings");
    if (context < 1 or context > 1 << 20) return error.BadLlamaContext;
    c.context = @intCast(context);
    try eosIds(root.get("eos_token_id") orelse return error.BadLlamaEos, &c);
    if (c.eos_count == 0) return error.BadLlamaEos;
    return c;
}

/// Returns true when `dir` holds `pw_v5_tables.bin` and at least one non-MoE `.tffp5` shard.
pub fn hasTfq5Dense(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    const tbl = std.fs.path.join(gpa, &.{ dir, "pw_v5_tables.bin" }) catch return false;
    defer gpa.free(tbl);
    var tf = std.Io.Dir.cwd().openFile(io, tbl, .{}) catch return false;
    tf.close(io);
    var dh = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return false;
    defer dh.close(io);
    var it = dh.iterate();
    while (it.next(io) catch null) |ent| {
        if (ent.kind != .file) continue;
        if (!std.mem.endsWith(u8, ent.name, ".tffp5")) continue;
        if (std.mem.startsWith(u8, ent.name, "moe_L")) continue;
        return true;
    }
    return false;
}

fn parseDenseRotary(o: std.json.ObjectMap, c: *Config) Error!void {
    const v = o.get("rope_parameters") orelse o.get("rope_scaling") orelse return;
    if (v == .null) return;
    const r = try object(v);
    const kind = r.get("rope_type") orelse r.get("type") orelse return error.UnsupportedLlamaRotary;
    if (isString(kind, "default")) return;
    if (isString(kind, "yarn")) {
        const factor = try number(r.get("factor") orelse return error.UnsupportedLlamaRotary);
        const trained = try integer(r, "original_max_position_embeddings");
        if (!(factor > 1) or trained < 1) return error.UnsupportedLlamaRotary;
        c.yarn = .{ .factor = factor, .trained = @intCast(trained) };
        return;
    }
    if (!isString(kind, "llama3")) return error.UnsupportedLlamaRotary;
    c.llama3_rope = .{
        .factor = try number(r.get("factor") orelse return error.UnsupportedLlamaRotary),
        .low_freq_factor = try number(r.get("low_freq_factor") orelse .{ .float = 1.0 }),
        .high_freq_factor = try number(r.get("high_freq_factor") orelse .{ .float = 4.0 }),
        .original_max_position_embeddings = try number(r.get("original_max_position_embeddings") orelse .{ .float = 8192.0 }),
    };
}

fn denseTheta(root: std.json.ObjectMap) Error!f64 {
    if (root.get("rope_theta")) |t| return number(t);
    if (root.get("rope_parameters")) |p| if (p == .object) if (p.object.get("rope_theta")) |t| return number(t);
    return 10000.0;
}

/// Returns true when `config.json` bytes declare `quantization_config.quant_method == "exl3"`.
pub fn hasExl3Config(gpa: std.mem.Allocator, bytes: []const u8) bool {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const qv = parsed.value.object.get("quantization_config") orelse return false;
    if (qv != .object) return false;
    const mv = qv.object.get("quant_method") orelse return false;
    return mv == .string and std.ascii.eqlIgnoreCase(mv.string, "exl3");
}

/// Returns true when `config.json` bytes describe an unquantized `qwen2` checkpoint.
pub fn isQwen2Config(gpa: std.mem.Allocator, bytes: []const u8) bool {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const root = parsed.value.object;
    return isString(root.get("model_type"), "qwen2") and root.get("quantization_config") == null and root.get("quantization") == null;
}

/// Parses a dense TFQ5 `llama` or `qwen2` config (allowing llama3 RoPE, tied embeddings, and QKV attention bias).
pub fn parseTfq5(gpa: std.mem.Allocator, bytes: []const u8) Error!Config {
    return parseDense(gpa, bytes, .tfq5);
}

/// Parses an EXL3 `llama` or `qwen2` config (allowing llama3 RoPE, tied embeddings, and QKV attention bias).
pub fn parseExl3(gpa: std.mem.Allocator, bytes: []const u8) Error!Config {
    return parseDense(gpa, bytes, .exl3);
}

/// Parses a BF16 `qwen2` config (allowing tied embeddings and QKV attention bias).
pub fn parseQwen2Bf16(gpa: std.mem.Allocator, bytes: []const u8) Error!Config {
    return parseDense(gpa, bytes, .bf16);
}

fn parseDense(gpa: std.mem.Allocator, bytes: []const u8, weights: Weights) Error!Config {
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
    defer parsed.deinit();
    const root = try object(parsed.value);
    const is_llama = isString(root.get("model_type"), "llama");
    const is_qwen2 = isString(root.get("model_type"), "qwen2");
    if (weights == .bf16) {
        if (!is_qwen2) return error.BadLlamaConfig;
        for ([_][]const u8{ "torch_dtype", "dtype" }) |key| if (root.get(key)) |d| if (!isString(d, "bfloat16")) return error.UnsupportedLlamaPrecision;
        if (root.get("quantization") != null or root.get("quantization_config") != null) return error.UnsupportedLlamaPrecision;
    } else if (!is_llama and !is_qwen2) return error.BadLlamaConfig;
    if (isTrue(root, "mlp_bias")) return error.UnsupportedLlamaGeometry;
    if (root.get("hidden_act")) |act| if (!isString(act, "silu")) return error.UnsupportedLlamaGeometry;
    const attn_bias = if (root.get("attention_bias")) |v| (v == .bool and v.bool) else is_qwen2;
    var c: Config = .{
        .hidden = try size(root, "hidden_size"),
        .intermediate = try size(root, "intermediate_size"),
        .layers = try size(root, "num_hidden_layers"),
        .heads = try size(root, "num_attention_heads"),
        .kv_heads = 0,
        .vocab = try size(root, "vocab_size"),
        .eps = @floatCast(try number(root.get("rms_norm_eps") orelse return error.BadLlamaConfig)),
        .theta = try denseTheta(root),
        .context = 0,
        .weights = weights,
        .is_qwen2 = is_qwen2,
        .tie_word_embeddings = isTrue(root, "tie_word_embeddings"),
        .attention_bias = attn_bias,
    };
    try parseDenseRotary(root, &c);
    const kv_heads = try integerOr(root, "num_key_value_heads", @intCast(c.heads));
    if (kv_heads < 1 or kv_heads > c.heads) return error.UnsupportedLlamaGeometry;
    c.kv_heads = @intCast(kv_heads);
    if (try integerOr(root, "head_dim", @intCast(c.hidden / c.heads)) != head_dim) return error.UnsupportedLlamaGeometry;
    if (c.heads % c.kv_heads != 0 or c.group() > max_group) return error.UnsupportedLlamaGeometry;
    const inter_align: usize = if (weights == .bf16) 256 else 128;
    if (c.hidden % 256 != 0 or c.intermediate % inter_align != 0 or c.layers > max_layers) return error.UnsupportedLlamaGeometry;
    if (!(c.eps > 0) or !(c.theta > 0)) return error.BadLlamaConfig;
    const context = try integer(root, "max_position_embeddings");
    if (context < 1 or context > 1 << 20) return error.BadLlamaContext;
    c.context = @intCast(context);
    try eosIds(root.get("eos_token_id") orelse return error.BadLlamaEos, &c);
    if (c.eos_count == 0) return error.BadLlamaEos;
    return c;
}
