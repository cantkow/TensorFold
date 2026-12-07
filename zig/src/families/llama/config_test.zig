//! Unit tests for Llama and Qwen2 BF16/INT4/TFQ5/EXL3 config admission and RoPE tables.
const std = @import("std");
const cfg = @import("config.zig");

const fixture = @embedFile("fixtures/config.json");
const fixture_int4 = @embedFile("fixtures/config-int4.json");

test "Nanbeige4.3-33B's config is admitted with its geometry, context and end token" {
    const c = try cfg.parse(std.testing.allocator, fixture);
    try std.testing.expectEqual(@as(usize, 7168), c.hidden);
    try std.testing.expectEqual(@as(usize, 22016), c.intermediate);
    try std.testing.expectEqual(@as(usize, 52), c.layers);
    try std.testing.expectEqual(@as(usize, 56), c.heads);
    try std.testing.expectEqual(@as(usize, 8), c.kv_heads);
    try std.testing.expectEqual(@as(usize, 166912), c.vocab);
    try std.testing.expectEqual(@as(usize, 9216), c.qkvWidth());
    try std.testing.expectEqual(@as(usize, 7), c.group());
    try std.testing.expectEqual(@as(f32, 1e-5), c.eps);
    try std.testing.expectEqual(@as(f64, 120000000), c.theta);
    try std.testing.expectEqual(@as(usize, 524288), c.context);
    try std.testing.expectEqualSlices(u32, &.{166101}, c.eos[0..c.eos_count]);
    try std.testing.expect(c.isEos(166101) and !c.isEos(166100));
}

test "only the qualified checkpoint is admitted: a llama of another geometry parses but is refused" {
    const gpa = std.testing.allocator;
    const c = try cfg.parse(gpa, fixture);
    try std.testing.expectEqualStrings("Nanbeige4.3-33B", (try c.qualification()).name);
    const cases = .{
        .{ "\"hidden_size\": 7168", "\"hidden_size\": 4096" },
        .{ "\"num_hidden_layers\": 52", "\"num_hidden_layers\": 32" },
        .{ "\"num_key_value_heads\": 8", "\"num_key_value_heads\": 7" },
        .{ "\"rope_theta\": 120000000", "\"rope_theta\": 500000" },
        .{ "\"max_position_embeddings\": 524288", "\"max_position_embeddings\": 131072" },
    };
    inline for (cases) |k| {
        const bytes = try std.mem.replaceOwned(u8, gpa, fixture, k[0], k[1]);
        defer gpa.free(bytes);
        try std.testing.expect(!std.mem.eql(u8, bytes, fixture));
        const d = try cfg.parse(gpa, bytes);
        try std.testing.expectError(error.UnqualifiedLlamaCheckpoint, d.qualification());
    }
}

test "Nanbeige4.1-3B's geometry is admitted as a drafter, not as a served model" {
    const gpa = std.testing.allocator;
    var bytes = try gpa.dupe(u8, fixture);
    defer gpa.free(bytes);
    const geometry = .{
        .{ "\"hidden_size\": 7168", "\"hidden_size\": 2560" },
        .{ "\"intermediate_size\": 22016", "\"intermediate_size\": 10496" },
        .{ "\"num_hidden_layers\": 52", "\"num_hidden_layers\": 32" },
        .{ "\"num_attention_heads\": 56", "\"num_attention_heads\": 20" },
        .{ "\"num_key_value_heads\": 8", "\"num_key_value_heads\": 4" },
        .{ "\"vocab_size\": 166912", "\"vocab_size\": 166144" },
        .{ "\"rope_theta\": 120000000", "\"rope_theta\": 70000000" },
        .{ "\"max_position_embeddings\": 524288", "\"max_position_embeddings\": 262144" },
    };
    inline for (geometry) |k| {
        const next = try std.mem.replaceOwned(u8, gpa, bytes, k[0], k[1]);
        try std.testing.expect(!std.mem.eql(u8, next, bytes));
        gpa.free(bytes);
        bytes = next;
    }
    const q = try (try cfg.parse(gpa, bytes)).qualification();
    try std.testing.expectEqualStrings("Nanbeige4.1-3B", q.name);
    try std.testing.expectEqual(cfg.Role.drafter, q.role);
}

test "other layouts are refused by name" {
    const gpa = std.testing.allocator;
    const cases = .{
        .{ "\"hidden_act\": \"silu\"", "\"hidden_act\": \"gelu\"", error.UnsupportedLlamaGeometry },
        .{ "\"head_dim\": 128", "\"head_dim\": 64", error.UnsupportedLlamaGeometry },
        .{ "\"tie_word_embeddings\": false", "\"tie_word_embeddings\": true", error.UnsupportedLlamaGeometry },
        .{ "\"attention_bias\": false", "\"attention_bias\": true", error.UnsupportedLlamaGeometry },
        .{ "\"num_key_value_heads\": 8", "\"num_key_value_heads\": 3", error.UnsupportedLlamaGeometry },
        .{ "\"num_key_value_heads\": 8", "\"num_key_value_heads\": -1", error.UnsupportedLlamaGeometry },
        .{ "\"num_key_value_heads\": 8", "\"num_key_value_heads\": 112", error.UnsupportedLlamaGeometry },
        .{ "\"eos_token_id\": 166101", "\"eos_token_id\": [166101, 166102, 166103, 166104, 166105]", error.BadLlamaEos },
        .{ "\"rope_scaling\": null", "\"rope_scaling\": {\"rope_type\": \"llama3\", \"factor\": 8.0}", error.UnsupportedLlamaRotary },
        .{ "\"torch_dtype\": \"bfloat16\"", "\"torch_dtype\": \"float16\"", error.UnsupportedLlamaPrecision },
        .{ "\"torch_dtype\": \"bfloat16\"", "\"torch_dtype\": \"bfloat16\", \"quantization\": {\"bits\": 4, \"group_size\": 64}", error.UnsupportedLlamaPrecision },
        .{ "\"model_type\": \"llama\"", "\"model_type\": \"mistral\"", error.BadLlamaConfig },
        .{ "\"max_position_embeddings\": 524288", "\"max_position_embeddings\": 0", error.BadLlamaContext },
    };
    inline for (cases) |c| {
        const bytes = try std.mem.replaceOwned(u8, gpa, fixture, c[0], c[1]);
        defer gpa.free(bytes);
        try std.testing.expect(!std.mem.eql(u8, bytes, fixture));
        try std.testing.expectError(c[2], cfg.parse(gpa, bytes));
    }
}

test "Nanbeige4.3-33B-INT4's pack-quantized config is admitted as int4 groups of 32, the bf16 release as bf16" {
    const gpa = std.testing.allocator;
    const c = try cfg.parse(gpa, fixture_int4);
    try std.testing.expectEqual(cfg.Weights.int4_g32, c.weights);
    try std.testing.expectEqualStrings("Nanbeige4.3-33B-INT4", (try c.qualification()).name);
    const r = try cfg.parse(gpa, fixture);
    try std.testing.expectEqual(cfg.Weights.bf16, r.weights);
    var swapped = r;
    swapped.weights = .int4_g32;
    try std.testing.expectEqualStrings("Nanbeige4.3-33B-INT4", (try swapped.qualification()).name);
    swapped.weights = .bf16;
    swapped.hidden = 4096;
    try std.testing.expectError(error.UnqualifiedLlamaCheckpoint, swapped.qualification());
}

test "other compressed-tensors schemes are refused by name" {
    const gpa = std.testing.allocator;
    const cases = .{
        .{ "\"group_size\": 32", "\"group_size\": 128" },
        .{ "\"num_bits\": 4", "\"num_bits\": 8" },
        .{ "\"symmetric\": false", "\"symmetric\": true" },
        .{ "\"dynamic\": false", "\"dynamic\": true" },
        .{ "\"strategy\": \"group\"", "\"strategy\": \"channel\"" },
        .{ "\"type\": \"int\"", "\"type\": \"float\"" },
        .{ "\"actorder\": null", "\"actorder\": \"group\"" },
        .{ "\"format\": \"pack-quantized\"", "\"format\": \"int-quantized\"" },
        .{ "\"quant_method\": \"compressed-tensors\"", "\"quant_method\": \"gptq\"" },
        .{ "\"kv_cache_scheme\": null", "\"kv_cache_scheme\": {\"num_bits\": 8}" },
        .{ "\"input_activations\": null", "\"input_activations\": {\"num_bits\": 8}" },
        .{ "\"lm_head\",", "\"lm_head\", \"model.layers.0.mlp.down_proj\"," },
        .{ "\"lm_head\",", "" },
        .{ "\"quantization_status\": \"compressed\"", "\"quantization_status\": \"frozen\"" },
    };
    inline for (cases) |k| {
        const bytes = try std.mem.replaceOwned(u8, gpa, fixture_int4, k[0], k[1]);
        defer gpa.free(bytes);
        try std.testing.expect(!std.mem.eql(u8, bytes, fixture_int4));
        try std.testing.expectError(error.UnsupportedLlamaPrecision, cfg.parse(gpa, bytes));
    }
}

test "absent fields take HF's defaults: head_dim from the hidden size, every head its own key head, default rope" {
    const gpa = std.testing.allocator;
    const bare = try std.mem.replaceOwned(u8, gpa, fixture, "  \"head_dim\": 128,\n", "");
    defer gpa.free(bare);
    const c = try cfg.parse(gpa, bare);
    try std.testing.expectEqual(@as(usize, 56), c.heads);
    const every = try std.mem.replaceOwned(u8, gpa, bare, "  \"num_key_value_heads\": 8,\n", "");
    defer gpa.free(every);
    const d = try cfg.parse(gpa, every);
    try std.testing.expectEqual(@as(usize, 56), d.kv_heads);
    const typed = try std.mem.replaceOwned(u8, gpa, bare, "\"rope_scaling\": null", "\"rope_scaling\": {\"type\": \"default\"}");
    defer gpa.free(typed);
    _ = try cfg.parse(gpa, typed);
}

test "RoPE's inverse frequencies: 1 at the first pair, falling to theta^-(1 - 1/64)" {
    const c = try cfg.parse(std.testing.allocator, fixture);
    var f: [cfg.head_dim / 2]f32 = undefined;
    c.inverseFrequencies(&f);
    try std.testing.expectEqual(@as(f32, 1), f[0]);
    try std.testing.expect(f[1] < 1 and f[63] > 0 and f[63] < f[62]);
    try std.testing.expectApproxEqRel(@as(f32, @floatCast(std.math.pow(f64, 120000000.0, -126.0 / 128.0))), f[63], 1e-6);
}

test "Qwen2 BF16, EXL3, and YaRN configs parse and qualify with tied embeddings and attention bias" {
    const gpa = std.testing.allocator;
    const qwen2_bf16 = "{\"model_type\":\"qwen2\",\"torch_dtype\":\"bfloat16\",\"hidden_act\":\"silu\",\"hidden_size\":1536,\"intermediate_size\":8960,\"num_hidden_layers\":28,\"num_attention_heads\":12,\"num_key_value_heads\":2,\"vocab_size\":151936,\"rms_norm_eps\":1e-6,\"rope_theta\":1000000.0,\"max_position_embeddings\":32768,\"tie_word_embeddings\":true,\"eos_token_id\":151645}";
    try std.testing.expect(cfg.isQwen2Config(gpa, qwen2_bf16) and !cfg.hasExl3Config(gpa, qwen2_bf16));
    const qb = try cfg.parseQwen2Bf16(gpa, qwen2_bf16);
    try std.testing.expect(qb.is_qwen2 and qb.tie_word_embeddings and qb.attention_bias and qb.weights == .bf16);
    try std.testing.expectEqualStrings("Qwen2-BF16", (try qb.qualification()).name);
    const qwen2_yarn = "{\"model_type\":\"qwen2\",\"dtype\":\"bfloat16\",\"hidden_act\":\"silu\",\"hidden_size\":3584,\"intermediate_size\":18944,\"num_hidden_layers\":28,\"num_attention_heads\":28,\"num_key_value_heads\":4,\"vocab_size\":152064,\"rms_norm_eps\":1e-6,\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":4.0,\"original_max_position_embeddings\":8192,\"rope_theta\":10000.0},\"max_position_embeddings\":32768,\"tie_word_embeddings\":false,\"eos_token_id\":151645,\"quantization_config\":{\"quant_method\":\"exl3\",\"bits\":4.0}}";
    try std.testing.expect(cfg.hasExl3Config(gpa, qwen2_yarn) and !cfg.isQwen2Config(gpa, qwen2_yarn));
    const qe = try cfg.parseExl3(gpa, qwen2_yarn);
    try std.testing.expect(qe.weights == .exl3 and qe.attention_bias and qe.yarn != null);
    try std.testing.expectEqual(@as(u32, 0x3f91be9c), @as(u32, @bitCast(qe.ropeScale())));
    var inv: [cfg.head_dim / 2]f32 = undefined;
    qe.inverseFrequencies(&inv);
    try std.testing.expectEqual(@as(u32, 0x3f800000), @as(u32, @bitCast(inv[0])));
    try std.testing.expectEqual(@as(u32, 0x37f22ce2), @as(u32, @bitCast(inv[63])));
}
