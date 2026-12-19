//! Zero-copy BF16 and EXL3 (2/3/4/5 bpw mcg) weight resolution for Muse Glimmer 1.5 text decoder.
const std = @import("std");
const config = @import("config.zig");
const store = @import("store.zig");

const Ref = store.Ref;

pub const Exl3Mat = struct {
    trellis: Ref,
    suh: Ref,
    svh: Ref,
    n: u32,
    k: u32,
    bits: u8, // 2, 3, 4, or 5
    ks: u64, // byte stride per K/16 row = (n/16) * ns
    ns: u64, // byte stride per N/16 col = 32 * bits
};

pub const Linear = union(enum) {
    bf16: Ref,
    exl3: Exl3Mat,
};

pub const Layer = struct {
    input_norm: Ref,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    gate_proj: Linear,
    o_proj: Linear,
    post_attn_norm: Ref,
    pre_ffn_norm: Ref,
    mlp_gate: Linear,
    mlp_up: Linear,
    mlp_down: Linear,
    post_ffn_norm: Ref,
    shared_qkvg_suh: bool = false,
    shared_gu_suh: bool = false,
};

const LoadedLinear = struct {
    lin: Linear,
    suh_bytes: ?[]const u8 = null,
};

fn loadLinear(src: store.Source, base: []const u8, n: u32, k: u32) !LoadedLinear {
    var name_buf: [288]u8 = undefined;
    const tr_name = try std.fmt.bufPrint(&name_buf, "{s}.trellis", .{base});
    if (try src.getOptional(tr_name, .i16, &.{})) |tr| {
        if (k % 128 != 0 or n % 128 != 0) return error.UnsupportedExl3Geometry;
        if (tr.rank != 3 or tr.shape[0] != k / 16 or tr.shape[1] != n / 16) return error.TensorShape;
        const d2 = tr.shape[2];
        if (d2 != 32 and d2 != 48 and d2 != 64 and d2 != 80) return error.UnsupportedExl3Bits;
        const bits: u8 = @intCast(d2 / 16);

        const mcg_name = try std.fmt.bufPrint(&name_buf, "{s}.mcg", .{base});
        if ((try src.getOptional(mcg_name, .i32, &.{})) == null) {
            std.log.err("muse_glimmer: EXL3 tensor {s} missing .mcg codebook marker", .{base});
            return error.UnsupportedExl3Codebook;
        }
        const suh_name = try std.fmt.bufPrint(&name_buf, "{s}.suh", .{base});
        const suh = try src.get(suh_name, .f16, &.{k});
        const svh_name = try std.fmt.bufPrint(&name_buf, "{s}.svh", .{base});
        const svh = try src.get(svh_name, .f16, &.{n});
        if (tr.ref.off % 4 != 0) {
            std.log.err("muse_glimmer: EXL3 trellis {s} offset {d} is not 4-byte aligned", .{ base, tr.ref.off });
            return error.MisalignedTensor;
        }
        const ns: u64 = @as(u64, bits) * 32;
        const ks: u64 = @as(u64, n / 16) * ns;
        return .{
            .lin = .{ .exl3 = .{
                .trellis = tr.ref,
                .suh = suh.ref,
                .svh = svh.ref,
                .n = n,
                .k = k,
                .bits = bits,
                .ks = ks,
                .ns = ns,
            } },
            .suh_bytes = suh.host_bytes,
        };
    }
    const w_name = try std.fmt.bufPrint(&name_buf, "{s}.weight", .{base});
    const w = try src.get(w_name, .bf16, &.{ n, k });
    return .{ .lin = .{ .bf16 = w.ref } };
}

fn sameSuh(a: LoadedLinear, b: LoadedLinear) bool {
    if (a.lin != .exl3 or b.lin != .exl3) return false;
    if (a.lin.exl3.bits != b.lin.exl3.bits) return false;
    const ab = a.suh_bytes orelse return false;
    const bb = b.suh_bytes orelse return false;
    return std.mem.eql(u8, ab, bb);
}

pub const Model = struct {
    a: std.mem.Allocator,
    c: config.Config,
    embed: Ref,
    final_norm: Ref,
    lm_head: Ref,
    layers: []Layer,
    has_exl3: bool = false,

    pub fn load(a: std.mem.Allocator, c: config.Config, src: store.Source) !Model {
        const H = c.hidden;
        const I = c.intermediate;
        const Q = c.qDim();
        const KV = c.kvDim();
        const V = c.vocab;

        // Detect canonical `model.language_model.` prefix vs text-only `model.` prefix.
        const has_lm_prefix = (try src.getOptional("model.language_model.embed_tokens.weight", .bf16, &.{ V, H })) != null;
        const pfx = if (has_lm_prefix) "model.language_model." else "model.";

        var name_buf: [256]u8 = undefined;
        const embed = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}embed_tokens.weight", .{pfx}), .bf16, &.{ V, H })).ref;
        const final_norm = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}norm.weight", .{pfx}), .bf16, &.{H})).ref;
        const lm_head = (try src.get("lm_head.weight", .bf16, &.{ V, H })).ref;

        const layers = try a.alloc(Layer, c.layers);
        errdefer a.free(layers);

        var has_exl3 = false;
        for (0..c.layers) |li| {
            const q = try loadLinear(src, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.q_proj", .{ pfx, li }), Q, H);
            const k = try loadLinear(src, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.k_proj", .{ pfx, li }), KV, H);
            const v = try loadLinear(src, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.v_proj", .{ pfx, li }), KV, H);
            const g = try loadLinear(src, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.gate_proj", .{ pfx, li }), Q, H);
            const o = try loadLinear(src, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.o_proj", .{ pfx, li }), H, Q);
            const mg = try loadLinear(src, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.gate_proj", .{ pfx, li }), I, H);
            const mu = try loadLinear(src, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.up_proj", .{ pfx, li }), I, H);
            const md = try loadLinear(src, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.down_proj", .{ pfx, li }), H, I);

            if (q.lin == .exl3 or k.lin == .exl3 or v.lin == .exl3 or g.lin == .exl3 or
                o.lin == .exl3 or mg.lin == .exl3 or mu.lin == .exl3 or md.lin == .exl3)
            {
                has_exl3 = true;
            }

            layers[li] = .{
                .input_norm = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.input_layernorm.weight", .{ pfx, li }), .bf16, &.{H})).ref,
                .q_proj = q.lin,
                .k_proj = k.lin,
                .v_proj = v.lin,
                .gate_proj = g.lin,
                .o_proj = o.lin,
                .post_attn_norm = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.post_attention_layernorm.weight", .{ pfx, li }), .bf16, &.{H})).ref,
                .pre_ffn_norm = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.pre_feedforward_layernorm.weight", .{ pfx, li }), .bf16, &.{H})).ref,
                .mlp_gate = mg.lin,
                .mlp_up = mu.lin,
                .mlp_down = md.lin,
                .post_ffn_norm = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.post_feedforward_layernorm.weight", .{ pfx, li }), .bf16, &.{H})).ref,
                .shared_qkvg_suh = sameSuh(q, k) and sameSuh(q, v) and sameSuh(q, g),
                .shared_gu_suh = sameSuh(mg, mu),
            };
        }

        return .{
            .a = a,
            .c = c,
            .embed = embed,
            .final_norm = final_norm,
            .lm_head = lm_head,
            .layers = layers,
            .has_exl3 = has_exl3,
        };
    }

    pub fn deinit(m: *Model) void {
        m.a.free(m.layers);
    }
};
