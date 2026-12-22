//! Direct safetensors loader for Ideogram 4.6 dev DiT on Metal (shared BF16 buffers with fused qkv / w13).
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const cfg = @import("config.zig");

const H = cfg.hidden;
const F = cfg.mlp_width;
const A = cfg.adaln_dim;

pub const BlockWeights = struct {
    norm_1: mtl.Buffer,
    norm_2: mtl.Buffer,
    ffn_norm_1: mtl.Buffer,
    ffn_norm_2: mtl.Buffer,
    adaln_w: mtl.Buffer, // [4 * H, 512] bf16
    adaln_b: mtl.Buffer, // [4 * H] bf16
    norm_q: mtl.Buffer,
    norm_k: mtl.Buffer,
    qkv: mtl.Buffer, // [3 * H, H] bf16
    to_out: mtl.Buffer, // [H, H] bf16
    w13: mtl.Buffer, // [2 * F, H] bf16
    w2: mtl.Buffer, // [H, F] bf16
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    buffers: std.ArrayList(mtl.Buffer) = .empty,

    input_proj_w: mtl.Buffer = undefined,
    input_proj_b: mtl.Buffer = undefined,
    ref_latent_proj_w: mtl.Buffer = undefined,
    ref_latent_proj_b: mtl.Buffer = undefined,
    llm_cond_norm: mtl.Buffer = undefined,
    llm_cond_proj_w: mtl.Buffer = undefined,
    llm_cond_proj_b: mtl.Buffer = undefined,
    t_mlp_in_w: mtl.Buffer = undefined,
    t_mlp_in_b: mtl.Buffer = undefined,
    t_mlp_out_w: mtl.Buffer = undefined,
    t_mlp_out_b: mtl.Buffer = undefined,
    adaln_proj_w: mtl.Buffer = undefined,
    adaln_proj_b: mtl.Buffer = undefined,
    img_ind_emb: mtl.Buffer = undefined,
    ref_ind_emb: mtl.Buffer = undefined,
    final_norm_mod_w: mtl.Buffer = undefined,
    final_norm_mod_b: mtl.Buffer = undefined,
    final_lin_w: mtl.Buffer = undefined,
    final_lin_b: mtl.Buffer = undefined,

    blocks: [cfg.layers]BlockWeights = undefined,
    bytes: u64 = 0,

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |b| b.deinit();
        w.buffers.deinit(w.gpa);
        w.gpa.destroy(w);
    }

    fn allocBuf(w: *Weights, device: mtl.Device, byte_len: usize) !mtl.Buffer {
        const b = try device.buffer(byte_len, mtl.ResourceOptions.shared);
        errdefer b.deinit();
        try w.buffers.append(w.gpa, b);
        w.bytes += byte_len;
        return b;
    }

    fn take(w: *Weights, device: mtl.Device, ck: *core.Checkpoint, name: []const u8, shape: []const usize) !mtl.Buffer {
        const t = try ck.get(name);
        if (t.dtype != .bf16 or t.rank != shape.len or !std.mem.eql(usize, t.shape[0..t.rank], shape)) {
            std.log.err("ideogram46 metal: tensor {s} shape/dtype mismatch (rank={d})", .{ name, t.rank });
            return error.UnexpectedTensor;
        }
        const b = try w.allocBuf(device, t.bytes.len);
        @memcpy(b.contents()[0..t.bytes.len], t.bytes);
        return b;
    }

    fn takeFused(
        w: *Weights,
        device: mtl.Device,
        ck: *core.Checkpoint,
        names_list: []const []const u8,
        rows_each: usize,
        cols: usize,
    ) !mtl.Buffer {
        const each_bytes = rows_each * cols * 2;
        const total = names_list.len * each_bytes;
        const b = try w.allocBuf(device, total);
        const dst = b.contents();
        for (names_list, 0..) |nm, idx| {
            const t = try ck.get(nm);
            if (t.dtype != .bf16 or t.rank != 2 or t.shape[0] != rows_each or t.shape[1] != cols or t.bytes.len != each_bytes) {
                std.log.err("ideogram46 metal: fused tensor {s} mismatch", .{nm});
                return error.UnexpectedTensor;
            }
            @memcpy(dst[idx * each_bytes ..][0..each_bytes], t.bytes);
        }
        return b;
    }
};

pub fn load(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dit_dir: []const u8) !*Weights {
    var ck: core.Checkpoint = .{ .gpa = gpa, .io = io };
    defer ck.close();

    const shards = [_][]const u8{
        "diffusion_pytorch_model-00001-of-00002.safetensors",
        "diffusion_pytorch_model-00002-of-00002.safetensors",
    };
    for (shards) |sh| try ck.add(dit_dir, sh);

    const w = try gpa.create(Weights);
    errdefer gpa.destroy(w);
    w.* = .{ .gpa = gpa };
    errdefer {
        for (w.buffers.items) |b| b.deinit();
        w.buffers.deinit(gpa);
    }

    w.input_proj_w = try w.take(device, &ck, "input_proj.weight", &.{ H, cfg.in_channels });
    w.input_proj_b = try w.take(device, &ck, "input_proj.bias", &.{H});
    w.ref_latent_proj_w = try w.take(device, &ck, "ref_latent_proj.weight", &.{ H, cfg.ref_in_channels });
    w.ref_latent_proj_b = try w.take(device, &ck, "ref_latent_proj.bias", &.{H});
    w.llm_cond_norm = try w.take(device, &ck, "llm_cond_norm.weight", &.{cfg.llm_features_dim});
    w.llm_cond_proj_w = try w.take(device, &ck, "llm_cond_proj.weight", &.{ H, cfg.llm_features_dim });
    w.llm_cond_proj_b = try w.take(device, &ck, "llm_cond_proj.bias", &.{H});

    w.t_mlp_in_w = try w.take(device, &ck, "t_embedding.mlp_in.weight", &.{ H, H });
    w.t_mlp_in_b = try w.take(device, &ck, "t_embedding.mlp_in.bias", &.{H});
    w.t_mlp_out_w = try w.take(device, &ck, "t_embedding.mlp_out.weight", &.{ H, H });
    w.t_mlp_out_b = try w.take(device, &ck, "t_embedding.mlp_out.bias", &.{H});
    w.adaln_proj_w = try w.take(device, &ck, "adaln_proj.weight", &.{ A, H });
    w.adaln_proj_b = try w.take(device, &ck, "adaln_proj.bias", &.{A});

    w.img_ind_emb = try w.take(device, &ck, "embed_image_indicator.weight", &.{ 2, H });
    w.ref_ind_emb = try w.take(device, &ck, "reference_latent_indicator.weight", &.{ 2, H });

    w.final_norm_mod_w = try w.take(device, &ck, "final_layer.adaln_modulation.weight", &.{ H, A });
    w.final_norm_mod_b = try w.take(device, &ck, "final_layer.adaln_modulation.bias", &.{H});
    w.final_lin_w = try w.take(device, &ck, "final_layer.linear.weight", &.{ cfg.in_channels, H });
    w.final_lin_b = try w.take(device, &ck, "final_layer.linear.bias", &.{cfg.in_channels});

    var n0: [128]u8 = undefined;
    var n1: [128]u8 = undefined;
    var n2: [128]u8 = undefined;
    for (0..cfg.layers) |i| {
        w.blocks[i] = .{
            .norm_1 = try w.take(device, &ck, try std.fmt.bufPrint(&n0, "layers.{d}.attention_norm1.weight", .{i}), &.{H}),
            .norm_2 = try w.take(device, &ck, try std.fmt.bufPrint(&n0, "layers.{d}.attention_norm2.weight", .{i}), &.{H}),
            .ffn_norm_1 = try w.take(device, &ck, try std.fmt.bufPrint(&n0, "layers.{d}.ffn_norm1.weight", .{i}), &.{H}),
            .ffn_norm_2 = try w.take(device, &ck, try std.fmt.bufPrint(&n0, "layers.{d}.ffn_norm2.weight", .{i}), &.{H}),
            .adaln_w = try w.take(device, &ck, try std.fmt.bufPrint(&n0, "layers.{d}.adaln_modulation.weight", .{i}), &.{ 4 * H, A }),
            .adaln_b = try w.take(device, &ck, try std.fmt.bufPrint(&n0, "layers.{d}.adaln_modulation.bias", .{i}), &.{4 * H}),
            .norm_q = try w.take(device, &ck, try std.fmt.bufPrint(&n0, "layers.{d}.attention.norm_q.weight", .{i}), &.{cfg.head_dim}),
            .norm_k = try w.take(device, &ck, try std.fmt.bufPrint(&n0, "layers.{d}.attention.norm_k.weight", .{i}), &.{cfg.head_dim}),
            .qkv = try w.takeFused(device, &ck, &.{
                try std.fmt.bufPrint(&n0, "layers.{d}.attention.to_q.weight", .{i}),
                try std.fmt.bufPrint(&n1, "layers.{d}.attention.to_k.weight", .{i}),
                try std.fmt.bufPrint(&n2, "layers.{d}.attention.to_v.weight", .{i}),
            }, H, H),
            .to_out = try w.take(device, &ck, try std.fmt.bufPrint(&n0, "layers.{d}.attention.to_out.0.weight", .{i}), &.{ H, H }),
            .w13 = try w.takeFused(device, &ck, &.{
                try std.fmt.bufPrint(&n0, "layers.{d}.feed_forward.w1.weight", .{i}),
                try std.fmt.bufPrint(&n1, "layers.{d}.feed_forward.w3.weight", .{i}),
            }, F, H),
            .w2 = try w.take(device, &ck, try std.fmt.bufPrint(&n0, "layers.{d}.feed_forward.w2.weight", .{i}), &.{ H, F }),
        };
    }
    return w;
}
