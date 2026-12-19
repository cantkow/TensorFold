//! Mistral 5 Metal scratch buffers, slot states, and GDP chunked WY workspace layout.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const cfg = @import("config.zig");
const mdl = @import("model.zig");
const krn = @import("kernels.zig");
const Config = cfg.Config;
const Allocator = std.mem.Allocator;

pub const gpu_rows: u32 = 2048;
pub const max_verify_rows: u32 = 16;
pub const max_mqa_splits: u32 = 32;
pub const dsa_batch_rows: u32 = 128;
pub const max_topk_parts: u32 = 80;
pub const max_vis_patches: u32 = 110 * 110;
pub const shared_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

pub const InitOptions = struct {
    load_mtp: bool = true,
    mtp_depth: ?u32 = null,
    load_vision: bool = false,
    vis_image_tokens: u32 = 4096,
};

pub fn align256(x: u64) u64 {
    return (x + 255) & ~@as(u64, 255);
}

pub fn gdpChunkLayout(c: *const Config, rows: u32, nc: u32) struct { args: krn.GdpChunkArgs, total: usize } {
    const H: u64 = c.gdp_n_heads;
    const s_pad: u64 = @as(u64, nc) * 64;
    var off: u64 = 0;
    const off_q = off;
    off = align256(off + H * s_pad * 128 * 2);
    const off_k = off;
    off = align256(off + H * s_pad * 128 * 2);
    const off_v = off;
    off = align256(off + H * s_pad * 64 * 2);
    const off_w = off;
    off = align256(off + H * s_pad * 128 * 2);
    const off_u = off;
    off = align256(off + H * s_pad * 64 * 2);
    const off_kdt = off;
    off = align256(off + H * nc * 128 * 64 * 2);
    const off_m = off;
    off = align256(off + H * nc * 64 * 64 * 2);
    const off_lg = off;
    off = align256(off + H * s_pad * 4);
    const off_bt = off;
    off = align256(off + H * s_pad * 4);
    const off_gend = off;
    off = align256(off + H * nc * 4);
    return .{
        .args = .{
            .rows = rows,
            .n_heads = c.gdp_n_heads,
            .q_dim = c.gdpQDim(),
            .k_dim = c.gdpKDim(),
            .qkv_c = c.gdpQkvDim(),
            .qkv_stride = c.gdpQkvDim() + c.gdpOutDim(),
            .db_stride = c.gdp_n_heads * (1 + c.gdp_num_householder),
            .nc = nc,
            .decay_lower_bound = c.gdp_decay_lower_bound,
            .off_q = off_q,
            .off_k = off_k,
            .off_v = off_v,
            .off_w = off_w,
            .off_u = off_u,
            .off_kdt = off_kdt,
            .off_m = off_m,
            .off_lg = off_lg,
            .off_bt = off_bt,
            .off_gend = off_gend,
        },
        .total = @intCast(off),
    };
}

pub const VisSpan = struct {
    at: u32,
    tokens: u32,
    src_off: u32,
};

pub const SlotState = struct {
    stream: ?*lanes.Stream = null,
    pos: u32 = 0,
    ssm: mtl.Buffer, // [n_gdp, H, 64, 128] f32
    conv: mtl.Buffer, // [n_gdp, qkv_c, 3] bf16
    ssm_hist: ?mtl.Buffer = null, // [max_verify_rows - 1, ssm_slot_bytes]
    conv_hist: ?mtl.Buffer = null, // [max_verify_rows - 1, conv_slot_bytes]
    k_cache: mtl.Buffer, // [n_full_attn, max_ctx, 256] bf16
    v_cache: mtl.Buffer, // [n_full_attn, max_ctx, 256] bf16
    ik_cache: mtl.Buffer, // [n_full_attn, max_ctx, 128] bf16 (or int8 when ik_q8)
    ik_scale: ?mtl.Buffer = null, // [n_full_attn, max_ctx] f32 when ik_q8
    mtp_k_cache: ?mtl.Buffer = null, // [max_ctx, 256] bf16
    mtp_v_cache: ?mtl.Buffer = null, // [max_ctx, 256] bf16
    mtp_ik_cache: ?mtl.Buffer = null, // [max_ctx, 128] bf16 (or int8 when ik_q8)
    mtp_ik_scale: ?mtl.Buffer = null, // [max_ctx] f32 when ik_q8
    last_h: ?mtl.Buffer = null, // [max_verify_rows, D] bf16
    logits: mtl.Buffer, // [max_verify_rows, vocab] f32
    argmax: mtl.Buffer, // [max_verify_rows] u32
    draft_probs_buf: ?mtl.Buffer = null, // [max_verify_rows] f32
    mtp_pos: u32 = 0,
    last_verify_start: u32 = 0,
    last_verify_rows: u32 = 0,
    pending_rollback: ?u32 = null,
    held_drafts: [max_verify_rows]u32 = @splat(0),
    held_probs: [max_verify_rows]f32 = @splat(0),
    held_count: u32 = 0,
    gpu_drawn_pos: ?u64 = null,
    gpu_drawn_tok: u32 = 0,
    vis_emb: ?mtl.Buffer = null, // [vis_image_tokens, D] bf16
    vis_spans: std.ArrayList(VisSpan) = .empty,
};

pub const VisScratch = struct {
    cap_patches: u32,
    pixels: mtl.Buffer, // [N, 640] bf16
    x: mtl.Buffer, // [N, VD] bf16
    norm: mtl.Buffer, // [N, VD] bf16
    qh: mtl.Buffer, // [N, VD] bf16
    kh: mtl.Buffer, // [N, VD] bf16
    vh: mtl.Buffer, // [N, VD] bf16
    ao: mtl.Buffer, // [N, VD] bf16
    work: mtl.Buffer, // [N, max(3*VD, 2*VI)] bf16 (shared: qkv, gate_up, merge_out)
    mid: mtl.Buffer, // [N, max(VI, D)] bf16 (shared: swiglu mid, proj_mid)
    bytes: u64 = 0,

    fn mk(dev: mtl.Device, tot: *u64, bytes: usize) !mtl.Buffer {
        const aligned = (bytes + 63) & ~@as(usize, 63);
        const b = try dev.buffer(@max(aligned, 64), shared_opts);
        tot.* += aligned;
        return b;
    }

    pub fn init(dev: mtl.Device, c: *const Config, cap_patches: u32) !VisScratch {
        const N: usize = @max(cap_patches, 4);
        const VD: usize = c.vis_hidden;
        const VI: usize = c.vis_intermediate;
        var tot: u64 = 0;
        return .{
            .cap_patches = @intCast(N),
            .pixels = try mk(dev, &tot, N * mdl.vis_patch_pad * 2),
            .x = try mk(dev, &tot, N * VD * 2),
            .norm = try mk(dev, &tot, N * VD * 2),
            .qh = try mk(dev, &tot, N * VD * 2),
            .kh = try mk(dev, &tot, N * VD * 2),
            .vh = try mk(dev, &tot, N * VD * 2),
            .ao = try mk(dev, &tot, N * VD * 2),
            .work = try mk(dev, &tot, N * @max(3 * VD, 2 * VI) * 2),
            .mid = try mk(dev, &tot, N * @max(VI, c.dim) * 2),
            .bytes = tot,
        };
    }

    pub fn deinit(s: *VisScratch) void {
        inline for (.{ s.pixels, s.x, s.norm, s.qh, s.kh, s.vh, s.ao, s.work, s.mid }) |b| b.deinit();
    }

    pub fn collect(s: *const VisScratch, out: *std.ArrayList(mtl.Buffer), a: Allocator) !void {
        try out.appendSlice(a, &.{ s.pixels, s.x, s.norm, s.qh, s.kh, s.vh, s.ao, s.work, s.mid });
    }
};

pub const Scratch = struct {
    ids: mtl.Buffer, // [gpu_rows] u32
    streams: mtl.Buffer, // [gpu_rows, 3, D] bf16
    normed: mtl.Buffer, // [gpu_rows, D] bf16
    shortcut: mtl.Buffer, // [gpu_rows, D] bf16
    qkv_gate: mtl.Buffer, // [gpu_rows, max(gdp_qkv+out, mqa_qkv)] bf16
    qkv_conv: mtl.Buffer, // [gpu_rows, gdp_qkv] bf16
    gdp_chunk: mtl.Buffer, // chunkwise WY NAX workspace for GDP prefill
    db: mtl.Buffer, // [gpu_rows, H + H*nh] f32
    attn_out: mtl.Buffer, // [gpu_rows, max(gdp_out, n_heads*256)] bf16
    upd: mtl.Buffer, // [gpu_rows, D] bf16
    extra: mtl.Buffer, // [gpu_rows, D] bf16
    // DSA indexer scratch
    idx_q_in: mtl.Buffer, // [gpu_rows, D] bf16
    idx_q: mtl.Buffer, // [gpu_rows, 4*128] bf16
    idx_k_raw: mtl.Buffer, // [gpu_rows, 128] bf16
    idx_k: mtl.Buffer, // [gpu_rows, 128] bf16
    idx_w: mtl.Buffer, // [gpu_rows, 4] f32
    dsa_scores: mtl.Buffer, // [dsa_batch_rows, max_ctx] u32
    dsa_hist: mtl.Buffer, // [dsa_batch_rows, 256] u32
    dsa_state: mtl.Buffer, // [dsa_batch_rows, 2] u32
    dsa_blk_cnt: mtl.Buffer, // [dsa_batch_rows, max_topk_parts, 2] u32
    topk_idx: mtl.Buffer, // [gpu_rows, dsa_topk] u32
    mqa_part_o: mtl.Buffer, // [n_heads, mqa_splits, 256] f32
    mqa_part_ml: mtl.Buffer, // [n_heads, mqa_splits, 2] f32
    // Dense FFN & MoE scratch
    ffn_mid: mtl.Buffer, // [gpu_rows, hidden_dim] bf16
    sh_mid: mtl.Buffer, // [gpu_rows, I] bf16
    router_logits: mtl.Buffer, // [gpu_rows, E] f32
    topk_ids: mtl.Buffer, // [gpu_rows, topk] u32
    topk_w: mtl.Buffer, // [gpu_rows, topk] f32
    plan_slots: mtl.Buffer, // [E, 3] u32
    plan_nslots: mtl.Buffer, // [1] u32
    plan_pairs: mtl.Buffer, // [gpu_rows * topk] u32
    plan_where: mtl.Buffer, // [gpu_rows * topk] u32
    latent_in: mtl.Buffer, // [gpu_rows, L] bf16
    moe_mid: mtl.Buffer, // [gpu_rows * topk, I] bf16
    moe_out: mtl.Buffer, // [gpu_rows * topk, L] bf16
    latent_out: mtl.Buffer, // [gpu_rows, L] bf16
    // MTP scratch
    raw_h: mtl.Buffer, // [gpu_rows, D] bf16
    mtp_cat: mtl.Buffer, // [gpu_rows, 2*D] bf16
    mtp_h: mtl.Buffer, // [gpu_rows, D] bf16
    mtp_cur_h: mtl.Buffer, // [1, D] bf16
    mtp_ids: mtl.Buffer, // [gpu_rows] u32
    grammar_bits: mtl.Buffer, // [max_verify_rows, (vocab + 31) / 32] u32
    xsum_a: mtl.Buffer, // [max(hidden, 2*D)/32, max_verify_rows] f32
    xsum_b: mtl.Buffer, // [D/32, max_verify_rows] f32
    xsum_c: mtl.Buffer, // [max(gdp_out, n_heads*256)/32, max_verify_rows] f32
    xsum_mid: mtl.Buffer, // [max(hidden, I)/32, max_verify_rows] f32
    total_bytes: u64 = 0,

    fn mk(dev: mtl.Device, total: *u64, bytes: usize) !mtl.Buffer {
        const aligned = (bytes + 63) & ~@as(usize, 63);
        const b = try dev.buffer(@max(aligned, 64), shared_opts);
        total.* += aligned;
        return b;
    }

    pub fn init(dev: mtl.Device, c: *const Config, max_ctx: u32) !Scratch {
        const R: usize = gpu_rows;
        const D: usize = c.dim;
        const qkv_gdp: usize = c.gdpQkvDim() + c.gdpOutDim();
        const qkv_mqa: usize = c.n_heads * c.head_dim + 2 * c.head_dim;
        const ao_max: usize = @max(c.gdpOutDim(), c.n_heads * c.head_dim);
        const pairs: usize = R * c.num_experts_per_tok;
        const score_stride: usize = if (max_ctx > c.dsa_topk) max_ctx else 16;
        const max_nc: u32 = (gpu_rows * c.gdp_num_householder + 63) / 64;
        const gdp_chunk_bytes = if (c.n_gdp > 0) gdpChunkLayout(c, gpu_rows, max_nc).total else 64;
        var tot: u64 = 0;
        return .{
            .ids = try mk(dev, &tot, R * 4),
            .streams = try mk(dev, &tot, R * 3 * D * 2),
            .normed = try mk(dev, &tot, R * D * 2),
            .shortcut = try mk(dev, &tot, R * D * 2),
            .qkv_gate = try mk(dev, &tot, R * @max(qkv_gdp, qkv_mqa) * 2),
            .qkv_conv = try mk(dev, &tot, R * c.gdpQkvDim() * 2),
            .gdp_chunk = try mk(dev, &tot, gdp_chunk_bytes),
            .db = try mk(dev, &tot, R * (c.gdp_n_heads * (1 + c.gdp_num_householder)) * 4),
            .attn_out = try mk(dev, &tot, R * ao_max * 2),
            .upd = try mk(dev, &tot, R * D * 2),
            .extra = try mk(dev, &tot, R * D * 2),
            .idx_q_in = try mk(dev, &tot, R * D * 2),
            .idx_q = try mk(dev, &tot, R * c.dsa_n_heads * c.dsa_head_dim * 2),
            .idx_k_raw = try mk(dev, &tot, R * c.dsa_head_dim * 2),
            .idx_k = try mk(dev, &tot, R * c.dsa_head_dim * 2),
            .idx_w = try mk(dev, &tot, R * c.dsa_n_heads * 4),
            .dsa_scores = try mk(dev, &tot, @as(usize, dsa_batch_rows) * score_stride * 4),
            .dsa_hist = try mk(dev, &tot, @as(usize, dsa_batch_rows) * 256 * 4),
            .dsa_state = try mk(dev, &tot, @as(usize, dsa_batch_rows) * 2 * 4),
            .dsa_blk_cnt = try mk(dev, &tot, @as(usize, dsa_batch_rows) * max_topk_parts * 8),
            .topk_idx = try mk(dev, &tot, R * c.dsa_topk * 4),
            .mqa_part_o = try mk(dev, &tot, @as(usize, max_verify_rows) * c.n_heads * max_mqa_splits * 256 * 4),
            .mqa_part_ml = try mk(dev, &tot, @as(usize, max_verify_rows) * c.n_heads * max_mqa_splits * 2 * 4),
            .ffn_mid = try mk(dev, &tot, R * c.hidden_dim * 2),
            .sh_mid = try mk(dev, &tot, R * c.expert_hidden_dim * 2),
            .router_logits = try mk(dev, &tot, R * c.num_experts * 4),
            .topk_ids = try mk(dev, &tot, pairs * 4),
            .topk_w = try mk(dev, &tot, pairs * 4),
            .plan_slots = try mk(dev, &tot, (@as(usize, c.num_experts) + pairs / 32 + 1) * 3 * 4),
            .plan_nslots = try mk(dev, &tot, 64),
            .plan_pairs = try mk(dev, &tot, pairs * 4),
            .plan_where = try mk(dev, &tot, pairs * 4),
            .latent_in = try mk(dev, &tot, R * c.expert_latent_dim * 2),
            .moe_mid = try mk(dev, &tot, pairs * c.expert_hidden_dim * 2),
            .moe_out = try mk(dev, &tot, pairs * c.expert_latent_dim * 2),
            .latent_out = try mk(dev, &tot, R * c.expert_latent_dim * 2),
            .raw_h = try mk(dev, &tot, R * D * 2),
            .mtp_cat = try mk(dev, &tot, R * 2 * D * 2),
            .mtp_h = try mk(dev, &tot, R * D * 2),
            .mtp_cur_h = try mk(dev, &tot, D * 2),
            .mtp_ids = try mk(dev, &tot, R * 4),
            .grammar_bits = try mk(dev, &tot, @as(usize, max_verify_rows) * ((c.vocab_size + 31) / 32) * 4),
            .xsum_a = try mk(dev, &tot, (@max(c.hidden_dim, c.dim * 2) / 32) * @as(usize, max_verify_rows) * 4),
            .xsum_b = try mk(dev, &tot, (c.dim / 32) * @as(usize, max_verify_rows) * 4),
            .xsum_c = try mk(dev, &tot, (ao_max / 32) * @as(usize, max_verify_rows) * 4),
            .xsum_mid = try mk(dev, &tot, (@max(c.hidden_dim, c.expert_hidden_dim) / 32) * @as(usize, max_verify_rows) * 4),
            .total_bytes = tot,
        };
    }

    pub fn deinit(s: *Scratch) void {
        inline for (@typeInfo(Scratch).@"struct".field_names, @typeInfo(Scratch).@"struct".field_types) |name, T| {
            if (T == mtl.Buffer) @field(s, name).deinit();
        }
    }

    pub fn collect(s: *const Scratch, out: *std.ArrayList(mtl.Buffer), a: Allocator) !void {
        inline for (@typeInfo(Scratch).@"struct".field_names, @typeInfo(Scratch).@"struct".field_types) |name, T| {
            if (T == mtl.Buffer) try out.append(a, @field(s, name));
        }
    }
};
