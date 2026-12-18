//! Mistral 5 (NemoChonk) Metal execution engine and lanes.backend.Backend adapter.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const be = lanes.backend;
const cfg = @import("config.zig");
const mdl = @import("model.zig");
const krn = @import("kernels.zig");
const Config = cfg.Config;
const Model = mdl.Model;
const Kernels = krn.Kernels;
const Allocator = std.mem.Allocator;

pub const gpu_rows: u32 = 2048;
pub const max_verify_rows: u32 = 4;
pub const max_mqa_splits: u32 = 32;
pub const dsa_batch_rows: u32 = 128;
pub const max_vis_patches: u32 = 110 * 110;
const shared_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

pub const InitOptions = struct {
    load_mtp: bool = true,
    mtp_depth: ?u32 = null,
    load_vision: bool = false,
    vis_image_tokens: u32 = 4096,
};

pub const Q8Mat = struct {
    q: mtl.Buffer,
    s: mtl.Buffer,
    is_q4: bool = false,
};

const Q8Mode = enum {
    none,
    q8,
    q4_ffn,
    q4_gdp_ffn,
    q4_aggr,
};

const Q8Block = struct {
    wqkv_gate: ?Q8Mat = null,
    w_db: ?Q8Mat = null,
    wk: ?Q8Mat = null,
    wq_b: ?Q8Mat = null,
    wo: ?Q8Mat = null,
    w1: ?Q8Mat = null,
    w2: ?Q8Mat = null,
    sh_w1: ?Q8Mat = null,
    sh_w2: ?Q8Mat = null,
    gate: ?Q8Mat = null,
    down_proj: ?Q8Mat = null,
    up_proj: ?Q8Mat = null,
};

const Q8Store = struct {
    blocks: []Q8Block,
    mtp_linear: ?Q8Mat = null,
    mtp_block: Q8Block = .{},
    lm_head: ?Q8Mat = null,
    lm_head_q4: ?Q8Mat = null,
    bytes: u64 = 0,

    fn quantOne(
        dev: mtl.Device,
        e: mtl.ComputeEncoder,
        k: *const Kernels,
        w: mtl.Buffer,
        N: u32,
        K: u32,
        tot: *u64,
    ) !Q8Mat {
        std.debug.assert(K % 512 == 0);
        const qb_sz = ((@as(usize, N) * K) + 63) & ~@as(usize, 63);
        const sb_sz = ((@as(usize, N) * (K / 64) * 2) + 63) & ~@as(usize, 63);
        const qb = try dev.buffer(@max(qb_sz, 64), shared_opts);
        errdefer qb.deinit();
        const sb = try dev.buffer(@max(sb_sz, 64), shared_opts);
        errdefer sb.deinit();
        e.setPipeline(k.q8_quant);
        e.setBuffer(w, 0, 0);
        e.setBuffer(qb, 0, 1);
        e.setBuffer(sb, 0, 2);
        e.setValue(krn.Q8QuantArgs{ .N = N, .K = K }, 3);
        e.dispatchGroups(mtl.Size.of(K / 64, N, 1), mtl.Size.of(32, 1, 1));
        tot.* += qb_sz + sb_sz;
        return .{ .q = qb, .s = sb };
    }

    fn quantOneQ4(
        dev: mtl.Device,
        e: mtl.ComputeEncoder,
        k: *const Kernels,
        w: mtl.Buffer,
        N: u32,
        K: u32,
        tot: *u64,
    ) !Q8Mat {
        std.debug.assert(K % 32 == 0);
        const qb_sz = ((@as(usize, N) * (K / 2)) + 63) & ~@as(usize, 63);
        const sb_sz = ((@as(usize, N) * (K / 32) * 2) + 63) & ~@as(usize, 63);
        const qb = try dev.buffer(@max(qb_sz, 64), shared_opts);
        errdefer qb.deinit();
        const sb = try dev.buffer(@max(sb_sz, 64), shared_opts);
        errdefer sb.deinit();
        e.setPipeline(k.q4_quant);
        e.setBuffer(w, 0, 0);
        e.setBuffer(qb, 0, 1);
        e.setBuffer(sb, 0, 2);
        e.setValue(krn.Q8QuantArgs{ .N = N, .K = K }, 3);
        e.dispatchGroups(mtl.Size.of(K / 32, N, 1), mtl.Size.of(32, 1, 1));
        tot.* += qb_sz + sb_sz;
        return .{ .q = qb, .s = sb, .is_q4 = true };
    }

    fn quantMat(
        dev: mtl.Device,
        e: mtl.ComputeEncoder,
        k: *const Kernels,
        w: mtl.Buffer,
        N: u32,
        K: u32,
        use_q4: bool,
        tot: *u64,
    ) !Q8Mat {
        return if (use_q4) quantOneQ4(dev, e, k, w, N, K, tot) else quantOne(dev, e, k, w, N, K, tot);
    }

    fn build(a: Allocator, dev: mtl.Device, queue: mtl.Queue, k: *const Kernels, model: *const Model, mode: Q8Mode) !Q8Store {
        const c = &model.c;
        const D = c.dim;
        const q4_ffn = (mode != .q8);
        const q4_gdp_qkv = (mode == .q4_gdp_ffn or mode == .q4_aggr);
        const q4_wo = (mode == .q4_aggr);
        const blks = try a.alloc(Q8Block, model.blocks.len);
        @memset(blks, .{});
        var st: Q8Store = .{ .blocks = blks };
        errdefer st.deinit(a);
        const cb = queue.commandBuffer();
        const e = cb.compute(.concurrent);
        for (model.blocks, 0..) |*bw, i| {
            switch (bw.mixer) {
                .gdp => |*gw| {
                    blks[i].wqkv_gate = try quantMat(dev, e, k, gw.wqkv_gate, c.gdpQkvDim() + c.gdpOutDim(), D, q4_gdp_qkv, &st.bytes);
                    blks[i].w_db = try quantOne(dev, e, k, gw.w_decay_beta, c.gdp_n_heads * (1 + c.gdp_num_householder), D, &st.bytes);
                    blks[i].wo = try quantMat(dev, e, k, gw.wo, D, c.gdpOutDim(), q4_wo, &st.bytes);
                },
                .full => |*fw| {
                    blks[i].wqkv_gate = try quantOne(dev, e, k, fw.wqkv, c.n_heads * 256 + 512, D, &st.bytes);
                    blks[i].wk = try quantOne(dev, e, k, fw.indexer.wk, 128, D, &st.bytes);
                    blks[i].wq_b = try quantOne(dev, e, k, fw.indexer.wq_b, c.dsa_n_heads * c.dsa_head_dim, D, &st.bytes);
                    blks[i].wo = try quantMat(dev, e, k, fw.wo, D, c.n_heads * 256, q4_wo, &st.bytes);
                },
            }
            switch (bw.ffn) {
                .none => {},
                .dense => |*dw| {
                    blks[i].w1 = try quantMat(dev, e, k, dw.w1, c.hidden_dim, D, q4_ffn, &st.bytes);
                    blks[i].w2 = try quantMat(dev, e, k, dw.w2, D, c.hidden_dim, q4_ffn, &st.bytes);
                },
                .moe => |*mw| {
                    blks[i].sh_w1 = try quantMat(dev, e, k, mw.sh_w1, c.expert_hidden_dim, D, q4_ffn, &st.bytes);
                    blks[i].sh_w2 = try quantMat(dev, e, k, mw.sh_w2, D, c.expert_hidden_dim, q4_ffn, &st.bytes);
                    blks[i].gate = try quantOne(dev, e, k, mw.gate, c.num_experts, D, &st.bytes);
                    blks[i].down_proj = try quantOne(dev, e, k, mw.down_proj, c.expert_latent_dim, D, &st.bytes);
                    if (c.expert_latent_dim % 512 == 0) {
                        blks[i].up_proj = try quantOne(dev, e, k, mw.up_proj, D, c.expert_latent_dim, &st.bytes);
                    }
                },
            }
        }
        if (model.mtp) |*mt| {
            st.mtp_linear = try quantOne(dev, e, k, mt.linear, D, D * 2, &st.bytes);
            st.mtp_block.wqkv_gate = try quantOne(dev, e, k, mt.attn.wqkv, c.n_heads * 256 + 512, D, &st.bytes);
            st.mtp_block.wo = try quantOne(dev, e, k, mt.attn.wo, D, c.n_heads * 256, &st.bytes);
            st.mtp_block.sh_w1 = try quantOne(dev, e, k, mt.moe.sh_w1, c.expert_hidden_dim, D, &st.bytes);
            st.mtp_block.sh_w2 = try quantOne(dev, e, k, mt.moe.sh_w2, D, c.expert_hidden_dim, &st.bytes);
            st.mtp_block.gate = try quantOne(dev, e, k, mt.moe.gate, c.num_experts, D, &st.bytes);
            st.mtp_block.down_proj = try quantOne(dev, e, k, mt.moe.down_proj, c.expert_latent_dim, D, &st.bytes);
            if (c.expert_latent_dim % 512 == 0) {
                st.mtp_block.up_proj = try quantOne(dev, e, k, mt.moe.up_proj, D, c.expert_latent_dim, &st.bytes);
            }
        }
        st.lm_head = try quantOne(dev, e, k, model.lm_head, c.vocab_size, D, &st.bytes);
        if (model.mtp != null and D % 32 == 0) {
            st.lm_head_q4 = try quantOneQ4(dev, e, k, model.lm_head, c.vocab_size, D, &st.bytes);
        }
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |_| return error.Mistral5GpuFailed;
        return st;
    }

    fn collect(st: *const Q8Store, out: *std.ArrayList(mtl.Buffer), a: Allocator) !void {
        for (st.blocks) |b| {
            inline for (.{ b.wqkv_gate, b.w_db, b.wk, b.wq_b, b.wo, b.w1, b.w2, b.sh_w1, b.sh_w2, b.gate, b.down_proj, b.up_proj }) |om| {
                if (om) |m| try out.appendSlice(a, &.{ m.q, m.s });
            }
        }
        inline for (.{ st.mtp_linear, st.mtp_block.wqkv_gate, st.mtp_block.wo, st.mtp_block.sh_w1, st.mtp_block.sh_w2, st.mtp_block.gate, st.mtp_block.down_proj, st.mtp_block.up_proj, st.lm_head, st.lm_head_q4 }) |om| {
            if (om) |m| try out.appendSlice(a, &.{ m.q, m.s });
        }
    }

    fn deinit(st: *Q8Store, a: Allocator) void {
        for (st.blocks) |b| {
            inline for (.{ b.wqkv_gate, b.w_db, b.wk, b.wq_b, b.wo, b.w1, b.w2, b.sh_w1, b.sh_w2, b.gate, b.down_proj, b.up_proj }) |om| {
                if (om) |m| {
                    m.q.deinit();
                    m.s.deinit();
                }
            }
        }
        inline for (.{ st.mtp_linear, st.mtp_block.wqkv_gate, st.mtp_block.wo, st.mtp_block.sh_w1, st.mtp_block.sh_w2, st.mtp_block.gate, st.mtp_block.down_proj, st.mtp_block.up_proj, st.lm_head, st.lm_head_q4 }) |om| {
            if (om) |m| {
                m.q.deinit();
                m.s.deinit();
            }
        }
        a.free(st.blocks);
    }
};

fn align256(x: u64) u64 {
    return (x + 255) & ~@as(u64, 255);
}

fn gdpChunkLayout(c: *const Config, rows: u32, nc: u32) struct { args: krn.GdpChunkArgs, total: usize } {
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
    ik_cache: mtl.Buffer, // [n_full_attn, max_ctx, 128] bf16
    mtp_k_cache: ?mtl.Buffer = null, // [max_ctx, 256] bf16
    mtp_v_cache: ?mtl.Buffer = null, // [max_ctx, 256] bf16
    mtp_ik_cache: ?mtl.Buffer = null, // [max_ctx, 128] bf16
    last_h: ?mtl.Buffer = null, // [max_verify_rows, D] bf16
    logits: mtl.Buffer, // [max_verify_rows, vocab] f32
    argmax: mtl.Buffer, // [max_verify_rows] u32
    mtp_pos: u32 = 0,
    last_verify_start: u32 = 0,
    last_verify_rows: u32 = 0,
    pending_rollback: ?u32 = null,
    held_drafts: [max_verify_rows]u32 = @splat(0),
    held_count: u32 = 0,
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

    fn init(dev: mtl.Device, c: *const Config, cap_patches: u32) !VisScratch {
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

    fn deinit(s: *VisScratch) void {
        inline for (.{ s.pixels, s.x, s.norm, s.qh, s.kh, s.vh, s.ao, s.work, s.mid }) |b| b.deinit();
    }

    fn collect(s: *const VisScratch, out: *std.ArrayList(mtl.Buffer), a: Allocator) !void {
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

pub const Metal = struct {
    a: Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    library: mtl.Library,
    k: Kernels,
    model: Model,
    q8: ?Q8Store = null,
    scratch: Scratch,
    vis_scratch: ?VisScratch = null,
    slots: []SlotState,
    max_ctx: u32,
    score_stride: u32,
    mtp_depth: u32 = 0,
    vis_image_tokens: u32 = 0,
    ssm_bytes: usize = 0,
    conv_bytes: usize = 0,
    ssm_slot_bytes: usize = 0,
    conv_slot_bytes: usize = 0,
    win_costs: [max_verify_rows]lanes.config.Cost = .{
        .{ .width = 1, .ms = 0 },
        .{ .width = 2, .ms = 0 },
        .{ .width = 3, .ms = 0 },
        .{ .width = 4, .ms = 0 },
    },
    has_win_costs: bool = false,
    mtp_step_ms: f64 = 0,
    resident: mtl.ResidencySet,
    resident_arr: [1]mtl.ResidencySet,
    snap_resident: mtl.ResidencySet,
    keep_buf: mtl.Buffer,
    sample_buf: []f32,
    answers: [4096]struct { handle: u64 = 0, token: u32 = 0 } = @splat(.{}),
    next: u64 = 0,
    healthy: std.atomic.Value(bool) = .init(true),
    state_bytes: u64 = 0,

    pub fn init(a: Allocator, io: std.Io, dir: []const u8, n_streams: u32, max_ctx: u32) !*Metal {
        return initWith(a, io, dir, n_streams, max_ctx, .{});
    }

    pub fn initWith(a: Allocator, io: std.Io, dir: []const u8, n_streams: u32, max_ctx: u32, opts: InitOptions) !*Metal {
        if (n_streams == 0 or n_streams > 8 or max_ctx == 0) return error.InvalidMistral5Capacity;
        const m = try a.create(Metal);
        errdefer a.destroy(m);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();

        const device = try mtl.Device.init();
        errdefer device.deinit();
        const queue = device.queue4() catch try device.queue();
        errdefer queue.deinit();
        const library = try mtl.Library.fromSource(device, krn.metal_source, mtl.CompileOptions.mlx());
        errdefer library.deinit();
        var k = try Kernels.init(device, library);
        errdefer k.deinit();
        std.log.info("mistral5: Metal {d} command queue ({s}, gen={d}, nax={})", .{ @as(u32, if (queue.isMetal4()) 4 else 3), device.name(), device.generation(), k.use_nax });

        const want_mtp = opts.load_mtp and (opts.mtp_depth orelse 1) > 0;
        var model = try Model.loadWith(a, io, device, dir, .{ .load_mtp = want_mtp, .load_vision = opts.load_vision });
        errdefer model.deinit();
        const q8_mode: Q8Mode = if (std.c.getenv("TF_M5_Q8")) |v| switch (v[0]) {
            '1' => .q8,
            '4' => .q4_ffn,
            '5' => .q4_aggr,
            '6' => .q4_gdp_ffn,
            else => .none,
        } else .none;
        var q8: ?Q8Store = null;
        errdefer if (q8) |*qs| qs.deinit(a);
        if (q8_mode != .none) {
            q8 = try Q8Store.build(a, device, queue, &k, &model, q8_mode);
            std.log.info("mistral5: decode weights quantized ({s}, {d:.2} GiB, BF16 kept for prefill)", .{ @tagName(q8_mode), @as(f64, @floatFromInt(q8.?.bytes)) / (1 << 30) });
        }
        const c = model.c;
        if (max_ctx > c.max_position_embeddings) return error.Mistral5ContextLimit;
        const mtp_depth: u32 = if (model.mtp != null and want_mtp)
            @min(opts.mtp_depth orelse c.mtp_depth, @min(c.mtp_depth, max_verify_rows - 1))
        else
            0;
        const has_mtp = mtp_depth > 0;
        const has_vis = model.vision != null and opts.load_vision;
        const vis_tokens: u32 = if (has_vis) @max(opts.vis_image_tokens, 1) else 0;

        var scratch = try Scratch.init(device, &c, max_ctx);
        errdefer scratch.deinit();
        var vis_scratch: ?VisScratch = null;
        errdefer if (vis_scratch) |*vs| vs.deinit();
        if (has_vis) {
            const cap_p: u32 = @intCast(@min(@as(u64, max_vis_patches), @as(u64, vis_tokens) * 4));
            vis_scratch = try VisScratch.init(device, &c, cap_p);
            std.log.info("mistral5: vision scratch allocated for up to {d} patches ({d:.2} GiB)", .{ cap_p, @as(f64, @floatFromInt(vis_scratch.?.bytes)) / (1 << 30) });
        }

        const slots = try a.alloc(SlotState, n_streams);
        errdefer a.free(slots);
        var state_bytes: u64 = 0;
        const ssm_bytes = @as(usize, c.n_gdp) * c.gdp_n_heads * 64 * 128 * 4;
        const conv_bytes = @as(usize, c.n_gdp) * c.gdpQkvDim() * 3 * 2;
        const ssm_slot_bytes: usize = @intCast(align256(@max(ssm_bytes, 64)));
        const conv_slot_bytes: usize = @intCast(align256(@max(conv_bytes, 64)));
        const kv_layer_bytes = @as(usize, max_ctx) * 256 * 2;
        const ik_layer_bytes = @as(usize, max_ctx) * 128 * 2;
        const kv_bytes = @as(usize, c.n_full_attn) * kv_layer_bytes;
        const ik_bytes = @as(usize, c.n_full_attn) * ik_layer_bytes;
        const logit_bytes = @as(usize, max_verify_rows) * c.vocab_size * 4;
        const hist_count = max_verify_rows - 1;
        for (slots) |*sl| {
            const ssm_hist = if (has_mtp) try device.buffer(hist_count * ssm_slot_bytes, shared_opts) else null;
            const conv_hist = if (has_mtp) try device.buffer(hist_count * conv_slot_bytes, shared_opts) else null;
            const mtp_k = if (has_mtp) try device.buffer(kv_layer_bytes, shared_opts) else null;
            const mtp_v = if (has_mtp) try device.buffer(kv_layer_bytes, shared_opts) else null;
            const mtp_ik = if (has_mtp) try device.buffer(ik_layer_bytes, shared_opts) else null;
            const last_h = if (has_mtp) try device.buffer(@as(usize, max_verify_rows) * c.dim * 2, shared_opts) else null;
            const vis_emb = if (has_vis) try device.buffer(@as(usize, vis_tokens) * c.dim * 2, shared_opts) else null;
            sl.* = .{
                .ssm = try device.buffer(@max(ssm_bytes, 64), shared_opts),
                .conv = try device.buffer(@max(conv_bytes, 64), shared_opts),
                .ssm_hist = ssm_hist,
                .conv_hist = conv_hist,
                .k_cache = try device.buffer(@max(kv_bytes, 64), shared_opts),
                .v_cache = try device.buffer(@max(kv_bytes, 64), shared_opts),
                .ik_cache = try device.buffer(@max(ik_bytes, 64), shared_opts),
                .mtp_k_cache = mtp_k,
                .mtp_v_cache = mtp_v,
                .mtp_ik_cache = mtp_ik,
                .last_h = last_h,
                .logits = try device.buffer(logit_bytes, shared_opts),
                .argmax = try device.buffer(64, shared_opts),
                .vis_emb = vis_emb,
            };
            state_bytes += ssm_bytes + conv_bytes + kv_bytes * 2 + ik_bytes + logit_bytes + 64;
            if (has_mtp) state_bytes += hist_count * (ssm_slot_bytes + conv_slot_bytes) + kv_layer_bytes * 2 + ik_layer_bytes + @as(usize, max_verify_rows) * c.dim * 2;
            if (has_vis) state_bytes += @as(usize, vis_tokens) * c.dim * 2;
        }
        const keep_buf = try device.buffer(64, shared_opts);
        errdefer keep_buf.deinit();
        const sample_buf = try a.alloc(f32, c.vocab_size);
        errdefer a.free(sample_buf);

        var bufs: std.ArrayList(mtl.Buffer) = .empty;
        defer bufs.deinit(a);
        try model.buffers(&bufs, a);
        if (q8) |*qs| try qs.collect(&bufs, a);
        try scratch.collect(&bufs, a);
        if (vis_scratch) |*vs| try vs.collect(&bufs, a);
        for (slots) |sl| {
            try bufs.appendSlice(a, &.{ sl.ssm, sl.conv, sl.k_cache, sl.v_cache, sl.ik_cache, sl.logits, sl.argmax });
            inline for (.{ sl.ssm_hist, sl.conv_hist, sl.mtp_k_cache, sl.mtp_v_cache, sl.mtp_ik_cache, sl.last_h, sl.vis_emb }) |ob| {
                if (ob) |b| try bufs.append(a, b);
            }
        }
        try bufs.append(a, keep_buf);
        const resident = try device.residencySet(bufs.items.len);
        errdefer resident.deinit();
        for (bufs.items) |b| resident.add(b);
        resident.commit();
        queue.addResidencySet(resident);
        const snap_resident = try device.residencySet(16);
        errdefer snap_resident.deinit();
        snap_resident.commit();
        queue.addResidencySet(snap_resident);

        m.* = .{
            .a = a,
            .device = device,
            .queue = queue,
            .library = library,
            .k = k,
            .model = model,
            .q8 = q8,
            .scratch = scratch,
            .vis_scratch = vis_scratch,
            .slots = slots,
            .max_ctx = max_ctx,
            .score_stride = if (max_ctx > c.dsa_topk) max_ctx else 16,
            .mtp_depth = mtp_depth,
            .vis_image_tokens = vis_tokens,
            .win_costs = if (c.dim > 4096) switch (q8_mode) {
                .q4_aggr, .q4_gdp_ffn => .{
                    .{ .width = 1, .ms = 19.00 },
                    .{ .width = 2, .ms = 22.00 },
                    .{ .width = 3, .ms = 25.60 },
                    .{ .width = 4, .ms = 30.80 },
                },
                .q4_ffn => .{
                    .{ .width = 1, .ms = 24.40 },
                    .{ .width = 2, .ms = 26.60 },
                    .{ .width = 3, .ms = 28.90 },
                    .{ .width = 4, .ms = 33.00 },
                },
                .q8 => .{
                    .{ .width = 1, .ms = 26.41 },
                    .{ .width = 2, .ms = 28.58 },
                    .{ .width = 3, .ms = 30.97 },
                    .{ .width = 4, .ms = 34.34 },
                },
                .none => .{
                    .{ .width = 1, .ms = 49.00 },
                    .{ .width = 2, .ms = 51.00 },
                    .{ .width = 3, .ms = 55.00 },
                    .{ .width = 4, .ms = 60.00 },
                },
            } else (if (q8 != null) .{
                .{ .width = 1, .ms = 8.62 },
                .{ .width = 2, .ms = 9.63 },
                .{ .width = 3, .ms = 10.71 },
                .{ .width = 4, .ms = 11.96 },
            } else .{
                .{ .width = 1, .ms = 13.80 },
                .{ .width = 2, .ms = 14.90 },
                .{ .width = 3, .ms = 16.20 },
                .{ .width = 4, .ms = 17.70 },
            }),
            .has_win_costs = true,
            .mtp_step_ms = if (c.dim > 4096) (if (q8 != null) 1.38 else 3.50) else (if (q8 != null) 0.60 else 1.80),
            .ssm_bytes = ssm_bytes,
            .conv_bytes = conv_bytes,
            .ssm_slot_bytes = ssm_slot_bytes,
            .conv_slot_bytes = conv_slot_bytes,
            .resident = resident,
            .resident_arr = .{resident},
            .snap_resident = snap_resident,
            .keep_buf = keep_buf,
            .sample_buf = sample_buf,
            .state_bytes = state_bytes,
        };
        return m;
    }

    pub fn deinit(m: *Metal) void {
        m.queue.removeResidencySet(m.snap_resident);
        m.snap_resident.deinit();
        m.queue.removeResidencySet(m.resident);
        m.resident.deinit();
        m.keep_buf.deinit();
        m.a.free(m.sample_buf);
        for (m.slots) |*sl| {
            sl.vis_spans.deinit(m.a);
            inline for (.{ sl.ssm_hist, sl.conv_hist, sl.mtp_k_cache, sl.mtp_v_cache, sl.mtp_ik_cache, sl.last_h, sl.vis_emb }) |ob| {
                if (ob) |b| b.deinit();
            }
            sl.ssm.deinit();
            sl.conv.deinit();
            sl.k_cache.deinit();
            sl.v_cache.deinit();
            sl.ik_cache.deinit();
            sl.logits.deinit();
            sl.argmax.deinit();
        }
        m.a.free(m.slots);
        if (m.vis_scratch) |*vs| vs.deinit();
        m.scratch.deinit();
        if (m.q8) |*qs| qs.deinit(m.a);
        m.model.deinit();
        m.k.deinit();
        m.library.deinit();
        m.queue.deinit();
        m.device.deinit();
        m.a.destroy(m);
    }

    pub fn resetSlot(m: *Metal, slot: u32) void {
        const sl = &m.slots[slot];
        sl.pos = 0;
        sl.mtp_pos = 0;
        sl.last_verify_start = 0;
        sl.last_verify_rows = 0;
        sl.pending_rollback = null;
        sl.held_count = 0;
        sl.vis_spans.clearRetainingCapacity();
        @memset(sl.ssm.contents()[0..m.ssm_bytes], 0);
        @memset(sl.conv.contents()[0..m.conv_bytes], 0);
    }

    pub const ForwardOpts = struct {
        need_logits: bool = false,
        all_logits: bool = false,
        save_hist: bool = false,
        save_last_h: bool = false,
        allow_q8: bool = true,
        mtp_follow: []const u32 = &.{},
    };

    pub fn forwardSlot(m: *Metal, slot: u32, ids: []const u32, need_logits: bool) !void {
        return m.forwardSlotEx(slot, ids, .{ .need_logits = need_logits });
    }

    pub fn forwardSlotEx(m: *Metal, slot: u32, ids: []const u32, opts: ForwardOpts) !void {
        if (!m.healthy.load(.acquire)) return error.Mistral5EngineFailed;
        const rows: u32 = @intCast(ids.len);
        if (rows == 0 or rows > gpu_rows) return error.InvalidMistral5Rows;
        if (opts.all_logits and rows > max_verify_rows) return error.InvalidMistral5Rows;
        if (opts.mtp_follow.len > rows) return error.InvalidMistral5Rows;
        const sl = &m.slots[slot];
        const pos = sl.pos;
        const c = &m.model.c;
        if (pos + rows > m.max_ctx) return error.Mistral5ContextLimit;
        for (ids) |id| if (id >= c.vocab_size) return error.Mistral5TokenOutOfRange;

        @memcpy(m.scratch.ids.slice(u32, rows), ids);
        if (opts.mtp_follow.len > 0) {
            if (sl.mtp_pos + @as(u32, @intCast(opts.mtp_follow.len)) > m.max_ctx) return error.Mistral5ContextLimit;
            @memcpy(m.scratch.mtp_ids.slice(u32, opts.mtp_follow.len), opts.mtp_follow);
        }

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const round_name: []const u8 = if (rows == 1) (if (pos >= c.dsa_topk) "decode_sparse" else "decode") else if (opts.all_logits) "verify" else "prefill";
        m.queue.roundBegin(round_name);
        const cb = m.queue.commandBuffer();
        if (sl.pending_rollback) |ridx| {
            const b = cb.blit();
            b.copy(sl.ssm_hist.?, @as(usize, ridx) * m.ssm_slot_bytes, sl.ssm, 0, m.ssm_bytes);
            b.copy(sl.conv_hist.?, @as(usize, ridx) * m.conv_slot_bytes, sl.conv, 0, m.conv_bytes);
            b.end();
            sl.pending_rollback = null;
        }
        const e = cb.compute(.concurrent);
        const k = &m.k;
        const sc = &m.scratch;
        const D = c.dim;

        // 1. Embed into 3-stream wide residual (+ scatter encoded vision rows if present)
        e.setPipeline(k.embed_wide);
        e.setBuffer(sc.ids, 0, 0);
        e.setBuffer(m.model.embed, 0, 1);
        e.setBuffer(sc.streams, 0, 2);
        e.setValue(krn.EmbedArgs{ .rows = rows, .D = D }, 3);
        e.dispatchGroups(mtl.Size.of((D / 8 + 31) / 32, rows, 1), mtl.Size.of(32, 1, 1));
        e.barrier();

        if (sl.vis_emb) |vemb| if (sl.vis_spans.items.len > 0) {
            var did_vis = false;
            const end_pos = pos + rows;
            for (sl.vis_spans.items) |sp| {
                const lo = @max(sp.at, pos);
                const hi = @min(sp.at + sp.tokens, end_pos);
                if (lo >= hi) continue;
                const cnt = hi - lo;
                e.setPipeline(k.scatter_vis_wide);
                e.setBuffer(vemb, 0, 0);
                e.setBuffer(sc.streams, 0, 1);
                e.setValue(krn.ScatterVisArgs{ .count = cnt, .D = D, .dst_off = lo - pos, .src_off = sp.src_off + (lo - sp.at) }, 2);
                e.dispatchGroups(mtl.Size.of((D / 8 + 31) / 32, cnt, 1), mtl.Size.of(32, 1, 1));
                did_vis = true;
            }
            if (did_vis) e.barrier();
        };

        const ssm_layer_bytes = @as(usize, c.gdp_n_heads) * 64 * 128 * 4;
        const conv_layer_bytes = @as(usize, c.gdpQkvDim()) * 3 * 2;
        const kv_layer_bytes = @as(usize, m.max_ctx) * 256 * 2;
        const ik_layer_bytes = @as(usize, m.max_ctx) * 128 * 2;

        // 2. 40 hybrid decoder blocks (concurrent encoder overlaps shortcut MoE with mixer, fused wide write+read).
        const specs = c.blockSlice();
        if (specs.len > 0) {
            encodeBlockEntryRead(k, e, sc, &m.model.blocks[0], specs[0].ffn_kind == .moe, rows, D, c.norm_eps);
            e.barrier();
        }
        for (specs, 0..) |spec, bi| {
            const bw = &m.model.blocks[bi];
            const q8b: ?*const Q8Block = if (opts.allow_q8) (if (m.q8) |*qs| &qs.blocks[bi] else null) else null;
            const is_moe = (spec.ffn_kind == .moe);
            const has_next = (bi + 1 < specs.len);
            const next_bw: ?*const mdl.BlockWeights = if (has_next) &m.model.blocks[bi + 1] else null;
            const next_moe = has_next and (specs[bi + 1].ffn_kind == .moe);

            // Helper: MoE routed expert stages launched alongside mixer waves (all read sc.shortcut, disjoint buffers!).
            const use_grp = rows > 1;
            const use_ver = use_grp and rows <= max_verify_rows;
            const use_nax_moe = use_grp and k.use_nax and rows > max_verify_rows;
            const use_m64 = use_nax_moe and rows > 1024;
            const tile_m: u32 = if (!use_nax_moe) 0 else if (use_m64) 64 else 32;
            const E = c.num_experts;
            const topk = c.num_experts_per_tok;
            const L = c.expert_latent_dim;
            const I = c.expert_hidden_dim;
            const late_plan = use_grp;
            const max_tiles: u32 = @min(E, rows * topk) + if (tile_m > 0) (rows * topk) / tile_m else 0;

            if (spec.is_full_attn) {
                const fw = &bw.mixer.full;
                const iw = &fw.indexer;
                const qd = c.n_heads * 256;
                const qkv_dim = qd + 512;
                const need_dsa = pos + rows > c.dsa_topk;
                const ko = @as(usize, spec.attn_idx) * kv_layer_bytes;
                const iko = @as(usize, spec.attn_idx) * ik_layer_bytes;

                // Wave 2: wqkv, indexer wk, (+ indexer q_in LN & weights_proj if sparse), (+ MoE gate & down_proj)
                lin(k, e, sc.normed, fw.wqkv, if (q8b) |q| q.wqkv_gate else null, sc.qkv_gate, false, rows, qkv_dim, D, 0, 0);
                lin(k, e, sc.normed, iw.wk, if (q8b) |q| q.wk else null, sc.idx_k_raw, false, rows, 128, D, 0, 0);
                if (need_dsa) {
                    k.layerNorm(e, .{ .buf = sc.normed }, .{ .buf = iw.q_in_norm_w }, .{ .buf = iw.q_in_norm_b }, .{ .buf = sc.idx_q_in }, rows, D, D, D, c.dsa_norm_eps);
                    k.linear(e, .{ .buf = sc.normed }, .{ .buf = iw.weights_proj }, .{ .buf = sc.idx_w }, true, rows, c.dsa_n_heads, D, 0, 0, 0, 0);
                }
                if (is_moe) {
                    const mw = &bw.ffn.moe;
                    lin(k, e, sc.shortcut, mw.gate, if (q8b) |q| q.gate else null, sc.router_logits, true, rows, E, D, 0, 0);
                    lin(k, e, sc.shortcut, mw.down_proj, if (q8b) |q| q.down_proj else null, sc.latent_in, false, rows, L, D, 0, 0);
                }
                e.barrier();

                // Wave 3: k_norm LN, (+ wq_b if sparse), (+ MoE route_topk)
                k.layerNorm(e, .{ .buf = sc.idx_k_raw }, .{ .buf = iw.k_norm_w }, .{ .buf = iw.k_norm_b }, .{ .buf = sc.idx_k }, rows, 128, 128, 128, c.dsa_norm_eps);
                if (need_dsa) {
                    lin(k, e, sc.idx_q_in, iw.wq_b, if (q8b) |q| q.wq_b else null, sc.idx_q, false, rows, c.dsa_n_heads * c.dsa_head_dim, D, 0, 0);
                }
                if (is_moe) encodeRouteTopk(k, e, sc, &bw.ffn.moe, rows, E, topk, c.router_bias_in_logit, c.routed_scale);
                e.barrier();

                // Wave 4: kv_store (+ MoE route_plan if late_plan, else mxfp4_w1)
                e.setPipeline(k.kv_store);
                e.setBuffer(sc.qkv_gate, 0, 0);
                e.setBuffer(sc.idx_k, 0, 1);
                e.setBuffer(sl.k_cache, ko, 2);
                e.setBuffer(sl.v_cache, ko, 3);
                e.setBuffer(sl.ik_cache, iko, 4);
                e.setValue(krn.KvStoreArgs{ .rows = rows, .pos = pos, .qkv_stride = qkv_dim, .q_dim = qd }, 5);
                e.dispatchGroups(mtl.Size.of(1, rows, 1), mtl.Size.of(256, 1, 1));
                if (is_moe) {
                    const mw = &bw.ffn.moe;
                    if (late_plan) encodeRoutePlan(k, e, sc, rows * topk, E, tile_m) else encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, use_grp, use_ver, use_nax_moe, use_m64, max_tiles);
                }
                e.barrier();

                // Wave 5: DSA indexer scores + topk (if sparse), (+ MoE mxfp4_w1 if late_plan, else w2)
                if (need_dsa) {
                    const dsa_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.dsa_head_dim * c.dsa_n_heads)));
                    var roff: u32 = 0;
                    var launched_moe = false;
                    while (roff < rows) : (roff += dsa_batch_rows) {
                        const br = @min(dsa_batch_rows, rows - roff);
                        const max_kv = pos + roff + br;
                        if (max_kv <= c.dsa_topk) continue;
                        if (k.use_nax and br >= 8) {
                            e.setPipeline(k.dsa_scores_nax.?);
                            e.setBuffer(sc.idx_q, 0, 0);
                            e.setBuffer(sc.idx_w, 0, 1);
                            e.setBuffer(sl.ik_cache, iko, 2);
                            e.setBuffer(sc.dsa_scores, 0, 3);
                            e.setValue(krn.DsaScoreArgs{ .rows = br, .pos = pos, .row_off = roff, .stride = m.score_stride, .n_heads = c.dsa_n_heads, .scale = dsa_scale }, 4);
                            e.dispatchGroups(mtl.Size.of((max_kv + 127) / 128, (br + 15) / 16, 1), mtl.Size.of(128, 1, 1));
                        } else {
                            e.setPipeline(k.dsa_scores);
                            e.setBuffer(sc.idx_q, 0, 0);
                            e.setBuffer(sc.idx_w, 0, 1);
                            e.setBuffer(sl.ik_cache, iko, 2);
                            e.setBuffer(sc.dsa_scores, 0, 3);
                            e.setValue(krn.DsaScoreArgs{ .rows = br, .pos = pos, .row_off = roff, .stride = m.score_stride, .n_heads = c.dsa_n_heads, .scale = dsa_scale }, 4);
                            e.dispatchGroups(mtl.Size.of((max_kv + 3) / 4, br, 1), mtl.Size.of(128, 1, 1));
                        }
                        if (is_moe and !launched_moe) {
                            const mw = &bw.ffn.moe;
                            if (late_plan) encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, true, use_ver, use_nax_moe, use_m64, max_tiles) else encodeMxfp4W2(k, e, sc, mw, L, I, topk, use_grp, use_ver, use_nax_moe, use_m64, max_tiles);
                            launched_moe = true;
                        }
                        e.barrier();

                        e.setPipeline(k.dsa_topk);
                        e.setBuffer(sc.dsa_scores, 0, 0);
                        e.setBuffer(sc.topk_idx, 0, 1);
                        e.setValue(krn.DsaTopkArgs{ .rows = br, .pos = pos, .row_off = roff, .stride = m.score_stride, .topk = c.dsa_topk }, 2);
                        e.dispatchGroups(mtl.Size.of(br, 1, 1), mtl.Size.of(256, 1, 1));
                        e.barrier();
                    }
                    if (is_moe and !launched_moe) {
                        const mw = &bw.ffn.moe;
                        if (late_plan) encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, true, use_ver, use_nax_moe, use_m64, max_tiles) else encodeMxfp4W2(k, e, sc, mw, L, I, topk, use_grp, use_ver, use_nax_moe, use_m64, max_tiles);
                        e.barrier();
                    }
                } else if (is_moe) {
                    const mw = &bw.ffn.moe;
                    if (late_plan) encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, true, use_ver, use_nax_moe, use_m64, max_tiles) else encodeMxfp4W2(k, e, sc, mw, L, I, topk, use_grp, use_ver, use_nax_moe, use_m64, max_tiles);
                    e.barrier();
                }

                // Wave 6: MQA attention (+ MoE next stage)
                const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
                const eff_keys: u32 = @min(pos + 1, c.dsa_topk);
                const splits: u32 = if (rows > 1) max_mqa_splits else (if (eff_keys <= 128) 1 else if (eff_keys <= 512) 8 else if (eff_keys <= 1024) 16 else max_mqa_splits);
                const mqa_args: krn.MqaArgs = .{ .rows = rows, .pos = pos, .n_heads = c.n_heads, .qkv_stride = qkv_dim, .topk = c.dsa_topk, .splits = splits, .scale = scale };
                if (rows <= max_verify_rows) {
                    e.setPipeline(k.mqa_split);
                    e.setBuffer(sc.qkv_gate, 0, 0);
                    e.setBuffer(sl.k_cache, ko, 1);
                    e.setBuffer(sl.v_cache, ko, 2);
                    e.setBuffer(sc.topk_idx, 0, 3);
                    e.setBuffer(sc.mqa_part_o, 0, 4);
                    e.setBuffer(sc.mqa_part_ml, 0, 5);
                    e.setValue(mqa_args, 6);
                    e.dispatchGroups(mtl.Size.of((c.n_heads + 3) / 4, splits, rows), mtl.Size.of(128, 1, 1));
                    if (is_moe) {
                        if (late_plan) encodeMxfp4W2(k, e, sc, &bw.ffn.moe, L, I, topk, true, use_ver, use_nax_moe, use_m64, max_tiles) else encodeMoeCombine(k, e, sc, &bw.ffn.moe, rows, L, topk, use_grp, c.norm_eps);
                    }
                    e.barrier();

                    e.setPipeline(k.mqa_merge);
                    e.setBuffer(sc.mqa_part_o, 0, 0);
                    e.setBuffer(sc.mqa_part_ml, 0, 1);
                    e.setBuffer(sc.attn_out, 0, 2);
                    e.setValue(mqa_args, 3);
                    e.dispatchGroups(mtl.Size.of(c.n_heads, rows, 1), mtl.Size.of(256, 1, 1));
                    if (is_moe and !late_plan) lin(k, e, sc.latent_out, bw.ffn.moe.up_proj, if (q8b) |q| q.up_proj else null, sc.extra, false, rows, D, L, 0, 0);
                    e.barrier();
                } else {
                    if (k.use_nax and rows >= 16) {
                        e.setPipeline(k.mqa_nax.?);
                        e.setBuffer(sc.qkv_gate, 0, 0);
                        e.setBuffer(sl.k_cache, ko, 1);
                        e.setBuffer(sl.v_cache, ko, 2);
                        e.setBuffer(sc.topk_idx, 0, 3);
                        e.setBuffer(sc.attn_out, 0, 4);
                        e.setValue(mqa_args, 5);
                        e.dispatchGroups(mtl.Size.of(c.n_heads / 16, rows, 1), mtl.Size.of(128, 1, 1));
                    } else {
                        e.setPipeline(k.mqa_attn);
                        e.setBuffer(sc.qkv_gate, 0, 0);
                        e.setBuffer(sl.k_cache, ko, 1);
                        e.setBuffer(sl.v_cache, ko, 2);
                        e.setBuffer(sc.topk_idx, 0, 3);
                        e.setBuffer(sc.attn_out, 0, 4);
                        e.setValue(mqa_args, 5);
                        e.dispatchGroups(mtl.Size.of((c.n_heads + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
                    }
                    if (is_moe) encodeMxfp4W2(k, e, sc, &bw.ffn.moe, L, I, topk, true, use_ver, use_nax_moe, use_m64, max_tiles);
                    e.barrier();
                }

                // Wave 7: attn wo (+ MoE combine if late_plan)
                lin(k, e, sc.attn_out, fw.wo, if (q8b) |q| q.wo else null, sc.upd, false, rows, D, qd, 0, 0);
                if (is_moe and late_plan) encodeMoeCombine(k, e, sc, &bw.ffn.moe, rows, L, topk, true, c.norm_eps);
                e.barrier();

                // Wave 8: fused write mixer update + read next sub-block (+ MoE up_proj if late_plan)
                encodePostMixerWriteRead(k, e, sc, bw, next_bw, next_moe, rows, D, c.norm_eps);
                if (is_moe and late_plan) lin(k, e, sc.latent_out, bw.ffn.moe.up_proj, if (q8b) |q| q.up_proj else null, sc.extra, false, rows, D, L, 0, 0);
                e.barrier();
            } else {
                const gw = &bw.mixer.gdp;
                const qkv_c = c.gdpQkvDim();
                const od = c.gdpOutDim();
                const tot_qkv = qkv_c + od;
                const db_dim = c.gdp_n_heads * (1 + c.gdp_num_householder);
                const co = @as(usize, spec.attn_idx) * conv_layer_bytes;
                const so = @as(usize, spec.attn_idx) * ssm_layer_bytes;
                const use_gdp_chunk = k.use_nax and rows >= 32 and c.gdp_num_householder == 3;

                // Wave 2: wqkv_gate, w_decay_beta (+ MoE gate, down_proj)
                lin(k, e, sc.normed, gw.wqkv_gate, if (q8b) |q| q.wqkv_gate else null, sc.qkv_gate, false, rows, tot_qkv, D, 0, 0);
                lin(k, e, sc.normed, gw.w_decay_beta, if (q8b) |q| q.w_db else null, sc.db, true, rows, db_dim, D, 0, 0);
                if (is_moe) {
                    const mw = &bw.ffn.moe;
                    lin(k, e, sc.shortcut, mw.gate, if (q8b) |q| q.gate else null, sc.router_logits, true, rows, E, D, 0, 0);
                    lin(k, e, sc.shortcut, mw.down_proj, if (q8b) |q| q.down_proj else null, sc.latent_in, false, rows, L, D, 0, 0);
                }
                e.barrier();

                if (use_gdp_chunk) {
                    const nc: u32 = (rows * 3 + 63) / 64;
                    const layout = gdpChunkLayout(c, rows, nc);
                    const n_tok_tgs: u32 = (nc * 64 + 2) / 3;

                    // Wave 3: fused conv1d+silu+L2norm+scatter (+ MoE route_topk)
                    e.setPipeline(k.gdp_chunk_prep.?);
                    e.setBuffer(sc.qkv_gate, 0, 0);
                    e.setBuffer(gw.conv1d, 0, 1);
                    e.setBuffer(sl.conv, co, 2);
                    e.setBuffer(sc.db, 0, 3);
                    e.setBuffer(gw.a_log, 0, 4);
                    e.setBuffer(gw.dt_bias, 0, 5);
                    e.setBuffer(sc.gdp_chunk, 0, 6);
                    e.setValue(layout.args, 7);
                    e.dispatchGroups(mtl.Size.of(c.gdp_n_heads, n_tok_tgs, 1), mtl.Size.of(128, 1, 1));
                    if (is_moe) encodeRouteTopk(k, e, sc, &bw.ffn.moe, rows, E, topk, c.router_bias_in_logit, c.routed_scale);
                    e.barrier();

                    // Wave 4: WY prep + conv1d_tail (+ MoE route_plan)
                    e.setPipeline(k.conv1d_tail);
                    e.setBuffer(sc.qkv_gate, 0, 0);
                    e.setBuffer(sl.conv, co, 1);
                    e.setValue(krn.ConvArgs{ .rows = rows, .C = qkv_c, .qkv_stride = tot_qkv }, 2);
                    e.dispatchGroups(mtl.Size.of((qkv_c + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
                    e.setPipeline(k.gdp_chunk_wy.?);
                    e.setBuffer(sc.gdp_chunk, 0, 0);
                    e.setValue(layout.args, 1);
                    e.dispatchGroups(mtl.Size.of(c.gdp_n_heads, nc, 1), mtl.Size.of(128, 1, 1));
                    if (is_moe) encodeRoutePlan(k, e, sc, rows * topk, E, tile_m);
                    e.barrier();

                    // Wave 5: inter-chunk recurrence (+ MoE mxfp4_w1)
                    e.setPipeline(k.gdp_chunk_recur.?);
                    e.setBuffer(sl.ssm, so, 0);
                    e.setBuffer(sc.gdp_chunk, 0, 1);
                    e.setBuffer(sc.attn_out, 0, 2);
                    e.setValue(layout.args, 3);
                    e.dispatchGroups(mtl.Size.of(2, c.gdp_n_heads, 1), mtl.Size.of(128, 1, 1));
                    if (is_moe) encodeMxfp4W1(k, e, sc, &bw.ffn.moe, L, I, topk, c.clamp_scale, true, use_ver, use_nax_moe, use_m64, max_tiles);
                    e.barrier();

                    // Wave 6: rmsnorm_gated (+ MoE mxfp4_w2)
                    e.setPipeline(k.rmsnorm_gated);
                    e.setBuffer(sc.attn_out, 0, 0);
                    e.setBuffer(sc.qkv_gate, 0, 1);
                    e.setBuffer(gw.o_norm, 0, 2);
                    e.setValue(krn.GatedNormArgs{ .rows = rows, .n_heads = c.gdp_n_heads, .qkv_stride = tot_qkv, .gate_off = qkv_c, .eps = c.norm_eps }, 3);
                    e.dispatchGroups(mtl.Size.of(c.gdp_n_heads, rows, 1), mtl.Size.of(32, 1, 1));
                    if (is_moe) encodeMxfp4W2(k, e, sc, &bw.ffn.moe, L, I, topk, true, use_ver, use_nax_moe, use_m64, max_tiles);
                    e.barrier();

                    // Wave 7: gdp wo (+ MoE combine)
                    k.linear(e, .{ .buf = sc.attn_out }, .{ .buf = gw.wo }, .{ .buf = sc.upd }, false, rows, D, od, 0, 0, 0, 0);
                    if (is_moe) encodeMoeCombine(k, e, sc, &bw.ffn.moe, rows, L, topk, true, c.norm_eps);
                    e.barrier();

                    // Wave 8: fused write mixer update + read next sub-block (+ MoE up_proj)
                    encodePostMixerWriteRead(k, e, sc, bw, next_bw, next_moe, rows, D, c.norm_eps);
                    if (is_moe) lin(k, e, sc.latent_out, bw.ffn.moe.up_proj, if (q8b) |q| q.up_proj else null, sc.extra, false, rows, D, L, 0, 0);
                    e.barrier();
                } else {
                    const do_save = opts.save_hist and rows > 1 and rows <= max_verify_rows and sl.conv_hist != null and sl.ssm_hist != null;
                    // Wave 3: conv1d_silu (+ MoE route_topk)
                    if (rows <= 16) {
                        if (do_save) {
                            e.setPipeline(k.conv1d_silu_save);
                            e.setBuffer(sc.qkv_gate, 0, 0);
                            e.setBuffer(gw.conv1d, 0, 1);
                            e.setBuffer(sl.conv, co, 2);
                            e.setBuffer(sl.conv_hist.?, co, 3);
                            e.setBuffer(sc.qkv_conv, 0, 4);
                            e.setValue(krn.ConvSaveArgs{ .rows = rows, .C = qkv_c, .qkv_stride = tot_qkv, .hist_stride = m.conv_slot_bytes / 2 }, 5);
                        } else {
                            e.setPipeline(k.conv1d_silu);
                            e.setBuffer(sc.qkv_gate, 0, 0);
                            e.setBuffer(gw.conv1d, 0, 1);
                            e.setBuffer(sl.conv, co, 2);
                            e.setBuffer(sc.qkv_conv, 0, 3);
                            e.setValue(krn.ConvArgs{ .rows = rows, .C = qkv_c, .qkv_stride = tot_qkv }, 4);
                        }
                        e.dispatchGroups(mtl.Size.of((qkv_c + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
                    } else {
                        e.setPipeline(k.conv1d_silu_pf);
                        e.setBuffer(sc.qkv_gate, 0, 0);
                        e.setBuffer(gw.conv1d, 0, 1);
                        e.setBuffer(sl.conv, co, 2);
                        e.setBuffer(sc.qkv_conv, 0, 3);
                        e.setValue(krn.ConvArgs{ .rows = rows, .C = qkv_c, .qkv_stride = tot_qkv }, 4);
                        e.dispatchGroups(mtl.Size.of((qkv_c + 255) / 256, rows, 1), mtl.Size.of(256, 1, 1));
                    }
                    if (is_moe) encodeRouteTopk(k, e, sc, &bw.ffn.moe, rows, E, topk, c.router_bias_in_logit, c.routed_scale);
                    e.barrier();

                    // Wave 4+5: fused gdp_recur_gated for non-MoE decode/verify (eliminates rmsnorm_gated dispatch & barrier)
                    if (!is_moe and rows <= 16) {
                        e.setPipeline(if (do_save) k.gdp_recur_gated_save else k.gdp_recur_gated);
                        e.setBuffer(sc.qkv_conv, 0, 0);
                        e.setBuffer(sc.db, 0, 1);
                        e.setBuffer(gw.a_log, 0, 2);
                        e.setBuffer(gw.dt_bias, 0, 3);
                        e.setBuffer(sl.ssm, so, 4);
                        e.setBuffer(if (do_save) sl.ssm_hist.? else sl.ssm, if (do_save) so else 0, 5);
                        e.setBuffer(sc.qkv_gate, 0, 6);
                        e.setBuffer(gw.o_norm, 0, 7);
                        e.setBuffer(sc.attn_out, 0, 8);
                        e.setValue(krn.GdpGatedArgs{
                            .rows = rows,
                            .n_heads = c.gdp_n_heads,
                            .num_hh = c.gdp_num_householder,
                            .q_dim = c.gdpQDim(),
                            .k_dim = c.gdpKDim(),
                            .qkv_c = qkv_c,
                            .qkv_stride = tot_qkv,
                            .gate_off = qkv_c,
                            .db_stride = db_dim,
                            .decay_lower_bound = c.gdp_decay_lower_bound,
                            .eps = c.norm_eps,
                            .hist_stride_f4 = if (do_save) m.ssm_slot_bytes / 16 else 0,
                        }, 9);
                        e.dispatchGroups(mtl.Size.of(1, c.gdp_n_heads, 1), mtl.Size.of(256, 1, 1));
                        e.barrier();
                    } else {
                        // Wave 4: gdp_recur (+ conv1d_tail if pf) (+ MoE route_plan if late_plan, else mxfp4_w1)
                        if (rows > 16) {
                            e.setPipeline(k.conv1d_tail);
                            e.setBuffer(sc.qkv_gate, 0, 0);
                            e.setBuffer(sl.conv, co, 1);
                            e.setValue(krn.ConvArgs{ .rows = rows, .C = qkv_c, .qkv_stride = tot_qkv }, 2);
                            e.dispatchGroups(mtl.Size.of((qkv_c + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
                        }
                        if (do_save) {
                            e.setPipeline(k.gdp_recur_r4_save);
                            e.setBuffer(sc.qkv_conv, 0, 0);
                            e.setBuffer(sc.db, 0, 1);
                            e.setBuffer(gw.a_log, 0, 2);
                            e.setBuffer(gw.dt_bias, 0, 3);
                            e.setBuffer(sl.ssm, so, 4);
                            e.setBuffer(sl.ssm_hist.?, so, 5);
                            e.setBuffer(sc.attn_out, 0, 6);
                            e.setValue(krn.GdpSaveArgs{
                                .rows = rows,
                                .n_heads = c.gdp_n_heads,
                                .num_hh = c.gdp_num_householder,
                                .q_dim = c.gdpQDim(),
                                .k_dim = c.gdpKDim(),
                                .qkv_c = qkv_c,
                                .db_stride = db_dim,
                                .decay_lower_bound = c.gdp_decay_lower_bound,
                                .hist_stride_f4 = m.ssm_slot_bytes / 16,
                            }, 7);
                            e.dispatchGroups(mtl.Size.of(4, c.gdp_n_heads, 1), mtl.Size.of(128, 1, 1));
                        } else {
                            const gdp_args = krn.GdpArgs{
                                .rows = rows,
                                .n_heads = c.gdp_n_heads,
                                .num_hh = c.gdp_num_householder,
                                .q_dim = c.gdpQDim(),
                                .k_dim = c.gdpKDim(),
                                .qkv_c = qkv_c,
                                .db_stride = db_dim,
                                .decay_lower_bound = c.gdp_decay_lower_bound,
                            };
                            e.setPipeline(if (rows >= 32) k.gdp_recur_r1 else k.gdp_recur_r4);
                            e.setBuffer(sc.qkv_conv, 0, 0);
                            e.setBuffer(sc.db, 0, 1);
                            e.setBuffer(gw.a_log, 0, 2);
                            e.setBuffer(gw.dt_bias, 0, 3);
                            e.setBuffer(sl.ssm, so, 4);
                            e.setBuffer(sc.attn_out, 0, 5);
                            e.setValue(gdp_args, 6);
                            e.dispatchGroups(mtl.Size.of(if (rows >= 32) @as(usize, 16) else @as(usize, 4), c.gdp_n_heads, 1), mtl.Size.of(128, 1, 1));
                        }
                        if (is_moe) {
                            const mw = &bw.ffn.moe;
                            if (late_plan) encodeRoutePlan(k, e, sc, rows * topk, E, tile_m) else encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, use_grp, use_ver, use_nax_moe, use_m64, max_tiles);
                        }
                        e.barrier();

                        // Wave 5: rmsnorm_gated (+ MoE mxfp4_w1 if late_plan, else w2)
                        e.setPipeline(k.rmsnorm_gated);
                        e.setBuffer(sc.attn_out, 0, 0);
                        e.setBuffer(sc.qkv_gate, 0, 1);
                        e.setBuffer(gw.o_norm, 0, 2);
                        e.setValue(krn.GatedNormArgs{ .rows = rows, .n_heads = c.gdp_n_heads, .qkv_stride = tot_qkv, .gate_off = qkv_c, .eps = c.norm_eps }, 3);
                        e.dispatchGroups(mtl.Size.of(c.gdp_n_heads, rows, 1), mtl.Size.of(32, 1, 1));
                        if (is_moe) {
                            const mw = &bw.ffn.moe;
                            if (late_plan) encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, true, use_ver, use_nax_moe, use_m64, max_tiles) else encodeMxfp4W2(k, e, sc, mw, L, I, topk, use_grp, use_ver, use_nax_moe, use_m64, max_tiles);
                        }
                        e.barrier();
                    }

                    // Wave 6: gdp wo (+ MoE w2 if late_plan, else combine)
                    lin(k, e, sc.attn_out, gw.wo, if (q8b) |q| q.wo else null, sc.upd, false, rows, D, od, 0, 0);
                    if (is_moe) {
                        const mw = &bw.ffn.moe;
                        if (late_plan) encodeMxfp4W2(k, e, sc, mw, L, I, topk, true, use_ver, use_nax_moe, use_m64, max_tiles) else encodeMoeCombine(k, e, sc, mw, rows, L, topk, use_grp, c.norm_eps);
                    }
                    e.barrier();

                    // Wave 7: fused write mixer update + read next sub-block (+ MoE combine if late_plan, else up_proj)
                    encodePostMixerWriteRead(k, e, sc, bw, next_bw, next_moe, rows, D, c.norm_eps);
                    if (is_moe) {
                        const mw = &bw.ffn.moe;
                        if (late_plan) encodeMoeCombine(k, e, sc, mw, rows, L, topk, true, c.norm_eps) else lin(k, e, sc.latent_out, mw.up_proj, if (q8b) |q| q.up_proj else null, sc.extra, false, rows, D, L, 0, 0);
                    }
                    e.barrier();
                }
            }

            // Optional FFN (sc.normed already populated by encodePostMixerWriteRead; write fuses into next block's entry read).
            switch (bw.ffn) {
                .none => {},
                .dense => |*dw| {
                    lin(k, e, sc.normed, dw.w1, if (q8b) |q| q.w1 else null, sc.ffn_mid, false, rows, c.hidden_dim, D, krn.lin_act, c.clamp_scale);
                    e.barrier();
                    lin(k, e, sc.ffn_mid, dw.w2, if (q8b) |q| q.w2 else null, sc.upd, false, rows, D, c.hidden_dim, 0, 0);
                    e.barrier();
                    encodeWriteToNextBlock(k, e, sc, false, dw.conn, next_bw, next_moe, rows, D, c.norm_eps);
                    e.barrier();
                },
                .moe => |*mw| {
                    lin(k, e, sc.normed, mw.sh_w1, if (q8b) |q| q.sh_w1 else null, sc.sh_mid, false, rows, I, D, krn.lin_act, c.clamp_scale);
                    const need_late_up = !spec.is_full_attn and late_plan and !(k.use_nax and rows >= 32 and c.gdp_num_householder == 3);
                    if (need_late_up) {
                        lin(k, e, sc.latent_out, mw.up_proj, if (q8b) |q| q.up_proj else null, sc.extra, false, rows, D, L, 0, 0);
                    }
                    e.barrier();
                    lin(k, e, sc.sh_mid, mw.sh_w2, if (q8b) |q| q.sh_w2 else null, sc.upd, false, rows, D, I, 0, 0);
                    e.barrier();
                    encodeWriteToNextBlock(k, e, sc, true, mw.conn, next_bw, next_moe, rows, D, c.norm_eps);
                    e.barrier();
                },
            }
        }

        // 3. Final readout + LM head (FP32 logits) + GPU argmax (+ optional MTP prefill absorb)
        const q8_lm: ?Q8Mat = if (m.q8) |*qs| qs.lm_head else null;
        if (opts.all_logits) {
            if (opts.save_last_h and sl.last_h != null) {
                e.setPipeline(k.wide_read_norm_save);
                e.setBuffer(sc.streams, 0, 0);
                e.setBuffer(m.model.norm, 0, 1);
                e.setBuffer(sl.last_h.?, 0, 2);
                e.setBuffer(sc.normed, 0, 3);
                e.setValue(krn.WideReadSaveArgs{ .rows = rows, .D = D, .write_norm = 3, .r0 = m.model.readout[0], .r1 = m.model.readout[1], .r2 = m.model.readout[2], .eps = c.norm_eps }, 4);
                e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
            } else {
                encodeWideRead(k, e, sc.streams, m.model.norm, sc.normed, rows, D, m.model.readout, c.norm_eps);
            }
            e.barrier();
            lin(k, e, sc.normed, m.model.lm_head, q8_lm, sl.logits, true, rows, c.vocab_size, D, 0, 0);
            e.barrier();
            e.setPipeline(k.argmax_f32);
            e.setBuffer(sl.logits, 0, 0);
            e.setBuffer(sl.argmax, 0, 1);
            e.setValue(c.vocab_size, 2);
            e.dispatchGroups(mtl.Size.of(1, rows, 1), mtl.Size.of(1024, 1, 1));
        } else {
            const mlen: u32 = @intCast(opts.mtp_follow.len);
            const last_off = @as(usize, rows - 1) * 3 * D * 2;
            var did_read = false;
            if (mlen > 0 and m.model.mtp != null) {
                e.setPipeline(k.wide_read_norm_save);
                e.setBuffer(sc.streams, 0, 0);
                e.setBuffer(m.model.norm, 0, 1);
                e.setBuffer(sc.raw_h, 0, 2);
                e.setBuffer(sc.normed, 0, 3);
                e.setValue(krn.WideReadSaveArgs{ .rows = mlen, .D = D, .write_norm = 2, .r0 = m.model.readout[0], .r1 = m.model.readout[1], .r2 = m.model.readout[2], .eps = c.norm_eps }, 4);
                e.dispatchGroups(mtl.Size.of(mlen, 1, 1), mtl.Size.of(256, 1, 1));
                did_read = true;
            }
            if (opts.save_last_h and sl.last_h != null) {
                e.setPipeline(k.wide_read_norm_save);
                e.setBuffer(sc.streams, last_off, 0);
                e.setBuffer(m.model.norm, 0, 1);
                e.setBuffer(sl.last_h.?, 0, 2);
                e.setBuffer(sc.normed, 0, 3);
                e.setValue(krn.WideReadSaveArgs{ .rows = 1, .D = D, .write_norm = @as(u32, @intFromBool(opts.need_logits)) | 2, .r0 = m.model.readout[0], .r1 = m.model.readout[1], .r2 = m.model.readout[2], .eps = c.norm_eps }, 4);
                e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
                did_read = true;
            } else if (opts.need_logits) {
                e.setPipeline(k.wide_read_norm);
                e.setBuffer(sc.streams, last_off, 0);
                e.setBuffer(m.model.norm, 0, 1);
                e.setBuffer(sc.normed, 0, 2);
                e.setValue(krn.WideReadArgs{ .rows = 1, .D = D, .r0 = m.model.readout[0], .r1 = m.model.readout[1], .r2 = m.model.readout[2], .eps = c.norm_eps }, 3);
                e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
                did_read = true;
            }
            if (did_read) e.barrier();
            if (opts.need_logits) {
                lin(k, e, sc.normed, m.model.lm_head, q8_lm, sl.logits, true, 1, c.vocab_size, D, 0, 0);
                e.barrier();
                e.setPipeline(k.argmax_f32);
                e.setBuffer(sl.logits, 0, 0);
                e.setBuffer(sl.argmax, 0, 1);
                e.setValue(c.vocab_size, 2);
                e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1024, 1, 1));
                if (mlen > 0 and m.model.mtp != null) e.barrier();
            }
            if (mlen > 0) if (m.model.mtp) |*mt| {
                const q8_mlin: ?Q8Mat = if (opts.allow_q8) (if (m.q8) |*qs| qs.mtp_linear else null) else null;
                const q8_mblk: ?*const Q8Block = if (opts.allow_q8) (if (m.q8) |*qs| &qs.mtp_block else null) else null;
                encodeMtpFuse(k, e, sc.mtp_ids, 0, m.model.embed, sc.raw_h, 0, mt.norm_e, mt.norm_h, sc.mtp_cat, mlen, D, 0, 0, c.norm_eps);
                e.barrier();
                lin(k, e, sc.mtp_cat, mt.linear, q8_mlin, sc.mtp_h, false, mlen, D, D * 2, 0, 0);
                e.barrier();
                encodeMtpLayer(k, e, sc, mt, q8_mblk, sl.mtp_k_cache.?, sl.mtp_v_cache.?, sl.mtp_ik_cache.?, c, m.score_stride, sc.mtp_h, sl.mtp_pos, mlen);
            };
        }

        e.end();
        cb.commit();
        cb.wait();
        m.queue.roundEnd();
        if (cb.failure()) |msg| {
            std.log.err("mistral5: Metal command buffer failed: {s}", .{msg});
            m.healthy.store(false, .release);
            return error.Mistral5GpuFailed;
        }
        sl.pos = pos + rows;
        if (!opts.all_logits and opts.mtp_follow.len > 0 and m.model.mtp != null) {
            sl.mtp_pos += @intCast(opts.mtp_follow.len);
        }
    }

    pub fn slotLogits(m: *Metal, slot: u32) []f32 {
        return m.slotLogitsRow(slot, 0);
    }

    pub fn slotLogitsRow(m: *Metal, slot: u32, row: u32) []f32 {
        const v: usize = m.model.c.vocab_size;
        return m.slots[slot].logits.slice(f32, max_verify_rows * v)[row * v .. (row + 1) * v];
    }

    pub fn slotArgmax(m: *Metal, slot: u32) u32 {
        return m.slots[slot].argmax.slice(u32, 1)[0];
    }

    pub fn slotArgmaxRow(m: *Metal, slot: u32, row: u32) u32 {
        return m.slots[slot].argmax.slice(u32, max_verify_rows)[row];
    }

    pub fn facts(m: *const Metal) lanes.Model {
        if (m.mtp_depth > 0) {
            return .{
                .exact_width = 1 + m.mtp_depth,
                .hidden_rows = false,
                .batch_rows = gpu_rows,
                .max_streams = @intCast(m.slots.len),
                .streams_exact = false,
                .copy_drafts = false,
                .mtp = true,
                .speculate = true,
                .speculate_early = false,
                .drafts = m.mtp_depth,
                .draft_prior = &.{ 0.72, 0.58, 0.52 },
                .plain_guard = true,
                .window_costs = if (m.has_win_costs) m.win_costs[0 .. 1 + m.mtp_depth] else &.{},
                .mtp_step_ms = m.mtp_step_ms,
            };
        }
        return .{ .exact_width = 1, .hidden_rows = false, .batch_rows = gpu_rows, .max_streams = @intCast(m.slots.len), .streams_exact = false, .copy_drafts = false };
    }

    pub fn backend(m: *Metal) be.Backend {
        return .{ .ptr = m, .chunk_invariant = false, .vtable = &.{
            .prefill = prefill,
            .prefill_step = step,
            .cancel_prefill = cancelPrefill,
            .reports_fill = true,
            .first = first,
            .first_masked = firstMasked,
            .queue = queueOne,
            .read = read,
            .verify = verify,
            .keep = keep,
            .draft = draft,
            .held = held,
            .release = release,
        } };
    }

    fn self(ptr: *anyopaque) *Metal {
        return @ptrCast(@alignCast(ptr));
    }

    pub fn find(m: *const Metal, s: *const lanes.Stream) !u32 {
        for (m.slots, 0..) |sl, i| if (sl.stream == s) return @intCast(i);
        return error.UnknownMistral5Stream;
    }

    fn acquire(m: *Metal, s: *lanes.Stream) !u32 {
        if (!m.healthy.load(.acquire)) return error.Mistral5EngineFailed;
        if (s.prompt_len == 0 or s.prompt_len > m.max_ctx or s.max_new > m.max_ctx - s.prompt_len) return error.Mistral5ContextLimit;
        if (s.embedding != null) return error.Mistral5TextOnly;
        if (s.images.len > 0 and (m.model.vision == null or m.vis_scratch == null)) return error.Mistral5TextOnly;
        if (s.logprobs != null or s.prompt_logprobs != null) return error.Mistral5LogprobsUnsupported;
        for (s.prompt()) |id| if (id >= m.model.c.vocab_size) return error.Mistral5TokenOutOfRange;
        for (m.slots, 0..) |*sl, i| if (sl.stream == null) {
            const slot: u32 = @intCast(i);
            m.resetSlot(slot);
            errdefer m.resetSlot(slot);
            if (s.reuse.saved) |saved| {
                const snap_mod = @import("snapshot.zig");
                const snap: *const snap_mod.Snap = @ptrCast(@alignCast(saved));
                if (snap_mod.restore(m, slot, snap, s)) {
                    s.cached = snap.at;
                    s.fill_at.store(snap.at, .release);
                } else |err| {
                    m.resetSlot(slot);
                    s.cached = 0;
                    s.fill_at.store(0, .release);
                    s.reuse_failed = true;
                    s.reuse_error = err;
                }
            } else {
                s.cached = 0;
                s.fill_at.store(0, .release);
            }
            if (s.images.len > 0) try m.encodeSlotImages(slot, s.images, s.prompt_len, s.cached);
            sl.stream = s;
            return slot;
        };
        return error.Mistral5NoStreamSlot;
    }

    fn prefill(ptr: *anyopaque, s: *lanes.Stream) !void {
        while (!try step(ptr, s, 0)) {}
    }

    fn step(ptr: *anyopaque, s: *lanes.Stream, max_rows: u32) !bool {
        const m = self(ptr);
        const slot = m.find(s) catch try m.acquire(s);
        const pos = m.slots[slot].pos;
        if (s.isCancelled()) {
            s.keepInterruptedPrefill(pos);
            return error.Cancelled;
        }
        if (s.yields()) {
            s.keepInterruptedPrefill(pos);
            return error.Yielded;
        }
        if (pos == s.prompt_len) return true;
        const limit = if (max_rows == 0) gpu_rows else @min(gpu_rows, max_rows);
        var end = @min(s.prompt_len, pos + limit);
        for (s.chunks) |cut| if (cut > pos) {
            end = @min(end, cut);
            break;
        };
        for (s.reuse.marks) |cut| if (cut > pos) {
            end = @min(end, cut);
            break;
        };
        const rows: u32 = @intCast(end - pos);
        const is_last = (end == s.prompt_len);
        const want_mtp = m.mtp_depth > 0 and s.drafts and m.model.mtp != null;
        const mtp_end = if (want_mtp) @min(end, s.prompt_len - 1) else pos;
        const mtp_follow: []const u32 = if (want_mtp and mtp_end > pos) s.prompt()[pos + 1 .. mtp_end + 1] else &.{};
        try m.forwardSlotEx(slot, s.prompt()[pos..end], .{
            .need_logits = is_last and s.max_new > 0,
            .save_last_h = want_mtp and is_last and s.max_new > 0,
            .allow_q8 = false,
            .mtp_follow = mtp_follow,
        });
        lanes.prefill_widths.completed(m.a, s, rows);
        s.fill_at.store(@intCast(end), .release);
        if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(end)) != null) {
            if (s.reuse.hook) |hook| hook.at(hook.ptr, s, @intCast(end));
        }
        return is_last;
    }

    fn cancelPrefill(ptr: *anyopaque, s: *lanes.Stream) !void {
        const m = self(ptr);
        const slot = m.find(s) catch return;
        s.keepInterruptedPrefill(m.slots[slot].pos);
    }

    fn drawRow(m: *Metal, s: *lanes.Stream, slot: u32, row: u32, pos: u64, mask: []const u32) !u32 {
        const need_sample = if (s.sampling) |samp| samp.temperature > 0 else false;
        if (!need_sample and mask.len == 0) return m.slotArgmaxRow(slot, row);
        const raw = m.slotLogitsRow(slot, row);
        @memcpy(m.sample_buf, raw);
        if (mask.len > 0) {
            for (m.sample_buf, 0..) |*v, i| {
                if (!lanes.grammar.allows(mask, i)) v.* = -std.math.inf(f32);
            }
        }
        if (need_sample) return lanes.gpu_full.sample(m.a, m.sample_buf, s.sampling.?, @intCast(pos), null);
        return greedy(m.sample_buf);
    }

    fn answer(m: *Metal, token: u32) !u64 {
        m.next = try std.math.add(u64, m.next, 1);
        m.answers[m.next % m.answers.len] = .{ .handle = m.next, .token = token };
        return m.next;
    }

    fn first(ptr: *anyopaque, s: *lanes.Stream, pos: u64) !u64 {
        return firstMasked(ptr, s, pos, &.{});
    }

    fn firstMasked(ptr: *anyopaque, s: *lanes.Stream, pos: u64, mask: []const u32) !u64 {
        const m = self(ptr);
        const slot = try m.find(s);
        if (pos != m.slots[slot].pos) return error.Mistral5Position;
        return m.answer(try m.drawRow(s, slot, 0, pos, mask));
    }

    fn queueOne(ptr: *anyopaque, s: *lanes.Stream, feed: be.Feed, pos: u64) !u64 {
        const m = self(ptr);
        const slot = try m.find(s);
        if (pos != @as(u64, m.slots[slot].pos) + 1) return error.Mistral5Position;
        const tok = switch (feed) {
            .value => |id| id,
            .handle => |h| try read(ptr, h),
        };
        try m.forwardSlot(slot, &.{tok}, true);
        return m.answer(try m.drawRow(s, slot, 0, pos, &.{}));
    }

    fn read(ptr: *anyopaque, handle: u64) !u32 {
        const m = self(ptr);
        const v = m.answers[handle % m.answers.len];
        if (handle == 0 or v.handle != handle) return error.Mistral5StaleDraw;
        return v.token;
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
        const m = self(ptr);
        if (windows.len != out.len) return error.Mistral5Window;
        const vocab = m.model.c.vocab_size;
        const words = (vocab + 31) / 32;
        for (windows, out) |w, o| {
            if (w.parents != null) return error.Mistral5Window;
            const rows_u = w.rows();
            if (rows_u == 0 or rows_u > max_verify_rows or o.sampled.len != rows_u or o.drafts.len < w.held) return error.Mistral5Window;
            if (w.held > 0 and w.tokens.len > 0) return error.Mistral5Window;
            const rows: u32 = @intCast(rows_u);
            const slot = try m.find(w.stream);
            const sl = &m.slots[slot];
            if (w.held > sl.held_count) return error.Mistral5Window;
            for (0..rows) |r| {
                if (w.positions[r] != @as(u64, sl.pos) + 1 + r) return error.Mistral5Position;
            }
            var toks: [max_verify_rows]u32 = undefined;
            toks[0] = w.pending;
            if (w.held > 0) {
                @memcpy(toks[1..rows], sl.held_drafts[0..w.held]);
                @memcpy(o.drafts[0..w.held], sl.held_drafts[0..w.held]);
            } else if (w.tokens.len > 0) {
                @memcpy(toks[1..rows], w.tokens);
            }
            sl.last_verify_start = sl.pos;
            sl.last_verify_rows = rows;
            const want_h = m.mtp_depth > 0 and w.stream.drafts and m.model.mtp != null;
            try m.forwardSlotEx(slot, toks[0..rows], .{
                .need_logits = true,
                .all_logits = true,
                .save_hist = rows > 1,
                .save_last_h = want_h,
            });
            for (0..rows) |r| {
                const ru: u32 = @intCast(r);
                const mask = if (w.masks.len >= (r + 1) * words) w.masks[r * words .. (r + 1) * words] else &.{};
                o.sampled[r] = try m.drawRow(w.stream, slot, ru, w.positions[r], mask);
            }
        }
    }

    pub fn keepSlot(m: *Metal, slot: u32, keep_n: u32) !void {
        const sl = &m.slots[slot];
        if (keep_n == 0 or keep_n > sl.last_verify_rows) return error.Mistral5Window;
        // Defer the SSM/conv rollback blit to the start of the next forwardSlotEx command buffer
        // (draftSlot never touches GDP SSM/conv state, so this avoids a redundant GPU sync).
        sl.pending_rollback = if (keep_n < sl.last_verify_rows) keep_n - 1 else null;
        sl.pos = sl.last_verify_start + keep_n;
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
        const m = self(ptr);
        if (windows.len != paths.len) return error.Mistral5Window;
        for (windows, paths) |w, p| {
            if (p.len == 0) return error.Mistral5Window;
            for (p, 0..) |idx, i| if (idx != i) return error.Mistral5Window;
            const slot = try m.find(w.stream);
            try m.keepSlot(slot, @intCast(p.len));
        }
    }

    pub fn draftSlot(m: *Metal, slot: u32, follow: []const u32, depth: u32) ![]const u32 {
        if (!m.healthy.load(.acquire)) return error.Mistral5EngineFailed;
        const mt = &(m.model.mtp orelse return error.Mistral5NoDraftHead);
        const sl = &m.slots[slot];
        const k_rows: u32 = @intCast(follow.len);
        if (k_rows == 0 or k_rows > max_verify_rows) return error.Mistral5Window;
        if (sl.mtp_pos + k_rows > m.max_ctx) return error.Mistral5ContextLimit;
        for (follow) |id| if (id >= m.model.c.vocab_size) return error.Mistral5TokenOutOfRange;

        const c = &m.model.c;
        const D = c.dim;
        const k = &m.k;
        const sc = &m.scratch;
        @memcpy(sc.mtp_ids.slice(u32, k_rows), follow);

        const commit_pos = sl.mtp_pos + k_rows;
        const room = if (commit_pos < m.max_ctx) m.max_ctx - commit_pos else 0;
        const want_depth: u32 = @min(depth, @min(m.mtp_depth, room));
        const q8_mlin: ?Q8Mat = if (m.q8) |*qs| qs.mtp_linear else null;
        const q8_mblk: ?*const Q8Block = if (m.q8) |*qs| &qs.mtp_block else null;
        const q8_lm: ?Q8Mat = if (m.q8) |*qs| qs.lm_head else null;
        const q4_lm: ?Q8Mat = if (m.q8) |*qs| qs.lm_head_q4 else null;

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        m.queue.roundBegin("mtp_draft");
        const cb = m.queue.commandBuffer();
        const e = cb.compute(.concurrent);

        // Absorb k_rows kept (h, follow_tok) pairs into MTP KV cache at sl.mtp_pos.
        encodeMtpFuse(k, e, sc.mtp_ids, 0, m.model.embed, sl.last_h.?, 0, mt.norm_e, mt.norm_h, sc.mtp_cat, k_rows, D, 0, 0, c.norm_eps);
        e.barrier();
        lin(k, e, sc.mtp_cat, mt.linear, q8_mlin, sc.mtp_h, false, k_rows, D, D * 2, 0, 0);
        e.barrier();
        encodeMtpLayer(k, e, sc, mt, q8_mblk, sl.mtp_k_cache.?, sl.mtp_v_cache.?, sl.mtp_ik_cache.?, c, m.score_stride, sc.mtp_h, sl.mtp_pos, k_rows);

        // Chain up to want_depth speculative drafts (d = 0..want_depth-1) without advancing committed mtp_pos.
        for (0..want_depth) |di| {
            const d: u32 = @intCast(di);
            if (d == 0) {
                const last_h_off = @as(usize, k_rows - 1) * D * 2;
                encodeRmsNorm(k, e, sc.mtp_h, last_h_off, mt.norm, sc.normed, 0, 1, D, c.norm_eps);
                e.barrier();
            } else {
                encodeMtpFuse(k, e, sl.argmax, 0, m.model.embed, sc.normed, 0, mt.norm_e, mt.norm_h, sc.mtp_cat, 1, D, d - 1, 0, c.norm_eps);
                e.barrier();
                lin(k, e, sc.mtp_cat, mt.linear, q8_mlin, sc.mtp_cur_h, false, 1, D, D * 2, 0, 0);
                e.barrier();
                encodeMtpLayer(k, e, sc, mt, q8_mblk, sl.mtp_k_cache.?, sl.mtp_v_cache.?, sl.mtp_ik_cache.?, c, m.score_stride, sc.mtp_cur_h, commit_pos + (d - 1), 1);
                encodeRmsNorm(k, e, sc.mtp_cur_h, 0, mt.norm, sc.normed, 0, 1, D, c.norm_eps);
                e.barrier();
            }
            if (q4_lm) |qm4| {
                const la: krn.LinearArgs = .{ .M = 1, .N = c.vocab_size, .K = D, .x_stride = D, .y_stride = c.vocab_size, .flags = 0, .clamp_scale = 0 };
                e.setPipeline(k.q4_mv_f32_c1);
                e.setBuffer(sc.normed, 0, 0);
                e.setBuffer(qm4.q, 0, 1);
                e.setBuffer(qm4.s, 0, 2);
                e.setBuffer(sl.logits, 0, 3);
                e.setValue(la, 4);
                e.dispatchGroups(mtl.Size.of((c.vocab_size + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
            } else {
                lin(k, e, sc.normed, m.model.lm_head, q8_lm, sl.logits, true, 1, c.vocab_size, D, 0, 0);
            }
            e.barrier();
            e.setPipeline(k.argmax_f32);
            e.setBuffer(sl.logits, 0, 0);
            e.setBuffer(sl.argmax, @as(usize, d) * 4, 1);
            e.setValue(c.vocab_size, 2);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1024, 1, 1));
            if (d + 1 < want_depth) e.barrier();
        }

        e.end();
        cb.commit();
        cb.wait();
        m.queue.roundEnd();
        if (cb.failure()) |msg| {
            std.log.err("mistral5: MTP draft command buffer failed: {s}", .{msg});
            m.healthy.store(false, .release);
            return error.Mistral5GpuFailed;
        }
        sl.mtp_pos = commit_pos;
        sl.held_count = want_depth;
        if (want_depth > 0) @memcpy(sl.held_drafts[0..want_depth], sl.argmax.slice(u32, want_depth));
        return sl.held_drafts[0..want_depth];
    }

    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) !void {
        const m = self(ptr);
        for (requests) |r| {
            if (r.lanes != null or r.early) return error.Mistral5Window;
            if (m.mtp_depth == 0) {
                if (r.depth != 0) return error.Mistral5NoDraftHead;
                continue;
            }
            const slot = try m.find(r.stream);
            var buf: [max_verify_rows]u32 = undefined;
            var k_rows: usize = 0;
            if (r.rows) |path| {
                if (path.len == 0 or path.len > max_verify_rows or r.follow.len != path.len) return error.Mistral5Window;
                for (path, 0..) |idx, i| if (idx != i) return error.Mistral5Window;
                @memcpy(buf[0..path.len], r.follow);
                k_rows = path.len;
            } else {
                const tok: u32 = if (r.first) |fd| switch (fd) {
                    .value => |v| v,
                    .handle => |h| try read(ptr, h),
                } else if (r.follow.len > 0) r.follow[0] else return error.Mistral5Window;
                buf[0] = tok;
                k_rows = 1;
            }
            _ = try m.draftSlot(slot, buf[0..k_rows], r.depth);
        }
    }

    fn held(ptr: *anyopaque, s: *lanes.Stream, out: []u32) !void {
        if (out.len == 0) return;
        const m = self(ptr);
        const slot = try m.find(s);
        const sl = &m.slots[slot];
        if (out.len > sl.held_count) return error.Mistral5NoDraftHead;
        @memcpy(out, sl.held_drafts[0..out.len]);
    }

    fn release(ptr: *anyopaque, s: *lanes.Stream) void {
        const m = self(ptr);
        const slot = m.find(s) catch return;
        m.slots[slot].stream = null;
        m.slots[slot].pos = 0;
        m.slots[slot].mtp_pos = 0;
        m.slots[slot].held_count = 0;
        m.slots[slot].pending_rollback = null;
        m.slots[slot].vis_spans.clearRetainingCapacity();
    }

    fn encodeSlotImages(m: *Metal, slot: u32, imgs: []const lanes.stream.Image, prompt_len: usize, skip_before: u32) !void {
        const vw = &(m.model.vision orelse return error.Mistral5TextOnly);
        const vs = &(m.vis_scratch orelse return error.Mistral5TextOnly);
        const sl = &m.slots[slot];
        const vemb = sl.vis_emb orelse return error.Mistral5TextOnly;
        sl.vis_spans.clearRetainingCapacity();
        const c = &m.model.c;
        const raw_pw: usize = 3 * @as(usize, c.vis_patch) * c.vis_patch;
        var emb_cursor: u32 = 0;
        var cur_base: u32 = 0;
        var cur_off: u32 = 0;
        var cur_total: u32 = 0;
        var skip_cur = false;
        var last_end: usize = 0;
        for (imgs, 0..) |im, idx| {
            if (im.at < last_end or im.at > prompt_len or im.tokens > prompt_len - im.at) return error.BadImageSpan;
            last_end = @as(usize, im.at) + im.tokens;
            if (im.pixels.len > 0) {
                if (cur_off != cur_total) return error.BadImageSpan;
                if (im.gh < 2 or im.gw < 2 or (im.gh & 1) != 0 or (im.gw & 1) != 0 or im.gh > 110 or im.gw > 110) return error.BadImagePatches;
                const n_patches: u32 = im.gh * im.gw;
                if (n_patches > vs.cap_patches or im.pixels.len != @as(usize, n_patches) * raw_pw) return error.BadImagePatches;
                const total_tok: u32 = (im.gh / 2) * (im.gw / 2);
                var img_end: usize = last_end;
                for (imgs[idx + 1 ..]) |nxt| {
                    if (nxt.pixels.len > 0) break;
                    img_end = @max(img_end, @as(usize, nxt.at) + nxt.tokens);
                }
                skip_cur = (img_end <= skip_before);
                if (!skip_cur) {
                    if (emb_cursor + total_tok > m.vis_image_tokens) return error.ImageTokensExceeded;
                    try m.encodeVisionImage(vw, vs, vemb, emb_cursor, im.pixels, im.gh, im.gw);
                    cur_base = emb_cursor;
                    emb_cursor += total_tok;
                }
                cur_off = 0;
                cur_total = total_tok;
            }
            if (cur_off + im.tokens > cur_total) return error.BadImageSpan;
            if (!skip_cur) try sl.vis_spans.append(m.a, .{ .at = im.at, .tokens = im.tokens, .src_off = cur_base + cur_off });
            cur_off += im.tokens;
        }
        if (cur_off != cur_total) return error.BadImageSpan;
    }

    pub fn encodeVisionImage(m: *Metal, vw: *const mdl.VisionWeights, vs: *VisScratch, dst: mtl.Buffer, dst_tok_off: u32, pixels: []const f32, gh: u32, gw: u32) !void {
        const c = &m.model.c;
        const N: u32 = gh * gw;
        const tokens: u32 = (gh / 2) * (gw / 2);
        const VD: u32 = c.vis_hidden;
        const VI: u32 = c.vis_intermediate;
        const H: u32 = c.vis_heads;
        const D: u32 = c.dim;
        const raw_pw: usize = 3 * @as(usize, c.vis_patch) * c.vis_patch;
        const pad_pw: usize = mdl.vis_patch_pad;
        const p_dst = vs.pixels.slice(u16, @as(usize, N) * pad_pw);
        for (0..N) |r| {
            const srow = pixels[r * raw_pw .. (r + 1) * raw_pw];
            const drow = p_dst[r * pad_pw .. (r + 1) * pad_pw];
            for (0..raw_pw) |j| drow[j] = f32ToBf16(srow[j]);
            @memset(drow[raw_pw..pad_pw], 0);
        }

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        m.queue.roundBegin("vision");
        const cb = m.queue.commandBuffer();
        const e = cb.compute(.concurrent);
        const k = &m.k;

        // patch_conv + ln_pre
        k.linear(e, .{ .buf = vs.pixels }, .{ .buf = vw.patch_conv }, .{ .buf = vs.norm }, false, N, VD, mdl.vis_patch_pad, 0, 0, 0, 0);
        e.barrier();
        encodeRmsNorm(k, e, vs.norm, 0, vw.ln_pre, vs.x, 0, N, VD, c.norm_eps);
        e.barrier();

        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.vis_head_dim)));
        for (vw.layers) |*vl| {
            encodeRmsNorm(k, e, vs.x, 0, vl.attn_norm, vs.norm, 0, N, VD, c.norm_eps);
            e.barrier();
            k.linear(e, .{ .buf = vs.norm }, .{ .buf = vl.wqkv }, .{ .buf = vs.work }, false, N, 3 * VD, VD, 0, 0, 0, 0);
            e.barrier();
            e.setPipeline(k.vis_rope2d_pack);
            e.setBuffer(vs.work, 0, 0);
            e.setBuffer(vs.qh, 0, 1);
            e.setBuffer(vs.kh, 0, 2);
            e.setBuffer(vs.vh, 0, 3);
            e.setValue(krn.VisRopeArgs{ .N = N, .H = H, .gw = gw, .half_mode = 0, .theta = c.vis_rope_theta }, 4);
            e.dispatchGroups(mtl.Size.of(N, H, 1), mtl.Size.of(64, 1, 1));
            e.barrier();
            if (k.use_nax and N >= 16) {
                e.setPipeline(k.vis_attn_nax.?);
                e.setBuffer(vs.qh, 0, 0);
                e.setBuffer(vs.kh, 0, 1);
                e.setBuffer(vs.vh, 0, 2);
                e.setBuffer(vs.ao, 0, 3);
                e.setValue(krn.VisAttnArgs{ .N = N, .H = H, .scale = attn_scale }, 4);
                e.dispatchGroups(mtl.Size.of((N + 63) / 64, H, 1), mtl.Size.of(128, 1, 1));
            } else {
                e.setPipeline(k.vis_attn);
                e.setBuffer(vs.qh, 0, 0);
                e.setBuffer(vs.kh, 0, 1);
                e.setBuffer(vs.vh, 0, 2);
                e.setBuffer(vs.ao, 0, 3);
                e.setValue(krn.VisAttnArgs{ .N = N, .H = H, .scale = attn_scale }, 4);
                e.dispatchGroups(mtl.Size.of((H + 3) / 4, N, 1), mtl.Size.of(128, 1, 1));
            }
            e.barrier();
            k.linear(e, .{ .buf = vs.ao }, .{ .buf = vl.wo }, .{ .buf = vs.work }, false, N, VD, VD, 0, 0, 0, 0);
            e.barrier();
            encodeAddRmsNorm(k, e, vs.x, vs.work, vs.work, vl.ffn_norm, vs.norm, false, N, VD, c.norm_eps);
            e.barrier();
            k.linear(e, .{ .buf = vs.norm }, .{ .buf = vl.w13 }, .{ .buf = vs.work }, false, N, 2 * VI, VD, 0, 0, 0, 0);
            e.barrier();
            e.setPipeline(k.vis_swiglu);
            e.setBuffer(vs.work, 0, 0);
            e.setBuffer(vs.mid, 0, 1);
            e.setValue(krn.VisSwigluArgs{ .N = N, .I = VI }, 2);
            e.dispatchGroups(mtl.Size.of((VI / 4 + 255) / 256, N, 1), mtl.Size.of(256, 1, 1));
            e.barrier();
            k.linear(e, .{ .buf = vs.mid }, .{ .buf = vl.w2 }, .{ .buf = vs.ao }, false, N, VD, VI, 0, 0, 0, 0);
            e.barrier();
            encodeAddInplace(k, e, vs.x, vs.ao, vs.ao, false, N, VD);
            e.barrier();
        }

        // pre_mm_projector_norm -> 2x2 channel-first patch_merger -> adapter_in -> gelu_tanh -> adapter_out
        const proj_in = if (vw.pre_proj_norm) |pn| blk: {
            encodeRmsNorm(k, e, vs.x, 0, pn, vs.norm, 0, N, VD, c.norm_eps);
            e.barrier();
            break :blk vs.norm;
        } else vs.x;
        e.setPipeline(k.vis_patch_merge);
        e.setBuffer(proj_in, 0, 0);
        e.setBuffer(vs.work, 0, 1);
        e.setValue(krn.VisMergeArgs{ .gh = gh, .gw = gw, .D = VD }, 2);
        e.dispatchGroups(mtl.Size.of((VD * 4 + 255) / 256, tokens, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
        k.linear(e, .{ .buf = vs.work }, .{ .buf = vw.patch_merger }, .{ .buf = vs.ao }, false, tokens, VD, VD * 4, 0, 0, 0, 0);
        e.barrier();
        k.linear(e, .{ .buf = vs.ao }, .{ .buf = vw.adapter_in }, .{ .buf = vs.mid }, false, tokens, D, VD, 0, 0, 0, 0);
        e.barrier();
        const tot4: u32 = (tokens * D) / 4;
        e.setPipeline(k.gelu_tanh);
        e.setBuffer(vs.mid, 0, 0);
        e.setValue(krn.GeluArgs{ .total4 = tot4 }, 1);
        e.dispatchGroups(mtl.Size.of((tot4 + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
        k.linear(e, .{ .buf = vs.mid }, .{ .buf = vw.adapter_out }, .{ .buf = dst, .off = @as(usize, dst_tok_off) * D * 2 }, false, tokens, D, D, 0, 0, 0, 0);

        e.end();
        cb.commit();
        cb.wait();
        m.queue.roundEnd();
        if (cb.failure()) |msg| {
            std.log.err("mistral5: vision encoder command buffer failed: {s}", .{msg});
            m.healthy.store(false, .release);
            return error.Mistral5GpuFailed;
        }
    }
};

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @intCast((u >> 16) | 0x0040);
    const r = u +% 0x7FFF +% ((u >> 16) & 1);
    return @intCast(r >> 16);
}

fn encodeRmsNorm(k: *const Kernels, e: mtl.ComputeEncoder, x: mtl.Buffer, x_off: usize, w: mtl.Buffer, y: mtl.Buffer, y_off: usize, rows: u32, D: u32, eps: f32) void {
    e.setPipeline(k.rmsnorm);
    e.setBuffer(x, x_off, 0);
    e.setBuffer(w, 0, 1);
    e.setBuffer(y, y_off, 2);
    e.setValue(krn.RmsArgs{ .rows = rows, .D = D, .eps = eps }, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

fn encodeAddRmsNorm(k: *const Kernels, e: mtl.ComputeEncoder, x: mtl.Buffer, upd: mtl.Buffer, extra: mtl.Buffer, w: mtl.Buffer, y: mtl.Buffer, has_extra: bool, rows: u32, D: u32, eps: f32) void {
    e.setPipeline(k.add_rmsnorm);
    e.setBuffer(x, 0, 0);
    e.setBuffer(upd, 0, 1);
    e.setBuffer(extra, 0, 2);
    e.setBuffer(w, 0, 3);
    e.setBuffer(y, 0, 4);
    e.setValue(krn.RmsArgs{ .rows = rows, .D = D, .has_extra = @intFromBool(has_extra), .eps = eps }, 5);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

fn encodeAddInplace(k: *const Kernels, e: mtl.ComputeEncoder, x: mtl.Buffer, upd: mtl.Buffer, extra: mtl.Buffer, has_extra: bool, rows: u32, D: u32) void {
    e.setPipeline(k.add_inplace);
    e.setBuffer(x, 0, 0);
    e.setBuffer(upd, 0, 1);
    e.setBuffer(extra, 0, 2);
    e.setValue(krn.RmsArgs{ .rows = rows, .D = D, .has_extra = @intFromBool(has_extra), .eps = 0 }, 3);
    e.dispatchGroups(mtl.Size.of((D / 4 + 255) / 256, rows, 1), mtl.Size.of(256, 1, 1));
}

fn encodeMtpFuse(k: *const Kernels, e: mtl.ComputeEncoder, ids: mtl.Buffer, ids_off: usize, embed: mtl.Buffer, raw_h: mtl.Buffer, h_off: usize, norm_e: mtl.Buffer, norm_h: mtl.Buffer, out: mtl.Buffer, rows: u32, D: u32, tok_off: u32, swap_eh: u32, eps: f32) void {
    e.setPipeline(k.mtp_fuse);
    e.setBuffer(ids, ids_off, 0);
    e.setBuffer(embed, 0, 1);
    e.setBuffer(raw_h, h_off, 2);
    e.setBuffer(norm_e, 0, 3);
    e.setBuffer(norm_h, 0, 4);
    e.setBuffer(out, 0, 5);
    e.setValue(krn.MtpFuseArgs{ .rows = rows, .D = D, .tok_off = tok_off, .swap_eh = swap_eh, .eps = eps }, 6);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

fn encodeMtpLayer(
    k: *const Kernels,
    e: mtl.ComputeEncoder,
    sc: *const Scratch,
    mt: *const mdl.MtpWeights,
    q8b: ?*const Q8Block,
    k_cache: mtl.Buffer,
    v_cache: mtl.Buffer,
    ik_cache: mtl.Buffer,
    c: *const Config,
    score_stride: u32,
    x_buf: mtl.Buffer,
    pos: u32,
    rows: u32,
) void {
    const D = c.dim;
    const E = c.num_experts;
    const topk = c.num_experts_per_tok;
    const L = c.expert_latent_dim;
    const I = c.expert_hidden_dim;
    const qd = c.n_heads * 256;
    const qkv_dim = qd + 512;
    const dsa_topk = c.mtp_dsa_topk;
    const need_dsa = pos + rows > dsa_topk;
    const use_grp = rows > 1;
    const use_ver = use_grp and rows <= max_verify_rows;
    const use_nax_moe = use_grp and k.use_nax and rows > max_verify_rows;
    const use_m64 = use_nax_moe and rows > 1024;
    const tile_m: u32 = if (!use_nax_moe) 0 else if (use_m64) 64 else 32;
    const max_tiles: u32 = @min(E, rows * topk) + if (tile_m > 0) (rows * topk) / tile_m else 0;
    const fw = &mt.attn;
    const iw = &fw.indexer;
    const mw = &mt.moe;
    const has_sc = c.mtp_shortcut_moe;
    const dsa_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.dsa_head_dim * c.dsa_n_heads)));

    // Entry RMSNorm: dual norm if shortcut MoE (Nano), single norm if sequential MoE (Flash).
    if (has_sc) {
        e.setPipeline(k.rmsnorm_pair);
        e.setBuffer(x_buf, 0, 0);
        e.setBuffer(mt.attn_norm, 0, 1);
        e.setBuffer(mw.shortcut_norm.?, 0, 2);
        e.setBuffer(sc.normed, 0, 3);
        e.setBuffer(sc.shortcut, 0, 4);
        e.setValue(krn.RmsArgs{ .rows = rows, .D = D, .eps = c.norm_eps }, 5);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    } else {
        encodeRmsNorm(k, e, x_buf, 0, mt.attn_norm, sc.normed, 0, rows, D, c.norm_eps);
    }
    e.barrier();

    lin(k, e, sc.normed, fw.wqkv, if (q8b) |q| q.wqkv_gate else null, sc.qkv_gate, false, rows, qkv_dim, D, 0, 0);
    k.linear(e, .{ .buf = sc.normed }, .{ .buf = iw.wk }, .{ .buf = sc.idx_k_raw }, false, rows, 128, D, 0, 0, 0, 0);
    if (need_dsa) {
        k.layerNorm(e, .{ .buf = sc.normed }, .{ .buf = iw.q_in_norm_w }, .{ .buf = iw.q_in_norm_b }, .{ .buf = sc.idx_q_in }, rows, D, D, D, c.dsa_norm_eps);
        k.linear(e, .{ .buf = sc.normed }, .{ .buf = iw.weights_proj }, .{ .buf = sc.idx_w }, true, rows, c.dsa_n_heads, D, 0, 0, 0, 0);
    }
    if (has_sc) {
        lin(k, e, sc.shortcut, mw.gate, if (q8b) |q| q.gate else null, sc.router_logits, true, rows, E, D, 0, 0);
        lin(k, e, sc.shortcut, mw.down_proj, if (q8b) |q| q.down_proj else null, sc.latent_in, false, rows, L, D, 0, 0);
    }
    e.barrier();

    k.layerNorm(e, .{ .buf = sc.idx_k_raw }, .{ .buf = iw.k_norm_w }, .{ .buf = iw.k_norm_b }, .{ .buf = sc.idx_k }, rows, 128, 128, 128, c.dsa_norm_eps);
    if (need_dsa) {
        k.linear(e, .{ .buf = sc.idx_q_in }, .{ .buf = iw.wq_b }, .{ .buf = sc.idx_q }, false, rows, c.dsa_n_heads * c.dsa_head_dim, D, 0, 0, 0, 0);
    }
    if (has_sc) encodeRouteTopk(k, e, sc, mw, rows, E, topk, c.router_bias_in_logit, c.routed_scale);
    e.barrier();

    e.setPipeline(k.kv_store);
    e.setBuffer(sc.qkv_gate, 0, 0);
    e.setBuffer(sc.idx_k, 0, 1);
    e.setBuffer(k_cache, 0, 2);
    e.setBuffer(v_cache, 0, 3);
    e.setBuffer(ik_cache, 0, 4);
    e.setValue(krn.KvStoreArgs{ .rows = rows, .pos = pos, .qkv_stride = qkv_dim, .q_dim = qd }, 5);
    e.dispatchGroups(mtl.Size.of(1, rows, 1), mtl.Size.of(256, 1, 1));
    if (has_sc) {
        if (use_grp) encodeRoutePlan(k, e, sc, rows * topk, E, tile_m) else encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, false, false, false, false, 0);
    }
    e.barrier();

    if (need_dsa) {
        var roff: u32 = 0;
        var launched_moe = false;
        while (roff < rows) : (roff += dsa_batch_rows) {
            const br = @min(dsa_batch_rows, rows - roff);
            const max_kv = pos + roff + br;
            if (max_kv <= dsa_topk) continue;
            if (k.use_nax and br >= 8) {
                e.setPipeline(k.dsa_scores_nax.?);
                e.setBuffer(sc.idx_q, 0, 0);
                e.setBuffer(sc.idx_w, 0, 1);
                e.setBuffer(ik_cache, 0, 2);
                e.setBuffer(sc.dsa_scores, 0, 3);
                e.setValue(krn.DsaScoreArgs{ .rows = br, .pos = pos, .row_off = roff, .stride = score_stride, .n_heads = c.dsa_n_heads, .scale = dsa_scale }, 4);
                e.dispatchGroups(mtl.Size.of((max_kv + 127) / 128, (br + 15) / 16, 1), mtl.Size.of(128, 1, 1));
            } else {
                e.setPipeline(k.dsa_scores);
                e.setBuffer(sc.idx_q, 0, 0);
                e.setBuffer(sc.idx_w, 0, 1);
                e.setBuffer(ik_cache, 0, 2);
                e.setBuffer(sc.dsa_scores, 0, 3);
                e.setValue(krn.DsaScoreArgs{ .rows = br, .pos = pos, .row_off = roff, .stride = score_stride, .n_heads = c.dsa_n_heads, .scale = dsa_scale }, 4);
                e.dispatchGroups(mtl.Size.of((max_kv + 3) / 4, br, 1), mtl.Size.of(128, 1, 1));
            }
            if (has_sc and !launched_moe) {
                if (use_grp) encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, true, use_ver, use_nax_moe, use_m64, max_tiles) else encodeMxfp4W2(k, e, sc, mw, L, I, topk, false, false, false, false, 0);
                launched_moe = true;
            }
            e.barrier();
            e.setPipeline(k.dsa_topk);
            e.setBuffer(sc.dsa_scores, 0, 0);
            e.setBuffer(sc.topk_idx, 0, 1);
            e.setValue(krn.DsaTopkArgs{ .rows = br, .pos = pos, .row_off = roff, .stride = score_stride, .topk = dsa_topk }, 2);
            e.dispatchGroups(mtl.Size.of(br, 1, 1), mtl.Size.of(256, 1, 1));
            e.barrier();
        }
        if (has_sc and !launched_moe) {
            if (use_grp) encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, true, use_ver, use_nax_moe, use_m64, max_tiles) else encodeMxfp4W2(k, e, sc, mw, L, I, topk, false, false, false, false, 0);
            e.barrier();
        }
    } else if (has_sc) {
        if (use_grp) encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, true, use_ver, use_nax_moe, use_m64, max_tiles) else encodeMxfp4W2(k, e, sc, mw, L, I, topk, false, false, false, false, 0);
        e.barrier();
    }

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
    const eff_keys: u32 = @min(pos + 1, dsa_topk);
    const splits: u32 = if (rows > 1) max_mqa_splits else (if (eff_keys <= 128) 1 else if (eff_keys <= 512) 8 else if (eff_keys <= 1024) 16 else max_mqa_splits);
    const mqa_args: krn.MqaArgs = .{ .rows = rows, .pos = pos, .n_heads = c.n_heads, .qkv_stride = qkv_dim, .topk = dsa_topk, .splits = splits, .scale = scale };
    if (rows <= max_verify_rows) {
        e.setPipeline(k.mqa_split);
        e.setBuffer(sc.qkv_gate, 0, 0);
        e.setBuffer(k_cache, 0, 1);
        e.setBuffer(v_cache, 0, 2);
        e.setBuffer(sc.topk_idx, 0, 3);
        e.setBuffer(sc.mqa_part_o, 0, 4);
        e.setBuffer(sc.mqa_part_ml, 0, 5);
        e.setValue(mqa_args, 6);
        e.dispatchGroups(mtl.Size.of((c.n_heads + 3) / 4, splits, rows), mtl.Size.of(128, 1, 1));
        if (has_sc) {
            if (use_grp) encodeMxfp4W2(k, e, sc, mw, L, I, topk, true, use_ver, use_nax_moe, use_m64, max_tiles) else encodeMoeCombine(k, e, sc, mw, rows, L, topk, false, c.norm_eps);
        }
        e.barrier();

        e.setPipeline(k.mqa_merge);
        e.setBuffer(sc.mqa_part_o, 0, 0);
        e.setBuffer(sc.mqa_part_ml, 0, 1);
        e.setBuffer(sc.attn_out, 0, 2);
        e.setValue(mqa_args, 3);
        e.dispatchGroups(mtl.Size.of(c.n_heads, rows, 1), mtl.Size.of(256, 1, 1));
        if (has_sc and !use_grp) lin(k, e, sc.latent_out, mw.up_proj, if (q8b) |q| q.up_proj else null, sc.extra, false, rows, D, L, 0, 0);
        e.barrier();
    } else {
        if (k.use_nax and rows >= 16) {
            e.setPipeline(k.mqa_nax.?);
            e.setBuffer(sc.qkv_gate, 0, 0);
            e.setBuffer(k_cache, 0, 1);
            e.setBuffer(v_cache, 0, 2);
            e.setBuffer(sc.topk_idx, 0, 3);
            e.setBuffer(sc.attn_out, 0, 4);
            e.setValue(mqa_args, 5);
            e.dispatchGroups(mtl.Size.of(c.n_heads / 16, rows, 1), mtl.Size.of(128, 1, 1));
        } else {
            e.setPipeline(k.mqa_attn);
            e.setBuffer(sc.qkv_gate, 0, 0);
            e.setBuffer(k_cache, 0, 1);
            e.setBuffer(v_cache, 0, 2);
            e.setBuffer(sc.topk_idx, 0, 3);
            e.setBuffer(sc.attn_out, 0, 4);
            e.setValue(mqa_args, 5);
            e.dispatchGroups(mtl.Size.of((c.n_heads + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
        }
        if (has_sc) encodeMxfp4W2(k, e, sc, mw, L, I, topk, true, use_ver, use_nax_moe, use_m64, max_tiles);
        e.barrier();
    }

    lin(k, e, sc.attn_out, fw.wo, if (q8b) |q| q.wo else null, sc.upd, false, rows, D, qd, 0, 0);
    if (has_sc and use_grp) encodeMoeCombine(k, e, sc, mw, rows, L, topk, true, c.norm_eps);
    e.barrier();

    encodeAddRmsNorm(k, e, x_buf, sc.upd, sc.upd, mw.norm, sc.normed, false, rows, D, c.norm_eps);
    if (has_sc and use_grp) lin(k, e, sc.latent_out, mw.up_proj, if (q8b) |q| q.up_proj else null, sc.extra, false, rows, D, L, 0, 0);
    e.barrier();

    if (!has_sc) {
        // Sequential MoE (Flash MTP): routed experts and shared expert both consume post-attention sc.normed.
        lin(k, e, sc.normed, mw.sh_w1, if (q8b) |q| q.sh_w1 else null, sc.sh_mid, false, rows, I, D, krn.lin_act, c.clamp_scale);
        lin(k, e, sc.normed, mw.gate, if (q8b) |q| q.gate else null, sc.router_logits, true, rows, E, D, 0, 0);
        lin(k, e, sc.normed, mw.down_proj, if (q8b) |q| q.down_proj else null, sc.latent_in, false, rows, L, D, 0, 0);
        e.barrier();

        lin(k, e, sc.sh_mid, mw.sh_w2, if (q8b) |q| q.sh_w2 else null, sc.upd, false, rows, D, I, 0, 0);
        encodeRouteTopk(k, e, sc, mw, rows, E, topk, c.router_bias_in_logit, c.routed_scale);
        e.barrier();

        if (use_grp) {
            encodeRoutePlan(k, e, sc, rows * topk, E, tile_m);
            e.barrier();
            encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, true, use_ver, use_nax_moe, use_m64, max_tiles);
            e.barrier();
            encodeMxfp4W2(k, e, sc, mw, L, I, topk, true, use_ver, use_nax_moe, use_m64, max_tiles);
            e.barrier();
            encodeMoeCombine(k, e, sc, mw, rows, L, topk, true, c.norm_eps);
            e.barrier();
        } else {
            encodeMxfp4W1(k, e, sc, mw, L, I, topk, c.clamp_scale, false, false, false, false, 0);
            e.barrier();
            encodeMxfp4W2(k, e, sc, mw, L, I, topk, false, false, false, false, 0);
            e.barrier();
            encodeMoeCombine(k, e, sc, mw, rows, L, topk, false, c.norm_eps);
            e.barrier();
        }
        lin(k, e, sc.latent_out, mw.up_proj, if (q8b) |q| q.up_proj else null, sc.extra, false, rows, D, L, 0, 0);
        e.barrier();
        encodeAddInplace(k, e, x_buf, sc.upd, sc.extra, true, rows, D);
        e.barrier();
    } else {
        lin(k, e, sc.normed, mw.sh_w1, if (q8b) |q| q.sh_w1 else null, sc.sh_mid, false, rows, I, D, krn.lin_act, c.clamp_scale);
        e.barrier();
        lin(k, e, sc.sh_mid, mw.sh_w2, if (q8b) |q| q.sh_w2 else null, sc.upd, false, rows, D, I, 0, 0);
        e.barrier();
        encodeAddInplace(k, e, x_buf, sc.upd, sc.extra, true, rows, D);
        e.barrier();
    }
}

fn lin(k: *const Kernels, e: mtl.ComputeEncoder, x: mtl.Buffer, w: mtl.Buffer, q8: ?Q8Mat, y: mtl.Buffer, f32_out: bool, M: u32, N: u32, K: u32, flags: u32, clamp_scale: f32) void {
    if (M <= max_verify_rows) {
        if (q8) |qm| {
            if (qm.is_q4) {
                k.linearQ4(e, .{ .buf = x }, qm.q, qm.s, .{ .buf = y }, f32_out, M, N, K, flags, clamp_scale);
            } else {
                k.linearQ8(e, .{ .buf = x }, qm.q, qm.s, .{ .buf = y }, f32_out, M, N, K, flags, clamp_scale);
            }
            return;
        }
    }
    k.linear(e, .{ .buf = x }, .{ .buf = w }, .{ .buf = y }, f32_out, M, N, K, 0, 0, flags, clamp_scale);
}

fn encodeBlockEntryRead(k: *const Kernels, e: mtl.ComputeEncoder, sc: *const Scratch, bw: *const mdl.BlockWeights, is_moe: bool, rows: u32, D: u32, eps: f32) void {
    if (is_moe) {
        const mw = &bw.ffn.moe;
        e.setPipeline(k.wide_read_norm_pair);
        e.setBuffer(sc.streams, 0, 0);
        e.setBuffer(bw.attn_norm, 0, 1);
        e.setBuffer(mw.shortcut_norm.?, 0, 2);
        e.setBuffer(sc.normed, 0, 3);
        e.setBuffer(sc.shortcut, 0, 4);
        e.setValue(krn.WideReadPairArgs{
            .rows = rows,
            .D = D,
            .a0 = bw.attn_conn.read[0],
            .a1 = bw.attn_conn.read[1],
            .a2 = bw.attn_conn.read[2],
            .s0 = mw.shortcut_read[0],
            .s1 = mw.shortcut_read[1],
            .s2 = mw.shortcut_read[2],
            .eps = eps,
        }, 5);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    } else {
        encodeWideRead(k, e, sc.streams, bw.attn_norm, sc.normed, rows, D, bw.attn_conn.read, eps);
    }
}

fn encodeWideWriteRead(k: *const Kernels, e: mtl.ComputeEncoder, sc: *const Scratch, has_extra: bool, conn: mdl.WideConn, norm_w: mtl.Buffer, r: [3]f32, rows: u32, D: u32, eps: f32) void {
    e.setPipeline(k.wide_write_read_norm);
    e.setBuffer(sc.streams, 0, 0);
    e.setBuffer(sc.upd, 0, 1);
    e.setBuffer(if (has_extra) sc.extra else sc.upd, 0, 2);
    e.setBuffer(norm_w, 0, 3);
    e.setBuffer(sc.normed, 0, 4);
    e.setValue(krn.WideWriteReadArgs{
        .rows = rows,
        .D = D,
        .has_extra = @intFromBool(has_extra),
        .w0 = conn.write[0],
        .w1 = conn.write[1],
        .w2 = conn.write[2],
        .t0 = conn.ret[0],
        .t1 = conn.ret[1],
        .t2 = conn.ret[2],
        .r0 = r[0],
        .r1 = r[1],
        .r2 = r[2],
        .eps = eps,
    }, 5);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

fn encodeWriteToNextBlock(k: *const Kernels, e: mtl.ComputeEncoder, sc: *const Scratch, has_extra: bool, conn: mdl.WideConn, next_bw: ?*const mdl.BlockWeights, next_moe: bool, rows: u32, D: u32, eps: f32) void {
    const nb = next_bw orelse {
        encodeWideWrite(k, e, sc.streams, sc.upd, if (has_extra) sc.extra else sc.upd, has_extra, rows, D, conn);
        return;
    };
    if (next_moe) {
        const nmw = &nb.ffn.moe;
        e.setPipeline(k.wide_write_read_norm_pair);
        e.setBuffer(sc.streams, 0, 0);
        e.setBuffer(sc.upd, 0, 1);
        e.setBuffer(if (has_extra) sc.extra else sc.upd, 0, 2);
        e.setBuffer(nb.attn_norm, 0, 3);
        e.setBuffer(nmw.shortcut_norm.?, 0, 4);
        e.setBuffer(sc.normed, 0, 5);
        e.setBuffer(sc.shortcut, 0, 6);
        e.setValue(krn.WideWriteReadPairArgs{
            .rows = rows,
            .D = D,
            .has_extra = @intFromBool(has_extra),
            .w0 = conn.write[0],
            .w1 = conn.write[1],
            .w2 = conn.write[2],
            .t0 = conn.ret[0],
            .t1 = conn.ret[1],
            .t2 = conn.ret[2],
            .a0 = nb.attn_conn.read[0],
            .a1 = nb.attn_conn.read[1],
            .a2 = nb.attn_conn.read[2],
            .s0 = nmw.shortcut_read[0],
            .s1 = nmw.shortcut_read[1],
            .s2 = nmw.shortcut_read[2],
            .eps = eps,
        }, 7);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    } else {
        encodeWideWriteRead(k, e, sc, has_extra, conn, nb.attn_norm, nb.attn_conn.read, rows, D, eps);
    }
}

fn encodePostMixerWriteRead(k: *const Kernels, e: mtl.ComputeEncoder, sc: *const Scratch, bw: *const mdl.BlockWeights, next_bw: ?*const mdl.BlockWeights, next_moe: bool, rows: u32, D: u32, eps: f32) void {
    switch (bw.ffn) {
        .dense => |*dw| encodeWideWriteRead(k, e, sc, false, bw.attn_conn, dw.norm, dw.conn.read, rows, D, eps),
        .moe => |*mw| encodeWideWriteRead(k, e, sc, false, bw.attn_conn, mw.norm, mw.conn.read, rows, D, eps),
        .none => encodeWriteToNextBlock(k, e, sc, false, bw.attn_conn, next_bw, next_moe, rows, D, eps),
    }
}

fn encodeRouteTopk(k: *const Kernels, e: mtl.ComputeEncoder, sc: *const Scratch, mw: *const mdl.MoeWeights, rows: u32, E: u32, topk: u32, bias_in_logit: bool, routed_scale: f32) void {
    e.setPipeline(k.route_topk);
    e.setBuffer(sc.router_logits, 0, 0);
    e.setBuffer(mw.router_biases, 0, 1);
    e.setBuffer(sc.topk_ids, 0, 2);
    e.setBuffer(sc.topk_w, 0, 3);
    e.setValue(krn.RouteArgs{ .rows = rows, .E = E, .topk = topk, .bias_in_logit = @intFromBool(bias_in_logit), .routed_scale = routed_scale }, 4);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(128, 1, 1));
}

fn encodeRoutePlan(k: *const Kernels, e: mtl.ComputeEncoder, sc: *const Scratch, pairs: u32, E: u32, tile_m: u32) void {
    e.setPipeline(k.route_plan);
    e.setBuffer(sc.topk_ids, 0, 0);
    e.setBuffer(sc.plan_slots, 0, 1);
    e.setBuffer(sc.plan_nslots, 0, 2);
    e.setBuffer(sc.plan_pairs, 0, 3);
    e.setBuffer(sc.plan_where, 0, 4);
    e.setValue(krn.PlanArgs{ .pairs = pairs, .E = E, .tile_m = tile_m }, 5);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(512, 1, 1));
}

fn encodeMxfp4W1(k: *const Kernels, e: mtl.ComputeEncoder, sc: *const Scratch, mw: *const mdl.MoeWeights, L: u32, I: u32, topk: u32, clamp_scale: f32, grp: bool, ver: bool, nax: bool, m64: bool, max_tiles: u32) void {
    if (!grp) {
        e.setPipeline(k.mxfp4_mv1_w1_c2);
        e.setBuffer(sc.latent_in, 0, 0);
        e.setBuffer(mw.e_w1_q, 0, 1);
        e.setBuffer(mw.e_w1_s, 0, 2);
        e.setBuffer(sc.topk_ids, 0, 3);
        e.setBuffer(sc.moe_mid, 0, 4);
        e.setValue(krn.Mxfp4Args{ .K = L, .N = I, .topk = topk, .clamp_scale = clamp_scale }, 5);
        e.dispatchGroups(mtl.Size.of((I + 31) / 32, topk, 1), mtl.Size.of(128, 1, 1));
    } else if (ver) {
        e.setPipeline(k.mxfp4_ver_w1);
        e.setBuffer(sc.latent_in, 0, 0);
        e.setBuffer(mw.e_w1_q, 0, 1);
        e.setBuffer(mw.e_w1_s, 0, 2);
        e.setBuffer(sc.plan_slots, 0, 3);
        e.setBuffer(sc.plan_nslots, 0, 4);
        e.setBuffer(sc.plan_pairs, 0, 5);
        e.setBuffer(sc.moe_mid, 0, 6);
        e.setValue(krn.Mxfp4Args{ .K = L, .N = I, .topk = topk, .clamp_scale = clamp_scale }, 7);
        e.dispatchGroups(mtl.Size.of((I + 31) / 32, max_tiles, 1), mtl.Size.of(128, 1, 1));
    } else if (nax) {
        e.setPipeline(if (m64) k.mxfp4_nax64_w1.? else k.mxfp4_nax_w1.?);
        e.setBuffer(sc.latent_in, 0, 0);
        e.setBuffer(mw.e_w1_q, 0, 1);
        e.setBuffer(mw.e_w1_s, 0, 2);
        e.setBuffer(sc.plan_slots, 0, 3);
        e.setBuffer(sc.plan_nslots, 0, 4);
        e.setBuffer(sc.plan_pairs, 0, 5);
        e.setBuffer(sc.moe_mid, 0, 6);
        e.setValue(krn.Mxfp4Args{ .K = L, .N = I, .topk = topk, .clamp_scale = clamp_scale }, 7);
        e.dispatchGroups(mtl.Size.of((I + 63) / 64, max_tiles, 1), mtl.Size.of(128, 1, 1));
    } else {
        e.setPipeline(k.mxfp4_grp_w1);
        e.setBuffer(sc.latent_in, 0, 0);
        e.setBuffer(mw.e_w1_q, 0, 1);
        e.setBuffer(mw.e_w1_s, 0, 2);
        e.setBuffer(sc.plan_slots, 0, 3);
        e.setBuffer(sc.plan_nslots, 0, 4);
        e.setBuffer(sc.plan_pairs, 0, 5);
        e.setBuffer(sc.moe_mid, 0, 6);
        e.setValue(krn.Mxfp4Args{ .K = L, .N = I, .topk = topk, .clamp_scale = clamp_scale }, 7);
        e.dispatchGroups(mtl.Size.of((I + 15) / 16, max_tiles, 1), mtl.Size.of(128, 1, 1));
    }
}

fn encodeMxfp4W2(k: *const Kernels, e: mtl.ComputeEncoder, sc: *const Scratch, mw: *const mdl.MoeWeights, L: u32, I: u32, topk: u32, grp: bool, ver: bool, nax: bool, m64: bool, max_tiles: u32) void {
    if (!grp) {
        e.setPipeline(k.mxfp4_mv1_w2_c2);
        e.setBuffer(sc.moe_mid, 0, 0);
        e.setBuffer(mw.e_w2_q, 0, 1);
        e.setBuffer(mw.e_w2_s, 0, 2);
        e.setBuffer(sc.topk_ids, 0, 3);
        e.setBuffer(sc.moe_out, 0, 4);
        e.setValue(krn.Mxfp4Args{ .K = I, .N = L, .topk = topk, .clamp_scale = 0 }, 5);
        e.dispatchGroups(mtl.Size.of((L + 31) / 32, topk, 1), mtl.Size.of(128, 1, 1));
    } else if (ver) {
        e.setPipeline(k.mxfp4_ver_w2);
        e.setBuffer(sc.moe_mid, 0, 0);
        e.setBuffer(mw.e_w2_q, 0, 1);
        e.setBuffer(mw.e_w2_s, 0, 2);
        e.setBuffer(sc.plan_slots, 0, 3);
        e.setBuffer(sc.plan_nslots, 0, 4);
        e.setBuffer(sc.plan_pairs, 0, 5);
        e.setBuffer(sc.moe_out, 0, 6);
        e.setValue(krn.Mxfp4Args{ .K = I, .N = L, .topk = topk, .clamp_scale = 0 }, 7);
        e.dispatchGroups(mtl.Size.of((L + 31) / 32, max_tiles, 1), mtl.Size.of(128, 1, 1));
    } else if (nax) {
        e.setPipeline(if (m64) k.mxfp4_nax64_w2.? else k.mxfp4_nax_w2.?);
        e.setBuffer(sc.moe_mid, 0, 0);
        e.setBuffer(mw.e_w2_q, 0, 1);
        e.setBuffer(mw.e_w2_s, 0, 2);
        e.setBuffer(sc.plan_slots, 0, 3);
        e.setBuffer(sc.plan_nslots, 0, 4);
        e.setBuffer(sc.plan_pairs, 0, 5);
        e.setBuffer(sc.moe_out, 0, 6);
        e.setValue(krn.Mxfp4Args{ .K = I, .N = L, .topk = topk, .clamp_scale = 0 }, 7);
        e.dispatchGroups(mtl.Size.of((L + 63) / 64, max_tiles, 1), mtl.Size.of(128, 1, 1));
    } else {
        e.setPipeline(k.mxfp4_grp_w2);
        e.setBuffer(sc.moe_mid, 0, 0);
        e.setBuffer(mw.e_w2_q, 0, 1);
        e.setBuffer(mw.e_w2_s, 0, 2);
        e.setBuffer(sc.plan_slots, 0, 3);
        e.setBuffer(sc.plan_nslots, 0, 4);
        e.setBuffer(sc.plan_pairs, 0, 5);
        e.setBuffer(sc.moe_out, 0, 6);
        e.setValue(krn.Mxfp4Args{ .K = I, .N = L, .topk = topk, .clamp_scale = 0 }, 7);
        e.dispatchGroups(mtl.Size.of((L + 15) / 16, max_tiles, 1), mtl.Size.of(128, 1, 1));
    }
}

fn encodeMoeCombine(k: *const Kernels, e: mtl.ComputeEncoder, sc: *const Scratch, mw: *const mdl.MoeWeights, rows: u32, L: u32, topk: u32, use_where: bool, eps: f32) void {
    e.setPipeline(k.moe_combine_norm);
    e.setBuffer(sc.moe_out, 0, 0);
    e.setBuffer(sc.topk_w, 0, 1);
    e.setBuffer(sc.plan_where, 0, 2);
    e.setBuffer(mw.routed_norm, 0, 3);
    e.setBuffer(sc.latent_out, 0, 4);
    e.setValue(krn.CombineArgs{ .rows = rows, .D = L, .topk = topk, .use_where = @intFromBool(use_where), .eps = eps }, 5);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

fn encodeWideRead(k: *const Kernels, e: mtl.ComputeEncoder, streams: mtl.Buffer, norm_w: mtl.Buffer, out: mtl.Buffer, rows: u32, D: u32, r: [3]f32, eps: f32) void {
    e.setPipeline(k.wide_read_norm);
    e.setBuffer(streams, 0, 0);
    e.setBuffer(norm_w, 0, 1);
    e.setBuffer(out, 0, 2);
    e.setValue(krn.WideReadArgs{ .rows = rows, .D = D, .r0 = r[0], .r1 = r[1], .r2 = r[2], .eps = eps }, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

fn encodeWideWrite(k: *const Kernels, e: mtl.ComputeEncoder, streams: mtl.Buffer, upd: mtl.Buffer, extra: mtl.Buffer, has_extra: bool, rows: u32, D: u32, conn: mdl.WideConn) void {
    e.setPipeline(k.wide_write);
    e.setBuffer(streams, 0, 0);
    e.setBuffer(upd, 0, 1);
    e.setBuffer(extra, 0, 2);
    e.setValue(krn.WideWriteArgs{
        .rows = rows,
        .D = D,
        .has_extra = @intFromBool(has_extra),
        .w0 = conn.write[0],
        .w1 = conn.write[1],
        .w2 = conn.write[2],
        .t0 = conn.ret[0],
        .t1 = conn.ret[1],
        .t2 = conn.ret[2],
    }, 3);
    e.dispatchGroups(mtl.Size.of(((D / 4) + 127) / 128, rows, 1), mtl.Size.of(128, 1, 1));
}

pub fn greedy(values: []const f32) u32 {
    var best: f32 = -std.math.inf(f32);
    var id: u32 = 0;
    for (values, 0..) |v, i| if (v > best) {
        best = v;
        id = @intCast(i);
    };
    return id;
}
